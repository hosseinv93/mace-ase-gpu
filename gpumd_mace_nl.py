"""Neighbour lists for gpumd_mace_fast: directed edge lists with unit-cell shifts.

SPDX-License-Identifier: LGPL-3.0-or-later

Convention (the one ASE, matscipy and MACE use): for edge k with sender i = edge_index[0, k]
and receiver j = edge_index[1, k], the edge vector is

    r_j - r_i + unit_shifts[k] @ cell_row

where ``cell_row`` holds the lattice vectors as rows and the shifts refer to the positions
that were passed in (wrapped or not). Both directions of every pair are present. Self pairs
with zero shift are excluded; periodic self-images are included when the cell is smaller than
the cutoff. Edges with distance exactly equal to the cutoff are excluded; MACE's cutoff
envelope is zero there anyway.

Three builders share this contract:

* ``torch_neighbor_list``   pure torch, runs on the positions' device (GPU or CPU); exact for
                            any triclinic cell and mixed periodicity; chunked all-pairs search,
                            fine up to about 10^4 atoms when rebuilt only every few steps
* ``alchemiops_neighbor_list``  NVIDIA ALCHEMI toolkit cell list (installed and used by default)
* ``matscipy_neighbor_list``  CPU reference (matscipy), also used by the tests
"""
import itertools
import math

import numpy as np
import torch


def cell_thicknesses(cell_row):
    """Perpendicular thickness of the cell along each lattice direction (host floats)."""
    cell = np.asarray(cell_row, dtype=np.float64).reshape(3, 3)
    a, b, c = cell
    volume = abs(float(np.dot(a, np.cross(b, c))))
    if volume <= 0.0:
        raise ValueError('singular simulation cell')
    return [volume / float(np.linalg.norm(np.cross(b, c))),
            volume / float(np.linalg.norm(np.cross(c, a))),
            volume / float(np.linalg.norm(np.cross(a, b)))]


def image_ranges(cell_row, pbc, cutoff):
    """Largest |unit shift| that can bring a wrapped pair within ``cutoff`` along each direction."""
    thick = cell_thicknesses(cell_row)
    return [int(math.ceil(cutoff / thick[k])) if pbc[k] else 0 for k in range(3)]


def minimum_image_is_exact(cell_row, pbc, cutoff):
    """True when at most one periodic image of any pair can lie within ``cutoff``."""
    thick = cell_thicknesses(cell_row)
    return all((not pbc[k]) or thick[k] > 2.0 * cutoff for k in range(3))


def torch_neighbor_list(positions, cell_row, pbc, cutoff, chunk_bytes=256 << 20):
    """Exact all-pairs neighbour search in torch on the device of ``positions``.

    positions: (N, 3) float64; cell_row: (3, 3) float64 on the same device; pbc: three bools.
    Returns edge_index (2, E) int64 and unit_shifts (E, 3) float64.
    """
    if positions.dtype != torch.float64 or cell_row.dtype != torch.float64:
        raise TypeError('torch_neighbor_list works in float64')
    device = positions.device
    n = positions.shape[0]
    pbc = tuple(bool(p) for p in pbc)
    cell_np = cell_row.detach().cpu().numpy()
    pbc_t = torch.tensor(pbc, device=device)
    frac_raw = positions @ torch.linalg.inv(cell_row)
    offset = torch.where(pbc_t, torch.floor(frac_raw), torch.zeros_like(frac_raw))  # wrap periodic directions
    frac = frac_raw - offset
    rc2 = float(cutoff) ** 2
    chunk = max(1, min(n, chunk_bytes // max(1, n * 3 * 8 * 4)))
    senders, receivers, shifts = [], [], []

    def collect(mask, s, a):
        ii, jj = mask.nonzero(as_tuple=True)
        senders.append(ii + a)
        receivers.append(jj)
        # shifts relative to the input positions: undo the wrapping offsets of both atoms
        shifts.append(s + offset[ii + a] - offset[jj])

    if minimum_image_is_exact(cell_np, pbc, cutoff):
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            d = frac[None, :, :] - frac[a:b, None, :]                 # (c, N, 3): f_j - f_i
            s = torch.where(pbc_t, -torch.round(d), torch.zeros_like(d))
            vec = (d + s) @ cell_row
            mask = (vec * vec).sum(-1) < rc2
            rows = torch.arange(b - a, device=device)
            mask[rows, rows + a] = False                               # no self pair with zero shift
            collect(mask, s[mask], a)
    else:
        ranges = image_ranges(cell_np, pbc, cutoff)
        combos = list(itertools.product(*[range(-r, r + 1) for r in ranges]))
        shift_table = torch.tensor(combos, dtype=torch.float64, device=device)
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            d = frac[None, :, :] - frac[a:b, None, :]
            for m, combo in enumerate(combos):
                vec = (d + shift_table[m]) @ cell_row
                mask = (vec * vec).sum(-1) < rc2
                if not any(combo):
                    rows = torch.arange(b - a, device=device)
                    mask[rows, rows + a] = False
                count = int(mask.sum())
                if count:
                    collect(mask, shift_table[m].expand(count, 3), a)

    if senders:
        edge_index = torch.stack([torch.cat(senders), torch.cat(receivers)])
        unit_shifts = torch.cat(shifts)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
        unit_shifts = torch.zeros((0, 3), dtype=torch.float64, device=device)
    return edge_index, unit_shifts


def matscipy_neighbor_list(positions, cell_row, pbc, cutoff):
    """CPU reference list through matscipy; tensors are returned on the positions' device."""
    from matscipy.neighbours import neighbour_list
    device = positions.device
    pos = positions.detach().cpu().numpy().astype(np.float64)
    cell = cell_row.detach().cpu().numpy().astype(np.float64)
    i, j, s = neighbour_list('ijS', positions=pos, cell=cell, pbc=np.asarray(pbc, dtype=bool), cutoff=float(cutoff))
    edge_index = torch.from_numpy(np.stack([i, j]).astype(np.int64)).to(device)
    unit_shifts = torch.from_numpy(np.asarray(s, dtype=np.float64)).to(device)
    return edge_index, unit_shifts


def alchemiops_available():
    try:
        from nvalchemiops.torch.neighbors import batch_cell_list  # noqa: F401
    except Exception:
        return False
    return True


def alchemiops_neighbor_list(positions, cell_row, pbc, cutoff):
    """Cell-list neighbour search from nvalchemiops (nvalchemi-toolkit-ops), GPU or CPU.

    Verified against ASE: same edge set and the same shift convention as this module, also for
    unwrapped positions and for cells smaller than the cutoff.
    """
    from nvalchemiops.torch.neighbors import batch_cell_list
    device = positions.device
    n = positions.shape[0]
    pbc_t = torch.tensor([bool(p) for p in pbc], device=device, dtype=torch.bool).reshape(1, 3)
    cell = cell_row.reshape(1, 3, 3).contiguous()
    batch_idx = torch.zeros(n, device=device, dtype=torch.int32)
    out = batch_cell_list(positions=positions.contiguous(), cutoff=float(cutoff), cell=cell, pbc=pbc_t,
                          batch_idx=batch_idx, return_neighbor_list=True)
    edge_index = out[0].to(torch.long)
    if len(out) >= 3:
        unit_shifts = out[2].to(torch.float64)
    else:
        unit_shifts = torch.zeros((edge_index.shape[1], 3), device=device, dtype=torch.float64)
    return edge_index, unit_shifts


def mirror_edges(edge_index, unit_shifts):
    """Reorder a full edge list as [one edge of every pair, the reverse edges in the same order].

    Edge k < E/2 (i -> j with unit shift s) and edge k + E/2 (j -> i with shift -s) have opposite
    vectors and the same length, so everything that depends on the length alone (MACE's radial
    network) needs to be evaluated on the first half only. The first half holds the edges with
    i < j and the periodic self images with a positive shift; no sorting is needed.

    Edges are dropped or added only if a builder returned a pair in one direction alone, which can
    happen within rounding of its cutoff, where MACE's envelope is zero.
    """
    i, j = edge_index[0], edge_index[1]
    s = unit_shifts
    positive = (s[:, 0] > 0) | ((s[:, 0] == 0) & ((s[:, 1] > 0) | ((s[:, 1] == 0) & (s[:, 2] > 0))))
    first = ((i < j) | ((i == j) & positive)).nonzero().squeeze(1)
    half_index, half_shifts = edge_index[:, first], unit_shifts[first]
    return torch.cat([half_index, half_index.flip(0)], dim=1), torch.cat([half_shifts, -half_shifts])


BUILDERS = {'torch': torch_neighbor_list, 'alchemiops': alchemiops_neighbor_list, 'matscipy': matscipy_neighbor_list}


def select_builder(name):
    name = (name or 'alchemiops').lower()
    if name == 'auto':
        name = 'alchemiops'  # legacy spelling; never silently fall back to an all-pairs list
    if name not in BUILDERS:
        raise ValueError(f'nl must be auto, torch, alchemiops or matscipy, got {name!r}')
    if name == 'alchemiops' and not alchemiops_available():
        raise RuntimeError('nl=alchemiops requires a working nvalchemi-toolkit-ops installation. '
                           'Run bash install.sh, or install requirements.txt in the runtime environment. '
                           'Use nl=torch or nl=matscipy explicitly only if an alternative is intended.')
    return name, BUILDERS[name]
