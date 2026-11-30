"""Pair-shared radial weights against per-edge weights on the GPU (fused cuEquivariance convolution)."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gpumd_mace_fast import MACEBackend  # noqa: E402

EXAMPLE = ROOT / 'examples' / 'nacl'
SYMBOLS = ['Na', 'Cl']


def trajectory(atoms):
    """Thermal-like frames: static, small motion (list reused), drift across the boundary, one large move (rebuild)."""
    rng = np.random.default_rng(11)
    cell, base = atoms.cell.array, atoms.positions + rng.normal(0.0, 0.04, size=atoms.positions.shape)
    frames = [base, base + rng.uniform(-0.03, 0.03, size=base.shape), base - np.array([0.06, 0.0, 0.0])]
    last = frames[-1].copy()
    last[5] += np.array([0.0, 0.4, 0.0])
    frames.append(last)
    out = []
    for frame in frames:
        frac = frame @ np.linalg.inv(cell)
        frac[:, :2] -= np.floor(frac[:, :2])
        out.append(frac @ cell)
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('dtype,tol', [('float64', 1e-10), ('float32', 2e-4)])
def test_pair_shared_radial_weights_match_per_edge_weights(dtype, tol):
    pytest.importorskip('cuequivariance_torch')
    atoms = read(EXAMPLE / 'model.xyz')
    n = len(atoms)
    types = torch.tensor([SYMBOLS.index(s) for s in atoms.get_chemical_symbols()], dtype=torch.int32, device='cuda')
    results, backends = {}, {}
    for share in ('on', 'off'):
        tokens = ['mace', str(len(SYMBOLS)), *SYMBOLS, str(EXAMPLE / 'trained.model'), 'nl=torch', 'compile=off', f'dtype={dtype}',
                  f'share_radial={share}']
        backend = MACEBackend(tokens, '', n, device='cuda')
        backend.set_box(tuple(atoms.cell.array.T.reshape(-1).tolist()), *[int(p) for p in atoms.pbc])
        pos = torch.zeros((3, n), device='cuda', dtype=torch.float64)
        e = torch.zeros(n, device='cuda', dtype=torch.float64)
        f = torch.zeros((3, n), device='cuda', dtype=torch.float64)
        v = torch.zeros((9, n), device='cuda', dtype=torch.float64)
        out = []
        for frame in trajectory(atoms):
            pos.copy_(torch.tensor(frame.T.copy(), device='cuda'))
            backend.compute_tensors(types, pos, e, f, v)
            out.append((e.cpu().numpy().copy(), f.cpu().numpy().copy(), v.cpu().numpy().copy()))
        results[share], backends[share] = out, backend
    on, off = backends['on'], backends['off']
    assert on.share_radial and not off.share_radial
    auto = MACEBackend(['mace', str(len(SYMBOLS)), *SYMBOLS, str(EXAMPLE / 'trained.model'), 'nl=torch', 'compile=off'], '', n, device='cuda')
    assert auto.share_radial                     # capable; decided on the first list
    auto.set_box(tuple(atoms.cell.array.T.reshape(-1).tolist()), *[int(p) for p in atoms.pbc])
    auto.compute_tensors(types, pos, e, f, v)
    assert not auto.share_radial                 # 64 atoms: far below the 50,000-edge threshold
    assert on.use_graph and on.rebuilds == 2 and on.recaptures == 1     # the refilled pair map is replayed, not recaptured
    assert 2 * on.n_pairs == on.n_edges and on.pair_error < tol
    for frame, (a, b) in enumerate(zip(results['on'], results['off'])):
        for name, x, y in zip(('energy', 'force', 'virial'), a, b):
            assert float(np.abs(x - y).max()) < tol, f'{name} of frame {frame}'
