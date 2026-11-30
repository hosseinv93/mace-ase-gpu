"""Neighbour-list builders against ASE (CPU): python -m pytest tests/test_nl.py -q"""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list as ase_neighbor_list

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gpumd_mace_nl as nl  # noqa: E402


def edge_set(edge_index, unit_shifts):
    return set(zip(edge_index[0].tolist(), edge_index[1].tolist(),
                   map(tuple, torch.round(unit_shifts).to(torch.long).tolist())))


def reference(pos, cell, pbc, rc):
    i, j, s = ase_neighbor_list('ijS', Atoms(positions=pos, cell=cell, pbc=pbc), rc)
    return set(zip(i.tolist(), j.tolist(), map(tuple, s.astype(int).tolist())))


CASES = [
    # name, cell rows, pbc, cutoff, n_atoms, unwrap
    ('triclinic 3D', [[12.0, 0, 0], [1.0, 11.0, 0], [0.5, 0.3, 13.0]], (True, True, True), 4.0, 60, False),
    ('triclinic 3D unwrapped', [[12.0, 0, 0], [1.0, 11.0, 0], [0.5, 0.3, 13.0]], (True, True, True), 4.0, 60, True),
    ('slab TTF', [[14.0, 0, 0], [0, 15.0, 0], [0, 0, 30.0]], (True, True, False), 5.0, 80, True),
    ('no pbc', [[14.0, 0, 0], [0, 15.0, 0], [0, 0, 16.0]], (False, False, False), 5.0, 50, False),
    ('small cell images', [[4.0, 0, 0], [0.4, 4.5, 0], [0, 0, 20.0]], (True, True, False), 6.0, 8, True),
    ('tiny 3D cell', [[3.0, 0, 0], [0, 3.2, 0.2], [0, 0, 3.1]], (True, True, True), 5.0, 4, False),
]


def make(case, seed=0):
    name, cell, pbc, rc, n, unwrap = case
    rng = np.random.default_rng(seed)
    cell = np.array(cell, dtype=np.float64)
    pos = rng.random((n, 3)) @ cell
    if unwrap:
        pos = pos + (rng.integers(-3, 4, size=(n, 3)) * np.array(pbc)) @ cell
    return pos, cell, pbc, rc


@pytest.mark.parametrize('case', CASES, ids=[c[0] for c in CASES])
def test_torch_list_matches_ase(case):
    pos, cell, pbc, rc = make(case)
    edge_index, shifts = nl.torch_neighbor_list(torch.tensor(pos), torch.tensor(cell), pbc, rc)
    assert edge_set(edge_index, shifts) == reference(pos, cell, pbc, rc)
    # vector convention: r_j - r_i + S @ cell is the edge vector, shorter than the cutoff
    vec = torch.tensor(pos)[edge_index[1]] - torch.tensor(pos)[edge_index[0]] + shifts @ torch.tensor(cell)
    assert edge_index.shape[1] == 0 or float(vec.norm(dim=1).max()) < rc


@pytest.mark.parametrize('case', CASES, ids=[c[0] for c in CASES])
def test_torch_list_small_chunks(case):
    """Chunking over atoms must not change the result."""
    pos, cell, pbc, rc = make(case)
    full = nl.torch_neighbor_list(torch.tensor(pos), torch.tensor(cell), pbc, rc)
    small = nl.torch_neighbor_list(torch.tensor(pos), torch.tensor(cell), pbc, rc, chunk_bytes=1)
    assert edge_set(*small) == edge_set(*full)


@pytest.mark.parametrize('case', CASES[:3], ids=[c[0] for c in CASES[:3]])
def test_matscipy_matches_ase(case):
    pos, cell, pbc, rc = make(case)
    edge_index, shifts = nl.matscipy_neighbor_list(torch.tensor(pos), torch.tensor(cell), pbc, rc)
    assert edge_set(edge_index, shifts) == reference(pos, cell, pbc, rc)


@pytest.mark.skipif(not nl.alchemiops_available(), reason='nvalchemiops not installed')
@pytest.mark.parametrize('case', [CASES[1], CASES[2], CASES[4]], ids=[CASES[1][0], CASES[2][0], CASES[4][0]])
def test_alchemiops_matches_ase(case):
    pos, cell, pbc, rc = make(case)
    edge_index, shifts = nl.alchemiops_neighbor_list(torch.tensor(pos), torch.tensor(cell), pbc, rc)
    assert edge_set(edge_index, shifts) == reference(pos, cell, pbc, rc)


@pytest.mark.parametrize('case', CASES, ids=[c[0] for c in CASES])
def test_mirror_edges_keeps_the_list_and_pairs_opposite_edges(case):
    """Same edge set, reordered so that edge k + E/2 is the exact reverse of edge k (also self images)."""
    pos, cell, pbc, rc = make(case)
    edge_index, shifts = nl.torch_neighbor_list(torch.tensor(pos), torch.tensor(cell), pbc, rc)
    mirrored_index, mirrored_shifts = nl.mirror_edges(edge_index, shifts)
    assert edge_set(mirrored_index, mirrored_shifts) == edge_set(edge_index, shifts) == reference(pos, cell, pbc, rc)
    n_edges = mirrored_index.shape[1]
    assert n_edges == edge_index.shape[1] and n_edges % 2 == 0
    half = n_edges // 2
    vec = torch.tensor(pos)[mirrored_index[1]] - torch.tensor(pos)[mirrored_index[0]] + mirrored_shifts @ torch.tensor(cell)
    assert torch.equal(mirrored_index[:, half:], mirrored_index[:, :half].flip(0))
    assert torch.equal(vec[half:], -vec[:half])
    assert torch.equal(vec[half:].norm(dim=1), vec[:half].norm(dim=1))


def test_mirror_edges_symmetrises_an_incomplete_list():
    """A pair returned in one direction only is kept (with its reverse) or dropped, never left alone."""
    pos, cell, pbc, rc = make(CASES[0])
    edge_index, shifts = nl.torch_neighbor_list(torch.tensor(pos), torch.tensor(cell), pbc, rc)
    keep = torch.tensor(np.random.default_rng(3).random(edge_index.shape[1]) > 0.2)
    mirrored = edge_set(*nl.mirror_edges(edge_index[:, keep], shifts[keep]))
    full = edge_set(edge_index, shifts)
    assert mirrored <= full and all((j, i, tuple(-x for x in s)) in mirrored for i, j, s in mirrored)
    lower = {(i, j, s) for i, j, s in edge_set(edge_index[:, keep], shifts[keep]) if i < j}
    assert lower <= mirrored
    empty_index, empty_shifts = nl.mirror_edges(edge_index[:, :0], shifts[:0])
    assert empty_index.shape == (2, 0) and empty_shifts.shape == (0, 3)


def test_minimum_image_decision():
    cell = np.diag([10.0, 10.0, 10.0])
    assert nl.minimum_image_is_exact(cell, (True, True, True), 4.9)
    assert not nl.minimum_image_is_exact(cell, (True, True, True), 5.1)
    assert nl.minimum_image_is_exact(cell, (False, False, False), 50.0)
    assert nl.image_ranges(cell, (True, True, False), 12.0) == [2, 2, 0]


def test_select_builder():
    assert nl.select_builder('torch')[0] == 'torch'
    assert nl.select_builder('matscipy')[0] == 'matscipy'
    with pytest.raises(ValueError):
        nl.select_builder('bogus')


@pytest.mark.parametrize('name', [None, '', 'auto', 'alchemiops', 'ALCHEMIOPS'])
def test_default_builder_requires_alchemiops(name, monkeypatch):
    monkeypatch.setattr(nl, 'alchemiops_available', lambda: False)
    with pytest.raises(RuntimeError, match='requires a working nvalchemi-toolkit-ops'):
        nl.select_builder(name)
    # Diagnostic alternatives are deliberate opt-ins, not fallback paths.
    assert nl.select_builder('torch')[0] == 'torch'
    assert nl.select_builder('matscipy')[0] == 'matscipy'
    monkeypatch.setattr(nl, 'alchemiops_available', lambda: True)
    assert nl.select_builder(name) == ('alchemiops', nl.alchemiops_neighbor_list)
