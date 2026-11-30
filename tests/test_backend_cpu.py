"""Backend logic on the CPU with the public NaCl example model (graph off): python -m pytest tests/test_backend_cpu.py -q

These tests exercise the exact same step function the CUDA graph captures on a GPU, minus the
capture itself: settings parsing, Verlet list with padding, GPUMD-style wrapping, forces,
per-atom energies and atomic virials against an independent ASE MACECalculator.
"""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gpumd_mace_fast import MACEBackend, parse_settings, _VIRIAL_ORDER  # noqa: E402

EXAMPLE = ROOT / 'examples' / 'nacl'
MODEL = EXAMPLE / 'trained.model'
SYMBOLS = ['Na', 'Cl']
INVERSE_ORDER = np.argsort(_VIRIAL_ORDER)


@pytest.fixture(scope='module')
def atoms():
    a = read(EXAMPLE / 'model.xyz')
    # A slab also tests mixed periodicity and large translations along a free direction.
    a.pbc = [True, True, False]
    a.cell[2, 2] += 20.0
    return a


@pytest.fixture(scope='module')
def calc():
    from mace.calculators import MACECalculator
    return MACECalculator(model_paths=str(MODEL), device='cpu', default_dtype='float64')


def reference(calc, atoms):
    """Per-atom energies, forces and the total virial W = -dE/d(strain) from an independent calculator.

    GPUMD's virial convention is W = -dE/d(strain), the sign MACE's `virials`/`atomic_virials` use
    (checked against finite differences of the energy under strain). MACECalculator reports
    stress = virial / volume with the volume of the cell it builds internally, which differs from the
    ASE cell when a direction is non-periodic, so the same internal cell undoes the normalisation.
    """
    a = atoms.copy()
    a.calc = calc
    energies = a.get_potential_energies()
    forces = a.get_forces()
    stress = a.get_stress(voigt=False)
    internal_cell = calc._atoms_to_batch(a)['cell'].reshape(-1, 3, 3)[0]
    virial = -stress * float(torch.linalg.det(internal_cell).abs())
    return energies, forces, virial


class Driver:
    """Feeds GPUMD-layout tensors to the backend the way mace.cu does."""

    def __init__(self, tmp_path, atoms, extra='', model_arg=None, dtype_tag=''):
        model_token = '' if model_arg is not None else str(MODEL)
        (tmp_path / 'mace.txt').write_text(f'mace 2 Na Cl {model_token} {extra}\n')
        self.backend = MACEBackend(str(tmp_path / 'mace.txt'), model_arg or '', len(atoms), device='cpu')
        n = len(atoms)
        self.types = torch.tensor([SYMBOLS.index(s) for s in atoms.get_chemical_symbols()], dtype=torch.int32)
        self.pos = torch.zeros((3, n), dtype=torch.float64)
        self.e = torch.zeros(n, dtype=torch.float64)
        self.f = torch.zeros((3, n), dtype=torch.float64)
        self.v = torch.zeros((9, n), dtype=torch.float64)
        h = atoms.cell.array.T  # GPUMD: lattice vectors as columns
        self.backend.set_box(tuple(h.reshape(-1).tolist()), *[int(p) for p in atoms.pbc])

    def run(self, positions):
        self.pos.copy_(torch.tensor(np.asarray(positions).T))
        self.e.fill_(0.0)
        self.f.fill_(0.0)
        self.v.fill_(0.0)
        self.backend.compute_tensors(self.types, self.pos, self.e, self.f, self.v)
        total_virial = self.v.sum(1).numpy()[INVERSE_ORDER].reshape(3, 3)
        return self.e.numpy().copy(), self.f.T.numpy().copy(), total_virial


def gpumd_wrap(positions, cell, pbc):
    """GPUMD's gpu_apply_pbc: fractional coordinate < 0 -> +1, > 1 -> -1, periodic directions only."""
    frac = positions @ np.linalg.inv(cell)
    for k in range(3):
        if pbc[k]:
            frac[:, k] = np.where(frac[:, k] < 0.0, frac[:, k] + 1.0, frac[:, k])
            frac[:, k] = np.where(frac[:, k] > 1.0, frac[:, k] - 1.0, frac[:, k])
    return frac @ cell


def assert_close(got, want, tol, what):
    err = float(np.abs(np.asarray(got) - np.asarray(want)).max())
    assert err < tol, f'{what}: max deviation {err:.3e} > {tol:.1e}'


def test_static_evaluation_matches_ase(tmp_path, atoms, calc):
    drv = Driver(tmp_path, atoms, 'nl=torch skin=1.0')
    e, f, w = drv.run(atoms.positions)
    e_ref, f_ref, w_ref = reference(calc, atoms)
    assert_close(e, e_ref, 1e-10, 'per-atom energy')
    assert_close(f, f_ref, 1e-10, 'force')
    assert_close(w, w_ref, 1e-9, 'total virial')
    assert drv.backend.padding_ok and drv.backend.padding_error < 1e-10
    assert drv.backend.n_edges < drv.backend.edge_budget   # padded edges are in use
    assert drv.backend.rebuilds == 1


def test_verlet_reuse_wrapping_and_rebuild(tmp_path, atoms, calc):
    drv = Driver(tmp_path, atoms, 'nl=torch skin=1.0')
    cell, pbc = atoms.cell.array, atoms.pbc
    rng = np.random.default_rng(1)
    drv.run(atoms.positions)
    assert drv.backend.rebuilds == 1
    # small random motion: list reused, results exact
    p1 = atoms.positions + rng.uniform(-0.05, 0.05, size=atoms.positions.shape)
    a1 = atoms.copy()
    a1.positions = p1
    e, f, w = drv.run(p1)
    e_ref, f_ref, w_ref = reference(calc, a1)
    assert drv.backend.rebuilds == 1
    assert_close(e, e_ref, 1e-10, 'energy after small motion')
    assert_close(f, f_ref, 1e-10, 'force after small motion')
    assert_close(w, w_ref, 1e-9, 'virial after small motion')
    # uniform 0.3 A shift pushes atoms at x=0 across the boundary; GPUMD wraps them by a full
    # lattice vector. The image counter must undo that without a list rebuild.
    p2 = gpumd_wrap(p1 - np.array([0.3, 0.0, 0.0]), cell, pbc)
    assert np.any(np.abs(p2 - (p1 - np.array([0.3, 0.0, 0.0]))) > 1.0), 'test setup: nothing was wrapped'
    a2 = atoms.copy()
    a2.positions = p2
    e, f, w = drv.run(p2)
    e_ref, f_ref, w_ref = reference(calc, a2)
    assert drv.backend.rebuilds == 1
    assert_close(e, e_ref, 1e-10, 'energy after wrapping')
    assert_close(f, f_ref, 1e-10, 'force after wrapping')
    assert_close(w, w_ref, 1e-9, 'virial after wrapping')
    # one atom moves more than skin/2: rebuild, still exact
    p3 = p2.copy()
    p3[7] += np.array([0.0, 0.6, 0.0])
    a3 = atoms.copy()
    a3.positions = p3
    e, f, w = drv.run(p3)
    e_ref, f_ref, w_ref = reference(calc, a3)
    assert drv.backend.rebuilds == 2
    assert_close(e, e_ref, 1e-10, 'energy after rebuild')
    assert_close(f, f_ref, 1e-10, 'force after rebuild')
    assert_close(w, w_ref, 1e-9, 'virial after rebuild')
    assert drv.backend.calls == 4


@pytest.mark.parametrize('extra', ['nl=torch skin=0', 'nl=matscipy skin=0.5 edge_margin=1.5'])
def test_other_list_settings(tmp_path, atoms, calc, extra):
    drv = Driver(tmp_path, atoms, extra)
    e, f, w = drv.run(atoms.positions)
    e_ref, f_ref, w_ref = reference(calc, atoms)
    assert_close(e, e_ref, 1e-10, 'energy')
    assert_close(f, f_ref, 1e-10, 'force')
    assert_close(w, w_ref, 1e-9, 'virial')


def test_out_of_cutoff_edges_contribute_exactly_nothing(tmp_path, atoms):
    """The property the Verlet list and the padding rely on, checked directly on the step function."""
    drv = Driver(tmp_path, atoms, 'nl=torch skin=1.0 verlet_check=0')
    drv.run(atoms.positions)
    b = drv.backend
    r = b.pos_view.T.contiguous()
    exact_i, exact_s = b.nl_builder(r, b.cell_row, b.pbc, b.cutoff)
    wide_i, wide_s = b.nl_builder(r, b.cell_row, b.pbc, b.cutoff + 2.5)
    assert wide_i.shape[1] > exact_i.shape[1]
    with torch.enable_grad():
        e0, f0, v0 = b._evaluate(r, exact_i, exact_s @ b.cell_row)
        e1, f1, v1 = b._evaluate(r, wide_i, wide_s @ b.cell_row)
    assert float((e0 - e1).abs().max()) < 1e-12
    assert float((f0 - f1).abs().max()) < 1e-12
    assert float((v0 - v1).abs().max()) < 1e-12


def test_positions_require_grad_even_when_traced(tmp_path, atoms, calc, monkeypatch):
    """Under torch.compile MACE skips its own requires_grad_(True); the backend must set the flag itself."""
    e_ref, f_ref, w_ref = reference(calc, atoms)     # before the patch: the ASE path relies on MACE's flag
    drv = Driver(tmp_path, atoms, 'nl=torch skin=0.5')
    monkeypatch.setattr(torch.compiler, 'is_compiling', lambda: True)
    e, f, w = drv.run(atoms.positions)
    monkeypatch.undo()
    assert_close(e, e_ref, 1e-10, 'energy')
    assert_close(f, f_ref, 1e-10, 'force')
    assert_close(w, w_ref, 1e-9, 'virial')


def test_edge_budget_follows_the_list(tmp_path, atoms, calc):
    """The budget grows when the list outgrows it and shrinks when most of it would be padding."""
    drv = Driver(tmp_path, atoms, 'nl=torch skin=0.5 edge_margin=0.1')
    drv.run(atoms.positions)
    b = drv.backend
    first = b.edge_budget
    assert b.n_edges <= first <= 1.1 * b.n_edges + 256
    # stretch the crystal in-plane by 50 %: smaller list -> smaller budget
    cell = atoms.cell.array.copy()
    cell[0, 0] *= 1.5
    cell[1, 1] *= 1.5
    stretched = atoms.copy()
    stretched.set_cell(cell, scale_atoms=True)
    b.set_box(tuple(cell.T.reshape(-1).tolist()), *[int(p) for p in atoms.pbc])
    e, f, w = drv.run(stretched.positions)
    assert b.rebuilds == 2 and b.edge_budget < first
    e_ref, f_ref, w_ref = reference(calc, stretched)
    assert_close(e, e_ref, 1e-10, 'energy (stretched)')
    assert_close(f, f_ref, 1e-10, 'force (stretched)')
    # back to the original cell: the list grows beyond the shrunken budget and the budget grows again
    b.set_box(tuple(atoms.cell.array.T.reshape(-1).tolist()), *[int(p) for p in atoms.pbc])
    e, f, w = drv.run(atoms.positions)
    assert b.rebuilds == 3 and b.edge_budget == first
    e_ref, f_ref, w_ref = reference(calc, atoms)
    assert_close(f, f_ref, 1e-10, 'force (restored)')


def test_float32_model_close_to_float64(tmp_path, atoms, calc):
    drv = Driver(tmp_path, atoms, 'nl=torch skin=1.0 dtype=float32')
    e, f, w = drv.run(atoms.positions)
    e_ref, f_ref, w_ref = reference(calc, atoms)
    assert drv.backend.padding_ok
    assert_close(e, e_ref, 5e-3, 'float32 per-atom energy')
    assert_close(f, f_ref, 2e-2, 'float32 force')
    assert_close(w, w_ref, 0.2, 'float32 total virial')


def test_float32_error_does_not_grow_with_the_coordinates(tmp_path, atoms, calc):
    """Edge vectors are formed in float64 before the cast, so a float32 model does not see the absolute
    coordinates: 5000 A along the non-periodic direction (float32 spacing 5e-4 A) changes nothing."""
    rng = np.random.default_rng(5)
    moved = atoms.copy()
    moved.positions = atoms.positions + rng.normal(0.0, 0.04, size=atoms.positions.shape)
    far = moved.copy()
    far.positions = moved.positions + np.array([0.0, 0.0, 5000.0])
    e_ref, f_ref, w_ref = reference(calc, moved)
    near_drv = Driver(tmp_path, atoms, 'nl=torch skin=0.5 dtype=float32')
    e_near, f_near, w_near = near_drv.run(moved.positions)
    far_drv = Driver(tmp_path, atoms, 'nl=torch skin=0.5 dtype=float32')
    e_far, f_far, w_far = far_drv.run(far.positions)
    assert_close(f_near, f_ref, 5e-5, 'float32 force')
    assert_close(f_far, f_ref, 5e-5, 'float32 force, coordinates near 5000 A')
    assert_close(e_far, e_ref, 5e-5, 'float32 per-atom energy, coordinates near 5000 A')
    assert_close(w_far, w_ref, 5e-3, 'float32 total virial, coordinates near 5000 A')


def test_share_radial_option(tmp_path, atoms):
    (tmp_path / 'mace.txt').write_text(f'mace 2 Na Cl {MODEL}\n')
    assert parse_settings(tmp_path / 'mace.txt')[2]['share_radial'] == 'auto'
    assert parse_settings(tmp_path / 'mace.txt')[2]['nl'] == 'alchemiops'
    for value, parsed in (('off', 'off'), ('0', 'off'), ('on', 'on'), ('AUTO', 'auto')):
        (tmp_path / 'mace.txt').write_text(f'mace 2 Na Cl {MODEL} share_radial={value}\n')
        assert parse_settings(tmp_path / 'mace.txt')[2]['share_radial'] == parsed
    (tmp_path / 'mace.txt').write_text(f'mace 2 Na Cl {MODEL} share_radial=maybe\n')
    with pytest.raises(ValueError, match='share_radial'):
        parse_settings(tmp_path / 'mace.txt')
    # the pair-shared path needs the fused cuEquivariance convolution; plain e3nn keeps per-edge weights
    drv = Driver(tmp_path, atoms, 'nl=torch')
    assert drv.backend.share_radial is False


def test_legacy_two_argument_form_and_parse(tmp_path, atoms, monkeypatch):
    (tmp_path / 'mace.txt').write_text('mace 2 Na Cl skin=0.7 graph=off\n')
    symbols, model, opt = parse_settings(tmp_path / 'mace.txt', str(MODEL))
    assert symbols == SYMBOLS and model == MODEL and opt['skin'] == 0.7 and opt['graph'] is False
    monkeypatch.setenv('GPUMD_MACE_SKIN', '0.25')
    monkeypatch.setenv('GPUMD_MACE_DTYPE', 'float32')
    _, _, opt = parse_settings(tmp_path / 'mace.txt', str(MODEL))
    assert opt['skin'] == 0.25 and opt['dtype'] == 'float32'
    monkeypatch.delenv('GPUMD_MACE_SKIN')
    monkeypatch.delenv('GPUMD_MACE_DTYPE')
    # relative model path resolves against the directory of mace.txt
    (tmp_path / 'trained.model').symlink_to(MODEL)
    (tmp_path / 'mace.txt').write_text('mace 2 Na Cl trained.model\n')
    _, model, opt = parse_settings(tmp_path / 'mace.txt')
    assert model == tmp_path / 'trained.model' and opt['dtype'] == 'float64' and opt['graph'] is True
    with pytest.raises(ValueError, match='both'):
        parse_settings(tmp_path / 'mace.txt', str(MODEL))
    (tmp_path / 'mace.txt').write_text('mace 2 Na Cl trained.model bogus=1\n')
    with pytest.raises(ValueError, match='unknown option'):
        parse_settings(tmp_path / 'mace.txt')
    (tmp_path / 'mace.txt').write_text('mace 2 Na Cl\n')
    with pytest.raises(ValueError, match='no model file'):
        parse_settings(tmp_path / 'mace.txt')
    # options alone are not a model path
    (tmp_path / 'mace.txt').write_text('mace 2 Na Cl skin=0.3 graph=off\n')
    with pytest.raises(ValueError, match='no model file'):
        parse_settings(tmp_path / 'mace.txt')


def test_inline_settings_and_run_input_without_settings_file(tmp_path, atoms, calc, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'trained.model').symlink_to(MODEL)
    tokens = ['mace', '2', 'Cl', 'Na', 'trained.model', 'skin=0.2', 'nl=torch']
    symbols, model, opt = parse_settings(tokens)
    assert symbols == ['Cl', 'Na'] and model == tmp_path / 'trained.model'
    assert opt['skin'] == 0.2
    (tmp_path / 'run.in').write_text('# example\npotential ' + ' '.join(tokens) + ' # comment\nrun 1\n')
    assert parse_settings(tmp_path / 'run.in') == (symbols, model, opt)
    backend = MACEBackend(tokens, '', len(atoms), device='cpu')
    types = torch.tensor([symbols.index(s) for s in atoms.get_chemical_symbols()], dtype=torch.int32)
    pos = torch.tensor(atoms.positions.T.copy(), dtype=torch.float64)
    e, f, v = torch.zeros(len(atoms)), torch.zeros_like(pos), torch.zeros((9, len(atoms)))
    backend.set_box(tuple(atoms.cell.array.T.reshape(-1)), *map(int, atoms.pbc))
    backend.compute_tensors(types, pos, e, f, v)
    er, fr, wr = reference(calc, atoms)
    assert_close(e.numpy(), er, 1e-10, 'inline energy')
    assert_close(f.T.numpy(), fr, 1e-10, 'inline force with reordered species')
    assert_close(v.sum(1).numpy()[INVERSE_ORDER].reshape(3, 3), wr, 1e-9, 'inline virial')
    assert not (tmp_path / 'mace.txt').exists()
    with pytest.raises(ValueError, match='unique'):
        parse_settings(['mace', '2', 'Na', 'Na', 'trained.model'])


def test_unknown_species_and_bad_type_are_rejected(tmp_path, atoms):
    (tmp_path / 'mace.txt').write_text(f'mace 2 Na O {MODEL} nl=torch\n')
    with pytest.raises(ValueError, match='not in the model'):
        MACEBackend(str(tmp_path / 'mace.txt'), '', len(atoms), device='cpu')
    drv = Driver(tmp_path, atoms, 'nl=torch')
    drv.types[0] = 5
    with pytest.raises(ValueError, match='outside the species'):
        drv.run(atoms.positions)


def test_audit_file(tmp_path, atoms, monkeypatch):
    monkeypatch.chdir(tmp_path)
    drv = Driver(tmp_path, atoms, 'nl=torch save_steps=0')
    e, f, w = drv.run(atoms.positions)
    data = np.load(tmp_path / 'mace_call_000000.npz')
    assert np.allclose(data['energy'], e) and np.allclose(data['force'], f)
    assert np.allclose(data['virial'].sum(0), w) and int(data['edge_count']) == drv.backend.n_edges
