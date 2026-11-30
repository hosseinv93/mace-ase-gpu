"""ASE interface on the CPU with the example model: python -m pytest tests/test_ase_cpu.py -q

FastMACE is compared with mace.calculators.MACECalculator, and GPUDynamics with ASE's own
integrators driven by MACECalculator, step for step.
"""
from pathlib import Path
import sys

import numpy as np
import pytest
from ase import Atoms, units
from ase.constraints import FixAtoms
from ase.io import read
from ase.io.trajectory import Trajectory
from ase.md.nvtberendsen import NVTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.verlet import VelocityVerlet

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastmace_ase import FastMACE, GPUDynamics  # noqa: E402

MODEL = ROOT / 'examples' / 'nacl' / 'trained.model'


@pytest.fixture(scope='module')
def slab():
    a = read(ROOT / 'examples' / 'nacl' / 'model.xyz')
    a.pbc = [True, True, False]     # mixed periodicity, as the earlier slab example
    a.cell[2, 2] += 20.0
    return a


@pytest.fixture(scope='module')
def cluster(slab):
    center = slab.positions.mean(0)
    keep = np.linalg.norm(slab.positions - center, axis=1) < 5.0
    return Atoms(symbols=np.array(slab.get_chemical_symbols())[keep], positions=slab.positions[keep], pbc=False)


@pytest.fixture(scope='module')
def mace_calc():
    from mace.calculators import MACECalculator
    return MACECalculator(model_paths=str(MODEL), device='cpu', default_dtype='float64')


def fast_calc(**kwargs):
    return FastMACE(str(MODEL), device='cpu', nl='torch', skin=0.5, **kwargs)


def thermal(atoms, seed=0, temperature_K=300):
    a = atoms.copy()
    MaxwellBoltzmannDistribution(a, temperature_K=temperature_K, rng=np.random.default_rng(seed))
    return a


def assert_close(got, want, tol, what):
    err = float(np.abs(np.asarray(got) - np.asarray(want)).max())
    assert err < tol, f'{what}: max deviation {err:.3e} > {tol:.1e}'


def test_calculator_matches_macecalculator(slab, mace_calc):
    a, b = slab.copy(), slab.copy()
    a.calc, b.calc = mace_calc, fast_calc()
    assert_close(b.get_potential_energy(), a.get_potential_energy(), 1e-9, 'energy')
    assert_close(b.get_potential_energies(), a.get_potential_energies(), 1e-10, 'energies')
    assert_close(b.get_forces(), a.get_forces(), 1e-10, 'forces')
    # stress: compare on a fully periodic copy, where MACECalculator's volume normalisation is the ASE one
    a3, b3 = slab.copy(), slab.copy()
    a3.pbc = b3.pbc = [True, True, True]
    a3.calc, b3.calc = mace_calc, fast_calc()
    assert_close(b3.get_stress(), a3.get_stress(), 1e-12, 'stress (voigt)')
    assert b.calc.backend.calls == 1   # energy, energies and forces came from one evaluation


def test_molecule_without_cell(cluster, mace_calc):
    a, b = cluster.copy(), cluster.copy()
    a.calc, b.calc = mace_calc, fast_calc()
    assert_close(b.get_potential_energy(), a.get_potential_energy(), 1e-9, 'cluster energy')
    assert_close(b.get_forces(), a.get_forces(), 1e-10, 'cluster forces')
    with pytest.raises(Exception):
        b.get_stress()


def test_calculator_rebuilds_for_a_new_system(slab, cluster, mace_calc):
    calc = fast_calc()
    a = slab.copy()
    a.calc = calc
    a.get_forces()
    first_backend = calc.backend
    c = cluster.copy()
    c.calc = calc
    ref = cluster.copy()
    ref.calc = mace_calc
    assert_close(c.get_forces(), ref.get_forces(), 1e-10, 'forces after rebuilding for another system')
    assert calc.backend is not first_backend and calc.backend.n == len(cluster)


def test_velocity_verlet_matches_ase(slab, mace_calc):
    dt, steps = 0.5 * units.fs, 4
    ref = thermal(slab)
    ref.calc = mace_calc
    VelocityVerlet(ref, dt).run(steps)
    # FastMACE inside ASE's own integrator
    a = thermal(slab)
    a.calc = fast_calc()
    VelocityVerlet(a, dt).run(steps)
    assert_close(a.positions, ref.positions, 1e-9, 'positions (FastMACE in ASE VelocityVerlet)')
    assert_close(a.get_momenta(), ref.get_momenta(), 1e-9, 'momenta (FastMACE in ASE VelocityVerlet)')
    # GPU-resident integrator
    b = thermal(slab)
    dyn = GPUDynamics(b, fast_calc(), dt)
    dyn.run(steps)
    assert_close(b.positions, ref.positions, 1e-9, 'positions (GPUDynamics NVE)')
    assert_close(b.get_momenta(), ref.get_momenta(), 1e-9, 'momenta (GPUDynamics NVE)')
    assert_close(b.get_forces(), ref.get_forces(), 1e-9, 'forces cached after run')
    assert dyn.nsteps == steps and abs(dyn.get_time() - steps * dt) < 1e-15


def test_fixed_atoms_match_ase(slab, mace_calc):
    dt, steps, fixed = 0.5 * units.fs, 3, [0, 1, 2, 50]
    ref = thermal(slab, seed=3)
    ref.set_constraint(FixAtoms(indices=fixed))
    ref.calc = mace_calc
    VelocityVerlet(ref, dt).run(steps)
    b = thermal(slab, seed=3)
    b.set_constraint(FixAtoms(indices=fixed))
    dyn = GPUDynamics(b, fast_calc(), dt)
    dyn.run(steps)
    assert_close(b.positions, ref.positions, 1e-9, 'positions with FixAtoms')
    assert_close(b.positions[fixed], slab.positions[fixed], 0.0 + 1e-15, 'fixed atoms did not move')
    assert_close(b.get_momenta(), ref.get_momenta(), 1e-9, 'momenta with FixAtoms')
    assert np.all(b.get_forces()[fixed] == 0.0)
    calls = dyn.calc.backend.calls
    assert_close(b.get_forces(apply_constraint=False), ref.get_forces(apply_constraint=False),
                 1e-9, 'physical cached forces including fixed atoms')
    assert dyn.calc.backend.calls == calls


def test_berendsen_matches_ase(slab, mace_calc):
    dt, steps = 0.5 * units.fs, 3
    ref = thermal(slab, seed=5, temperature_K=200)
    ref.calc = mace_calc
    NVTBerendsen(ref, dt, temperature_K=600, taut=20 * units.fs, fixcm=True).run(steps)
    b = thermal(slab, seed=5, temperature_K=200)
    GPUDynamics(b, fast_calc(), dt, thermostat='berendsen', temperature_K=600, taut=20 * units.fs,
                fix_com=True).run(steps)
    assert_close(b.positions, ref.positions, 1e-9, 'positions (Berendsen)')
    assert_close(b.get_momenta(), ref.get_momenta(), 1e-9, 'momenta (Berendsen)')


def test_langevin_runs_reproducibly(slab):
    dt, steps, fixed = 0.5 * units.fs, 3, [7, 8]

    def run(seed):
        a = thermal(slab, seed=1)
        a.set_constraint(FixAtoms(indices=fixed))
        GPUDynamics(a, fast_calc(), dt, thermostat='langevin', temperature_K=300, friction=0.02 / units.fs,
                    seed=seed).run(steps)
        return a

    a, b, c = run(11), run(11), run(12)
    assert np.all(np.isfinite(a.positions)) and np.all(np.isfinite(a.get_momenta()))
    assert np.array_equal(a.positions, b.positions) and not np.array_equal(a.positions, c.positions)
    assert_close(a.positions[fixed], slab.positions[fixed], 1e-15, 'fixed atoms under Langevin')
    assert 50 < a.get_temperature() < 1000


def test_observers_trajectory_and_cached_results(slab, tmp_path):
    a = thermal(slab)
    calc = fast_calc()
    dyn = GPUDynamics(a, calc, 0.5 * units.fs)
    seen = []
    dyn.attach(lambda: seen.append(dyn.nsteps), interval=2)
    traj = Trajectory(tmp_path / 'md.traj', 'w', a)
    dyn.attach(traj.write, interval=2)
    dyn.run(2)
    dyn.run(2)
    traj.close()
    assert seen == [0, 2, 4]
    frames = read(tmp_path / 'md.traj', index=':')
    assert len(frames) == 3 and frames[-1].get_potential_energy() == a.get_potential_energy()
    calls = calc.backend.calls
    a.get_potential_energy()
    a.get_forces()
    assert calc.backend.calls == calls          # synchronised results are served from the cache
    assert_close(frames[-1].get_forces(), a.get_forces(), 0.0 + 1e-15, 'trajectory forces')


def test_mdlogger_compatible(slab, tmp_path):
    from ase.md import MDLogger
    a = thermal(slab)
    dyn = GPUDynamics(a, fast_calc(), 0.5 * units.fs)
    dyn.attach(MDLogger(dyn, a, str(tmp_path / 'md.log'), header=True, stress=False, mode='w'), interval=1)
    dyn.run(2)
    lines = [line for line in (tmp_path / 'md.log').read_text().splitlines() if line.strip()]
    assert len(lines) == 4 and lines[0].startswith('Time')    # header + steps 0, 1, 2
    assert abs(float(lines[-1].split()[0]) - 2 * 0.5e-3) < 1e-12   # time column in ps


def test_argument_validation(slab):
    with pytest.raises(FileNotFoundError):
        FastMACE('missing.model', device='cpu')
    with pytest.raises(ValueError, match='not in species'):
        a = slab.copy()
        a.calc = fast_calc(species=['Na'])
        a.get_forces()
    with pytest.raises(ValueError, match='temperature_K'):
        GPUDynamics(slab.copy(), fast_calc(), 1.0, thermostat='langevin', friction=0.01)
    with pytest.raises(TypeError):
        GPUDynamics(slab.copy(), object(), 1.0)
