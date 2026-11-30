"""ASE interface on the GPU with the example model: python -m pytest tests/test_ase_cuda.py -q

FastMACE with the CUDA graph (and pair-shared radial weights) is compared with
mace.calculators.MACECalculator on the same GPU, and GPUDynamics with ase.md.VelocityVerlet driven
by MACECalculator. Compilation is off to keep the test short; tools/benchmark_ase.py covers it.
"""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from ase import units
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.verlet import VelocityVerlet

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastmace_ase import FastMACE, GPUDynamics  # noqa: E402

MODEL = ROOT / 'examples' / 'nacl' / 'trained.model'
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


@pytest.fixture(scope='module')
def atoms():
    a = read(ROOT / 'examples' / 'nacl' / 'model.xyz') * (2, 1, 1)
    a.positions += np.random.default_rng(7).normal(0.0, 0.05, size=a.positions.shape)
    return a


@pytest.fixture(scope='module')
def mace_calc():
    from mace.calculators import MACECalculator
    return MACECalculator(model_paths=str(MODEL), device='cuda', default_dtype='float64')


def assert_close(got, want, tol, what):
    err = float(np.abs(np.asarray(got) - np.asarray(want)).max())
    assert err < tol, f'{what}: max deviation {err:.3e} > {tol:.1e}'


@pytest.mark.parametrize('share_radial', ['off', 'on'])
def test_calculator_matches_mace_on_gpu(atoms, mace_calc, share_radial):
    pytest.importorskip('cuequivariance_torch')
    ref = atoms.copy()
    ref.calc = mace_calc
    fast = atoms.copy()
    fast.calc = FastMACE(MODEL, compile='off', options={'share_radial': share_radial})
    # The reference runs e3nn kernels, FastMACE cuEquivariance ones: float64 rounding differs by ~2e-9 eV/A.
    for _ in range(2):           # the second call replays the captured graph
        assert_close(fast.get_potential_energies(), ref.get_potential_energies(), 1e-9, 'energies')
        assert_close(fast.get_forces(), ref.get_forces(), 1e-8, 'forces')
        assert_close(fast.get_stress(), ref.get_stress(), 1e-9, 'stress')
        fast.positions += 0.01
        ref.positions += 0.01
    backend = fast.calc.backend
    assert backend.graph is not None and backend.nl_name == 'alchemiops'
    assert backend.share_radial is (share_radial == 'on')


def test_gpu_dynamics_matches_velocity_verlet(atoms, mace_calc):
    pytest.importorskip('cuequivariance_torch')
    start = atoms.copy()
    MaxwellBoltzmannDistribution(start, temperature_K=600, rng=np.random.default_rng(3))
    ref = start.copy()
    ref.calc = mace_calc
    VelocityVerlet(ref, timestep=1.0 * units.fs).run(30)
    fast = start.copy()
    dyn = GPUDynamics(fast, FastMACE(MODEL, compile='off'), timestep=1.0 * units.fs)
    dyn.run(30)
    assert_close(fast.positions, ref.positions, 1e-9, 'positions after 30 steps')
    assert_close(fast.get_velocities(), ref.get_velocities(), 1e-9, 'velocities after 30 steps')
    assert_close(fast.get_forces(), ref.get_forces(), 1e-8, 'forces after 30 steps')
