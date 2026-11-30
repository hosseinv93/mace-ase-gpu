#!/usr/bin/env python
"""Molecular dynamics of an example directory with FastMACE and GPUDynamics.

    env/bin/python examples/md.py examples/nacl                      (from the repository directory)
    env/bin/python examples/md.py examples/water --dt 0.5
    env/bin/python examples/md.py my_system --thermostat langevin --steps 100000

The directory must hold model.xyz (any format ASE reads) and trained.model. Velocities start
from a Maxwell-Boltzmann distribution at --temperature. md.log and md.traj are written into the
directory. The first run compiles kernels for a few minutes; later runs reuse the cache in
.torchinductor_cache/ of the repository.

SPDX-License-Identifier: LGPL-3.0-or-later
"""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', str(ROOT / '.torchinductor_cache'))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from ase import units  # noqa: E402
from ase.io import read  # noqa: E402
from ase.io.trajectory import Trajectory  # noqa: E402
from ase.md import MDLogger  # noqa: E402
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary  # noqa: E402

from fastmace_ase import FastMACE, GPUDynamics  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('directory', type=Path, help='holds model.xyz and trained.model')
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--dt', type=float, default=1.0, help='time step [fs] (default 1.0)')
    p.add_argument('--temperature', type=float, default=300.0, help='initial and thermostat temperature [K]')
    p.add_argument('--thermostat', choices=['nve', 'langevin', 'berendsen'], default='nve')
    p.add_argument('--friction', type=float, default=0.01, help='Langevin friction [1/fs]')
    p.add_argument('--taut', type=float, default=100.0, help='Berendsen time constant [fs]')
    p.add_argument('--dtype', choices=['float64', 'float32'], default='float64')
    p.add_argument('--log-every', type=int, default=50)
    p.add_argument('--traj-every', type=int, default=500)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()

    d = a.directory.resolve()
    for name in ('model.xyz', 'trained.model'):
        if not (d / name).exists():
            p.error(f'{d / name} not found')
    atoms = read(d / 'model.xyz')
    MaxwellBoltzmannDistribution(atoms, temperature_K=a.temperature, rng=np.random.default_rng(a.seed))
    Stationary(atoms)
    calc = FastMACE(d / 'trained.model', dtype=a.dtype)
    dyn = GPUDynamics(atoms, calc, timestep=a.dt * units.fs, thermostat=a.thermostat,
                      temperature_K=a.temperature, friction=a.friction / units.fs, taut=a.taut * units.fs,
                      seed=a.seed)
    dyn.attach(MDLogger(dyn, atoms, str(d / 'md.log'), header=True, stress=False, mode='w'), interval=a.log_every)
    traj = Trajectory(d / 'md.traj', 'w', atoms)
    dyn.attach(traj.write, interval=a.traj_every)
    dyn.run(a.steps)
    traj.close()
    print(f'Finished {a.steps} steps: T = {atoms.get_temperature():.1f} K, '
          f'E_pot = {atoms.get_potential_energy() / len(atoms):.4f} eV/atom; log in {d / "md.log"}')


if __name__ == '__main__':
    main()
