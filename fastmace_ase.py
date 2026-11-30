"""Fast MACE for ASE: a drop-in calculator and GPU-resident molecular dynamics.

SPDX-License-Identifier: LGPL-3.0-or-later

Both classes run on ``gpumd_mace_fast.MACEBackend``, the engine of mace-gpumd-interface: the
model, the Verlet neighbour list, the padded edge buffers and the CUDA graph live on the GPU
and persist between calls. ``mace.calculators.MACECalculator`` instead rebuilds the neighbour
list on the CPU, assembles and uploads a new batch, runs hundreds of eager kernels plus a second
backward pass for the stress, and copies everything back on every call.

``FastMACE`` keeps ASE's interface (energy, energies, forces, stress) and only moves positions
in and energies/forces out per call. ``GPUDynamics`` goes further: positions and velocities stay
on the GPU and the ``Atoms`` object is updated only when you log or write a trajectory, so even
small systems are no longer bound by the per-step Python round trip.

    from fastmace_ase import FastMACE, GPUDynamics
    atoms.calc = FastMACE('trained.model')                  # drop-in: atoms.get_forces(), optimizers, ASE MD
    dyn = GPUDynamics(atoms, atoms.calc, timestep=0.5 * units.fs, thermostat='langevin',
                      temperature_K=300, friction=0.01 / units.fs)
    dyn.attach(Trajectory('md.traj', 'w', atoms).write, interval=100)
    dyn.run(100000)

The integrators reproduce ASE's VelocityVerlet, Langevin (Vanden-Eijnden/Ciccotti, ASE's
coefficients, fix_com) and NVTBerendsen update formulas step for step; FixAtoms constraints are
honoured. Results are identical to MACECalculator to numerical precision in float64; see
``tests/test_ase_cpu.py``.
"""
from pathlib import Path
import numpy as np
import torch
from ase import units
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes
from ase.constraints import FixAtoms
from ase.data import atomic_numbers
from ase.stress import full_3x3_to_voigt_6_stress

from gpumd_mace_fast import MACEBackend, _VIRIAL_ORDER

_INVERSE_ORDER = np.argsort(_VIRIAL_ORDER)


def _effective_cell(atoms, margin):
    """ASE cells may have zero vectors along non-periodic directions; the backend needs a full box.

    Non-periodic directions are never wrapped and never enter the image search, so any
    non-degenerate vector works there. Periodic directions are left untouched.
    """
    cell = np.array(atoms.cell.array, dtype=np.float64)
    pbc = [bool(p) for p in atoms.pbc]
    if abs(np.linalg.det(cell)) > 1e-12:
        return cell, pbc
    positions = atoms.positions
    for k in range(3):
        if np.linalg.norm(cell[k]) < 1e-12:
            if pbc[k]:
                raise ValueError(f'periodic direction {k} has a zero cell vector')
            extent = positions[:, k].max() - positions[:, k].min() if len(positions) else 0.0
            cell[k] = 0.0
            cell[k, k] = extent + 2.0 * margin + 1.0
    if abs(np.linalg.det(cell)) <= 1e-12:
        raise ValueError('cannot construct a non-singular cell for this structure')
    return cell, pbc


class FastMACE(Calculator):
    """ASE calculator on the GPU-resident MACE backend shared with mace-gpumd-interface.

    model:    path to the trained MACE .model file (trusted; it is a pickled PyTorch object)
    species:  chemical symbols to map to type indices; default: the elements of the first Atoms object
    device:   'cuda' (default when available) or 'cpu'
    dtype, graph, compile, skin, edge_margin, nl, accel: backend options (see gpumd_mace_fast.py)
    options:  dict of further backend key=value options, e.g. {'check_every': 50}

    The atom count and chemical identities are fixed per backend; when they change between calls
    the backend is rebuilt (model reload and, with compile, recompilation), so keep one calculator
    per structure type for speed.
    """

    implemented_properties = ['energy', 'free_energy', 'energies', 'forces', 'stress']

    def __init__(self, model, species=None, device=None, dtype='float64', graph=True, compile='default',
                 skin=0.2, edge_margin=0.05, nl='alchemiops', accel='cueq', options=None, **kwargs):
        super().__init__(**kwargs)
        self.model_path = Path(model).expanduser().resolve()
        if not self.model_path.exists():
            raise FileNotFoundError(f'MACE model file not found: {model}')
        self.species = list(species) if species else None
        self.device = torch.device(device) if device is not None else torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        opts = {'dtype': dtype, 'graph': 'on' if graph else 'off', 'compile': compile, 'skin': skin,
                'edge_margin': edge_margin, 'nl': nl, 'accel': accel}
        opts.update(options or {})
        self._option_tokens = [f'{k}={v}' for k, v in opts.items()]
        self.backend = None
        self._numbers = None
        self._box = None

    # ---------------------------------------------------------------- setup
    def _setup(self, atoms):
        symbols = atoms.get_chemical_symbols()
        species = self.species or sorted(set(symbols), key=lambda s: atomic_numbers[s])
        missing = sorted(set(symbols) - set(species), key=lambda s: atomic_numbers[s])
        if missing:
            raise ValueError(f'elements {missing} are not in species={species}')
        tokens = ['mace', str(len(species)), *species, str(self.model_path), *self._option_tokens]
        n = len(atoms)
        self.backend = MACEBackend(tokens, '', n, device=self.device, guard_run_in=False)
        self.active_species = species
        dev, f64 = self.device, torch.float64
        self._types = torch.tensor([species.index(s) for s in symbols], dtype=torch.int32, device=dev)
        self._pos = torch.zeros((3, n), dtype=f64, device=dev)
        self._e = torch.zeros(n, dtype=f64, device=dev)
        self._f = torch.zeros((3, n), dtype=f64, device=dev)
        self._v = torch.zeros((9, n), dtype=f64, device=dev)
        pin = self.device.type == 'cuda'
        self._host_pos = torch.zeros((3, n), dtype=f64, pin_memory=pin)
        self._host_e = torch.zeros(n, dtype=f64, pin_memory=pin)
        self._host_f = torch.zeros((3, n), dtype=f64, pin_memory=pin)
        self._host_w = torch.zeros(9, dtype=f64, pin_memory=pin)
        self._numbers = atoms.numbers.copy()
        self._box = None

    def _update_box(self, atoms):
        cell, pbc = _effective_cell(atoms, self.backend.cutoff + self.backend.skin)
        key = (cell.tobytes(), tuple(pbc))
        if key != self._box:
            self.backend.set_box(tuple(cell.T.reshape(-1).tolist()), *[int(p) for p in pbc])
            self._box = key

    # ------------------------------------------------------------ evaluation
    def calculate(self, atoms=None, properties=('energy',), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        if self.backend is None or len(atoms) != self.backend.n or not np.array_equal(atoms.numbers, self._numbers):
            self._setup(atoms)
        self._update_box(atoms)
        self._host_pos.numpy()[:] = atoms.positions.T
        self._pos.copy_(self._host_pos, non_blocking=True)
        self.backend.compute_tensors(self._types, self._pos, self._e, self._f, self._v)
        self._host_e.copy_(self._e, non_blocking=True)
        self._host_f.copy_(self._f, non_blocking=True)
        self._host_w.copy_(self._v.sum(1), non_blocking=True)
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        energies = self._host_e.numpy().copy()
        self.results = {'energy': float(energies.sum()), 'free_energy': float(energies.sum()),
                        'energies': energies, 'forces': self._host_f.numpy().T.copy()}
        if atoms.cell.rank == 3:
            # GPUMD/MACE virial W = -dE/d(strain); ASE stress = (1/V) dE/d(strain) = -W/V
            virial = self._host_w.numpy()[_INVERSE_ORDER].reshape(3, 3)
            self.results['stress'] = full_3x3_to_voigt_6_stress(-virial / atoms.get_volume())
        elif 'stress' in properties:
            raise PropertyNotImplementedError('stress needs a cell with three non-zero vectors')

    # --------------------------------------------------------------- helpers
    def device_buffers(self):
        """(types, positions(3,N), energies(N), forces(3,N), virials(9,N)) on the device, GPUMD layout."""
        return self._types, self._pos, self._e, self._f, self._v


class GPUDynamics:
    """Velocity-Verlet MD with the state on the GPU; NVE, Langevin or Berendsen.

    atoms:          ASE Atoms with masses, positions, optional velocities and FixAtoms constraints
    calc:           a FastMACE instance (it becomes atoms.calc)
    timestep:       in ASE time units (e.g. 0.5 * units.fs)
    thermostat:     None/'nve', 'langevin' (temperature_K, friction in 1/ASE-time) or
                    'berendsen' (temperature_K, taut in ASE time)
    fix_com:        remove the centre-of-mass drift of the random terms (Langevin) or momenta
                    (Berendsen), as ASE does by default
    seed:           seed of the Langevin noise

    ``run(steps)`` advances the trajectory; functions attached with ``attach(fn, interval)`` are
    called with the Atoms object synchronised (positions, velocities, cached energy and forces),
    so ``Trajectory.write`` and ``MDLogger`` work unchanged. The update formulas are those of
    ase.md.VelocityVerlet, ase.md.Langevin and ase.md.NVTBerendsen.
    """

    def __init__(self, atoms, calc, timestep, thermostat=None, temperature_K=None, friction=None, taut=None,
                 fix_com=True, seed=None):
        if not isinstance(calc, FastMACE):
            raise TypeError('GPUDynamics needs a FastMACE calculator')
        self.atoms, self.calc, self.dt = atoms, calc, float(timestep)
        atoms.calc = calc
        self.thermostat = (thermostat or 'nve').lower()
        if self.thermostat not in ('nve', 'langevin', 'berendsen'):
            raise ValueError("thermostat must be None, 'nve', 'langevin' or 'berendsen'")
        if self.thermostat != 'nve' and temperature_K is None:
            raise ValueError('temperature_K is required for a thermostat')
        if self.thermostat == 'langevin' and friction is None:
            raise ValueError('friction (1/ASE time) is required for langevin')
        if self.thermostat == 'berendsen' and taut is None:
            raise ValueError('taut (ASE time) is required for berendsen')
        self.temperature_K, self.friction, self.taut, self.fix_com = temperature_K, friction, taut, fix_com
        for constraint in atoms.constraints:
            if not isinstance(constraint, FixAtoms):
                raise NotImplementedError('only FixAtoms constraints are supported on the GPU')
        # one force evaluation through the calculator sets up the backend and its buffers
        calc.get_forces(atoms)
        dev, f64 = calc.device, torch.float64
        self.types, self.pos, self.e, self.f, self.v = calc.device_buffers()
        self.r = self.pos.T                                  # (N,3) view of the backend's position buffer
        self.forces = self.f.T                               # (N,3) view of the backend's force buffer
        n = len(atoms)
        self.mass = torch.tensor(atoms.get_masses(), dtype=f64, device=dev).reshape(n, 1)
        free = np.ones(n, dtype=bool)
        for constraint in atoms.constraints:
            free[constraint.index] = False
        self.free = torch.tensor(free, dtype=f64, device=dev).reshape(n, 1)
        self.n_free = int(free.sum())
        self.vel = torch.tensor(atoms.get_velocities(), dtype=f64, device=dev) * self.free
        self.rng = torch.Generator(device=dev)
        self.rng.manual_seed(int(seed) if seed is not None else int(np.random.SeedSequence().entropy % (2 ** 63)))
        self.nsteps = 0
        self.observers = []
        if self.thermostat == 'langevin':
            self._langevin_coefficients()

    # ------------------------------------------------------------ ASE-like API
    def attach(self, function, interval=1, *args, **kwargs):
        self.observers.append((function, int(interval), args, kwargs))

    def get_time(self):
        return self.nsteps * self.dt

    def get_number_of_steps(self):
        return self.nsteps

    def run(self, steps):
        if self.nsteps == 0:
            self._call_observers(force=True)
        for _ in range(int(steps)):
            self._step()
            self.nsteps += 1
            self._call_observers()
        self.sync()
        return True

    def sync(self):
        """Copy positions, velocities and the cached energy/forces into the Atoms object."""
        atoms = self.atoms
        if self.calc.device.type == 'cuda':
            torch.cuda.synchronize()
        atoms.set_positions(self.r.cpu().numpy(), apply_constraint=False)
        atoms.set_velocities((self.vel * self.free).cpu().numpy())
        energies = self.e.cpu().numpy().copy()
        # Cache physical forces; ASE applies FixAtoms when get_forces() is called.
        forces = self.forces.cpu().numpy().copy()
        results = {'energy': float(energies.sum()), 'free_energy': float(energies.sum()),
                   'energies': energies, 'forces': forces}
        if atoms.cell.rank == 3:
            virial = self.v.sum(1).cpu().numpy()[_INVERSE_ORDER].reshape(3, 3)
            results['stress'] = full_3x3_to_voigt_6_stress(-virial / atoms.get_volume())
        self.calc.results = results
        self.calc.atoms = atoms.copy()           # mark the cache as valid for this configuration

    def _call_observers(self, force=False):
        due = [(fn, args, kwargs) for fn, interval, args, kwargs in self.observers
               if force or (interval > 0 and self.nsteps % interval == 0)]
        if due:
            self.sync()
            for fn, args, kwargs in due:
                fn(*args, **kwargs)

    # ---------------------------------------------------------------- physics
    def _forces(self):
        self.calc.backend.compute_tensors(self.types, self.pos, self.e, self.f, self.v)

    def _temperature(self):
        """Instantaneous temperature on the device (ASE convention: 3 degrees of freedom per free atom)."""
        kinetic = 0.5 * (self.mass * self.vel * self.vel * self.free).sum()
        return 2.0 * kinetic / (3.0 * self.n_free * units.kB)

    def _langevin_coefficients(self):
        dt, fr, T = self.dt, float(self.friction), float(self.temperature_K) * units.kB
        sigma = torch.sqrt(2.0 * T * fr / self.mass)
        self.c1 = dt / 2.0 - dt * dt * fr / 8.0
        self.c2 = dt * fr / 2.0 - dt * dt * fr * fr / 8.0
        self.c3 = np.sqrt(dt) * sigma / 2.0 - dt ** 1.5 * fr * sigma / 8.0
        self.c5 = dt ** 1.5 * sigma / (2.0 * np.sqrt(3.0))
        self.c4 = fr / 2.0 * self.c5

    def _step(self):
        # No torch.no_grad() here: the force evaluation needs autograd for the edge-force gradient, and
        # the integrator tensors do not require grad, so nothing is recorded for them anyway.
        dt, m, free = self.dt, self.mass, self.free
        if self.thermostat == 'nve':
            self.vel += 0.5 * dt * self.forces / m * free
            self.r += dt * self.vel * free
            self._forces()
            self.vel += 0.5 * dt * self.forces / m * free
        elif self.thermostat == 'berendsen':
            # ase.md.NVTBerendsen: scale momenta, then one velocity-Verlet step (fix_com removes the mean momentum)
            factor = torch.sqrt(1.0 + (self.temperature_K / self._temperature() - 1.0) * (dt / self.taut))
            self.vel *= torch.clamp(factor, 0.9, 1.1)
            p = m * self.vel + 0.5 * dt * self.forces * free
            if self.fix_com:
                p -= p.sum(0) / p.shape[0]
            self.r += dt * p / m * free
            self._forces()
            self.vel = (p + 0.5 * dt * self.forces * free) / m * free
        else:
            # ase.md.Langevin (Vanden-Eijnden & Ciccotti), same coefficients and centre-of-mass handling
            n = self.r.shape[0]
            xi = torch.randn(self.r.shape, generator=self.rng, device=self.r.device, dtype=torch.float64)
            eta = torch.randn(self.r.shape, generator=self.rng, device=self.r.device, dtype=torch.float64)
            rnd_pos = self.c5 * eta
            rnd_vel = self.c3 * xi - self.c4 * eta
            if self.fix_com:
                factor = np.sqrt(n / (n - 1.0))
                rnd_pos = (rnd_pos - rnd_pos.sum(0) / n) * factor
                rnd_vel = (rnd_vel - (rnd_vel * m).sum(0) / (m * n)) * factor
            self.vel += (self.c1 * self.forces / m - self.c2 * self.vel + rnd_vel) * free
            self.r += (dt * self.vel + rnd_pos) * free
            self._forces()
            self.vel += (self.c1 * self.forces / m - self.c2 * self.vel + rnd_vel) * free
