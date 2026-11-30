#!/usr/bin/env python
"""Compare ASE MACE, FastMACE and GPUDynamics in separate processes.

SPDX-License-Identifier: LGPL-3.0-or-later

Float64, identical initial velocities, real MD motion and neighbour-list rebuilds.
The CUDA reference explicitly enables cuEquivariance; CPU uses ordinary MACE.
Loading/compilation is recorded separately from steady-state timing.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from ase import units
from ase.constraints import FixAtoms
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.verlet import VelocityVerlet

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastmace_ase import FastMACE, GPUDynamics  # noqa: E402


def synchronize(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def snapshot(atoms, calc, fast):
    result = dict(positions=atoms.positions.copy(), momenta=atoms.get_momenta(),
                  energy_eV=np.array(atoms.get_potential_energy()),
                  atomic_energy_eV=atoms.get_potential_energies(),
                  forces_eV_A=atoms.get_forces(apply_constraint=False),
                  kinetic_eV=np.array(atoms.get_kinetic_energy()))
    if atoms.cell.rank == 3:
        stress = atoms.get_stress(voigt=False)
        if fast:
            volume = atoms.get_volume()
        else:
            # MACE expands nonperiodic cell vectors internally. Compare physical
            # virials before normalizing both methods by the same ASE volume.
            cell = calc._atoms_to_batch(atoms)['cell'].reshape(-1, 3, 3)[0]
            volume = float(torch.linalg.det(cell).abs())
        result['virial_eV'] = -stress * volume
    if not all(np.isfinite(v).all() for v in result.values()):
        raise RuntimeError('Non-finite trajectory snapshot')
    return result


def run_case(args, output):
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    atoms = read(args.structure)
    if 'mass' in atoms.arrays:
        atoms.set_masses(atoms.arrays['mass'])
    if args.fixed_group is not None:
        groups = atoms.arrays.get('group')
        if groups is None:
            raise ValueError('--fixed-group needs a group array in the structure')
        labels = groups[:, 0] if groups.ndim == 2 else groups
        atoms.set_constraint([*atoms.constraints, FixAtoms(mask=labels == args.fixed_group)])
    MaxwellBoltzmannDistribution(atoms, temperature_K=args.temperature,
                                rng=np.random.default_rng(args.seed))
    fixed = sorted({int(i) for c in atoms.constraints if isinstance(c, FixAtoms) for i in c.index})
    fast = args.method != 'reference'
    cueq = args.reference_accel == 'cueq' or (
        args.reference_accel == 'auto' and torch.device(args.device).type == 'cuda')
    start = time.perf_counter()
    if fast:
        # Passing options as backend tokens preserves graph=off and other string
        # settings; treating the string 'off' as a Python bool would enable it.
        calc = FastMACE(args.model, device=args.device, options=dict(kv.split('=', 1) for kv in args.settings))
    else:
        from mace.calculators import MACECalculator
        calc = MACECalculator(model_paths=args.model, device=args.device,
                              default_dtype='float64', enable_cueq=cueq)
    atoms.calc = calc
    atoms.get_forces()
    synchronize(args.device)
    setup = time.perf_counter() - start
    dyn = GPUDynamics(atoms, calc, args.dt * units.fs) if args.method == 'gpu' else VelocityVerlet(atoms, args.dt * units.fs)
    frames = {'initial': snapshot(atoms, calc, fast)}
    dyn.run(args.check)
    frames['check'] = snapshot(atoms, calc, fast)
    dyn.run(args.warmup)
    synchronize(args.device)
    frames['warm'] = snapshot(atoms, calc, fast)
    counters = {k: getattr(calc.backend, k) for k in ['calls', 'rebuilds', 'recaptures']} if fast else {}
    times = []
    for i in range(args.blocks):
        synchronize(args.device)
        before = time.perf_counter()
        dyn.run(args.steps)
        synchronize(args.device)
        times.append(1000 * (time.perf_counter() - before) / args.steps)
        frames[f'block_{i + 1}'] = snapshot(atoms, calc, fast)
        print(f'{args.method} block {i + 1}: {times[-1]:.3f} ms/step', flush=True)
    e0 = float(frames['initial']['energy_eV'] + frames['initial']['kinetic_eV'])
    result = dict(method=args.method, atoms=len(atoms), device=args.device,
                  reference_accel=('cueq' if cueq else 'none') if not fast else None,
                  settings=args.settings, seed=args.seed, dt_fs=args.dt,
                  check_steps=args.check, warmup_steps=args.warmup,
                  timed_steps_per_block=args.steps, blocks=args.blocks,
                  setup_seconds=setup, ms_per_step=times, median_ms_per_step=float(np.median(times)),
                  model_sha256=hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
                  structure_sha256=hashlib.sha256(Path(args.structure).read_bytes()).hexdigest(),
                  torch=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(args.device) if torch.device(args.device).type == 'cuda' else None,
                  fixed_atoms=len(fixed),
                  max_fixed_displacement_A=float(np.max(abs(atoms.positions[fixed] - frames['initial']['positions'][fixed]))) if fixed else 0.,
                  sampled_max_NVE_excursion_meV_atom=1000 * max(abs(float(f['energy_eV'] + f['kinetic_eV']) - e0) for f in frames.values()) / len(atoms))
    if fast:
        result['backend'] = dict(graph_active=calc.backend.use_graph,
                                 graph_captured=calc.backend.graph is not None,
                                 neighbour_list=calc.backend.nl_name,
                                 dtype=calc.backend.opt['dtype'], compile=calc.backend.opt['compile'],
                                 timed={k: getattr(calc.backend, k) - v for k, v in counters.items()})
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'snapshots.npz', **{f'{phase}__{k}': v for phase, frame in frames.items() for k, v in frame.items()})
    (output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def compare(root, methods, args):
    info = {m: json.loads((root / m / 'result.json').read_text()) for m in methods}
    base = methods[0]
    comparisons = {}
    for method in methods[1:]:
        with np.load(root / base / 'snapshots.npz') as a, np.load(root / method / 'snapshots.npz') as b:
            errors = {}
            for phase in ['initial', 'check', f'block_{args.blocks}']:
                errors[phase] = {k.split('__', 1)[1]: float(np.max(abs(a[k] - b[k])))
                                 for k in a.files if k.startswith(phase + '__')}
        initial = errors['initial']
        passed = (initial['energy_eV'] < 1e-7 and initial['atomic_energy_eV'] < 1e-9
                  and initial['forces_eV_A'] < 1e-8 and initial.get('virial_eV', 0.) < 1e-7
                  and errors['check']['positions'] < 1e-9
                  and errors[f'block_{args.blocks}']['positions'] < 1e-6
                  and info[method]['max_fixed_displacement_A'] < 1e-12)
        comparisons[method] = dict(passed=bool(passed), max_absolute_errors=errors,
                                  speedup=info[base]['median_ms_per_step'] / info[method]['median_ms_per_step'])
    report = dict(baseline=base, methods=info, comparisons=comparisons,
                  all_passed=all(c['passed'] for c in comparisons.values()),
                  stress_convention='Compare virials using reference internal cell volume and FastMACE physical ASE volume.',
                  accuracy_scope='Short NVE; float64 tolerances. Float32 is approximate and can fail these checks.')
    (root / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('\nMethod          median [ms/step]    speedup', flush=True)
    for method, item in info.items():
        speedup = info[base]['median_ms_per_step'] / item['median_ms_per_step']
        print(f'{method:14s} {item["median_ms_per_step"]:12.3f}        {speedup:.3f}x')
    for method, item in comparisons.items():
        print(f'{method} vs {base}: agreement {"PASS" if item["passed"] else "FAIL"}; '
              f'initial max force error {item["max_absolute_errors"]["initial"]["forces_eV_A"]:.3e} eV/A; '
              f'final position error {item["max_absolute_errors"][f"block_{args.blocks}"]["positions"]:.3e} A')
    if args.require_agreement and not report['all_passed']:
        raise SystemExit('Accuracy checks failed; see summary.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('structure')
    parser.add_argument('model')
    parser.add_argument('--steps', type=int, default=100, help='timed steps per block')
    parser.add_argument('--blocks', type=int, default=3)
    parser.add_argument('--check', type=int, default=20)
    parser.add_argument('--warmup', type=int, default=80)
    parser.add_argument('--dt', type=float, default=.5, help='time step [fs]')
    parser.add_argument('--temperature', type=float, default=300.)
    parser.add_argument('--seed', type=int, default=73981)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--fixed-group', type=int, help='fix this label in the first GPUMD group column')
    parser.add_argument('--settings', nargs='*', default=[], help='backend options key=value')
    parser.add_argument('--reference-accel', choices=['auto', 'cueq', 'none'], default='auto')
    parser.add_argument('--no-reference', action='store_true')
    parser.add_argument('--require-agreement', action='store_true', help='exit nonzero on failed float64 accuracy checks')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, help='save metrics, snapshots and per-method logs here')
    parser.add_argument('--method', choices=['reference', 'fast', 'gpu'], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.steps, args.blocks, args.threads) < 1 or min(args.check, args.warmup) < 0 or args.dt <= 0:
        parser.error('steps, blocks, threads and dt must be positive; check/warmup must be nonnegative')
    if any('=' not in kv or not kv.split('=', 1)[0] for kv in args.settings):
        parser.error('--settings expects key=value tokens')
    if args.method:
        if args.output is None:
            parser.error('worker needs --output')
        run_case(args, args.output)
        return
    methods = ['fast', 'gpu'] if args.no_reference else ['reference', 'fast', 'gpu']
    # A fresh process releases all models, compiled functions and CUDA graphs.
    # Keeping calculators alive across methods can overflow a 10 GiB GPU.
    with tempfile.TemporaryDirectory(prefix='ase-mace-benchmark-') as temporary:
        root = args.output.resolve() if args.output else Path(temporary)
        root.mkdir(parents=True, exist_ok=True)
        for method in methods:
            command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:],
                       '--method', method, '--output', str(root / method)]
            with (root / f'{method}.log').open('w') as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                        env={**os.environ, 'PYTHONUNBUFFERED': '1'})
            if result.returncode:
                print((root / f'{method}.log').read_text(), file=sys.stderr)
                raise SystemExit(f'{method} failed (exit {result.returncode}); no speedup claimed')
        compare(root, methods, args)
        if args.output:
            print(f'Full results: {root}')


if __name__ == '__main__':
    main()
