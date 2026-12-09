# mace-ase-gpu

[![release](https://img.shields.io/github/v/release/hosseinv93/mace-ase-gpu?color=orange)](https://github.com/hosseinv93/mace-ase-gpu/releases/latest)
[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2612.07846-007ec6)](https://arxiv.org/abs/2612.07846)
[![License](https://img.shields.io/badge/License-LGPL--3.0--or--later-007ec6)](LICENSE)

Run a trained MACE potential from ASE on one NVIDIA GPU. Two classes are
provided:

- **`FastMACE`**, a drop-in replacement for `mace.calculators.MACECalculator`
  (energy, per-atom energies, forces, stress). The model, neighbor list and
  buffers stay on the GPU, and each force call replays one CUDA graph.
- **`GPUDynamics`**, NVE, Langevin and Berendsen MD with positions and velocities
  on the GPU. The `Atoms` object is updated only when you log or write output.

The default is **float64 with cuEquivariance and the alchemiops GPU neighbor list**.
The engine is the backend of
[mace-gpumd-interface](https://github.com/hosseinv93/mace-gpumd-interface)
(`gpumd_mace_fast.py`, `gpumd_mace_nl.py`, identical files). The model is used
exactly as trained; in float64 the results match `MACECalculator` to rounding.

<p align="center">
  <img src="docs/md_speed.png" width="560" alt="Time per MD step against the number of atoms for NaCl: this package, TorchSim, LAMMPS and standard ASE">
</p>

*MACE molecular dynamics of NaCl (64–64,000 atoms) on one NVIDIA GH200 GPU, float64
with cuEquivariance in every code. This package is 15–32× faster than the standard
ASE `MACECalculator`. Its lead over TorchSim and LAMMPS is largest for small systems
(30× and 23× at 64 atoms) and falls to 1.8× and 1.9× for the largest ones; LAMMPS ran
out of memory at 64,000 atoms. For stage-I LiC6 and water, the speed-up over standard
ASE is 10–33× and 5–18×. Data from the [paper](#citation).*

## Install

Requirements: **Linux x86_64**, an NVIDIA GPU with a driver for **CUDA 12.6**,
and **Python 3.12** with venv support. No compiler is needed. Installation
downloads the pinned Python packages.

```bash
git clone https://github.com/hosseinv93/mace-ase-gpu.git
cd mace-ase-gpu
bash install.sh
```

`install.sh` creates `env/` and installs all dependencies **including alchemiops**.
Set `PYTHON=/path/to/python3.12` to choose the interpreter, or `MACE_ASE_ENV`
to put the environment elsewhere.

## Run the example

From the repository directory:

```bash
env/bin/python examples/md.py examples/nacl
```

The example runs 500 NVE steps on a 64-atom NaCl crystal, with velocities
initialized at 300 K. It prints `Finished 500 steps` and writes
`examples/nacl/md.log` and `examples/nacl/md.traj`. The first launch takes a few
minutes for compilation; later runs reuse the cache in `.torchinductor_cache/`.
The included public SuperSalt model has
[separate attribution and scope](examples/nacl/SOURCE.md).

Also included: [water](examples/water/README.md) (81 atoms) and
[LiC6](examples/lic/README.md) (56 atoms). Supply their model weights as described
in those examples. All three structures are short timing inputs.

## Use your own model and structure

The quickest route is a copy of the example: put `model.xyz` (any format ASE
reads, under that name) and `trained.model` in a directory and run
`env/bin/python examples/md.py that_directory`. `--help` lists the time step,
thermostat, temperature and output options.

In your own scripts, put the repository on `PYTHONPATH` and use the classes
directly:

```python
from ase import units
from ase.io import read
from ase.io.trajectory import Trajectory
from ase.md import MDLogger
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from fastmace_ase import FastMACE, GPUDynamics

atoms = read('model.xyz')
atoms.calc = FastMACE('trained.model')
print(atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress())

MaxwellBoltzmannDistribution(atoms, temperature_K=300)
dyn = GPUDynamics(atoms, atoms.calc, timestep=0.5 * units.fs,
                  thermostat='langevin', temperature_K=300, friction=0.01 / units.fs)
dyn.attach(MDLogger(dyn, atoms, 'md.log', stress=False), interval=100)
dyn.attach(Trajectory('md.traj', 'w', atoms).write, interval=100)
dyn.run(100000)
```

`FastMACE` also works with ASE optimizers (`BFGS`, `FIRE`, ...) and ASE's own MD
classes. `GPUDynamics` is faster because nothing leaves the GPU between attached
calls. Its update formulas are those of `ase.md.VelocityVerlet`,
`ase.md.Langevin` and `ase.md.NVTBerendsen`. `thermostat` is `None`/`'nve'`,
`'langevin'` (`temperature_K`, `friction`) or `'berendsen'` (`temperature_K`,
`taut`). `FixAtoms` constraints are honored; other constraints are refused.

## Useful options

Pass these as `FastMACE(model, key=value)`. Backend options without their own
argument go in `options={...}`; environment variables such as
`GPUMD_MACE_DTYPE=float32` override both.

| Option | Default | When to change it |
| --- | --- | --- |
| `dtype` | `float64` | `float32` is faster; check accuracy for your model and observable. |
| `nl` | `alchemiops` | GPU cell list, installed automatically. `torch` and `matscipy` are explicit testing alternatives. |
| `graph` | `True` | Use `False` to compare with eager execution. |
| `compile` | `default` | Use `off` to avoid compilation during debugging. |
| `skin` | `0.2` Å | Neighbor-list skin; rebuilds when displacement exceeds half the skin. |
| `options={'share_radial': ...}` | `auto` | Shares radial weights for opposite edges at 50,000+ edges. `off` restores per-edge evaluation. |
| `species` | Elements of the first structure | Symbols mapped to type indices; must be in the model. |

**Missing or broken alchemiops stops the run** with installation instructions;
there is no automatic fallback to the all-pairs list. The startup summary reports
`"neighbor_list": "alchemiops"`.

See [configuration and troubleshooting](docs/configuration.md) for the remaining
options, stress conventions, the benchmark tool and diagnostic output.

## Performance and validation

The figure at the top shows the NaCl measurements reported in the paper; the paper
also covers LiC6 and water. The table below adds later runs of the current backend at one size
per system. **Original ASE MACE** means `MACECalculator` with cuEquivariance and ASE's
`VelocityVerlet`. On a **GH200**, in float64:

| System | Atoms | Original ASE [ms/step] | FastMACE + ASE VelocityVerlet [ms/step] | GPUDynamics [ms/step] | GPUDynamics speed-up |
| --- | ---: | ---: | ---: | ---: | ---: |
| NaCl | 4,096 | 198.15 | 11.31 | 10.64 | 18.63× |
| Water | 5,184 | 156.43 | 27.51 | 26.34 | 5.94× |
| LiC6 | 3,136 | 175.99 | 16.08 | 15.70 | 11.21× |

The ASE timings are archived; the FastMACE columns were measured later on a
different node with the same script, model hashes, structures and seeded
velocities: 20 warm-up steps, then the median of three timed NVE blocks. Setup is
excluded. These are **separate runs**, so the speed-ups are indicative. The
backend here is 1.10–1.12× faster than the previous release on the same node. [Protocol, source data and the gain over the previous release](docs/performance.md).

To run the tests:

```bash
env/bin/python -m pip install pytest==8.4.2
env/bin/python -m pytest tests -q
```

The tests compare energies, forces, stress, virials and MD
trajectories with `MACECalculator` and ASE's integrators, and check the neighbor
lists and CUDA graph state. CUDA tests skip without a GPU. To compare
timings and accuracy for your own inputs, use
[tools/benchmark_ase.py](tools/benchmark_ase.py) (`--help` lists the settings).

## Scope and limits

One GPU per calculator, fixed atom count and chemical identities. A structure
with a different atom count or species rebuilds the backend (model reload and,
with compilation, recompilation), so keep one calculator per system. Stress
needs a cell with three non-zero vectors. Load trusted model files only: they
are pickled PyTorch objects.

## License

Sources: LGPL-3.0-or-later. See [LICENSE](LICENSE), [COPYING](COPYING)
and [NOTICE](NOTICE); MACE, PyTorch, cuEquivariance, ASE and the neighbor-list
packages retain their own licenses.

## Citation

If you use this package, please cite the paper that introduces it:

> H. Vahid, I. Abdolhosseini Sarsari, A. Sharma, M. Karttunen, T. Ala-Nissila, and A. Hashemi, "Lithium-induced layer sliding and vibrational contributions to the intercalation voltage of graphite",
> [arXiv:2612.07846](https://arxiv.org/abs/2612.07846) (2026).

```bibtex
@misc{Vahid2026LiGraphite,
  author        = {Vahid, Hossein and Abdolhosseini Sarsari, Ismaeil and Sharma, Abhinav and Karttunen, Mikko and Ala-Nissila, Tapio and Hashemi, Arsalan},
  title         = {Lithium-induced layer sliding and vibrational contributions to the intercalation voltage of graphite},
  year          = {2026},
  eprint        = {2612.07846},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.07846}
}
```

Please also cite [MACE](https://doi.org/10.52202/068431-0830) and
[ASE](https://doi.org/10.1088/1361-648x/aa680e), on which this package builds, and the
source of the model you run.
