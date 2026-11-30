# Configuration and troubleshooting

The defaults are float64, `accel=cueq`, `compile=default`, `graph=True`,
`nl=alchemiops`, `skin=0.2`, `edge_margin=0.05` and `share_radial=auto`.

## FastMACE arguments

| Argument | Default | Purpose |
| --- | --- | --- |
| `model` | Required | Path to the trained `.model` file. |
| `species` | Elements of the first structure | Symbols mapped to type indices, in order; all must be in the model. |
| `device` | `cuda` if available | `cpu` runs eagerly and is meant for tests. |
| `dtype` | `float64` | `float32` is faster; see the README. |
| `graph` | `True` | CUDA-graph replay of the whole force step. |
| `compile` | `default` | Inductor kernels inside the graph; `off` uses plain kernels. |
| `skin` | `0.2` | Verlet skin in Å; `0` rebuilds the exact list every call. |
| `edge_margin` | `0.05` | Extra edge capacity; increase to reduce graph recaptures. |
| `nl` | `alchemiops` | Neighbor-list builder; see below. |
| `accel` | `cueq` | `none` uses e3nn; `oeq` needs its separate dependencies. |
| `options` | `{}` | Further backend options as a dictionary, listed below. |

Further backend options in `options={...}`:

| Option | Default | Purpose |
| --- | --- | --- |
| `share_radial` | `auto` | Radial weights once per pair of opposite edges: `auto` from 50,000 edges, `on`, or `off`. |
| `head` | Model default | Choose the head of a multi-head model. |
| `verlet_check` | `1` | Check padding and radial sharing at startup; keep enabled. |
| `check_every` | `100` | Check finite outputs and unchanged identities every N calls. |
| `warmup` | `3` | Warm-up evaluations before graph capture. |
| `tf32` | `0` | Allow TF32 matmuls in float32 mode. |
| `sync` | `0` | Set `1` for device synchronization around each call when debugging. |
| `report_every` | `0` | Print timing/list statistics every N calls; `0` disables. |
| `save_steps` | Empty | Comma-separated call indices to save `mace_call_<i>.npz` audits. |

`GPUMD_MACE_<OPTION>` environment variables override arguments and options,
for example `GPUMD_MACE_GRAPH=off env/bin/python md.py`. The prefix comes from
the backend shared with mace-gpumd-interface.

Padding is disabled automatically if the startup check finds that extra edges
affect the result. Radial sharing applies only to supported cuEquivariance
interaction blocks; a failed comparison disables it.

## Neighbor list

FastMACE builds its own Verlet list on the GPU; ASE's list is not used per step.
The list is rebuilt when an atom has moved more than half the skin (0.1 Å by
default) since the last build. In a liquid, or with light atoms such as H or Li,
this happens every few steps, so the builder matters.

| `nl` | Builder | Cost per rebuild | Use for |
| --- | --- | --- | --- |
| `alchemiops` | NVIDIA ALCHEMI cell list (`nvalchemi-toolkit-ops`) | Grows as N | Default; all production runs |
| `torch` | Built-in all-pairs search on the GPU, in chunks | Grows as N² | Tests, small systems |
| `matscipy` | CPU cell list | Grows as N, on the CPU | Tests and reference only |

Legacy `nl=auto` also selects alchemiops. The startup line reports the builder
actually used, e.g. `GPUMD-MACE backend {... "neighbor_list": "alchemiops", ...}`.

## Structures and stress

The atom count and chemical identities are fixed per backend; a different
system rebuilds it. Structures without a cell (molecules) get an internal
bounding box along the non-periodic directions. Stress needs a cell with three
non-zero vectors; FastMACE uses the physical ASE cell volume.
`MACECalculator` expands non-periodic cell vectors internally, so its raw stress
can use a different volume for slabs and molecules. Compare virials
(`-stress * volume`, each calculator with its own volume), as
`tools/benchmark_ase.py` does. Fully periodic cells have the same convention.

## Benchmark tool

```bash
env/bin/python tools/benchmark_ase.py examples/nacl/model.xyz examples/nacl/trained.model \
  --steps 100 --blocks 3 --check 20 --warmup 80 --output benchmark-results --require-agreement
```

`MACECalculator` + `VelocityVerlet`, `FastMACE` + `VelocityVerlet` and
`GPUDynamics` each run in a fresh process with the same structure, masses,
fixed atoms, temperature, velocity seed and time step. The output directory
holds per-method logs, timing/configuration JSON, trajectory snapshots and
`summary.json` with force, energy, virial and position errors. Timings include
real motion and neighbor-list rebuilds; loading and compilation are recorded
separately.

`--require-agreement` exits nonzero if the float64 accuracy checks fail; drop it
when testing `--settings dtype=float32`. `--settings graph=off compile=off`
disables those features. `--no-reference` compares only the two fast methods.
`--reference-accel none` uses plain `MACECalculator` without cuEquivariance.
For GPUMD-style inputs, `--fixed-group 0` fixes label 0 of the first `group`
column.

## Install overrides

- `PYTHON=python3.12 bash install.sh`: choose the base Python interpreter.
- `MACE_ASE_ENV=/path/to/env bash install.sh`: choose the environment directory.

The installer targets Linux x86_64 / Python 3.12 with torch 2.8.0+cu126,
MACE 0.3.16, cuEquivariance 0.8.1, ASE 3.26.0 and nvalchemi-toolkit-ops 0.4.1.
The GH200/aarch64 measurements used a separately prepared environment
(torch 2.10.0+cu130, ASE 3.29.0, nvalchemi-toolkit-ops 0.5.0); the installer
does not provision that platform.

## Troubleshooting

- **alchemiops cannot import:** rerun `bash install.sh` in the intended
  environment. Use `nl='torch'` only as an explicit diagnostic; its all-pairs
  search becomes expensive for large systems and frequent rebuilds.
- **CUDA-graph capture failed:** execution falls back to eager evaluation.
  Check the printed error; try `graph=False, compile='off'` to isolate it.
- **Frequent graph recaptures:** increase `edge_margin`, especially if the
  initial lattice gains neighbors when heated. Each larger edge budget is
  compiled once (tens of seconds) and costs memory and time per step.
- **Unexpected results:** use `dtype='float64', graph=False, compile='off'`
  and compare with `MACECalculator` using `tools/benchmark_ase.py`.
- **Warp reports unsupported PTX/toolchain:** the driver cannot load the PTX
  generated by the installed Warp version. Make Warp emit machine code instead:
  put this `sitecustomize.py` in a directory that comes first on `PYTHONPATH`:

  ```python
  import warp
  warp.config.cuda_output = 'cubin'
  ```

  This was checked with warp-lang 1.18.0 on a GH200.
