# Compiled inference memory fix, 30 October 2026

LiC6 runs previously exhausted a GH200's available GPU memory at 23,296 atoms
while warming up a new compiled shape before CUDA-graph recapture. The patched
backend completed both GPUMD and ASE GPUDynamics checks at 23,296 and 38,304
atoms, including natural edge-budget growth and recapture.

## Change

Freeze parameters after acceleration conversion. The cuEquivariance conversion
constructed new Parameters, leaving all 213,456 parameters in this model
trainable despite the earlier freeze.

Compile a wrapper that returns only detached node energies and edge forces.
Detaching inside the compiled boundary lets AOTAutograd discard backward state
that molecular dynamics does not use. The previous code returned the entire
differentiable MACE dictionary and detached outside the compiled call.
`training=True` is retained where required for tracing MACE's internal force
derivative; forces and virials are still computed from energy derivatives.

This changes neither model weights, precision, cutoff, neighbour skin nor the
integrators. It needs no C++ rebuild or package installation.

## Controlled memory comparison

One GH200 per process, LiC_v6_stage2.model, float64,
cuEquivariance, compile=default, graph=on, nl=alchemiops, cutoff 6 A, skin 0.2 A.
The probe checked against exact-cutoff eager evaluation, replayed the graph,
then increased edge_margin from 0.05 to 0.12 to force recapture at a larger
budget. All variants passed energy, force and atomic-virial comparisons.

| Atoms | Backend | Peak PyTorch allocated [GiB] |
| ---: | --- | ---: |
| 10,080 | Original | 41.02 |
| 10,080 | Freeze after conversion only | 25.20 |
| 10,080 | Full fix | 19.26 |
| 23,296 | Full fix | 44.24 |

The same probe at 10,080 atoms shows a 53% reduction with the full fix.
These are allocated-memory peaks from an instrumented probe, not nvidia-smi
process memory. Caching and probe synchronisation affect reserved memory; do
not compare the table directly to the earlier approximately 83 GB nvidia-smi
measurement. At 23,296 atoms, differences from eager results remained below
9e-15 eV per atom, 2.8e-14 eV/A in force and 2.4e-14 eV in atomic virial.

## Actual MD integration checks

The integration check completed in 92 seconds, using four GH200 GPUs independently.
The existing comparison scripts ran 20 warmup steps followed by three 20-step
NVE timing blocks, timestep 1 fs. Both interfaces captured twice and rebuilt
neighbour lists repeatedly. Neither used an eager fallback.

| Atoms | GPUMD [ms/step] | ASE GPUDynamics [ms/step] | ASE peak allocated [GiB] |
| ---: | ---: | ---: | ---: |
| 23,296 | 126.2 | 124.8 | 43.81 |
| 38,304 | 219.2 | 198.1 | 71.86 |

Timing excludes setup and warmup; GPUMD process memory was not instrumented in
this integration job. The stack was torch 2.10.0+cu130, MACE 0.3.16,
cuEquivariance 0.8.1, ASE 3.29.0, with float64 throughout.

Against the existing TorchSim step-zero results, maximum force differences
were 3.1e-9 eV/A for GPUMD and 5.2e-13 eV/A for ASE. GPUMD reads geometry rounded
to ten decimal places by the benchmark writer. Total-energy differences were
below 1.2e-7 eV (3e-12 eV/atom). All runs had about -0.0401 to -0.0406 meV/atom
energy change over the timed blocks, matching the reference drift. The existing
TorchSim comparison uses its default compile_mode=None, so package equality
does not mean identical compilation settings.

The existing CPU backend and ASE tests passed (22 tests), as did two new tests
of the differentiable toy model through the inference wrapper, including
AOTAutograd compilation. The tested hardware path is cuEquivariance/float64;
OEQ and float32 were not revalidated here. These are short correctness and
memory reproductions, not long-time trajectory stability tests or a guarantee
that every larger structure fits.

Machine-readable results: [inference-memory-20261030.json](inference-memory-20261030.json).
