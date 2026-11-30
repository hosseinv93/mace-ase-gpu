# Performance relative to original ASE MACE

The baseline is the standard `mace.calculators.MACECalculator` with
`enable_cueq=True` and `ase.md.VelocityVerlet`. FastMACE + VelocityVerlet is the
drop-in calculator under ASE's own integrator; GPUDynamics keeps the whole MD
state on the GPU.

## Timings

One GH200 per run, float64, NVE, identical model hashes, structures, seeded
300 K velocities and time steps.

| System / model | Atoms | Cutoff [Å] | Timestep [fs] | Original ASE [ms/step] | FastMACE + VelocityVerlet [ms/step] | GPUDynamics [ms/step] | GPUDynamics speed-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NaCl / SuperSalt | 4,096 | 8 | 1 | 198.15 | 11.31 | 10.64 | 18.63× |
| Water / MACE-OFF23 medium | 5,184 | 5 | 0.5 | 156.43 | 27.51 | 26.34 | 5.94× |
| LiC6 / LiC_v6_stage2 | 3,136 | 6 | 1 | 175.99 | 16.08 | 15.70 | 11.21× |

Protocol for every column: 20 warm-up steps, then three timed blocks of 24
(NaCl), 20 (water) or 32 (LiC6) steps; the median is reported. The GPU is
synchronized at block boundaries. Model loading, compilation and warm-up are
excluded. The ASE column was measured on 30 October 2026 and includes ASE's CPU
neighbor list, the standard stress computation each call and ASE's CPU
integrator, which are part of that normal workflow. The FastMACE columns were
measured on 30 November 2026 on another node with the same benchmark script.
They are separate runs, not paired measurements on the same GPU.

Settings: cuEquivariance, compiled CUDA graphs, alchemiops, skin 0.2 Å,
`share_radial=auto` (active for all three systems, which have more than 50,000
edges). Software: torch 2.10.0+cu130, MACE 0.3.16, cuEquivariance 0.8.1,
ASE 3.29.0, nvalchemi-toolkit-ops 0.5.0 (aarch64). The default installer uses the
separate x86_64 stack documented in [configuration](configuration.md).

## Gain over the previous release

The previous release (ase-mace-fast) used the backend before radial-weight
sharing and float64 edge vectors. Both versions ran GPUDynamics on the same node
in the same session:

| System | Previous [ms/step] | Now [ms/step] | Gain |
| --- | ---: | ---: | ---: |
| NaCl | 11.88 | 10.64 | 1.12× |
| Water | 28.87 | 26.34 | 1.10× |
| LiC6 | 17.31 | 15.70 | 1.10× |

The NVE energy change over the timed blocks was identical in both versions to
the printed digits (0.0005, -0.0855 and -0.0603 meV/atom).

## Accuracy

On the GPU, FastMACE matches `MACECalculator` to 1e-9 eV in per-atom energies
and about 2e-9 eV/Å in forces with or without radial sharing; GPUDynamics
matches ASE's `VelocityVerlet` positions to 1e-9 Å after 30 steps
(`tests/test_ase_cuda.py`). In these runs, the startup check found the shared and per-edge radial
weights to agree within 3e-15 (NaCl), 5e-13 (water) and 9e-15 (LiC6) in
energies, forces and virials (eV and eV/Å).

These are short timing and numerical checks. The NaCl model was trained on
molten salts, water starts from an unrelaxed molecular lattice, and LiC6 starts
from ideal geometry. They are not converged thermodynamic or transport studies.

[performance.json](performance.json) holds the exact timings, model hashes,
block lengths and source records; ratios are computed before rounding.
Large-system memory checks (up to 38,304 LiC6 atoms) are in
[memory validation](inference-memory-20261030.md).
