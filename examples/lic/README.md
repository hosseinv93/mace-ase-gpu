# LiC6 example

Supply a compatible Li/C MACE model, then run from the repository directory:

```bash
cp /path/to/LiC_v6_stage2.model examples/lic/trained.model
env/bin/python examples/md.py examples/lic
```

Weights are not bundled. The benchmark used LiC_v6_stage2 (cutoff 6 Å).
The supplied 56-atom structure is ideal stage-I LiC6 with AA-stacked carbon
layers, a = 4.305 Å and gallery spacing 3.706 Å. It is an unrelaxed timing
input. The example runs 500 NVE steps at 1 fs, initialized at 300 K.
