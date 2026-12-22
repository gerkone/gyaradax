# `gyaradax`: Gyrokinetics in JAX

<p align="center">
  <img src="docs/figs/gyaradax_small.png" width="400" alt="gyaradax logo">
</p>

`gyaradax` is a JAX code for local flux-tube gyrokinetics, based on [GKW](https://bitbucket.org/gkw/gkw/src/develop/). It is differentiable and covers electrostatic and electromagnetic (A∥, B∥) turbulence with adiabatic or kinetic electrons and a linearised Fokker-Planck collision operator, linear and nonlinear, with CUDA and JAX backends and multi-GPU sharding.

**Documentation:** installation, usage, performance guide, numerics and verification are in [`docs/`](docs/index.md) (build with `pip install -e ".[docs]" && sphinx-build docs docs/_build`). The [paper](https://arxiv.org/abs/2604.06085) describes the code and its validation.

See [analytic verification](verification/README.md) for individual reference cases and [research workflows](workflows/README.md) for parameter scans and statistical comparisons.

<p align="center">
  <img src="docs/figs/torus.gif" width="700" alt="Nonlinear ITG turbulence on a torus">
</p>

## Quick start

The solver defaults to CUDA with linked SBP and curvature damping. [Build the CUDA kernels](docs/getting_started/installation.md#cuda-backend) before running the examples. For CPU runs, use `--backend jax` or pass `backend="jax"` to `gkparams_from_config`.

```bash
pip install -e ".[cuda13]"                            # JAX with CUDA 13 (pip install -e . for CPU)
gyaradax run configs/adiabatic/nonlinear/itg_high_shear.yaml --device 0 --n-steps 400   # nonlinear adiabatic ITG
gyaradax run outputs_adiabatic_itg_high_shear --n-steps 2000                          # resume it
gyaradax info                                         # devices and backends
```

```python
import gyaradax as gyx
from gyaradax.geometry import compute_geometry_from_config

cfg = gyx.load_config("configs/adiabatic/nonlinear/itg_high_shear.yaml")
params = gyx.gkparams_from_config(cfg)
solver = gyx.prepare_solver(compute_geometry_from_config(cfg), params)
print(solver.plan)

state = solver.initialize(seed=42)
result = solver.run(state, steps=400)
pflux, eflux, vflux = result.fluxes
```

## Tests

```bash
python -m pytest tests/ -x -q
```

The [suite guide](tests/README.md) explains test scope, generated cases and how to require every planned case to pass. Use the [verification guide](verification/README.md) to run analytic cases and score saved traces.

External dump regressions compare against GKW reference runs on Hugging Face ([gerkone/gyaradax-tests](https://huggingface.co/datasets/gerkone/gyaradax-tests)) and skip unless downloaded: `pip install -e ".[test]"`, then add `--download-test-data`. The files go to `$GYARADAX_TEST_DATA` (default `~/.cache/gyaradax/test_data`). [CONTRIBUTING.md](CONTRIBUTING.md) covers the tests, how to show that a change keeps long runs unchanged, and the open work.

## Development

`gyaradax` was written with coding agents under human supervision; [PROMPT.md](docs/PROMPT.md) is the prompt of the first working version, and the docs describe the validation loop used for every change since.

## Citing

```bibtex
@misc{galletti2026gyaradax,
  title         = {gyaradax: Local Gyrokinetics JAX Code},
  author        = {Gianluca Galletti and Eric Volkmann and Johannes Brandstetter},
  year          = {2026},
  eprint        = {2604.06085},
  archivePrefix = {arXiv},
  primaryClass  = {physics.plasm-ph},
  url           = {https://arxiv.org/abs/2604.06085},
}
```
