# How to contribute

We welcome bug reports, fixes, new physics, faster kernels and documentation. Open an issue or a pull request on [GitHub](https://github.com/gerkone/gyaradax), or write to galletti[at]ml[dot]jku[dot]at.

License: [LGPL-3.0](https://github.com/gerkone/gyaradax/blob/master/LICENSE).

## Running the tests

The suite guide in `tests/README.md` explains what each check covers and how to add cases. The prepared solver and CLI workflows can run on CPU without downloading reference data.

```bash
pip install -e ".[test]"
JAX_PLATFORMS=cpu python -m pytest -q -rs tests/integration/test_prepared_solver.py tests/e2e
```

For the broader suite with a GPU and GKW reference data, run

```bash
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false python -m pytest tests/ -x -q --download-test-data
```

The external dump regressions compare against GKW reference runs on Hugging Face ([gerkone/gyaradax-tests](https://huggingface.co/datasets/gerkone/gyaradax-tests)). They restart from early, mid and late dumps of each run and compare with the next dump about 120 steps later. The runs are read from `$GYARADAX_TEST_DATA` (default `~/.cache/gyaradax/test_data`). The tests download the cases they use when `--download-test-data`, `GYARADAX_DOWNLOAD_TEST_DATA=1` or the ini option `download_test_data = true` is set, and skip them otherwise. The full set is 15 GB; `hf download gerkone/gyaradax-tests --repo-type dataset --local-dir ~/.cache/gyaradax/test_data` fetches it at once.

CUDA tests need the compiled kernels, sharding tests multiple JAX devices, and generated electromagnetic cases the archive described in `workflows/README.md` at `$GYARADAX_EM_ROOT`.

## Showing that a change is correct

The evidence depends on what the change does to the discrete equations.

- **Refactors that keep the arithmetic:** the affected tests, and a bitwise comparison of a short restarted trajectory where it is cheap.
- **Optimisations that reorder the arithmetic:** the changed kernel against the JAX reference within rounding, on more than one grid. Rounding differences are expected and acceptable.
- **Changes to the numerical scheme** (stencil, damping, origin, collisions, timestep): the mathematical formulation, the matching [analytic cases](https://github.com/gerkone/gyaradax/blob/master/verification/README.md), convergence over at least two resolutions, and saturated nonlinear statistics for adiabatic and kinetic electrons. Agreement with GKW or the native stencil is supporting evidence, since both have known instabilities.

Turbulence is chaotic: two codes that differ by rounding separate after a few tens of $R/v_{th}$. Nonlinear runs are therefore compared through their statistics: time-averaged fluxes per species over a saturated window, with an autocorrelation-corrected error, the time-averaged $k_y$ and $k_x$ spectra, and the converged linear growth rates, for adiabatic and kinetic cases.

The dataset holds references for these statistics as JSON diagnostics: every test case covers its whole GKW run, and `long_horizon/` adds long adiabatic (GKW) and kinetic (`gyaradax`) runs with their configs. Use the [comparison workflows](https://github.com/gerkone/gyaradax/blob/master/workflows/README.md#external-comparisons) to check agreement over the reference averaging window. A rerun should reproduce the averages within their errors.

For timestep or CFL changes, the minimum validation set is the saved nonlinear kinetic Cyclone family. Include the electrostatic run and every saved electromagnetic beta. The current lab archive contains `sbp_landau_20261214/{es,em1,em5}` (β = 0, 0.001, 0.005) and `sbp_linked_em10_20261214/upwind` (β = 0.01).

Restart each case from its own distribution and geometry. Record the checkpoint step, physical time, enabled fields and spatial operator. Compare the current and proposed rules with timestep refinement on the same grid, reporting the chosen step and errors in free energy and species heat flux. For claims about turbulent transport or speed, also compare time-weighted fluxes over a common physical-time window and physical time advanced per GPU-hour.

## Documentation

The documentation is a Sphinx site in `docs/`, written in Markdown (MyST). Build it with `pip install -e ".[docs]"` and `sphinx-build docs docs/_build`. Each section is a folder with an `index.md` whose `toctree` lists its pages. `docs/api/` is generated from the docstrings (Google style). Figures sit in `docs/_static/figs/<section>/` next to the script that makes them; commit both.

## Open work

- **Documentation:** worked examples and notebooks that run from the dataset.
- **Electromagnetic testing:** long nonlinear $A_\parallel$ and $B_\parallel$ runs against GKW, and electromagnetic cases in the dataset.
- **Bigger runs:** grids that do not fit on one node, and strong scaling past a few GPUs.
- **Optimisation:** sharding along $s$, as in GKW.
- **Quasilinear:** calibrating the saturation rules on more nonlinear references, with kinetic electrons and electromagnetic cases.
- **Transport:** coupling to a transport solver, quasilinear or with nonlinear runs in the loop.
