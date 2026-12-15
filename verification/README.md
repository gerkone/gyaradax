# Analytic verification cases

A case specifies initial conditions, an observable and a prediction derived from the equations independently of a solver trace. A fit measures the observable. For example, K4 measures the signed frequency and growth of the simulated mode and compares them with the complex dispersion root. A root or an orbit integral may require numerical evaluation. Each case states the assumptions behind its prediction.

| Cases | Prediction |
|---|---|
| [Slab](../docs/numerics/sbp-upwind.md#two-analytic-slab-checks) | Electromagnetic propagation speeds and nonlinear recurrence amplitudes |
| [P1–P4, D1–D3, M1–M4 and T1](../docs/validation/orbits.md) | Characteristics, signed phases, orbit periods and cancellation identities |
| [K1–K7, E1–E4, C2 and N1](../docs/validation/waves.md) | Dispersion roots, polarization, pitch scattering and nonlinear transfer |
| [K1, E1, Z1–Z4, C1 and S1–S2](../notebooks/validation/README.md) | Wave, zonal and collision predictions for the four analytical notebooks |
| [C4 and C5](../docs/validation/relaxation.md) | Initial flow and temperature exchange rates |
| [Coupling](../docs/validation/coupling.md) | Signed fluxes, rotation and closed triad dynamics |

## Run a case

From the checkout root, use the same Python environment as the solver.

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
python -m verification.theory orbit D1 --drift gradB --charge -2 --temperature 1.5 --save /tmp/d1.npz
python -m verification.theory score D1 /tmp/d1.npz
python -m verification.theory wave K4 --ns 12 --nvpar 56 --nmu 16
python -m pytest -q tests/regression/test_orbit_wave.py
```

[Theory scoring](theory.py) reports the reference, measurement and absolute error for each observable. The [registered regression cases](cases.py) apply strict error limits at specific grids and timesteps. An unresolved return peak counts as missing. Agreement with a limiting formula depends on the assumptions in the [case catalogue](../docs/validation/closed-form.md).

Keep parameter tuning, comparisons against other solvers as the target, transport statistics and batch orchestration outside this package.
