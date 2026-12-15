# Scientific verification

Run these modules from the checkout root. The study drivers and report code live outside the installed solver package. See the [suite guide](../tests/README.md) for fast checks and coverage.

## Orbit and wave verification

The default
`rk` study contains the 15 registered orbit RK4 points and the K4 initial-value
regression. Start with a small deterministic CPU run.

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
python -m verification.study plan
python -m verification.study run /tmp/rk --case D1 --case K4
python -m verification.study re-score /tmp/rk --case D1
python -m verification.study summary /tmp/rk --case D1 --case K4
python -m pytest -q tests/regression/test_orbit_wave.py
```

Omit `--case` to select the entire plan, including expensive mirror and torus
trajectories. Repeat the flag for a subset. IDs are exact, and unknown IDs are
errors. A summary of the full plan after a partial run will list the missing IDs.
Use separate output directories for different revisions. `run` replaces
selected traces. `re-score` rebuilds score files from saved traces. `summary`
checks and scores the same traces in memory, ignoring any cached score files.

Each ID has a compressed NPZ trace, a `.run.json` manifest and a `.json` measurement report. The manifest records the requested controls, resolved metadata, JAX backend, device, arithmetic, grid and timestep. Initial states are deterministic. Replay verifies the solver and producer source hashes, case controls, resolved inputs and trace checksum. The producer includes the model definitions that determine initial conditions. Git commits are recorded for attribution. A source archive without Git metadata emits a warning and relies on source hashes.

Changing a scoring rule, a limit or documentation allows replay. The measurement report records the scoring revision and limits. Keep the original manifests and sources with published results. Use `verification.campaign --rerun` to replace stale or incomplete traces for a selected shard. The unmanifested GKW examples, Landau and acoustic replay files, transport histories and standalone calibration and refinement outputs are diagnostic only. They cannot supply campaign evidence.

## Reading the results

- **pass** means every registered error is strictly below its limit and any
  additional conditions hold. **fail** retains the raw measurements and
  failed checks. These bounds reproduce the prior RK4 regressions at their
  specified grids. They do not quantify uncertainty in other regimes.
- **diagnostic** identifies a measured refinement point without a registered
  acceptance bound. **missing** identifies incomplete evidence, including
  stale or corrupt inputs, a failed fit or an unresolved return peak.
  The study CLI exits nonzero for any missing or failing ID.

[The decision table](decision.py) uses absolute errors, including at zero.
Orbit distribution errors use the initial sampled L² norm. The passive
cases also check field and species cancellation. M3b requires positive
first-sample leakage bounded by the peak. M3d compares the final velocity
moment with a 1024-cell reference. T1 uses 2% of the independent orbit
period. K4 measures frequency and growth in inverse normalized time
(`v_th,ref / R_ref`) over the registered window and checks the final
relative eigenfunction error. [The scorer](theory.py) records reference,
method, measured value and error. The [orbit](orbit_theory.py) and
[wave](wave_theory.py) references are independent of the production RK step.

## Matched diagnostics

```sh
python -m verification.study plan --study wave
python -m verification.study run /tmp/waves --study wave --case K4/s12-upwind0.1
python -m verification.study plan --study suite
python -m verification.study run /tmp/orbits --study suite --case native/D1 --case sbp_4_2_linked/D1
python -m verification.study plan --study separatrix
```

Use the same study and IDs for replay. The full matched drivers share these
traces and add comparison tables. Wave runs support `--group K4` and
zero-based `--shard 0 --count 4`. Run every shard before summarizing.

```sh
python -m verification.campaign /tmp/waves
python -m verification.campaign /tmp/waves --summarize
python -m verification.orbit_scan suite /tmp/orbits
python -m verification.orbit_scan report /tmp/orbits
python -m verification.orbit_scan separatrix /tmp/orbits
python -m verification.orbit_scan report /tmp/orbits --campaign separatrix
python -m verification.orbit_scan M4 /tmp/orbits --substeps 160
```

Wave tables compare each spatial point with its undamped control and the
velocity and timestep refinements with the 24-cell upwind baseline.
`fit_windows.csv` probes late-window sensitivity. The orbit report compares
native and linked SBP closures at matched inputs and flags cancellation loss.
These comparisons provide numerical verification diagnostics. No experimental
uncertainty or physical validation claim is attached to them.

## Saved-data reports

The notebooks read traces and draw figures. Run the corresponding drivers
separately. Keep input data, scientific decisions and plots reproducible by
using the same Python scorers in tests and reports.

The theory CLI and archived reports use the same wave fits and per-point parallel wavenumbers. The GENE slab uses unit parallel wavenumber. The reports apply relative tolerances to scan points, while the CLI records absolute errors. Collision reports measure endpoint changes and fitted trends. The independent invariant checks measure maximum drift over the full trace.

| Reports under `notebooks/` | Inputs and scoring |
|---|---|
| `validation/{kinetic,electromagnetic,zonal_gam,collisions}.ipynb` | [Analytical cases and reproduction instructions](../notebooks/validation/README.md) cover K1, E1, Z1–Z4, C1 and S1–S2. [Report modules](reports) score the archived protocols under `VALIDATION_DATA`. |
| `kinetic_analytical.ipynb`, `em_analytical.ipynb` | [Linear examples](linear_examples.py) save diagnostic mode and growth traces. EM runs require `$GKW_EM_DATA_ROOT/em_apar_waltz/input.dat`. |
| `gkw_cases.ipynb` | [Standard cases](gkw_cases.py) compare signed growth, the archived magnitude score and geometry. Inspect the signs and fitting windows before interpreting a gap. Set `GYARADAX_GKW_RUNS` to relocate the runs. |
| `em_rollout_flux_comparison.ipynb` | [EM rollout](em_rollout.py) aligns saved fluxes on the common time grid using `GYARADAX_EM_REGISTRY` and `GYARADAX_EM_ROOT`. Generation, comparison and reports share the structured tree (default `../em_validation` from the repository root). `GKW_EM_DATA_ROOT` is reserved for flat regression fixtures. |
| `validation.ipynb` | [Transport statistics](statistics.py) use `GYARADAX_TEST_DATA` and `GYARADAX_VALIDATION_RUNS`. [The saturation comparison](saturation.py) evaluates saved fluxes and spectra. |

```sh
python -m verification.linear_examples plan
python -m verification.linear_examples run smoke --output /tmp/linear
python -m verification.linear_examples re-score smoke --output /tmp/linear
python -m verification.gkw_cases runs/gkw_cases
python -m verification.saturation RUN_DIR CASE_DIR/nonlinear.json --margin "$MARGIN"
```

For saturation, install `pip install -e ".[verification]"` for stationarity
testing. Choose a positive absolute heat-flux margin in the comparison units
before inspecting the data. The comparison uses the reference window,
autocorrelation-adjusted standard errors and approximate 95% Welch intervals for
independent series. Every species must resolve equivalence within the margin.
An interval wholly outside the margin indicates a difference. Overlap with a
boundary, missing stationarity evidence or insufficient information produces
an inconclusive result. Only equivalence returns a successful exit code.
Spectral discrepancies are diagnostics.

### Archive inputs

The [kinetic refinement experiments](sbp_calibration.md) read `GYARADAX_UKAEA_ROOT`. Set `GYARADAX_SBP_MODES` to the saved mode directory for the upwind 534 and cutoff runs and `GYARADAX_SBP_3559` to the run directory with the 3559 configuration and checkpoint. The scalar SBP experiment requires no archive.
