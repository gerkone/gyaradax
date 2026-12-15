# Solver tests and scientific verification

Start with the claim and the fault a check would catch. A restart can reproduce
the distribution yet forget the growth window. A restart test therefore compares
history and diagnostics too. Estimating the error in that growth rate calls for
a separate verification study with a reference solution.

## Where a check belongs

Choose the smallest scope that can expose the fault. Give a reproducible
numerical comparison its own regression case when the reference is the main
reason to run the test.

| Directory | Question | Example |
|---|---|---|
| [unit](unit) | Does one contract hold for controlled inputs? | Recover a known pole from a synthetic trace or resolve a stencil from grid sizes. |
| [integration](integration) | Do real components work together? | Prepare, initialize and advance two blocks. Compare the whole state with one uninterrupted run. |
| [regression](regression) | Does a named numerical result stay within its stated bound? | Compare an orbit with independent characteristics or a restart with the next GKW dump. |
| [e2e](e2e) | Can a user complete the workflow? | Run the CLI from YAML, resume from disk and inspect checkpoints and flux history. |
| [verification](../verification/README.md) | How accurate is an observable in a specified regime? | Run matched grid and timestep refinements, save traces and re-score the same windows. |

The evidence matters independently of the directory. Backend parity and GKW
agreement can miss shared errors. **Code verification** checks the equations
against independent solutions or identities. **Solution verification** estimates
numerical error for a particular calculation. **Physical validation** requires
independent measurements and quantified experimental and numerical uncertainty.
These studies make no experimental validation claim. Keep parameter calibration
separate from its evaluation, and put timing measurements in benchmarks.

## Run a planned selection

From the checkout root, install the test dependencies with
`pip install -e ".[test]"`. This example runs without accelerators or downloads.

```sh
export JAX_PLATFORMS=cpu
selection='not slow and not gpu and not cuda and not multi_device and not reference and not optional'
python -m pytest tests -q --strict-markers -m "$selection" --collect-only --inventory plan.json
python -m pytest tests -q -m "$selection" --expect-plan plan.json --inventory results.json
```

For a quick change, use a smaller directory or a single family in both commands.
The JSON inventory records each selected pytest ID, scope, claim, markers,
outcome and any failure or skip reason. Plan checks also record the requested
and resolved strategies. A plan records intent. A complete run requires at least
one case, successful collection and a pass for every selected ID.

- `--expect-plan` rejects missing or unexpected IDs before execution and
  requires completion. Keep the plan and result files separate.
- `--require-complete` enforces completion for the selected IDs without a saved
  plan. For exploratory runs omit both flags and use `-rs` to see skipped cases.
- `-m verification` selects checks against theory or numerical identities.
  `slow` marks expensive cases. `optional` flags optional integrations.
- `gpu` requires JAX on GPU. `cuda` requires the compiled CUDA kernels.
  Unset `JAX_PLATFORMS` before a GPU run. A static plan test on CPU exercises
  dispatch only. Use `multi_device` for sharding, including simulated CPU meshes.
- `reference` flags external inputs. GKW dump fixtures read
  `$GYARADAX_TEST_DATA` (default `~/.cache/gyaradax/test_data`). Missing runs
  skip unless `--download-test-data` is set. Size or SHA-256 mismatches against
  [the manifest](data/gkw_reference.json) fail. External EM runs use
  `GKW_EM_DATA_ROOT`. Live comparisons require `GKW_EXE` and `MPIRUN` or
  the corresponding executables on PATH.

```sh
python -m pytest -q tests/unit/test_solver_matrix.py tests/unit/test_execution_plan.py
XLA_FLAGS=--xla_force_host_platform_device_count=4 JAX_PLATFORMS=cpu \
  python -m pytest -q tests/integration/test_sharded_*.py -m 'multi_device and not cuda and not gpu' --require-complete
```

## Generate cases from coverage goals

1. **Small products.** Enumerate meaningful combinations with stable IDs.
   [Backend families](support/backends.py) apply FFT options only where the
   bracket runs. Attach requirements to parameters so collection is the same
   with or without the hardware.
2. **Constrained pairwise testing.** [The planning model](support/matrix.py)
   covers backend, electrons, closure, arithmetic, fields, collisions, fusion,
   mesh and evolution. Its 288 feasible rows project to 181 distinct pairs of
   axis values. A deterministic greedy selection covers these in 17 rows,
   starting with required higher-order interactions. [The audit](unit/test_solver_matrix.py)
   independently projects the domain to detect coverage holes. Extend the
   constraints and mandatory cases when semantics change. Test invalid requests
   and intentional fallbacks separately. This model covers a bounded dispatch
   domain. Numerical execution has its own integration cases.
3. **Metamorphic testing.** [Prepared solver checks](integration/test_prepared_solver.py)
   compare split and uninterrupted evolution and equivalent FFT layouts.
   Check the resolved strategy before comparing values so a fallback cannot
   impersonate a requested implementation.
4. **Generated properties.** [Spectrum tests](unit/test_spectral_properties.py)
   generate 64 real-source spectra on two fixed grids, including zero and
   constant inputs. NumPy supplies an independent layout oracle. Bound the
   number of JIT shapes, fix seeds and retain minimal failing examples.

## Scientific evidence

Keep small checks of references and estimators in pytest. Share the scorer and
decision criteria with the [study drivers](../verification/README.md).
For example, K4 has a dispersion root, a fit against synthetic signals, a
production RK4 regression and matched refinements. Each answers a different
question. Declare the error metric, bounds, observable, units and comparison
window before running. Report diagnostics and missing evidence separately.

The nine migrated [reports](../verification/README.md#saved-data-reports)
read saved data. Put new estimators and decisions in Python with tests.
Exploratory notebooks such as sensitivity analysis and inverse problems remain
examples.
