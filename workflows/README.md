# Research workflows

Use [verification](../verification/README.md) for a case with an independently derived prediction. Use this directory to vary the grid or physical regime, compare codes or estimate statistics from saved runs. Run the commands from the repository root with the solver environment. The optional `.[workflows]` extra installs statsmodels for the stationarity tests.

## Start with a small run

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
python -m workflows plan rk
python -m workflows run rk "$out/rk" --case D1 --case M1
python -m workflows summary rk "$out/rk" --case D1 --case M1
python -m workflows run linear "$out/linear" --case smoke
```

[The command line](__main__.py) selects points from a plan. Repeat `--case` for exact IDs. Use `--group` for a wave group such as `K4-critical`, an orbit closure such as `native`, or a linear family such as `tem`, `kinetic` or `em`. Workers can share an output directory if each uses a distinct zero-based `--shard` and the same `--count`. Use a separate directory for each plan because IDs can repeat across plans.

| Plan | What it measures | Complete report |
|---|---|---|
| `rk` | Analytic regressions at declared limits, except P1 to P4 and K4, which moved to `python -m verification` | `summary` gives pass, fail or missing |
| `linear` | Drift, TEM, CBC, Waltz and eigenmode scans | `summary` checks the traces and `re-score` writes the measurements to each case’s JSON file |
| `wave` | Damping, drive, resolution and time-step sensitivity | `report` writes signed shifts in `scores.csv` and repeats fits in `fit_windows.csv` |
| `suite`, `separatrix` | Native and linked SBP orbits at matched inputs | `report` writes `comparison.md` |
| An orbit ID such as `M4` | Refinement of a single model with a required `--substeps` | `report` writes `errors.csv` per closure |

The [archive](core.py) stores arrays in `ID.npz`, resolved inputs, source digests and execution metadata in `ID.run.json`, and the current score in `ID.json`. A run replaces the selected points. Use `resume` to fill absent manifests and check existing runs, `re-score` to publish fresh scores from saved traces or `summary` for a read-only check. Missing data, incompatible inputs, changed solver or producer sources, checksum errors and failed limits give a nonzero exit. Diagnostic points have no pass threshold. A report requires the complete plan. Older scan caches need a fresh run in the current format.

The linear smoke point runs eight windows and contributes to no scan. EM linear examples require `$GKW_EM_DATA_ROOT/em_apar_waltz/input.dat`. The differentiable examples share [one linear solve](differentiation.py). Set device visibility before starting the notebook kernel.

## External comparisons

Use `python -m workflows.comparisons.gkw_cases OUT --case geom_circ` to generate geometry and solver traces for a standard GKW input. Omit `--case` to generate all standard cases.

For a nonlinear reference, use `python -m workflows.comparisons.saturation RUN nonlinear.json --margin M`. Choose an absolute heat-flux margin in physical diagnostic units before viewing results. Each species needs full coverage and sufficient stationary samples. Spectral shape scores are descriptive. See [Production cases](../docs/applications/production.md) for the published comparisons and figures.

### Electromagnetic validation

The [validation workflow](em_validation/) reads the [test matrix and templates](../tests/data/em_validation/). Generate the EM registry and its input decks outside the checkout. The commands below assume `OUT` names a writable directory and `GKW_EXE` points to a GKW executable.

```sh
export GYARADAX_EM_ROOT="$OUT/data" GYARADAX_EM_REGISTRY="$OUT/registry/index.json"
python -m workflows.em_validation.matrix --input-dir "$OUT/inputs" \
    --settings-dir "$OUT/registry" --materialize --write-settings --check
python -m workflows.em_validation.run_gkw --gkw-exe "$GKW_EXE" --cases apar_only_steps_001
python -m workflows.em_validation.run_gyaradax --cases apar_only_steps_001
python -m workflows.em_validation.compare --cases apar_only_steps_001 --write-case-json --json
```

The last three commands accept the same `--registry`, `--data-root`, `--regime`, `--stage`, `--setting`, `--cases` and `--dry-run` options. [Registry selection](em_validation/registry.py) resolves each code's directory as `ROOT/REGIME/CODE/STAGE/CASE`. Comparisons interpolate onto observed GKW times within the overlap and record partial datasets. A case with no comparable channels exits unsuccessfully.

## Specialized runs

- [Wave controls](../docs/validation/waves.md) and [orbit refinements](../docs/validation/orbits.md) use the shared archive.
- [Collision relaxation](../docs/validation/relaxation.md) describes the finite-time reference calculations.
- [Cross-code figures](../docs/validation/crosscode.md) can be regenerated with `python -m workflows.comparisons.crosscode`.
