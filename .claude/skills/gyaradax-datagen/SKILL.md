---
name: gyaradax-datagen
description: Plan and run a data-generation campaign of gyaradax runs (kinetic or adiabatic, training or evaluation), as Slurm jobs on a cluster or on the GPUs of one machine; then finalize, add converged linear solves and report. Use for any new campaign or to continue one.
---

# Data generation

References: `docs/getting_started/running.md` (Dataset output, Data generation), `gyaradax/datagen.py`. Configs are made and checked as in the `gyaradax-cli` skill; GPU flags per family in `docs/performance/index.md`.

## A campaign

A campaign is a directory, named by its run prefix, that holds everything about it. The run prefix is the next free generation of the unified dataset (`kv3`, `av2`, ...; taken: av0, av0x, av1, kv0, kv1, kv1t, kv2, rv1teps), and every run is named `<prefix>_<5 digits>` (`kv3_00000`), unique in `summary/<mode>.parquet`; `gyaradax datagen --dataset` refuses other names. Each run writes its run folder of the unified data schema (neugk-jax `docs/dataset_schema.md`, `neugk_jax/dataset/schema.py`) directly into the staging folder, `DATASET/<run_id>/`; a finished one passes the schema's `check_run` and goes to the dataset as it is:

```
CAMPAIGN/
  README.md           purpose, design, numerics, decision log (template: example/README.md)
  make_configs.py     the design: ranges in, configs out (template: example/make_configs.py)
  configs/NAME.yaml   one per run; reserves/ holds spare configs, design.csv lists the sampled parameters
  campaign.env        PY, REPO (a checkout of this branch), DATASET (a staging folder, never the dataset), FLAGS per GPU family (example/campaign.env)
  runs/               run directories, batch scripts, job ids and logs written by gyaradax datagen
```

`example/` is a complete starting point: `configs/kinetic.yaml` and `configs/adiabatic.yaml` are production configs (kinetic 2x32x12x18x192x32, adiabatic 32x8x16x85x32; adaptive dt with the eigenvalue cap, frames every 2.2 t to t 500), and `make_configs.py` samples the ranges with scrambled Sobol, sets each run's ikxspace with `ikxspace()` (by default the base config's radial box at every shat and eps; Lx = ikxspace / (|shat| ky_min), replace the function for another rule), adds optional collisions and writes reserves.

## Steps

1. **Design.** State what the campaign adds (a gap in the dataset, a test set) in README.md, with the ranges. Compare the planned points with the existing dataset before running anything. Replace runs that band or diverge with a config moved from `reserves/` to `configs/`.
2. **Configs.** Copy `example/` into the campaign, edit the constants of `make_configs.py`, run it, and dry-run one config: `gyaradax run configs/NAME_00000.yaml --dry-run`. Every config (or FLAGS) sets `solver.backend` (`cuda` or `jax`) and `geometry.geometry_model`; a dataset run refuses to start without them. Evaluation campaigns add `--dataset-frames none` to FLAGS.
3. **Smoke test.** Run one config for a few hours on the target GPU; check fluxes are finite, the rate (t per hour) and the cost to t 500; the smoke run continues as part of the campaign.
4. **Launch.** Slurm cluster (the default): `gyaradax datagen configs/*.yaml --out runs --dataset DIR --args "$FLAGS" --sbatch "-p PART --qos QOS --time 24:00:00"` submits one job per config and returns; jobs resubmit themselves before their time limit until the run ends. One machine without Slurm: add `--gpus 0,1,2,3` (`--per-gpu N` for small runs).
5. **Watch.** `squeue --me`, `runs/NAME.log` and the flux trace of each run; check at the pace the runs move (hours), not in a tight loop.
6. **Outcomes.** done (exit 0): keep. diverged (2) or banded (6): keep the run directory, move the run folder out of the staging folder into a bad-runs area, queue a reserve (move it to `configs/`, run `gyaradax datagen` again). Stable runs (very low flux, every mode decaying): with `--stop-on-stable` in FLAGS they stop themselves, are marked final and lose their frame files; otherwise stop them and run `gyaradax dataset-final RUN_FOLDER --stopped decayed --drop-frames --message "..."`, which marks them final (`outcome.final`), computes their statistics and deletes their frame files. Every run starts with frames; none is run twice. Write what went wrong and what was done (banding, restarts, cuts) into the campaign's README or a `NOTE.md` in the run directory, never into the run folder. Any other exit code: read `runs/NAME.log`, fix, run `gyaradax datagen` again.
7. **Finalize.** Training runs keep their frames; review head cuts on the flux traces and apply the accepted ones with `gyaradax dataset-cut RUN_FOLDER --before T` (the cut frames' values go to `removed.*` and `manifest.removed_frames`; the run stays complete, it is not marked final). Evaluation runs ran with `--dataset-frames none`: full history in `diagnostics.npz`, no frame files; keep the restart state and the newest snapshot. Extending a run past its `t_end` (`gyaradax run RUN_FOLDER --t-end T`) records `extension_start` and a second segment.
8. **Linear.** Every trajectory gets a converged linear solve of its config: the same config with `solver.non_linear: false`, run with `--stop-on-settle --settle-mean-after 100` and `t_end` 5000 so it ends once every growth rate has settled (or its window mean has, for beating modes) or every mode is damped (never a capped run), with `--dataset DIR --dataset-name NAME` once the nonlinear run has ended, so its eigenmode lands in `linear/` of the run folder.
9. **Report.** README log with a line per run, in the campaign folder, not in the run folders.
10. **Add.** Check every run folder with the schema's `check_run(RUN_FOLDER, deep=True)`, then the dataset maintainer adds the staging folder (neugk-jax `scripts/add_runs_to_unified.py --staging DATASET --mode MODE --campaign ID --split SPLIT`, dry run first; `--apply` needs the maintainer's OK). Nothing else goes into a run folder.

## Slurm

Submit from a login node with the campaign's `PY` and `REPO` in the environment (`sbatch` exports it to the jobs). Check the jobs with `squeue --me` and the job chain of a run in `runs/NAME.log`. Stop one run at its next snapshot with `scancel --batch --signal=TERM JOBID` (job id in `runs/NAME.job`). Resubmit after a change with the same `gyaradax datagen` command; it skips finished runs and runs whose job is queued or running. Respect the cluster's budget rules before submitting many jobs.

## Rules

- All runs of a campaign use the same code revision and flags, except GPU-specific kernel flags; say which host ran what.
- Production grids only; label any other grid as a test.
- Do not delete run directories, snapshots or run folders without the user's explicit OK.
- Re-running `gyaradax datagen` on a finished campaign is safe: it skips finished runs.
