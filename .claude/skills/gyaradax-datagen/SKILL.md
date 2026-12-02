---
name: gyaradax-datagen
description: Plan and run a data-generation campaign of gyaradax runs (kinetic or adiabatic, training or evaluation), as Slurm jobs on a cluster, on one machine, or over several machines with a shared filesystem with the agent as the scheduler; then finalize, add converged linear solves and report. Use for any new campaign or to continue one.
---

# Data generation

References: `docs/getting_started/running.md` (Dataset output, Data generation), `gyaradax/datagen.py`. Configs are made and checked as in the `gyaradax-cli` skill; GPU flags per family in `docs/performance/index.md`.

## A campaign

A campaign is a directory, named by its run prefix, that holds everything about it. The run prefix is the next free generation of the unified dataset (`kv3`, `av2`, ...; taken: av0, av0x, av1, kv0, kv1, kv1t, kv2, rv1teps), and every run is named `<prefix>_<5 digits>` (`kv3_00000`), unique in `summary/<mode>.parquet`; `gyaradax datagen --dataset` refuses other names. Each run writes its run folder of the unified data schema (neugk-jax `docs/dataset_schema.md`, `neugk_jax/dataset/schema.py`) directly into the staging folder, `DATASET/<run_id>/`; a finished one passes the schema's `check_run` and goes to the dataset as it is:

```
CAMPAIGN/
  README.md           purpose, design, numerics, decision log (template: example/README.md)
  make_configs.py     the design: ranges in, configs out (template: example/make_configs.py)
  configs/NAME.yaml   one per run; design.csv lists the sampled parameters
  order.txt           names in priority order; reserves commented out below the main runs
  campaign.env        PY, REPO (a checkout of this branch), DATASET (a staging folder, never the dataset), FLAGS per GPU family (example/campaign.env)
  runs/ logs/ claims/ queue.log   written by the workers
```

`example/` is a complete starting point: `configs/kinetic.yaml` and `configs/adiabatic.yaml` are production configs (kinetic 2x32x12x18x192x32, adiabatic 32x8x16x85x32; adaptive dt with the eigenvalue cap, frames every 2.2 t to t 500), and `make_configs.py` samples the ranges with scrambled Sobol, sets ikxspace (kinetic floor(6.53 |shat|); adiabatic rescaled so dx matches the stored set at any eps), adds optional collisions and writes reserves.

## Steps

1. **Design.** State what the campaign adds (a gap in the dataset, a test set) in README.md, with the ranges. Compare the planned points with the existing dataset (the page's pair plot) before running anything. Use reserves to replace runs that band or diverge.
2. **Configs.** Copy `example/` into the campaign, edit the constants of `make_configs.py`, run it, and dry-run one config: `gyaradax run configs/NAME_00000.yaml --dry-run`. Every config (or FLAGS) sets `solver.backend` (`cuda` or `jax`) and `geometry.geometry_model`; a dataset run refuses to start without them. Evaluation campaigns add `--dataset-frames none` to FLAGS.
3. **Smoke test.** Run one config for a few hours on the target GPU; check fluxes are finite, the rate (t per hour) and the cost to t 500; the smoke run continues as part of the campaign.
4. **Launch.** Slurm cluster (the default): `gyaradax datagen configs/*.yaml --out runs --dataset DIR --args "$FLAGS" --sbatch "-p PART --qos QOS --time 24:00:00"` submits one job per config and returns; jobs resubmit themselves before their time limit until the run ends. One machine without Slurm: add `--gpus 0,1,2,3` (detached; `--per-gpu N` for small runs). Several machines without Slurm: the worker below.
5. **Watch.** `python $SKILL/status.py CAMPAIGN` and the campaign page; check at the pace the runs move (hours), not in a tight loop.
6. **Outcomes.** done (exit 0): keep. diverged (2) or banded (6): keep the run directory, move the run folder out of the staging folder into a bad-runs area, queue a reserve. Stable runs (all modes decay) stopped before `t_end`: `gyaradax dataset-final RUN_FOLDER --stopped decayed --message "..."`, which marks them final (`outcome.final`) and computes their statistics. Write what went wrong and what was done (banding, restarts, cuts) into the campaign's README or a `NOTE.md` in the run directory, never into the run folder. `failed (code)` in status: read `logs/NAME.log`, fix, `rm -r claims/NAME`.
7. **Finalize.** Training runs keep their frames; review head cuts on the page and apply the accepted ones with `gyaradax dataset-cut RUN_FOLDER --before T` (the cut frames' values go to `removed.*` and `manifest.removed_frames`; the run stays complete, it is not marked final). Evaluation runs ran with `--dataset-frames none`: full history in `diagnostics.npz`, no frame files; keep the restart state and the newest snapshot. Extending a run past its `t_end` (`gyaradax run RUN_FOLDER --t-end T`) records `extension_start` and a second segment.
8. **Linear.** Every trajectory gets a converged linear solve of its config: the same config with `solver.non_linear: false`, run long enough that every growth rate in `growth.npz` has settled (up to t 5000, never a capped run), with `--dataset DIR --dataset-name NAME` once the nonlinear run has ended, so its eigenmode lands in `linear/` of the run folder.
9. **Report.** README log with a line per run (in the campaign folder, not in the run folders), and the page, rebuilt and republished at the end.
10. **Add.** Check every run folder with the schema's `check_run(RUN_FOLDER, deep=True)`, then the dataset maintainer adds the staging folder (neugk-jax `scripts/add_runs_to_unified.py --staging DATASET --mode MODE --campaign ID --split SPLIT`, dry run first; `--apply` needs the maintainer's OK). Nothing else goes into a run folder.

## Slurm

Submit from a login node with the campaign's `PY` and `REPO` in the environment (`sbatch` exports it to the jobs). Check the jobs with `squeue --me`, the run state with `status.py`, and the job chain of a run in `runs/NAME.log`. Stop one run at its next snapshot with `scancel --batch --signal=TERM JOBID` (job id in `runs/NAME.job`). Resubmit after a change with the same `gyaradax datagen` command; it skips finished runs and runs whose job is queued or running. Respect the cluster's budget rules before submitting many jobs.

## Several machines without Slurm: the agent is the scheduler

Requires one filesystem visible from every host.

1. **Place.** Find free GPUs (`rgpu --json --free` if available, else `nvidia-smi` per host). Never use a GPU someone else runs on or has reserved.
2. **Launch** one worker per GPU: `ssh HOST "nohup setsid bash $SKILL/worker.sh CAMPAIGN GPU > /dev/null 2>&1 < /dev/null &"` (`$SKILL` is this skill's directory). A worker waits for its GPU to be free, claims the next unfinished name of `order.txt` with an atomic `mkdir claims/NAME`, runs it with `gyaradax datagen`, and takes the next one until none is left. Interrupted runs (exit 75) release their claim, so any worker resumes them.
3. **Move or stop.** `touch CAMPAIGN/STOP.HOST.GPU` (or `STOP.HOST`, or `STOP` for all) so the worker takes nothing new, then `pkill -TERM -P PID` with the PID from `claims/NAME/who` (`HOST GPU PID`): the run finishes its block, writes its snapshot and exits 75, and its claim is released for another worker. Never kill by pattern (`pkill -f`).
4. **Record** every decision (moves, replacements, stops) as a line in `queue.log`.

## Campaign page

`page/build_page.py CAMPAIGN OUT.html --dataset DIR ... --existing "GLOB" [--eval]` fills `page/template.html` from disk: a lower-triangle pair plot of the campaign's parameters over an existing dataset, a progress table (20 rows per page), and per run the flux trace (linear or log10) with a head-cut cutter and an extend-by-Δt request. Publish it as an artifact with `capabilities: {db: {}}`. Decisions land in its database: `cuts/NAME` `{status: accept | keep, cut: t}` and `extend/NAME` `{dt, t_end}`; read them back with the artifact data tool, act on them (cut frames, `gyaradax run RUN_FOLDER --t-end T`), then rebuild and republish to the same URL. The cutter matters only for trajectories whose frames are kept; evaluation runs keep their full history (`--eval` shows plain traces). Adjust panels, parameters or collections to the campaign.

## Rules

- All runs of a campaign use the same code revision and flags, except GPU-specific kernel flags; say which host ran what.
- Production grids only; label any other grid as a test.
- Do not delete run directories, snapshots or run folders without the user's explicit OK.
- Re-running `gyaradax datagen` on a finished campaign is safe: it skips finished runs.
