# Running simulations

`gyaradax` is the single entry point. Everything that defines a run is in the YAML config ({doc}`configuration`). Command-line flags only override it.

```bash
gyaradax run     CONFIG [CONFIG ...]   # run one or several configs
gyaradax run     RUN_DIR               # resume / extend a previous run
gyaradax bench   CONFIG                # measure solver throughput
gyaradax convert GKW_DIR OUT.yaml      # YAML config from a GKW run directory
gyaradax datagen CONFIG ... --out DIR  # run configs as Slurm jobs (or on local GPUs) into a dataset
gyaradax info                          # devices, backends, versions
```

`python -m gyaradax ...` is the same command. `--dry-run` builds everything and prints the run summary without stepping.

## What the config decides

| Behaviour | Config key |
|---|---|
| adiabatic or kinetic electrons | `grid.adiabatic_electrons` |
| electromagnetic $A_\parallel$ / $B_\parallel$ | `solver.nlapar` / `solver.nlbpar` |
| collisions | a `collisions:` section |
| multi-GPU layout | `sharding.n_gpus` or `sharding.n_gpus_{sp,vp,mu}` |
| backend | `solver.backend` (`jax`, `cuda`, `auto`) |
| run length | `solver.n_steps` |
| checkpoint cadence | `solver.dump_interval` x `solver.naverage` steps |

## Run directory

Every run writes into its output directory (`--output-dir`, default `outputs_<adiabatic|kinetic>_<run.name>`):

| File | Content |
|---|---|
| `config.yaml` | the input config with the command-line choices folded in |
| `geometry.pkl` | the geometry dict |
| `fluxes.npz`, `fluxes_em.npz`, `fluxspec.npz`, `kxspec.npz`, `kyspec.npz`, `growth.npz`, `dt_history.npz` | diagnostic histories, one entry per block (`dt_history`: one per step); `fluxspec`: electrostatic heat flux per species and ky, summed over kx, shape (n, species, ky) |
| `step_NNNNNN.npz` | restart snapshot (df, phi, state), refreshed every `--snapshot-every` blocks and after the last |
| `run_info.jsonl` | one line per invocation: command, host, git revision, start and target step |
| `DIVERGED` | written when df turns non-finite; the run stops at that block |

Diagnostics are appended every block. The snapshot, the large file, is written every `--snapshot-every K` blocks (default 1) and after the last block. `--save-dumps` keeps every snapshot instead of only the latest.

## Resuming

```bash
gyaradax run outputs_kinetic_my_case                  # continue up to solver.n_steps
gyaradax run outputs_kinetic_my_case --n-steps 2000   # or run 2000 more steps
gyaradax run my_case.yaml --resume-from outputs_kinetic_my_case/step_004000.npz
gyaradax run my_case.yaml --resume-from K03           # from a GKW K-file in run.data_dir
```

A resumed run continues the solver state bitwise as if it had not stopped, appends to the histories and rewrites `config.yaml` with the new total. Flags still override the stored config, e.g. `--n-gpus 8` on the next leg. A run never mixes its outputs with another run's: starting a new trajectory in a directory that holds run outputs, or resuming an older snapshot while later ones exist, stops with an error unless `--overwrite` is given. `--from-scratch` cold-starts and ignores K-files and snapshots.

## Batched runs

Configs that share the grid and the static parameters run batched under one `jax.vmap`. Each writes its own run directory exactly as a single run would:

```bash
gyaradax run configs/adiabatic/nonlinear/itg_high_shear.yaml configs/adiabatic/nonlinear/itg_weak_drive.yaml
gyaradax run configs/adiabatic/nonlinear/itg_high_shear.yaml configs/adiabatic/nonlinear/itg_weak_drive.yaml --output-dir scan   # scan/<run.name>
gyaradax run scan/itg_high_shear scan/itg_weak_drive --n-steps 2000                                     # resume both
```

Members may differ in array-valued settings (gradients, `beta`, ...). Configs that cannot share one solve (different grids, geometries, start steps, cadence, sharded runs, or different static parameters such as `dt`, the dissipation coefficients or the species masses) run one after another. A member that diverges stops writing while the others continue.

## Multi-GPU

```bash
gyaradax run configs/my_big_case.yaml --n-gpus 8             # first 8 visible GPUs
gyaradax run configs/my_big_case.yaml --device-list 0,1,2,3  # these four
```

or in the config:

```yaml
sharding:
  n_gpus: 8         # layout chosen from the grid
  # or one entry per axis:
  # n_gpus_sp: 2    # species (kinetic runs)
  # n_gpus_vp: 1    # vpar
  # n_gpus_mu: 4    # mu
```

The automatic layout fills species first, then mu, then vpar (8 GPUs on a two-species grid with `nmu = 16` give `sp = 2, mu = 4`). Before JAX starts the CLI checks that every axis divides its grid dimension and that enough GPUs are visible, and suggests a valid layout otherwise. Per-axis flags `--n-gpus-{sp,vp,mu}` override the config. {doc}`../performance/index` discusses when sharding pays off.

## Debug output

Off by default, written into the run directory:

```bash
gyaradax run my_case.yaml --telemetry   # telemetry.jsonl: per-block wall time, dt, memory
gyaradax run my_case.yaml --profile     # profile/ trace of one block + profile_summary.json
gyaradax run my_case.yaml --debug       # both
```

`telemetry.jsonl` has a `start` record (host, git revision, devices, backend, bracket version, precision, mesh, grid, relevant environment), the compile time, one record per block and an `end` record. `--profile` traces the first compiled block with the JAX profiler (open it in Perfetto or TensorBoard) and writes the GPU time per kernel to `profile_summary.json`.

## Benchmarking

```bash
gyaradax bench configs/adiabatic/nonlinear/itg_high_shear.yaml --device 0 --backend cuda --steps 100 --blocks 5
```

`bench` always cold-starts, does no I/O and reports the steady-state median steps per second (the first block carries the compilation), plus the peak device memory. `--profile` adds the per-kernel breakdown.

## Equally spaced frames

`--dump-dt DT` (config `solver.dump_dt`) puts the frames on an equally spaced time grid instead of every `--block-size` steps: the last step before each frame is shortened to land on it, so frame times are `t0 + k * DT` to round-off. Snapshots carry `t0`, so resumed legs continue the same grid. The run ends on the first frame at or after `--t-end` (config `solver.t_end`); `--n-blocks N` runs N more frames, and `--snapshot-every K` counts frames. Without `--dump-dt` the step-counted blocks are unchanged.

## Dataset output

`--dataset DIR` also writes the run as a run folder `DIR/<run_id>/` of the unified data schema of neugk-jax (`docs/dataset_schema.md` and `neugk_jax/dataset/schema.py` there). `--dataset-name` sets the run id, default `run.name`; it must be a run id of the dataset (`kv3_00000`: `a` or `k` for the mode, the generation, five digits), other names are refused. The folder holds only what the schema defines:

- `fields/f/NNNNNN.zstd16.bin`: df in real space, (re/im, species, vpar, mu, s, x, y), bf16, lossless zstd (`--dataset-bits bf16` stores it raw, `f32` unrounded).
- `fields/phi/NNNNNN.f32.bin`: phi in real space, (re/im, x, s, y), every ky mode, float32 (metadata `phi_layout: reim`).
- `diagnostics.npz`: per frame the time, step, fluxes per species, ky/kx spectra, the heat-flux spectrum `frames.fluxspec` (frames, species, ky; its ky sum is the heat flux), growth rate and the bf16 loss of the frame (`quality.*`: phi and fluxes recomputed from the stored df); the grids and parameters; the df and phi moments, computed when the run ends from frames at or after `--dataset-stats-from T` (`gyaradax dataset-stats RUN_FOLDER --from-time T` recomputes them). With `dataset.stats_from: .inf` in the config the run computes none, so frame files can be moved off while it runs.
- `manifest.json` and `conditions.json`: the configs, segments, frames and restart state, and where every metadata value is (`provenance.key_map`); the physics and geometry of the config. The documents are rewritten after every frame, `manifest.json` last.
- `restart/state.npz` and `restart/config.yaml`: df and solver state of the last frame and the leg's config, replaced when each leg ends (`--resume-dtype f32`, the default, or `f64`). `gyaradax run RUN_FOLDER --t-end T --output-dir OUT` extends the run in place from it. A leg that continues past the end of the config of frame 0 (its `solver.t_end`, or `solver.n_steps` without a time grid) is an extension: `extension_start` and a second segment in the manifest.
- `linear/`: a linear config (`solver.non_linear: false`) with the `--dataset-name` of a finished nonlinear run writes its final eigenmode into `linear/linear.bin` and `linear/linear_poten.bin` (spectral, float32) and the `linear_*` keys; a linear run without that run folder is refused. Every linear run also keeps its eigenmode in `eigenmode/` of its output folder (the two files and `eigenmode.json`), so it can run before or beside the nonlinear run without `--dataset`; `gyaradax dataset-linear RUN_FOLDER LINEAR_OUTPUT_DIR` attaches it later, with the same files and keys. With `--stop-on-settle` a linear run ends early (exit 0, eigenmode written) once the growth rates of the unstable ky vary by less than 1e-5 relative over 6 time units, or every ky's mean growth rate over the last 200 time units is below 0.02 (damped); without it the run goes to `t_end`. `--settle-mean-after T` adds a second rule from time T on, for modes that keep oscillating (two eigenmodes of close growth rate beating) and never meet the 1e-5 rule: the run also stops once the mean growth rate of every ky above 0.02 changes by at most 1e-4 between two successive 60-time-unit windows. A resumed linear run judges both rules on its `growth.npz` up to the restart time.

`--dataset-frames none` writes no frame files, for evaluation runs that keep their per-frame values in `diagnostics.npz` only. The df and phi moments accumulate frame by frame from the same rounded values. The accumulator is saved by solver step next to every snapshot of the run directory (`dataset_stats_NNNNNN.npz`, kept as long as its snapshot) and in `restart/state.npz`, so a run resumed from any snapshot, also after a hard kill, or extended from its run folder keeps exact statistics; without the matching accumulator the run stops before it writes. The metadata flags `frames_dropped` (the date) and `frames_dropped_count` (the number of frames). A run keeps the choice it was started with.

A dataset run needs `solver.backend` `jax` or `cuda` (not `auto`) and `geometry.geometry_model` in its config, so the run folder records both. Every metadata key has a place in the schema tree (`gyaradax/io/schema.py`); a key without one is refused.

A finished run folder passes `check_run` of the schema and goes to the dataset as it is. A run is finished when it holds the frames its config asks for (`t_end / dump_dt`, removed frames included), or when it is marked final. Two commands cover the cases the writer does not decide:

- `gyaradax dataset-final RUN_FOLDER --stopped decayed --message "..."` marks a run that ends early by design as final (`outcome.final`) and computes its statistics. A later leg sets `final` back to false. `--drop-frames` then deletes its frame files (stable runs keep only their per-frame values in `diagnostics.npz`) and sets `frames_dropped` and `frames_dropped_count`.
- `gyaradax dataset-cut RUN_FOLDER --before T` moves the frames before time T to the removed frames: their per-frame values go to `diagnostics.npz` (`removed.*`) and `manifest.removed_frames`, the kept frames are renumbered from 0 (`thinned_from` holds their index before the cut, `clipped_t_start` the first kept time), the restart state gets its new frame index and the statistics are recomputed. One cut per run, after it ended.

A new run refuses a run folder that holds the run of another run directory and needs a new `--dataset-name`. Resuming the run directory appends to the same run folder, dropping frames past the snapshot it resumes from.

`--stop-on-banding` ends a run whose zonal phi piles up at the s-Nyquist mode (share of the zonal power above 0.3 for 3 frames), with its snapshot and exit code 6. `--stop-on-stable` ends a nonlinear run as stable (exit 0) once, over the last 40 time units after t 50, every particle and heat flux stays below 1e-3 in absolute value and its largest does not grow, every ky > 0 mode of phi decays at a rate below -0.005 (least-squares fit of its energy over the second half of the window), and that rate stays below -0.005 when its change between the two halves is extrapolated over 100 time units, so a decaying transient over a weakly growing mode does not count. With `--dataset` the trajectory is then marked final (`outcome.stopped` decayed) and its frame files are dropped, as with `gyaradax dataset-final --stopped decayed --drop-frames`. The stop monitors combine (e.g. `--stop-on-banding --stop-on-stable`); the first that fires ends the run. A resumed run continues the monitor from `fluxes.npz` and `kyspec.npz` of its run directory. SIGTERM ends a run after the running block and its snapshot, exit code 75.

## Data generation

`gyaradax datagen` runs a list of configs, one `gyaradax run` per config, as Slurm jobs or on the GPUs of this machine.

On a Slurm cluster (the default) it submits one batch job per config and returns; Slurm places the jobs:

```bash
gyaradax datagen scan/*.yaml --out runs/scan --dataset /data/staging/kv3 --args "--backend cuda --stop-on-banding" \
    --sbatch "-p gpu --qos normal --time 24:00:00"
```

Each job asks for the GPUs its config needs (`--gres=gpu:N`) plus the `--sbatch` arguments (partition, QoS, account, time limit). The batch script goes to `OUT/<name>.sbatch` and the job id to `OUT/<name>.job`. Fifteen minutes before the job's time limit (`--slurm-stop SECONDS`, default 900), Slurm sends the job a signal. The run then finishes its running block, writes its snapshot and exits 75, and the job submits itself again. The new job resumes from the snapshot, so a run longer than the queue's time limit continues as a chain of jobs. To stop a run at its next snapshot without a new job, use `scancel --batch --signal=TERM JOBID`. A plain `scancel` kills the run; the next `gyaradax datagen` call resumes it from its last snapshot. Running the same command again skips the configs whose job is still queued or running.

With `--gpus` the runs execute on the GPUs of this machine instead, one config per GPU at a time:

```bash
gyaradax datagen scan/*.yaml --out runs/scan --gpus 0,1 --dataset /data/staging/kv3 --args "--backend cuda --stop-on-banding"
```

In both modes, each config runs in `OUT/<name>` (the file name without `.yaml`), writes the trajectory `<name>` and logs to `OUT/<name>.log`. With `--dataset`, `<name>` is the run id of the unified dataset (`kv3_00000`: `a` or `k` for the mode, the generation, five digits) and other names are refused. Running the same command again skips the runs that completed, diverged or banded (exit code 0, 2 or 6, kept in `OUT/<name>/datagen_exit`) and resumes the others from their last snapshot. A config runs on as many GPUs as its `sharding:` section asks for (`n_gpus: 2`, or `n_gpus_sp` x `n_gpus_vp` x `n_gpus_mu`; one without it). With `--gpus`, runs of different sizes share one GPU list. A run of N GPUs takes an aligned block of N from that list (pairs: 1st+2nd, 3rd+4th, ...; quads: 1st-4th, 5th-8th), which follows the usual NVLink pairs and quads; list the GPUs so that the blocks match the machine. Smaller runs fill free GPUs while a larger one waits for its block. `--per-gpu N` lets N one-GPU runs share each GPU at a time, for runs too small to fill a GPU (multi-GPU runs still take their GPUs alone).

## Command reference

Every command and flag, generated from the argument parser
({func}`gyaradax.cli.build_parser`). The CUDA kernel flags (`--fused-linear`,
`--linear-arith`, `--fused-bracket`) are explained in {doc}`../performance/index`.

```{eval-rst}
.. argparse::
   :module: gyaradax.cli
   :func: build_parser
   :prog: gyaradax
```
