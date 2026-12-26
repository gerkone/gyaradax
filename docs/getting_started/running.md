# Running simulations

`gyaradax` is the single entry point. Everything that defines a run is in the YAML config ({doc}`configuration`). Command-line flags only override it.

```bash
gyaradax run     CONFIG [CONFIG ...]   # run one or several configs
gyaradax run     RUN_DIR               # resume / extend a previous run
gyaradax bench   CONFIG                # measure solver throughput
gyaradax convert GKW_DIR OUT.yaml      # YAML config from a GKW run directory
gyaradax info                          # devices, backends, versions
```

`python -m gyaradax ...` is the same command. `--dry-run` builds everything and prints the run summary without stepping.

## What the config decides

| Behaviour | Config key |
|---|---|
| adiabatic or kinetic electrons | `grid.adiabatic_electrons` |
| electromagnetic $A_\parallel$ / $B_\parallel$ | `solver.nlapar` / `solver.nlbpar` |
| collisions | a `collisions:` section |
| multi-GPU and multi-node layout | `sharding.n_gpus` or `sharding.n_gpus_{sp,vp,mu}` |
| backend | `solver.backend` (`jax`, `cuda`, `auto`) |
| run length | `solver.n_steps` |
| checkpoint cadence | `solver.dump_interval` x `solver.naverage` steps |

## Run directory

Every run writes into its output directory (`--output-dir`, default `outputs_<adiabatic|kinetic>_<run.name>`):

| File | Content |
|---|---|
| `config.yaml` | the input config with the command-line choices folded in |
| `geometry.pkl` | the geometry dict |
| `fluxes.npz`, `fluxes_em.npz`, `kxspec.npz`, `kyspec.npz`, `growth.npz`, `dt_history.npz` | diagnostic histories, one entry per block (`dt_history`: one per step, with the step used, the measured limit `dt_edge` and `retries`, and for the last step of each block the free energy removed by the integrator `damping` and the gradient `drive`) |
| `step_NNNNNN.npz` | restart snapshot (df, phi, state), refreshed every `--snapshot-every` blocks and after the last |
| `run_info.jsonl` | one line per invocation: command, host, git revision, start and target step |
| `DIVERGED` | written when df turns non-finite; the run stops at that block |

Resuming a snapshot requires the proposed timestep `next_dt`. Earlier snapshots and timestep histories use a different format and cannot be resumed in place.

Diagnostics are appended every block. The snapshot, the large file, is written every `--snapshot-every K` blocks (default 1) and after the last block. `--save-dumps` keeps every snapshot instead of only the latest.

The magnetic history contains the sum of the enabled flutter and compression channels. The growth diagnostic divides the log amplitude change by the sum of actual steps in the current averaging window. Restart snapshots must include `window_elapsed` to continue a partial window. Earlier snapshots lack this field and cannot be resumed by this version.

## Resuming

```bash
gyaradax run outputs_kinetic_my_case                  # continue up to solver.n_steps
gyaradax run outputs_kinetic_my_case --n-steps 2000   # or run 2000 more steps
gyaradax run my_case.yaml --resume-from outputs_kinetic_my_case/step_004000.npz
gyaradax run my_case.yaml --resume-from K03           # from a GKW K-file in run.data_dir
```

Resuming a run directory or a `.npz` snapshot requires an explicit `solver.parallel_closure` in the config being used. If an older config omits it, verify which stencil produced the snapshot and record that choice before resuming. The previous default was `native`. A fresh run can omit the key and uses `sbp_4_2_linked`. The `convert` command writes `native` for GKW inputs.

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

### Several nodes

Ask for more GPUs than one node has and start one process per node, each with all GPUs of its node. On Slurm:

```bash
#SBATCH -N 2
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=1
srun --gpu-bind=none gyaradax run configs/my_big_case.yaml --n-gpus 8
```

The config keys and flags are the same as on one node. The run spans the processes of the launch when its mesh needs more GPUs than `CUDA_VISIBLE_DEVICES` lists for one of them. A mesh that fits one process stays a separate run in each process, as before. Outside Slurm set `JAX_COORDINATOR_ADDRESS` (`host:port`), `JAX_NUM_PROCESSES` and `JAX_PROCESS_ID` for each process.

Species are split across nodes first, then $\mu$, so the node count must divide `n_gpus_sp * n_gpus_mu`. The $v_\parallel$ axis stays inside a node. All nodes need the same GPU type and must see the run directory. Process 0 prints the log and writes the run directory. Snapshots hold the whole distribution, so a run can resume on a different number of nodes. Scripts call `gyaradax.sharding.initialize()` before anything uses JAX's devices.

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

`bench` starts with a fresh distribution and excludes I/O from the timed blocks. After a separate warmup, it reports median throughput, dropping the first timed block when there are several. `--profile` adds the per-kernel breakdown. `--report results.json` records the effective config, revision, backend, devices, JAX allocator peaks, setup time, warmup and individual block times. With `--gkw-dir PATH` it also records GKW region totals from `perform.dat`, outer-loop timings from `perfloop.dat` and available Slurm job details. Check the number of RK steps per GKW loop before comparing rates.

For individual operators, generate reference outputs once, then check the next revision against the same directory.

```bash
cfg=configs/adiabatic/nonlinear/itg_high_shear.yaml
gyaradax bench "$cfg" --backend jax --dp --component all --write-baselines /tmp/gyx-dp
gyaradax bench "$cfg" --backend jax --dp --component all --check-baselines /tmp/gyx-dp
gyaradax bench "$cfg" --component rk4 --steps 50 --blocks 15 --report rk4.json
```

Select `parallel` or `vpar` for single and paired native stencils on unsharded JAX. Other choices are `linear` for the physical RHS, `nonlinear` for the bracket, `fields` for the coupled field solve, `spectrum` for JAX Z2Z gradient packing and forward half-spectrum unpacking on one parallel slice, and `rk4` for both linear and nonlinear steps. `all` skips isolated stencils on unsupported configurations. Each component starts from the same input for each synchronized trial.

The RK4 benchmark uses the solver's compiled scan. With `adaptive_dt: true`, the nonlinear timing includes the initial drift bound, stage measurements, retries and the proposal for the next step. RK4 baselines store the distribution and integration state. Regenerate single-step baselines that stored the potential.

Keep the config, step count and precision (`--mp` or `--dp`) fixed across revisions. Use separate baseline directories for different settings. Regenerate older `pack.npz` baselines because the pack benchmark now returns a full complex gradient spectrum. The command fails if any relative L2 error exceeds `--rtol` (default `1e-10`). A zero reference uses absolute L2 error.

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
