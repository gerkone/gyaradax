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
| multi-GPU and multi-node layout | a `parallel:` section (`gpus`, `gpu_split`, `node_split`) |
| backend | `solver.backend` (`jax`, `cuda`, `auto`) |
| run length | `solver.n_steps` |
| checkpoint cadence | `solver.dump_interval` x `solver.naverage` steps |

## Run directory

Every run writes into its output directory (`--output-dir`, default `outputs_<adiabatic|kinetic>_<run.name>`):

| File | Content |
|---|---|
| `config.yaml` | the input config with the command-line choices folded in |
| `geometry.pkl` | the geometry dict |
| `fluxes.npz`, `fluxes_em.npz`, `kxspec.npz`, `kyspec.npz`, `growth.npz`, `dt_history.npz` | diagnostic histories, one entry per block (`dt_history`: one per step) |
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

A resumed run continues the solver state bitwise as if it had not stopped, appends to the histories and rewrites `config.yaml` with the new total. Flags still override the stored config, e.g. `--gpus 8` on the next leg (the split is chosen again). A run never mixes its outputs with another run's: starting a new trajectory in a directory that holds run outputs, or resuming an older snapshot while later ones exist, stops with an error unless `--overwrite` is given. `--from-scratch` cold-starts and ignores K-files and snapshots.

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
gyaradax run configs/my_big_case.yaml --gpus 8                          # first 8 visible GPUs
gyaradax run configs/my_big_case.yaml --device-list 0,1,2,3 --gpus all  # these four
gyaradax run configs/my_big_case.yaml --gpus 8 --gpu-split species=2,vpar=1,mu=4
```

or in the config:

```yaml
parallel:
  gpus: 8           # default 1; all = every GPU in the allocation
  gpu_split: auto   # or {species: 2, vpar: 1, mu: 4}
  node_split: auto  # or [species, mu]
```

The planner (`gyaradax.sharding.plan`) lists every split of the GPUs over species, $v_\parallel$ and $\mu$ that divides the grid and leaves at least two $v_\parallel$ points per GPU, estimates the time per step and the memory per GPU of each, and takes the cheapest; ties go to species, then $\mu$. 8 GPUs on a two-species grid with `nmu = 16` give species 2, $\mu$ 4. `--gpus`, `--gpu-split` and `--node-split` override the config; `--gpus` alone lets the planner choose the split again. `gyaradax shard-bench CONFIG --gpus N` times every valid split in blocks of 50 steps (shorter blocks overstate the time per step on several nodes) and ranks them next to the model's prediction. {doc}`../performance/index` discusses when sharding pays off.

**Several nodes.** Start one process per node (one Slurm task per node), each with all of its GPUs; the processes find each other through Slurm (or `JAX_COORDINATOR_ADDRESS`, `JAX_NUM_PROCESSES`, `JAX_PROCESS_ID`). JAX's Slurm detection would give each task only the GPU of its local task id, so `gyaradax.sharding.initialize` sets `JAX_LOCAL_DEVICE_IDS` to every GPU in `CUDA_VISIBLE_DEVICES` unless it is already set. On Slurm:

```bash
#SBATCH -N 4
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=1
srun --gpu-bind=none gyaradax run my_case.yaml --gpus all   # all 16
```

Each node holds a contiguous block of the mesh: only species and $\mu$ are split across nodes, so the $v_\parallel$ halos stay on NVLink. Process 0 writes the run directory; snapshots are gathered to it. One task per GPU is not supported: the layout treats each process as a node, so a $v_\parallel$ split inside a node would count as crossing nodes and be refused, and every process would gather a full snapshot in host memory.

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
