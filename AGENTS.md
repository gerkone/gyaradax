# gyaradax

A gyrokinetic flux-tube solver in JAX with a CUDA backend: adiabatic or kinetic electrons, electrostatic or electromagnetic, collisions, multi-GPU. It began as a port of GKW. It now has its own parallel operator (summation by parts, SBP), a constrained Fourier origin, a linearized Landau collision operator and typed C++20 CUDA kernels. GKW is a comparison code, not the specification.

Development happens on `integration/release003` until it is released. Base work, reviews and runs on its fetched remote head, never on `master` or an unverified local copy.

## What decides whether a result is right

In this order:

1. Analytic theory and exact discrete identities (conservation, energy balance, dispersion roots). Cases: `verification/README.md`.
2. Convergence, from at least two resolutions per claim. A result at one coarse grid is a pilot.
3. Published results and other codes (CGYRO, GENE, GX, GKW) with matched physics.
4. The native stencil and `master`. Both are comparisons. The native stencil and GKW have known electromagnetic and parallel-grid instabilities, so differing from them is not a failure and matching them is not proof.

Bitwise identity is a regression check for pure refactors. It is never the goal and never a reason to hold back a better kernel or scheme. Name the reference and the observable in every claim.

## Choosing the solver setup

| Key | Values | Rule |
|---|---|---|
| `parallel_closure` | `sbp_4_2_linked` (default), `native` | SBP is the operator under development and verification. Use `native` only as a labelled reference. |
| `sbp_damping` | `curvature` (default), `upwind` | Different dissipation forms. State which one a run uses. |
| `sbp_origin` | `constrained` (default), `frozen` | The constrained origin needs odd `ns` for kinetic electrostatic runs, and kinetic electrons with `nlapar` for EM. Use `frozen` only where constrained is unsupported or as a labelled comparison. |
| `sbp_disp` | `0.1` (default) | Damping strength of the SBP closure. Curvature and upwind respond differently to the same number. An error with `native`. |
| `disp_par` | `1.0` (default) | Dissipation of the `native` stencil, as in GKW. An error with SBP. Never carry a value between the two keys. |
| `backend` | `cuda` (default), `jax`, `auto` | Production and timing use `cuda`. `jax` is for gradients, CPU and per-kernel references. |
| `mixed_precision` | `true` (default) | FP32 FFTs in the bracket. State and linear terms stay FP64. |

- SBP needs at least eight parallel cells per block. If a grid must be odd, round up.
- A config that omits `parallel_closure` runs SBP. `gyaradax convert` writes GKW decks as `native`, but loading a deck from Python defaults to SBP and ignores the deck's `disp_par`. Pass `parallel_closure="native"` to match GKW.
- When matching another code, check that every input is supported by both codes and recorded with its source: collision model, dissipation, geometry, normalisation, resolution.

## Before starting a run

Print the plan with `gyaradax run CONFIG --dry-run` and compare it with the goal of the experiment. It runs the full precompute, which can take minutes for SBP. Report these together: goal, commit, closure, damping, origin, `sbp_disp` or `disp_par`, backend, precision, fields, collisions, grid, GPU, expected steps/s and hours, stop condition. A run that verifies SBP must show SBP in this table.

- Build the CUDA library from the same commit as the Python code. Do not mix files from other worktrees.
- Smoke test a few hundred steps on the production config. Estimate the cost from that, not from another grid or physics setup.
- Set a maximum step count or time. Linear runs are cheap: if one takes hours, find out why before continuing. The built-in growth-rate test uses a window of `naverage` steps, which is too short for nearly degenerate modes at small timesteps.
- Finite is not healthy. Watch flux level and trend against the expected range, the timestep and the spectra at the grid edge. Report growing or implausible fluxes as a problem.
- If a run fails, keep the checkpoint and report the cause. Do not patch the solver to get a run through.

## Working on the code

- **Research questions** (numerics, CFL, damping, collisions): give the formulation, assumptions, guarantees, prior work and cost first. Write code after the approach is agreed.
- **Investigate, look up, plan, design, review:** read only. No edits and no runs.
- **General solutions:** kernels and schemes must work across grids, species, field combinations and GPUs. No constants tuned to one grid. Do not preserve a poor design to keep a diff small.
- **Changed defaults:** list every caller first (CLI, resume, workflows, quasilinear, interop, tests) and test those paths. A resumed run must keep its original operator.
- **Scope:** one concern per PR. Solver changes and cleanup go in separate PRs. Leave unrelated uncommitted work alone.
- **Cleanup:** remove superseded code and its references. Benchmarks, verification cases, reference data, warm starts and reports are not dead code. List them and ask.
- **CUDA kernels:** read `gyaradax/backends/AGENTS.md` and use the `gyaradax-kernels` skill.

## Tests

- Run the tests that cover the change, with a timeout. `tests/README.md` explains directories and markers.
- For a removal or refactor: the affected tests and one import or build check. Long runs, multi-GPU matrices and the full suite only on request or before a release merge.
- Report skipped tests. Many skip without the reference data in `$GYARADAX_TEST_DATA`, and a skipped test is not a pass.
- Use a fresh Python process after editing `gyaradax/`. JAX keeps compiled functions.
- Numerics changes also need the physics evidence in `CONTRIBUTING.md`.

## Git

- Create branches, worktrees, tags or PRs only when asked. No archive or backup branches. Git history is the backup.
- Dependent PRs use `gh stack`, based on `integration/release003`. Restack first, adapt code in a separate step.
- When reporting line counts, name the base commit.
- Campaign scripts, logs, profiles and run output stay out of the repository.

## Where things are

| Path | What |
|---|---|
| `gyaradax/core/params.py` | `GKParams`: every run parameter, YAML and `input.dat` loading |
| `gyaradax/operators/` | precompute, stencils, field solves, collisions |
| `gyaradax/operators/sbp_*.py`, `core/sbp.py` | SBP streaming, constrained origin, Landau blocks and their tables |
| `gyaradax/solver/` | RK4, driver (`prepare_solver`, `gksolve`, `gksimulate`), CFL, eigenvalue solver |
| `gyaradax/backends/` | strategy planning, JAX backend (`jax/`), CUDA bindings (`cuda/`), kernels (`cuda_kernels/`) |
| `gyaradax/performance/` | roofline, schedule and fusion analysis of the composed kernels |
| `gyaradax/interop/` | conversion to and from GKW, CGYRO, GENE and GX |
| `gyaradax/geometry/`, `diagnostics/`, `io/`, `sharding.py` | geometries and kx connectivity, fluxes and plots, run directories, multi-GPU |
| `gyaradax/quasilinear/`, `transport/` | quasilinear rules, TORAX coupling |
| `verification/` | analytic cases with independent predictions |
| `workflows/` | cross-code comparisons, statistics, collision and electromagnetic campaigns |

| Topic | Read |
|---|---|
| Equations, grids, boundaries, differences from GKW | `docs/numerics/index.md` |
| SBP damping and origin | `docs/numerics/sbp-upwind.md`, `docs/numerics/sbp-origin.md` |
| Config keys, commands, run directories | `docs/getting_started/configuration.md`, `running.md` |
| CUDA build | `docs/getting_started/installation.md`, `gyaradax/backends/cuda_kernels/README.md` |
| Performance and kernel analysis | `docs/performance/` |

`docs/PROMPT.md` and `docs/validation/development.md` describe how the original port was made. They are history, not current rules.

## Pitfalls

- `drive_scale = 0` removes Term VIII (needed for GAMs and correct turbulence). Never set it.
- Rosenbluth-Hinton test: `rlt = rln = 0`, all `disp_* = 0`, `drive_scale = 1`.
- The CUDA kernels are not differentiable.
- Turbulent runs decorrelate. Compare averages and spectra over a stationary window, not trajectories.

## Style

- **Comments:** one line, lowercase, only on lines that are hard to read. No history, measurements or reasons in code. Those go in the docs or the PR.
- **Docstrings:** Google style, what the module, class or function is or does. None on trivial functions or functions under 5 lines.
- **Prose** (docs, PRs, commits): dry and simple, no em dashes. Markdown: one line per paragraph.
- **Explicit:** no hidden switches, special cases or thresholds that change results.

## Skills

`gyaradax-cli` (configure, run, resume), `gyaradax-plot` (figures and comparisons), `gyaradax-kernels` (analyse, change and check CUDA kernels).
