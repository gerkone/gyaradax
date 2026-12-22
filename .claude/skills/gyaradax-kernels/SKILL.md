---
name: gyaradax-kernels
description: Analyse, change and check gyaradax CUDA kernels or the JAX hot path (roofline gap, fusion, registers and spills, memory, accuracy, paired timing). Use for any performance, kernel, FFT or GPU memory work.
---

# Kernel work

Read `gyaradax/backends/AGENTS.md` first. References: `docs/performance/stencil-analysis.md` (analysis framework), `docs/performance/sbp-gpu-design.md` (SBP kernels), `gyaradax/backends/cuda_kernels/README.md` (build, bracket).

If the request is a design or diagnosis, stop after step 2 and report.

## 1. State the target

Name the physics variant (closure, damping, fields, collisions, electrons), the production grid, the GPU and the limit you expect: DRAM traffic, FP64 rate, shared memory, registers, launch count or memory capacity.

## 2. Analyse

```bash
JAX_PLATFORMS=cpu python -m gyaradax.performance CONFIG.yaml --scheme upwind --fields ab \
    --collision-frequency 0.001 --device h200 --output study.json --html study.html
```

This needs neither a GPU nor a built library. It covers linear, fixed-step, single-device FP64 steps. Start with the kernel that has the largest gap in milliseconds per step. Add `--ptxas BUILD_LOG` for registers and spills, `--trace` for timings and `--ncu` for counters. Counters need a GPU with profiler access.

## 3. Change

One idea at a time. Compile for every supported architecture and read the PTX or SASS of the changed kernel. Reject new spills. List every buffer added or removed.

## 4. Check

During iteration run only these two:

- **Accuracy:** the changed kernel against the JAX reference on two grids with different `ns`, `nkx` and `nky`. Expect about 1e-16 for the FP64 linear RHS, 1e-15 for the FP64 bracket and 1e-6 for the mixed bracket.
- **Speed:** old and new builds on the same exclusive GPU, alternated, after warmup.

Before the PR add the other field combinations and electron models the kernel serves, and a compute-sanitizer run for new memory access patterns. A change to the discrete operator also needs the physics evidence in `CONTRIBUTING.md`. A pure refactor can use a bitwise trajectory comparison instead (`XLA_FLAGS=--xla_gpu_autotune_level=0` on both sides).

## 5. Compare fairly

- Change one thing. Grid, `ns`, `nvpar`, `nmu`, species, fields, collisions, precision and GPU stay fixed.
- Name the baseline and its commit. Do not mix whole-step, kernel-activity and profiler replay times.
- Quote throughput with its full configuration. A collisionless A∥ number says nothing about a run with collisions and B∥.
- Discard timings from a shared GPU.

## 6. Report

Baseline, configuration, ms per step before and after, peak and scratch memory before and after, registers and spills per architecture, accuracy, and what remains between the result and the model. Say when a target was missed.
