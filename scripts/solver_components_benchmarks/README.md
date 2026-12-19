# Solver component benchmarks

For per-kernel CUDA traffic, interface work and roofline estimates, use the [stencil analysis workflow](../../docs/performance/stencil-analysis.md).

Run these commands from the repository root with the solver environment active. Set `--device` to an assigned GPU index or use `-1` to keep the current visibility.

```bash
export PYTHONPATH=.
bench=scripts/solver_components_benchmarks
python "$bench/generate_baselines.py" --device -1
python "$bench/run_all.py" --device -1
python "$bench/bench_rk4_step.py" --device -1 --backend jax --nsteps 50
```

All commands accept `--config PATH`. The default is `configs/adiabatic/nonlinear/itg_high_shear.yaml`. Generate the seven reference archives in `baselines/` using the same configuration as the benchmarks. Preserve the reference archives when comparing implementations.

| Command | Measurement |
|---|---|
| `bench_apply_parallel.py` | Single and paired JAX parallel streaming stencils |
| `bench_apply_vpar.py` | Single and paired JAX velocity stencils |
| `bench_linear_rhs.py` | Full linear operator on JAX and available CUDA kernels |
| `bench_nonlinear.py` | Nonlinear bracket in both mixed precision and FP64 |
| `bench_phi_solve.py` | Adiabatic or kinetic potential solve |
| `bench_pack_spectrum.py` | FFT half-spectrum packing and unpacking |
| `bench_rk4_step.py` | Linear and nonlinear RK4 steps, with optional compiled scans |

The RK4 command accepts `--backend jax` or `--backend cuda`. By default it runs JAX and attempts CUDA. Add `--nsteps N` to time a scan against the single step or `--sweep` to measure lengths 1, 5, 10, 25, 50, 100 and 200. Both options can be combined.

The RK4 command and `run_all.py` accept `--mp` for mixed-precision RK4 FFTs. The standalone nonlinear command always measures both precisions. R2C is the default JAX layout. The nonlinear and RK4 commands accept `--z2z` to additionally measure the JAX complex FFT. CUDA uses its own bracket implementation.

[Timing](../_benchmark.py) uses three warmups and 15 synchronized trials per component. [Accuracy checks](common.py) print the relative L2 error against the saved output and mark values below `1e-10` as passing. Changing FFT layouts can exceed this threshold in mixed precision. Compare the same layout on both revisions to measure the effect of a code change.
