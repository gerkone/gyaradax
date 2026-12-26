# Performance

```{toctree}
:maxdepth: 1

sbp-gpu-design
stencil-analysis
```

## Recommended settings

| Use | Settings |
|---|---|
| production nonlinear runs | `--backend cuda`, mixed precision (the default), `--fused-linear` |
| native stencil on B300 (weak FP64) | set `parallel_closure: native` before using `--linear-arith ds --fused-bracket` |
| gradients, bitwise references | `backend: jax` (the CUDA kernels are not differentiable) |
| grids that do not fit one GPU | `--n-gpus N`; close to the limit, `--mem-fraction 0.95` |

Every switch keeps the physics: the kernels are checked against the JAX reference per evaluation, and against previous versions over long runs ({doc}`../validation/development`). `gyaradax info` shows which kernels the installed library provides, and `gyaradax bench CONFIG` measures a config on your GPU.

See the [benchmark commands](../getting_started/running.md#benchmarking) for individual operators, numerical baselines and JSON reports with GKW timings.

## Throughput

The throughput tables below use the native parallel stencil. Set `parallel_closure: native` under `solver` in a copy of each benchmark config to run the same cases. The tables predate the shared volume sweep, which now runs the FP64 native stencil and always writes the RK update. The current default uses linked SBP with curvature damping. The linked SBP scaling results later on this page specify their own settings.

The two throughput grids are $(n_{sp}, n_{v_\parallel}, n_\mu, n_s, n_{k_x}, n_{k_y})$:

- adiabatic: `configs/adiabatic/nonlinear/itg_high_shear.yaml`, grid 32, 8, 16, 85, 32;
- kinetic: `configs/kinetic/nonlinear/benchmark.yaml`, grid 2, 32, 12, 18, 192, 32.

The columns are the backends and kernel options of the `solver` section:

- **JAX** uses `backend: jax`. The JAX measurements in these two tables predate the switch to packed Z2Z gradients.
- **CUDA** uses cuFFTDx for rows and cuFFT for columns. These measurements cover the versions and grids listed in the benchmark data.
- **fused_lin**: `fused_linear: true`. At the time of the measurements, one CUDA kernel per RK4 stage for the electrostatic linear RHS, with the collision stencil and the RK update. [Fused linear stage](#fused-linear-stage) describes the current meaning.
- **ds** uses `linear_arith: ds` with `parallel_closure: native`. The linear RHS in double-single arithmetic, pairs of FP32 numbers with about 48 bits, for GPUs with weak FP64.
- **fused_nl**: `fused_bracket: true`. The mixed-precision bracket packs and unpacks its data inside the cuFFT callbacks. Bitwise identical results on B300, also with collisions.

Steps per second in mixed precision, from `gyaradax bench` (median of four timed blocks of 30 steps, after compilation). The peak device memory during the run, from `nvidia-smi`, is in brackets in GB.

B300:

| grid | JAX | CUDA | + fused_lin + ds | + fused_lin + ds + fused_nl |
|---|---|---|---|---|
| adiabatic | 31.2 (5.9) | 85.5 (2.6) | **137.8** (3.2) | 136.8 (3.2) |
| kinetic | 4.25 (25.4) | 8.99 (20.2) | 16.6 (20.2) | **20.2** (20.2) |

H100:

| grid | JAX | CUDA | + fused_lin | + fused_lin + ds | + fused_lin + ds + fused_nl |
|---|---|---|---|---|---|
| adiabatic | 31.7 (5.8) | 90.1 (2.5) | **124.3** (3.6) | 120.5 (3.1) | 99.2 (3.1) |
| kinetic | 4.29 (25.3) | 9.61 (20.1) | **15.8** (20.1) | 15.5 (20.1) | 13.5 (20.1) |

On H100, `ds` makes no difference because its FP64 units are fast, and `fused_nl` is slower.

## Other codes

Separate timed simulations compare the same two physical cases across codes. The throughput table above reports median short-block timings and peak memory during those benchmarks. The comparison below reports the rate and peak memory measured during the specified simulation interval. For example, on H100 the short-block and simulation measurements give 3.6 and 3.2 GB for adiabatic electrons and 20.1 and 21.1 GB for kinetic electrons.

- **gyaradax**: fused_lin + ds + fused_nl on B300 and fused_lin on H100. Mixed precision. Velocity grids of $(n_{v_\parallel}, n_\mu)$ = (32, 8) adiabatic and (32, 12) kinetic. RK4, fixed step $0.01\,R/v_{th}$ adiabatic, adaptive step kinetic.
- **GKW (CPU)**: nonlinear GKW runs on the same grids, on CPU nodes: 64 Ice Lake cores (adiabatic) and 96 to 128 cores (kinetic). FP64, RK4, circular geometry.
- **[CGYRO](https://github.com/gafusion/gacode)**: gacode commit 1df9cdc, built with NVHPC 26.3 (OpenACC and cuFFT), one MPI rank per GPU. FP64, default velocity space $(n_\xi, n_{energy})$ = (16, 8). RK4 with a fixed step: $0.01\,R/v_{th}$ adiabatic, about $0.001\,R/v_{th}$ kinetic (a step 2.5 times larger exceeds its error limit). `COLLISION_MODEL=5`, its cheapest collision step, at zero collision frequency. 84 radial modes on the adiabatic grid.
- **[GENE](https://genecode.org)**: release 3.1, GPU build for compute capability 9.0 (H100), one MPI rank per GPU. FP64, $(n_{v_\parallel}, n_\mu)$ = (32, 8) adiabatic and (32, 12) kinetic with `lv = 3`, `lw = 9`, `hyp_z = -1`, `hyp_v = 0.2`. RK4 with its computed time step (`calc_dt`). Not built for the B300.
- **[GX](https://bitbucket.org/gyrokinetics/gx)**: commit 3865a53, FP32, Hermite-Laguerre velocity space $(N_m, N_l)$ = (8, 4), 16 points per poloidal turn, hyperdiffusion and hypercollisions on. RK3 with its CFL step (`cfl = 0.9`). The electrostatic kinetic case does not run in GX on this box (it needs a finite $\beta$), so it has no kinetic row.

The cross-code GPU runs use s-alpha test setups with the $q$, $\hat s$, $\epsilon$ and gradients of these two configs. They are electrostatic and collisionless, on the same $(n_s, n_{k_x}, n_{k_y})$ and the same box. Velocity-space discretisations and grid sizes are chosen per code for these timing tests. Nothing is printed or written during the timed steps, and compilation and start-up are left out. Each code keeps its own time stepper and dissipation, so the step sizes differ. The tables therefore report simulated time per wall-clock hour, in $[R/v_{th}]$/h, with the step rate measured over that same interval in brackets. Memory is the peak device memory from `nvidia-smi`, sampled every 0.5 s (JAX's own count for gyaradax is lower: 1.8 and 12.3 GB on H100).

Simulated time is measured in $R/v_{th}$, the time a thermal ion with $v_{th} = \sqrt{2T/m}$ takes to cross one major radius $R$ (GKW units, other codes converted). A rate of 1000 $[R/v_{th}]$/h means one hour of wall time advances the simulation by $1000\,R/v_{th}$. Higher is better.

- adiabatic: one run over $t \approx 50\,R/v_{th}$, through the linear phase into saturation.
- kinetic: the mean over five ion temperature gradients, 0.6 to 1.5 times the production $R/L_{T_i}$, each over about $0.1\,R/v_{th}$ from the same start. The adaptive steps change through a run, so other phases give other rates.

Adiabatic electrons:

| code | H100 rate | H100 memory | B300 rate | B300 memory |
|---|---|---|---|---|
| gyaradax | **4506.1** $[R/v_{th}]$/h (125.2 steps/s) | 3.2 GB | **4974.1** $[R/v_{th}]$/h (138.2 steps/s) | 3.3 GB |
| GKW (CPU)\* | 205.2 $[R/v_{th}]$/h (5.7 steps/s) | | 205.2 $[R/v_{th}]$/h (5.7 steps/s) | |
| CGYRO | 1305.7 $[R/v_{th}]$/h (36.3 steps/s) | 4.1 GB | 491.4 $[R/v_{th}]$/h (13.7 steps/s) | 4.2 GB |
| GENE | 792.2 $[R/v_{th}]$/h (20.3 steps/s) | 5.4 GB | not built | |
| GX (FP32) | 4393.3 $[R/v_{th}]$/h (229.2 steps/s) | 3.0 GB | 2349.1 $[R/v_{th}]$/h (122.5 steps/s) | 3.1 GB |

Kinetic electrons:

| code | H100 rate | H100 memory | B300 rate | B300 memory |
|---|---|---|---|---|
| gyaradax | **69.5** $[R/v_{th}]$/h (15.9 steps/s) | 21.1 GB | **83.6** $[R/v_{th}]$/h (19.2 steps/s) | 21.2 GB |
| GKW (CPU)\* | 5.0 to 9.0 $[R/v_{th}]$/h (0.8 to 1.0 steps/s) | | 5.0 to 9.0 $[R/v_{th}]$/h (0.8 to 1.0 steps/s) | |
| CGYRO | 28.7 $[R/v_{th}]$/h (7.4 steps/s) | 18.6 GB | 11.2 $[R/v_{th}]$/h (2.9 steps/s) | 18.7 GB |
| GENE | 13.9 $[R/v_{th}]$/h (3.5 steps/s) | 21.9 GB | not built | |
| GX (FP32) | not run | | not run | |

\* CPU runs, the same values in both columns; the timed configurations have no matching memory measurements. Comparisons between GPUs and CPUs depend on the hardware chosen and can be unfair. The kinetic GKW wall times come from file times and include start-up and output.

The H100 runs shared their node with other users' jobs, and the B300 runs shared theirs with jobs on other GPUs of the node.

## Where the time goes

Each RK4 stage solves the fields (velocity moments of the distribution), applies the linear operator (stencils, drifts, drives, dissipation, collisions) and, in nonlinear runs, the Poisson bracket. On H100 the bracket is the largest cost of a nonlinear step. The linear RHS is FP64-bound, so it takes a larger share on GPUs with weak FP64 such as the B300. The next section shows how each kernel was sped up.

`gyaradax bench CONFIG --profile` prints the GPU time per kernel of a timed block, and `gyaradax run ... --profile` writes the same breakdown to `profile_summary.json` in the run directory.

## Optimisations

The speed of `gyaradax` comes from a stack of changes, each building on the previous one. The first two stages are historical baselines using separate inverse transforms for each derivative. JAX now always uses the packed gradients introduced in stage 3. The stages below were measured one at a time on one B300 with `gyaradax bench` (median of four timed blocks of 30 steps, after compilation), with the two configs above. Every stage keeps all the changes above it and adds one. The total is about 13x on the adiabatic grid and 17x on the kinetic grid.

```{figure} ../_static/figs/perf/stages.png
:width: 100%
:class: paper-fig

Speed-up over JAX in FP64. Each label gives the gain over the preceding stage. Gray marks a slowdown.
```

| # | stage | setting | adiabatic | kinetic |
|---|---|---|---|---|
| 1 | JAX, FP64 | `mixed_precision: false` | 10.3 steps/s | 1.18 steps/s |
| 2 | + mixed precision | `mixed_precision: true` | 31.2 steps/s | 4.22 steps/s |
| 3 | + Z2Z packing | Current JAX mixed precision | 47.1 steps/s | 5.24 steps/s |
| 4 | + CUDA | 2D cuFFT reference | 71.3 steps/s | 7.98 steps/s |
| 5 | + cuFFTDx rows | `GYARADAX_BRACKET_MRAD=native` | 81.4 steps/s | 5.50 steps/s |
| 6 | + kx padding | automatic X padding | 85.6 steps/s | 9.35 steps/s |
| 7 | + fused linear stage | `fused_linear: true` | 100.5 steps/s | 13.0 steps/s |
| 8 | + double-single | `linear_arith: ds` | **137.7** steps/s | 17.8 steps/s |
| 9 | + fused bracket packing | `fused_bracket: true` | 136.8 steps/s | **20.2** steps/s |

Nonlinear RK4 steps per second on the adiabatic grid (32, 8, 16, 85, 32) and the kinetic grid (2, 32, 12, 18, 192, 32). At the kinetic grid’s native column length of 294, cuFFT needs three passes. Automatic padding selects a length that fits one pass. See {doc}`../validation/development` for the validation method.

### Mixed precision

The nonlinear bracket runs its FFTs in FP32. The linear terms, the field solve and the accumulated RHS stay in FP64. FP32 halves the memory traffic of the bracket.

### Z2Z packing

The bracket needs the x and y derivatives of the potential and of the distribution. The two derivatives of one field are real in real space, so they fit in the real and imaginary parts of one complex inverse FFT. Each stage uses two complex inverse transforms and one real forward transform of the bracket product. The gyro-averaged potential is not exactly Hermitian at $k_y = 0$, so that column is symmetrised first, otherwise the two channels leak into each other.

### CUDA kernels

With the native parallel closure the CUDA backend uses three kinds of kernels.

- **Linear RHS.** One kernel applies the parallel and $v_\parallel$ stencils, the drifts, the drives and the dissipation in one pass, for all species in one launch. The stencil coefficients come from small per-class tables.
- **Field moments.** The velocity moments behind the field solve, up to two per pass, with deterministic chunked sums.
- **Bracket.** cuFFT transforms the retained columns. cuFFTDx computes the row transforms and the real-space product.

```{figure} ../_static/figs/paper/stencil_fusion_v2.png
:width: 60%
:class: paper-fig

The linear RHS as one fused kernel.
```

```{figure} ../_static/figs/paper/cufft_lto_fusion_paper.png
:width: 60%
:class: paper-fig

The bracket as separate passes (left) and fused into cuFFT callbacks (right).
```

### CUDA stencil schedules

The FP64 stencils of both parallel closures run in one volume sweep. A run selects its boundary treatment, field terms, collisions and RK output as compile-time terms of the same code. The sweep uses local spatial differences with explicit halo rows and divides the field line into strips. The double-single stencil is a separate kernel that keeps whole field lines in a block and divides the binormal modes. Both share the register allocation model, tile balancing and launch code.

C++ templates fix the launch bounds when each kernel is compiled. By default this happens at build time. With `SELECTIVE_STENCILS`, selected sweep families compile and cache the requested specialization on first use. XLA prepares the launch once per stencil call site and device, using the local buffer shapes and attributes. The executable owns the plans. Repeated steps bind the current buffer addresses and stream without querying CUDA limits, opting into shared memory again or selecting another tile.

### Volume sweep

The CUDA backend uses specialized FP64 volume kernels for the native and linked SBP closures, with adiabatic or kinetic electrons and electrostatic or electromagnetic fields. The standalone RHS uses the same stencil as the integrated RK4 update. The bracket runs separately on the mixed distribution.

JAX supplies the collision contribution by default. With `fused_linear: true` and local velocity axes, the volume sweep evaluates the local nine-point collision stencil on the physical distribution before the linear mask. The taps at the same magnetic moment are added to the velocity weights and cost nothing extra. Each plane of the two neighbouring magnetic moments is read once. It adds to the rates of the previous, its own and the next velocity, so the sweep carries two partial rates instead of a window of samples. The neighbour samples and weights are copied one plane ahead like the other inputs. Blocks of neighbouring magnetic moments launch together and share these planes in L2. This avoids writing and rereading a full distribution of collision rates. When $v_\parallel$ or $\mu$ is split, the standalone CUDA collision kernel exchanges one plane with each neighbour and writes a local collision rate for the sweep. Momentum and energy conservation need the velocity moments of the self-collision rate, $\sum w\,C f = \sum (C^{\mathsf T} w) f$. The transposed weights are precomputed, so each stage carries the two moments of the next distribution together with the field moments, and the sweep adds the restoring terms. The separate collision paths apply the same moments to their rate. The constrained origin still uses its own Landau solve.

Each block covers one species, one magnetic moment and 16 adjacent Fourier points. The binormal index remains contiguous. The launch divides the spatial grid into balanced strips. Internal cuts load two halo rows for the native closure and curvature damping and three for upwinding. An SBP link uses four cells from the neighbouring block, a native link two.

Each thread sweeps parallel velocity with five velocity planes per spatial row. The standalone RHS needs no moment storage. RK stages accumulate charge, plus the SBP adjoint moment, speed-weighted charge, current and the conserved moments when required. The next field solve therefore reads no distribution, for either closure. The electromagnetic upwind RK sweep finishes the private velocity contraction before it opens the upwind flux window.

The sweep copies the distribution, the halo rows and the coefficient tables from global to shared memory asynchronously, one velocity step ahead. The copies bypass registers, and each step waits for the copies of the previous one before its barrier. One lane copies each table entry of a row, and the other lanes of the row read it from shared memory. The gyroaveraged fields stay in shared memory for the whole column, because they change only with the sign of the velocity. An open SBP end has no halo rows, so its slots carry the characteristic response instead. The native closure uses one-sided stencils there. Only the RK inputs are read directly, after a prefetch to L2.

With these copies the sweep no longer waits for table loads, and the shared memory pipe limits it. A complex value that differs between lanes costs four accesses per warp and a coefficient shared by a row costs one per real number. The number of values read per point therefore sets the speed, together with the resident warps that cover the remaining latency.

The compact schedule targets three blocks per SM with 72 registers and keeps the outgoing moments in shared memory. The wide schedule targets two blocks with 96 registers and keeps the moments in registers, which needs less shared memory per row and fewer accesses. Fused collisions add 8 registers to both. Each schedule derives its row capacity from the register budget and the device shared memory limits and balances the rows across its strips. The dispatcher takes the wide schedule when the sweep carries more than three moments, since each stored moment is read and written at every point. This covers electromagnetic curvature runs and all runs with conserving collisions. Otherwise it takes the compact schedule, unless that needs more strips, since every further strip repeats its halo rows. The measured third stage of an adaptive step adds its sums to the shared memory of the same sweep and always prefers the wide schedule. The `layout` argument of `gyaradax.backends.cuda.sweep.volume` takes `VolumeLayout.AUTOMATIC` (the default), `COMPACT` or `WIDE`. The forced layouts let the tests run both sweeps on any GPU and require identical outputs.

Each strip needs one thread row per halo slot, eight for SBP and four for the native closure. A compile-time check verifies that the minimum block size covers both halos.

Conservative parallel dissipation removes the damping of the field part of $h$. Its correction needs a projection of the damped distribution over velocity, which the native closure derives from the carried charge and speed-weighted charge. JAX solves for the reduced fields and the sweep adds them with a velocity factor per sign. When $v_\parallel$ is split, the native closure reads two velocity planes per side from an exchanged halo and the partial moments are summed over the devices.

The rest of this section applies to the SBP closure.

JAX solves for the stage fields from the carried moments. The CUDA field kernel contracts the adjoint response over species and magnetic moment at each spatial and Fourier point. With curvature damping it also applies the curvature stencil to the charge or speed-weighted charge and contracts the projected response. JAX then applies the surface maps and lifts. [Characteristic upwinding](../numerics/sbp-upwind.md) uses separate projection and pole kernels before the volume sweep. With two species and 32 paired velocity nodes, the rank-two FP64 tensor core solve assigns the two incident directions to separate warps. Each warp stages just its even and odd channels and accumulates its own output across pole batches. The generic solve handles other sizes, including an unpaired center node.

The face kernel projects the physical trace onto the magnetic moment basis at each active open end. The characteristic kernel applies the symmetric core in mirrored sums and differences on paired grids and in the full reduced basis on asymmetric grids. Only the reduced response $y=C B^T x$ passes to the volume kernel, which evaluates $-B y$ on the receiving rows. A fully linked grid skips both kernels.

At open ends the local SAT cancels the signed endpoint term of the streaming operator, leaving $-|V|/2$ on the local trace. At a reciprocal link the packed difference stencil includes the local part of the link correction and the modified row sum. Each of the four receiving rows also reads four samples from the neighbouring block. The field contribution applies the same link correction to the scaled gyroaveraged field. The drive is stored per unit $k_y$, so the velocity-dependent tables omit both Fourier axes. Electromagnetic volume, face and upwind projection kernels reconstruct the skin correction and $A_\parallel$ drive from the 4D Bessel table and a velocity factor rather than reading 6D coefficient arrays. The current weight is the product of a velocity factor and a 4D gyro factor, which carries the constrained-origin mask.

The volume kernel adds the scaled bracket after the linear mask. Stage one writes the half-step $g_2$ and its moments. Stage two reconstructs the running sum as $g_0+(g_2-g_0)/3$ before adding the second increment. This changes FP64 rounding. The subtraction uses the evolved distribution even in electromagnetic runs. Stage three overwrites the running sum. In nonlinear runs stage four overwrites the bracket with the RK result. The scan seeds the moments at entry and refreshes them after normalization.

The kinetic origin projection changes only $k_x=k_y=0$. After the fused fourth stage, the solver recomputes the projected moments at that point and keeps the CUDA sums elsewhere. Those sums accumulate in velocity order, so the result can differ at roundoff from recomputing the full grid with paired velocities.

### cuFFTDx rows and kx padding

The CUDA bracket avoids transforming zero-padded columns by splitting the work into three passes.

1. a cuFFT column pass along $k_x$ on the retained $k_y$ columns only,
2. cuFFTDx kernels that prepare the potential rows and fuse the inverse distribution FFT, product and forward row FFT,
3. a column pass back on the kept columns.

The row kernels are compiled for fixed lengths (`CUFFTDX_NKY_MAX`, see {doc}`../getting_started/installation`). The column passes then use the smallest alias-free length that cuFFT runs as one kernel, instead of GKW's length: kx padding.

```{figure} ../_static/figs/diagrams/bracket_v6.png
:width: 65%

Two-dimensional transforms and the decomposition into column and row passes.
```

### Potential reuse and RK accumulation

With $A_\parallel$ enabled, the potential transforms prepare two gradients per species, magnetic moment and parallel position. The first includes the $B_\parallel$ correction when present. The second comes from $J_0 A_\parallel$. The distribution kernel combines them with the signed parallel velocity coefficient in real space. On the kinetic grid this uses 864 gradient planes compared with 13,824 for a potential evaluated at every parallel velocity.

Both FFT precisions apply the scale in FP64 at the final column store. Fused updates consume this complex128 bracket in place. Stages one through three overwrite it with the outgoing stage and stage four overwrites it with the result. Mixed FFT arithmetic remains FP32. The wider stores trade memory bandwidth for the ability to reuse RK storage. Stencil inputs that supply neighbouring points must remain live throughout the sweep.

The upwind projection stores both incident directions in window order. The pole solve reads the right projection at the preceding window, including across a field-line link. Each direction has one writer. Solves that stage all inputs before writing reuse both projection arrays for their corrections. The streaming scalar solve needs separate corrections when it revisits the inputs for multiple batches of poles. CUDA logs this case with the buffer sizes.

### Fused linear stage

The FP64 stencil always writes the RK4 accumulator and the next mixed stage directly from registers. With `fused_linear` it also evaluates the collisions. Without it, a separate JAX pass writes the collision rate.

The double-single stencil fuses the RK update and the local collisions only with `fused_linear`. Otherwise it returns the RHS, and XLA applies the update. It reads $v_\parallel$ planes from a ring in shared memory. With momentum or energy conservation its collisions run in the standalone CUDA kernel.

The field solve precedes the stencil. With $A_\parallel$ the stencil reconstructs $f=g+KA_\parallel$ on load, and collision taps at neighbouring magnetic moments use their own Bessel and Maxwellian factors. The nonlinear bracket and RK update still use $g$.

```{figure} ../_static/figs/diagrams/fused_linear.png
:width: 65%

One RK4 stage of the double-single stencil without (left) and with `fused_linear` (right).
```

### Double-single arithmetic

The linear RHS is limited by FP64 throughput: about 60 ps per grid point on H100 and 250 ps on B300, whose FP64 rate is far lower. `linear_arith: ds` evaluates it with pairs of FP32 numbers (about 48 bits) on the FP32 units. It agrees with FP64 to about 1e-14 per evaluation. On H100 it makes no difference. FP64 emulation on tensor cores or the integer units (Ozaki schemes) was measured as well and is slower for this operator, see `docs/cuda_experiments/ozaki/`.

### Fused bracket packing

In mixed precision the CUDA bracket packs the distribution and the potential into FP32 before the FFTs and unpacks the result after, using explicit kernels for each tile. `fused_bracket` moves both into the cuFFT load and store callbacks, as the FP64 path already does. This option leaves FP64 unchanged. On the benchmark grids above, fusion helped the kinetic case on B300 and slowed both cases on H100. The A100 tests also showed a slowdown.

Bitwise agreement depends on the FFT plan. On H200 with CUDA 13.4, both benchmark grids gave bitwise identical mixed-precision brackets with and without fusion at the automatic column lengths (128 and 288). Forcing `GYARADAX_BRACKET_MRAD=native` on the kinetic grid (294) changed the cuFFT factorization from three passes to two with fusion. The relative L2 difference between the two brackets was $1.2\times 10^{-6}$ on a seeded perturbation. Keep the FFT length and fusion setting fixed when comparing trajectories bitwise.

### Electrostatic row FFTs

With 32 retained ky modes and a 96-point row FFT, the mixed-precision distribution kernel specializes the mode count and omits the electromagnetic terms. After the forward FFT, a block barrier lets the Hermitian split reuse the FFT scratch space. This applies with either setting of `fused_bracket`.

On an RTX 3090, Nsight Compute measured about 24.5% achieved occupancy on both benchmark grids, up from 16.5%. Shared memory fell from 48 to 24 KiB per block and register use from 175 to 163 per thread, with no spills. With callback packing enabled, median bracket time over 12 alternating measurements fell from 1.900 to 1.831 ms adiabatic and from 14.140 to 13.777 ms kinetic. These timings exclude profiler replay.

## Grid sizes and FFT lengths

The bracket runs on the dealiased real-space grid. Its lengths are GKW's:

- along y, `mphi` starts at `3 nky - 2`, rounded up to an even length with prime factors at most 7, or to a power of two if one lies within 16.
- along x, `mrad` starts at `ceil(1.5 (nkx + 1)) + 1`, rounded up to a length with prime factors at most 7, or to a power of two within 8.

| nky | 8 | 16 | 24 | 32 | 40 | 48 | 64 | 96 | 128 |
|---|---|---|---|---|---|---|---|---|---|
| mphi | 32 | 64 | 70 | 96 | 128 | 144 | 192 | 288 | 384 |

| nkx | 43 | 55 | 63 | 85 | 95 | 127 | 191 | 255 |
|---|---|---|---|---|---|---|---|---|
| mrad | 70 | 90 | 98 | 135 | 147 | 196 | 294 | 392 |

Hints:

- Powers of two and lengths of few prime factors run fastest in cuFFT. `nky = 40` gives `mphi = 128` for little more than `nky = 32` costs.
- The CUDA bracket has a cuFFTDx row kernel for every `nky` up to `CUFFTDX_NKY_MAX` (build option, default 192). Lengths cuFFTDx can only run with a workspace (70, 90, 98, 140, ...) are replaced by the next built length that is still alias free, so only round-off changes (`nky = 24` runs at 80).
- Along x the column passes pick the smallest alias-free length that cuFFT runs as a single kernel (the GKW length 294 at `nkx = 191` needs three passes). `GYARADAX_BRACKET_MRAD=native|auto|N` overrides the choice.
- Odd distribution batches use a zero partner in the last paired transform. If no compiled length covers the grid, rebuild with a larger `CUFFTDX_NKY_MAX`.
- Double-single arithmetic needs an electrostatic run without conservative parallel dissipation, `ns <= 576` and fewer than 2^31 points per device. Other runs use the FP64 volume sweep and report the reason. The volume sweep needs `ns >= 4` for the native closure. With `fused_linear`, collisions run in the separate CUDA pass when $v_\parallel$ or $\mu$ is split.

## Memory

The CUDA bracket keeps one reusable scratch allocation per device outside XLA's pool. A tile spans one species, one magnetic moment, all $n_s$ positions and at most eight local parallel velocities. The potential gradients are reused across velocities when separable. The forward transform overwrites the nonnegative bands of the inverse transform.

For $D = n_s \min(8,n_{v,\mathrm{local}})$ distribution planes, the potential plane count $P$ is $n_s$ for a shared potential and $2n_s$ with separable $A_\parallel$. The tile contains $m_{\mathrm{rad}}[(2n_{k_y}-1)\max(D,P) + m_\phi P]$ complex numbers. Allow for alignment and the largest cuFFT work area among the column passes.

At 257 × 65 with $n_s=48$, separable $A_\parallel$, at least eight local velocities and padded lengths 392 × 196, the tile occupies 204.42 MiB in mixed precision or 408.84 MiB in FP64. The device retains the largest allocation it has needed. Streams wait for the previous bracket to finish before reusing it. These figures exclude solver inputs, outputs, callback metadata, cuFFT work space and XLA temporaries. Debug logging reports workspace growth and the per-device sizes of separate solver terms before compiler fusion or reuse.

For example, one complex128 distribution at $(2,48,8,48,257,65)$ occupies 9.18 GiB. With rank-two upwinding, each projected direction occupies 2.29 GiB. A compiled three-step H200 scan with linked SBP, the constrained origin, both magnetic fields and fused collisions used 33.26 GiB of XLA temporary storage in both precisions. The compiler assigned each bracket to its outgoing RK buffer and each upwind correction to its projection. The scan inputs, outputs and external FFT workspace are additional. Buffer placement can change with the compiler and surrounding computation.

The CLI runs with `XLA_PYTHON_CLIENT_PREALLOCATE=false`. On grids near the device limit the pool can fragment during setup, so that a large allocation fails although the compiled peak fits. `--mem-fraction 0.95` or `XLA_PYTHON_CLIENT_ALLOCATOR=platform` avoid it, and so does sharding.

## Multi-GPU

The distribution function is sharded over species, $v_\parallel$ and $\mu$ (`jax.sharding`). The kernels and the bracket run on each device's local block through `shard_map`. The native closure reduces field moments across devices and exchanges two neighbouring planes per stage when $v_\parallel$ is split. The collision stencil exchanges one plane on each split velocity axis.

On two B300 a 2, 64, 16, 32, 85, 64 grid with $A_\parallel + B_\parallel$ goes from 593 to 292 ms per step (CUDA, `mu = 2`). Small grids gain less: the per-step reductions and kernel launches weigh more. Sharded runs match a single device at round-off, not bitwise, because the field moments are summed per shard. Shard over GPUs that are connected by NVLink. On machines whose GPUs only connect through the host, check that NCCL collectives between the GPUs give correct sums before trusting a sharded run.

Linked SBP supports species, $v_\parallel$ and $\mu$ splits with `backend: jax`. The open-face solve projects the traces onto the coupled $\mu$ basis before combining them across devices. The constrained origin gathers the $k_x=k_y=0$ plane for the projection, rate and reported potential. Each device holds the face corrections and origin factors, including the Landau matrices, for the lifetime of the prepared solver. The distribution stays sharded.

On CUDA, split SBP over species and $\mu$. The sweep keeps $v_\parallel$ local. Each $\mu$ block must accommodate the open-face rank. Use fewer $\mu$ partitions or select `backend: jax` if the block is too small. The CUDA field contractions sum the local contributions before lifting the fields.

With upwinding, the volume solve couples all species and parallel velocities at each $k_y$. If species are split and the number of $k_y$ modes is divisible by the device count $P$, each GPU solves a distinct interval of $k_y$. The devices reduce the two projections over $\mu$, exchange species for Fourier modes, then return the corrections to the local species. The distribution and its FFTs stay on the velocity mesh. For a pure $\mu$ split or uneven mode counts, the devices sum over $\mu$ and gather any split species before solving all modes locally.

Each projected direction in the tiled pole solve occupies $16 N_{\rm sp} N_v r N_s N_{kx} N_{ky}/P$ bytes per device in FP64 for basis rank $r$. The solve reuses its inputs for the corrections when the kernel reads each input once. On the kinetic electrostatic grid with linked upwinding, the four-device solve operates on 26.86 MiB per direction. The largest exchanged array is 53.72 MiB. Gathering both species before the solve would require 107.44 MiB per direction.

### Several nodes

One JAX process runs per node and holds a contiguous block of the mesh ({doc}`../getting_started/running`). Only species and $\mu$ are split across nodes, so the field reductions and the $\mu$ plane of the collision stencil cross the network and the $v_\parallel$ halo does not. The SBP tables are built whole on one GPU of every node before each node places its blocks. A snapshot is gathered in slices of about 1 GiB along $k_y$, which every device holds for a moment. The order of the reductions depends on the device layout, so runs on different node counts agree at round-off, not bitwise.

### Estimating JAX SBP scaling

On a fixed grid, start with the one-device step time divided by the device count $P$. The bracket transforms only the last two axes, so the FFTs and most volume work run on local blocks. Add four sets of field reductions and open-face communication per RK4 step. For a split in $v_\parallel$, add one exchange of two planes with each neighbour per stage. The skew derivative and fourth difference share that halo. The velocity moments use signed weights on each device, so reflected velocities need only meet in the reduced solves. Fluxes reduce over local velocities before combining species results at the end of a block.

For a rough estimate on the electrostatic kinetic grid, a complex FP64 field occupies $16 \times 18 \times 191 \times 32$ bytes (1.68 MiB). Use one reduction of three such fields and one reduction of the projected faces (10.27 MiB) as a proxy for each stage. The two-plane halo on a pure velocity split is 80.58 MiB per neighbour. These are message sizes, not cumulative network traffic. With the measured collective times $t_f$, $t_b$ and $t_h$, the estimate is

$$
T(P) \simeq T(1)/P + 4(t_f + t_b + t_h).
$$

Set $t_h=0$ when all parallel velocities are local. This estimate omits overlap, repeated work on replicated fields and changes in local FFT batching. The constrained origin, upwind damping and collisions have additional communication.

On a single node with eight NVLink-connected H200s and JAX 0.12.1, the field and face reductions together took 0.097, 0.125 and 0.149 ms per stage on 2, 4 and 8 GPUs. The bidirectional halo on two GPUs took 0.355 ms. These timings use the median of seven runs of 40 consecutive operations on device.

### Linked SBP with upwind damping on H200

The kinetic benchmark uses `configs/kinetic/nonlinear/benchmark.yaml` with `parallel_closure: sbp_4_2_linked`, `sbp_damping: upwind` and mixed precision (FP32 FFTs, FP64 linear terms). The grid is $2 \times 32 \times 12 \times 18 \times 191 \times 32$. After a 100-step warmup, time five 100-step blocks, synchronizing the distribution after each block. Use the median of the last four.

For strong scaling the grid stays fixed. Meshes are in species, $v_\parallel$ and $\mu$ order. Both backends ran on a single NVLink-connected H200 node with JAX 0.12.1. The CUDA runs used `linear_arith: fp64` and `fused_linear: true` with a $288 \times 96$ cuFFTDx transform.

| Mesh | JAX (steps/s) | CUDA (steps/s) |
| :--- | ---: | ---: |
| 1 × 1 × 1 | 6.52 | 15.90 |
| 2 × 1 × 1 | 12.14 | 27.62 |
| 2 × 1 × 2 | 22.53 | 45.92 |
| 2 × 1 × 4 | 38.75 | — |

For linked SBP with upwind damping, the volume solve couples all species and parallel velocities independently at each $k_y$. When $\mu$ is split, all parallel velocities are local and $P$ divides the number of $k_y$ modes, each device solves a subset of modes after projecting onto the $\mu$ basis. This moves the smaller projections before expanding them over the rational approximation's poles. The largest collective array is 134.30 MiB on the two-device species split and 26.86 MiB on the four- and eight-device meshes. Include the projection and return exchanges when estimating upwind scaling.

For weak scaling on JAX, the mesh is $1 \times 1 \times P$ with $12P$ magnetic moment points over the same velocity domain. Each GPU retains the single-device distribution shape and FFT batch size. A separate set of runs measured 153.75, 161.94, 161.96 and 163.45 ms per step on 1, 2, 4 and 8 GPUs, respectively. The eight-device weak-scaling efficiency $T(1)/T(8)$ was 94.1%.
