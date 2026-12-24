# Gyaradax CUDA Backend Kernels

This directory holds the CUDA kernels of the linear RHS, the EM field moments and the Poisson bracket, used via JAX FFI.

## Building the Library

Use CMake 3.26 or newer, the CUDA toolkit (NVCC, cuFFT and `bin2c`, tested with CUDA 13.1 or newer), and a C++20 host compiler. The CUDA backend needs a Python environment with `jax.ffi.register_ffi_type` and matching `jaxlib` XLA FFI headers. Install the CUDA extra from the repository root with `pip install -e ".[cuda13]"`.

Run these commands from this directory with the intended environment active.

```bash
cmake -S . -B _build -DPython3_EXECUTABLE="$(command -v python)"
cmake --build _build --parallel
ctest --test-dir _build --output-on-failure
cmake --install _build
```

- Single-configuration builds default to Release. CMake reports the selected Python interpreter, JAX include directory, CUDA toolkit and GPU architectures.
- `GPU_ARCHITECTURES=native` targets the build machine's visible GPUs. For a CPU build node or a checkout shared across GPU generations, add e.g. `-DGPU_ARCHITECTURES="80;86;90;103"` to the configure command. The kernels require compute capability 8.0 or newer. The cuFFT LTO callbacks use their own `LTO_ARCHITECTURES` list (default `80;90;100`).
- The default install places `libgyaradax_cuda.so` beside this file, where `cuda/library.py` loads it. Use `cmake --install _build --prefix /path/to/staging` to install elsewhere. For an existing build tree with a cached prefix, set `-DCMAKE_INSTALL_PREFIX="$PWD"` during configuration to install here.
- Rebuild after switching to a checkout with different FFI signatures. The backend checks for required symbols before registering them with JAX.

The `gyaradax_stencil` interface target supplies the headers and C++20 requirements to both `gyaradax_cuda` and `stencil_contracts`. The latter runs on the CPU and needs a CUDA compiler. To check the headers without Python, JAX or a GPU, use a separate build directory.

```bash
cmake -S . -B build/contracts -DBUILD_CUDA_BACKEND=OFF
cmake --build build/contracts
ctest --test-dir build/contracts --output-on-failure
```

Set `-DBUILD_TESTING=OFF` for a library-only build.

### Compiling selected sweeps on first use

The default build compiles all supported sweep variants ahead of time. On Linux with NVCC, add `-DSELECTIVE_STENCILS="native;es;sbp"` to the configure command to generate the general native RHS, electrostatic sweep and SBP volume sweep on demand. A subset such as `-DSELECTIVE_STENCILS=sbp` leaves the other families in the library. Install the matching `stencils-*.pyz` archive alongside the library with `cmake --install`. It contains the CUDA sources and compiler settings captured at configure time.

At plan initialization the backend resolves one C++ specialization for the active GPU. The configured Python, NVCC and host compiler must be available then, including for compiler version checks on cache hits. Set `GYARADAX_STENCIL_CACHE` to a persistent directory owned by the user with mode 0700. The default is `gyaradax-stencils-<uid>` under the system temporary directory. The cache key covers the source archive, compiler versions and flags, GPU architecture and recipe. Grid sizes that choose the same recipe share a cubin. Concurrent processes lock each entry and regenerate incomplete or damaged files. Loaded kernels stay resident for the process lifetime. Repeated RK steps use the prepared launch directly.

## Poisson bracket

The CUDA backend requires cuFFTDx. CMake locates the headers in `nvidia-mathdx` or at `CUFFTDX_INCLUDE_DIR`. The default `CUFFTDX_NKY_MAX=192` controls the generated row lengths. For a smaller build through 257 × 65, use `-DCUFFTDX_NKY_MAX=65`. Run `gyaradax info` to see which lengths run without a cuFFTDx workspace on the current GPU in each precision. The planner keeps the native Y size when available, otherwise it selects the smallest compiled length at least `3 * nky - 2`.

The solver retains the parallel velocity factor and the gyroaverage separately. The same gyroaverage applies to both the electrostatic and parallel magnetic potentials. The bracket reads the one-dimensional wavenumbers from the grid.

Each tile covers one species, one magnetic moment and up to eight parallel velocities at all spatial positions. The final velocity tile is zero-padded and only its live planes are stored.

1. The inverse cuFFT column pass transforms only the signed retained Y bands. Packing combines both derivatives into one complex transform and projects the zero Y mode onto Hermitian symmetry.
2. cuFFTDx transforms the potential rows once. For separable electromagnetic runs, two batches hold the gradients of `J0 * phi` plus the optional B_parallel correction and of `J0 * A_parallel`. The distribution kernel combines them with the signed velocity factor. It fuses the inverse row transforms, bracket and a paired real forward transform. An odd local batch uses a zero partner for its final plane.
3. Each row pair writes its result over its own nonnegative Y bands. The forward cuFFT column pass keeps the inverse pitch and transforms only these bands. Its store masks the zero mode and applies FFT normalization in FP64.

FP64 uses cuFFT load and store callbacks. Mixed precision can select them with `fused_bracket`. Explicit packing uses the same device routines and also handles cuFFT plans that skip a callback during the initial probe. `GYARADAX_BRACKET_MRAD=auto` checks the pitch and transform count of each local column pass for single-pass execution. Use `native` to keep the GKW length.

Mixed and FP64 brackets both scale directly into complex128 RK storage. The nonlinear native and SBP stencils overwrite the bracket with the next stage or, on stage four, the final result. Each lane consumes its own bracket value before writing. Never alias the distribution that supplies neighbouring stencil values. When adding a device allocation, report its size and lifetime and check whether an existing buffer can be reused.

Each device keeps one allocation for the largest tile seen, shared by all grids, precisions and streams. A mutex orders submissions and a CUDA event orders reuse on the GPU. Growth frees the old allocation first. The plans have automatic allocation disabled and use the same work area after the tile. The potential and distribution column passes reuse the same storage. Only the real-space potential gradients survive across velocity tiles.

## Constrained origin collisions

The CUDA backend uses the same [cylindrical Landau blocks](../../../docs/numerics/sbp-origin.md#assembly-and-application) as JAX. The origin stage packs the two velocity parities and, for symmetric field lines, two spatial cells per matrix. Each warp streams FP64 rows and reduces both components of the complex distribution together. With paired columns and a width divisible by eight the warp reuses those inputs across eight rows. Other widths use one row per warp with a partial final iteration. The weak rate passes through the current constraint before the volume kernel updates the origin.

Rebuild the library after changing the FFI symbols. Run `python -m pytest tests/integration/test_cuda_sbp.py -k "cuda_landau or cuda_constrained_origin"` on a GPU to compare complex products, origin slopes and two fused RK steps against JAX.

## Stencil design

Native and SBP share C++20 headers under `include/gyaradax/`. The headers are independent of XLA. A stencil describes its support and arithmetic and chooses a tile from its data dependencies. The schedule uses either launch bounds or the thread limit of the compiled kernel. Keep synchronization and prefetch order visible in the device sweep. The `gyaradax.stencil.*` targets have distinct cache keys so older executables cannot skip state creation. JAX registers three FFI stages for every stencil.

1. XLA instantiates one plan store per call site for the executable lifetime.
2. On the first initialization for each device, the stencil validates the local buffer layout, selects a specialization and sets up shared memory. Further initializations for that device reuse the immutable plan.
3. Execution resolves the current buffer addresses and stream, then submits the prepared launch. A plan must never capture an XLA buffer or stream. This also applies to donated and loop-carried arrays.

Use `layout.cuh` to declare inputs and outputs in FFI order. Call `set_batch` before binding vmapped operands. Check `complete()` before reading shapes. Capture typed slots and scalar values by value in the submission callable. The host-only `stencil_plans` test exercises concurrent initialization, retry after failure, per-device isolation and address changes.

### Explicit physics recipes

`types/physics.cuh` describes the terms used by each sweep. The FFI initializer selects the terms and a schedule once. `kernels/recipe.cuh` binds the resulting argument type and kernel in both build modes. Each recipe spells out the dependencies, evaluation order and fusion boundary. There is no automatic fusion search or timing-based tuning.

- `native::Parallel` selects A_parallel, B_parallel and conservative dissipation independently, plus index width and mode tiling. The standalone RHS can load velocity halos. For A_parallel alone without projection or velocity halos, it targets two blocks per SM with up to 384 threads each and an 80-register floor. It reads the stencil class at every row and the shift map only for taps crossing an end. For `ns >= 5` this schedules six map reads per column instead of `5 * ns`. The single-device RK recipe reconstructs physical samples on load, reuses three velocity taps for collisions and writes the mixed accumulator and optional next stage. The per-species projection emits only partial sums.
- `electrostatic::Electrostatic` selects FP64 or double-single arithmetic, collision taps, RHS or RK output and velocity schedule.
- `sbp::VolumeSweep` uses four halo rows per side and selects upwind rank, A_parallel, RHS or RK output, collision taps, conservation and strip layout. The potential already includes B_parallel, so this sweep needs no separate compression variant.

### Measured SBP steps

The adaptive controller uses the same velocity sweep as the fixed step. Stage 1 accumulates the initial level and mass norms and the gradient drive. Stage 3 reconstructs the slope and curvature from the mixed RK buffers and accumulates the four remaining pairs of quadratic forms. Stage 4 measures the remainder before origin projection. The two differences also supply velocity moments for the field energy. With A_parallel the stencil uses physical samples but the measurements use the mixed distribution.

Each lane accumulates in private shared memory alongside the outgoing moments. A CUDA cooperative group sums one tile of Fourier modes per row and writes partials in species, mu, row, mode group and form order. Python queries the group and form counts through `gyaradax_sbp_partials` when tracing the stage. The binding applies the gyro factors to the velocity moments and XLA finishes the reductions across local rows and device partitions. The reduction order differs from the explicit JAX implementation.

The measured stages use `CompiledSchedule`. At initialization `prepare_recipe` obtains the thread limit from the compiled kernel. The fixed stages use the compact and wide schedules with their declared launch bounds. Both use `StripSchedule` to fit the velocity ring, moments and correction planes into device shared memory and balance the strips. The measured stages require automatic layout selection. Measured curvature sweeps with collisions keep the register budget of the fixed compact sweep, since the extra resident blocks save more time than the spilled loop invariants cost.

The one-block budget in `CompiledSchedule` sets the largest strip that fits. Actual residency depends on the balanced strip height, shared memory and compiled register use. Both entry points use `VolumePolicy` for load order. On SM90 the collisionless curvature sweep with A_parallel prefetches RK inputs and defers the future velocity load until after the barrier.

### Shared operators and schedules

- `execution/schedule.cuh` derives `LaunchBounds` from the register floor, target resident blocks and SM allocation granularity. `StripPlan` balances the independent axis across blocks. `PointBlock` groups independent field, moment and face points.
- `execution/launch.cuh` submits every native and SBP stencil, checks CUDA errors and handles dynamic shared memory. Pass a fixed ceiling per specialization, including the static scratch size in the opt-in check.
- `execution/native/grid.cuh` keeps a complete field line together because the parallel maps can link arbitrary rows. `ColumnFamily` selects a capacity and `ModeTile` balances ky columns and masks padded lanes. The general RHS uses unsigned 32-bit offsets when the distribution, halo, parallel tables and shift maps fit. Larger inputs use size_t offsets. A tall column can trade the second resident block for twice the capacity.
- `execution/native/sweep.cuh` selects the velocity chunk and register budget for the ES and double-single sweeps. The measured two-block floors are 56 registers for double-single without collisions and 64 for FP64 or fused collisions. A taller FP64 or collision column uses a one-block budget of 96 registers. Recheck these floors with the spill tests and paired timings after changing the arithmetic.
- Python obtains the sweep height limit and the moment reduction shape from `gyaradax_sweep_rows` and `gyaradax_moment_chunks`. Changing the partial moment budget changes the floating-point reduction order.
- `types/windows.cuh` checks the axis, signed interval and each sample type. A projection uses spatial offsets −1 through +2. Its transpose needs −2 through +1. A window that supplies just one cannot serve the other.
- `types/views.cuh` separates phase, gyro and field offsets. Preserve the index width of the layout when caching a partial address. A `point` supplies a set of typed offsets, and a view accepts only a point that contains its offset. Kernels load from a view with `read`, the read-only global load, rather than `__ldg` on an element address. On a view with a stride, `read(i, m)` loads entry `m` of the record at `i` and `read_pair<M>(i)` loads two aligned doubles. Tables with the same indexing share an offset type. Fourier modes, field-line ends and local velocities have distinct types. A `factored_view` requires all of its factors' offsets at compile time and multiplies from left to right, which also fixes the FP association. Each factor is read from global memory or is a `fixed_factor` loaded once before a loop. The stride on a coefficient view selects a column of a packed table: the volume packs Maxwell in the first of six columns, while the face and projection kernels receive contiguous tables (`sbp::CellFactor`). `ops/sbp/em.cuh` builds the point of a cell for the EM factors. A linked halo carries its own field position, including the peer Fourier mode, and advancing in velocity keeps the spatial offsets.
- `memory/ring.cuh` represents plane-major and row-major shared storage. A sweep publishes the current plane to other threads at a block barrier. Velocity neighbours are private to the lane. All padded lanes must still reach the barriers. A `row_ring` addresses its private velocity window by plane and its halos by `sweep_index`, the unwrapped velocity step, so a wrapped plane cannot be passed where the halos need the sweep index. With as many halo planes as velocity planes the halos share the uniform stride of the interior rows. With fewer, the right and then the left halo follow the last live row and wrap independently of the private window.
- For SBP, `Schedule` extends the same bounds with a spatial tile. The register model follows `cuda_occupancy.h` for SM80 and newer: each of the four scheduler partitions must hold its share of the warps, including a partially filled last warp. The tile supplies `modes`, `min_rows`, `min_extent`, `internal_halos` and a shared byte count affine in row count. `min_rows` is the number of thread rows that load halo slots. The schedule requires `min_extent >= min_rows` at compile time, so no accepted spatial extent launches a strip without all its halo loaders. Only a schedule can create the `Plan` that launches its kernels. A plan has at least `min_rows` rows in every strip and at most `Arch::max_grid_yz` strips, and the balanced padding stays below one strip capacity. `TileFamily::select` returns a variant of the two plan types, so the launch takes the schedule from the plan and cannot pair a kernel with the other layout's plan. With `TileLayout::automatic` it estimates resident warps per row of work, including partial warps and the halos reread at internal cuts, when the strip counts differ. `TileLayout::compact` and `TileLayout::wide` force one layout. The runtime plan uses the device's per-SM, per-block and reserved shared memory limits. `execution/sbp/volume.cuh` defines the two SBP policies. The compact policy targets four resident blocks for collisionless curvature, which has fewer live values, and three for upwind, which holds an extra correction window across the publication barrier, or for fused collisions, which keep two three-point mu neighbours live during the contraction. Compact rank-one electromagnetic upwind stages without fused collisions reserve an extra register allocation unit per warp for the current accumulation. The eight-warp limit keeps three resident blocks and avoids spills in the rank-one sweep. The wide policy targets two. Upwind with fused collisions keeps the uniform five-plane stride in both policies to reduce address arithmetic. Other wide variants use two halo planes and budget two more register allocation units per warp, since separate halo addressing extends the live ranges of row offsets. The register floors are measured with the spill check, and the residency targets come from code generation and timings. Recheck both on odd and even sizes when changing a sweep. On SM103 the fused collision kernels relax the minimum resident block count of the launch bound by one to avoid spills at the same tile size.
- `ops/velocity.cuh` visits a five-point window in increasing offset order. Native FP64 and double-single continue the parallel sum with staged register values. SBP starts a separate sum from a shared-memory window. The general native RHS evaluates D1 and D4 independently before scaling, since combining their coefficients would change rounding.
- `ops/drive.cuh` defines drift on a physical distribution and drive on the potential and velocity-dependent field.
- `ops/collision.cuh` defines the nine taps in coefficient table order. The standalone operator reads a staged neighbourhood. Native ES uses its velocity ring and distribution or shard halos. SBP reuses the physical velocity ring and rolls a three-sample register window for each adjacent magnetic moment. With `has_coll=1`, the SBP volume kernel takes nine real FP64 weights per species, velocity cell and spatial row. With `has_coll=0`, the same operand holds the full `complex128` collision contribution when fusion is disabled, the magnetic moment axis is split or momentum or energy corrections are enabled, or an empty buffer when collisions are off.
- `ops/distribution.cuh` distinguishes physical and mixed distributions. Reconstruct only when the input includes a skin correction. An A_parallel drive can also be present on an already physical input.
- `ops/sbp/` contains the numerical contractions and lifts. The caller decides where to store the results. `execution/native/` and `execution/sbp/` define geometry and scratch sizes shared by host and device. Keep tuning decisions there and keep barriers out of numerical helpers.

### Checking a change

Save the baseline library before rebuilding. Use the same toolkit, build type and GPU architectures for both libraries. From this directory run

```bash
cmake --build _build --parallel
ctest --test-dir _build --output-on-failure
```

Backend builds register the spill check and its parser tests with CTest. CTest checks the native ES/DS, SBP volume and SBP upwind projection sweeps. It disassembles each specialization, finds backward branches spanning a block barrier and rejects local stores in those loops. It counts local loads separately, since these can reload invariants saved before the loop rather than values spilled on every iteration. It fails if the family or loop is missing. To inspect another sweep with the same loop structure use `--kernel NAME`.

For each on-demand family CTest generates a representative specialization, checks the single entry point and exercises concurrent generation, reuse and recovery after cache corruption. The contract test runs on a CPU. It checks valid and invalid compositions, scratch sizes and partial ky tiles. Use `tests/compare_codegen.py` for optional instruction-level diagnostics. Evaluate optimizations with numerical tests against JAX and paired timings on the target grids.

For two builds with the same FFI signatures, run the following from the repository root on one idle GPU with the test dependencies installed.

```bash
PYTHONPATH=. python gyaradax/backends/cuda_kernels/tests/compare_runtime.py \
    /path/to/baseline.so gyaradax/backends/cuda_kernels/_build/libgyaradax_cuda.so \
    es ds em collisions curvature upwind --isolated --pairs 40
```

For a shape sweep use `em curvature upwind --isolated` with repeated options such as `--grid 16 8 19 43 16 --grid 16 8 24 43 16`. Dimensions are parallel velocities, magnetic moments, spatial rows, kx and ky. Add `--collisions` to include the same collision frequency as the standalone collision benchmark.

To measure the benefit of fusing the local SBP collision term in one build, pass the same library twice. The first stage uses a separate JAX collision pass and the second uses the fused CUDA recipe.

```bash
lib=gyaradax/backends/cuda_kernels/libgyaradax_cuda.so
PYTHONPATH=. python gyaradax/backends/cuda_kernels/tests/compare_runtime.py \
    "$lib" "$lib" curvature upwind --separate-collisions --pairs 30 \
    --grid 32 12 18 191 32 --grid 16 8 19 43 16
```

The script checks each floating-point output against its own reference peak magnitude, rejects nonfinite values and requires zero error for all-zero outputs. The default `--tolerance 5e-14` targets FP64 stages. It then times a stage including the field solve. The native `em` case times a fused RK stage with both magnetic fields and conservative dissipation. Both libraries receive the same seeded data through the JAX backend. The optional `--isolated` pass also measures the individual FFI calls with their actual operands. The script alternates warmed execution order and reports host elapsed time per call with a device wait per batch. Positive paired changes mean the candidate was slower. The percentiles describe run-to-run variation. Repeat noisy results before drawing conclusions. This check does not exercise nonlinear FFTs or multi-device communication.

## Kernel files

- `kernels/stencil_ffi.cuh` defines XLA buffer types and attribute names.
- `kernels/plan.cu` and `kernels/plan.cuh` own per-device launch plans. `kernels/layout.cuh` binds typed buffer slots and batch strides.
- `kernels/sbp_fields.cu` contracts the SBP adjoint and projected curvature responses at each spatial and Fourier point.
- `kernels/sbp_faces.cu` projects open traces and returns the characteristic response in the reduced magnetic moment basis.
- `kernels/sbp_landau.cu` applies the real velocity parity blocks to the complex constrained origin.
- `kernels/sbp_upwind.cu` projects third differences and applies the reduced Zolotarev-Woodbury solves. The paired rank-two FP64 tensor core kernel specializes two species and a full velocity tile. One warp per incident direction halves the number of channels in shared memory per warp. Partial velocity tiles retain their bounds checks.
- `kernels/linear_rhs_fused.cu` runs the general native RHS or a fused RK stage with optional A_parallel, B_parallel and conservative parallel dissipation.
- `kernels/collision_rhs.cu` evaluates the separate native collision stencil. It shares the tap ordering in `ops/collision.cuh` and halo layout in `execution/native/shard_halo.cuh` with the native sweep.
- `kernels/field_moments.cu` computes velocity moments for the kinetic EM field solve.
- `kernels/bracket.cu` implements both precisions of the cuFFTDx row kernels, cuFFT column plans and JAX bindings.
- `lto_callbacks/` contains the cuFFT load and store callbacks and shared pack routines.

### Comparing Python solver changes

Run from the candidate repository root on an idle GPU. Both revisions must include the benchmark worker, the same cases and the same binary at `gyaradax/backends/cuda_kernels/libgyaradax_cuda.so`. Each worker uses the solver API, fixtures and configs from its own checkout.

```bash
PYTHONPATH=. python gyaradax/backends/cuda_kernels/tests/compare_setup.py /path/to/reference --pairs 120
```

The two workers compile independently and alternate the order of timed batches. The comparison checks the RK outputs bitwise before reporting paired timing changes. Use `--reverse` to start the candidate worker first or `--cases es ds collisions curvature upwind nonlinear` to select cases. Timing excludes geometry, coefficient setup and compilation. The instruction signature summarizes compiled opcodes and shapes. Custom calls, fusions and XLA buffer sizes help explain changes. Use a profiler for actual GPU launches and peak device memory.
