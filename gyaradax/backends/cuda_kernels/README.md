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
- `GPU_ARCHITECTURES=native` targets the build machine's visible GPUs. For a CPU build node or a checkout shared across GPU generations, add e.g. `-DGPU_ARCHITECTURES="86;90;103"` to the configure command. The kernels require compute capability 8.0 or newer. The cuFFT LTO callbacks use their own `LTO_ARCHITECTURES` list (default `80;90;100`).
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

## Optional cuFFTDx bracket

When CMake finds the headers from `nvidia-mathdx`, it builds the v6 Poisson bracket in addition to the v5 and plane brackets. The v6 kernel combines cuFFT column passes on the retained ky columns with cuFFTDx row kernels that fuse the inverse row FFT, bracket and forward row FFT. To supply the headers directly, set `-DCUFFTDX_INCLUDE_DIR=/path/to/nvidia/mathdx/include`. An explicit directory must contain `cufftdx.hpp`.

`BRACKET_V6_NKY_MAX` defaults to 192. CMake generates candidate row lengths from the same dealiased grid calculation as the solver and adds a power of two that fits every requested grid. A length requiring global workspace uses the next suitable built length. Run `gyaradax info` to see the compiled sizes. If v6 is unavailable or cannot cover a grid, the backend warns once and runs v5. Set `GYARADAX_BRACKET=v5` to select v5 explicitly.

## Experimental plane bracket

The plane kernel implements both FFT axes directly in CUDA. It builds with or without cuFFTDx.

Set `GYARADAX_BRACKET=plane` before JAX traces the mixed-precision bracket. With `GYARADAX_BRACKET_MRAD=auto`, the retained spectrum selects the padded grid. An explicit override must match its X length. Both grids require centered kx modes. Incompatible requests raise an error. The v6 `fused_bracket` callback setting has no effect on this path.

| Retained modes | Padded grid | Shared memory per block | Y rows per warp |
|---|---|---:|---:|
| 85 × 32 | 128 × 96 | 81.75 KiB | 4 |
| 191 × 32 | 288 × 96 | 163 KiB | 4 |

The kinetic benchmark config requests 192 kx modes and produces 191 retained modes. The 288-point kernel requires at least 163 KiB of opt-in shared memory per block. Run `GYARADAX_BRACKET=plane gyaradax info` to see which sizes the local build and device support.

One kernel prepares potential gradients once per potential plane. The second assigns one 512-thread block per distribution plane and keeps both X passes, both Y passes and the determinant in that block. Both kernels group the independent input loads before forming the packed derivatives. Each thread handles up to 6 retained coefficients on the smaller grid and 12 on the larger grid. During packing, the block borrows the Y transpose buffer for the ky = 0 column. After a block barrier, consecutive threads read opposite kx pairs from that buffer and enforce Hermitian symmetry before the inverse X transform. This avoids rereading the mirrored coefficients from global memory. Check the compiler's spill report when changing the load grouping or the FFT stages.

Each half warp owns one X column. Each lane transforms 8 or 18 values in registers, then the half warp transposes in the signed ky buffer. For 128 points the two interleaved 8 × 8 transposes leave one butterfly across adjacent lanes. For 288 points a 16 × 16 transpose gives each lane a complete 16-point FFT. The remaining two 16-point FFTs use XOR shuffles. C++ `constexpr` generates both axes' twiddle tables in FFT register order. Threads copy them from read-only device data into shared memory once per block. The X table uses 1 KiB or 2.25 KiB per block.

Along Y, eight lanes compute one 96-point FFT as a 12-point transform per lane followed by an 8-point transform across lanes. The potential gradients and distribution use the same permuted physical order, so the determinant needs no sorting. The forward 8-point stage exchanges real samples between adjacent lanes and reconstructs bins 5–7 by conjugation. Only the first 32 Y modes survive, so each final radix-3 butterfly needs just its sum. Each warp runs two rounds on the smaller grid. On the larger grid every warp runs four rounds and the first eight warps handle the last 32 rows.

The Y stage uses 16 KiB for warp-local transposes and 768 bytes for shared twiddle factors. Compare outputs with a mixed-precision tolerance because the FFT factorization differs from v6.

For EM runs, the potential launch transforms two contiguous batches in local (species, mu, s) order. The first holds `J0 * phi` plus the optional B_parallel correction. The second holds `J0 * A_parallel`. The distribution launch groups adjacent parallel velocities for L2 reuse and combines the packed gradients with `apar_chi_vfac[species, v]` before the determinant. The distribution kernel loads gradients ahead of the inverse Y transform. On the 288 × 96 grid each lane transfers two consecutive samples of one field in a single 128-bit access. On the 128 × 96 grid it uses 64-bit loads to avoid register spills at two blocks per SM on Hopper. Both layouts keep the fields separate and store one complex FP32 value per field and padded grid point.

The single-batch specialization handles ES, B_parallel alone and explicit velocity-dependent corrections. Such corrections require one potential plane per distribution plane.

`bracket_plane_fp32_ffi` returns the masked spectrum and gradient scratch as `complex64`. The spectrum still needs the FFT scale of 128 × 96 or 288 × 96. The public nonlinear operator widens it to `complex128` before applying the scale, so JAX can fuse both operations into the RK4 update. The fused native and SBP RK kernels read the raw spectrum and apply the scale in FP64 when adding the nonlinear term. SBP uses one bracket operand for either the raw `complex64` spectrum or a scaled `complex128` cuFFT result. Only the latter can share storage with the outgoing stage. The SBP collision operand carries either nine real FP64 weights per velocity cell and spatial row (`has_coll=1`), a complex FP64 contribution for conservation corrections, or an empty buffer.

## Constrained origin collisions

The CUDA backend uses the same [cylindrical Landau blocks](../../../docs/numerics/sbp-origin.md#assembly-and-application) as JAX. The origin stage packs the two velocity parities and, for symmetric field lines, two spatial cells per matrix. Each warp streams FP64 rows and reduces both components of the complex distribution together. With paired columns and a width divisible by eight the warp reuses those inputs across eight rows. Other widths use one row per warp with a partial final iteration. The weak rate passes through the current constraint before the volume kernel updates the origin.

Rebuild the library after changing the FFI symbols. Run `python -m pytest tests/integration/test_cuda_sbp.py -k "cuda_landau or cuda_constrained_origin"` on a GPU to compare complex products, origin slopes and two fused RK steps against JAX.

## Stencil design

Native and SBP share C++20 headers under `include/gyaradax/`. The headers are independent of XLA. A stencil describes its support and arithmetic, chooses a tile from its data dependencies and declares a register budget. Keep synchronization and prefetch order visible in the device sweep. The C++ compiler fixes launch bounds and emits each kernel specialization. The `gyaradax.stencil.*` targets have distinct cache keys so older executables cannot skip state creation. JAX registers three FFI stages for every stencil.

1. XLA instantiates one plan store per call site for the executable lifetime.
2. On the first initialization for each device, the stencil validates the local buffer layout, selects a specialization and sets up shared memory. Further initializations for that device reuse the immutable plan.
3. Execution resolves the current buffer addresses and stream, then submits the prepared launch. A plan must never capture an XLA buffer or stream. This also applies to donated and loop-carried arrays.

Use `layout.cuh` to declare inputs and outputs in FFI order. Call `set_batch` before binding vmapped operands. Check `complete()` before reading shapes. Capture typed slots and scalar values by value in the submission callable. The host-only `stencil_plans` test exercises concurrent initialization, retry after failure, per-device isolation and address changes.

### Explicit physics recipes

`types/physics.cuh` describes the terms used by each sweep. The FFI initializer selects the terms and a schedule once. `kernels/recipe.cuh` binds the resulting argument type and kernel in both build modes. Each recipe spells out the dependencies, evaluation order and fusion boundary. There is no automatic fusion search or timing-based tuning.

- `native::Parallel` selects A_parallel, B_parallel and conservative dissipation independently, plus index width and mode tiling. The standalone RHS can load velocity halos. For A_parallel alone without projection or velocity halos, it targets two blocks per SM with up to 384 threads each and an 80-register floor. It reads the stencil class at every row and the shift map only for taps crossing an end. For `ns >= 5` this schedules six map reads per column instead of `5 * ns`. The single-device RK recipe reads physical samples, reuses three velocity taps for collisions and writes the mixed accumulator and optional next stage. The per-species projection emits physical samples when it reconstructs them from the mixed variable.
- `electrostatic::Electrostatic` selects FP64 or double-single arithmetic, collision taps, RHS or RK output, plane spectrum and velocity schedule.
- `sbp::VolumeSweep` selects halo depth, upwind rank, A_parallel, RHS or RK output, collision taps and strip layout. The potential already includes B_parallel, so this sweep needs no separate compression variant.

### Shared operators and schedules

- `execution/schedule.cuh` derives `LaunchBounds` from the register floor, target resident blocks and SM allocation granularity. `StripPlan` balances the independent axis across blocks. `PointBlock` groups independent field, moment and face points.
- `execution/launch.cuh` submits every native and SBP stencil, checks CUDA errors and handles dynamic shared memory. Pass a fixed ceiling per specialization, including the static scratch size in the opt-in check.
- `execution/native/grid.cuh` keeps a complete field line together because the parallel maps can link arbitrary rows. `ColumnFamily` selects a capacity and `ModeTile` balances ky columns and masks padded lanes. The general RHS uses unsigned 32-bit offsets when the distribution, halo, parallel tables and shift maps fit. Larger inputs use size_t offsets. A tall column can trade the second resident block for twice the capacity.
- `execution/native/sweep.cuh` selects the velocity chunk and register budget for the ES and double-single sweeps. The measured two-block floors are 56 registers for double-single without collisions and 64 for FP64 or fused collisions. A taller FP64 or collision column uses a one-block budget of 96 registers. Recheck these floors with the spill tests and paired timings after changing the arithmetic.
- Python obtains the sweep height limit and the moment reduction shape from `gyaradax_sweep_rows` and `gyaradax_moment_chunks`. Changing the partial moment budget changes the floating-point reduction order.
- `types/windows.cuh` checks the axis, signed interval and each sample type. A projection uses spatial offsets −1 through +2. Its transpose needs −2 through +1. A window that supplies just one cannot serve the other.
- `types/views.cuh` separates phase, gyro and field offsets. Preserve the index width of the layout when caching a partial address. A `point` supplies a set of typed offsets, and a view accepts only a point that contains its offset. Kernels load from a view with `read`, the read-only global load, rather than `__ldg` on an element address. A `factored_view` requires all of its factors' offsets at compile time and multiplies from left to right, which also fixes the FP association. Each factor is read from global memory or is a `fixed_factor` loaded once before a loop. The stride on a coefficient view selects a column of a packed table: the volume packs Maxwell in the first of six columns, while the face and projection kernels receive contiguous tables (`sbp::CellFactor`). `ops/sbp/em.cuh` builds the point of a cell for the EM factors. A linked halo carries its own field position, including the peer Fourier mode, and advancing in velocity keeps the spatial offsets.
- `memory/ring.cuh` represents plane-major and row-major shared storage. A sweep publishes the current plane to other threads at a block barrier. Velocity neighbours are private to the lane. All padded lanes must still reach the barriers. A `row_ring` addresses its private velocity window by plane and its halos by `sweep_index`, the unwrapped velocity step, so a wrapped plane cannot be passed where the halos need the sweep index. With as many halo planes as velocity planes the halos share the uniform stride of the interior rows. With fewer, the right and then the left halo follow the last live row and wrap independently of the private window.
- For SBP, `Schedule` extends the same bounds with a spatial tile. The register model follows `cuda_occupancy.h` for SM80 and newer: each of the four scheduler partitions must hold its share of the warps, including a partially filled last warp. The tile supplies `modes`, `min_rows`, `min_extent`, `internal_halos` and a shared byte count affine in row count. `min_rows` is the number of thread rows that load halo slots. The schedule requires `min_extent >= min_rows` at compile time, so no accepted spatial extent launches a strip without all its halo loaders. Only a schedule can create the `Plan` that launches its kernels. A plan has at least `min_rows` rows in every strip and at most `Arch::max_grid_yz` strips, and the balanced padding stays below one strip capacity. `TileFamily::select` returns a variant of the two plan types, so the launch takes the schedule from the plan and cannot pair a kernel with the other layout's plan. With `TileLayout::automatic` it estimates resident warps per row of work, including partial warps and the halos reread at internal cuts, when the strip counts differ. `TileLayout::compact` and `TileLayout::wide` force one layout. The runtime plan uses the device's per-SM, per-block and reserved shared memory limits. `execution/sbp/volume.cuh` defines the two SBP policies. The compact policy targets four resident blocks for collisionless curvature, which has fewer live values, and three for upwind, which holds an extra correction window across the publication barrier, or for fused collisions, which keep two three-point mu neighbours live during the contraction. Compact rank-one electromagnetic upwind stages without fused collisions reserve an extra register allocation unit per warp for the current accumulation. The eight-warp limit keeps three resident blocks and avoids spills in the rank-one sweep. The wide policy targets two. Upwind with fused collisions keeps the uniform five-plane stride in both policies to reduce address arithmetic. Other wide variants use two halo planes and budget two more register allocation units per warp, since separate halo addressing extends the live ranges of row offsets. The register floors are measured with the spill check, and the residency targets come from code generation and timings. Recheck both on odd and even sizes when changing a sweep. On SM103 the fused collision kernels relax the minimum resident block count of the launch bound by one to avoid spills at the same tile size.
- `ops/velocity.cuh` visits a five-point window in increasing offset order. Native FP64 and double-single continue the parallel sum with staged register values. SBP starts a separate sum from a shared-memory window. The general native RHS evaluates D1 and D4 independently before scaling, since combining their coefficients would change rounding.
- `ops/drive.cuh` defines drift on a physical distribution and drive on the potential and velocity-dependent field.
- `ops/collision.cuh` defines the nine taps in coefficient table order. The standalone operator reads a staged neighbourhood. Native ES uses its velocity ring and distribution or shard halos. SBP reuses the physical velocity ring and rolls a three-sample register window for each adjacent magnetic moment.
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
- `kernels/cufft_graph_bracket_true_fp32.cu`, `kernels/cufft_graph_bracket_fp64.cu`: v5 cuFFT Poisson bracket (mixed precision / FP64).
- `kernels/cufft_bracket_v6.cu`: v6 Poisson bracket (needs cuFFTDx, see above).
- `kernels/bracket_v5_pack_select.cuh`: explicit pack kernel and the plan-time C2C path selection of the v5 bracket.
- `lto_callbacks/`: cuFFT LTO load/store callbacks and the shared pack routines.
- `kernels/bracket_plane.cu` implements both optional plane sizes.

### Comparing Python solver changes

Run from the candidate repository root on an idle GPU. Both revisions must include the benchmark worker, the same cases and the same binary at `gyaradax/backends/cuda_kernels/libgyaradax_cuda.so`. Each worker uses the solver API, fixtures and configs from its own checkout.

```bash
PYTHONPATH=. python gyaradax/backends/cuda_kernels/tests/compare_setup.py /path/to/reference --pairs 120
```

The two workers compile independently and alternate the order of timed batches. The comparison checks the RK outputs bitwise before reporting paired timing changes. Use `--reverse` to start the candidate worker first or `--cases es ds collisions curvature upwind nonlinear` to select cases. Timing excludes geometry, coefficient setup and compilation. The instruction signature summarizes compiled opcodes and shapes. Custom calls, fusions and XLA buffer sizes help explain changes. Use a profiler for actual GPU launches and peak device memory.
