# Gyaradax CUDA Backend Kernels

This directory holds the CUDA kernels of the linear RHS, the EM field moments and the Poisson bracket, used via JAX FFI.

## Prerequisites
- **CUDA Toolkit**: NVCC and cuFFT. Tested for cudatoolkit >=13.1

- **Python**: An environment with `jaxlib` installed (for FFI headers). The base `gyaradax` install depends on CPU-compatible `jax`; install the CUDA extra when building or using these kernels:
  ```bash
  pip install -e ".[cuda13]"
  ```
  Make sure the installed JAX/JAXLIB CUDA version is compatible with your local CUDA toolkit. See https://docs.jax.dev/en/latest/installation.html#pip-installation-nvidia-gpu-cuda-installed-locally-harder
  The default install of JAX does not use your system's cudatoolkit, but rather installs its own. This can lead to version mismatches.

## Building the Library

CMake uses C++20 for the host and CUDA sources. It builds the native and SBP operators, collision and field kernels, and the v5 and plane brackets into `libgyaradax_cuda.so`. Only the v6 bracket depends on cuFFTDx. Rebuild the library when switching to a checkout with different FFI signatures. The backend checks for required kernel symbols before registering them with JAX.

### One-liner to Build
From this directory:
```bash
mkdir -p _build && cd _build && cmake .. -DCMAKE_BUILD_TYPE=Release && cmake --build . -j$(nproc) && cmake --install . && cd ..
```

### Manual Steps
1. **Create Build Directory**:
   ```bash
   mkdir -p _build && cd _build
   ```

2. **Configure with CMake**:
   Make sure your target Python environment is active so CMake can find the correct JAX headers.
   ```bash
   cmake .. -DCMAKE_BUILD_TYPE=Release
   ```
   By default (`GPU_ARCHITECTURES=native`) the kernels are compiled for the GPU of the build
   machine only: building on an H100 node gives sm_90, on a B300 node sm_103, with no flags. For a
   library that runs on several GPU types (a checkout shared by H100 and B300 nodes), or when the
   build node has no GPU, list the architectures:
   ```bash
   cmake .. -DCMAKE_BUILD_TYPE=Release -DGPU_ARCHITECTURES="90;103"
   ```
   The cuFFT LTO callbacks use `LTO_ARCHITECTURES` (default `80;90;100`, enough for A100, H100 and
   Blackwell); the cuFFTDx row kernels follow `GPU_ARCHITECTURES`.
   Need compute capability >= 80.
   cmake prints the detected compute capability, jaxlib version, and cudatoolkit. Check that these are correct before proceeding.
   Kernels were tuned on sm_90 (H100) and sm_103 (B300).

3. **Build**:
   ```bash
   cmake --build . -j$(nproc)
   ```

4. **Install**:
   This command copies the library into the parent directory, where it is found by `_cuda.py`.
   ```bash
   cmake --install .
   ```

## Optional: cuFFTDx (v6 Poisson bracket)
With the header-only `nvidia-mathdx` package installed (`pip install nvidia-mathdx`), CMake
also builds the v6 Poisson bracket (`kernels/cufft_bracket_v6.cu`): cuFFT column passes on the
retained ky columns plus cuFFTDx row kernels that fuse the inverse row FFT, the bracket and the
forward row FFT. CMake prints the cuFFTDx path and the v6 architectures and row FFT sizes; point it
at the headers with `-DCUFFTDX_INCLUDE_DIR=<.../nvidia/mathdx/include>` if Python cannot import
`nvidia.mathdx`. The row kernels cover every nky up to `-DBRACKET_V6_NKY_MAX` (default 192): the
sizes are `linear_precompute`'s dealiased ky lengths for those nky and a power of two all of them
can pad to, less the ones cuFFTDx runs only with a global workspace (a grid with such a length runs
at the next built one). `gyaradax info`
lists what was built. Without cuFFTDx, or for grids v6 has no kernel for, the v5 pipeline runs
with a one-time warning. Set `GYARADAX_BRACKET=v5` to force the v5 pipeline (bitwise reproduction
of earlier runs).

## Experimental plane bracket

The plane kernel implements both FFT axes directly in CUDA. It builds with or without cuFFTDx.

Set `GYARADAX_BRACKET=plane` before JAX traces the mixed-precision bracket.
With `GYARADAX_BRACKET_MRAD=auto`, the retained spectrum selects the padded grid.
An explicit override must match its X length. Both grids require centered kx
modes. Incompatible requests raise an error. The v6 `fused_bracket` callback
setting has no effect on this path.

| Retained modes | Padded grid | Shared memory per block | Y rows per warp |
|---|---|---:|---:|
| 85 × 32 | 128 × 96 | 81.75 KiB | 4 |
| 191 × 32 | 288 × 96 | 163 KiB | 4 |

The kinetic benchmark config requests 192 kx modes and produces 191 retained
modes. The 288-point kernel requires at least 163 KiB of
opt-in shared memory per block. Run `GYARADAX_BRACKET=plane gyaradax info`
to see which sizes the local build and device support.

One kernel prepares potential gradients once per potential plane. The second
assigns one 512-thread block per distribution plane and keeps both X passes,
both Y passes and the determinant in that block. Both kernels group the
independent input loads before forming the packed derivatives. Each thread
handles up to 6 retained coefficients on the smaller grid and 12 on the
larger grid. During packing, the block borrows the Y transpose buffer for
the ky = 0 column. After a block barrier, consecutive threads read opposite
kx pairs from that buffer and enforce Hermitian symmetry before the inverse
X transform. This avoids rereading the mirrored coefficients from global
memory. Check the compiler's spill report when changing the load grouping
or the FFT stages.

Each half warp owns one X column. Each lane transforms 8 or 18 values in
registers, then the half warp transposes in the signed ky buffer. For 128
points the two interleaved 8 × 8 transposes leave one butterfly across
adjacent lanes. For 288 points a 16 × 16 transpose gives each lane a
complete 16-point FFT. The remaining two 16-point FFTs use XOR shuffles.
C++ `constexpr` generates both axes' twiddle tables in FFT register
order. Threads copy them from read-only device data into shared memory
once per block. The X table uses 1 KiB or 2.25 KiB per block.

Along Y, eight lanes compute one 96-point FFT as a 12-point transform per
lane followed by an 8-point transform across lanes. The potential gradients
and distribution use the same permuted physical order, so the determinant
needs no sorting. The forward 8-point stage exchanges real samples between
adjacent lanes and reconstructs bins 5–7 by conjugation. Only the first
32 Y modes survive, so each final radix-3 butterfly needs just its sum.
Each warp runs two rounds on the smaller grid. On the larger grid every
warp runs four rounds and the first eight warps handle the last 32 rows.

The Y stage uses 16 KiB for warp-local transposes and 768 bytes for shared
twiddle factors. Compare outputs with a mixed-precision tolerance because
the FFT factorization differs from v6.

For EM runs, the potential launch transforms two contiguous batches in
local (species, mu, s) order. The first holds `J0 * phi` plus the optional
B_parallel correction. The second holds `J0 * A_parallel`. The distribution
launch groups adjacent parallel velocities for L2 reuse and combines the
packed gradients with `apar_chi_vfac[species, v]` before the determinant.
The distribution kernel loads gradients ahead of the inverse Y transform.
On the 288 × 96 grid each lane transfers two consecutive samples of one
field in a single 128-bit access. On the 128 × 96 grid it uses 64-bit
loads to avoid register spills at two blocks per SM on Hopper. Both
layouts keep the fields separate and store one complex FP32 value per field and padded grid point.

The single-batch specialization handles ES, B_parallel alone and explicit
velocity-dependent corrections. Such corrections require one potential
plane per distribution plane.

`bracket_plane_fp32_ffi` returns the masked spectrum and gradient scratch as
`complex64`. The spectrum still needs the FFT scale of 128 × 96 or 288 × 96.
The public nonlinear operator widens it to `complex128` before applying
the scale, so JAX can fuse both operations into the RK4 update.
The fused native electrostatic and SBP RK kernels read the raw spectrum
and apply the scale in FP64 when adding the nonlinear term. SBP uses
one bracket operand for either the raw `complex64` spectrum or a scaled
`complex128` cuFFT result. Only the latter can share storage with the
outgoing stage. The SBP collision term has its own FP64 input.

## Constrained origin collisions

The CUDA backend uses the same [cylindrical Landau blocks](../../../docs/numerics/sbp-origin.md#assembly-and-application) as JAX. The origin stage packs the two velocity parities and, for symmetric field lines, two spatial cells per matrix. Each warp streams FP64 rows and reduces both components of the complex distribution together. With paired columns and a width divisible by eight the warp reuses those inputs across eight rows. Other widths use one row per warp with a partial final iteration. The weak rate passes through the current constraint before the volume kernel updates the origin.

Rebuild the library after changing the FFI symbols. Run `python -m pytest tests/unit/test_sbp_parallel.py -k "cuda_landau or cuda_constrained_origin"` on a GPU to compare complex products, origin slopes and two fused RK steps against JAX.

## Stencil design

Native and SBP are peers. The headers under `include/gyaradax/` use CUDA and
C++20 and can be included independently of XLA. The handwritten sweeps in
`kernels/native/linear_rhs_es.cuh` and `kernels/sbp/volume.cuh` own thread
mapping, prefetches, barriers, buffer reuse and fused outputs. Their
corresponding `.cu` files validate JAX operands and select specializations.

- `types/windows.cuh` checks the axis, signed interval and each sample type.
  A projection uses spatial offsets −1 through +2. Its transpose needs −2
  through +1. A window that supplies just one cannot serve the other.
- `types/views.cuh` separates phase, gyro and field offsets. Preserve the
  index width of the layout when caching a partial address.
- `memory/ring.cuh` represents plane-major and row-major shared storage.
  A sweep publishes the current plane to other threads at a block barrier.
  Velocity neighbours are private to the lane. All padded lanes must still
  reach the barriers.
- `ops/velocity.cuh` applies five coefficients in increasing offset order.
  Native FP64 and double-single continue the parallel sum with staged
  register values. SBP starts a separate sum from a shared-memory window.
  The general native RHS evaluates D1 and D4 independently before scaling,
  since combining their coefficients would change rounding.
- `ops/distribution.cuh` distinguishes physical and mixed distributions.
  Reconstruct only when the input includes a skin correction. An A_parallel
  drive can also be present on an already physical input.
- `ops/sbp/` contains the numerical contractions and lifts. The caller
  decides where to store the results. `execution/native/` and
  `execution/sbp/` define geometry and scratch sizes shared by host and
  device. Keep tuning decisions there and keep barriers out of numerical
  helpers.

## Kernel files

- `kernels/stencil_ffi.cuh` defines XLA buffer and attribute types. `kernels/sbp.cuh` holds SBP launch and buffer helpers.
- `kernels/sbp_fields.cu` contracts the SBP adjoint and projected curvature responses at each spatial and Fourier point.
- `kernels/sbp_faces.cu` projects open traces and returns the characteristic response in the reduced magnetic moment basis.
- `kernels/sbp_landau.cu` applies the real velocity parity blocks to the complex constrained origin.
- `kernels/sbp_upwind.cu` projects third differences and applies the reduced Zolotarev-Woodbury solves.
- `kernels/linear_rhs_fused.cu` runs the general native RHS with optional A_parallel, B_parallel and conservative parallel dissipation.
- `kernels/collision_rhs.cu` evaluates the separate native collision stencil. It shares the tap ordering in `ops/native/tables.cuh` and halo layout in `execution/native/shard_halo.cuh` with the native sweep.
- `kernels/field_moments.cu` computes velocity moments for the kinetic EM field solve.
- `kernels/cufft_graph_bracket_true_fp32.cu`, `kernels/cufft_graph_bracket_fp64.cu`: v5 cuFFT Poisson bracket (mixed precision / FP64).
- `kernels/cufft_bracket_v6.cu`: v6 Poisson bracket (needs cuFFTDx, see above).
- `kernels/bracket_v5_pack_select.cuh`: explicit pack kernel and the plan-time C2C path selection of the v5 bracket.
- `lto_callbacks/`: cuFFT LTO load/store callbacks and the shared pack routines.
- `kernels/bracket_plane.cu` implements both optional plane sizes.
