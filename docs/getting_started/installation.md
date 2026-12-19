# Installation

`gyaradax` needs Python 3.12 or newer. The base package runs on CPU JAX. GPUs need the CUDA 13 extra, which adds the CUDA build of JAX, cuFFTDx (`nvidia-mathdx`) and NCCL.

```bash
git clone https://github.com/gerkone/gyaradax.git
cd gyaradax
conda env create -f environment.yml    # optional: Python, CUDA toolkit, cmake, compilers
conda activate gyaradax_env
pip install -e ".[cuda13]"             # or pip install -e . for CPU only
```

The install provides the `gyaradax` command. `gyaradax info` lists the devices JAX sees and which backends are available. Add the `dev` extra for the test tools, and `docs` to build this documentation (`sphinx-build docs docs/_build`).

## CUDA backend

The CUDA backend is optional. It replaces the linear RHS, the field moments and the nonlinear bracket with fused kernels called through the [XLA FFI](https://docs.jax.dev/en/latest/ffi.html). It needs the CUDA toolkit 13.1 or newer and a GPU of compute capability 8.0 or newer (A100, H100, B200 / B300, ...). Build it once from `gyaradax/backends/cuda_kernels/`:

```bash
cd gyaradax/backends/cuda_kernels
cmake -S . -B _build -DPython3_EXECUTABLE="$(command -v python)"
cmake --build _build --parallel
ctest --test-dir _build --output-on-failure
cmake --install _build
```

A fresh build defaults to Release and installs the shared library in `gyaradax/backends/cuda_kernels/`. Use `cmake --install _build --prefix /path/to/staging` to stage a separate copy. To run just the stencil contract checks on a CPU host with NVCC, configure with `-DBUILD_CUDA_BACKEND=OFF` and skip the install step.

The default backend stays `jax`. Select the kernels with `--backend cuda`, or with `backend: auto` (in the config or on the command line), which picks CUDA whenever the library and a GPU are present and warns when it falls back to JAX on a GPU. The build prints compiler warnings from the jaxlib headers
(`-Wreturn-type`); they are expected.

Build options:

`GPU_ARCHITECTURES`
: Kernel architectures. The default, `native`, builds for the GPU of the build machine only. A checkout shared by different nodes needs them listed, e.g. `-DGPU_ARCHITECTURES="80;90;103"` for A100, H100 and B300.

`LTO_ARCHITECTURES`
: Architectures of the cuFFT LTO callbacks, default `80;90;100`.

`CUFFTDX_NKY_MAX`
: Largest retained `nky` used to generate cuFFTDx row lengths (default 192). For grids through 257 × 65, `-DCUFFTDX_NKY_MAX=65` shortens the build. The X transform uses cuFFT and has no corresponding compile-time grid limit.

`CUFFTDX_INCLUDE_DIR`
: Directory containing `cufftdx.hpp`. The CUDA backend requires these headers. By default CMake locates them in the Python package `nvidia-mathdx` from the `cuda13` extra.

Run `gyaradax info` to see the compiled GPU architectures and the mixed and FP64 row lengths available on this device. The solver picks an alias-free compiled length for each grid. If the device or grid is outside the build, the error identifies the CMake setting to change.

## Multi-GPU

Sharded runs need NCCL (`nvidia-nccl-cu13`, part of the `cuda13` extra). `gyaradax info` reports whether it is installed. See {doc}`running`.

## Tests

```bash
pip install -e ".[test]"
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false python -m pytest tests/ -x -q --download-test-data
```

Most tests compare against GKW reference runs on Hugging Face ([gerkone/gyaradax-tests](https://huggingface.co/datasets/gerkone/gyaradax-tests)), which `--download-test-data` fetches into `$GYARADAX_TEST_DATA` (default `~/.cache/gyaradax/test_data`). Without it, those tests skip. {doc}`../contributing` has the other ways to enable the download and what the tests check.
