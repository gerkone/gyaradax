"""Measure sustained scalar FP64 and streaming copy rates on visible CUDA device 0.

Run with python -m gyaradax.performance.calibrate --output device.json.
Requires nvcc. The CUDA source travels with the Python module in wheels.
"""

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

_SOURCE = r"""
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>

#define CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); exit(1); } } while (0)

constexpr int threads = 256, chains = 8, iterations = 1024;
constexpr int warmups = 8, batch = 16, samples = 9;

__global__ void arithmetic(double *out, double factor) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double x[chains];
    #pragma unroll
    for (int j = 0; j < chains; ++j) x[j] = i + j;
    #pragma unroll 8
    for (int k = 0; k < iterations; ++k) {
        #pragma unroll
        for (int j = 0; j < chains; ++j)
            x[j] = __fma_rn(x[j], factor, 0.125);
    }
    #pragma unroll
    for (int j = 0; j < chains; ++j) out[j * gridDim.x * blockDim.x + i] = x[j];
}

__global__ void initialize(double2 *src) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    src[i] = make_double2(i * 0.123456789, i * 0.987654321);
}

__global__ void stream_copy(double2 *dst, const double2 *src) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = src[i];
}

template<class Launch> void measure(Launch launch) {
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < warmups; ++i) launch();
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    printf("[");
    for (int sample = 0; sample < samples; ++sample) {
        CHECK(cudaEventRecord(start));
        for (int i = 0; i < batch; ++i) launch();
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        printf("%s%.9g", sample ? "," : "", ms / batch);
    }
    printf("]");
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
}

int main() {
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, 0));
    int driver;
    CHECK(cudaDriverGetVersion(&driver));
    int blocks = p.multiProcessorCount * 8;
    size_t flops = size_t(blocks) * threads * chains * iterations * 2;
    constexpr size_t chunk = threads * sizeof(double2);
    size_t bytes = std::max(size_t(256) << 20, size_t(p.l2CacheSize) * 4);
    int copy_blocks = (bytes + chunk - 1) / chunk;
    bytes = copy_blocks * chunk;
    double2 *src, *dst;
    CHECK(cudaMalloc(&src, bytes));
    CHECK(cudaMalloc(&dst, bytes));
    initialize<<<copy_blocks, threads>>>(src);
    CHECK(cudaGetLastError());
    printf(R"({"threads_sm":%d,)", p.maxThreadsPerMultiProcessor);
    printf(R"("name":"%s","sm":%d,"shared_sm":%zu,"shared_block":%zu,"reserved":%zu,)",
           p.name, p.major * 10 + p.minor, p.sharedMemPerMultiprocessor,
           p.sharedMemPerBlockOptin, p.reservedSharedMemPerBlock);
    printf(R"("driver":%d,"runtime":%d,"l2_bytes":%d,"sm_count":%d,"batch":%d,"warmups":%d,)",
           driver, CUDART_VERSION, p.l2CacheSize, p.multiProcessorCount, batch, warmups);
    printf(R"("fp64_flops":%zu,"copy_bytes":%zu,"fma_ms":)", flops, 2 * bytes);
    measure([&] { arithmetic<<<blocks, threads>>>(reinterpret_cast<double *>(dst), 1.000001); });
    printf(R"(,"copy_ms":)");
    measure([&] { stream_copy<<<copy_blocks, threads>>>(dst, src); });
    printf("}\n");
    CHECK(cudaFree(src));
    CHECK(cudaFree(dst));
}
"""


def _compile(directory):
    local = Path(sys.executable).with_name("nvcc")
    nvcc = local if local.is_file() else shutil.which("nvcc")
    if not nvcc:
        raise FileNotFoundError("CUDA calibration requires nvcc in the Python environment or PATH")
    source = directory / "calibrate.cu"
    source.write_text(_SOURCE)
    executable = directory / "calibrate"
    env = os.environ.copy()
    if nvcc == local:
        env["PATH"] = str(local.parent) + os.pathsep + env.get("PATH", "")
    subprocess.run([nvcc, "-O3", "-arch=all-major", source, "-o", executable], check=True, env=env)
    return executable


def _rates(data):
    return {
        **data,
        "method": "CUDA events, median batch mean, scalar DFMA and streaming double2 copy",
        "fp64_tflops": data["fp64_flops"] / statistics.median(data["fma_ms"]) / 1e9,
        "hbm_gbs": data["copy_bytes"] / statistics.median(data["copy_ms"]) / 1e6,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        executable = _compile(Path(tmp))
        data = json.loads(subprocess.check_output([executable]))
    args.output.write_text(json.dumps(_rates(data), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
