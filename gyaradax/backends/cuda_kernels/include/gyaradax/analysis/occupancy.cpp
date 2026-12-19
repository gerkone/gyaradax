#include <gyaradax/execution/schedule.cuh>
#include <cuda_occupancy.h>
#include <algorithm>
#include <iostream>

int main() {
    using Arch = stencil::SmResources;
    cudaOccDeviceProp gpu;
    int sm;
    if (!(std::cin >> sm >> gpu.sharedMemPerMultiprocessor >> gpu.sharedMemPerBlockOptin
                   >> gpu.reservedSharedMemPerBlock >> gpu.maxThreadsPerMultiprocessor)) return 1;
    gpu.computeMajor = sm / 10;
    gpu.computeMinor = sm % 10;
    gpu.maxThreadsPerBlock = Arch::max_threads;
    gpu.warpSize = Arch::warp;
    gpu.numSms = 1; // single-SM calculation
    gpu.regsPerMultiprocessor = gpu.regsPerBlock = Arch::registers;
    gpu.sharedMemPerBlock = std::min(gpu.sharedMemPerBlockOptin, Arch::default_shared);
    cudaOccDeviceState state;
    cudaOccFuncAttributes kernel;
    kernel.maxThreadsPerBlock = Arch::max_threads;
    kernel.shmemLimitConfig = FUNC_SHMEM_LIMIT_OPTIN;
    int threads;
    size_t dynamic;
    while (std::cin >> threads >> kernel.numRegs >> dynamic >> kernel.sharedSizeBytes) {
        kernel.maxDynamicSharedSizeBytes = gpu.sharedMemPerBlockOptin -
            std::min(gpu.sharedMemPerBlockOptin, kernel.sharedSizeBytes);
        cudaOccResult r{};
        auto status = cudaOccMaxActiveBlocksPerMultiprocessor(
            &r, &gpu, &kernel, &state, threads, dynamic);
        if (status != CUDA_OCC_SUCCESS) {
            std::cerr << "CUDA occupancy calculator error " << status << " for SM" << sm;
            return 2;
        }
        int n = r.activeBlocksPerMultiprocessor;
        std::cout << n << ' ' << r.blockLimitRegs << ' ' << r.blockLimitSharedMem << ' '
                  << r.blockLimitWarps << ' ' << r.blockLimitBlocks << ' '
                  << r.allocatedRegistersPerBlock << ' ' << r.allocatedSharedMemPerBlock << ' '
                  << Arch::reg_cap(threads, std::max(n, 1)) << ' '
                  << Arch::reg_cap(threads, n + 1) << '\n';
    }
}
