#pragma once

#include <gyaradax/execution/schedule.cuh>

namespace stencil {

inline cudaError_t device_memory(SharedMemory& memory) {
    int device;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    auto read = [&](cudaDeviceAttr attribute, size_t& value) {
        int bytes;
        auto error = cudaDeviceGetAttribute(&bytes, attribute, device);
        if (error == cudaSuccess) value = bytes;
        return error;
    };
    status = read(cudaDevAttrMaxSharedMemoryPerBlockOptin, memory.per_block);
    if (status != cudaSuccess) return status;
    status = read(cudaDevAttrMaxSharedMemoryPerMultiprocessor, memory.per_sm);
    if (status != cudaSuccess) return status;
    return read(cudaDevAttrReservedSharedMemoryPerBlock, memory.reserved);
}

struct Launch {
    dim3 grid, block;
    size_t bytes = 0, ceiling = 0, static_bytes = 0;

    template <class Kernel>
    cudaError_t configure(Kernel kernel) const {
        if (bytes + static_bytes > SmResources::default_shared) {
            if (bytes > ceiling) return cudaErrorInvalidConfiguration;
            auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                int(ceiling));
            if (status != cudaSuccess) return status;
        }
        return cudaSuccess;
    }

    template <class Arg>
    cudaError_t submit(cudaStream_t stream, cudaKernel_t kernel, Arg arg) const {
        void* args[] = {&arg};
        return cudaLaunchKernel(kernel, grid, block, args, bytes, stream);
    }

    template <class Kernel, class... Args>
    cudaError_t submit(cudaStream_t stream, Kernel kernel, const Args&... args) const {
        kernel<<<grid, block, bytes, stream>>>(args...);
        return cudaGetLastError();
    }
};

} // namespace stencil
