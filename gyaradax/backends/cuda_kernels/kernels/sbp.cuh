#pragma once

#include "stencil_ffi.cuh"
#include <gyaradax/ops/complex.cuh>
#include <gyaradax/execution/sbp/strip.cuh>
#include <gyaradax/types/sbp.cuh>

namespace sbp {
inline Z *complex_data(stencil::Complex buffer) { return reinterpret_cast<Z *>(buffer.untyped_data()); }

// all launches of a kernel on the same device share its opt-in limit
template <class Kernel>
inline cudaError_t configure_shared(Kernel kernel, size_t bytes, int limit) {
    if (bytes <= default_shared_bytes) return cudaSuccess;
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
}

} // namespace sbp
