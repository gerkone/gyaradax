#pragma once

#include <cuda_runtime.h>

namespace stencil {

__device__ __forceinline__ double2 axpy(double2 a, double c, double2 b) {
    return {a.x + c * b.x, a.y + c * b.y};
}

__device__ __forceinline__ double2 diff(double2 a, double2 b) {
    return {a.x - b.x, a.y - b.y};
}

} // namespace stencil
