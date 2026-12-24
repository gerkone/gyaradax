#pragma once

#include <gyaradax/types/windows.cuh>

namespace stencil {

// Plane numbers are already wrapped by the sweep. Only the current plane
// is shared across lanes. The kernel owns publication and reuse barriers.
template <class T, class S>
struct plane_ring {
    T* data;
    int stride;

    __host__ __device__ static constexpr int elements(int stride) { return S::size * stride; }
    __device__ __forceinline__ T* plane(int p) const { return data + p * stride; }
    __device__ __forceinline__ T& operator()(int p, int i) const { return plane(p)[i]; }
};

} // namespace stencil
