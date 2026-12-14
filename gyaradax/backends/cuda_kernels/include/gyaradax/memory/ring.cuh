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

template <class T, class S, int Lanes, int Halo>
struct row_ring {
    static_assert(Lanes > 0 && Halo >= 0);
    T* data;
    int lane;

    __host__ __device__ static constexpr int elements(int rows) {
        return (rows + 2 * Halo) * S::size * Lanes;
    }
    __device__ __forceinline__ T& operator()(int row, int p) const {
        return data[((row + Halo) * S::size + p) * Lanes + lane];
    }
};

} // namespace stencil
