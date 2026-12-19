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

struct sweep_index { int v; };

template <class T, class S, int Lanes, int Halo, int Planes>
struct row_ring {
    static_assert(Lanes > 0 && Halo > 0 && Planes > 0);
    static constexpr int origin = Planes == S::size ? Halo : 0;
    T* data;
    int lane, rows;

    __host__ __device__ static constexpr int elements(int rows) {
        return (rows * S::size + 2 * Halo * Planes) * Lanes;
    }
    __host__ __device__ constexpr T& interior(int row, int plane) const {
        return data[((row + origin) * S::size + plane) * Lanes + lane];
    }
    __host__ __device__ constexpr T& halo(int row, sweep_index i) const {
        if constexpr (Planes == S::size) return interior(row, i.v % S::size);
        int h = row < 0 ? rows + 2 * Halo + row : row;
        return data[(rows * (S::size - Planes) + h * Planes + i.v % Planes) * Lanes + lane];
    }
    __host__ __device__ constexpr T& spatial(int row, sweep_index i) const {
        if constexpr (Planes == S::size) return interior(row, i.v % S::size);
        return unsigned(row) < unsigned(rows) ? interior(row, i.v % S::size) : halo(row, i);
    }
};

} // namespace stencil
