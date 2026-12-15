#pragma once

#include <cuda_runtime.h>

namespace stencil {

// native parallel tables store nine shifts, only the central five can be nonzero
constexpr int parallel_width = 9;
constexpr int first_tap = 2;
constexpr int end_tap = 7;

constexpr int collision_width = 9;

// order of (vpar, mu) offsets in collisions._SHIFTS
__host__ __device__ constexpr int2 collision_shift(int k) {
    constexpr int2 offsets[collision_width] = {
        {0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, 1}, {1, -1}, {-1, -1}
    };
    return offsets[k];
}

} // namespace stencil
