#pragma once

#include <cuda_runtime.h>

namespace stencil {

struct ParallelTerms {
    bool apar, bpar, conservative;
    consteval bool electromagnetic() const { return apar || bpar; }
};

// A zero extent is dynamic. A partial ky tile keeps its padded lanes alive
// until after the last barrier.
struct ParallelBlock {
    int max_threads;
    int rows = 0, modes = 0;
    bool tiled = false;

    consteval bool valid() const {
        return max_threads > 0 && max_threads <= 1024 &&
               ((rows == 0 && modes == 0) ||
                (!tiled && rows > 0 && modes > 0 && rows * modes == max_threads));
    }
};

template <bool Conservative>
struct ParallelScratch {
    static constexpr int distribution = 0, gyro = 1, projection = 2;

    static constexpr size_t bytes(int threads) {
        constexpr int planes = Conservative ? projection + 1 : gyro + 1;
        return planes * size_t(threads) * sizeof(double2);
    }
};

} // namespace stencil
