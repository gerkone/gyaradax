#pragma once

#include <gyaradax/execution/native/grid.cuh>

namespace stencil {

struct ParallelTerms {
    bool apar, bpar, conservative;
};

template <int Blocks>
struct ParallelColumns : LaunchBounds<64, Blocks> { using offset_type = size_t; };
using ParallelFamily = ColumnFamily<ParallelColumns<2>, ParallelColumns<1>>;

template <bool Conservative>
struct ParallelScratch {
    static constexpr int reciprocals = 3;  // 1/T, 1/dv and 1/max(T, epsilon)
    static constexpr int distribution = 0, gyro = 1, projection = 2;

    static constexpr size_t bytes(int threads) {
        constexpr int planes = Conservative ? projection + 1 : gyro + 1;
        return planes * size_t(threads) * sizeof(double2);
    }
};

} // namespace stencil
