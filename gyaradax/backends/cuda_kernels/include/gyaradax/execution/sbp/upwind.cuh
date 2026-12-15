#pragma once

#include <gyaradax/types/sbp.cuh>

namespace sbp {

// A pole batch followed, when cached, by input and output velocity tiles.
// Each cell carries left/right times even/odd, with adjacent cells in x.
template <int Order, int Rank> struct PoleScratch {
    static constexpr int lanes = 8, rows = 16, channels = 4;
    static constexpr int threads = lanes * rows;
    static constexpr int pole_stride = Order * channels * lanes;
    static constexpr int velocity_stride = Rank * channels * lanes;
    static constexpr int pole_words = rows * pole_stride;

    __host__ __device__ static constexpr size_t velocity_words(int velocities) {
        return size_t(velocities) * velocity_stride;
    }

    template <bool Cached> static constexpr size_t bytes(int velocities) {
        return (pole_words + (Cached ? 2 * velocity_words(velocities) : 0)) * sizeof(Z);
    }
};

// One warp handles four cells. Each channel stores real/imag pairs for
// all four cells, with four doubles of padding at the end of each row.
template <int Order, int Rank> struct DmmaScratch {
    static constexpr int cells = 4, rows = 16, threads = 32;
    static constexpr int channel_words = 2 * cells, column_words = 4 * channel_words;
    static constexpr int velocity_stride = Rank * column_words + 4;
    static constexpr int pole_stride = Order * column_words + 4;
    static constexpr int pole_words = rows * pole_stride;

    __host__ __device__ static constexpr size_t velocity_words(int velocities) {
        return size_t(velocities) * velocity_stride;
    }

    template <bool RegOut> static constexpr size_t bytes(int velocities) {
        static_assert(!RegOut || Rank == 1);
        return (pole_words + (RegOut ? 1 : 2) * velocity_words(velocities)) * sizeof(double);
    }
};

} // namespace sbp
