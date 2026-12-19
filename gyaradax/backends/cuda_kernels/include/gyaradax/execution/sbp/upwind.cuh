#pragma once

#include <gyaradax/types/sbp.cuh>
#include <gyaradax/execution/schedule.cuh>

namespace sbp {

struct Channels {
    Z left_even, left_odd, right_even, right_odd;
    static constexpr int count = 4;
};

// A pole batch followed, when cached, by input and output velocity tiles.
// Each cell carries left/right times even/odd, with adjacent cells in x.
template <int Order, int Rank> struct PoleScratch {
    static constexpr int channels = Channels::count, lanes = stencil::SmResources::warp / channels;
    static constexpr int rows = stencil::PointBlock::threads / lanes;
    static constexpr int blocks(bool cached) { return cached ? (Order == 1 ? 4 : Order == 2 ? 3 : 2) : 3; }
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

template <int Order, int Rank, bool Split = false> struct DmmaScratch {
    static_assert(!Split || Rank == 2);
    static constexpr int min_ptx = 90, rows = 16, channel_words = 8;
    static constexpr int threads = stencil::SmResources::warp;
    static constexpr int cells = channel_words / 2;
    static constexpr int column_words = (Split ? 2 : Channels::count) * channel_words;
    static constexpr int left_even = 0, left_odd = channel_words;
    static constexpr int right_even = 2 * channel_words, right_odd = 3 * channel_words;

    __device__ static void store(double *p, Channels x) {
        p[left_even] = x.left_even.x;
        p[left_even + 1] = x.left_even.y;
        p[left_odd] = x.left_odd.x;
        p[left_odd + 1] = x.left_odd.y;
        if constexpr (Split) return;
        p[right_even] = x.right_even.x;
        p[right_even + 1] = x.right_even.y;
        p[right_odd] = x.right_odd.x;
        p[right_odd + 1] = x.right_odd.y;
    }

    __device__ static Channels load(const double *p) {
        return {{p[left_even], p[left_even + 1]}, {p[left_odd], p[left_odd + 1]},
                {p[right_even], p[right_even + 1]}, {p[right_odd], p[right_odd + 1]}};
    }

    static constexpr bool register_output(int species, int velocities) {
        if constexpr (Split) return species == 2 && velocities == rows;
        return Rank == 1 && species <= 2 && velocities <= rows;
    }
    static constexpr int velocity_stride = Rank * column_words + 4;
    static constexpr int pole_stride = Order * column_words + 4;
    static constexpr int pole_words = rows * pole_stride;

    __host__ __device__ static constexpr size_t velocity_words(int velocities) {
        return size_t(velocities) * velocity_stride;
    }

    template <bool RegOut> static constexpr size_t bytes(int velocities) {
        static_assert(Split ? RegOut : (!RegOut || Rank == 1));
        return (pole_words + (RegOut ? 1 : 2) * velocity_words(velocities)) * sizeof(double);
    }
};

} // namespace sbp
