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

struct UpwindCfg {
    int ke, ko, rank;
    bool paired;
    __device__ constexpr int phi_table(bool odd_mode, bool odd_channel) const {
        return 2 * odd_mode + (odd_channel != (paired && odd_mode));
    }

    consteval int order() const { return ke + ko; }
};

template <class Run>
auto dispatch_solve(int ke, int ko, int rank, bool paired, Run launch) {
    auto run = [&]<int Ke, int Ko, int Rank>() {
        if (paired) return launch.template operator()<UpwindCfg{Ke, Ko, Rank, true}>();
        return launch.template operator()<UpwindCfg{Ke, Ko, Rank, false}>();
    };
    auto dispatch = [&]<int Ko>() {
        if (ke == 1) return run.template operator()<1, Ko, 1>();
        if (rank == 1) return run.template operator()<2, Ko, 1>();
        return run.template operator()<2, Ko, 2>();
    };
    return ko ? dispatch.template operator()<1>() : dispatch.template operator()<0>();
}

enum class SolveVariant { dmma_register, dmma_split, dmma, scalar_cached, scalar };
struct SolvePlan {
    SolveVariant variant;
    dim3 grid, block;
    size_t bytes;
};

template <UpwindCfg Cfg>
SolvePlan solve_plan(int stride, int na, int nv, int ptx, size_t per_block) {
    using Dmma = DmmaScratch<Cfg.order(), Cfg.rank>;
    using Scalar = PoleScratch<Cfg.order(), Cfg.rank>;
    int m = Cfg.paired ? nv / 2 : nv;
    int velocities = na * m;
    if (ptx >= Dmma::min_ptx) {
        int blocks = stencil::divide_up(stride, Dmma::cells);
        if constexpr (Cfg.rank == 1) {
            if (Dmma::register_output(na, m))
                return {SolveVariant::dmma_register, dim3(blocks), Dmma::threads,
                        Dmma::template bytes<true>(velocities)};
        }
        if constexpr (Cfg.rank == 2 && Cfg.paired) {
            using Split = DmmaScratch<Cfg.order(), Cfg.rank, true>;
            if (nv % 2 == 0 && Split::register_output(na, m))
                return {SolveVariant::dmma_split, dim3(blocks, 2), Split::threads,
                        Split::template bytes<true>(velocities)};
        }
        size_t bytes = Dmma::template bytes<false>(velocities);
        if (bytes <= per_block)
            return {SolveVariant::dmma, dim3(blocks), Dmma::threads, bytes};
    }
    dim3 grid(stencil::divide_up(stride, Scalar::lanes)), block(Scalar::lanes, Scalar::rows);
    size_t cached = Scalar::template bytes<true>(velocities);
    if (cached <= per_block) return {SolveVariant::scalar_cached, grid, block, cached};
    return {SolveVariant::scalar, grid, block, Scalar::template bytes<false>(velocities)};
}

} // namespace sbp
