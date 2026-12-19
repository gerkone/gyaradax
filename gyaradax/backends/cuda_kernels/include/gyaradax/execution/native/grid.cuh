#pragma once

#include <gyaradax/execution/schedule.cuh>

namespace stencil {

struct ModeTile {
    int count, width;

    static constexpr ModeTile plan(int ns, int nky, int threads) {
        if (ns <= 0) return {};
        auto [count, width] = StripPlan::balance(nky, threads / ns);
        return {count, width};
    }

    struct Lane {
        int row, local, ky;
        bool live;
    };

    template <bool Tiled = true>
    __host__ __device__ constexpr Lane lane(int tid, int tile, int nky) const {
        if constexpr (!Tiled) return {tid / nky, tid % nky, tid % nky, true};
        int local = tid % width;
        int ky = tile * width + local;
        return {tid / width, local, ky < nky ? ky : nky - 1, ky < nky};
    }
};

template <class Compact, class Tall>
struct ColumnFamily {
    static_assert(Compact::threads <= Tall::threads);
    static constexpr int max_rows = Tall::threads;

    template <class Submit>
    static constexpr auto select(int ns, int nky, Submit submit) {
        if (ns > Compact::threads)
            return submit.template operator()<Tall>(ModeTile::plan(ns, nky, Tall::threads));
        return submit.template operator()<Compact>(ModeTile::plan(ns, nky, Compact::threads));
    }
};

} // namespace stencil
