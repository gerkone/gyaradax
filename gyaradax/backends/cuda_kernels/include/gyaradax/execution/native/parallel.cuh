#pragma once

#include <gyaradax/execution/native/grid.cuh>
#include <gyaradax/types/physics.cuh>

namespace stencil {

template <class Offset, int Blocks>
struct ParallelColumns : LaunchBounds<64, Blocks> { using offset_type = Offset; };
template <ParallelTerms Terms, bool Halo>
constexpr bool local_apar = !Terms.rk && Terms.fields.apar && !Terms.fields.bpar &&
                            !Terms.conservative && !Halo;
struct AparColumns : LaunchBounds<80, 2> { using offset_type = unsigned; };
struct StageColumns : LaunchBounds<96, 2> { using offset_type = unsigned; };
using CompactColumns = ParallelColumns<unsigned, 2>;
using WideColumns = ParallelColumns<size_t, 1>;

template <ParallelTerms Terms, bool Halo>
using ShortColumns = std::conditional_t<Terms.rk, StageColumns,
                     std::conditional_t<local_apar<Terms, Halo>, AparColumns, CompactColumns>>;

struct ParallelFamily {
    static constexpr int max_rows = WideColumns::threads;

    template <class Short, class Submit>
    static constexpr auto plan(int ns, int nky, bool wide, Submit submit) {
        if (wide)
            return submit.template operator()<WideColumns>(ModeTile::plan(ns, nky, WideColumns::threads));
        return ColumnFamily<Short, WideColumns>::select(ns, nky, submit);
    }
};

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
