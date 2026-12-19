#pragma once

#include <gyaradax/execution/schedule.cuh>

namespace sbp {

struct LandauTile {
    static constexpr int warps = 2;
    static constexpr int paired_rows = 8;
    static constexpr int threads = warps * stencil::SmResources::warp;
    static constexpr int unroll(int rows) { return rows > 1 ? 2 : 4; }
};

} // namespace sbp
