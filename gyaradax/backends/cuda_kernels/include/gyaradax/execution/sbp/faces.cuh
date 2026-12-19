#pragma once

#include <gyaradax/execution/schedule.cuh>

namespace sbp {

struct FacePlan {
    dim3 trace_grid;
    int rank, response_threads;

    static FacePlan select(int na, int nv, int nk, int rank, int dim) {
        using namespace stencil;
        int blocks = PointBlock::count(nk);
        bool together = rank <= 2 && blocks <= SmResources::max_grid_yz &&
                        2 * na <= SmResources::max_grid_yz;
        return {together ? dim3(nv, blocks, 2 * na) : dim3(blocks, 2 * rank, na * nv),
                together ? rank : 0, PointBlock::active(dim)};
    }
};

} // namespace sbp
