#pragma once

#include <gyaradax/execution/schedule.cuh>
#include <gyaradax/types/views.cuh>

namespace sbp {
constexpr int strip_modes = stencil::SmResources::warp / 2;

struct Strip {
    int start, stop;
};

__host__ __device__ constexpr Strip strip_bounds(int tile, int strip, int nstrips, int ns) {
    int padding = tile * nstrips - ns;
    auto edge = [&](int i) { return tile * i - padding * i / nstrips; };
    return {edge(strip), edge(strip + 1)};
}

struct Chain {
    stencil::view<const int, stencil::end_index> links;
    int ns, nk;

    __host__ __device__ int cell(int s, int k, int &row) const {
        if (s >= 0 && s < ns) [[likely]] {
            row = s;
            return s * nk + k;
        }
        int peer = links[{(s >= ns) * nk + k}];
        if (peer < 0) return -1;
        row = s < 0 ? s + ns : s - ns;
        return row * nk + peer;
    }

    __host__ __device__ int cell(int s, int k) const {
        int row;
        return cell(s, k, row);
    }

#ifdef __CUDACC__
    // the masked correction at an open end uses a valid placeholder index
    __device__ int correction_next(int pos, int s, int k) const {
        return s + 1 < ns ? pos + nk : max(0, links.read({nk + k}));
    }
#endif

    __host__ __device__ bool complete(int s, int k) const {
        return (s > 0 || links[{k}] >= 0) && (s < ns - 2 || links[{nk + k}] >= 0);
    }

    __host__ __device__ bool previous_complete(int s, int k, int prev) const {
        return s ? complete(s - 1, k) : prev >= 0;
    }
};

} // namespace sbp
