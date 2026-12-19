#pragma once

#include <cuda_runtime.h>

namespace sbp {
constexpr int default_shared_bytes = 48 * 1024;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
constexpr int resident_blocks = 2;
#else
constexpr int resident_blocks = 4;
#endif

struct Strip {
    int start, stop;
};

__host__ __device__ constexpr Strip strip_bounds(int tile, int strip, int nstrips, int ns) {
    int padding = tile * nstrips - ns;
    auto edge = [&](int i) { return tile * i - padding * i / nstrips; };
    return {edge(strip), edge(strip + 1)};
}

struct Chain {
    const int *links;
    int ns, nk;

    __device__ int cell(int s, int k, int &row) const {
        if (s >= 0 && s < ns) [[likely]] {
            row = s;
            return s * nk + k;
        }
        int peer = links[(s >= ns) * nk + k];
        if (peer < 0) return -1;
        row = s < 0 ? s + ns : s - ns;
        return row * nk + peer;
    }

    __device__ int cell(int s, int k) const {
        int row;
        return cell(s, k, row);
    }

    // the masked correction at an open end uses a valid placeholder index
    __device__ int correction_next(int pos, int s, int k) const {
        return s + 1 < ns ? pos + nk : max(0, __ldg(links + nk + k));
    }

    __device__ bool complete(int s, int k) const {
        return (s > 0 || links[k] >= 0) && (s < ns - 2 || links[nk + k] >= 0);
    }
};

} // namespace sbp
