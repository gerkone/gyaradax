#pragma once

#include <gyaradax/execution/sbp/strip.cuh>
#include <gyaradax/types/windows.cuh>
#include <gyaradax/types/sbp.cuh>

namespace sbp {

// Two alternating mu planes, each extended by the asymmetric third difference.
struct ProjectTile {
    using Support = stencil::Project4;
    static constexpr int modes = 16, max_rows = 18;
    static constexpr int left = -Support::lower, halos = left + Support::upper;
    static constexpr int threads = modes * max_rows;

    template <int Rank, bool HasSkin> static consteval int blocks() {
        return (Rank == 2 && HasSkin && resident_blocks > 2) ? 3 : resident_blocks;
    }

    __host__ __device__ static constexpr int plane_stride(int rows) {
        return (rows + halos) * modes;
    }

    static constexpr size_t bytes(int rows) { return 2 * plane_stride(rows) * sizeof(Z); }
};

// The first row includes the left halo. Each Fourier lane reads down
// one column of the shared plane without copying it into registers.
struct ProjectWindow {
    using support_type = ProjectTile::Support;
    using value_type = Z;
    const Z *first;

    template <int D> requires support_type::contains<D>
    __device__ __forceinline__ Z get() const {
        return first[(D - support_type::lower) * ProjectTile::modes];
    }
};

} // namespace sbp
