#pragma once

#include <gyaradax/execution/sbp/strip.cuh>
#include <gyaradax/types/windows.cuh>
#include <gyaradax/types/sbp.cuh>

namespace sbp {

// Two alternating mu planes, each extended by the asymmetric third difference.
struct ProjectTile {
    using Support = stencil::Project4;
    using Bounds = stencil::LaunchBounds<56, 4>;
    using SkinBounds = stencil::LaunchBounds<72, 3>;
    static_assert(Bounds::threads == SkinBounds::threads);
    static constexpr int modes = strip_modes, max_rows = Bounds::threads / modes;
    static constexpr int left = -Support::lower, halos = left + Support::upper;
    static_assert(Bounds::threads % modes == 0);

    template <int Rank, bool HasSkin> static consteval int blocks() {
        return Rank == 2 && HasSkin ? SkinBounds::blocks : Bounds::blocks;
    }

    __host__ __device__ static constexpr int plane_stride(int rows) {
        return (rows + halos) * modes;
    }

    __host__ __device__ static constexpr int halo_row(Strip strip, int row) {
        static_assert(left == 1);
        return row == 0 ? strip.start + Support::lower : strip.stop + row - left;
    }

    static dim3 grid(int na, int nv, int nk, int strips) {
        return dim3(nv, stencil::divide_up(nk, modes), na * strips);
    }
    static dim3 block(int rows) { return dim3(modes, rows); }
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
