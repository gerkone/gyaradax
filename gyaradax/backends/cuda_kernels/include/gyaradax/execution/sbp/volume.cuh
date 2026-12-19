#pragma once

#include <gyaradax/execution/sbp/strip.cuh>
#include <gyaradax/execution/schedule.cuh>
#include <gyaradax/memory/ring.cuh>
#include <gyaradax/ops/sbp/volume.cuh>
#include <gyaradax/types/sbp.cuh>

namespace sbp {

// A strip owns the physical velocity ring, private outgoing moments, then
// (upwind only) two correction planes with asymmetric spatial halos.
template <VolumeNumerics N, int HaloPlanes> struct VolumeTile {
    using Stream = std::conditional_t<N.upwind(), stencil::Stream7, stencil::Stream5>;
    using Correction = stencil::Correct4;
    static constexpr int modes = strip_modes, halo_rows = N.closure;
    static constexpr int min_rows = 2 * halo_rows, min_extent = min_rows;
    static_assert(HaloPlanes >= 2);
    using Ring = stencil::row_ring<Z, stencil::Velocity5, modes, halo_rows, HaloPlanes>;
    static constexpr int internal_halos = Stream::upper - Stream::lower;

    int tile, moments;

    __host__ __device__ constexpr int corrections_begin() const {
        return Ring::elements(tile) + moments * tile * modes;
    }
    __host__ __device__ static constexpr int correction_rows(int tile) {
        return tile + (Correction::upper - Correction::lower);
    }
    __host__ __device__ constexpr size_t bytes() const {
        int buffers = N.upwind() ? 2 : 0;
        return (corrections_begin() + buffers * correction_rows(tile) * modes) * sizeof(Z);
    }

    // Group mu blocks per (a, strip, k-tile) on upwind for correction reuse in L2.
    static dim3 grid(int na, int nm, int nk, int strips) {
        int nk_blocks = stencil::divide_up(nk, modes);
        return N.upwind() ? dim3(nk_blocks * nm, strips, na) : dim3(nk_blocks, strips, na * nm);
    }
};

template <VolumeNumerics N>
struct VolumeFamily {
    static constexpr int registers = N.upwind() ? 72 : 64;
    using Compact = stencil::Schedule<VolumeTile<N, stencil::Velocity5::size>,
                                      registers, N.upwind() ? 3 : 4>;
    static constexpr int address_registers =
        2 * stencil::SmResources::allocation / stencil::SmResources::warp;
    using Wide = stencil::Schedule<VolumeTile<N, 2>, registers + address_registers, 2>;
    using Plans = stencil::TileFamily<Compact, Wide>;
};

} // namespace sbp
