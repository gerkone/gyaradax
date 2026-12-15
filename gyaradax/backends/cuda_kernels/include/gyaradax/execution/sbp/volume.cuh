#pragma once

#include <gyaradax/execution/sbp/strip.cuh>
#include <gyaradax/memory/ring.cuh>
#include <gyaradax/ops/sbp/volume.cuh>
#include <gyaradax/types/sbp.cuh>

namespace sbp {

// A strip owns the physical velocity ring, private outgoing moments, then
// (upwind only) two correction planes with asymmetric spatial halos.
template <VolumeNumerics N> struct VolumeTile {
    using Stream = std::conditional_t<N.upwind(), stencil::Stream7, stencil::Stream5>;
    using Correction = stencil::Correct4;
    static constexpr int modes = 16, halo_rows = N.closure;
    using Ring = stencil::row_ring<Z, stencil::Velocity5, modes, halo_rows>;
    static constexpr int max_moments = N.upwind() ? 3 : 4;
    static constexpr int large_rows = 18;
    static constexpr int rows = N.upwind() ? 14 :
        (default_shared_bytes / sizeof(Z) - Ring::elements(0)) /
        ((stencil::Velocity5::size + max_moments) * modes);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    static constexpr int max_threads = (N.upwind() ? large_rows : rows) * modes;
    static constexpr int blocks = N.upwind() ? 3 : resident_blocks;
#else
    static constexpr int max_threads = rows * modes;
    static constexpr int blocks = resident_blocks;
#endif

    int tile, moments;

    __host__ __device__ constexpr int corrections_begin() const {
        return Ring::elements(tile) + moments * tile * modes;
    }
    __host__ __device__ static constexpr int correction_rows(int tile) {
        return tile + (Correction::upper - Correction::lower);
    }
    constexpr size_t bytes() const {
        int buffers = N.upwind() ? 2 : 0;
        return (corrections_begin() + buffers * correction_rows(tile) * modes) * sizeof(Z);
    }

    // Group mu blocks per (a, strip, k-tile) on upwind for correction reuse in L2.
    static dim3 grid(int na, int nm, int ns, int nk, int max_rows) {
        int strips = (ns + max_rows - 1) / max_rows;
        int nk_blocks = (nk + modes - 1) / modes;
        return N.upwind() ? dim3(nk_blocks * nm, strips, na) : dim3(nk_blocks, strips, na * nm);
    }
};

} // namespace sbp
