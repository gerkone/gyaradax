#pragma once

#include <gyaradax/execution/sbp/strip.cuh>
#include <gyaradax/execution/schedule.cuh>
#include <gyaradax/memory/ring.cuh>
#include <gyaradax/ops/collision.cuh>
#include <gyaradax/types/physics.cuh>
#include <gyaradax/types/sbp.cuh>

namespace sbp {
using stencil::VolumeTerms;

template <class Run>
auto dispatch_volume(int rank, bool apar, bool rk, bool collisions, bool conserve, Run run) {
    return stencil::specialize([&]<bool Apar, bool RK, bool Coll, bool Conserve>() {
        constexpr bool conserving = Coll && Conserve;
        if (rank == 2) return run.template operator()<VolumeTerms{2, Apar, RK, Coll, conserving}>();
        if (rank == 1) return run.template operator()<VolumeTerms{1, Apar, RK, Coll, conserving}>();
        return run.template operator()<VolumeTerms{0, Apar, RK, Coll, conserving}>();
    }, apar, rk, collisions, conserve);
}

constexpr int measurement_forms(int stage) {
    switch (stage) {
        case 1: return 3;
        case 3: return 8;
        case 4: return 1;
        default: return 0;
    }
}

__host__ __device__ constexpr int mode_groups(int nk) {
    return stencil::divide_up(nk, strip_modes);
}

// velocity ring, private moments and optional upwind correction planes
template <VolumeTerms N, int HaloPlanes, int Stage = 0> struct VolumeTile {
    using Stream = std::conditional_t<N.upwind(), stencil::Stream7, stencil::Stream5>;
    using Correction = stencil::Correct4;
    static constexpr int modes = strip_modes, halo_rows = closure_rows;
    static constexpr int min_rows = 2 * halo_rows, min_extent = min_cells;
    static_assert(HaloPlanes >= 2);
    using Ring = stencil::row_ring<Z, stencil::Velocity5, modes, halo_rows, HaloPlanes>;
    static constexpr int internal_halos = Stream::upper - Stream::lower;

    static_assert(Stage == 0 || (N.rk && (Stage == 1 || Stage == 3 || Stage == 4)));
    static constexpr int stage = Stage;
    static constexpr int forms = measurement_forms(Stage);
    static constexpr int pairs = (forms + 1) / 2;
    static constexpr int extra = pairs + (Stage > 1 ? 1 + N.has_apar : 0);
    int tile, moments;

    __host__ __device__ constexpr int corrections_begin() const {
        return Ring::elements(tile) + (moments + extra) * tile * modes;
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
        int nk_blocks = mode_groups(nk);
        return N.upwind() ? dim3(nk_blocks * nm, strips, na) : dim3(nk_blocks, strips, na * nm);
    }
};

template <VolumeTerms N>
struct VolumeFamily {
    static constexpr int registers = (N.upwind() ? 72 : 64) +
        (N.collisions ? 2 * stencil::CollisionVelocity::size * int(sizeof(Z) / sizeof(int)) : 0);
    static constexpr int warp_unit = stencil::SmResources::allocation / stencil::SmResources::warp;
    static constexpr int compact_registers = registers +
        (N.upwind_rank == 1 && N.has_apar && N.rk && !N.collisions ? warp_unit : 0);
    using Compact = stencil::Schedule<VolumeTile<N, stencil::Velocity5::size>,
                                      compact_registers, N.upwind() || N.collisions ? 3 : 4>;
    static constexpr int address_registers =
        2 * warp_unit;
    using Wide = std::conditional_t<N.collisions && N.upwind(),
        stencil::Schedule<VolumeTile<N, stencil::Velocity5::size>, registers, 2>,
        stencil::Schedule<VolumeTile<N, 2>, registers + address_registers, 2>>;
    template <int Stage>
    using Measured = stencil::CompiledSchedule<VolumeTile<N, stencil::Velocity5::size, Stage>>;
    using Plans = stencil::TileFamily<Compact, Wide>;
};

#ifdef __CUDA_ARCH__
inline constexpr int target_sm = __CUDA_ARCH__ / 10;
#else
inline constexpr int target_sm = 0;
#endif

template <VolumeTerms N, class Schedule>
struct VolumePolicy {
    static constexpr int launch_blocks(int sm) {
        return Schedule::blocks - int(sm == 103 && N.collisions);
    }

    // colliding measured sweeps keep the register budget of the fixed sweep
    static constexpr int measured_registers(int sm) {
        using Compact = typename VolumeFamily<N>::Compact;
        if (!N.collisions || N.upwind()) return 255;
        return stencil::SmResources::reg_cap(Compact::threads, VolumePolicy<N, Compact>::launch_blocks(sm));
    }

    __host__ __device__ static constexpr bool defer(int sm) {
        constexpr bool compact = std::is_same_v<Schedule, typename VolumeFamily<N>::Compact>;
        return sm != 103 && (sm == 90 || compact) && !N.upwind() &&
               N.rk && N.has_apar && !N.collisions;
    }
};

} // namespace sbp
