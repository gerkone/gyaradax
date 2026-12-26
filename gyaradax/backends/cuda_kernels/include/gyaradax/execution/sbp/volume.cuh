#pragma once

#include <gyaradax/execution/sbp/strip.cuh>
#include <gyaradax/execution/schedule.cuh>
#include <gyaradax/types/physics.cuh>
#include <gyaradax/types/sbp.cuh>
#include <gyaradax/types/windows.cuh>

namespace sbp {
using stencil::VolumeTerms;
inline constexpr int volume_taps = stencil::Velocity5::size + 1, volume_coeffs = 6;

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

// quadratic forms, then the velocity moments of the measured change
constexpr int measurement_slots(int stage, bool apar) {
    return (measurement_forms(stage) + 1) / 2 + (stage > 1 ? 1 + apar : 0);
}

__host__ __device__ constexpr int mode_groups(int nk) {
    return stencil::divide_up(nk, strip_modes);
}

// Reduced fields of one lane, constant along the velocity sweep.
template <VolumeTerms N>
struct HeldFields {
    static constexpr int stream = 0, psi = 1, adjoint = 2, skin = 3, projected = 3 + N.has_apar;
    // the next plane of both magnetic moment neighbours, their fields and the conserved rates
    static constexpr int neighbours = projected + !N.upwind();
    static constexpr int neighbour_skins = neighbours + 2 * N.collisions;
    static constexpr int conserved = neighbour_skins + 2 * (N.collisions && N.has_apar);
    static constexpr int size = conserved + 2 * N.conserve;
};

struct ConservationRecord {
    double weight[2], factor[2];
};

template <VolumeTerms N>
struct CollisionRecord {
    static constexpr int width = N.neighbour_width();
    double neighbour[width];
    [[no_unique_address]] std::conditional_t<N.conserve, ConservationRecord, Empty> conserve;
};

// Table entries of one spatial row and velocity, shared by its Fourier lanes. Each lane copies
// one 16-byte part, in the order of the members.
template <VolumeTerms N>
struct alignas(16) RowRecord {
    static constexpr int width = N.stream_width();
    // the last entry is the maxwellian two planes ahead
    double taps[volume_taps], coeff[volume_coeffs], stream[2][width], peer[closure_rows];
    [[no_unique_address]] std::conditional_t<N.collisions, CollisionRecord<N>, Empty> collision;
};

// Velocity factors of one plane. The skin factor is kept for the next two planes as well,
// whose samples are converted before they are used.
struct alignas(16) StepRecord {
    static constexpr int size = 7, skin_slot = 4;
    double envelope, weight, speed, current, skin, next, ahead;
};

struct alignas(16) ModeRecord {
    double kx, ky, hyper, active;
};

struct HaloSkin {
    Z field[strip_modes];
    double maxwell[2][2];
};

// Shared memory of one block. Every value has a fixed offset from its row, so the sweep
// addresses it with immediates. Schedules with spare registers keep the moments there.
template <VolumeTerms N, int Stage, bool Spare>
struct alignas(16) RowState {
    static constexpr int ring = 0, held = stencil::Velocity5::size;
    static constexpr int sums = held + HeldFields<N>::size;
    static constexpr int moments = sums + measurement_slots(Stage, N.has_apar);
    static constexpr int cells = moments + (Spare ? 0 : N.moments());
    Z cell[cells][strip_modes];
    RowRecord<N> record[2];
    // weight of the open trace at this row, and the block row that carries its folded weight
    alignas(16) double trace;
    int fold;
};

template <VolumeTerms N>
struct alignas(16) HaloState {
    // An open end has no halo. Row r then carries rank r of its face response, and the
    // stencil weights of these rows are zero.
    Z plane[2][strip_modes];
    double basis[strip_modes];
    [[no_unique_address]] std::conditional_t<N.has_apar, HaloSkin, Empty> skin;
};

// inputs shared by all rows, and the velocity factors of this and the next step
struct alignas(16) BlockState {
    double scalars[4];
    ModeRecord mode[strip_modes];
    StepRecord step[2];
};

// spatial rows, linked or internal halo rows and optional upwind correction planes
template <VolumeTerms N, int Stage = 0, bool Spare = false> struct VolumeTile {
    using Stream = std::conditional_t<N.upwind(), stencil::Stream7, stencil::Stream5>;
    using Correction = stencil::Correct4;
    static constexpr int modes = strip_modes, halo_rows = closure_rows;
    static constexpr int min_rows = 2 * halo_rows, min_extent = min_cells;

    static_assert(Stage == 0 || (N.rk && (Stage == 1 || Stage == 3 || Stage == 4)));
    static constexpr int stage = Stage;
    static constexpr bool spare = Spare;
    static constexpr int forms = measurement_forms(Stage);
    static constexpr int pairs = (forms + 1) / 2;
    static constexpr int extra = measurement_slots(Stage, N.has_apar);
    using Row = RowState<N, Stage, Spare>;
    using Halo = HaloState<N>;
    // blocks that read each other's magnetic moments run together to share them in L2
    static constexpr bool grouped = N.upwind() || N.collisions;
    int tile;

    __host__ __device__ static constexpr int correction_rows(int tile) {
        return tile + (Correction::upper - Correction::lower);
    }
    __host__ __device__ constexpr size_t corrections_begin() const {
        return tile * sizeof(Row) + 2 * halo_rows * sizeof(Halo) + sizeof(BlockState);
    }
    __host__ __device__ constexpr size_t bytes() const {
        int buffers = N.upwind() ? 2 : 0;
        return corrections_begin() + buffers * correction_rows(tile) * modes * sizeof(Z);
    }

    static dim3 grid(int na, int nm, int nk, int strips) {
        int nk_blocks = mode_groups(nk);
        return grouped ? dim3(nk_blocks * nm, strips, na) : dim3(nk_blocks, strips, na * nm);
    }
};

template <VolumeTerms N>
struct VolumeFamily {
    static constexpr int warp_unit = stencil::SmResources::allocation / stencil::SmResources::warp;
    // the collision rates of the next two planes
    static constexpr int columns = N.collisions ? 2 * int(sizeof(Z) / sizeof(int)) : 0;
    static constexpr int registers = 72;
    using Compact = stencil::Schedule<VolumeTile<N>, registers + columns, 3>;
    using Wide = stencil::Schedule<VolumeTile<N, 0, true>, registers + columns + 3 * warp_unit, 2>;
    template <int Stage>
    using Measured = stencil::CompiledSchedule<VolumeTile<N, Stage, true>>;
    // shared memory carries this many moments before their traffic outweighs a third block
    static constexpr int stored_moments = 3;
    using Plans = stencil::TileFamily<Compact, Wide,
        N.moments() <= stored_moments ? stencil::TileLayout::compact : stencil::TileLayout::wide>;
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

    // measured sweeps keep two blocks of six warps resident
    static constexpr int measured_registers = stencil::SmResources::reg_cap(6 * stencil::SmResources::warp, 2);
};

} // namespace sbp
