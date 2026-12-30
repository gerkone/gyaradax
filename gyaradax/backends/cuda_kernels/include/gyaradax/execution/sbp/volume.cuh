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
auto dispatch_volume(VolumeTerms terms, Run run) {
    return stencil::specialize([&]<bool Apar, bool RK, bool Coll, bool Conserve, bool Measured>() {
        constexpr bool conserving = Coll && Conserve, measuring = RK && Measured;
        if (terms.mode_taps)
            return run.template operator()<VolumeTerms{0, Apar, RK, Coll, conserving, measuring, false, true, true}>();
        if (terms.projected && !terms.native)
            return run.template operator()<VolumeTerms{0, Apar, RK, Coll, conserving, measuring, false, true}>();
        if (terms.projected)
            return run.template operator()<VolumeTerms{0, Apar, RK, Coll, conserving, measuring, true, true}>();
        if (terms.native)
            return run.template operator()<VolumeTerms{0, Apar, RK, Coll, conserving, measuring, true}>();
        if (terms.upwind_rank == 2)
            return run.template operator()<VolumeTerms{2, Apar, RK, Coll, conserving, measuring}>();
        if (terms.upwind_rank == 1)
            return run.template operator()<VolumeTerms{1, Apar, RK, Coll, conserving, measuring}>();
        return run.template operator()<VolumeTerms{0, Apar, RK, Coll, conserving, measuring}>();
    }, terms.has_apar, terms.rk, terms.collisions, terms.conserve, terms.measured);
}

// level and mass sums of the slope, cross, curvature, increment and state forms
inline constexpr int measured_pairs = 5, measured_forms = 2 * measured_pairs;

// quadratic forms, then the velocity moments of the measured change
constexpr int measurement_slots(VolumeTerms terms) {
    return terms.measured ? measured_pairs + 1 + terms.has_apar : 0;
}

__host__ __device__ constexpr int mode_groups(int nk) {
    return stencil::divide_up(nk, strip_modes);
}

// Reduced fields of one lane, constant along the velocity sweep.
template <VolumeTerms N>
struct HeldFields {
    static constexpr int stream = 0, psi = 1, adjoint = 2, skin = 2 + N.sbp();
    static constexpr int projected = skin + N.has_apar;
    // damping of the field sources, even and odd in the velocity
    static constexpr int damped = projected + N.curvature();
    // the next plane of both magnetic moment neighbours, their fields and the conserved rates,
    // then the gyroaveraged fields of the measured slope
    static constexpr int neighbours = damped + 2 * N.source_projection()
        + N.energy_projection() * (1 + 2 * N.has_apar);
    static constexpr int neighbour_skins = neighbours + 2 * N.collisions;
    static constexpr int conserved = neighbour_skins + 2 * (N.collisions && N.has_apar);
    static constexpr int slope = conserved + 2 * N.conserve;
    static constexpr int size = slope + N.measured * (1 + N.has_apar);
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

template <bool Enabled>
struct PeerRecord {
    double peer[closure_rows];
};
template <> struct PeerRecord<false> {};

struct MeasureRecord {
    double mass, level;
};

// Table entries of one spatial row and velocity, shared by its Fourier lanes. Each lane copies
// one 16-byte part, in the order of the members.
template <VolumeTerms N>
struct alignas(16) RowRecord {
    static constexpr int width = N.stream_width();
    // the last entry is the maxwellian two planes ahead
    double taps[volume_taps], coeff[volume_coeffs], stream[2][width];
    [[no_unique_address]] PeerRecord<N.sbp()> face;
    [[no_unique_address]] std::conditional_t<N.collisions, CollisionRecord<N>, Empty> collision;
    [[no_unique_address]] OptionalField<N.measured, MeasureRecord> measure;
};

// Velocity factors of one plane. The skin factor is kept for the next two planes as well,
// whose samples are converted before they are used.
struct alignas(16) StepRecord {
    static constexpr int size = 8, skin_slot = 4, damp_slot = 7;
    double envelope, weight, speed, current, skin, next, ahead, damp;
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
template <VolumeTerms N, bool Spare>
struct alignas(16) RowState {
    static constexpr int ring = 0, held = stencil::Velocity5::size;
    static constexpr int sums = held + HeldFields<N>::size;
    static constexpr int moments = sums + measurement_slots(N);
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
template <VolumeTerms N, bool Spare = false> struct VolumeTile {
    using Stream = std::conditional_t<N.upwind(), stencil::Stream7, stencil::Stream5>;
    using Correction = stencil::Correct4;
    static constexpr int modes = strip_modes, halo_rows = N.native ? Stream::upper : closure_rows;
    static constexpr int min_rows = 2 * halo_rows, min_extent = min_rows;

    static constexpr bool spare = Spare;
    using Row = RowState<N, Spare>;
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
    using Wide = stencil::Schedule<VolumeTile<N, true>, registers + columns + 3 * warp_unit, 2>;
    // shared memory carries this many sums before their traffic outweighs a third block
    static constexpr int stored_sums = 3;
    using Plans = stencil::TileFamily<Compact, Wide,
        N.moments() + measurement_slots(N) <= stored_sums ? stencil::TileLayout::compact
                                                          : stencil::TileLayout::wide>;
};

#ifdef __CUDA_ARCH__
inline constexpr int target_sm = __CUDA_ARCH__ / 10;
#else
inline constexpr int target_sm = 0;
#endif

template <VolumeTerms N, class Schedule>
struct VolumePolicy {
    static constexpr int launch_blocks(int sm) {
        if constexpr (N.mode_taps) return N.collisions ? 1 : Schedule::blocks - 1;
        return Schedule::blocks - int(sm == 103 && N.collisions);
    }
};

} // namespace sbp
