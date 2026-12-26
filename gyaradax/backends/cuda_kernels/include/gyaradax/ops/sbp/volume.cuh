#pragma once

#include <gyaradax/ops/drive.cuh>
#include <gyaradax/ops/collision.cuh>
#include <gyaradax/types/physics.cuh>
#include <gyaradax/ops/sbp/em.cuh>
#include <gyaradax/ops/velocity.cuh>
#include <gyaradax/types/sbp.cuh>
#include <gyaradax/execution/sbp/volume.cuh>

namespace sbp {
using stencil::diff;
using stencil::axpy;

using stencil::VolumeTerms;
using stencil::view;
using stencil::coeff_index;
using stencil::gyro_view;
using stencil::mode_index;
using stencil::velocity_index;

// one rank of a magnetic moment or velocity group at a field position
struct upwind_basis_index { size_t offset; };
struct upwind_flux_index { size_t offset; };
// one rank of a magnetic moment or velocity group at an open face slot
struct face_basis_index { size_t offset; };
struct face_response_index { size_t offset; };
// velocity sign and gyro position of the streaming field
struct signed_gyro_index { size_t offset; };
// link class and cell of the packed streaming table
struct stream_row_index { int offset; };
// distance of a row from its open end
struct boundary_index { int offset; };
struct scalar_index { int offset; };
// species and field position
struct species_field_index { int offset; };
inline constexpr scalar_index volume_damping{0}, accumulate_step{1}, stage_step{2};

struct Upwind {
    view<const double, upwind_basis_index> basis;
    view<const Z, upwind_flux_index> left, next;
};

struct Curvature {
    gyro_view<const Z> projected;
    view<const double, velocity_index> speed;
    Z *__restrict__ speed_q;
};

struct Measurement {
    view<const double, coeff_index, 2> weights;
    view<const double, mode_index> parseval;
    gyro_view<const Z> psi;
    stencil::field_view<const Z> apar;
    double *partials;
    stencil::gyro_view<Z> density, current;
};

// momentum and energy of the self-collisions, summed over mu and equal labels
struct Conservation {
    // weights of f in the two moments, then their factors in the correction
    view<const double, coeff_index, 4> table;
    view<const Z, species_field_index> momentum, energy;
    Z *__restrict__ next_momentum, *__restrict__ next_energy;

    __device__ __forceinline__ Z restore(coeff_index c, species_field_index i, Z y) const {
        double2 factor = table.template read_pair<2>(c);
        y = axpy(y, -factor.x, momentum.read(i));
        return axpy(y, -factor.y, energy.read(i));
    }
};

template <VolumeTerms N> struct Volume {
    static constexpr bool rk = N.rk;
    [[no_unique_address]] OptionalField<N.upwind(), Upwind> up;
    [[no_unique_address]] OptionalField<!N.upwind(), Curvature> cur;
    const Z *__restrict__ g;
    gyro_view<const Z> psi, adjoint;
    view<const Z, signed_gyro_index> field;
    view<const Z, face_response_index> face;
    const std::conditional_t<N.collisions, double, Z> *__restrict__ coll;
    [[no_unique_address]] OptionalField<rk, const Z *__restrict__> prev;
    [[no_unique_address]] OptionalField<rk, const Z *, 1> acc;
    [[no_unique_address]] OptionalField<rk, const Z *, 2> bracket;
    view<const Z, coeff_index> origin;
    [[no_unique_address]] OptionalField<N.has_apar, stencil::field_view<const Z>> apar;
    [[no_unique_address]] OptionalField<N.has_apar, GyroFactor> bessel;
    [[no_unique_address]] OptionalField<N.has_apar, VelocityFactor, 1> vfac;
    [[no_unique_address]] OptionalField<N.has_apar && rk, VelocityFactor, 2> ampere_v;
    [[no_unique_address]] OptionalField<N.has_apar && rk, GyroFactor, 3> ampere_gyro;
    [[no_unique_address]] OptionalField<N.has_apar, bool> mixed;
    view<const double, coeff_index, volume_coeffs> coeff;
    view<const double, coeff_index, volume_taps> taps;
    view<const double, stream_row_index, N.stream_width()> stream;
    VelocityFactor envelope;
    view<const double, boundary_index> trace;
    [[no_unique_address]] OptionalField<rk, view<const double, velocity_index>> weight;
    view<const double, mode_index> kx, ky, hyper;
    view<const double, scalar_index> scalars;
    view<const double, coeff_index, closure_rows> peer;
    view<const double, face_basis_index> basis;
    view<const int, stencil::end_index> links, slots;
    view<const int, mode_index> active;
    view<const int, stencil::position_index> correction_row;
    Z *out;
    [[no_unique_address]] OptionalField<rk, Z *> stage;
    [[no_unique_address]] OptionalField<rk, Z *__restrict__, 1> q;
    [[no_unique_address]] OptionalField<rk, Z *__restrict__, 2> t;
    [[no_unique_address]] OptionalField<N.has_apar && rk, Z *__restrict__, 3> current;
    int nv, nm, ns, nk, count, nf, face_rank, na, reduced;
    // points of one velocity plane, alone and three planes ahead, and its cells
    size_t plane, ahead;
    int plane_cells;
    [[no_unique_address]] OptionalField<rk, Measurement> measure;
    [[no_unique_address]] OptionalField<N.conserve, Conservation> conserve;

    // charge, adjoint, speed-weighted charge, current, then the conserved pair
    static constexpr int current_slot = 2 + !N.upwind(), conserved_slot = current_slot + N.has_apar;
};

__device__ inline Z iaxpy(Z a, double c, Z b) { return {a.x - c * b.y, a.y + c * b.x}; }

template <VolumeTerms N>
__device__ __forceinline__ Z physical(const Volume<N> &p, Z g, EmPoint point) {
    if constexpr (N.has_apar) {
        if (p.mixed.value)
            return from_mixed(p, stencil::Mixed{g}, p.coeff, point,
                              p.vfac.value).data;
    }
    return g;
}

template <VolumeTerms N>
__device__ Z correction(const Volume<N> &p, int amu, int av, int pos, int next) {
    constexpr int upwind_rank = N.upwind_rank;
    int stride = p.ns * p.nk;
    auto &up = p.up.value;
    Z value{};
#pragma unroll
    for (int r = 0; r < upwind_rank; ++r) {
        size_t b = size_t(amu * upwind_rank + r) * stride;
        size_t i = size_t(av * upwind_rank + r) * stride + pos;
        value = axpy(value, up.basis.read({b + pos}), up.left.read({i}));
        value = axpy(value, up.basis.read({b + next}), up.next.read({i}));
    }
    return value;
}

// weight for the exceptional row, which can be outside the interior stencil.
struct FoldedStream {
    Z value;
    double correction_weight;
};

template <stencil::WindowFor<stencil::Stream5> Window>
__device__ __forceinline__ FoldedStream folded_stream(const double* sp, Window field, Z orbit) {
    Z f = field.template get<0>();
    double2 sp01{sp[0], sp[1]};
    orbit = axpy(orbit, sp01.x, f);
    orbit = axpy(orbit, sp01.y, diff(field.template get<-2>(), f));
    double2 sp23{sp[2], sp[3]};
    orbit = axpy(orbit, sp23.x, diff(field.template get<-1>(), f));
    orbit = axpy(orbit, sp23.y, diff(field.template get<1>(), f));
    double2 sp45{sp[4], sp[5]};
    orbit = axpy(orbit, sp45.x, diff(field.template get<2>(), f));
    return {orbit, sp45.y};
}

template <stencil::WindowFor<stencil::Stream7> Field,
          stencil::WindowFor<stencil::Correct4> Flux>
__device__ __forceinline__ Z upwind_stream(Z orbit, double2 sp89, double damping, Field field,
                                           Flux corr) {
    orbit = axpy(orbit, sp89.x, field.template get<-3>());
    orbit = axpy(orbit, sp89.y, field.template get<3>());
    Z flux = axpy(diff(corr.template get<-2>(), corr.template get<1>()), 3,
                  diff(corr.template get<0>(), corr.template get<-1>()));
    return axpy(orbit, -damping, flux);
}

struct FaceCell {
    int link, slot, distance, side, species_mu, species_v, rows;
};

// Halo reads a linked row or a rank of the open face, and Basis the weight of that rank.
template <VolumeTerms N, class Halo, class Basis>
__device__ __forceinline__ Z face_lift(const Volume<N> &p, Z orbit, FaceCell cell, const double *peer,
                                       double scale, Halo halo, Basis basis) {
    auto [link, slot, dist, side, amu, av, nrows] = cell;
    auto outside = [=](int d) { return side ? nrows + d : -1 - d; };
    if (dist < closure_rows) [[unlikely]] {
        if (link >= 0) {
#pragma unroll
            for (int d = 0; d < closure_rows; ++d) orbit = axpy(orbit, peer[d], halo(outside(d)));
        } else if (slot >= 0) {
            Z correction{};
#pragma unroll 1
            for (int r = 0; r < min(p.face_rank, closure_rows); ++r)
                correction = axpy(correction, basis(outside(r)), halo(outside(r)));
#pragma unroll 1
            for (int r = closure_rows; r < p.face_rank; ++r) {
                size_t b = (size_t(slot) * p.na * p.nm + amu) * p.face_rank + r;
                correction = axpy(correction, p.basis.read({b}),
                                  p.face.read({size_t(av * p.face_rank + r) * p.nf + slot}));
            }
            orbit = axpy(orbit, -scale, correction);
        }
    }
    return orbit;
}

struct VolumeCell {
    EmPoint point;
    mode_index mode;
    stencil::phase_index<> phase;
};

template <VolumeTerms N>
struct LaneInputs {
    const double *coeff, *scalars;
    const ModeRecord &mode;
    const StepRecord &step;
    const Z (*held)[strip_modes];
    int lane;

    __device__ __forceinline__ Z field(int h) const { return held[h][lane]; }
};

template <VolumeTerms N>
__device__ __forceinline__ Z volume_rhs(const Volume<N> &p, VolumeCell cell, stencil::Physical f,
                                        Z orbit, double psi_weight, const LaneInputs<N> &in,
                                        Z collision) {
    using Field = HeldFields<N>;
    const double *cf = in.coeff;
    Z psi = in.field(Field::psi);
    Z parallel = axpy(orbit, psi_weight, psi);
    parallel = axpy(parallel, -0.5 * cf[2], in.field(Field::adjoint));
    if constexpr (!N.upwind())
        parallel = axpy(parallel, -in.scalars[volume_damping.offset] * cf[0], in.field(Field::projected));

    double kx = in.mode.kx, ky = in.mode.ky;
    auto drift = stencil::Drift::at(cf[4], cf[5], kx, ky);
    double drive = cf[3] * ky;
    Z y = iaxpy({}, -drift.frequency, f.data);
    y = iaxpy(y, __fma_rn(-drift.frequency, cf[0], drive), psi);
    if constexpr (N.has_apar) y = iaxpy(y, drive * in.step.skin, in.field(Field::skin));
    y = axpy(y, in.mode.hyper, f.data);
    if constexpr (N.collisions) y = axpy(y, 1, collision);
    else if (p.coll) y = axpy(y, 1, p.coll[cell.phase.offset]);
    if (in.mode.active != 0) [[likely]]
        y = axpy(y, 1, parallel);
    else
        y = p.origin.data ? p.origin.read(cell.point) : Z{};
    return y;
}

__device__ inline double dot(Z x, Z y) { return x.x * y.x + x.y * y.y; }

template <VolumeTerms N>
__device__ inline Z potential(const Volume<N> &p, EmPoint point, gyro_view<const Z> psi,
                              stencil::field_view<const Z> apar) {
    Z chi = psi.read(point);
    if constexpr (N.has_apar) {
        auto factor = stencil::factored_view{p.vfac.value, p.bessel.value};
        chi = axpy(chi, factor[point], apar.read(point));
    }
    return chi;
}

template <class Tile, VolumeTerms N, class Slot>
__device__ inline void measure(const Volume<N> &p, VolumeCell cell, Slot slot,
                               Z g, Z initial, Z sum, Z next) {
    auto [point, mode, phase] = cell;
    auto &m = p.measure.value;
    auto weights = m.weights.template read_pair<0>(point);
    double factor = m.parseval.read(mode);
    double mass = weights.x * factor, level = weights.y * factor;
    if constexpr (Tile::stage == 1) {
        double norm = dot(initial, initial);
        slot(0) = axpy(slot(0), norm, {level, mass});
        stencil::field_view<const Z> apar{};
        if constexpr (N.has_apar) apar = p.apar.value;
        Z chi = potential(p, point, p.psi, apar);
        double drive = p.coeff.read(point, 3) * p.ky.read(mode);
        slot(1).x += mass * drive * (initial.y * chi.x - initial.x * chi.y);
    } else {
        double maxwell = p.coeff.read(point);
        Z delta;
        if constexpr (Tile::stage == 3) {
            Z inc = diff(next, initial);
            Z d1 = axpy(diff(g, sum), 1.0 / 3.0, inc);
            delta = axpy(inc, -2, diff(g, initial));
            slot(3) = axpy(slot(3), dot(inc, inc), {level, mass});
            slot(2) = axpy(slot(2), dot(delta, delta), {level, mass});
            Z chi = potential(p, point, m.psi, m.apar);
            Z h = axpy(d1, maxwell, chi);
            slot(0) = axpy(slot(0), 1, {level * dot(h, h), mass * dot(d1, h)});
            slot(1) = axpy(slot(1), dot(h, delta), {level, mass});
        } else {
            delta = diff(next, g);
            slot(0).x += mass * dot(delta, delta);
        }
        constexpr int h = Tile::pairs;
        slot(h) = axpy(slot(h), mass * maxwell, delta);
        if constexpr (N.has_apar)
            slot(h + 1) = axpy(slot(h + 1), mass * maxwell * p.vfac.value.read(point), delta);
    }
}

// Phase-space inputs of the RK update, read together so they share one wait.
struct RkInputs {
    Z bracket, base, sum;

    template <VolumeTerms N>
    __device__ __forceinline__ static RkInputs read(const Volume<N> &p, size_t i) {
        auto load = [=](const Z *x) { return x ? x[i] : Z{}; };
        // the first accumulation rebuilds its sum from the mixed half-step
        const Z *sum = p.acc.value;
        if constexpr (N.has_apar) {
            if (!sum && p.out && p.mixed.value) sum = p.g;
        }
        return {load(p.bracket.value), load(p.prev.value), load(sum)};
    }
};

template <class Tile, VolumeTerms N, class Slot> requires (N.rk)
__device__ __forceinline__ Z advance(const Volume<N> &p, VolumeCell cell, Z f, Z y,
                                     const RkInputs &in, const double *scalars, Slot slot) {
    size_t i = cell.phase.offset;
    constexpr int stage = Tile::stage;
    Z g0{};
    if constexpr (stage == 1 && !N.has_apar) g0 = f;
    else if constexpr (stage == 1 || stage == 3) g0 = in.base;
    else if constexpr (stage == 0) g0 = in.base;
    Z sum{};
    if (stage == 3 || stage == 4 || (stage == 0 && p.out)) {
        Z a;
        if (stage || p.acc.value) {
            a = in.sum;
        } else {
            // reconstruct g0 + dt*k1/6 from the mixed half-step
            Z mixed = f;
            if constexpr (N.has_apar) {
                if (p.mixed.value) mixed = in.sum;
            }
            a = axpy(g0, 1.0 / 3.0, diff(mixed, g0));
        }
        sum = stencil::axpy(a, scalars[accumulate_step.offset], y);
        p.out[i] = sum;
    }
    Z next = sum;
    if (stage == 1 || stage == 3 || (stage == 0 && p.stage.value)) {
        next = stencil::axpy(g0, scalars[stage_step.offset], y);
        p.stage.value[i] = next;
    }
    if constexpr (stage != 0) {
        Z g = f;
        if constexpr (N.has_apar && stage != 1) g = p.g[i];
        measure<Tile>(p, cell, slot, g, g0, sum, next);
    }
    return next;
}

} // namespace sbp
