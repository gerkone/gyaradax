#pragma once

#include <gyaradax/ops/complex.cuh>
#include <gyaradax/ops/distribution.cuh>
#include <gyaradax/ops/velocity.cuh>
#include <gyaradax/types/sbp.cuh>

namespace sbp {
using stencil::diff;
using stencil::axpy;

struct VolumeNumerics {
    int closure;
    int upwind_rank;
    bool has_apar;

    consteval bool upwind() const { return upwind_rank != 0; }
    consteval int stream_width() const { return upwind() ? 10 : 8; }
};

enum class VolumeWork { rhs, rk };

struct Upwind {
    const double *__restrict__ basis;
    const Z *__restrict__ left;
    const Z *__restrict__ next;
};

struct Curvature {
    const Z *__restrict__ projected;
    const double *__restrict__ speed;
    Z *__restrict__ speed_q;
};

template <VolumeNumerics N, VolumeWork Work> struct Volume {
    static constexpr bool rk = Work == VolumeWork::rk;
    [[no_unique_address]] OptionalField<N.upwind(), Upwind> up;
    [[no_unique_address]] OptionalField<!N.upwind(), Curvature> cur;
    const Z *__restrict__ g;
    const Z *__restrict__ psi;
    const Z *__restrict__ field;
    const Z *__restrict__ adjoint;
    const Z *__restrict__ face;
    const Z *__restrict__ coll;
    [[no_unique_address]] OptionalField<rk, const Z *__restrict__> prev;
    [[no_unique_address]] OptionalField<rk, const Z *, 1> acc;
    [[no_unique_address]] OptionalField<rk, const Z *, 2> extra;
    const Z *__restrict__ origin;
    [[no_unique_address]] OptionalField<rk, const float2 *__restrict__> spectrum;
    [[no_unique_address]] OptionalField<rk, double> plane_scale;
    [[no_unique_address]] OptionalField<N.has_apar, const Z *__restrict__> apar;
    [[no_unique_address]] OptionalField<N.has_apar, const double *__restrict__> bessel;
    [[no_unique_address]] OptionalField<N.has_apar, const double *__restrict__, 1> vfac;
    [[no_unique_address]] OptionalField<N.has_apar && rk, const double *__restrict__, 2> ampere_v;
    [[no_unique_address]] OptionalField<N.has_apar && rk, const double *__restrict__, 3> ampere_gyro;
    [[no_unique_address]] OptionalField<N.has_apar, bool> mixed;
    const double *__restrict__ coeff;
    const double *__restrict__ taps;
    const double *__restrict__ stream;
    const double *__restrict__ envelope;
    const double *__restrict__ trace;
    [[no_unique_address]] OptionalField<rk, const double *__restrict__> weight;
    const double *__restrict__ kx;
    const double *__restrict__ ky;
    const double *__restrict__ hyper;
    const double *__restrict__ scalars;
    const double *__restrict__ peer;
    const double *__restrict__ basis;
    const int *__restrict__ links;
    const int *__restrict__ active;
    const int *__restrict__ wide;
    const int *__restrict__ slots;
    Z *out;
    [[no_unique_address]] OptionalField<rk, Z *> stage;
    [[no_unique_address]] OptionalField<rk, Z *__restrict__, 1> q;
    [[no_unique_address]] OptionalField<rk, Z *__restrict__, 2> t;
    [[no_unique_address]] OptionalField<N.has_apar && rk, Z *__restrict__, 3> current;
    int nv, nm, ns, nk, count, nf, face_rank, na, reduced;

    __host__ __device__ int current_slot() const {
        if constexpr (N.upwind())
            return 2;
        else
            return 2 + (cur.value.speed_q != nullptr);
    }

    // Derive storage from the bound outputs. Making the RK count static
    // increases register spills in the upwind sweep.
    __host__ __device__ int moment_count() const {
        if constexpr (Work == VolumeWork::rhs)
            return 0;
        else
            return q.value ? current_slot() + N.has_apar : 0;
    }
};

__device__ __forceinline__ double2 load2(const double *ptr) {
    return __ldg(reinterpret_cast<const double2 *>(ptr));
}

__device__ inline Z iaxpy(Z a, double c, Z b) { return {a.x - c * b.y, a.y + c * b.x}; }

template <VolumeNumerics N, VolumeWork Work>
__device__ __forceinline__ Z physical(const Volume<N, Work> &p, size_t i, int av, int c,
                                      int u, int j) {
    auto g = stencil::load_physical(p.g, stencil::phase_index<size_t>{i});
    if constexpr (N.has_apar) {
        if (p.mixed.value) {
            double skin = (__ldg(p.vfac.value + av) * __ldg(p.coeff + 6 * c)) *
                          __ldg(&stencil::gyro_view<const double>{p.bessel.value}[stencil::gyro_index{u}]);
            return stencil::reconstruct(
                       stencil::Mixed{g.data}, skin,
                       __ldg(&stencil::field_view<const Z>{p.apar.value}[stencil::field_index{j}]))
                .data;
        }
    }
    return g.data;
}

template <VolumeNumerics N, VolumeWork Work>
__device__ Z correction(const Volume<N, Work> &p, int amu, int av, int pos, int next) {
    constexpr int upwind_rank = N.upwind_rank;
    int stride = p.ns * p.nk;
    auto &up = p.up.value;
    Z value{};
#pragma unroll
    for (int r = 0; r < upwind_rank; ++r) {
        size_t b = size_t(amu * upwind_rank + r) * stride;
        size_t i = size_t(av * upwind_rank + r) * stride + pos;
        value = axpy(value, __ldg(up.basis + b + pos), __ldg(up.left + i));
        value = axpy(value, __ldg(up.basis + b + next), __ldg(up.next + i));
    }
    return value;
}

// The packed spatial table holds pairs of coefficients. Keep the wide closure
// weight for the exceptional row, which can be outside the interior stencil.
struct FoldedStream {
    Z value;
    double wide;
};

template <stencil::WindowFor<stencil::Stream5> Window>
__device__ __forceinline__ FoldedStream folded_stream(const double *sp, Window field) {
    Z f = field.template get<0>();
    double2 sp01 = load2(sp + 0);
    Z orbit = axpy({}, sp01.x, f);
    orbit = axpy(orbit, sp01.y, diff(field.template get<-2>(), f));
    double2 sp23 = load2(sp + 2);
    orbit = axpy(orbit, sp23.x, diff(field.template get<-1>(), f));
    orbit = axpy(orbit, sp23.y, diff(field.template get<1>(), f));
    double2 sp45 = load2(sp + 4);
    orbit = axpy(orbit, sp45.x, diff(field.template get<2>(), f));
    return {orbit, sp45.y};
}

template <stencil::WindowFor<stencil::Stream7> Field,
          stencil::WindowFor<stencil::Correct4> Flux>
__device__ __forceinline__ Z upwind_stream(Z orbit, double2 sp89, Field field, Flux corr,
                                           const double *scalars, const double *coeff, int c) {
    orbit = axpy(orbit, sp89.x, field.template get<-3>());
    orbit = axpy(orbit, sp89.y, field.template get<3>());
    Z flux = axpy(diff(corr.template get<-2>(), corr.template get<1>()), 3,
                  diff(corr.template get<0>(), corr.template get<-1>()));
    return axpy(orbit, -__ldg(scalars) * __ldg(coeff + 6 * c + 1), flux);
}

struct FaceCell {
    int link, side, mode, distance, species_mu, species_v, coeff_row, rows;
};

template <VolumeNumerics N, VolumeWork Work, class Peer>
__device__ __forceinline__ Z face_lift(const Volume<N, Work> &p, Z orbit, FaceCell cell,
                                        const double *coeff, Peer peer) {
    auto [link, side, k, dist, amu, av, c, nrows] = cell;
    if (dist < N.closure) [[unlikely]] {
        if (link >= 0) {
#pragma unroll
            for (int d = 0; d < N.closure; ++d) {
                int h = side ? nrows + d : -1 - d;
                orbit = axpy(orbit, __ldg(p.peer + size_t(c) * N.closure + d), peer(h));
            }
        } else {
            int slot = __ldg(p.slots + side * p.nk + k);
            if (slot >= 0) {
                Z correction{};
                for (int r = 0; r < p.face_rank; ++r) {
                    size_t b = (size_t(slot) * p.na * p.nm + amu) * p.face_rank + r;
                    correction = axpy(correction, __ldg(p.basis + b),
                                      __ldg(p.face + size_t(av * p.face_rank + r) * p.nf + slot));
                }
                orbit = axpy(orbit, -__ldg(p.trace + dist) * __ldg(coeff + 1), correction);
            }
        }
    }
    return orbit;
}

struct VolumeCell {
    int coeff_row, species_v, mode;
    size_t phase;
    int field;
    size_t gyro;
};

template <VolumeNumerics N, VolumeWork Work>
__device__ __forceinline__ Z volume_rhs(const Volume<N, Work> &p, VolumeCell cell,
                                        Z f, Z orbit, Z local, double psi_weight,
                                        Z psi, const double *coeff) {
    auto [c, av, k, i, j, u] = cell;
    Z parallel = axpy(axpy(orbit, 1, local), psi_weight, psi);
    double2 cf01 = load2(coeff + 0);
    double2 cf23 = load2(coeff + 2);
    parallel = axpy(parallel, -0.5 * cf23.x, __ldg(p.adjoint + u));
    if constexpr (!N.upwind())
        parallel = axpy(parallel, -__ldg(p.scalars) * cf01.x, __ldg(p.cur.value.projected + u));

    double2 cf45 = load2(coeff + 4);
    double ky_k = __ldg(p.ky + k);
    double drift = cf45.x * __ldg(p.kx + k) + cf45.y * ky_k;
    double drive = cf23.y * ky_k;
    Z y = iaxpy({}, -drift, f);
    y = iaxpy(y, __fma_rn(-drift, cf01.x, drive), psi);
    if constexpr (N.has_apar) {
        double chi = __ldg(p.vfac.value + av) *
                     __ldg(&stencil::gyro_view<const double>{p.bessel.value}[stencil::gyro_index{int(u)}]);
        y = iaxpy(y, drive * chi,
                  __ldg(&stencil::field_view<const Z>{p.apar.value}[stencil::field_index{j}]));
    }
    y = axpy(y, __ldg(p.hyper + k), f);
    if (p.coll) y = axpy(y, 1, p.coll[i]);
    if (__ldg(p.active + k)) [[likely]]
        y = axpy(y, 1, parallel);
    else
        y = p.origin ? __ldg(p.origin + c) : Z{};
    return y;
}

template <VolumeNumerics N>
__device__ __forceinline__ Z advance(const Volume<N, VolumeWork::rk> &p, size_t i, Z f, Z y) {
    Z g0 = p.prev.value ? p.prev.value[i] : Z{};
    Z sum{};
    if (p.out) {
        Z a;
        if (p.acc.value) {
            a = p.acc.value[i];
        } else {
            // reconstruct g0 + dt*k1/6 from the mixed half-step
            Z mixed = f;
            if constexpr (N.has_apar) {
                if (p.mixed.value) mixed = p.g[i];
            }
            a = axpy(g0, 1.0 / 3.0, diff(mixed, g0));
        }
        sum = stencil::axpy(a, __ldg(p.scalars + 1), y);
        p.out[i] = sum;
    }
    Z next = sum;
    if (p.stage.value) {
        next = stencil::axpy(g0, __ldg(p.scalars + 2), y);
        p.stage.value[i] = next;
    }
    return next;
}

} // namespace sbp
