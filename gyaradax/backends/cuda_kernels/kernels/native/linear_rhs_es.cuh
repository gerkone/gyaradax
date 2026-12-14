#pragma once

#include <gyaradax/execution/native/shard_halo.cuh>
#include <gyaradax/execution/native/sweep.cuh>
#include <gyaradax/ops/native/arithmetic.cuh>
#include <gyaradax/ops/native/rk_extra.cuh>
#include <gyaradax/ops/native/tables.cuh>
#include <gyaradax/ops/complex.cuh>
#include <gyaradax/ops/velocity.cuh>

namespace electrostatic {
using stencil::Velocity5;
using stencil::first_tap;
using stencil::end_tap;
using stencil::parallel_width;
using stencil::collision_width;
using stencil::collision_shift;

template <class Scalar>
struct Args {
    const double2* df;        // (nsp, nv, nmu, ns, nkx, nky)
    const double2* phi;       // (ns, nkx, nky)
    const Scalar* bessel;     // (nsp, nmu, ns, nkx, nky)
    const Scalar* s_upar_tab; // (nsp, nv, ns, n_class, 9)
    const Scalar* s_t7_tab;   // (nsp, nv, nmu, ns, n_class, 9)
    const int* par_class;     // (ns, nkx, nky)
    const int2* packed_maps;  // (9, ns, nkx, nky)
    const Scalar* wvp;        // (nsp, nmu, ns, 5)
    const Scalar* drift_x;    // (nsp, nv, nmu, ns)
    const Scalar* drift_y;    // (nsp, nv, nmu, ns)
    const Scalar* drive_a;    // (nsp, nv, nmu, ns, nky)
    const Scalar* drive_b;    // (nsp, nv, nmu, ns)
    const Scalar* hyper;      // (nkx, nky)
    const Scalar* kx_vals;    // (nkx,)
    const Scalar* ky_vals;    // (nky,)
    const Scalar* coll;       // (nsp, 9, nv, nmu, ns) collision stencil, when fused
    double2* rhs_out;
    // rk mode (acc_out set): acc_out = acc_in + coef[0] k, stage_out = prev + coef[1] k, k = rhs + extra
    const double2* prev;
    const double2* acc_in;
    RkExtra extra;
    const double* coef;
    double2* acc_out;
    double2* stage_out;
    // sharded (vpar, mu) blocks: neighbour planes past the block edges, else null
    const double2* vp_halo;
    const double2* mu_halo;
    SweepGrid grid;
};

enum class Collisions { separate, fused };
enum class Plane { absent, prefetched };

template <class Arithmetic, Collisions CollisionMode, Plane PlaneMode>
struct Work {
    using Math = Arithmetic;
    static constexpr bool collisions = CollisionMode == Collisions::fused;
    static constexpr bool plane = PlaneMode == Plane::prefetched;
};

constexpr int off_kx = 1 << 30;

// One block per (species, mu, kx, vpar chunk, ky tile), marching along vpar.
template <class Op, class Schedule>
__global__ __launch_bounds__(SweepGrid::max_threads, 2)
void linear_rhs_es_kernel(const Args<typename Op::Math::Scalar> a) {
    using Math = typename Op::Math;
    using Scalar = typename Math::Scalar;
    using Value = typename Math::Value;
    constexpr int ring_size = Velocity5::size;
    const auto& g = a.grid;
    const int ns = g.ns, nky = g.nky, nv = g.nv, nmu = g.nmu, nkx = g.nkx, kyt = g.ky_tile;

    extern __shared__ double2 storage[];
    Scratch<Value> scratch(reinterpret_cast<Value*>(storage), SweepGrid::threads(ns, kyt));
    auto& ring = scratch.ring;

    const int tid = threadIdx.x;
    const int n_tiles = g.n_tiles;
    const int n_vch = Schedule::chunks(nv);
    const int tile = blockIdx.x % n_tiles;
    const int vch = (blockIdx.x / n_tiles) % n_vch;
    const int mu = (blockIdx.x / (n_tiles * n_vch)) % nmu;
    const int kx = (blockIdx.x / (n_tiles * n_vch * nmu)) % nkx;
    const int sp = blockIdx.x / (n_tiles * n_vch * nmu * nkx);
    const int s = tid / kyt;
    const int ky_local = tid % kyt;
    // padding threads of a partial last tile load a valid ky and never store
    const bool live = tile * kyt + ky_local < nky;
    const int ky = live ? tile * kyt + ky_local : nky - 1;
    const int v0 = vch * Schedule::chunk;
    const int v1 = min(v0 + Schedule::chunk, nv);

    const int nspat = ns * nkx * nky;
    const int spatial = s * (nkx * nky) + kx * nky + ky;
    const int cls = __ldg(&a.par_class[spatial]);
    const int plane = nmu * nspat;
    const int base0 = ((sp * nv) * nmu + mu) * nspat + spatial;
    const Scalar* bessel_mu = a.bessel + (sp * nmu + mu) * nspat;

    // same-kx taps index the shared planes, other-kx taps are flagged global indices
    int tap[end_tap - first_tap];
    #pragma unroll
    for (int i = 0; i < end_tap - first_tap; ++i) {
        const int2 m = __ldg(&a.packed_maps[(first_tap + i) * nspat + spatial]);
        tap[i] = m.x < 0 ? -1
               : (m.y == kx ? m.x * kyt + ky_local : (off_kx | (m.x * (nkx * nky) + m.y * nky + ky)));
    }
    auto gyro_at = [&](int i) {
        const Scalar bes = Math::load(bessel_mu + i);
        return Math::scale(bes, Math::read(a.phi, i));
    };
    const Value my_gyro = gyro_at(spatial);
    scratch.gyro[tid] = my_gyro;
    const Scalar kx_val = Math::load(a.kx_vals + kx);
    const Scalar ky_val = Math::load(a.ky_vals + ky);
    const Scalar hyper_val = Math::load(&a.hyper[kx * nky + ky]);
    const Scalar* w = a.wvp + ((sp * nmu + mu) * ns + s) * ring_size;
    const double c_acc = a.acc_out ? __ldg(&a.coef[0]) : 0.0;
    const double c_stage = a.acc_out ? __ldg(&a.coef[1]) : 0.0;

    auto load_plane = [&](int v, bool inside) {
        ptrdiff_t shift = 0;
        const bool halo = !inside && Schedule::halo &&
            halo_shift(a.df, a.vp_halo, nullptr, sp, v, mu, nv, nmu, nspat, shift);
        return inside || halo ? Math::read(a.df + shift, base0 + v * plane) : Value{};
    };
    #pragma unroll
    for (int d = Velocity5::lower; d < Velocity5::upper; ++d) {
        const int vv = v0 + d;
        ring((vv + ring_size) % ring_size, tid) = load_plane(vv, vv >= 0 && vv < nv);
    }

    #pragma unroll 1
    for (int v = v0; v < v1; ++v) {
        const int field = base0 + v * plane;
        // overlap the plane load with the stencil, including padded lanes
        const float2 nl = Op::plane ? __ldg(a.extra.plane + field) : make_float2(0, 0);
        const int vn = v + Velocity5::upper;
        ring(vn % ring_size, tid) = load_plane(vn, vn < nv);
        __syncthreads();
        const Value* cur = ring.plane(v % ring_size);
        const Value my_df = cur[tid];
        const int row_vms = ((sp * nv + v) * nmu + mu) * ns + s;
        const Scalar* c_upar_row = a.s_upar_tab + (((sp * nv + v) * ns + s) * g.n_class + cls) * parallel_width;
        const Scalar* c_t7_row = a.s_t7_tab + (row_vms * g.n_class + cls) * parallel_width;

        Math rhs{};
        #pragma unroll
        for (int i = 0; i < end_tap - first_tap; ++i) {
            const int src = tap[i];
            if (src >= 0) {
                const Scalar c_upar = Math::load(c_upar_row + first_tap + i);
                const Scalar c_t7 = Math::load(c_t7_row + first_tap + i);
                Value f, gyro;
                if (!(src & off_kx)) {
                    f = cur[src];
                    gyro = scratch.gyro[src];
                } else {
                    const int sidx = src & (off_kx - 1);
                    f = Math::read(a.df, field - spatial + sidx);
                    gyro = gyro_at(sidx);
                }
                rhs.add_parallel(f, c_upar, gyro, c_t7);
            }
        }

        // only the current plane crosses threads, all other reads are lane-local
        const stencil::register_window<Value, Velocity5> fv{{
            ring((v + ring_size - 2) % ring_size, tid),
            ring((v + ring_size - 1) % ring_size, tid),
            my_df,
            ring((v + 1) % ring_size, tid),
            ring((v + 2) % ring_size, tid)
        }};
        stencil::velocity_stencil(rhs, fv, stencil::velocity_weights<Math>{w});
        if constexpr (Op::collisions) {
            // same-mu shifts reuse the ring, the remaining six need global loads
            const int cstride = nv * nmu * ns;
            const Scalar* cs = a.coll + ((sp * collision_width * nv + v) * nmu + mu) * ns + s;
            rhs.add(my_df, Math::load(cs));
            rhs.add(fv.template get<1>(), Math::load(cs + cstride));
            rhs.add(fv.template get<-1>(), Math::load(cs + 2 * cstride));
            #pragma unroll
            for (int k = 3; k < collision_width; ++k) {
                const int2 delta = collision_shift(k);
                const int vv = v + delta.x, mm = mu + delta.y;
                const bool inside = vv >= 0 && vv < nv && mm >= 0 && mm < nmu;
                ptrdiff_t shift = 0;
                if (inside || (Schedule::halo && halo_shift(a.df, a.vp_halo, a.mu_halo, sp, vv, mm, nv, nmu, nspat, shift))) {
                    const Value f = Math::read(a.df + shift, ((sp * nv + vv) * nmu + mm) * nspat + spatial);
                    rhs.add(f, Math::load(cs + k * cstride));
                }
            }
        }

        double2 k = rhs.finish(a, row_vms, row_vms * nky + ky, kx_val, ky_val, hyper_val, my_df, my_gyro);
        if (!live) continue;
        if (!Op::plane && a.acc_out == nullptr) {
            a.rhs_out[field] = k;
            continue;
        }
        a.extra.template add<Op::plane>(field, nl, k.x, k.y);
        const double2 q = __ldg(&a.acc_in[field]);
        a.acc_out[field] = stencil::axpy(q, c_acc, k);
        if (a.stage_out) {
            const double2 pv = __ldg(&a.prev[field]);
            a.stage_out[field] = stencil::axpy(pv, c_stage, k);
        }
    }
}

} // namespace electrostatic
