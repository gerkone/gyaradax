#pragma once

#include <gyaradax/execution/native/shard_halo.cuh>
#include <gyaradax/execution/native/sweep.cuh>
#include <gyaradax/ops/native/arithmetic.cuh>
#include <gyaradax/ops/collision.cuh>
#include <gyaradax/ops/native/rk_extra.cuh>
#include <gyaradax/ops/native/tables.cuh>
#include <gyaradax/ops/complex.cuh>
#include <gyaradax/types/physics.cuh>
#include <gyaradax/ops/velocity.cuh>

namespace electrostatic {
using stencil::Velocity5;
using stencil::first_tap;
using stencil::end_tap;
using stencil::parallel_width;
using stencil::collision_width;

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

constexpr int off_kx = 1 << 30;

// One block per (species, mu, kx, vpar chunk, ky tile), marching along vpar.
template <class Op, class Schedule>
__global__ __launch_bounds__(Schedule::threads, Schedule::blocks)
void linear_rhs_es_kernel(const Args<typename Op::Math::Scalar> a) {
    using Math = typename Op::Math;
    using Scalar = typename Math::Scalar;
    using Value = typename Math::Value;
    constexpr int ring_size = Velocity5::size;
    const auto& g = a.grid;
    const int ns = g.ns, nky = g.nky, nv = g.nv, nmu = g.nmu, nkx = g.nkx, kyt = g.modes.width;

    extern __shared__ double2 storage[];
    Scratch<Value> scratch(reinterpret_cast<Value*>(storage), g.threads());
    auto& ring = scratch.ring;

    const int tid = threadIdx.x;
    const int n_tiles = g.modes.count;
    const int n_vch = Schedule::chunks(nv);
    const int tile = blockIdx.x % n_tiles;
    const int vch = (blockIdx.x / n_tiles) % n_vch;
    const int mu = (blockIdx.x / (n_tiles * n_vch)) % nmu;
    const int kx = (blockIdx.x / (n_tiles * n_vch * nmu)) % nkx;
    const int sp = blockIdx.x / (n_tiles * n_vch * nmu * nkx);
    const auto [s, ky_local, ky, live] = g.modes.lane(tid, tile, nky);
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
    const double c_acc = Op::terms.rk ? __ldg(&a.coef[0]) : 0.0;
    const double c_stage = Op::terms.rk ? __ldg(&a.coef[1]) : 0.0;

    auto load_plane = [&](int v, bool inside) {
        if (inside) return Math::read(a.df, base0 + v * plane);
        if constexpr (Schedule::halo) {
            auto halo = stencil::halo_plane(a.vp_halo, nullptr, sp, v, mu, nv, nmu, nspat);
            if (halo) return Math::read(halo, spatial);
        }
        return Value{};
    };
    #pragma unroll
    for (int d = Velocity5::lower; d < Velocity5::upper; ++d) {
        const int vv = v0 + d;
        ring((vv + ring_size) % ring_size, tid) = load_plane(vv, vv >= 0 && vv < nv);
    }

    #pragma unroll 1
    for (int v = v0; v < v1; ++v) {
        const int field = base0 + v * plane;
        // overlap the spectrum load with the stencil, including padded lanes
        const float2 nl = Op::terms.spectrum ? __ldg(a.extra.spectrum + field) : make_float2(0, 0);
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
        if constexpr (Op::terms.collisions) {
            // same-mu shifts reuse the ring, the remaining six need global loads
            const int cstride = nv * nmu * ns;
            const Scalar* cs = a.coll + ((sp * collision_width * nv + v) * nmu + mu) * ns + s;
            const stencil::CollisionStencil<Math, int> op{cs, cstride};
            op.centre(rhs, fv);
            #pragma unroll
            for (int k = op.first_neighbour; k < collision_width; ++k) {
                const int2 delta = op.neighbour(k);
                const int vv = v + delta.x, mm = mu + delta.y;
                const bool inside = vv >= 0 && vv < nv && mm >= 0 && mm < nmu;
                if (inside) {
                    const Value f = Math::read(a.df, ((sp * nv + vv) * nmu + mm) * nspat + spatial);
                    rhs.add(f, op.weight(k));
                } else if constexpr (Schedule::halo) {
                    auto halo = stencil::halo_plane(a.vp_halo, a.mu_halo, sp, vv, mm, nv, nmu, nspat);
                    if (halo) rhs.add(Math::read(halo, spatial), op.weight(k));
                }
            }
        }

        double2 k = rhs.finish(a, row_vms, row_vms * nky + ky, kx_val, ky_val, hyper_val, my_df, my_gyro);
        if (!live) continue;
        if constexpr (!Op::terms.rk) {
            a.rhs_out[field] = k;
        } else {
            a.extra.template add<Op::terms.spectrum>(field, nl, k.x, k.y);
            const double2 q = __ldg(&a.acc_in[field]);
            a.acc_out[field] = stencil::axpy(q, c_acc, k);
            if (a.stage_out) {
                const double2 pv = __ldg(&a.prev[field]);
                a.stage_out[field] = stencil::axpy(pv, c_stage, k);
            }
        }
    }
}

template <bool DS, bool Collisions, bool RK, bool Spectrum, bool Sharded, int Chunk, bool Tall>
struct Electrostatic {
    static constexpr auto name = "electrostatic::Electrostatic";
    static constexpr stencil::ElectrostaticTerms terms{DS, Collisions, RK, Spectrum};
    static_assert(!Spectrum || RK);
    using Math = std::conditional_t<terms.double_single, DoubleSingle, Fp64>;
    static constexpr Boundary edges = Sharded ? Boundary::sharded : Boundary::zero;
    using Family = SweepFamily<terms.compact(), edges>;
    using Bounds = std::conditional_t<Tall, TallBounds, typename Family::Bounds>;
    using Schedule = Sweep<Chunk, edges, Bounds>;
    using Argument = Args<typename Math::Scalar>;
    static auto kernel() { return linear_rhs_es_kernel<Electrostatic, Schedule>; }
};

} // namespace electrostatic
