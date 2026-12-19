#pragma once

#include <gyaradax/execution/launch.cuh>
#include <gyaradax/ops/velocity.cuh>
#include <gyaradax/ops/collision.cuh>
#include <gyaradax/ops/native/rk_extra.cuh>

#include <gyaradax/execution/native/parallel.cuh>
#include <gyaradax/ops/native/em.cuh>
#include <gyaradax/execution/native/shard_halo.cuh>
#include <gyaradax/types/windows.cuh>
#include <gyaradax/ops/native/tables.cuh>

namespace native {
using namespace stencil;


struct LinearRhsArgs {
    const double2* df;            // (nsp, nv, nmu, ns, nkx, nky): f, or g when APAR
    const double2* phi;           // (ns, nkx, nky)
    const double*  bessel;        // (nsp, nmu, ns, nkx, nky)
    const double*  s_upar_tab;    // (nsp, nv, ns, n_class, 9)
    const double*  s_t7_tab;      // (nsp, nv, nmu, ns, n_class, 9)
    const int*     par_class;     // (ns, nkx, nky)
    const int2*    packed_maps;   // (9, ns, nkx, nky)
    const double*  utrap;         // (nsp, nmu, ns)
    const double*  abs_dum2_vp;   // (nsp, nmu, ns)
    const double*  drift_x;       // (nsp, nv, nmu, ns)
    const double*  drift_y;       // (nsp, nv, nmu, ns)
    const double*  dmaxwel_fm_ek; // (nsp, nv, nmu, ns, nky)
    const double*  fmaxwl;        // (nsp, nv, nmu, ns)
    const double*  hyper;         // (nkx, nky)
    const double*  kx_vals;       // (nkx,)
    const double*  ky_vals;       // (nky,)
    const double*  signz0;        // (nsp,)
    const double*  tmp0;          // (nsp,)
    const double2* apar;          // (ns, nkx, nky)
    const double*  chi_vfac;      // (nsp, nv)
    const double*  g2f_vfac;      // (nsp, nv)
    const double2* bpar;          // (ns, nkx, nky)
    const double*  bpar_chi;      // (nsp, nmu, ns, nkx, nky)
    const double*  s_disp_tab;    // (nsp, nv, ns, n_class, 9)
    const double2* dproj_m0;      // (nsp, ns, nkx, nky)
    const double2* dproj_m1;      // (nsp, ns, nkx, nky)
    const double*  dproj_e0;      // (nsp, nv, nmu, ns, nkx, nky)
    const double*  dproj_e1;      // (nsp, nv, nmu, ns, nkx, nky)
    double2*       rhs_out;       // (nsp, nv, nmu, ns, nkx, nky)
    int nsp, nv, nmu, ns, nkx, nky, n_class;
    ModeTile modes;
    register_window<double, Velocity5> d1, d4;
    double dvp, disp_vp, drive_scale;
    // vpar shard halo (HALO variants): planes v0 - 2, v0 - 1, v0 + nv, v0 + nv + 1, zero past the grid
    const double2* df_halo;       // (nsp, 4, nmu, ns, nkx, nky)
    const double*  fm_halo;       // (nsp, 4, nmu, ns)
    const double*  g2f_halo;      // (nsp, 4)
    struct Stage {
        const double *coll, *coef;
        const double2 *prev, *acc;
        RkExtra extra;
        double2* next;
    } rk;
};

template <ParallelTerms Terms, class Bounds, bool HALO, bool Tiled>
__global__ __launch_bounds__(Bounds::threads, Bounds::blocks)
void linear_rhs_fused_kernel(const LinearRhsArgs a) {
    using Offset = typename Bounds::offset_type;
    constexpr bool APAR = Terms.fields.apar, BPAR = Terms.fields.bpar, DPC = Terms.conservative;
    constexpr bool direct_rows = Terms.rk || local_apar<Terms, HALO>;
    const int ns = a.ns, nky = a.nky, ky_tile = Tiled ? a.modes.width : nky;
    const int nv = a.nv, nmu = a.nmu, nkx = a.nkx;
    const int nv_nmu = nv * nmu;

    extern __shared__ double2 smem_total[];
    using Scratch = ParallelScratch<DPC>;
    double2* smem_df = smem_total + Scratch::distribution * ns * ky_tile;
    double2* smem_gyro = smem_total + Scratch::gyro * ns * ky_tile;
    double2* smem_proj = smem_total + Scratch::projection * ns * ky_tile;

    const int local_tid = threadIdx.x;
    const int tile = Tiled ? blockIdx.x % a.modes.count : 0;
    const unsigned blk = Tiled ? blockIdx.x / a.modes.count : blockIdx.x;
    const int v_phys = blk % nv, mu_idx = (blk / nv) % nmu;
    const int kx = (blk / nv_nmu) % nkx;
    const int sp = blk / (Offset(nkx) * nv_nmu);
    const int v_idx = v_phys * nmu + mu_idx;
    const auto [s, ky_local, ky, live] = a.modes.lane<Tiled>(local_tid, tile, nky);

    const Offset spatial_stride = (Offset)ns * nkx * nky;
    const Offset spatial_idx    = (Offset)s * (nkx * nky) + (Offset)kx * nky + ky;
    const Offset slab_base      = ((Offset)sp * nv_nmu + v_idx) * spatial_stride;
    const Offset field_idx      = slab_base + spatial_idx;

    // (sp, v, mu, s) and (sp, mu, s) table offsets
    const Offset v_mu_s_idx = (((Offset)sp * nv + v_phys) * nmu + mu_idx) * ns + s;
    const Offset mu_s_idx   = ((Offset)sp * nmu + mu_idx) * ns + s;
    const Offset sp_v_idx   = (Offset)sp * nv + v_phys;

    const double signz0 = __ldg(&a.signz0[sp]);
    const double tmp0   = __ldg(&a.tmp0[sp]);
    __shared__ double s_recip[Scratch::reciprocals];
    if (threadIdx.x == 0) {
        s_recip[0] = 1.0 / tmp0;
        s_recip[1] = 1.0 / a.dvp;
        s_recip[2] = 1.0 / fmax(tmp0, 1e-15);
    }
    if constexpr (APAR) __syncthreads();
    const double inv_tmp0 = APAR ? s_recip[0] : 0.;

    // bessel dependency: (sp, mu, s, kx, ky)
    const double* bessel_mu = a.bessel + ((Offset)sp * nmu + mu_idx) * spatial_stride;
    const double* bpar_chi_mu = BPAR ? a.bpar_chi + ((Offset)sp * nmu + mu_idx) * spatial_stride
                                     : nullptr;
    const double bes        = __ldg(&bessel_mu[spatial_idx]);
    const double fmaxwl_val = __ldg(&a.fmaxwl[v_mu_s_idx]);
    const NativeEm em{a.g2f_vfac, a.fmaxwl, inv_tmp0};
    const double2 apar_val  = APAR ? __ldg(&a.apar[spatial_idx]) : make_double2(0.0, 0.0);

    double2 my_df = __ldg(&a.df[field_idx]);
    if constexpr (APAR) my_df = em.physical(my_df, sp_v_idx, v_mu_s_idx, bes, apar_val);
    smem_df[local_tid] = my_df;

    const NativeFields<Terms.fields> fields{a.phi, a.bpar, bpar_chi_mu};
    const Potential psi = fields.potential(spatial_idx, bes);
    smem_gyro[local_tid] = psi.data;

    if constexpr (DPC)
        smem_proj[local_tid] = parallel_projection(a, field_idx, Offset(sp) * spatial_stride + spatial_idx);

    __syncthreads();

    const int cls = __ldg(&a.par_class[spatial_idx]);
    const double* c_upar_row = a.s_upar_tab + (((Offset)sp_v_idx * ns + s) * a.n_class + cls) * parallel_width;
    const double* c_t7_row   = a.s_t7_tab + ((Offset)v_mu_s_idx * a.n_class + cls) * parallel_width;
    const double* c_dp_row   = DPC ? a.s_disp_tab + (((Offset)sp_v_idx * ns + s) * a.n_class + cls) * parallel_width
                                   : nullptr;

    double acc_par_r = 0.0, acc_par_i = 0.0;
    double acc_t7_r  = 0.0, acc_t7_i  = 0.0;
    double acc_dp_r  = 0.0, acc_dp_i  = 0.0;

    #pragma unroll
    for (int i = first_tap; i < end_tap; ++i) {
        // native topology changes Fourier modes only across a field-line end
        const int row = s + i - parallel_width / 2;
        const int2 map_val = direct_rows && unsigned(row) < unsigned(ns) ? int2{row, kx}
            : __ldg(&a.packed_maps[(Offset)i * spatial_stride + spatial_idx]);
        const int    src_s   = map_val.x;
        if (src_s >= 0) {
            const int    src_kx = map_val.y;

            const double c_upar = __ldg(&c_upar_row[i]);
            const double c_t7   = __ldg(&c_t7_row[i]);

            double2 v_df, v_gyro, v_proj;
            if (src_kx == kx) {
                v_df   = smem_df[src_s * ky_tile + ky_local];
                v_gyro = smem_gyro[src_s * ky_tile + ky_local];
                if (DPC) v_proj = smem_proj[src_s * ky_tile + ky_local];
            } else {
                const Offset src_spatial_idx = (Offset)src_s * (nkx * nky)
                                             + (Offset)src_kx * nky + ky;
                v_df = __ldg(&a.df[slab_base + src_spatial_idx]);

                double bes_src = __ldg(&bessel_mu[src_spatial_idx]);
                if constexpr (APAR) {
                    v_df = em.physical(v_df, sp_v_idx, v_mu_s_idx - s + src_s,
                                       bes_src, __ldg(&a.apar[src_spatial_idx]));
                }
                v_gyro = fields.potential(src_spatial_idx, bes_src).data;
                if constexpr (DPC)
                    v_proj = parallel_projection(a, slab_base + src_spatial_idx,
                                                 Offset(sp) * spatial_stride + src_spatial_idx);
            }
            acc_par_r += v_df.x * c_upar;
            acc_par_i += v_df.y * c_upar;
            acc_t7_r  += v_gyro.x * c_t7;
            acc_t7_i  += v_gyro.y * c_t7;
            if (DPC) {
                const double c_dp = __ldg(&c_dp_row[i]);
                acc_dp_r += v_proj.x * c_dp;
                acc_dp_i += v_proj.y * c_dp;
            }
        }
    }

    auto sample = [&](int dv) -> double2 {
        int v = v_phys + dv;
        if (v >= 0 && v < nv) {
            Offset av = sp_v_idx + dv;
            double2 g = __ldg(a.df + (av * nmu + mu_idx) * spatial_stride + spatial_idx);
            if constexpr (!APAR) return g;
            return em.physical(g, av, (av * nmu + mu_idx) * ns + s, bes, apar_val);
        }
        if constexpr (HALO) {
            Offset av = VelocityHalo::index(sp, v, nv);
            double2 g = __ldg(a.df_halo + (av * nmu + mu_idx) * spatial_stride + spatial_idx);
            if constexpr (!APAR) return g;
            NativeEm halo{a.g2f_halo, a.fm_halo, inv_tmp0};
            return halo.physical(g, av, (av * nmu + mu_idx) * ns + s, bes, apar_val);
        }
        return {};
    };
    const register_window<double2, Velocity5> fv{{sample(-2), sample(-1), my_df, sample(1), sample(2)}};
    fp64 d1{}, d4{};
    velocity_stencil<VelocitySum::first_derivative>(d1, fv, a.d1);
    velocity_stencil<VelocitySum::fourth_derivative>(d4, fv, a.d4);
    const double2 out_d1 = d1.value, out_d4 = d4.value;

    double utrap_val   = __ldg(&a.utrap[mu_s_idx]);
    double abs_vp_val  = __ldg(&a.abs_dum2_vp[mu_s_idx]);
    double drift_x_val = __ldg(&a.drift_x[v_mu_s_idx]);
    double drift_y_val = __ldg(&a.drift_y[v_mu_s_idx]);
    double dmaxwel_val = __ldg(&a.dmaxwel_fm_ek[v_mu_s_idx * nky + ky]);

    double kx_val      = __ldg(&a.kx_vals[kx]);
    double ky_val      = __ldg(&a.ky_vals[ky]);
    double hyper_val   = __ldg(&a.hyper[(Offset)kx * nky + ky]);

    Drift drift = Drift::at(drift_x_val, drift_y_val, kx_val, ky_val);
    double inv_dvp = s_recip[1];
    double inv_tmp = s_recip[2];

    double2 term_iv = make_double2(utrap_val * out_d1.x * inv_dvp, utrap_val * out_d1.y * inv_dvp);

    double vp_diss_coeff = a.disp_vp * abs_vp_val * inv_dvp;
    double2 term_vp_diss = make_double2(vp_diss_coeff * out_d4.x, vp_diss_coeff * out_d4.y);

    double2 drift_term = drift(Physical{my_df});
    double2 hyper_term = make_double2(hyper_val * my_df.x, hyper_val * my_df.y);
    double2 drive_term;
    if constexpr (!APAR && !BPAR) {
        const double c = a.drive_scale * (dmaxwel_val - signz0 * drift.frequency * fmaxwl_val * inv_tmp);
        drive_term = {-c * psi.data.y, c * psi.data.x};
    } else {
        const auto chi = fields.chi(psi, NativeEm::Factor{a.chi_vfac}, sp_v_idx, bes, apar_val);
        const Drive drive{a.drive_scale * dmaxwel_val,
                          a.drive_scale * signz0 * drift.frequency * fmaxwl_val * inv_tmp};
        drive_term = drive(psi, chi);
    }

    double2 res;
    res.x = acc_par_r + term_iv.x + term_vp_diss.x + drift_term.x + hyper_term.x + drive_term.x + acc_t7_r;
    res.y = acc_par_i + term_iv.y + term_vp_diss.y + drift_term.y + hyper_term.y + drive_term.y + acc_t7_i;
    // conservative parallel dissipation: drop the dissipation of the field-sourcing projection
    if (DPC) {
        res.x -= acc_dp_r;
        res.y -= acc_dp_i;
    }

    if (!live) return;
    if constexpr (Terms.collisions) {
        const Offset pitch = Offset(nv_nmu) * ns;
        auto weights = a.rk.coll + (collision_width - 1) * sp * pitch + v_mu_s_idx;
        fp64 sum{};
        CollisionStencil<fp64, Offset>{weights, pitch}.apply(sum, fv, [&](int2 d) {
            const int v = v_phys + d.x, m = mu_idx + d.y;
            if (v < 0 || v >= nv || m < 0 || m >= nmu) return double2{};
            const Offset row = (Offset(sp) * nv + v) * nmu + m;
            const double2 g = __ldg(a.df + row * spatial_stride + spatial_idx);
            if constexpr (!APAR) return g;
            const Offset gyro = (Offset(sp) * nmu + m) * spatial_stride + spatial_idx;
            return em.physical(g, Offset(sp) * nv + v, row * ns + s, __ldg(a.bessel + gyro), apar_val);
        });
        res = axpy(res, 1, sum.value);
    }
    if constexpr (Terms.rk) {
        if (a.rk.extra.spectrum)
            a.rk.extra.add<true>(field_idx, __ldg(a.rk.extra.spectrum + field_idx), res.x, res.y);
        else
            a.rk.extra.add<false>(field_idx, {}, res.x, res.y);
        a.rhs_out[field_idx] = axpy(__ldg(a.rk.acc + field_idx), __ldg(a.rk.coef), res);
        if (a.rk.next)
            a.rk.next[field_idx] = axpy(__ldg(a.rk.prev + field_idx), __ldg(a.rk.coef + 1), res);
    } else {
        a.rhs_out[field_idx] = res;
    }
}

template <bool Apar, bool Bpar, bool Conservative, bool Halo, bool Wide, bool Tiled, bool RK, bool Collisions>
struct Parallel {
    static constexpr auto name = "native::Parallel";
    static_assert(!Collisions || RK);
    static_assert(!RK || !Halo);
    static constexpr ParallelTerms terms{{Apar, Bpar}, Conservative, RK, Collisions};
    using Bounds = std::conditional_t<Wide, WideColumns, ShortColumns<terms, Halo>>;
    using Storage = ParallelScratch<terms.conservative>;
    using Argument = LinearRhsArgs;
    static auto kernel() { return linear_rhs_fused_kernel<terms, Bounds, Halo, Tiled>; }
};

} // namespace native
