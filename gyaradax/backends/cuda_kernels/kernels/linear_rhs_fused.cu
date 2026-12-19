#include <gyaradax/execution/launch.cuh>
#include <gyaradax/ops/velocity.cuh>

#include "radius_batch.cuh"
#include <gyaradax/execution/native/parallel.cuh>
#include <gyaradax/ops/native/em.cuh>
#include <gyaradax/execution/native/shard_halo.cuh>
#include <gyaradax/types/windows.cuh>
#include <gyaradax/ops/native/tables.cuh>
#include "stencil_ffi.cuh"

using namespace stencil;

// linear_rhs_fused_kernel:
// Fuses parallel stencils (term_par, term_vii), vpar stencils (out_d1, out_d4),
// and all elementwise terms into a single pass.
// One block per (species, v_idx, kx, ky tile); one thread per (s, ky) element of the tile.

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
};

template <ParallelTerms Terms, class Bounds, bool HALO, bool Tiled>
__global__ __launch_bounds__(Bounds::threads, Bounds::blocks)
void linear_rhs_fused_kernel(const LinearRhsArgs a) {
    using Offset = typename Bounds::offset_type;
    constexpr bool APAR = Terms.apar, BPAR = Terms.bpar, DPC = Terms.conservative;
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
    __syncthreads();
    const double inv_tmp0 = s_recip[0];

    // bessel dependency: (sp, mu, s, kx, ky)
    const double* bessel_mu = a.bessel + ((Offset)sp * nmu + mu_idx) * spatial_stride;
    const double* bpar_chi_mu = BPAR ? a.bpar_chi + ((Offset)sp * nmu + mu_idx) * spatial_stride
                                     : nullptr;
    const double bes        = __ldg(&bessel_mu[spatial_idx]);
    const double fmaxwl_val = __ldg(&a.fmaxwl[v_mu_s_idx]);
    const NativeEm em{a.g2f_vfac, a.fmaxwl, inv_tmp0};
    const double2 apar_val  = APAR ? __ldg(&a.apar[spatial_idx]) : make_double2(0.0, 0.0);

    // Load df (f, reconstructed from g in the A_par variant)
    double2 my_df = __ldg(&a.df[field_idx]);
    if (APAR) my_df = em.physical(my_df, sp_v_idx, v_mu_s_idx, bes, apar_val);
    smem_df[local_tid] = my_df;

    // Compute and store gyro_phi (psi = J0 phi + bpar_chi bpar with B_par)
    double2 phi_val = __ldg(&a.phi[spatial_idx]);
    double2 my_gyro_phi = make_double2(bes * phi_val.x, bes * phi_val.y);
    if (BPAR) {
        const double bc   = __ldg(&bpar_chi_mu[spatial_idx]);
        const double2 bp  = __ldg(&a.bpar[spatial_idx]);
        my_gyro_phi.x += bc * bp.x;
        my_gyro_phi.y += bc * bp.y;
    }
    smem_gyro[local_tid] = my_gyro_phi;

    if (DPC) {
        const Offset m_idx = (Offset)sp * spatial_stride + spatial_idx;
        const double e0 = __ldg(&a.dproj_e0[field_idx]);
        const double e1 = __ldg(&a.dproj_e1[field_idx]);
        const double2 m0 = __ldg(&a.dproj_m0[m_idx]);
        const double2 m1 = __ldg(&a.dproj_m1[m_idx]);
        smem_proj[local_tid] = make_double2(e0 * m0.x + e1 * m1.x, e0 * m0.y + e1 * m1.y);
    }

    __syncthreads();

    // ── Parallel Stencils (Phase 1) ──
    // fused stencil coefficients per (sp, v, [mu,] s) row, stencil class and shift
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
        const int2   map_val = __ldg(&a.packed_maps[(Offset)i * spatial_stride + spatial_idx]);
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
                if (APAR) {
                    v_df = em.physical(v_df, sp_v_idx, v_mu_s_idx - s + src_s,
                                       bes_src, __ldg(&a.apar[src_spatial_idx]));
                }
                double2 phi_src = __ldg(&a.phi[src_spatial_idx]);
                v_gyro = make_double2(bes_src * phi_src.x, bes_src * phi_src.y);
                if (BPAR) {
                    const double bc  = __ldg(&bpar_chi_mu[src_spatial_idx]);
                    const double2 bp = __ldg(&a.bpar[src_spatial_idx]);
                    v_gyro.x += bc * bp.x;
                    v_gyro.y += bc * bp.y;
                }
                if (DPC) {
                    const Offset m_src = (Offset)sp * spatial_stride + src_spatial_idx;
                    const double e0 = __ldg(&a.dproj_e0[slab_base + src_spatial_idx]);
                    const double e1 = __ldg(&a.dproj_e1[slab_base + src_spatial_idx]);
                    const double2 m0 = __ldg(&a.dproj_m0[m_src]);
                    const double2 m1 = __ldg(&a.dproj_m1[m_src]);
                    v_proj = make_double2(e0 * m0.x + e1 * m1.x, e0 * m0.y + e1 * m1.y);
                }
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

    double kdotvd  = drift_x_val * kx_val + drift_y_val * ky_val;
    double inv_dvp = s_recip[1];
    double inv_tmp = s_recip[2];

    double2 term_iv = make_double2(utrap_val * out_d1.x * inv_dvp, utrap_val * out_d1.y * inv_dvp);

    double vp_diss_coeff = a.disp_vp * abs_vp_val * inv_dvp;
    double2 term_vp_diss = make_double2(vp_diss_coeff * out_d4.x, vp_diss_coeff * out_d4.y);

    // -1j * kdotvd * df => (kdotvd * df.y, -kdotvd * df.x)
    double2 drift_term = make_double2(kdotvd * my_df.y, -kdotvd * my_df.x);

    // hyper * df
    double2 hyper_term = make_double2(hyper_val * my_df.x, hyper_val * my_df.y);

    double2 drive_term;
    if (!APAR && !BPAR) {
        // drive = 1j * drive_scale * (dmaxwel - signz0 * kdotvd * fmaxwl / tmp0) * gyro_phi
        double drive_tot_coeff = a.drive_scale * (dmaxwel_val - signz0 * kdotvd * fmaxwl_val * inv_tmp);
        drive_term = make_double2(-drive_tot_coeff * my_gyro_phi.y, drive_tot_coeff * my_gyro_phi.x);
    } else {
        // term V on chi, terms VIII + XI on psi
        double2 chi = my_gyro_phi;
        if (APAR) {
            const double chi_a = NativeEm::Factor{a.chi_vfac}.read({sp_v_idx}) * bes;
            chi.x += chi_a * apar_val.x;
            chi.y += chi_a * apar_val.y;
        }
        const double c_v    = a.drive_scale * dmaxwel_val;
        const double c_curv = a.drive_scale * signz0 * kdotvd * fmaxwl_val * inv_tmp;
        drive_term = make_double2(-c_v * chi.y + c_curv * my_gyro_phi.y,
                                   c_v * chi.x - c_curv * my_gyro_phi.x);
    }

    // Final Sum
    double2 res;
    res.x = acc_par_r + term_iv.x + term_vp_diss.x + drift_term.x + hyper_term.x + drive_term.x + acc_t7_r;
    res.y = acc_par_i + term_iv.y + term_vp_diss.y + drift_term.y + hyper_term.y + drive_term.y + acc_t7_i;
    // conservative parallel dissipation: drop the dissipation of the field-sourcing projection
    if (DPC) {
        res.x -= acc_dp_r;
        res.y -= acc_dp_i;
    }

    if (live) a.rhs_out[field_idx] = res;
}

template <ParallelTerms Terms, bool Halo>
static cudaError_t launch_sized(LinearRhsArgs& args, bool wide, cudaStream_t stream) {
    using Storage = ParallelScratch<Terms.conservative>;
    auto submit = [&]<class Bounds>(ModeTile modes) {
        args.modes = modes;
        const int blocks = args.nsp * args.nv * args.nmu * args.nkx * args.modes.count;
        const int threads = args.ns * args.modes.width;
        Launch launch{dim3(blocks), dim3(threads), Storage::bytes(threads),
                      Storage::bytes(Bounds::threads), Storage::reciprocals * sizeof(double)};
        auto kernel = args.modes.count > 1 ? linear_rhs_fused_kernel<Terms, Bounds, Halo, true>
                                           : linear_rhs_fused_kernel<Terms, Bounds, Halo, false>;
        return launch.submit(stream, kernel, args);
    };
    return ParallelFamily::plan(args.ns, args.nky, wide, submit);
}

ffi::Error LinearRhsFusedImpl(
    cudaStream_t stream,
    Complex df,
    Complex phi,
    Real bessel,
    Real s_upar_tab,
    Real s_t7_tab,
    Index par_class,
    Index packed_maps,
    Real utrap,
    Real abs_dum2_vp,
    Real drift_x,
    Real drift_y,
    Real dmaxwel_fm_ek,
    Real fmaxwl,
    Real hyper,
    Real kx_vals,
    Real ky_vals,
    Real signz0_buf,
    Real tmp0_buf,
    Complex apar,
    Real chi_vfac,
    Real g2f_vfac,
    Complex bpar,
    Real bpar_chi,
    Real s_disp_tab,
    Complex dproj_m0,
    Complex dproj_m1,
    Real dproj_e0,
    Real dproj_e1,
    Complex df_halo,
    Real fm_halo,
    Real g2f_halo,
    ffi::Result<Complex> rhs_out,
    I32<attr::nsp> nsp, I32<attr::nv> nv, I32<attr::nmu> nmu, I32<attr::ns> ns, I32<attr::nkx> nkx,
    I32<attr::nky> nky, I32<attr::n_class> n_class,
    I32<attr::has_apar> has_apar, I32<attr::has_bpar> has_bpar, I32<attr::has_dpc> has_dpc,
    I32<attr::has_halo> has_halo,
    F64<attr::c_d1_0> c_d1_0, F64<attr::c_d1_1> c_d1_1, F64<attr::c_d1_3> c_d1_3,
    F64<attr::c_d1_4> c_d1_4,
    F64<attr::c_d4_0> c_d4_0, F64<attr::c_d4_1> c_d4_1, F64<attr::c_d4_2> c_d4_2,
    F64<attr::c_d4_3> c_d4_3, F64<attr::c_d4_4> c_d4_4,
    F64<attr::dvp> dvp, F64<attr::disp_vp> disp_vp, F64<attr::drive_scale> drive_scale
) {
    if (*ns <= 0 || *ns > ParallelFamily::max_rows || *nky <= 0)
        return ffi::Error(XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "invalid linear RHS column dimensions");

    const bool wide = df.element_count() > UINT_MAX || packed_maps.element_count() > UINT_MAX ||
                      s_t7_tab.element_count() > UINT_MAX || df_halo.element_count() > UINT_MAX;
    const int64_t n = batch_count(*rhs_out, *nsp, *nv, *nmu, *ns, *nkx, *nky);
    for (int64_t i = 0; i < n; ++i) {
        LinearRhsArgs args = {
            batch_at<const double2>(df, n, i), batch_at<const double2>(phi, n, i),
            batch_at<const double>(bessel, n, i), batch_at<const double>(s_upar_tab, n, i),
            batch_at<const double>(s_t7_tab, n, i),
            batch_at<const int>(par_class, n, i),
            batch_at<const int2>(packed_maps, n, i),
            batch_at<const double>(utrap, n, i), batch_at<const double>(abs_dum2_vp, n, i),
            batch_at<const double>(drift_x, n, i), batch_at<const double>(drift_y, n, i),
            batch_at<const double>(dmaxwel_fm_ek, n, i), batch_at<const double>(fmaxwl, n, i),
            batch_at<const double>(hyper, n, i), batch_at<const double>(kx_vals, n, i),
            batch_at<const double>(ky_vals, n, i),
            batch_at<const double>(signz0_buf, n, i), batch_at<const double>(tmp0_buf, n, i),
            batch_at<const double2>(apar, n, i), batch_at<const double>(chi_vfac, n, i),
            batch_at<const double>(g2f_vfac, n, i),
            batch_at<const double2>(bpar, n, i), batch_at<const double>(bpar_chi, n, i),
            batch_at<const double>(s_disp_tab, n, i),
            batch_at<const double2>(dproj_m0, n, i), batch_at<const double2>(dproj_m1, n, i),
            batch_at<const double>(dproj_e0, n, i), batch_at<const double>(dproj_e1, n, i),
            batch_at<double2>(*rhs_out, n, i),
            *nsp, *nv, *nmu, *ns, *nkx, *nky, *n_class, {},
            {*c_d1_0, *c_d1_1, 0.0, *c_d1_3, *c_d1_4},
            {*c_d4_0, *c_d4_1, *c_d4_2, *c_d4_3, *c_d4_4},
            *dvp, *disp_vp, *drive_scale,
            *has_halo ? batch_at<const double2>(df_halo, n, i) : nullptr,
            *has_halo ? batch_at<const double>(fm_halo, n, i) : nullptr,
            *has_halo ? batch_at<const double>(g2f_halo, n, i) : nullptr
        };

        auto launch = [&]<bool Apar, bool Bpar, bool Conservative>() {
            constexpr ParallelTerms terms{Apar, Bpar, Conservative};
            return args.df_halo ? launch_sized<terms, true>(args, wide, stream)
                                : launch_sized<terms, false>(args, wide, stream);
        };
        auto dissipation = [&]<bool Apar, bool Bpar>() {
            return *has_dpc ? launch.template operator()<Apar, Bpar, true>()
                            : launch.template operator()<Apar, Bpar, false>();
        };
        auto magnetic = [&]<bool Apar>() {
            return *has_bpar ? dissipation.template operator()<Apar, true>()
                             : dissipation.template operator()<Apar, false>();
        };
        auto err = *has_apar ? magnetic.template operator()<true>() : magnetic.template operator()<false>();
        if (err != cudaSuccess) return launch_status(err);
    }

    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(linear_rhs_fused_ffi, LinearRhsFusedImpl);
