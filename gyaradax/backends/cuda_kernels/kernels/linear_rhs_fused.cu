#include <algorithm>

#include "radius_batch.cuh"
#include <gyaradax/execution/native/parallel.cuh>
#include <gyaradax/ops/distribution.cuh>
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
    int ky_tile;                  // ky per block (nky unless ns * nky > 1024)
    double d1[Velocity5::size], d4[Velocity5::size];          // vpar offsets -2 through +2
    double dvp, disp_vp, drive_scale;
    // vpar shard halo (HALO variants): planes v0 - 2, v0 - 1, v0 + nv, v0 + nv + 1, zero past the grid
    const double2* df_halo;       // (nsp, 4, nmu, ns, nkx, nky)
    const double*  fm_halo;       // (nsp, 4, nmu, ns)
    const double*  g2f_halo;      // (nsp, 4)
};

// g2f_correct: g2f = -2 signz vthrat vpgr J0 fmaxwl / tmp
__device__ __forceinline__ double2 g_to_f(double2 g, double g2f_v, double bes, double fm,
                                          double inv_tmp0, double2 apar) {
    const double g2f = g2f_v * bes * fm * inv_tmp0;
    return reconstruct(Mixed{g}, g2f, apar).data;
}

template <ParallelTerms Terms, ParallelBlock Block, bool HALO>
__device__ __forceinline__ void linear_rhs_fused_body(const LinearRhsArgs& a) {
    static_assert(Block.valid());
    constexpr bool APAR = Terms.apar, BPAR = Terms.bpar, DPC = Terms.conservative;
    constexpr bool kTiled = Block.tiled;
    const int ns = Block.rows ? Block.rows : a.ns;
    const int nky = Block.modes ? Block.modes : a.nky;
    const int nv = a.nv, nmu = a.nmu, nkx = a.nkx;
    const int nv_nmu = nv * nmu;

    const int ky_tile = kTiled ? a.ky_tile : nky;

    extern __shared__ double2 smem_total[];
    using Scratch = ParallelScratch<DPC>;
    double2* smem_df = smem_total + Scratch::distribution * ns * ky_tile;
    double2* smem_gyro = smem_total + Scratch::gyro * ns * ky_tile;
    double2* smem_proj = smem_total + Scratch::projection * ns * ky_tile;

    const int local_tid = threadIdx.x;
    int kx, v_idx, sp, s, ky, ky_local;
    bool live = true;
    if constexpr (kTiled) {
        // the parallel stencil couples s (and kx at the connections) but not ky, so ky tiles are independent
        const int n_tiles = (nky + ky_tile - 1) / ky_tile;
        const int tile    = blockIdx.x % n_tiles;
        const int blk     = blockIdx.x / n_tiles;
        // vpar varies fastest
        const int v_i  = blk % nv;
        const int mu_i = (blk / nv) % nmu;
        kx       = (blk / (nv * nmu)) % nkx;
        v_idx    = v_i * nmu + mu_i;
        sp       = blk / ((size_t)nkx * nv_nmu);
        s        = local_tid / ky_tile;
        ky_local = local_tid % ky_tile;
        // a partial last tile keeps its idle threads for the barriers, on a valid ky
        live = tile * ky_tile + ky_local < nky;
        ky   = live ? tile * ky_tile + ky_local : nky - 1;
    } else {
        const int v_i  = blockIdx.x % nv;
        const int mu_i = (blockIdx.x / nv) % nmu;
        kx       = (blockIdx.x / (nv * nmu)) % nkx;
        v_idx    = v_i * nmu + mu_i;            // (v * nmu + mu)
        sp       = blockIdx.x / ((size_t)nkx * nv_nmu);
        s        = local_tid / nky;
        ky       = local_tid % nky;
        ky_local = ky;
    }

    const int mu_idx    = v_idx % nmu;
    const int v_phys    = v_idx / nmu;

    const size_t spatial_stride = (size_t)ns * nkx * nky;
    const size_t spatial_idx    = (size_t)s * (nkx * nky) + (size_t)kx * nky + ky;
    const size_t slab_base      = ((size_t)sp * nv_nmu + v_idx) * spatial_stride;
    const size_t field_idx      = slab_base + spatial_idx;

    // (sp, v, mu, s) and (sp, mu, s) table offsets
    const size_t v_mu_s_idx = (((size_t)sp * nv + v_phys) * nmu + mu_idx) * ns + s;
    const size_t mu_s_idx   = ((size_t)sp * nmu + mu_idx) * ns + s;
    const size_t sp_v_idx   = (size_t)sp * nv + v_phys;

    const double signz0 = __ldg(&a.signz0[sp]);
    const double tmp0   = __ldg(&a.tmp0[sp]);
    // one reciprocal per block, not per thread
    __shared__ double s_recip[3];
    if (threadIdx.x == 0) {
        s_recip[0] = 1.0 / tmp0;
        s_recip[1] = 1.0 / a.dvp;
        s_recip[2] = 1.0 / fmax(tmp0, 1e-15);
    }
    __syncthreads();
    const double inv_tmp0 = s_recip[0];

    // bessel dependency: (sp, mu, s, kx, ky)
    const double* bessel_mu = a.bessel + ((size_t)sp * nmu + mu_idx) * spatial_stride;
    const double* bpar_chi_mu = BPAR ? a.bpar_chi + ((size_t)sp * nmu + mu_idx) * spatial_stride
                                     : nullptr;
    const double bes        = __ldg(&bessel_mu[spatial_idx]);
    const double fmaxwl_val = __ldg(&a.fmaxwl[v_mu_s_idx]);
    const double g2f_v      = APAR ? __ldg(&a.g2f_vfac[sp_v_idx]) : 0.0;
    const double2 apar_val  = APAR ? __ldg(&a.apar[spatial_idx]) : make_double2(0.0, 0.0);

    // Load df (f, reconstructed from g in the A_par variant)
    double2 my_df = __ldg(&a.df[field_idx]);
    if (APAR) my_df = g_to_f(my_df, g2f_v, bes, fmaxwl_val, inv_tmp0, apar_val);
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
        const size_t m_idx = (size_t)sp * spatial_stride + spatial_idx;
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
    const double* c_upar_row = a.s_upar_tab + (((size_t)sp_v_idx * ns + s) * a.n_class + cls) * parallel_width;
    const double* c_t7_row   = a.s_t7_tab + ((size_t)v_mu_s_idx * a.n_class + cls) * parallel_width;
    const double* c_dp_row   = DPC ? a.s_disp_tab + (((size_t)sp_v_idx * ns + s) * a.n_class + cls) * parallel_width
                                   : nullptr;

    double acc_par_r = 0.0, acc_par_i = 0.0;
    double acc_t7_r  = 0.0, acc_t7_i  = 0.0;
    double acc_dp_r  = 0.0, acc_dp_i  = 0.0;

    #pragma unroll
    for (int i = first_tap; i < end_tap; ++i) {
        const int2   map_val = __ldg(&a.packed_maps[(size_t)i * spatial_stride + spatial_idx]);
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
                const size_t src_spatial_idx = (size_t)src_s * (nkx * nky)
                                             + (size_t)src_kx * nky + ky;
                v_df = __ldg(&a.df[slab_base + src_spatial_idx]);

                double bes_src = __ldg(&bessel_mu[src_spatial_idx]);
                if (APAR) {
                    const double fm_src = __ldg(&a.fmaxwl[v_mu_s_idx - s + src_s]);
                    v_df = g_to_f(v_df, g2f_v, bes_src, fm_src, inv_tmp0,
                                  __ldg(&a.apar[src_spatial_idx]));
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
                    const size_t m_src = (size_t)sp * spatial_stride + src_spatial_idx;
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

    // ── Vpar Stencils (Phase 2) ──
    const size_t vpar_stride = (size_t)nmu * spatial_stride;
    const size_t fm_vstride  = (size_t)nmu * ns;
    auto load_vpar = [&](int dv) -> double2 {
        const double2 g = __ldg(&a.df[field_idx + dv * (long long)vpar_stride]);
        if (!APAR) return g;
        const double fm = __ldg(&a.fmaxwl[v_mu_s_idx + dv * (long long)fm_vstride]);
        return g_to_f(g, __ldg(&a.g2f_vfac[sp_v_idx + dv]), bes, fm, inv_tmp0, apar_val);
    };

    double2 df_vm2 = (v_phys >= 2)      ? load_vpar(-2) : make_double2(0.0, 0.0);
    double2 df_vm1 = (v_phys >= 1)      ? load_vpar(-1) : make_double2(0.0, 0.0);
    double2 df_vp1 = (v_phys <= nv - 2) ? load_vpar(+1) : make_double2(0.0, 0.0);
    double2 df_vp2 = (v_phys <= nv - 3) ? load_vpar(+2) : make_double2(0.0, 0.0);
    if constexpr (HALO) {
        auto load_halo = [&](int h) -> double2 {
            const size_t hk = (size_t)sp * 4 + h;
            const double2 g = __ldg(&a.df_halo[(hk * nmu + mu_idx) * spatial_stride + spatial_idx]);
            if (!APAR) return g;
            const double fm = __ldg(&a.fm_halo[(hk * nmu + mu_idx) * ns + s]);
            return g_to_f(g, __ldg(&a.g2f_halo[hk]), bes, fm, inv_tmp0, apar_val);
        };
        if (v_phys < 2)      df_vm2 = load_halo(v_phys);
        if (v_phys < 1)      df_vm1 = load_halo(v_phys + 1);
        if (v_phys > nv - 2) df_vp1 = load_halo(v_phys + 3 - nv);
        if (v_phys > nv - 3) df_vp2 = load_halo(v_phys + 4 - nv);
    }

    // Keep D1 and D4 separate for rounding. Explicit taps preserve the SM90 spill
    // pattern under NVCC. D1 has no centre contribution.
    double2 out_d1 = make_double2(
        a.d1[0] * df_vm2.x + a.d1[1] * df_vm1.x + a.d1[3] * df_vp1.x + a.d1[4] * df_vp2.x,
        a.d1[0] * df_vm2.y + a.d1[1] * df_vm1.y + a.d1[3] * df_vp1.y + a.d1[4] * df_vp2.y
    );
    double2 out_d4 = make_double2(
        a.d4[0] * df_vm2.x + a.d4[1] * df_vm1.x + a.d4[2] * my_df.x + a.d4[3] * df_vp1.x + a.d4[4] * df_vp2.x,
        a.d4[0] * df_vm2.y + a.d4[1] * df_vm1.y + a.d4[2] * my_df.y + a.d4[3] * df_vp1.y + a.d4[4] * df_vp2.y
    );

    // ── Elementwise Assembly (Phase 3) ──
    double utrap_val   = __ldg(&a.utrap[mu_s_idx]);
    double abs_vp_val  = __ldg(&a.abs_dum2_vp[mu_s_idx]);
    double drift_x_val = __ldg(&a.drift_x[v_mu_s_idx]);
    double drift_y_val = __ldg(&a.drift_y[v_mu_s_idx]);
    double dmaxwel_val = __ldg(&a.dmaxwel_fm_ek[v_mu_s_idx * nky + ky]);

    double kx_val      = __ldg(&a.kx_vals[kx]);
    double ky_val      = __ldg(&a.ky_vals[ky]);
    double hyper_val   = __ldg(&a.hyper[(size_t)kx * nky + ky]);

    double kdotvd  = drift_x_val * kx_val + drift_y_val * ky_val;
    double inv_dvp = s_recip[1];
    double inv_tmp = s_recip[2];

    // term_iv = utrap * out_d1 / dvp
    double2 term_iv = make_double2(utrap_val * out_d1.x * inv_dvp, utrap_val * out_d1.y * inv_dvp);

    // term_vp_diss = disp_vp * abs_vp * out_d4 / dvp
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
            const double chi_a = __ldg(&a.chi_vfac[sp_v_idx]) * bes;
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

// Keep the distinct launch bounds for electrostatic and electromagnetic work.
template <ParallelTerms Terms, ParallelBlock Block, bool Halo>
__global__ __launch_bounds__(Block.max_threads)
void linear_rhs_fused_kernel(const LinearRhsArgs a) {
    linear_rhs_fused_body<Terms, Block, Halo>(a);
}

template <ParallelTerms Terms, ParallelBlock Block, bool Halo>
__global__ __launch_bounds__(Block.max_threads, 1024 / Block.max_threads)
void linear_rhs_fused_em_kernel(const LinearRhsArgs a) {
    linear_rhs_fused_body<Terms, Block, Halo>(a);
}

template <ParallelTerms Terms, bool Halo>
static cudaError_t launch_sized(const LinearRhsArgs& args, cudaStream_t stream) {
    const int tiles = (args.nky + args.ky_tile - 1) / args.ky_tile;
    const int blocks = args.nsp * args.nv * args.nmu * args.nkx * tiles;
    const int threads = args.ns * args.ky_tile;
    const size_t smem = ParallelScratch<Terms.conservative>::bytes(threads);
    auto launch = [&]<ParallelBlock Block>() {
        auto kernel = [] {
            if constexpr (Terms.electromagnetic())
                return linear_rhs_fused_em_kernel<Terms, Block, Halo>;
            else
                return linear_rhs_fused_kernel<Terms, Block, Halo>;
        }();
        // Static and dynamic storage together can exceed the default limit.
        auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
        if (status != cudaSuccess) return status;
        kernel<<<blocks, threads, smem, stream>>>(args);
        return cudaGetLastError();
    };
    if (args.ky_tile != args.nky)
        return launch.template operator()<ParallelBlock{.max_threads = 1024, .tiled = true}>();
    if (args.ns == 16 && args.nky == 32)
        return launch.template operator()<ParallelBlock{512, 16, 32}>();
    if (args.ns == 32 && args.nky == 32)
        return launch.template operator()<ParallelBlock{1024, 32, 32}>();
    if (args.ns == 16 && args.nky == 64)
        return launch.template operator()<ParallelBlock{1024, 16, 64}>();
    if (threads <= 256) return launch.template operator()<ParallelBlock{256}>();
    return launch.template operator()<ParallelBlock{1024}>();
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
    if (*ns <= 0 || *ns > 1024 || *nky <= 0)
        return ffi::Error(XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "linear RHS needs 0 < ns <= 1024 and nky > 0");
    const int ky_tile = std::min(*nky, 1024 / *ns);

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
            *nsp, *nv, *nmu, *ns, *nkx, *nky, *n_class, ky_tile,
            {*c_d1_0, *c_d1_1, 0.0, *c_d1_3, *c_d1_4},
            {*c_d4_0, *c_d4_1, *c_d4_2, *c_d4_3, *c_d4_4},
            *dvp, *disp_vp, *drive_scale,
            *has_halo ? batch_at<const double2>(df_halo, n, i) : nullptr,
            *has_halo ? batch_at<const double>(fm_halo, n, i) : nullptr,
            *has_halo ? batch_at<const double>(g2f_halo, n, i) : nullptr
        };

        auto launch = [&]<bool Apar, bool Bpar, bool Conservative>() {
            constexpr ParallelTerms terms{Apar, Bpar, Conservative};
            return args.df_halo ? launch_sized<terms, true>(args, stream)
                                : launch_sized<terms, false>(args, stream);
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
