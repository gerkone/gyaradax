#include "xla/ffi/api/ffi.h"
#include <cuda_runtime.h>

#include "ds_arith.cuh"
#include "radius_batch.cuh"
#include "rk_extra.cuh"
#include "shard_halo.cuh"

namespace xla_ffi = xla::ffi;

// electrostatic linear rhs in double-single arithmetic, one block per (sp, mu, kx, vpar chunk, ky tile)
struct LinearRhsDsArgs {
    const double2* df;        // (nsp, nv, nmu, ns, nkx, nky)
    const double2* phi;       // (ns, nkx, nky)
    const ds* bessel;         // (nsp, nmu, ns, nkx, nky)
    const ds* s_upar_tab;     // (nsp, nv, ns, n_class, 9)
    const ds* s_t7_tab;       // (nsp, nv, nmu, ns, n_class, 9)
    const int* par_class;     // (ns, nkx, nky)
    const int2* packed_maps;  // (9, ns, nkx, nky)
    const ds* wvp;            // (nsp, nmu, ns, 5)
    const ds* drift_x;        // (nsp, nv, nmu, ns)
    const ds* drift_y;        // (nsp, nv, nmu, ns)
    const ds* drive_a;        // (nsp, nv, nmu, ns, nky)
    const ds* drive_b;        // (nsp, nv, nmu, ns)
    const ds* hyper;          // (nkx, nky)
    const ds* kx_vals;        // (nkx,)
    const ds* ky_vals;        // (nky,)
    const ds* coll;           // (nsp, 9, nv, nmu, ns) collision stencil, when COLL
    double2* rhs_out;
    // rk mode (acc_out set): acc_out = acc_in + coef[0] k, stage_out = prev + coef[1] k, k = rhs + extra
    const double2* prev;
    const double2* acc_in;
    RkExtra extra;
    const double* coef;
    double2* acc_out;
    double2* stage_out;
    // sharded (vpar, mu) blocks: neighbour planes past the block edges (shard_halo.cuh), else null
    const double2* vp_halo;
    const double2* mu_halo;
    int nsp, nv, nmu, ns, nkx, nky, n_class;
    int ky_tile;
};

constexpr int TAP_LO = 2;
constexpr int TAP_HI = 7;
constexpr int TAP_OFFKX = 1 << 30;
constexpr int RING = 5;
constexpr int MAX_THREADS = 576;

template <int VCH, bool COLL, bool HALO, bool PLANE>
__global__ __launch_bounds__(MAX_THREADS, 2) void linear_rhs_ds_kernel(const LinearRhsDsArgs a) {
    const int ns = a.ns, nky = a.nky, nv = a.nv, nmu = a.nmu, nkx = a.nkx, kyt = a.ky_tile;
    const int nt = ns * kyt;

    extern __shared__ unsigned char smem_raw[];
    cds* ring = reinterpret_cast<cds*>(smem_raw);
    cds* sm_gy = ring + RING * nt;

    const int tid = threadIdx.x;
    const int n_tiles = (nky + kyt - 1) / kyt;
    const int n_vch = (nv + VCH - 1) / VCH;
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
    const int v0 = vch * VCH;
    const int v1 = min(v0 + VCH, nv);

    const int nspat = ns * nkx * nky;
    const int spatial = s * (nkx * nky) + kx * nky + ky;
    const int cls = __ldg(&a.par_class[spatial]);
    const int plane = nmu * nspat;
    const int base0 = ((sp * nv) * nmu + mu) * nspat + spatial;
    const ds* bessel_mu = a.bessel + (sp * nmu + mu) * nspat;

    // same-kx taps index the shared planes, other-kx taps are flagged global indices
    int tap[TAP_HI - TAP_LO];
    #pragma unroll
    for (int i = 0; i < TAP_HI - TAP_LO; ++i) {
        const int2 m = __ldg(&a.packed_maps[(TAP_LO + i) * nspat + spatial]);
        tap[i] = m.x < 0 ? -1
               : (m.y == kx ? m.x * kyt + ky_local : (TAP_OFFKX | (m.x * (nkx * nky) + m.y * nky + ky)));
    }
    const ds bes = ds_ldg(&bessel_mu[spatial]);
    const cds phi_val = cds_load(a.phi, spatial);
    const cds my_gyro = {ds_mul(bes, phi_val.x), ds_mul(bes, phi_val.y)};
    sm_gy[tid] = my_gyro;
    const ds kx_val = ds_ldg(&a.kx_vals[kx]);
    const ds ky_val = ds_ldg(&a.ky_vals[ky]);
    const ds hyper_val = ds_ldg(&a.hyper[kx * nky + ky]);
    const ds* w = a.wvp + ((sp * nmu + mu) * ns + s) * 5;
    const double c_acc = a.acc_out ? __ldg(&a.coef[0]) : 0.0;
    const double c_stage = a.acc_out ? __ldg(&a.coef[1]) : 0.0;
    const cds z = {{0.0f, 0.0f}, {0.0f, 0.0f}};

    #pragma unroll
    for (int d = -2; d < 2; ++d) {
        const int vv = v0 + d;
        const bool in = vv >= 0 && vv < nv;
        ptrdiff_t shift = 0;
        const bool halo = !in && HALO && halo_shift(a.df, a.vp_halo, nullptr, sp, vv, mu, nv, nmu, nspat, shift);
        ring[((vv + RING) % RING) * nt + tid] = in || halo ? cds_load(a.df + shift, base0 + vv * plane) : z;
    }

    #pragma unroll 1
    for (int v = v0; v < v1; ++v) {
        const int field = base0 + v * plane;
        // Overlap the plane load with the stencil. Padded threads use a valid ky.
        const float2 nl = PLANE ? __ldg(a.extra.plane + field) : make_float2(0, 0);
        const int vn = v + 2;
        ptrdiff_t shift = 0;
        const bool halo = vn >= nv && HALO && halo_shift(a.df, a.vp_halo, nullptr, sp, vn, mu, nv, nmu, nspat, shift);
        ring[(vn % RING) * nt + tid] = vn < nv || halo ? cds_load(a.df + shift, base0 + vn * plane) : z;
        __syncthreads();
        const cds* cur = ring + (v % RING) * nt;
        const cds my_df = cur[tid];
        const int row_vms = ((sp * nv + v) * nmu + mu) * ns + s;
        const ds* c_upar_row = a.s_upar_tab + (((sp * nv + v) * ns + s) * a.n_class + cls) * 9;
        const ds* c_t7_row = a.s_t7_tab + (row_vms * a.n_class + cls) * 9;

        DsAcc rx, ry;
        rx.init();
        ry.init();
        #pragma unroll
        for (int i = 0; i < TAP_HI - TAP_LO; ++i) {
            const int src = tap[i];
            if (src >= 0) {
                const ds c_upar = ds_ldg(&c_upar_row[TAP_LO + i]);
                const ds c_t7 = ds_ldg(&c_t7_row[TAP_LO + i]);
                cds v_df, v_gy;
                if (!(src & TAP_OFFKX)) {
                    v_df = cur[src];
                    v_gy = sm_gy[src];
                } else {
                    const int sidx = src & (TAP_OFFKX - 1);
                    v_df = cds_load(a.df, field - spatial + sidx);
                    const ds bes_src = ds_ldg(&bessel_mu[sidx]);
                    const cds phi_src = cds_load(a.phi, sidx);
                    v_gy = {ds_mul(bes_src, phi_src.x), ds_mul(bes_src, phi_src.y)};
                }
                rx.fma(v_df.x, c_upar);
                ry.fma(v_df.y, c_upar);
                rx.fma(v_gy.x, c_t7);
                ry.fma(v_gy.y, c_t7);
                rx.renorm();
                ry.renorm();
            }
        }

        // vpar stencil on this thread's own ring entries
        {
            const cds q0 = ring[((v + RING - 2) % RING) * nt + tid];
            const cds q1 = ring[((v + RING - 1) % RING) * nt + tid];
            const cds q3 = ring[((v + 1) % RING) * nt + tid];
            const cds q4 = ring[((v + 2) % RING) * nt + tid];
            ds c;
            c = ds_ldg(&w[0]); rx.fma(q0.x, c); ry.fma(q0.y, c);
            c = ds_ldg(&w[1]); rx.fma(q1.x, c); ry.fma(q1.y, c);
            c = ds_ldg(&w[2]); rx.fma(my_df.x, c); ry.fma(my_df.y, c);
            c = ds_ldg(&w[3]); rx.fma(q3.x, c); ry.fma(q3.y, c);
            c = ds_ldg(&w[4]); rx.fma(q4.x, c); ry.fma(q4.y, c);
            if constexpr (COLL) {
                // shifts (dv, dmu) in collisions._SHIFTS order; mu neighbours come from global memory
                const int cstride = nv * nmu * ns;
                const ds* cs = a.coll + ((sp * 9 * nv + v) * nmu + mu) * ns + s;
                c = ds_ldg(&cs[0]); rx.fma(my_df.x, c); ry.fma(my_df.y, c);
                c = ds_ldg(&cs[cstride]); rx.fma(q3.x, c); ry.fma(q3.y, c);
                c = ds_ldg(&cs[2 * cstride]); rx.fma(q1.x, c); ry.fma(q1.y, c);
                #pragma unroll
                for (int k = 3; k < 9; ++k) {
                    const int dm = k < 5 ? (k == 3 ? 1 : -1) : (k < 7 ? 1 : -1);
                    const int dv = k < 5 ? 0 : ((k & 1) ? 1 : -1);
                    const int vv = v + dv, mm = mu + dm;
                    const bool in = vv >= 0 && vv < nv && mm >= 0 && mm < nmu;
                    ptrdiff_t shift = 0;
                    if (in || (HALO && halo_shift(a.df, a.vp_halo, a.mu_halo, sp, vv, mm, nv, nmu, nspat, shift))) {
                        const cds f = cds_load(a.df + shift, ((sp * nv + vv) * nmu + mm) * nspat + spatial);
                        c = ds_ldg(&cs[k * cstride]);
                        rx.fma(f.x, c);
                        ry.fma(f.y, c);
                    }
                }
            }
        }
        rx.renorm();
        ry.renorm();

        const ds kdotvd = ds_fma(ds_ldg(&a.drift_y[row_vms]), ky_val, ds_mul(ds_ldg(&a.drift_x[row_vms]), kx_val));
        const ds drive_c = ds_fma(ds_neg(ds_ldg(&a.drive_b[row_vms])), kdotvd, ds_ldg(&a.drive_a[row_vms * nky + ky]));
        rx.fma(kdotvd, my_df.y);
        ry.fma(ds_neg(kdotvd), my_df.x);
        rx.fma(hyper_val, my_df.x);
        ry.fma(hyper_val, my_df.y);
        rx.fma(ds_neg(drive_c), my_gyro.y);
        ry.fma(drive_c, my_gyro.x);
        double2 kk = make_double2(ds_to_d(rx.fin()), ds_to_d(ry.fin()));
        if (!live) continue;
        if (!PLANE && a.acc_out == nullptr) {
            a.rhs_out[field] = kk;
            continue;
        }
        a.extra.add<PLANE>(field, nl, kk.x, kk.y);
        const double2 q = __ldg(&a.acc_in[field]);
        a.acc_out[field] = make_double2(q.x + c_acc * kk.x, q.y + c_acc * kk.y);
        if (a.stage_out) {
            const double2 p = __ldg(&a.prev[field]);
            a.stage_out[field] = make_double2(p.x + c_stage * kk.x, p.y + c_stage * kk.y);
        }
    }
}

template <int VCH, bool COLL, bool HALO>
static cudaError_t launch_ds(const LinearRhsDsArgs& a, cudaStream_t stream) {
    const int nt = a.ns * a.ky_tile;
    const int blocks = a.nsp * a.nmu * a.nkx * ((a.nv + VCH - 1) / VCH) * ((a.nky + a.ky_tile - 1) / a.ky_tile);
    const size_t smem = (RING + 1) * (size_t)nt * sizeof(cds);
    auto kernel = a.extra.plane ? linear_rhs_ds_kernel<VCH, COLL, HALO, true>
                                : linear_rhs_ds_kernel<VCH, COLL, HALO, false>;
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) return e;
    kernel<<<blocks, nt, smem, stream>>>(a);
    return cudaGetLastError();
}

template <bool COLL, bool HALO>
static cudaError_t launch_ds_vch(const LinearRhsDsArgs& a, cudaStream_t stream) {
    return a.nv % 32 == 0 ? launch_ds<32, COLL, HALO>(a, stream)
         : a.nv % 16 == 0 ? launch_ds<16, COLL, HALO>(a, stream)
         :                  launch_ds<8, COLL, HALO>(a, stream);
}

#define DS_TABLE_ARGS                                       \
    xla_ffi::Buffer<xla_ffi::DataType::C128> df,            \
    xla_ffi::Buffer<xla_ffi::DataType::C128> phi,           \
    xla_ffi::Buffer<xla_ffi::DataType::F32>  bessel,        \
    xla_ffi::Buffer<xla_ffi::DataType::F32>  s_upar_tab,    \
    xla_ffi::Buffer<xla_ffi::DataType::F32>  s_t7_tab,      \
    xla_ffi::Buffer<xla_ffi::DataType::S32>  par_class,     \
    xla_ffi::Buffer<xla_ffi::DataType::S32>  packed_maps,   \
    xla_ffi::Buffer<xla_ffi::DataType::F32>  wvp,           \
    xla_ffi::Buffer<xla_ffi::DataType::F32>  drift_x,       \
    xla_ffi::Buffer<xla_ffi::DataType::F32>  drift_y,       \
    xla_ffi::Buffer<xla_ffi::DataType::F32>  drive_a,       \
    xla_ffi::Buffer<xla_ffi::DataType::F32>  drive_b,       \
    xla_ffi::Buffer<xla_ffi::DataType::F32>  hyper,         \
    xla_ffi::Buffer<xla_ffi::DataType::F32>  kx_vals,       \
    xla_ffi::Buffer<xla_ffi::DataType::F32>  ky_vals,       \
    xla_ffi::Buffer<xla_ffi::DataType::F32>  coll

#define DS_TABLE_FILL(a, n, i)                                \
    a.df = batch_at<const double2>(df, n, i);                 \
    a.phi = batch_at<const double2>(phi, n, i);               \
    a.bessel = batch_at<const ds>(bessel, n, i);              \
    a.s_upar_tab = batch_at<const ds>(s_upar_tab, n, i);      \
    a.s_t7_tab = batch_at<const ds>(s_t7_tab, n, i);          \
    a.par_class = batch_at<const int>(par_class, n, i);       \
    a.packed_maps = batch_at<const int2>(packed_maps, n, i);  \
    a.wvp = batch_at<const ds>(wvp, n, i);                    \
    a.drift_x = batch_at<const ds>(drift_x, n, i);            \
    a.drift_y = batch_at<const ds>(drift_y, n, i);            \
    a.drive_a = batch_at<const ds>(drive_a, n, i);            \
    a.drive_b = batch_at<const ds>(drive_b, n, i);            \
    a.hyper = batch_at<const ds>(hyper, n, i);                \
    a.kx_vals = batch_at<const ds>(kx_vals, n, i);            \
    a.ky_vals = batch_at<const ds>(ky_vals, n, i);            \
    a.coll = batch_at<const ds>(coll, n, i)

#define DS_HALO_FILL(a, n, i)                                                       \
    a.vp_halo = has_vp_halo ? batch_at<const double2>(vp_halo, n, i) : nullptr;     \
    a.mu_halo = has_mu_halo ? batch_at<const double2>(mu_halo, n, i) : nullptr

static xla_ffi::Error run_ds(LinearRhsDsArgs& a, int nsp, int nv, int nmu, int ns, int nkx, int nky,
                             int n_class, int has_coll, cudaStream_t stream) {
    if (ns <= 0 || nky <= 0 || ns > MAX_THREADS)
        return xla_ffi::Error(XLA_FFI_Error_Code_INVALID_ARGUMENT, "linear_rhs_ds: needs 0 < ns <= 576 and nky > 0");
    if ((long long)nsp * nv * nmu * ns * nkx * nky >= (1LL << 31))
        return xla_ffi::Error(XLA_FFI_Error_Code_INVALID_ARGUMENT,
                              "linear_rhs_ds: grid too large for 32-bit indices");
    a.nsp = nsp; a.nv = nv; a.nmu = nmu; a.ns = ns; a.nkx = nkx; a.nky = nky; a.n_class = n_class;
    // Each ky column needs all ns lanes in the same block.
    const int capacity = MAX_THREADS / ns;
    const int n_tiles = (nky + capacity - 1) / capacity;
    a.ky_tile = (nky + n_tiles - 1) / n_tiles;
    const bool halo = a.vp_halo != nullptr || a.mu_halo != nullptr;
    const cudaError_t err = has_coll ? (halo ? launch_ds_vch<true, true>(a, stream) : launch_ds_vch<true, false>(a, stream))
                                     : (halo ? launch_ds_vch<false, true>(a, stream) : launch_ds_vch<false, false>(a, stream));
    if (err != cudaSuccess)
        return xla_ffi::Error(XLA_FFI_Error_Code_INTERNAL, cudaGetErrorString(err));
    return xla_ffi::Error::Success();
}

xla_ffi::Error LinearRhsDsImpl(
    cudaStream_t stream,
    DS_TABLE_ARGS,
    xla_ffi::Buffer<xla_ffi::DataType::C128> vp_halo,
    xla_ffi::Buffer<xla_ffi::DataType::C128> mu_halo,
    xla_ffi::Result<xla_ffi::Buffer<xla_ffi::DataType::C128>> rhs_out,
    int32_t nsp, int32_t nv, int32_t nmu, int32_t ns, int32_t nkx, int32_t nky, int32_t n_class,
    int32_t has_coll, int32_t has_vp_halo, int32_t has_mu_halo)
{
    const int64_t n = batch_count(*rhs_out, (int64_t)nsp * nv * nmu * ns * nkx * nky);
    for (int64_t i = 0; i < n; ++i) {
        LinearRhsDsArgs a{};
        DS_TABLE_FILL(a, n, i);
        a.rhs_out = batch_at<double2>(*rhs_out, n, i);
        DS_HALO_FILL(a, n, i);
        const xla_ffi::Error e = run_ds(a, nsp, nv, nmu, ns, nkx, nky, n_class, has_coll, stream);
        if (e.failure()) return e;
    }
    return xla_ffi::Error::Success();
}

xla_ffi::Error LinearRhsDsRkImpl(
    cudaStream_t stream,
    DS_TABLE_ARGS,
    xla_ffi::Buffer<xla_ffi::DataType::C128> prev,
    xla_ffi::Buffer<xla_ffi::DataType::C128> acc_in,
    xla_ffi::Buffer<xla_ffi::DataType::C128> extra,
    xla_ffi::Buffer<xla_ffi::DataType::C64> plane,
    xla_ffi::Buffer<xla_ffi::DataType::F64>  coef,
    xla_ffi::Buffer<xla_ffi::DataType::C128> vp_halo,
    xla_ffi::Buffer<xla_ffi::DataType::C128> mu_halo,
    xla_ffi::Result<xla_ffi::Buffer<xla_ffi::DataType::C128>> acc_out,
    xla_ffi::Result<xla_ffi::Buffer<xla_ffi::DataType::C128>> stage_out,
    int32_t nsp, int32_t nv, int32_t nmu, int32_t ns, int32_t nkx, int32_t nky, int32_t n_class,
    int32_t has_coll, int32_t has_extra, double plane_scale, int32_t has_stage,
    int32_t has_vp_halo, int32_t has_mu_halo)
{
    const int64_t n = batch_count(*acc_out, (int64_t)nsp * nv * nmu * ns * nkx * nky);
    for (int64_t i = 0; i < n; ++i) {
        LinearRhsDsArgs a{};
        DS_TABLE_FILL(a, n, i);
        a.prev = batch_at<const double2>(prev, n, i);
        a.acc_in = batch_at<const double2>(acc_in, n, i);
        a.extra = {has_extra ? batch_at<const double2>(extra, n, i) : nullptr,
                   plane_scale ? batch_at<const float2>(plane, n, i) : nullptr, plane_scale};
        a.coef = batch_at<const double>(coef, n, i);
        a.acc_out = batch_at<double2>(*acc_out, n, i);
        a.stage_out = has_stage ? batch_at<double2>(*stage_out, n, i) : nullptr;
        DS_HALO_FILL(a, n, i);
        const xla_ffi::Error e = run_ds(a, nsp, nv, nmu, ns, nkx, nky, n_class, has_coll, stream);
        if (e.failure()) return e;
    }
    return xla_ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    linear_rhs_ds_ffi, LinearRhsDsImpl,
    xla_ffi::Ffi::Bind()
        .Ctx<xla_ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::C128>>() // df
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::C128>>() // phi
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // bessel
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // s_upar_tab
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // s_t7_tab
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::S32>>()  // par_class
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::S32>>()  // packed_maps
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // wvp
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // drift_x
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // drift_y
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // drive_a
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // drive_b
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // hyper
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // kx_vals
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // ky_vals
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // coll
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::C128>>() // vp_halo
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::C128>>() // mu_halo
        .Ret<xla_ffi::Buffer<xla_ffi::DataType::C128>>() // rhs_out
        .Attr<int32_t>("nsp")
        .Attr<int32_t>("nv")
        .Attr<int32_t>("nmu")
        .Attr<int32_t>("ns")
        .Attr<int32_t>("nkx")
        .Attr<int32_t>("nky")
        .Attr<int32_t>("n_class")
        .Attr<int32_t>("has_coll")
        .Attr<int32_t>("has_vp_halo")
        .Attr<int32_t>("has_mu_halo")
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    linear_rhs_ds_rk_ffi, LinearRhsDsRkImpl,
    xla_ffi::Ffi::Bind()
        .Ctx<xla_ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::C128>>() // df
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::C128>>() // phi
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // bessel
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // s_upar_tab
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // s_t7_tab
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::S32>>()  // par_class
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::S32>>()  // packed_maps
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // wvp
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // drift_x
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // drift_y
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // drive_a
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // drive_b
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // hyper
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // kx_vals
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // ky_vals
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F32>>()  // coll
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::C128>>() // prev
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::C128>>() // acc_in
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::C128>>() // extra
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::C64>>()  // plane
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F64>>()  // coef
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::C128>>() // vp_halo
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::C128>>() // mu_halo
        .Ret<xla_ffi::Buffer<xla_ffi::DataType::C128>>() // acc_out
        .Ret<xla_ffi::Buffer<xla_ffi::DataType::C128>>() // stage_out
        .Attr<int32_t>("nsp")
        .Attr<int32_t>("nv")
        .Attr<int32_t>("nmu")
        .Attr<int32_t>("ns")
        .Attr<int32_t>("nkx")
        .Attr<int32_t>("nky")
        .Attr<int32_t>("n_class")
        .Attr<int32_t>("has_coll")
        .Attr<int32_t>("has_extra")
        .Attr<double>("plane_scale")
        .Attr<int32_t>("has_stage")
        .Attr<int32_t>("has_vp_halo")
        .Attr<int32_t>("has_mu_halo")
);
