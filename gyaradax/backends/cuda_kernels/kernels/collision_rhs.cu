#include "stencil_ffi.cuh"
#include <gyaradax/ops/native/tables.cuh>

#include "radius_batch.cuh"
#include <gyaradax/execution/native/shard_halo.cuh>

using namespace stencil;

constexpr int COLL_VCH = 4;

template <bool HALO>
__global__ __launch_bounds__(256) void collision_rhs_kernel(
    const double2* __restrict__ df,       // (nsp, nv, nmu, ns, nkx, nky)
    const double* __restrict__ stencil,   // (nsp, 9, nv, nmu, ns)
    const double2* __restrict__ vp_halo,  // sharded blocks: shard_halo.cuh layouts, else null
    const double2* __restrict__ mu_halo,
    double2* __restrict__ out,
    int nv, int nmu, int ns, int nxy)
{
    // one thread per (sp, mu, vpar chunk, spatial); the chunk's (vpar, mu) neighbourhood is loaded once
    const int nspat = ns * nxy;
    const int spatial = blockIdx.x * blockDim.x + threadIdx.x;
    if (spatial >= nspat) return;
    const int vch = blockIdx.y;
    const int mu = blockIdx.z % nmu;
    const int sp = blockIdx.z / nmu;
    const int s = spatial / nxy;
    const int v0 = vch * COLL_VCH;
    const size_t plane = (size_t)nmu * nspat;
    const double2* f_sp = df + (size_t)sp * nv * plane + spatial;
    const double* st = stencil + (size_t)sp * collision_width * nv * nmu * ns + (size_t)mu * ns + s;
    const size_t cstride = (size_t)nv * nmu * ns;
    const double2 z = make_double2(0.0, 0.0);
    double2 w[COLL_VCH + 2][3];
    #pragma unroll
    for (int i = 0; i < COLL_VCH + 2; ++i) {
        const int v = v0 - 1 + i;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int m = mu - 1 + j;
            const bool inside = v >= 0 && v < nv && m >= 0 && m < nmu;
            w[i][j] = inside ? __ldg(&f_sp[(size_t)v * plane + (size_t)m * nspat]) : z;
            ptrdiff_t shift;
            if (HALO && !inside
                && halo_shift(df, vp_halo, mu_halo, sp, v, m, nv, nmu, nspat, shift))
                w[i][j] = __ldg(f_sp + (ptrdiff_t)v * (ptrdiff_t)plane + (ptrdiff_t)m * nspat + shift);
        }
    }
    #pragma unroll
    for (int i = 0; i < COLL_VCH; ++i) {
        const int v = v0 + i;
        if (v >= nv) break;
        const double* c = st + (size_t)v * nmu * ns;
        double2 acc = z;
        #pragma unroll
        for (int k = 0; k < collision_width; ++k) {
            const int2 delta = collision_shift(k);
            const double2 f = w[i + 1 + delta.x][1 + delta.y];
            const double ck = __ldg(&c[k * cstride]);
            acc.x += ck * f.x;
            acc.y += ck * f.y;
        }
        out[(size_t)sp * nv * plane + (size_t)v * plane + (size_t)mu * nspat + spatial] = acc;
    }
}

ffi::Error CollisionRhsImpl(
    cudaStream_t stream,
    Complex df,
    Real stencil,
    Complex vp_halo,
    Complex mu_halo,
    ffi::Result<Complex> out,
    I32<attr::nsp> nsp, I32<attr::nv> nv, I32<attr::nmu> nmu, I32<attr::ns> ns, I32<attr::nxy> nxy,
    I32<attr::has_vp_halo> has_vp_halo, I32<attr::has_mu_halo> has_mu_halo)
{
    const int threads = 256;
    const int nspat = (*ns) * (*nxy);
    const dim3 grid((nspat + threads - 1) / threads, (*nv + COLL_VCH - 1) / COLL_VCH,
                    (*nsp) * (*nmu));
    const int64_t n = batch_count(*out, *nsp, *nv, *nmu, *ns, *nxy);
    for (int64_t i = 0; i < n; ++i) {
        const double2* vh = *has_vp_halo ? batch_at<const double2>(vp_halo, n, i) : nullptr;
        const double2* mh = *has_mu_halo ? batch_at<const double2>(mu_halo, n, i) : nullptr;
        (vh != nullptr || mh != nullptr ? collision_rhs_kernel<true> : collision_rhs_kernel<false>)
            <<<grid, threads, 0, stream>>>(
                batch_at<const double2>(df, n, i), batch_at<const double>(stencil, n, i), vh, mh,
                batch_at<double2>(*out, n, i), *nv, *nmu, *ns, *nxy);
    }
    return launch_status(cudaGetLastError());
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(collision_rhs_ffi, CollisionRhsImpl);
