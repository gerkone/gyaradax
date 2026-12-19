#include "stencil_ffi.cuh"
#include <gyaradax/execution/launch.cuh>

#include "radius_batch.cuh"
#include <gyaradax/ops/distribution.cuh>
#include <gyaradax/execution/native/velocity.cuh>

using namespace stencil;

// partial field moments sum_r w_k[r, x] * f[r, x] over a chunk of (sp, v, mu) rows, f = g + g2f*apar if G2F

template <int NW, bool G2F>
__global__ __launch_bounds__(MomentTile::threads)
void field_moments_kernel(
    const double2* __restrict__ g,        // (n_rows, n_spatial)
    const double*  __restrict__ w0,       // (n_rows, n_spatial)
    const double*  __restrict__ w1,       // (n_rows, n_spatial), NW == 2
    const double*  __restrict__ g2f,      // (n_rows, n_spatial), G2F
    const double2* __restrict__ apar,     // (n_spatial,), G2F
    double2*       __restrict__ partial,  // (n_chunks, NW, n_spatial)
    int n_rows, int n_spatial, int rows_per_chunk
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= n_spatial) return;
    const int chunk = blockIdx.y;
    const int r0 = chunk * rows_per_chunk;
    const int r1 = min(r0 + rows_per_chunk, n_rows);
    const double2 a = G2F ? __ldg(&apar[x]) : make_double2(0.0, 0.0);

    double acc0_r = 0.0, acc0_i = 0.0, acc1_r = 0.0, acc1_i = 0.0;
    for (int r = r0; r < r1; ++r) {
        const size_t idx = (size_t)r * n_spatial + x;
        double2 f = __ldg(&g[idx]);
        if (G2F) {
            const double c = __ldg(&g2f[idx]);
            f = reconstruct(Mixed{f}, c, a).data;
        }
        const double c0 = __ldg(&w0[idx]);
        acc0_r += c0 * f.x;
        acc0_i += c0 * f.y;
        if (NW > 1) {
            const double c1 = __ldg(&w1[idx]);
            acc1_r += c1 * f.x;
            acc1_i += c1 * f.y;
        }
    }
    partial[((size_t)chunk * NW) * n_spatial + x] = make_double2(acc0_r, acc0_i);
    if (NW > 1) partial[((size_t)chunk * NW + 1) * n_spatial + x] = make_double2(acc1_r, acc1_i);
}

extern "C" int gyaradax_moment_chunks(int rows, int spatial) {
    return MomentTile::chunks(rows, spatial);
}

// ── FFI Implementation ──────────────────────────────────────────────────────

ffi::Error FieldMomentsImpl(
    cudaStream_t stream,
    Complex g,
    Real w0,
    Real w1,
    Real g2f,
    Complex apar,
    ffi::Result<Complex> partial,
    I32<attr::n_rows> n_rows, I32<attr::n_spatial> n_spatial, I32<attr::n_chunks> n_chunks,
    I32<attr::n_w> n_w, I32<attr::use_g2f> use_g2f
) {
    const int rows_per_chunk = divide_up(*n_rows, *n_chunks);
    Launch launch{dim3(MomentTile::count(*n_spatial), *n_chunks), MomentTile::threads};

    auto kernel = *n_w == 2
        ? (*use_g2f ? field_moments_kernel<2, true> : field_moments_kernel<2, false>)
        : (*use_g2f ? field_moments_kernel<1, true> : field_moments_kernel<1, false>);
    const int64_t n = batch_count(*partial, *n_chunks, *n_w, *n_spatial);
    for (int64_t i = 0; i < n; ++i) {
        const double2* g_p = batch_at<const double2>(g, n, i);
        const double* w0_p = batch_at<const double>(w0, n, i);
        const double* w1_p = batch_at<const double>(w1, n, i);
        const double* g2f_p = batch_at<const double>(g2f, n, i);
        const double2* apar_p = batch_at<const double2>(apar, n, i);
        double2* out = batch_at<double2>(*partial, n, i);
        auto status = launch.submit(stream, kernel, g_p, w0_p, w1_p, g2f_p, apar_p, out,
                                    *n_rows, *n_spatial, rows_per_chunk);
        if (status != cudaSuccess) return launch_status(status);
    }
    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(field_moments_ffi, FieldMomentsImpl);
