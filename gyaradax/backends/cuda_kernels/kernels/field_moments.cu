#include "layout.cuh"
#include <gyaradax/execution/launch.cuh>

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

namespace {
ffi::Error moments(Submit& submit, ffi::RemainingArgs args, ffi::RemainingRets rets, ffi::Dictionary attrs) {
    Layout layout{args, rets, attrs};
    const int rows = layout.integer(attr::n_rows), spatial = layout.integer(attr::n_spatial),
              chunks = layout.integer(attr::n_chunks), nw = layout.integer(attr::n_w);
    const bool physical = layout.integer(attr::use_g2f);
    if (rows < 1 || spatial < 1 || chunks < 1 || (nw != 1 && nw != 2))
        return ffi::Error::InvalidArgument("invalid field moment dimensions");
    layout.set_batch(chunks, nw, spatial);
    auto g = layout.input<double2>();
    auto w0 = layout.input<double>(), w1 = layout.input<double>(), g2f = layout.input<double>();
    auto apar = layout.input<double2>();
    auto out = layout.output();
    if (!layout.complete()) return ffi::Error::InvalidArgument("invalid field moment arguments");

    const int rows_per_chunk = divide_up(rows, chunks);
    Launch launch{dim3(MomentTile::count(spatial), chunks), MomentTile::threads};
    auto kernel = nw == 2
        ? (physical ? field_moments_kernel<2, true> : field_moments_kernel<2, false>)
        : (physical ? field_moments_kernel<1, true> : field_moments_kernel<1, false>);
    submit = batched(layout.batch, [=](cudaStream_t stream, Buffers b, int64_t i) {
        return launch.submit(stream, kernel, g(b, i), w0(b, i), w1(b, i), g2f(b, i), apar(b, i),
                             out(b, i), rows, spatial, rows_per_chunk);
    });
    return ffi::Error::Success();
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(field_moments_ffi_initialize, initialize<moments>, bind_initialize());
