#include "xla/ffi/api/ffi.h"
#include <cuda_runtime.h>

namespace {
namespace ffi = xla::ffi;
using Z = double2;
using Complex = ffi::Buffer<ffi::DataType::C128>;
using Real = ffi::Buffer<ffi::DataType::F64>;
using Index = ffi::Buffer<ffi::DataType::S32>;

__device__ Z add(Z a, double c, Z b) {
    return {a.x + c * b.x, a.y + c * b.y};
}

// Contract G^T (t + Z psi) and R L q at a fixed (s,k). The surface
// corrections U^T and U remain outside these local contractions.
__global__ void sbp_fields(const Z *q, const Z *t, const Z *psi, const double *response,
                           const double *gyro, const double *magnetic, const double *inverse,
                           const double *curvature, const int *links, Z *dual, Z *projected, int ns,
                           int nk, int nm) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, stride = ns * nk;
    if (j >= stride) return;
    int k = j % nk, s = j / nk;
    int link = links[(s >= ns / 2) * nk + k];
    int neighbour[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        int l = s + (d < 2 ? d - 2 : d - 1);
        // Missing taps have zero weight. Map them to the receiving point.
        if (l >= 0 && l < ns)
            neighbour[d] = l * nk + k;
        else
            neighbour[d] = link < 0 ? j : (l < 0 ? l + ns : l - ns) * nk + link;
    }
    Z a{}, b{}, c{}, e{};
    for (int m = 0; m < nm; ++m) {
        int off = m * stride, i = off + j;
        Z z = add(t[i], response[i], psi[i]);
        a = add(a, gyro[i], z);
        if (magnetic) b = add(b, magnetic[i], z);
        Z x = q[i], rate{};
        const double *w = curvature + 4 * ((size_t(link >= 0) * nm + m) * ns + s);
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            Z y = q[off + neighbour[d]];
            rate = add(rate, w[d], {y.x - x.x, y.y - x.y});
        }
        c = add(c, inverse[i], rate);
        if (magnetic) e = add(e, inverse[size_t(nm) * stride + i], rate);
    }
    dual[j] = a;
    projected[j] = c;
    if (magnetic) {
        dual[stride + j] = b;
        projected[stride + j] = e;
    }
}

ffi::Error fields(cudaStream_t stream, Complex q, Complex t, Complex psi, Real response, Real gyro,
                  Real magnetic, Real inverse, Real curvature, Index links,
                  ffi::Result<Complex> dual, ffi::Result<Complex> projected) {
    auto shape = dual->dimensions();
    if (shape.size() != 4) return ffi::Error::InvalidArgument("invalid SBP field dimensions");
    size_t ns = shape[1], nk = size_t(shape[2]) * shape[3], n = q.element_count();
    size_t components = magnetic.element_count() ? 2 : 1;
    if (ns < 5 || nk == 0 || !n || n > INT_MAX || n % (ns * nk) || shape[0] != components ||
        projected->element_count() != dual->element_count() || t.element_count() != n ||
        psi.element_count() != n || response.element_count() != n || gyro.element_count() != n ||
        magnetic.element_count() != (components - 1) * n ||
        inverse.element_count() != components * n || curvature.element_count() != 8 * (n / nk) ||
        links.element_count() != 2 * nk)
        return ffi::Error::InvalidArgument("inconsistent SBP field buffers");
    auto z = [](Complex buf) { return reinterpret_cast<Z *>(buf.untyped_data()); };
    dim3 grid((ns * nk + 127) / 128);
    sbp_fields<<<grid, 128, 0, stream>>>(
        z(q), z(t), z(psi), response.typed_data(), gyro.typed_data(),
        components == 2 ? magnetic.typed_data() : nullptr, inverse.typed_data(),
        curvature.typed_data(), links.typed_data(), z(*dual), z(*projected), ns, nk, n / (ns * nk));
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(sbp_fields_ffi, fields,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<Complex>()
                                  .Arg<Complex>()
                                  .Arg<Complex>()
                                  .Arg<Real>()
                                  .Arg<Real>()
                                  .Arg<Real>()
                                  .Arg<Real>()
                                  .Arg<Real>()
                                  .Arg<Index>()
                                  .Ret<Complex>()
                                  .Ret<Complex>());
