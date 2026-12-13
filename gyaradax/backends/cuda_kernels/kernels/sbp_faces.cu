#include "xla/ffi/api/ffi.h"
#include <algorithm>
#include <cuda_runtime.h>

namespace {
namespace ffi = xla::ffi;
using Z = double2;
using Complex = ffi::Buffer<ffi::DataType::C128>;
using Real = ffi::Buffer<ffi::DataType::F64>;
using Index = ffi::Buffer<ffi::DataType::S32>;

struct Faces {
    const Z *g, *psi, *apar;
    const double *skin, *amplitude, *maxwell, *trace, *basis, *core;
    const int *slots;
    Z *x, *y;
    int na, nv, nm, ns, nk, width, rank, dim, nf;
    bool paired;
};

__device__ Z add(Z x, double c, Z y) {
    return {x.x + c * y.x, x.y + c * y.y};
}

// Project directly into the active open slots. A lane owns one Fourier
// point and a pair of basis columns (one pass for either physical field rank).
__global__ void sbp_trace(Faces p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x, side = blockIdx.y, av = blockIdx.z;
    if (k >= p.nk) return;
    int slot = p.slots[side * p.nk + k], a = av / p.nv;
    if (slot < 0) return;
    size_t b = (size_t(slot) * p.na + a) * p.nm * p.rank;
    size_t dest = (size_t(slot) * p.na * p.nv + av) * p.rank;
    for (int r = 0; r < p.rank; r += 2) {
        Z lo{}, hi{};
        for (int m = 0; m < p.nm; ++m) {
            Z value{};
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                if (t >= p.width) break;
                int s = side ? p.ns - 1 - t : t;
                int c = (av * p.nm + m) * p.ns + s;
                size_t i = size_t(c) * p.nk + k;
                int u = ((a * p.nm + m) * p.ns + s) * p.nk + k;
                Z physical = p.g[i];
                if (p.skin) physical = add(physical, p.skin[i], p.apar[s * p.nk + k]);
                value =
                    add(value, p.trace[t] * p.amplitude[c], add(physical, p.maxwell[c], p.psi[u]));
            }
            lo = add(lo, p.basis[b + m * p.rank + r], value);
            if (r + 1 < p.rank) hi = add(hi, p.basis[b + m * p.rank + r + 1], value);
        }
        p.x[dest + r] = lo;
        if (r + 1 < p.rank) p.x[dest + r + 1] = hi;
    }
}

// Map a half-grid index to the corresponding upper or lower velocity node.
__device__ int mirror_index(int i, int half, int full, int rank, bool upper) {
    int a = i / half, j = i % half;
    return a * full + (upper ? full - half + j : half - rank - j / rank * rank + j % rank);
}

// The core is stored with its output index contiguous. Each lane contracts
// one row. Share the even/odd input pairs across the rows of this tile.
__global__ void sbp_characteristics(Faces p) {
    int slot = blockIdx.x;
    int lane = threadIdx.x, full = p.nv * p.rank, half = (p.nv / 2) * p.rank;
    const Z *x = p.x + size_t(slot) * p.na * full;
    const double *mat = p.core + size_t(slot) * (p.paired ? 2 : 1) * p.dim * p.dim;
    if (p.paired && p.nv % 2) {
        for (int j = lane; j < p.na * p.rank; j += blockDim.x) {
            int centre = j / p.rank * full + half + j % p.rank;
            p.y[size_t(centre) * p.nf + slot] = {};
        }
    }
    __shared__ Z even[128], odd[128];
    for (int base = 0; base < p.dim; base += blockDim.x) {
        int row = base + lane;
        Z u{}, v{};
        for (int start = 0; start < p.dim; start += blockDim.x) {
            int i = start + lane;
            if (i < p.dim) {
                if (p.paired) {
                    Z hi = x[mirror_index(i, half, full, p.rank, true)];
                    Z lo = x[mirror_index(i, half, full, p.rank, false)];
                    even[lane] = add(hi, 1, lo);
                    odd[lane] = add(hi, -1, lo);
                } else {
                    even[lane] = x[i];
                }
            }
            __syncthreads();
            if (row < p.dim) {
                int count = min(int(blockDim.x), p.dim - start);
#pragma unroll 4
                for (int j = 0; j < count; ++j) {
                    size_t pos = size_t(start + j) * p.dim + row;
                    u = add(u, mat[pos], even[j]);
                    if (p.paired) v = add(v, mat[size_t(p.dim) * p.dim + pos], odd[j]);
                }
            }
            __syncthreads();
        }
        if (row >= p.dim) continue;
        if (p.paired) {
            int hi = mirror_index(row, half, full, p.rank, true);
            int lo = mirror_index(row, half, full, p.rank, false);
            p.y[size_t(hi) * p.nf + slot] = add({}, .5, add(u, 1, v));
            p.y[size_t(lo) * p.nf + slot] = add({}, .5, add(u, -1, v));
        } else {
            p.y[size_t(row) * p.nf + slot] = u;
        }
    }
}

ffi::Error faces(cudaStream_t stream, Complex g, Complex psi, Complex apar, Real skin,
                 Real amplitude, Real maxwell, Real trace, Real basis, Real core, Index slots,
                 ffi::Result<Complex> x, ffi::Result<Complex> y) {
    auto shape = g.dimensions();
    if (shape.size() != 6 || basis.dimensions().size() != 4)
        return ffi::Error::InvalidArgument("invalid SBP face dimensions");
    int na = shape[0], nv = shape[1], nm = shape[2], ns = shape[3], width = trace.element_count();
    size_t nk = size_t(shape[4]) * shape[5], av = size_t(na) * nv, cells = av * nm * ns;
    int rank = basis.dimensions()[3];
    size_t nf = basis.dimensions()[0];
    bool paired = core.dimensions().size() == 4;
    size_t dim = size_t(na) * (paired ? nv / 2 : nv) * rank;
    if (av == 0 || av > 65535 || nm < 1 || ns < 2 * width || (width != 2 && width != 3) ||
        nk == 0 || nk > INT_MAX / 2 || cells > INT_MAX || cells / nv * nk > INT_MAX || rank < 1 ||
        rank > nm || nf == 0 || nf > 2 * nk || basis.element_count() != nf * na * nm * rank ||
        core.element_count() != nf * (paired ? 2 : 1) * dim * dim ||
        psi.element_count() != cells / nv * nk ||
        (skin.element_count() &&
         (skin.element_count() != g.element_count() || apar.element_count() != ns * nk)) ||
        amplitude.element_count() != cells || maxwell.element_count() != cells ||
        slots.element_count() != 2 * nk || x->element_count() != nf * av * rank ||
        y->element_count() != x->element_count())
        return ffi::Error::InvalidArgument("inconsistent SBP face buffers");
    auto z = [](Complex buf) { return reinterpret_cast<Z *>(buf.untyped_data()); };
    Faces p{z(g),
            z(psi),
            z(apar),
            skin.element_count() ? skin.typed_data() : nullptr,
            amplitude.typed_data(),
            maxwell.typed_data(),
            trace.typed_data(),
            basis.typed_data(),
            core.typed_data(),
            slots.typed_data(),
            z(*x),
            z(*y),
            na,
            nv,
            nm,
            ns,
            int(nk),
            width,
            rank,
            int(dim),
            int(nf),
            paired};
    // A single-ky slice can pad its core to the maximum open count over ky.
    // No Fourier lane owns these slots, but the dense core still reads them.
    if (shape[5] == 1) {
        auto status = cudaMemsetAsync(p.x, 0, x->element_count() * sizeof(Z), stream);
        if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    }
    dim3 grid((nk + 127) / 128, 2, av);
    sbp_trace<<<grid, 128, 0, stream>>>(p);
    int threads = std::clamp((p.dim + 31) / 32 * 32, 32, 128);
    sbp_characteristics<<<nf, threads, 0, stream>>>(p);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(sbp_faces_ffi, faces,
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
                                  .Arg<Real>()
                                  .Arg<Index>()
                                  .Ret<Complex>()
                                  .Ret<Complex>());
