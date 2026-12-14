#include <algorithm>
#include "sbp.cuh"

namespace {
using namespace sbp;

struct FacesCfg {
    int width;
    int rank;
    bool has_skin;
};

template <FacesCfg Cfg> struct Trace {
    const Z *g, *psi;
    [[no_unique_address]] OptionalField<Cfg.has_skin, const Z *> apar;
    [[no_unique_address]] OptionalField<Cfg.has_skin, const double *> skin;
    const double *amplitude, *maxwell, *trace, *basis;
    const int *slots;
    Z *x;
    int na, nv, nm, ns, nk, rank;
};

struct Characteristics {
    const Z *x;
    const double *core;
    Z *y;
    int na, nv, rank, dim, nf;
};

template <FacesCfg Cfg> __global__ void sbp_trace(Trace<Cfg> p) {
    int k, side, av, a, r0 = 0;
    if constexpr (Cfg.rank > 0) {
        int v = blockIdx.x, kb = blockIdx.y;
        a = blockIdx.z / 2;
        side = blockIdx.z & 1;
        av = a * p.nv + v;
        k = kb * blockDim.x + threadIdx.x;
    } else {
        k = blockIdx.x * blockDim.x + threadIdx.x;
        side = blockIdx.y % 2;
        r0 = blockIdx.y / 2;
        av = blockIdx.z;
        a = av / p.nv;
    }
    if (k >= p.nk) return;
    int slot = __ldg(p.slots + side * p.nk + k);
    if (slot < 0) return;
    int rank = Cfg.rank > 0 ? Cfg.rank : p.rank;
    size_t b = (size_t(slot) * p.na + a) * p.nm * rank;
    size_t dest = (size_t(slot) * p.na * p.nv + av) * rank;
    constexpr int nr = Cfg.rank > 0 ? Cfg.rank : 1;
    Z projected[nr]{};
    for (int m = 0; m < p.nm; ++m) {
        Z value{};
#pragma unroll
        for (int t = 0; t < Cfg.width; ++t) {
            int s = side ? p.ns - 1 - t : t;
            int c = (av * p.nm + m) * p.ns + s;
            size_t i = size_t(c) * p.nk + k;
            int u = ((a * p.nm + m) * p.ns + s) * p.nk + k;
            Z physical = p.g[i];
            if constexpr (Cfg.has_skin)
                physical = axpy(physical, p.skin.value[i], __ldg(p.apar.value + s * p.nk + k));
            value = axpy(value, __ldg(p.trace + t) * __ldg(p.amplitude + c),
                         axpy(physical, __ldg(p.maxwell + c), __ldg(p.psi + u)));
        }
        if constexpr (Cfg.rank > 0) {
#pragma unroll
            for (int r = 0; r < Cfg.rank; ++r)
                projected[r] = axpy(projected[r], __ldg(p.basis + b + m * Cfg.rank + r), value);
        } else {
            projected[0] = axpy(projected[0], __ldg(p.basis + b + m * rank + r0), value);
        }
    }
    if constexpr (Cfg.rank > 0) {
#pragma unroll
        for (int r = 0; r < Cfg.rank; ++r)
            p.x[dest + r] = projected[r];
    } else {
        p.x[dest + r0] = projected[0];
    }
}

// map the reflected velocity pair without reversing the basis columns
__device__ int mirror_index(int i, int half, int full, int rank, bool upper) {
    int a = i / half, j = i % half;
    return a * full + (upper ? full - half + j : half - rank - j / rank * rank + j % rank);
}

template <bool Paired> __global__ void sbp_characteristics(Characteristics p) {
    int slot = blockIdx.x;
    int lane = threadIdx.x, full = p.nv * p.rank, half = (p.nv / 2) * p.rank;
    const Z *x = p.x + size_t(slot) * p.na * full;
    const double *mat = p.core + size_t(slot) * (Paired ? 2 : 1) * p.dim * p.dim;
    if constexpr (Paired) {
        if (p.nv % 2) {
            for (int j = lane; j < p.na * p.rank; j += blockDim.x) {
                int centre = j / p.rank * full + half + j % p.rank;
                p.y[size_t(centre) * p.nf + slot] = {};
            }
        }
    }
    __shared__ Z even[128];
    __shared__ OptionalField<Paired, Z[128]> odd;
    for (int base = 0; base < p.dim; base += blockDim.x) {
        int row = base + lane;
        Z u{};
        OptionalField<Paired, Z> v{};
        for (int start = 0; start < p.dim; start += blockDim.x) {
            int i = start + lane;
            if (i < p.dim) {
                if constexpr (Paired) {
                    Z hi = x[mirror_index(i, half, full, p.rank, true)];
                    Z lo = x[mirror_index(i, half, full, p.rank, false)];
                    even[lane] = axpy(hi, 1, lo);
                    odd.value[lane] = axpy(hi, -1, lo);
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
                    u = axpy(u, __ldg(mat + pos), even[j]);
                    if constexpr (Paired)
                        v.value = axpy(v.value, __ldg(mat + size_t(p.dim) * p.dim + pos),
                                       odd.value[j]);
                }
            }
            __syncthreads();
        }
        if (row >= p.dim) continue;
        if constexpr (Paired) {
            int hi = mirror_index(row, half, full, p.rank, true);
            int lo = mirror_index(row, half, full, p.rank, false);
            p.y[size_t(hi) * p.nf + slot] = axpy({}, .5, axpy(u, 1, v.value));
            p.y[size_t(lo) * p.nf + slot] = axpy({}, .5, axpy(u, -1, v.value));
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
    if (av == 0 || av > 65535 || nm < 1 || ns < 2 * width ||
        (width != 2 && width != 3 && width != 4) || nk == 0 || nk > INT_MAX / 2 ||
        cells > INT_MAX || cells / nv * nk > INT_MAX || rank < 1 || rank > nm || rank > 65535 / 2 ||
        nf == 0 || nf > 2 * nk || basis.element_count() != nf * na * nm * rank ||
        core.element_count() != nf * (paired ? 2 : 1) * dim * dim ||
        psi.element_count() != cells / nv * nk ||
        (skin.element_count() &&
         (skin.element_count() != g.element_count() || apar.element_count() != ns * nk)) ||
        amplitude.element_count() != cells || maxwell.element_count() != cells ||
        slots.element_count() != 2 * nk || x->element_count() != nf * av * rank ||
        y->element_count() != x->element_count())
        return ffi::Error::InvalidArgument("inconsistent SBP face buffers");
    // clear unused slots on padded single-ky slices
    if (shape[5] == 1) {
        auto status = cudaMemsetAsync(complex_data(*x), 0, x->element_count() * sizeof(Z), stream);
        if (status != cudaSuccess) return cuda_status(status);
    }
    int nk_blocks = (nk + 127) / 128;
    auto run = [&]<FacesCfg Cfg>() {
        Trace<Cfg> p{complex_data(g),
                     complex_data(psi),
                     {},
                     {},
                     amplitude.typed_data(),
                     maxwell.typed_data(),
                     trace.typed_data(),
                     basis.typed_data(),
                     slots.typed_data(),
                     complex_data(*x),
                     na,
                     nv,
                     nm,
                     ns,
                     int(nk),
                     rank};
        if constexpr (Cfg.has_skin) {
            p.apar.value = complex_data(apar);
            p.skin.value = skin.typed_data();
        }
        dim3 grid = Cfg.rank > 0 ? dim3(nv, nk_blocks, 2 * na) : dim3(nk_blocks, 2 * rank, av);
        sbp_trace<Cfg><<<grid, 128, 0, stream>>>(p);
    };
    auto dispatch_rank = [&]<int Width, int Rank>() {
        if (skin.element_count())
            run.template operator()<FacesCfg{Width, Rank, true}>();
        else
            run.template operator()<FacesCfg{Width, Rank, false}>();
    };
    auto dispatch = [&]<int Width>() {
        if (rank == 1 && nk_blocks <= 65535 && 2 * na <= 65535)
            dispatch_rank.template operator()<Width, 1>();
        else if (rank == 2 && nk_blocks <= 65535 && 2 * na <= 65535)
            dispatch_rank.template operator()<Width, 2>();
        else
            dispatch_rank.template operator()<Width, 0>();
    };
    switch (width) {
    case 2:
        dispatch.template operator()<2>();
        break;
    case 3:
        dispatch.template operator()<3>();
        break;
    case 4:
        dispatch.template operator()<4>();
        break;
    }
    Characteristics p{complex_data(*x), core.typed_data(), complex_data(*y), na, nv, rank, int(dim), int(nf)};
    int threads = std::clamp((p.dim + 31) / 32 * 32, 32, 128);
    if (paired)
        sbp_characteristics<true><<<nf, threads, 0, stream>>>(p);
    else
        sbp_characteristics<false><<<nf, threads, 0, stream>>>(p);
    return cuda_status(cudaGetLastError());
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
