#include "sbp.cuh"

namespace {
using namespace sbp;

struct FieldsCfg {
    bool curvature, magnetic;
};

struct Curvature {
    const Z *q;
    const double *inverse, *weights;
    const int *links;
    Z *projected;
};

template <FieldsCfg Cfg> struct Fields {
    const Z *t, *psi;
    const double *response, *gyro;
    [[no_unique_address]] OptionalField<Cfg.magnetic, const double *> magnetic;
    [[no_unique_address]] OptionalField<Cfg.curvature, Curvature> cur;
    Z *dual;
    int ns, nk, nm;
};

template <FieldsCfg Cfg> __global__ void sbp_fields(Fields<Cfg> p) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, stride = p.ns * p.nk;
    if (j >= stride) return;
    int s = j / p.nk;
    OptionalField<Cfg.curvature, int[4]> neighbour;
    OptionalField<Cfg.curvature, int> link;
    if constexpr (Cfg.curvature) {
        int k = j % p.nk;
        Chain chain{p.cur.value.links, p.ns, p.nk};
        link.value = chain.links[(s >= p.ns / 2) * p.nk + k];
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            int l = s + (d < 2 ? d - 2 : d - 1);
            int pos = chain.cell(l, k);
            neighbour.value[d] = pos < 0 ? j : pos;
        }
    }
    Z a{};
    OptionalField<Cfg.magnetic, Z> b{};
    OptionalField<Cfg.curvature, Z> c{};
    OptionalField<Cfg.curvature && Cfg.magnetic, Z> e{};
    for (int m = 0; m < p.nm; ++m) {
        int off = m * stride, i = off + j;
        Z z = axpy(p.t[i], p.response[i], p.psi[i]);
        a = axpy(a, p.gyro[i], z);
        if constexpr (Cfg.magnetic) b.value = axpy(b.value, p.magnetic.value[i], z);
        if constexpr (Cfg.curvature) {
            auto &cur = p.cur.value;
            Z x = cur.q[i], rate{};
            const double *w = cur.weights + 4 * ((size_t(link.value >= 0) * p.nm + m) * p.ns + s);
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                Z y = cur.q[off + neighbour.value[d]];
                rate = axpy(rate, w[d], {y.x - x.x, y.y - x.y});
            }
            c.value = axpy(c.value, cur.inverse[i], rate);
            if constexpr (Cfg.magnetic)
                e.value = axpy(e.value, cur.inverse[size_t(p.nm) * stride + i], rate);
        }
    }
    p.dual[j] = a;
    if constexpr (Cfg.magnetic) p.dual[stride + j] = b.value;
    if constexpr (Cfg.curvature) {
        p.cur.value.projected[j] = c.value;
        if constexpr (Cfg.magnetic) p.cur.value.projected[stride + j] = e.value;
    }
}

ffi::Error fields(cudaStream_t stream, Complex q, Complex t, Complex psi, Real response, Real gyro,
                  Real magnetic, Real inverse, Real curvature, Index links,
                  ffi::Result<Complex> dual, ffi::Result<Complex> projected) {
    auto shape = dual->dimensions();
    if (shape.size() != 4) return ffi::Error::InvalidArgument("invalid SBP field dimensions");
    size_t ns = shape[1], nk = size_t(shape[2]) * shape[3], n = t.element_count();
    bool cur = curvature.element_count() != 0;
    size_t components = magnetic.element_count() ? 2 : 1;
    if (ns < 5 || nk == 0 || !n || n > INT_MAX || n % (ns * nk) || shape[0] != components ||
        projected->element_count() != cur * dual->element_count() || q.element_count() != cur * n ||
        psi.element_count() != n || response.element_count() != n || gyro.element_count() != n ||
        magnetic.element_count() != (components - 1) * n ||
        inverse.element_count() != cur * components * n ||
        curvature.element_count() != cur * 8 * (n / nk) || links.element_count() != cur * 2 * nk)
        return ffi::Error::InvalidArgument("inconsistent SBP field buffers");
    dim3 grid((ns * nk + 127) / 128);
    auto run = [&]<FieldsCfg Cfg>() {
        Fields<Cfg> p{complex_data(t), complex_data(psi), response.typed_data(), gyro.typed_data(),
                      {}, {}, complex_data(*dual), int(ns), int(nk), int(n / (ns * nk))};
        if constexpr (Cfg.magnetic) p.magnetic.value = magnetic.typed_data();
        if constexpr (Cfg.curvature)
            p.cur.value = {complex_data(q), inverse.typed_data(), curvature.typed_data(), links.typed_data(),
                           complex_data(*projected)};
        sbp_fields<Cfg><<<grid, 128, 0, stream>>>(p);
    };
    auto dispatch = [&]<bool Curvature>() {
        if (components == 2)
            run.template operator()<FieldsCfg{Curvature, true}>();
        else
            run.template operator()<FieldsCfg{Curvature, false}>();
    };
    if (cur)
        dispatch.template operator()<true>();
    else
        dispatch.template operator()<false>();
    return cuda_status(cudaGetLastError());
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
