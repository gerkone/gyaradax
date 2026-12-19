#include "layout.cuh"
#include <gyaradax/execution/sbp/strip.cuh>
#include <gyaradax/ops/sbp/fields.cuh>

namespace {
using namespace sbp;
using namespace stencil;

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
    auto sum = contract_fields(p, field_index{j}, s, stride, neighbour, link);
    p.dual[j] = sum.dual;
    if constexpr (Cfg.magnetic) p.dual[stride + j] = sum.magnetic.value;
    if constexpr (Cfg.curvature) {
        p.cur.value.projected[j] = sum.projected.value;
        if constexpr (Cfg.magnetic) p.cur.value.projected[stride + j] = sum.magnetic_projected.value;
    }
}

ffi::Error fields(Submit& submit, ffi::RemainingArgs args, ffi::RemainingRets rets, ffi::Dictionary attrs) {
    Layout layout{args, rets, attrs};
    auto q = layout.input<Z>();
    auto t = layout.input<Z>();
    auto psi = layout.input<Z>();
    auto response = layout.input<double>();
    auto gyro = layout.input<double>();
    auto magnetic = layout.input<double>();
    auto inverse = layout.input<double>();
    auto curvature = layout.input<double>();
    auto links = layout.input<int>();
    auto dual = layout.output();
    auto projected = layout.output();
    if (!layout.complete()) return ffi::Error::InvalidArgument("invalid SBP fields arguments");
    auto shape = layout.shape(dual);
    if (shape.size() != 4) return ffi::Error::InvalidArgument("invalid SBP field dimensions");
    size_t ns = shape[1], nk = size_t(shape[2]) * shape[3], n = layout.size(t);
    bool cur = layout.size(curvature) != 0;
    size_t components = layout.size(magnetic) ? 2 : 1;
    if (ns < sbp::min_cells || nk == 0 || !n || n > INT_MAX || n % (ns * nk) || shape[0] != components ||
        layout.size(projected) != cur * layout.size(dual) || layout.size(q) != cur * n ||
        layout.size(psi) != n || layout.size(response) != n || layout.size(gyro) != n ||
        layout.size(magnetic) != (components - 1) * n ||
        layout.size(inverse) != cur * components * n ||
        layout.size(curvature) != cur * 8 * (n / nk) || layout.size(links) != cur * 2 * nk)
        return ffi::Error::InvalidArgument("inconsistent SBP field buffers");
    Launch launch{dim3(PointBlock::count(ns * nk)), PointBlock::threads};
    auto run = [&]<FieldsCfg Cfg>() {
        return prepare(submit, launch, sbp_fields<Cfg>, [=](Buffers b) {
            Fields<Cfg> p{{t(b)}, {psi(b)}, {response(b)}, {gyro(b)}, {}, {}, dual(b),
                          int(ns), int(nk), int(n / (ns * nk))};
            if constexpr (Cfg.magnetic) p.magnetic.value = magnetic(b);
            if constexpr (Cfg.curvature) p.cur.value = {q(b), inverse(b), curvature(b), links(b), projected(b)};
            return p;
        });
    };
    auto dispatch = [&]<bool Curvature>() {
        return components == 2 ? run.template operator()<FieldsCfg{Curvature, true}>()
                               : run.template operator()<FieldsCfg{Curvature, false}>();
    };
    return launch_status(cur ? dispatch.template operator()<true>() : dispatch.template operator()<false>());
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(sbp_fields_ffi_initialize, initialize<fields>, bind_initialize());
