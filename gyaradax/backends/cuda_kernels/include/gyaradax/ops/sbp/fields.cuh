#pragma once

#include <gyaradax/ops/complex.cuh>
#include <gyaradax/types/views.cuh>
#include <gyaradax/types/sbp.cuh>

namespace sbp {
using stencil::axpy;

struct FieldsCfg {
    bool curvature, magnetic;
};

struct FieldCurvature {
    const Z *q;
    const double *inverse, *weights;
    const int *links;
    Z *projected;
};

template <FieldsCfg Cfg> struct Fields {
    stencil::gyro_view<const Z> t, psi;
    stencil::gyro_view<const double> response, gyro;
    [[no_unique_address]] OptionalField<Cfg.magnetic, const double *> magnetic;
    [[no_unique_address]] OptionalField<Cfg.curvature, FieldCurvature> cur;
    Z *dual;
    int ns, nk, nm;
};

template <FieldsCfg Cfg> struct FieldSums {
    Z dual{};
    OptionalField<Cfg.magnetic, Z> magnetic{};
    OptionalField<Cfg.curvature, Z> projected{};
    OptionalField<Cfg.curvature && Cfg.magnetic, Z> magnetic_projected{};
};

// Contract a single field point. The caller chooses how to find connected
// neighbours and whether to materialize the resulting components.
template <FieldsCfg Cfg>
__device__ __forceinline__ FieldSums<Cfg> contract_fields(
    const Fields<Cfg>& p, stencil::field_index point, int s, int stride,
    const OptionalField<Cfg.curvature, int[4]>& neighbour, OptionalField<Cfg.curvature, int> link) {
    int j = point.offset;
    Z dual{};
    OptionalField<Cfg.magnetic, Z> magnetic{};
    OptionalField<Cfg.curvature, Z> projected{};
    OptionalField<Cfg.curvature && Cfg.magnetic, Z> magnetic_projected{};
    for (int m = 0; m < p.nm; ++m) {
        int off = m * stride, i = off + j;
        const stencil::gyro_index cell{i};
        Z z = axpy(p.t[cell], p.response[cell], p.psi[cell]);
        dual = axpy(dual, p.gyro[cell], z);
        if constexpr (Cfg.magnetic)
            magnetic.value = axpy(magnetic.value, p.magnetic.value[i], z);
        if constexpr (Cfg.curvature) {
            auto &cur = p.cur.value;
            Z x = cur.q[i], rate{};
            const double *w = cur.weights + 4 * ((size_t(link.value >= 0) * p.nm + m) * p.ns + s);
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                Z y = cur.q[off + neighbour.value[d]];
                rate = axpy(rate, w[d], {y.x - x.x, y.y - x.y});
            }
            projected.value = axpy(projected.value, cur.inverse[i], rate);
            if constexpr (Cfg.magnetic)
                magnetic_projected.value = axpy(
                    magnetic_projected.value, cur.inverse[size_t(p.nm) * stride + i], rate);
        }
    }
    return {dual, magnetic, projected, magnetic_projected};
}

} // namespace sbp
