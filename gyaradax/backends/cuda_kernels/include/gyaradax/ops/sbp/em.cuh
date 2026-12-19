#pragma once

#include <gyaradax/ops/distribution.cuh>

namespace sbp {

using EmPoint = stencil::point<stencil::species_v_index, stencil::coeff_index,
                               stencil::gyro_index, stencil::field_index>;

// a linked halo has its own field position, including the peer fourier mode
struct EmLayout {
    int nm, ns, nk;

    __host__ __device__ constexpr EmPoint at(int a, int av, int mu, int s, int pos) const {
        return {{av}, {(av * nm + mu) * ns + s}, {(a * nm + mu) * ns * nk + pos}, {pos}};
    }

    __host__ __device__ constexpr EmPoint advance(EmPoint p, int dv) const {
        p.species_v_index::offset += dv;
        p.coeff_index::offset += dv * nm * ns;
        return p;
    }
};

using VelocityFactor = stencil::view<const double, stencil::species_v_index>;
using CellFactor = stencil::view<const double, stencil::coeff_index>;
using GyroFactor = stencil::gyro_view<const double>;

template <class Params, class Maxwell, class Velocity>
__device__ __forceinline__ stencil::Physical from_mixed(
    const Params& p, stencil::Mixed g, Maxwell maxwell, EmPoint point, Velocity velocity) {
    auto skin = stencil::factored_view{
        velocity,
        maxwell,
        GyroFactor{p.bessel.value}};
    auto apar = stencil::field_view<const double2>{p.apar.value};
    return stencil::reconstruct(g, skin[point], apar.read(point));
}

} // namespace sbp
