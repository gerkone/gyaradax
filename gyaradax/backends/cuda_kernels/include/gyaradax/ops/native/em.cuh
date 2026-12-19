#pragma once

#include <gyaradax/ops/distribution.cuh>

namespace stencil {

struct NativeEm {
    struct Velocity { size_t offset; };
    struct Maxwell { size_t offset; };
    using Point = point<Velocity, Maxwell, gyro_index>;
    using Factor = view<const double, Velocity>;

    const double *vfac, *maxwell;
    double inv_temperature;

    __device__ __forceinline__ double2 physical(double2 g, size_t av, size_t c,
                                               double bessel, double2 apar) const {
        auto skin = factored_view{Factor{vfac}, fixed_factor<double, gyro_index>{bessel},
                                  view<const double, Maxwell>{maxwell}};
        return reconstruct(Mixed{g}, skin[Point{{av}, {c}, {}}] * inv_temperature, apar).data;
    }
};

} // namespace stencil
