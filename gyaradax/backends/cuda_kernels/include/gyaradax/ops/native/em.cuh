#pragma once

#include <gyaradax/ops/drive.cuh>
#include <gyaradax/types/physics.cuh>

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

template <Fields Enabled>
struct NativeFields {
    const double2 *phi, *bpar;
    const double *compression;

    template <class Index>
    __device__ __forceinline__ Potential potential(Index i, double bes) const {
        double2 value = __ldg(phi + i);
        double2 psi{bes * value.x, bes * value.y};
        if constexpr (Enabled.bpar) {
            const double bc = __ldg(compression + i);
            const double2 bp = __ldg(bpar + i);
            psi.x += bc * bp.x;
            psi.y += bc * bp.y;
        }
        return {psi};
    }

    __device__ __forceinline__ static double2 chi(
        Potential psi, NativeEm::Factor velocity, size_t av, double bes, double2 apar) {
        if constexpr (Enabled.apar) return axpy(psi.data, velocity.read({av}) * bes, apar);
        return psi.data;
    }
};

template <class Args, class Index>
__device__ __forceinline__ double2 parallel_projection(const Args& a, Index phase, Index moment) {
    double e0 = __ldg(a.dproj_e0 + phase), e1 = __ldg(a.dproj_e1 + phase);
    double2 m0 = __ldg(a.dproj_m0 + moment), m1 = __ldg(a.dproj_m1 + moment);
    return {e0 * m0.x + e1 * m1.x, e0 * m0.y + e1 * m1.y};
}

} // namespace stencil
