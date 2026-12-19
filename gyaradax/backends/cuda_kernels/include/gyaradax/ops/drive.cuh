#pragma once

#include <gyaradax/ops/distribution.cuh>

namespace stencil {

struct Potential { double2 data; };

struct Drift {
    double frequency;

    __device__ __forceinline__ static Drift at(double dx, double dy, double kx, double ky) {
        return {dx * kx + dy * ky};
    }

    __device__ __forceinline__ double2 operator()(Physical f) const {
        return {frequency * f.data.y, -frequency * f.data.x};
    }
};

struct Drive {
    double diamagnetic, curvature;

    __device__ __forceinline__ double2 operator()(Potential psi, double2 chi) const {
        return {-diamagnetic * chi.y + curvature * psi.data.y,
                 diamagnetic * chi.x - curvature * psi.data.x};
    }
};

} // namespace stencil
