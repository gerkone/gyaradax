#pragma once

#include <gyaradax/ops/distribution.cuh>

namespace stencil {

struct Drift {
    double frequency;

    __device__ __forceinline__ static Drift at(double dx, double dy, double kx, double ky) {
        return {dx * kx + dy * ky};
    }

    __device__ __forceinline__ double2 operator()(Physical f) const {
        return {frequency * f.data.y, -frequency * f.data.x};
    }
};

} // namespace stencil
