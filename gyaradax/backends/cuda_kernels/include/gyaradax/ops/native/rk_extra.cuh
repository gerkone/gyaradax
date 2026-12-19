#pragma once

#include <cuda_runtime.h>

// The plane FFT produces float2 before normalization. Apply the real FFT
// scale in double here, then add any separately computed collision term
// before adding the result to the linear RHS, as in the JAX stage.
struct RkExtra {
    const double2* extra;  // cuFFT bracket and/or unfused collisions
    const float2* plane;
    double plane_scale;

    template<bool PLANE, class Index>
    __device__ __forceinline__ void add(Index field, float2 v, double& x, double& y) const {
        double2 e;
        if constexpr (PLANE) {
            e = make_double2(plane_scale * double(v.x), plane_scale * double(v.y));
            if (extra) {
                const double2 c = __ldg(extra + field);
                e.x += c.x;
                e.y += c.y;
            }
        } else {
            if (!extra) return;
            e = __ldg(extra + field);
        }
        x += e.x;
        y += e.y;
    }
};
