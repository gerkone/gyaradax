#pragma once

#include <cuda_runtime.h>

// scale the raw bracket in FP64 before adding collisions and then the linear RHS
struct RkExtra {
    const double2* extra;  // scaled bracket and/or unfused collisions
    const float2* spectrum;
    double spectrum_scale;

    template<bool Spectrum, class Index>
    __device__ __forceinline__ void add(Index field, float2 v, double& x, double& y) const {
        double2 e;
        if constexpr (Spectrum) {
            e = make_double2(spectrum_scale * double(v.x), spectrum_scale * double(v.y));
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
