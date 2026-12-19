#pragma once

#include <cuda_runtime.h>

struct RkStage {
    const double* coef;
    const double2 *prev, *acc;
    const double2* bracket;
    const double2* collision_rhs;
    double2* stage;

    template<class Index>
    __device__ __forceinline__ void add(Index field, double& x, double& y) const {
        if (bracket) {
            const double2 b = bracket[field];
            x += b.x;
            y += b.y;
        }
        if (collision_rhs) {
            const double2 c = collision_rhs[field];
            x += c.x;
            y += c.y;
        }
    }
};
