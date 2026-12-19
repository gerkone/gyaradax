#pragma once

#include <gyaradax/ops/native/tables.cuh>

namespace stencil {

struct VelocityHalo {
    static constexpr int planes = Velocity5::size - 1;
    __host__ __device__ static constexpr size_t index(int sp, int v, int nv) {
        return size_t(sp) * planes + ((v < 0 ? v : v - nv) - Velocity5::lower);
    }
};

__device__ __forceinline__ const double2* halo_plane(
    const double2* vp, const double2* mu, int sp, int v, int m, int nv, int nmu, int nspat) {
    if (m < 0 || m >= nmu) {
        if (!mu || v < CollisionVelocity::lower || v >= nv + CollisionVelocity::upper) return nullptr;
        size_t row = size_t(sp) * (nv + CollisionVelocity::size - 1) + (v - CollisionVelocity::lower);
        return mu + (row * (CollisionMu::size - 1) + (m >= nmu)) * nspat;
    }
    if (!vp || v < Velocity5::lower || v >= nv + Velocity5::upper) return nullptr;
    return vp + (VelocityHalo::index(sp, v, nv) * nmu + m) * nspat;
}

} // namespace stencil
