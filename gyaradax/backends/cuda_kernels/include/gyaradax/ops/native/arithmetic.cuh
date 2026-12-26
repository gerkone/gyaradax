#pragma once

#include <gyaradax/ops/native/double_single.cuh>

namespace electrostatic {

// Renormalize each parallel tap, then accumulate velocity and collisions lazily
// until the local drift and drive terms. Final conversion rounds both components.
struct DoubleSingle {
    using Scalar = ds;
    using Value = cds;
    DsAcc x, y;

    static __device__ __forceinline__ ds load(const ds* p) { return ds_ldg(p); }
    static __device__ __forceinline__ cds read(const double2* p, int i) { return cds_load(p, i); }
    static __device__ __forceinline__ cds scale(ds c, cds v) {
        return {ds_mul(c, v.x), ds_mul(c, v.y)};
    }

    __device__ __forceinline__ void add(cds v, ds c) {
        x.fma(v.x, c);
        y.fma(v.y, c);
    }

    __device__ __forceinline__ void renorm() {
        x.renorm();
        y.renorm();
    }

    __device__ __forceinline__ void add_parallel(cds f, ds upar, cds gyro, ds t7) {
        add(f, upar);
        add(gyro, t7);
        renorm();
    }

    template <class Args>
    __device__ __forceinline__ double2 finish(const Args& a, int row, int row_ky, ds kx_val,
                                              ds ky_val, ds hyper, cds f, cds gyro) {
        renorm();
        const ds drift = ds_fma(load(a.drift_y + row), ky_val, ds_mul(load(a.drift_x + row), kx_val));
        const ds drive = ds_fma(ds_neg(load(a.drive_b + row)), drift, load(a.drive_a + row_ky));
        x.fma(drift, f.y);
        y.fma(ds_neg(drift), f.x);
        x.fma(hyper, f.x);
        y.fma(hyper, f.y);
        x.fma(ds_neg(drive), gyro.y);
        y.fma(drive, gyro.x);
        return {ds_to_d(x.fin()), ds_to_d(y.fin())};
    }
};

} // namespace electrostatic
