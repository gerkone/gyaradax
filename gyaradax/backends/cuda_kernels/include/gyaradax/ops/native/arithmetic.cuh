#pragma once

#include <gyaradax/ops/native/double_single.cuh>

namespace electrostatic {

// both paths read and write complex fp64 distributions
struct Fp64 {
    using Scalar = double;
    using Value = double2;
    double x, y;

    static __device__ __forceinline__ double load(const double* p) { return __ldg(p); }
    static __device__ __forceinline__ double2 read(const double2* p, int i) { return __ldg(p + i); }
    static __device__ __forceinline__ double2 scale(double c, double2 v) {
        return {c * v.x, c * v.y};
    }

    __device__ __forceinline__ void add(double2 v, double c) {
        x += v.x * c;
        y += v.y * c;
    }

    __device__ __forceinline__ void add_parallel(double2 f, double upar, double2 gyro, double t7) {
        add(f, upar);
        add(gyro, t7);
    }

    template <class Args>
    __device__ __forceinline__ double2 finish(const Args& a, int row, int row_ky, double kx_val,
                                              double ky_val, double hyper, double2 f, double2 gyro) {
        const double drift = load(a.drift_x + row) * kx_val + load(a.drift_y + row) * ky_val;
        const double drive = load(a.drive_a + row_ky) - load(a.drive_b + row) * drift;
        x += drift * f.y;
        y -= drift * f.x;
        x += hyper * f.x;
        y += hyper * f.y;
        x -= drive * gyro.y;
        y += drive * gyro.x;
        return {x, y};
    }
};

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
