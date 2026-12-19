#pragma once

#include <cuda_runtime.h>

struct ColumnInput {
    const double2 *df, *pot;
    const double *kx, *ky;
    const int* inverse_jind;
    int mrad, nkx, nky, n_df, n_planes, n_cols;
};

template<class T, class Complex>
__device__ __forceinline__ Complex pack_column(unsigned long long offset, const ColumnInput& in)
{
    const unsigned long long stride = (unsigned long long)in.n_planes * in.n_cols;
    const int i = int(offset / stride);
    const int col = int(offset - i * stride);
    const int plane = col / in.n_cols;
    const int j = col - plane * in.n_cols;
    const bool mirror = j >= in.nky;
    const int other = i ? in.mrad - i : 0;
    const int ix = in.inverse_jind[mirror ? other : i];
    if (ix < 0) return {};
    const int iy = mirror ? in.n_cols - j : j;
    const bool potential = plane >= in.n_df;
    const int batch = potential ? plane - in.n_df : plane;
    const double2* src = (potential ? in.pot : in.df) + size_t(batch) * in.nkx * in.nky;
    const double2 a = src[ix * in.nky + iy];
    T re = T(a.x), im = T(a.y);
    if (iy == 0 && other != i) {
        const int pair = in.inverse_jind[other];
        if (pair >= 0) {
            const double2 b = src[pair * in.nky];
            re = T(0.5) * (re + T(b.x));
            im = T(0.5) * (im - T(b.y));
        }
    }
    const T kx = T(in.kx[ix]), ky = T(in.ky[iy]);
    return mirror ? Complex{-ky * im + kx * re, -kx * im - ky * re}
                  : Complex{-ky * im - kx * re, ky * re - kx * im};
}

struct ColumnOutput {
    void* out;
    const int* inverse_jind;
    int n_df, nkx, nky, ixzero, iyzero;
    bool raw;
    double scale;
};

template<class C>
__device__ __forceinline__ void unpack_column(size_t dst, int i, int j, C value, const ColumnOutput& o)
{
    if (i == o.ixzero && j == o.iyzero) value = {};
    if constexpr (sizeof(C) == sizeof(float2)) {
        if (o.raw) {
            static_cast<float2*>(o.out)[dst] = value;
            return;
        }
    }
    static_cast<double2*>(o.out)[dst] = {o.scale * double(value.x), o.scale * double(value.y)};
}
