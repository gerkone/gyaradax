#pragma once

#include <cuda_runtime.h>

struct PlaneTile {
    int planes, live, ns, step;

    __device__ int global(int plane) const {
        return (plane / ns) * step + plane % ns;
    }
};

struct ColumnInput {
    const double2* src;
    const double *kx, *ky;
    const int* inverse_jind;
    int mrad, nkx, nky;
    PlaneTile tile;
};

template<class T, class Complex>
__device__ __forceinline__ Complex pack_column(unsigned long long offset, const ColumnInput& in)
{
    const int stride = in.tile.planes * (2 * in.nky - 1);
    const int i = int(offset / stride);
    const int col = int(offset - (unsigned long long)i * stride);
    const int split = in.tile.planes * in.nky;
    const bool mirror = col >= split;
    const int j = mirror ? col - split : col;
    const int width = mirror ? in.nky - 1 : in.nky;
    const int plane = j / width;
    if (plane >= in.tile.live) return {};
    const int other = i ? in.mrad - i : 0;
    const int ix = in.inverse_jind[mirror ? other : i];
    if (ix < 0) return {};
    const int k = j - plane * width;
    const int iy = mirror ? width - k : k;
    const double2* src = in.src + size_t(in.tile.global(plane)) * in.nkx * in.nky;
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
    double2* out;
    const int* inverse_jind;
    int nkx, nky, ixzero, iyzero;
    PlaneTile tile;
    double scale;
};

template<class C>
__device__ __forceinline__ void unpack_column(int plane, int i, int j, C value, const ColumnOutput& o)
{
    if (plane >= o.tile.live) return;
    const size_t dst = (size_t(o.tile.global(plane)) * o.nkx + i) * o.nky + j;
    if (i == o.ixzero && j == o.iyzero) value = {};
    o.out[dst] = {o.scale * double(value.x), o.scale * double(value.y)};
}
