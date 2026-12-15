// One block per 128 x 96 or 288 x 96 plane. Only the potential gradients cross a kernel boundary.
#include <cuda_runtime.h>
#include "xla/ffi/api/ffi.h"

namespace {
namespace ffi = xla::ffi;
using C = float2;
__device__ __forceinline__ C operator+(C a, C b) { return {a.x + b.x, a.y + b.y}; }
__device__ __forceinline__ C operator-(C a, C b) { return {a.x - b.x, a.y - b.y}; }
__device__ __forceinline__ void operator+=(C& a, C b) { a = a + b; }
__device__ __forceinline__ void operator*=(C& a, C b)
{
    a = {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}
constexpr int ny = 96, nky = 32, lanes = 16, batch = nky;
constexpr int max_grid_y = 65535;
constexpr int y_rows = lanes * batch / 8;
constexpr int y_scratch = y_rows * 8 * 4;  // Four complex values per lane.

template<int NX, int KX>
struct Plane {
    static constexpr int nx = NX, nkx = KX, zero = KX / 2;
    static_assert(KX == 2 * zero + 1 && NX > 3 * zero && NX % batch == 0);
    // The two signed ky batches double as X FFT scratch. Y uses a
    // warp-local transpose buffer. Both axes have shared twiddle tables.
    static constexpr int half_plane = nx * batch;
    static constexpr int smem_bytes = (2 * half_plane + y_scratch + ny + nx) * sizeof(C);
};
using Small = Plane<128, 85>;
using Large = Plane<288, 191>;

struct Args {
    const double2 *df, *pot;
    const double *kx, *ky, *dum, *vfac;
    C* gradients;
    C* out;
    int inner, groups, ns, mask_x, mask_y, base_planes;
};

// A half warp visits all 32 shared banks whether it walks x or ky.
__device__ __forceinline__ int slot(int x, int j)
{
    return x * batch + (j ^ (x & (lanes - 1)));
}

// Each warp reads a contiguous row of retained ky. Form both signs from the
// same FP64 load. The second half stores -ky at index ky, with slot 0 unused.
template<class P>
__device__ __forceinline__ void pack(C* a, C* scratch, const double2* src, const Args& args)
{
    constexpr int nx = P::nx, nkx = P::nkx, zero = P::zero;
    const int tid = threadIdx.y * lanes + threadIdx.x;
    const int j = tid % nky;
    const float ky = (float)args.ky[j];
    // Issue the independent loads together before consuming any of them.
    // One warp owns a row of 32 ky values, with 16 warps covering kx.
    // Zero-fill the last group to keep stores uniform. Branching around
    // its padding made the small SM90 distribution kernel spill.
    constexpr int step = lanes * batch / nky;
    constexpr int count = (nkx + step - 1) / step;
    static_assert(count * step <= nx && count * step <= y_scratch);
    const int row = tid / nky;
    C values[count];
    float freqs[count];
    #pragma unroll
    for (int e = 0; e < count; ++e) {
        const int k = row + step * e;
        const double2 v = k < nkx ? src[k * nky + j] : double2{0, 0};
        values[e] = C{(float)v.x, (float)v.y};
        freqs[e] = k < nkx ? (float)args.kx[k] : 0.f;
    }
    #pragma unroll
    for (int e = 0; e < count; ++e) {
        const int k = row + step * e;
        const int i = k >= zero ? k - zero : k + nx - zero;
        // Borrow Y transpose storage until the first inverse X pass.
        if (j == 0) scratch[k] = values[e];
        const float re = values[e].x, im = values[e].y;
        const float kx = freqs[e];
        // Pack dy + i dx with uniform stores. The ky = 0 column is
        // corrected below once the opposite kx is visible to every warp.
        a[slot(i, j)] = C{-ky * im - kx * re, ky * re - kx * im};
        a[P::half_plane + slot(i ? nx - i : 0, j)] =
            j == 0 ? C{0, 0} : C{-ky * im + kx * re, -kx * im - ky * re};
    }

    // Project the ky = 0 column onto Hermitian pairs in centered kx
    // order. Consecutive threads read both directions from shared memory.
    __syncthreads();
    if (tid < nkx) {
        const int k = tid;
        const int i = k >= zero ? k - zero : k + nx - zero;
        const C v = scratch[k], mirror = scratch[nkx - 1 - k];
        const float kx = (float)args.kx[k], ky0 = (float)args.ky[0];
        const float re = i ? 0.5f * (v.x + mirror.x) : v.x;
        const float im = i ? 0.5f * (v.y - mirror.y) : v.y;
        a[slot(i, 0)] = C{-ky0 * im - kx * re, ky0 * re - kx * im};
    }
}

// For k = l + 8e and y = t + 12s, the inverse DFT factors into a 12-point
// transform over e, exp(2 pi i l t / 96), then an 8-point transform over l.
// Reverse the stages and conjugate the twiddles for the forward transform.
// Both fields use the same permuted y order at the pointwise product.
template<bool Inverse>
__device__ __forceinline__ void fft3(C& a, C& b, C& c)
{
    constexpr float h = Inverse ? 0.8660254038f : -0.8660254038f;
    const C sum = b + c, diff = b - c;
    const C v = a - C{0.5f * sum.x, 0.5f * sum.y}, w{-h * diff.y, h * diff.x};
    a += sum;
    b = v + w;
    c = v - w;
}

template<bool Inverse>
__device__ __forceinline__ void fft4(C& a, C& b, C& c, C& d)
{
    const C u = a + c, v = a - c, w = b + d, z = b - d;
    const C j = Inverse ? C{-z.y, z.x} : C{z.y, -z.x};
    a = u + w;
    b = v + j;
    c = u - w;
    d = v - j;
}

// Register index 4h + q holds t = h + 3q after the inverse transform.
template<bool Inverse>
__device__ __forceinline__ void fft12(C* v)
{
    auto fours = [&]() {
        #pragma unroll
        for (int p = 0; p < 12; p += 4) fft4<Inverse>(v[p], v[p + 1], v[p + 2], v[p + 3]);
    };
    if constexpr (Inverse) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) fft3<true>(v[p], v[4 + p], v[8 + p]);
    } else fours();

    // Nontrivial 12th roots for h = 1, 2 and p = 1, 2, 3.
    constexpr float h = 0.8660254038f, d = Inverse ? 1.f : -1.f;
    v[5] *= C{h, d * 0.5f};
    v[6] *= C{0.5f, d * h};
    v[7] = C{-d * v[7].y, d * v[7].x};
    v[9] *= C{0.5f, d * h};
    v[10] *= C{-0.5f, d * h};
    v[11] = C{-v[11].x, -v[11].y};

    if constexpr (Inverse) {
        fours();
    } else {
        // Only ky = lane + 8e with e < 4 survive. Each final radix-3
        // butterfly contributes just its zero-frequency sum.
        static_assert(nky == 4 * 8);
        #pragma unroll
        for (int p = 0; p < 4; ++p) v[p] += v[4 + p] + v[8 + p];
    }
}

// Exchange the high two bits of the lane with the low two bits of the
// register index. The parity bit stays in the lane for the final butterfly.
// Two rows share a 16-complex stride. XOR keeps both accesses bank aligned.
__device__ __forceinline__ void transpose_y(C* v, C* scratch, int lane)
{
    C* s = scratch + threadIdx.y * 64 + (threadIdx.x / 8) * 8;
    #pragma unroll
    for (int k = 0; k < 12; k += 4) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) s[16 * e + (lane ^ (e * 2))] = v[k + e];
        __syncwarp();
        #pragma unroll
        for (int e = 0; e < 4; ++e) v[k + e] = s[16 * (lane / 2) + (lane ^ (e * 2))];
        __syncwarp();
    }
}

__device__ __forceinline__ void inverse8(C* v, int lane)
{
    constexpr float u = 0.7071067812f;
    #pragma unroll
    for (int p = 0; p < 12; p += 4) {
        fft4<true>(v[p], v[p + 1], v[p + 2], v[p + 3]);
        if (lane & 1) {
            v[p + 1] *= C{u, u};
            v[p + 2] = C{-v[p + 2].y, v[p + 2].x};
            v[p + 3] *= C{-u, u};
        }
    }
    #pragma unroll
    for (int e = 0; e < 12; ++e) {
        const C p = v[e];
        const C q{__shfl_xor_sync(0xffffffff, p.x, 1), __shfl_xor_sync(0xffffffff, p.y, 1)};
        v[e] = (lane & 1) ? q - p : q + p;
    }
}

// Adjacent lanes hold samples s and s+4 for each t. Their sums
// generate even frequencies and differences generate odd frequencies.
// For the real determinant, bins 5..7 are conjugates of 3..1.
__device__ __forceinline__ void forward8(const float* bracket, C* v, int lane)
{
    constexpr float u = 0.7071067812f;
    const bool odd = lane & 1;
    #pragma unroll
    for (int p = 0; p < 12; p += 4) {
        float x[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = bracket[p + j];
            const float b = __shfl_xor_sync(0xffffffff, a, 1);
            x[j] = odd ? b - a : b + a;
        }
        const float sum = x[1] + x[3], diff = x[1] - x[3];
        if (odd) {
            v[p] = C{x[0] + u * diff, -x[2] - u * sum};
            v[p + 1] = C{x[0] - u * diff, x[2] - u * sum};
            v[p + 2] = C{v[p + 1].x, -v[p + 1].y};
            v[p + 3] = C{v[p].x, -v[p].y};
        } else {
            v[p] = C{x[0] + x[2] + sum, 0.f};
            v[p + 1] = C{x[0] - x[2], -diff};
            v[p + 2] = C{x[0] + x[2] - sum, 0.f};
            v[p + 3] = C{v[p + 1].x, diff};
        }
    }
}

template<bool Inv>
__device__ __forceinline__ void fft9(C* v)
{
    auto threes = [&]() {
        #pragma unroll
        for (int p = 0; p < 3; ++p) fft3<Inv>(v[p], v[p + 3], v[p + 6]);
    };
    auto rows = [&]() {
        #pragma unroll
        for (int p = 0; p < 9; p += 3) fft3<Inv>(v[p], v[p + 1], v[p + 2]);
    };
    if constexpr (Inv) threes();
    else rows();
    constexpr float d = Inv ? 1.f : -1.f;
    v[4] *= C{.7660444431f, d * .6427876097f};
    v[5] *= C{.1736481777f, d * .9848077530f};
    v[7] *= C{.1736481777f, d * .9848077530f};
    v[8] *= C{-.9396926208f, d * .3420201433f};
    if constexpr (Inv) rows();
    else threes();
}

// Even/odd radix-9 transforms return digit-reversed base-three indices.
// Apply the 18th roots in that order before combining each pair.
template<bool Inv>
__device__ __forceinline__ void fft18(C* v)
{
    C a[9], b[9];
    #pragma unroll
    for (int p = 0; p < 9; ++p) {
        if constexpr (Inv) {
            a[p] = v[2 * p];
            b[p] = v[2 * p + 1];
        } else {
            a[p] = v[p] + v[p + 9];
            b[p] = v[p] - v[p + 9];
        }
    }
    if constexpr (Inv) {
        fft9<Inv>(a);
        fft9<Inv>(b);
    }
    constexpr float d = Inv ? 1.f : -1.f;
    b[1] *= C{0.5f, d * 0.8660254038f};
    b[2] *= C{-0.5f, d * 0.8660254038f};
    b[3] *= C{0.9396926208f, d * 0.3420201433f};
    b[4] *= C{0.1736481777f, d * 0.984807753f};
    b[5] *= C{-0.7660444431f, d * 0.6427876097f};
    b[6] *= C{0.7660444431f, d * 0.6427876097f};
    b[7] *= C{-0.1736481777f, d * 0.984807753f};
    b[8] *= C{-0.9396926208f, d * 0.3420201433f};
    if constexpr (!Inv) {
        fft9<Inv>(a);
        fft9<Inv>(b);
    }
    #pragma unroll
    for (int p = 0; p < 9; ++p) {
        if constexpr (Inv) {
            v[p] = a[p] + b[p];
            v[p + 9] = a[p] - b[p];
        } else {
            v[2 * p] = a[p];
            v[2 * p + 1] = b[p];
        }
    }
}

template<bool Inv>
__device__ __forceinline__ void fft8_registers(C* v)
{
    auto fours = [&]() {
        fft4<Inv>(v[0], v[2], v[4], v[6]);
        fft4<Inv>(v[1], v[3], v[5], v[7]);
    };
    auto pairs = [&]() {
        #pragma unroll
        for (int i = 0; i < 8; i += 2) {
            C t = v[i];
            v[i] += v[i + 1];
            v[i + 1] = t - v[i + 1];
        }
    };
    if constexpr (Inv) fours();
    else pairs();
    constexpr float h = .7071067812f, d = Inv ? 1.f : -1.f;
    v[3] *= C{h, d * h};
    v[5] = C{-d * v[5].y, d * v[5].x};
    v[7] *= C{-h, d * h};
    if constexpr (Inv) pairs();
    else fours();
}

template<bool Inv>
__device__ __forceinline__ void fft16_registers(C* v)
{
    auto cols = [&]() {
        #pragma unroll
        for (int i = 0; i < 4; i++) fft4<Inv>(v[i], v[i + 4], v[i + 8], v[i + 12]);
    };
    auto rows = [&]() {
        #pragma unroll
        for (int i = 0; i < 16; i += 4) fft4<Inv>(v[i], v[i + 1], v[i + 2], v[i + 3]);
    };
    if constexpr (Inv) cols();
    else rows();
    constexpr float d = Inv ? 1.f : -1.f;
    v[5] *= C{0.9238795325f, d * 0.3826834324f};
    v[6] *= C{0.7071067812f, d * 0.7071067812f};
    v[7] *= C{0.3826834324f, d * 0.9238795325f};
    v[9] *= C{0.7071067812f, d * 0.7071067812f};
    v[10] *= C{0.f, d};
    v[11] *= C{-0.7071067812f, d * 0.7071067812f};
    v[13] *= C{0.3826834324f, d * 0.9238795325f};
    v[14] *= C{-0.7071067812f, d * 0.7071067812f};
    v[15] *= C{-0.9238795325f, -d * 0.3826834324f};
    if constexpr (Inv) rows();
    else cols();
}

// For n=18 the transpose puts 16 complete length-16 transforms in
// registers. The other two remain distributed across the half warp.
// Use descending butterfly strides on inverse and ascending on forward.
template<bool Inv>
__device__ __forceinline__ void tail16(C* v, int lane, const C* ph)
{
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int stride = Inv ? 8 >> p : 1 << p;
        C w = ph[(lane % stride) * (8 / stride)];
        #pragma unroll
        for (int i = 16; i < 18; i++) {
            C a = v[i];
            if (!Inv && (lane & stride)) a *= C{w.x, -w.y};
            C b{__shfl_xor_sync(0xffffffff, a.x, stride), __shfl_xor_sync(0xffffffff, a.y, stride)};
            v[i] = (lane & stride) ? b - a : b + a;
            if (Inv && (lane & stride)) v[i] *= w;
        }
    }
}

// reduce to [0, pi/2] before rounding the sine table to FP32
constexpr double root_sine(int k, int n)
{
    k %= n;
    const int r = k % (n / 2);
    const int a = r <= n / 4 ? r : n / 2 - r;
    const double x = 6.2831853071795864769 * a / n;
    double term = x, sum = x;
    for (int i = 2; i <= 20; i += 2) {
        term *= -x * x / (i * (i + 1));
        sum += term;
    }
    return k < n / 2 ? sum : -sum;
}

template<int N>
struct Roots {
    static_assert(N == ny || N == Small::nx || N == Large::nx);
    C values[N]{};
    constexpr Roots()
    {
        constexpr int width = N == ny ? 8 : lanes;
        for (int i = 0; i < N; ++i) {
            const int e = i / width;
            // Local inverse outputs in register order. For the 288-point
            // FFT, reuse the unity row for the 16th roots in tail16.
            int t = 0;
            if constexpr (N == ny) t = e / 4 + 3 * (e % 4);
            else if constexpr (N == Small::nx) t = e / 2 + 4 * (e % 2);
            else t = e ? e / 9 * 9 + (e % 9) / 3 + 3 * (e % 3) : N / 16;
            const int k = (i % width) * t;
            values[i] = C{float(root_sine(k + N / 4, N)), float(root_sine(k, N))};
        }
    }
};

template<int N>
__device__ constexpr Roots<N> roots{};

// For k = lane + 16e and x = t + n*s the inverse phase in turns is
// e*t/n + lane*t/N + lane*s/16. Keep the final permutation through Y
// and reverse every stage for the forward pass.
template<class P, bool Inv>
__device__ __forceinline__ void transform_x(C* a, const C* ph)
{
    constexpr int N = P::nx, n = N / lanes;
    // Only the two edge bands contain retained modes. Synthesize the
    // padding on inverse loads and skip complete padding stripes on output.
    constexpr int kept = P::zero / lanes + 1;
    const int lane = threadIdx.x, j = threadIdx.y;
    C v[n];
    #pragma unroll
    for (int e = 0; e < n; ++e) {
        const int k = lane + lanes * e;
        v[e] = Inv && k > P::zero && k < N - P::zero ? C{0, 0} : a[slot(k, j)];
    }
    auto local_fft = [&]() {
        if constexpr (N == 128) fft8_registers<Inv>(v);
        else fft18<Inv>(v);
    };
    auto odd_phase = [&]() {
        if constexpr (N == 128) {
            if (lane & 1) {
                constexpr float d = Inv ? 1.f : -1.f;
                v[1] *= C{0.f, d};
                v[2] *= C{0.9238795325f, d * 0.3826834324f};
                v[3] *= C{-0.3826834324f, d * 0.9238795325f};
                v[4] *= C{0.7071067812f, d * 0.7071067812f};
                v[5] *= C{-0.7071067812f, d * 0.7071067812f};
                v[6] *= C{0.3826834324f, d * 0.9238795325f};
                v[7] *= C{-0.9238795325f, d * 0.3826834324f};
            }
        }
    };
    auto across_lanes = [&]() {
        if constexpr (N == 128) {
            if constexpr (Inv) {
                fft8_registers<Inv>(v);
                odd_phase();
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                C p = v[e], q{__shfl_xor_sync(0xffffffff, p.x, 1), __shfl_xor_sync(0xffffffff, p.y, 1)};
                v[e] = (lane & 1) ? q - p : q + p;
            }
            if constexpr (!Inv) {
                odd_phase();
                fft8_registers<Inv>(v);
            }
        } else {
            fft16_registers<Inv>(v);
            tail16<Inv>(v, lane, ph);
        }
    };
    auto twiddle = [&]() {
        #pragma unroll
        for (int e = 1; e < n; ++e) {
            C w = ph[16 * e + lane];
            v[e] *= Inv ? w : C{w.x, -w.y};
        }
    };
    if constexpr (Inv) {
        local_fft();
        twiddle();
    } else across_lanes();
    // transpose one 16x16 tile or two interleaved 8x8 tiles per warp
    const int column = Inv || N == 128 ? j : (j ^ 1);
    constexpr int size = N == 128 ? 8 : 16, step = 16 / size;
    __syncwarp();
    #pragma unroll
    for (int e = 0; e < size; ++e) a[slot(16 * e + (lane ^ (step * e)), column)] = v[e];
    __syncwarp();
    #pragma unroll
    for (int e = 0; e < size; ++e) v[e] = a[slot(16 * (lane / step) + (lane ^ (step * e)), column)];
    if constexpr (Inv) across_lanes();
    else {
        twiddle();
        local_fft();
    }
    __syncwarp();
    #pragma unroll
    for (int e = 0; e < n; ++e)
        if (Inv || e < kept || e >= n - kept) a[slot(lane + 16 * e, j)] = v[e];
}

// four rows per warp in permuted Y order
template<class P>
struct GradientTile {
    static constexpr int width = P::nx == Large::nx ? 2 : 1;
    C* samples;

    __device__ static void load_pair(const C* src, C* dst) {
        const float4 z = __ldg(reinterpret_cast<const float4*>(src));
        dst[0] = {z.x, z.y};
        dst[1] = {z.z, z.w};
    }

    __device__ __forceinline__ void load(C (&dst)[12], size_t offset = 0) const {
        const C* src = samples + offset;
        #pragma unroll
        for (int e = 0; e < 12; e += width) {
            if constexpr (width == 2) {
                load_pair(src + 32 * e, dst + e);
            } else dst[e] = __ldg(src + 32 * e);
        }
    }

    __device__ __forceinline__ void store(const C (&v)[12]) const {
        #pragma unroll
        for (int e = 0; e < 12; e += width) {
            if constexpr (width == 2) {
                *reinterpret_cast<float4*>(samples + 32 * e) =
                    {v[e].x, v[e].y, v[e + 1].x, v[e + 1].y};
            } else samples[32 * e] = v[e];
        }
    }
};

template<class P, bool Potential, bool EM = false>
__global__ __launch_bounds__(lanes * batch, P::nx == Small::nx ? 2 : 1)
void plane_kernel(Args args)
{
    constexpr int nx = P::nx, nkx = P::nkx, zero = P::zero, half_plane = P::half_plane;
    extern __shared__ __align__(16) unsigned char storage[];
    C* a = reinterpret_cast<C*>(storage);
    C* scratch = a + 2 * half_plane;

    // Put adjacent velocities in grid.x for gradient reuse. Swap axes when
    // the inner batch (including any explicit velocity correction) exceeds grid.y.
    const bool wide = args.inner > max_grid_y;
    const int pb = (Potential || wide) ? blockIdx.x : blockIdx.y;
    // In the separable case sv flattens the local (species, v_parallel) pair.
    const int sv = blockIdx.z * args.groups + (wide ? blockIdx.y : blockIdx.x);
    const int gb = sv * args.inner + pb;
    const double2* src = Potential ? args.pot + (size_t)pb * nkx * nky
                                   : args.df + (size_t)gb * nkx * nky;
    const int tid = threadIdx.y * lanes + threadIdx.x;
    C* x_phases = scratch + y_scratch + ny;
    if (tid < nx) x_phases[tid] = roots<nx>.values[tid];
    pack<P>(a, scratch, src, args);
    __syncthreads();
    #pragma unroll 2
    for (int sign = 0; sign < 2; ++sign) transform_x<P, true>(a + sign * half_plane, x_phases);

    const int lane = threadIdx.x % 8;
    // Share accurate roots across rows without keeping them live in registers.
    C* phases = scratch + y_scratch;
    if (tid < ny) phases[tid] = roots<ny>.values[tid];
    __syncthreads();

    // Each warp handles four rows. Pair x and x+8 in a half warp so
    // their shared loads use disjoint banks. The 288-row tail covers
    // eight whole warps, keeping all warp collectives converged.
    static_assert(nx % 32 == 0);
    const unsigned row = (threadIdx.y / 8) * 16 + threadIdx.y % 8 + (threadIdx.x / 8) * 8;
    C* gradients = args.gradients + (size_t)(pb + blockIdx.z * args.inner) * nx * ny;
    constexpr float norm = 1.f / float(nx * ny * nx * ny);
    const float scale = Potential ? 1.f : norm * (float)args.dum[pb % args.ns];
    const float velocity_factor = EM ? (float)args.vfac[sv] : 0.f;
    const unsigned warp = tid / 32;
    const unsigned rounds = nx / y_rows + (warp < (nx % y_rows) / 4);
    #pragma unroll 1
    for (unsigned r = 0; r < rounds; ++r) {
        const unsigned i = row + r * y_rows;
        const unsigned group = r * (y_rows / 4) + warp;
        GradientTile<P> grad{gradients + group * (4 * ny) + GradientTile<P>::width * (tid % 32)};
        // Issue the independent loads before the inverse Y transform.
        C base[12], apar[12];
        if constexpr (!Potential) {
            grad.load(base);
            if constexpr (EM) grad.load(apar, size_t(args.base_planes) * nx * ny);
        }

        C v[12];
        #pragma unroll
        for (int e = 0; e < 12; ++e) {
            const int j = lane + 8 * e;
            if (j < nky) v[e] = a[slot(i, j)];
            else if (j > ny - nky) v[e] = a[half_plane + slot(i, ny - j)];
            else v[e] = C{0, 0};
        }
        fft12<true>(v);
        #pragma unroll
        for (int e = 1; e < 12; ++e) v[e] *= phases[8 * e + lane];
        transpose_y(v, scratch, lane);
        inverse8(v, lane);

        if constexpr (Potential) {
            grad.store(v);
        } else {
            float bracket[12];
            #pragma unroll
            for (int e = 0; e < 12; ++e) {
                C p = base[e];
                if constexpr (EM) {
                    const C q = apar[e];
                    p = {fmaf(velocity_factor, q.x, p.x), fmaf(velocity_factor, q.y, p.y)};
                }
                bracket[e] = scale * (p.x * v[e].y - p.y * v[e].x);
            }
            forward8(bracket, v, lane);
            transpose_y(v, scratch, lane);
            #pragma unroll
            for (int e = 1; e < 12; ++e) {
                const C w = phases[8 * e + lane];
                v[e] *= C{w.x, -w.y};
            }
            fft12<false>(v);
            #pragma unroll
            for (int e = 0; e < nky / 8; ++e) a[slot(i, lane + 8 * e)] = v[e];
        }
    }
    if constexpr (!Potential) {
        __syncthreads();
        transform_x<P, false>(a, x_phases);
        __syncthreads();
        const int j = tid % nky;
        C* dst = args.out + (size_t)gb * nkx * nky;
        // Full unrolling spills registers at the small grid's two-block launch bound.
        #pragma unroll (nx == 128 ? 2 : 12)
        for (int k = tid / nky; k < nkx; k += lanes * batch / nky) {
            const C v = a[slot(k >= zero ? k - zero : k + nx - zero, j)];
            dst[k * nky + j] = (k == args.mask_x && j == args.mask_y) ? C{0, 0} : v;
        }
    }
}

template<class P>
cudaError_t launch(const Args& args, int npot, bool em, cudaStream_t stream)
{
    constexpr int smem_bytes = P::smem_bytes;
    auto pot = plane_kernel<P, true>;
    auto df = em ? plane_kernel<P, false, true> : plane_kernel<P, false>;
    const auto attr = cudaFuncAttributeMaxDynamicSharedMemorySize;
    cudaError_t err = cudaFuncSetAttribute(pot, attr, smem_bytes);
    if (err != cudaSuccess) return err;
    err = cudaFuncSetAttribute(df, attr, smem_bytes);
    if (err != cudaSuccess) return err;
    const dim3 block(lanes, batch);
    pot<<<npot, block, smem_bytes, stream>>>(args);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    const int species = args.base_planes / args.inner;
    const dim3 grid = args.inner > max_grid_y
        ? dim3(args.inner, args.groups, species)
        : dim3(args.groups, args.inner, species);
    df<<<grid, block, smem_bytes, stream>>>(args);
    return cudaGetLastError();
}

using Complex = ffi::BufferR3<ffi::DataType::C128>;
using Real = ffi::BufferR1<ffi::DataType::F64>;
using Complex32 = ffi::BufferR3<ffi::DataType::C64>;

ffi::Error bracket(cudaStream_t stream, Complex df, Complex pot, Real kx, Real ky, Real dum,
                   Real vfac, ffi::Result<Complex32> out, ffi::Result<Complex32> gradients,
                   int32_t inner, int32_t mask_x, int32_t mask_y, int32_t em)
{
    const int nkx = df.dimensions()[1], nx = gradients->dimensions()[1];
    if (!((nkx == Small::nkx && nx == Small::nx) || (nkx == Large::nkx && nx == Large::nx)))
        return ffi::Error::InvalidArgument("Unsupported plane size");
    const int npot = pot.dimensions()[0], ndf = df.dimensions()[0], ns = dum.dimensions()[0];
    // Only the base batch indexes distribution planes. The optional second
    // batch has the same (species, mu, s) order, including on a velocity shard.
    const int base = em ? npot / 2 : npot;
    if ((em != 0 && em != 1) || base <= 0 || (em && npot % 2) ||
        ndf <= 0 || ndf % base || ns <= 0 || inner <= 0 || base % inner || inner % ns ||
        vfac.dimensions()[0] != (em ? ndf / inner : 1) ||
        df.dimensions()[2] != nky || gradients->dimensions()[2] != ny ||
        pot.dimensions()[1] != nkx || pot.dimensions()[2] != nky ||
        kx.dimensions()[0] != nkx || ky.dimensions()[0] != nky ||
        out->element_count() != df.element_count() || gradients->element_count() != (size_t)npot * nx * ny)
        return ffi::Error::InvalidArgument("Invalid plane bracket dimensions");
    const Args args = {(const double2*)df.typed_data(), (const double2*)pot.typed_data(),
                       kx.typed_data(), ky.typed_data(), dum.typed_data(), vfac.typed_data(),
                       (C*)gradients->typed_data(), (C*)out->typed_data(),
                       inner, ndf / base, ns, mask_x, mask_y, base};
    const cudaError_t err = nx == Small::nx ? launch<Small>(args, npot, em, stream)
                                            : launch<Large>(args, npot, em, stream);
    if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
    return ffi::Error::Success();
}
}  // namespace

// Query the actual per-block limit, which varies even within an SM generation.
extern "C" int gyaradax_bracket_plane_mrad(int nkx)
{
    int device, limit;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess)
        return 0;
    cudaFuncAttributes attr;
    if (nkx == Small::nkx && limit >= Small::smem_bytes &&
        cudaFuncGetAttributes(&attr, plane_kernel<Small, false>) == cudaSuccess) return Small::nx;
    if (nkx == Large::nkx && limit >= Large::smem_bytes &&
        cudaFuncGetAttributes(&attr, plane_kernel<Large, false>) == cudaSuccess) return Large::nx;
    return 0;
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(bracket_plane_fp32_ffi, bracket,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<Complex>().Arg<Complex>().Arg<Real>().Arg<Real>().Arg<Real>().Arg<Real>()
        .Ret<Complex32>().Ret<Complex32>()
        .Attr<int32_t>("b_inner").Attr<int32_t>("ixzero").Attr<int32_t>("iyzero")
        .Attr<int32_t>("em"));
