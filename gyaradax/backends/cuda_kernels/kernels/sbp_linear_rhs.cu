// SBP 4-2 on physical f. One block owns the velocity reduction at a spatial cell.
// Adiabatic zonal blocks also own the complete s line for the surface solve.
#include <algorithm>
#include <cuda_runtime.h>
#include "xla/ffi/api/ffi.h"

namespace {
namespace ffi = xla::ffi;
using C = double2;
constexpr int block_size = 128;
// two complex vectors use 32 KiB at the cache limit, leaving space for the face split
constexpr int cache_limit = 1024;
__device__ C operator+(C a, C b) {
    return {a.x + b.x, a.y + b.y};
}
__device__ C operator-(C a, C b) {
    return {a.x - b.x, a.y - b.y};
}
__device__ C operator*(double a, C b) {
    return {a * b.x, a * b.y};
}
__device__ void operator+=(C& a, C b) {
    a = a + b;
}

struct Args {
    const C *f, *phi, *apar, *bpar, *coll, *origin;
    const double *bessel, *achi, *bchi, *mass, *amp, *z, *norm, *velocity, *rows, *trace;
    const int *minus, *plus;
    const bool* active;
    const int* slot;
    const double *basis, *correction, *weights, *gradient, *average, *lift;
    const double *trap, *abs_par, *abs_vp, *dx, *dy, *kx, *ky, *drive, *hyper;
    C* out;
    int nv, nm, ns, ny, modes, nvel, rank;
    double dv, disp_par, disp_vp, scale;

    __device__ int mu(int i) const { return i / (nv * nm) * nm + i % nm; }
    __device__ int vs(int s, int i) const { return s * nvel + i; }
    __device__ int ms(int s, int i) const { return s * (nvel / nv) + mu(i); }
    __device__ int cell(int s, int k) const { return s * modes + k; }
    __device__ size_t index(int s, int k, int i) const { return size_t(cell(s, k)) * nvel + i; }
    __device__ size_t gyro(int s, int k, int i) const { return size_t(cell(s, k)) * (nvel / nv) + mu(i); }
    __device__ C psi(int s, int k, int i) const {
        const auto j = gyro(s, k, i);
        const int c = cell(s, k);
        C p = bessel[j] * phi[c];
        if (bpar) p += bchi[j] * bpar[c];
        return p;
    }
    __device__ C x(int s, int k, int i) const {
        const int j = vs(s, i);
        return amp[j] * (f[index(s, k, i)] + z[j] * psi(s, k, i));
    }
    __device__ C face(int side, int k, int i) const {
        C value{};
#pragma unroll
        for (int l = 0; l < 3; ++l)
            value += trace[l] * x(side ? ns - 1 - l : l, k, i);
        return value;
    }
};

struct Line {
    int k, left, right;
    __device__ Line(const Args& a, int mode) : k(mode) {
        left = a.minus[k] * a.ny + k % a.ny;
        right = a.plus[k] * a.ny + k % a.ny;
    }

    // Weighted L^T L, omitting the complete difference row at a missing neighbour.
    __device__ C damping(const Args& a, int s, int i) const {
        if (a.disp_par == 0) return {};
        C samples[5];
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            int t = s + j - 2, mode = k;
            if (t < 0) {
                t += a.ns;
                mode = left;
            }
            if (t >= a.ns) {
                t -= a.ns;
                mode = right;
            }
            samples[j] = mode < 0 ? C{} : a.f[a.index(t, mode, i)];
        }
        C force{};
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            int t = s + j - 1;
            if ((t <= 0 && left < 0) || (t >= a.ns - 1 && right < 0)) continue;
            if (t < 0) t += a.ns;
            if (t >= a.ns) t -= a.ns;
            double w = a.mass[a.vs(t, i)] * a.abs_par[t * (a.nvel / a.nm) + i / a.nm];
            force += ((j == 1 ? -2 : 1) * w) * (samples[j] - 2 * samples[j + 1] + samples[j + 2]);
        }
        return (-a.disp_par / (12 * a.mass[a.vs(s, i)] * a.norm[s])) * force;
    }

    __device__ C orbit(const Args& a, int s, int i, const C* penalty, const C* traces) const {
        const double speed = a.velocity[i / a.nm];
        const int row = min(s, a.ns - 1 - s);
        C dx{};
        if (row >= 4) {
            dx = (1. / 12) * (a.x(s - 2, k, i) - a.x(s + 2, k, i)) +
                 (2. / 3) * (a.x(s + 1, k, i) - a.x(s - 1, k, i));
        } else {
            const int side = s >= 4;
            const int link = side ? right : left;
#pragma unroll 1
            for (int j = 0; j < 6; ++j)
                dx += a.rows[6 * row + j] * a.x(side ? a.ns - 1 - j : j, k, i);
            if (link >= 0 && row < 3)
                dx += (0.5 * a.trace[row]) * (a.face(side, k, i) - a.face(1 - side, link, i));
            if (side) dx = -1 * dx;
        }
        C value = speed * dx;
        if (penalty) {
            const int side = s >= 4, slot = a.slot[side * a.modes + k];
            C p = fmax((side ? speed : -speed), 0.) * (traces ? traces[i] : a.face(side, k, i));
            const int base = (slot * (a.nvel / a.nv) + a.mu(i)) * a.rank;
            for (int r = 0; r < a.rank; ++r)
                p += a.basis[base + r] * penalty[(i / a.nm) * a.rank + r];
            value = value - a.trace[row] * p;
        }
        const int j = a.vs(s, i);
        return (a.amp[j] / (a.mass[j] * a.norm[s])) * value;
    }
};

// Project the trace onto each species' coupled mu basis, then apply the reduced split.
__device__ const C* open_face(const Args& a, int s, int k, C* scratch, C* traces) {
    if (min(s, a.ns - 1 - s) >= 3) return nullptr;
    const int side = s >= 4;
    const int slot = a.slot[side * a.modes + k];
    if (slot < 0) return nullptr;
    const int size = a.nvel / a.nm * a.rank;
    if (traces) {
        for (int i = threadIdx.x; i < a.nvel; i += blockDim.x)
            traces[i] = a.face(side, k, i);
        __syncthreads();
    }
    for (int j = threadIdx.x; j < size; j += blockDim.x) {
        const int group = j / a.rank;
        const int base = (slot * (a.nvel / a.nv) + group / a.nv * a.nm) * a.rank + j % a.rank;
        C p{};
        for (int m = 0; m < a.nm; ++m)
            p += a.basis[base + m * a.rank] *
                 (traces ? traces[group * a.nm + m] : a.face(side, k, group * a.nm + m));
        scratch[j] = p;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < size; j += blockDim.x) {
        C p{};
        const double* row = a.correction + (size_t(slot) * size + j) * size;
        for (int l = 0; l < size; ++l)
            p += row[l] * scratch[l];
        scratch[size + j] = p;
    }
    __syncthreads();
    return scratch + size;
}

__device__ C warp_sum(C x) {
#pragma unroll
    for (int step = 16; step; step /= 2) {
        x.x += __shfl_down_sync(0xffffffff, x.x, step);
        x.y += __shfl_down_sync(0xffffffff, x.y, step);
    }
    return x;
}

// R = U D_v + (G - U D_v Z) B P. U and the gyroaverage B are constant in v_parallel.
// This form needs only three reduced vectors for R, its metric adjoint and damping.
__device__ double coupling(const Args& a, int s, int k, int i) {
    const int v = i / a.nm % a.nv;
    const double* z = a.z + a.vs(s, i);
    const int stride = a.nm;
    const double dz = (v >= 2 ? z[-2 * stride] : 0.) - (v >= 1 ? 8 * z[-stride] : 0.) +
                      (v + 1 < a.nv ? 8 * z[stride] : 0.) - (v + 2 < a.nv ? z[2 * stride] : 0.);
    return a.gradient[a.index(s, k, i)] - a.trap[a.ms(s, i)] * dz / (12 * a.dv);
}

template <int Fields> struct Moments {
    C h[Fields], adj[Fields], damp[Fields];

    __device__ void add(const Args& a, const Line& line, int s, bool surface, C* cache) {
        const int k = line.k;
        const double avg = surface ? a.average[s] : 1.;
        const double lift = surface ? a.lift[a.cell(s, k)] : 1.;
        for (int i = threadIdx.x; i < a.nvel; i += blockDim.x) {
            const size_t j = a.index(s, k, i);
            const int l = a.vs(s, i);
            const C v = a.f[j] + a.z[l] * a.psi(s, k, i);
            const C raw = line.damping(a, s, i);
            if (cache) cache[i] = raw;
            const double c = coupling(a, s, k, i) * a.mass[l] * a.norm[s];
#pragma unroll
            for (int r = 0; r < Fields; ++r) {
                const double w = a.weights[size_t(r) * a.ns * a.modes * a.nvel + j];
                const double b = (r ? a.bchi : a.bessel)[a.gyro(s, k, i)];
                h[r] += (avg * w) * v;
                adj[r] += (lift * b * c) * v;
                damp[r] += (avg * w) * raw;
            }
        }
    }

    __device__ void reduce(Moments* partial) {
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
        for (int r = 0; r < Fields; ++r) {
            h[r] = warp_sum(h[r]);
            adj[r] = warp_sum(adj[r]);
            damp[r] = warp_sum(damp[r]);
        }
        if (!lane) partial[warp] = *this;
        __syncthreads();
        if (!warp) {
            Moments p = lane < blockDim.x / 32 ? partial[lane] : Moments{};
#pragma unroll
            for (int r = 0; r < Fields; ++r) {
                p.h[r] = warp_sum(p.h[r]);
                p.adj[r] = warp_sum(p.adj[r]);
                p.damp[r] = warp_sum(p.damp[r]);
            }
            if (!lane) partial[0] = p;
        }
        __syncthreads();
        *this = partial[0];
        __syncthreads();
    }
};

template <int Fields>
__device__ C local_rhs(const Args& a, const Line& line, int s, int i, const Moments<Fields>& p,
                       const C* cache) {
    const int k = line.k, l = a.vs(s, i), u = a.ms(s, i);
    const size_t j = a.index(s, k, i), b = a.gyro(s, k, i);
    const C f = a.f[j], psi = a.psi(s, k, i), h = f + a.z[l] * psi;
    const double mass = a.mass[l];
    C field{}, adj{}, damp{};
#pragma unroll
    for (int r = 0; r < Fields; ++r) {
        const double gyro = (r ? a.bchi : a.bessel)[b];
        field += gyro * p.h[r];
        adj += a.weights[size_t(r) * a.ns * a.modes * a.nvel + j] * p.adj[r];
        damp += gyro * p.damp[r];
    }
    // D_v is skew. The metric adjoint supplies the neighbour-to-centre mass ratio.
    C skew{}, fourth = -6 * f;
    const int v = i / a.nm % a.nv;
#pragma unroll
    for (int d = -2; d <= 2; ++d) {
        if (!d || v + d < 0 || v + d >= a.nv) continue;
        const int t = l + d * a.nm;
        const C neighbor = a.f[a.index(s, k, i + d * a.nm)];
        const C hn = neighbor + a.z[t] * psi;
        const int c = abs(d) == 1 ? 8 : -1;
        skew += ((d < 0 ? -c : c) * (1 + a.mass[t] / mass)) * hn;
        fourth += (abs(d) == 1 ? 4 : -1) * neighbor;
    }
    C value = 0.5 * ((a.trap[u] / (12 * a.dv)) * skew + coupling(a, s, k, i) * field -
                     (1 / (mass * a.norm[s])) * adj);
    value += (cache ? cache[i] : line.damping(a, s, i)) - a.z[l] * damp;
    value += (a.disp_vp * a.abs_vp[u] / (12 * a.dv)) * fourth;
    const double drift = a.dx[l] * a.kx[k / a.ny] + a.dy[l] * a.ky[k % a.ny];
    C chi = psi;
    if (a.apar) chi += a.achi[j] * a.apar[a.cell(s, k)];
    const C drive = (a.scale * a.drive[(s * a.ny + k % a.ny) * a.nvel + i]) * chi - drift * h;
    value += C{-drive.y, drive.x} + a.hyper[k] * f;
    if (a.coll) value += a.coll[j];
    return value;
}

template <int Fields, int NV = 0, int NM = 0, int NSP = 0>
__global__ __launch_bounds__(block_size, 4) void sbp_kernel(Args a) {
    if constexpr (NV) {
        static_assert(Fields == 1);
        a.nv = NV;
        a.nm = NM;
        a.nvel = NSP * NV * NM;
        a.bpar = nullptr;
        if constexpr (NSP > 1) a.lift = nullptr;
    }
    extern __shared__ C scratch[];
    __shared__ Moments<Fields> partial[block_size / 32];
    const int k = blockIdx.x, first = blockIdx.y;
    if (!a.active[k]) {
        for (int i = threadIdx.x; i < a.nvel; i += blockDim.x)
            a.out[a.index(first, k, i)] = a.origin ? a.origin[i * a.ns + first] : C{};
        return;
    }
    const Line line(a, k);
    // the transpose of the rank-one surface update swaps average and lift
    const bool zonal = a.lift && fabs(a.ky[k % a.ny]) < 1e-10;
    Moments<Fields> surface{};
    if (zonal) {
        if (first) return;
#pragma unroll 1
        for (int s = 0; s < a.ns; ++s)
            surface.add(a, line, s, true, nullptr);
        surface.reduce(partial);
    }
#pragma unroll 1
    for (int s = first; s < (zonal ? a.ns : first + 1); ++s) {
        Moments<Fields> p{};
        C* cache = a.nvel <= cache_limit ? scratch + 2 * (a.nvel / a.nm) * a.rank : nullptr;
        p.add(a, line, s, false, cache);
        p.reduce(partial);
        if (zonal) {
            const double lift = a.lift[a.cell(s, k)];
            p.h[0] += lift * surface.h[0];
            p.adj[0] += a.average[s] * surface.adj[0];
            p.damp[0] += lift * surface.damp[0];
        }
        C* traces = cache ? cache + a.nvel : nullptr;
        const C* penalty = open_face(a, s, k, scratch, traces);
        for (int i = threadIdx.x; i < a.nvel; i += blockDim.x)
            a.out[a.index(s, k, i)] =
                local_rhs(a, line, s, i, p, cache) + line.orbit(a, s, i, penalty, traces);
        if (zonal) __syncthreads();
    }
}

using Real = ffi::Buffer<ffi::DataType::F64>;
using Complex = ffi::Buffer<ffi::DataType::C128>;
using Int = ffi::Buffer<ffi::DataType::S32>;
using Mask = ffi::Buffer<ffi::DataType::PRED>;

ffi::Error sbp(cudaStream_t stream, Complex f, Complex phi, Complex apar, Complex bpar, Complex coll,
               Complex origin, Real bessel, Real achi, Real bchi, Real mass, Real amp, Real z, Real norm,
               Real velocity, Real rows, Real trace, Int minus, Int plus, Mask active, Int slot, Real basis,
               Real correction, Real weights, Real gradient, Real average, Real lift, Real trap, Real abs_par,
               Real abs_vp, Real dx, Real dy, Real kx, Real ky, Real drive, Real hyper,
               ffi::Result<Complex> out, int32_t nv, int32_t nm, double dv, double disp_par, double disp_vp,
               double scale) {
    auto dims = f.dimensions();
    if (dims.size() != 4 || basis.dimensions().size() != 4 || weights.dimensions().size() != 5 ||
        dims[0] < 8 || nv <= 0 || nm <= 0 || dims[3] % (nv * nm))
        return ffi::Error::InvalidArgument("Invalid SBP 4-2 grid");
    const int ns = dims[0], ny = dims[2], modes = dims[1] * ny, nvel = dims[3];
    const int rank = basis.dimensions()[3], fields = weights.dimensions()[0];
    const size_t n = f.element_count(), cells = size_t(ns) * modes, vs = size_t(nvel) * ns;
    const size_t reduced = nvel / nm * rank;
    if (phi.element_count() != cells || out->element_count() != n || (fields != 1 && fields != 2) ||
        weights.element_count() != fields * n || gradient.element_count() != n ||
        bessel.element_count() != n / nv || (fields == 2 && bchi.element_count() != n / nv) ||
        (apar.element_count() > 1 && (apar.element_count() != cells || achi.element_count() != n)) ||
        (bpar.element_count() > 1 && (bpar.element_count() != cells || fields != 2)) ||
        (coll.element_count() > 1 && coll.element_count() != n) ||
        (origin.element_count() > 1 && origin.element_count() != vs) || mass.element_count() != vs ||
        amp.element_count() != vs || z.element_count() != vs || norm.element_count() != ns ||
        velocity.element_count() != nvel / nm || rows.element_count() != 24 || trace.element_count() != 4 ||
        minus.element_count() != modes || plus.element_count() != modes || active.element_count() != modes ||
        slot.element_count() != 2 * modes ||
        basis.element_count() != basis.dimensions()[0] * (nvel / nv) * rank ||
        correction.element_count() != basis.dimensions()[0] * reduced * reduced ||
        (lift.element_count() > 1 && (average.element_count() != ns || lift.element_count() != cells)) ||
        trap.element_count() != vs / nv || abs_par.element_count() != vs / nm ||
        abs_vp.element_count() != vs / nv || dx.element_count() != vs || dy.element_count() != vs ||
        kx.element_count() != dims[1] || ky.element_count() != ny || drive.element_count() != vs * ny ||
        hyper.element_count() != modes)
        return ffi::Error::InvalidArgument("Inconsistent SBP 4-2 coefficient sizes");

    auto optional = [](Complex b) { return b.element_count() > 1 ? (const C*)b.typed_data() : nullptr; };
    Args a{(const C*)f.typed_data(), (const C*)phi.typed_data(), optional(apar), optional(bpar),
           optional(coll), optional(origin), bessel.typed_data(), achi.typed_data(), bchi.typed_data(),
           mass.typed_data(), amp.typed_data(), z.typed_data(), norm.typed_data(), velocity.typed_data(),
           rows.typed_data(), trace.typed_data(), minus.typed_data(), plus.typed_data(), active.typed_data(),
           slot.typed_data(), basis.typed_data(), correction.typed_data(), weights.typed_data(),
           gradient.typed_data(), average.typed_data(), lift.element_count() > 1 ? lift.typed_data() : nullptr,
           trap.typed_data(), abs_par.typed_data(), abs_vp.typed_data(), dx.typed_data(), dy.typed_data(),
           kx.typed_data(), ky.typed_data(), drive.typed_data(), hyper.typed_data(), (C*)out->typed_data(),
           nv, nm, ns, ny, modes, nvel, rank, dv, disp_par, disp_vp, scale};
    const int threads = std::min(block_size, ((nvel + 31) / 32) * 32);
    const size_t bytes = (2 * reduced + (nvel <= cache_limit ? 2 * nvel : 0)) * sizeof(C);
    auto kernel = fields == 2 ? sbp_kernel<2> : sbp_kernel<1>;
    if (fields == 1 && nv == 32 && nm == 8 && nvel == 256) kernel = sbp_kernel<1, 32, 8, 1>;
    if (fields == 1 && nv == 32 && nm == 12 && nvel == 768 && !a.lift) kernel = sbp_kernel<1, 32, 12, 2>;
    if (bytes > 46 * 1024) {
        auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
    }
    kernel<<<dim3(modes, ns), threads, bytes, stream>>>(a);
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
    return ffi::Error::Success();
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(sbp_linear_rhs_ffi, sbp,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<Complex>().Arg<Complex>().Arg<Complex>().Arg<Complex>().Arg<Complex>().Arg<Complex>()
        .Arg<Real>().Arg<Real>().Arg<Real>().Arg<Real>().Arg<Real>().Arg<Real>().Arg<Real>()
        .Arg<Real>().Arg<Real>().Arg<Real>().Arg<Int>().Arg<Int>().Arg<Mask>().Arg<Int>()
        .Arg<Real>().Arg<Real>().Arg<Real>().Arg<Real>().Arg<Real>().Arg<Real>()
        .Arg<Real>().Arg<Real>().Arg<Real>().Arg<Real>().Arg<Real>().Arg<Real>().Arg<Real>()
        .Arg<Real>().Arg<Real>().Ret<Complex>()
        .Attr<int32_t>("nv").Attr<int32_t>("nm").Attr<double>("dv")
        .Attr<double>("disp_par").Attr<double>("disp_vp").Attr<double>("drive"));
