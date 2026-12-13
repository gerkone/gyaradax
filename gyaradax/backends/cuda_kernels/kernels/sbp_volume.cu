#include "xla/ffi/api/ffi.h"
#include <cuda_runtime.h>

namespace {
namespace ffi = xla::ffi;
using Z = double2;
constexpr int modes = 16, halo_rows = 3, planes = 5;
constexpr int max_moments = 4;
constexpr int shared_rows = 48 * 1024 / (sizeof(Z) * modes);
constexpr int rows = (shared_rows - 2 * halo_rows * planes) / (planes + max_moments);

__host__ __device__ constexpr int ring_size(int tile) {
    return (tile + 2 * halo_rows) * planes * modes;
}

// coeff packs maxwell, face scale, weighted inverse metric, drive and both drifts per (a,v,mu,s)
// scalars contains parallel damping / 12 and the two rk weights
struct Volume {
    const Z *g, *psi, *field, *adjoint, *projected, *apar, *face, *coll, *prev, *acc, *extra;
    const Z *origin;
    const float2 *spectrum;
    double plane_scale;
    const double *skin, *chi, *ampere, *coeff, *taps, *stream, *envelope;
    const double *speed, *trace, *weight;
    const double *kx, *ky, *hyper, *scalars;
    const double *peer, *basis;
    const int *links, *active, *wide, *slots;
    Z *out, *stage, *q, *t, *speed_q, *current;
    int nv, nm, ns, nk, width, count, nf, rank, na, reduced;

    __host__ __device__ int moment_count() const {
        return (q ? 2 : 0) + (speed_q != nullptr) + (current != nullptr);
    }
};

__device__ Z axpy(Z a, double c, Z b) {
    return {a.x + c * b.x, a.y + c * b.y};
}
__device__ Z iaxpy(Z a, double c, Z b) {
    return {a.x - c * b.y, a.y + c * b.x};
}
__device__ Z diff(Z a, Z b) {
    return {a.x - b.x, a.y - b.y};
}

__device__ Z physical(const Volume &p, size_t i, int j) {
    return p.skin ? axpy(p.g[i], p.skin[i], p.apar[j]) : p.g[i];
}

#if __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890
constexpr int resident_blocks = 2;
#else
constexpr int resident_blocks = 4;
#endif
__global__ __launch_bounds__(rows * modes, resident_blocks)
void sbp_volume(Volume p) {
    extern __shared__ Z smem[];
    int lane = threadIdx.x % modes, row = threadIdx.x / modes;
    int k = blockIdx.x * modes + lane;
    // balance the strips so the wide closure fits at both ends
    int tile = blockDim.x / modes;
    int padding = tile * gridDim.y - p.ns;
    int start = tile * blockIdx.y - padding * blockIdx.y / gridDim.y;
    int stop = tile * (blockIdx.y + 1) - padding * (blockIdx.y + 1) / gridDim.y;
    int s = start + row, a = blockIdx.z / p.nm, mu = blockIdx.z % p.nm;
    // cell indexes (a,mu,s), u adds the Fourier point, c below includes velocity
    int cell = blockIdx.z * p.ns + s, j = s * p.nk + k;
    size_t u = size_t(cell) * p.nk + k;
    bool live = s < stop && k < p.nk;
    size_t stride = size_t(p.nm) * p.ns * p.nk;
    size_t base = (size_t(a) * p.nv * p.nm + mu) * p.ns * p.nk;
    // keep the velocity window of each spatial row contiguous
    auto sample = [&](int r, int v) -> Z & {
        return smem[((r + halo_rows) * planes + v) * modes + lane];
    };
    auto moment = [&](int h) -> Z & {
        return smem[ring_size(tile) + h * blockDim.x + threadIdx.x];
    };
    int current_slot = 2 + (p.speed_q != nullptr);
    for (int h = 0; h < p.moment_count(); ++h) moment(h) = {};
    int side = s >= p.ns / 2, dist = side ? p.ns - 1 - s : s;
    int link = live ? p.links[side * p.nk + k] : -1;
    // each internal cut needs two rows, physical links also carry the peer trace
    int nrows = stop - start;
    int halo = -1;
    bool right = row >= halo_rows;
    int depth = row % halo_rows;
    int target = right ? nrows + depth : -1 - depth;
    if (k < p.nk && row < 2 * halo_rows) {
        int l = start + target;
        if (l >= 0 && l < p.ns) {
            if (depth < 2) halo = l * p.nk + k;
        } else {
            int peer = p.links[right * p.nk + k];
            if (peer >= 0 && depth < p.width)
                halo = (right ? depth : p.ns - 1 - depth) * p.nk + peer;
        }
    }
    // only the current plane crosses threads, v-3 was last read locally at v-1
    if (live) {
        sample(row, 3) = {};
        sample(row, 4) = {};
        sample(row, 0) = physical(p, base + j, j);
        sample(row, 1) = p.nv > 1 ? physical(p, base + stride + j, j) : Z{};
    }
#pragma unroll 1
    for (int v = 0; v < p.nv; ++v) {
        size_t off = base + v * stride, i = off + j;
        int av = a * p.nv + v, c = (av * p.nm + mu) * p.ns + s;
        float2 nl = p.spectrum && live ? __ldg(p.spectrum + i) : float2{};
        if (live)
            sample(row, (v + 2) % planes) = v + 2 < p.nv ? physical(p, i + 2 * stride, j) : Z{};
        int plane = v % planes;
        if (row < 2 * halo_rows)
            sample(target, plane) = halo >= 0 ? physical(p, off + halo, halo) : Z{};
        __syncthreads();
        if (live) {
            Z f = sample(row, plane);
            // Open and linked rows each pack six stencil weights, the field
            // lift and the outgoing adjoint moment weight.
            const double *sp = p.stream + 8 * ((link >= 0) * p.count + c);
            Z orbit = axpy({}, sp[0], f);
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                Z other = sample(row + (d < 2 ? d - 2 : d - 1), plane);
                orbit = axpy(orbit, sp[d + 1], diff(other, f));
            }
            if (p.wide[s] != s) {
                orbit = axpy(orbit, sp[5], diff(sample(p.wide[s] - start, plane), f));
            }
            double envelope = p.envelope[av];
            orbit = axpy(orbit, envelope, p.field[u + (envelope < 0) * p.reduced]);
            const double *coeff = p.coeff + 6 * c;
            if (dist < p.width) {
                if (link >= 0) {
                    for (int d = 0; d < p.width; ++d) {
                        int h = side ? nrows + d : -1 - d;
                        orbit = axpy(orbit, p.peer[size_t(c) * p.width + d], sample(h, plane));
                    }
                } else {
                    int slot = p.slots[side * p.nk + k];
                    if (slot >= 0) {
                        Z correction{};
                        for (int r = 0; r < p.rank; ++r) {
                            size_t b = (size_t(slot) * p.na * p.nm + blockIdx.z) * p.rank + r;
                            correction = axpy(correction, p.basis[b],
                                              p.face[size_t(av * p.rank + r) * p.nf + slot]);
                        }
                        orbit = axpy(orbit, -p.trace[dist] * coeff[1], correction);
                    }
                }
            }
            const double *w = p.taps + 5 * c;
            Z local = axpy({}, w[0], sample(row, (v + 3) % planes));
            local = axpy(local, w[1], sample(row, (v + 4) % planes));
            local = axpy(local, w[2], f);
            local = axpy(local, w[3], sample(row, (v + 1) % planes));
            local = axpy(local, w[4], sample(row, (v + 2) % planes));
            Z psi = __ldg(p.psi + u);
            double lift = sp[6];
            Z parallel = axpy(axpy(orbit, 1, local), lift, psi);
            parallel = axpy(parallel, -0.5 * coeff[2], __ldg(p.adjoint + u));
            parallel = axpy(parallel, -p.scalars[0] * coeff[0], __ldg(p.projected + u));

            double drift = coeff[4] * p.kx[k] + coeff[5] * p.ky[k];

            double drive = coeff[3] * p.ky[k];
            Z y = iaxpy({}, -drift, f);
            y = iaxpy(y, drive - drift * coeff[0], psi);
            if (p.apar) y = iaxpy(y, drive * p.chi[i], p.apar[j]);
            y = axpy(y, p.hyper[k], f);
            if (p.coll) y = axpy(y, 1, p.coll[i]);
            if (p.active[k])
                y = axpy(y, 1, parallel);
            else
                y = p.origin ? p.origin[c] : Z{};
            if (!p.acc && !p.prev) {
                p.out[i] = y;
            } else {
                if (p.spectrum) {
                    y = axpy(y, p.plane_scale, {double(nl.x), double(nl.y)});
                } else if (p.extra) {
                    y = axpy(y, 1, p.extra[i]);
                }
                Z sum{};
                if (p.out) {
                    Z a;
                    if (p.acc)
                        a = p.acc[i];
                    else {
                        Z g0 = p.prev[i];
                        // Stage two reconstructs g0 + dt*k1/6 from the mixed half-step.
                        a = axpy(g0, 1.0 / 3.0, diff(p.skin ? p.g[i] : f, g0));
                    }
                    sum = axpy(a, p.scalars[1], y);
                    p.out[i] = sum;
                }
                Z next = sum;
                if (p.stage) {
                    next = axpy(p.prev[i], p.scalars[2], y);
                    p.stage[i] = next;
                }
                moment(0) = axpy(moment(0), p.weight[v], next);
                moment(1) = axpy(moment(1), sp[7], next);
                if (p.speed_q) moment(2) = axpy(moment(2), p.weight[v] * p.speed[v], next);
                if (p.current)
                    moment(current_slot) = axpy(moment(current_slot), p.ampere[i], next);
            }
        }
    }
    if (live && (p.acc || p.prev)) {
        p.q[u] = moment(0);
        p.t[u] = moment(1);
        if (p.speed_q) p.speed_q[u] = moment(2);
        if (p.current) p.current[u] = moment(current_slot);
    }
}

using Complex = ffi::Buffer<ffi::DataType::C128>;
using Real = ffi::Buffer<ffi::DataType::F64>;
using Index = ffi::Buffer<ffi::DataType::S32>;

ffi::Error launch(cudaStream_t stream, double plane_scale, ffi::RemainingArgs args,
                  ffi::Result<Complex> out, ffi::Result<Complex> stage, ffi::Result<Complex> q,
                  ffi::Result<Complex> t, ffi::Result<Complex> speed_q,
                  ffi::Result<Complex> current) {
    // The distribution, trace and open-face basis determine the extents.
    auto g = args.get<Complex>(0);
    auto trace = args.get<Real>(19);
    if (!g || !trace || g->dimensions().size() != 6)
        return ffi::Error::InvalidArgument("invalid SBP volume dimensions");
    auto shape = g->dimensions();
    int na = shape[0], nv = shape[1], nm = shape[2], ns = shape[3], nx = shape[4], ny = shape[5];
    int width = trace->element_count();
    size_t nk = size_t(nx) * ny, cells = size_t(na) * nm * ns;
    size_t count = cells * nv, n = count * nk, reduced = cells * nk;
    if ((width != 2 && width != 3) || ns < (width == 2 ? 5 : 8) || nv < 1 || nk == 0 ||
        na * nm < 1 || na * nm > 65535 || ns > rows * 65535 || reduced > INT_MAX ||
        count > INT_MAX / 16)
        return ffi::Error::InvalidArgument("unsupported SBP volume extent");

    auto basis = args.get<Real>(29);
    if (!basis || basis->dimensions().size() != 4 || basis->dimensions()[0] > 2 * nk ||
        basis->dimensions()[1] != na || basis->dimensions()[2] != nm || basis->dimensions()[3] > nm)
        return ffi::Error::InvalidArgument("invalid SBP face basis");
    Volume p{};
    p.reduced = reduced;
    p.na = na;
    p.nf = basis->dimensions()[0];
    p.rank = basis->dimensions()[3];
    p.nv = nv;
    p.nm = nm;
    p.ns = ns;
    p.nk = nk;
    p.width = width;
    p.count = count;
    bool valid = true;
    int index = 0;
    auto read = [&](auto &ptr, auto buffer, size_t size, bool optional = false) {
        if (!buffer ||
            (buffer->element_count() != size && !(optional && !buffer->element_count()))) {
            valid = false;
        } else if (buffer->element_count()) {
            using Ptr = std::remove_reference_t<decltype(ptr)>;
            ptr = reinterpret_cast<Ptr>(buffer->untyped_data());
        }
    };
    auto z = [&](const Z *&ptr, size_t size, bool optional = false) {
        read(ptr, args.get<Complex>(index++), size, optional);
    };
    auto real = [&](const double *&ptr, size_t size, bool optional = false) {
        read(ptr, args.get<Real>(index++), size, optional);
    };
    z(p.g, n);
    z(p.psi, reduced);
    z(p.field, 2 * reduced);
    z(p.adjoint, reduced);
    z(p.projected, reduced);
    z(p.apar, ns * nk, true);
    z(p.face, size_t(na) * nv * p.rank * p.nf);
    z(p.coll, n, true);
    z(p.prev, n, true);
    z(p.acc, n, true);
    bool rk = p.acc || p.prev;
    // Operand 10 is either an unscaled plane spectrum or the full cuFFT result.
    p.plane_scale = plane_scale;
    if (plane_scale)
        read(p.spectrum, args.get<ffi::Buffer<ffi::DataType::C64>>(index++), n);
    else
        z(p.extra, n, true);
    real(p.skin, n, true);
    real(p.chi, p.apar ? n : 0);
    real(p.ampere, p.apar && rk ? n : 0);
    real(p.coeff, 6 * count);
    real(p.taps, 5 * count);
    real(p.stream, 16 * count);
    real(p.envelope, na * nv);
    real(p.speed, nv, true);
    real(p.trace, width);
    real(p.weight, nv);
    real(p.kx, nk);
    real(p.ky, nk);
    real(p.hyper, nk);
    real(p.scalars, 3);
    read(p.links, args.get<Index>(index++), 2 * nk);
    read(p.active, args.get<Index>(index++), nk);
    read(p.wide, args.get<Index>(index++), ns);
    real(p.peer, count * width);
    real(p.basis, size_t(p.nf) * na * nm * p.rank);
    z(p.origin, count, true);
    read(p.slots, args.get<Index>(index++), 2 * nk);
    auto output = [&](ffi::Result<Complex> result, size_t size) -> Z * {
        if (result->element_count() != size) valid = false;
        return size ? reinterpret_cast<Z *>(result->untyped_data()) : nullptr;
    };
    // Stages one and two have no input accumulator. Only stage one
    // omits the output too. Standalone RHS calls always need a full output.
    bool defer = p.prev && !p.acc && !out->element_count();
    p.out = output(out, defer ? 0 : n);
    p.stage = output(stage, p.prev ? n : 0);
    p.q = output(q, rk ? reduced : 0);
    p.t = output(t, rk ? reduced : 0);
    p.speed_q = output(speed_q, rk && p.speed ? reduced : 0);
    p.current = output(current, rk && p.apar ? reduced : 0);
    if (!valid || (p.skin && !p.apar))
        return ffi::Error::InvalidArgument("inconsistent SBP volume buffers");

    int strips = (ns + rows - 1) / rows;
    int tile = (ns + strips - 1) / strips;
    dim3 grid((nk + modes - 1) / modes, strips, na * nm);
    size_t bytes = (ring_size(tile) + p.moment_count() * tile * modes) * sizeof(Z);
    sbp_volume<<<grid, tile * modes, bytes, stream>>>(p);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(sbp_volume_ffi, launch,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Attr<double>("plane_scale")
                                  .RemainingArgs()
                                  .Ret<Complex>()
                                  .Ret<Complex>()
                                  .Ret<Complex>()
                                  .Ret<Complex>()
                                  .Ret<Complex>()
                                  .Ret<Complex>());
