#include "sbp.cuh"

namespace {
using namespace sbp;
constexpr int modes = 16, planes = 5;
constexpr int large_tile = 18, small_tile = 14;

struct VolumeCfg {
    int halo_rows;
    int upwind_rank;
    bool has_apar;
    bool rk;

    consteval bool upwind() const { return upwind_rank != 0; }
};

template <VolumeCfg Cfg> consteval int volume_rows() {
    constexpr int shared_rows = default_shared_bytes / (sizeof(Z) * modes);
    if constexpr (!Cfg.upwind()) return (shared_rows - 2 * Cfg.halo_rows * planes) / (planes + 4);
    // three outgoing moments and two correction buffers with three halo rows
    static_assert((small_tile + 2 * Cfg.halo_rows) * planes + 3 * small_tile +
                      2 * (small_tile + 3) <= shared_rows);
    return small_tile;
}

template <VolumeCfg Cfg> consteval int ring_size(int tile) {
    return (tile + 2 * Cfg.halo_rows) * planes * modes;
}

struct Upwind {
    const double *basis;
    const Z *left, *next;
};

struct Curvature {
    const Z *projected;
    const double *speed;
    Z *speed_q;
};

template <VolumeCfg Cfg> struct Volume {
    [[no_unique_address]] OptionalField<Cfg.upwind(), Upwind> up;
    [[no_unique_address]] OptionalField<!Cfg.upwind(), Curvature> cur;
    const Z *g, *psi, *field, *adjoint, *face, *coll;
    [[no_unique_address]] OptionalField<Cfg.rk, const Z *> prev;
    [[no_unique_address]] OptionalField<Cfg.rk, const Z *, 1> acc;
    [[no_unique_address]] OptionalField<Cfg.rk, const Z *, 2> extra;
    const Z *origin;
    [[no_unique_address]] OptionalField<Cfg.rk, const float2 *> spectrum;
    [[no_unique_address]] OptionalField<Cfg.rk, double> plane_scale;
    [[no_unique_address]] OptionalField<Cfg.has_apar, const Z *> apar;
    [[no_unique_address]] OptionalField<Cfg.has_apar, const double *> skin;
    [[no_unique_address]] OptionalField<Cfg.has_apar, const double *, 1> chi;
    [[no_unique_address]] OptionalField<Cfg.has_apar && Cfg.rk, const double *, 2> ampere;
    [[no_unique_address]] OptionalField<Cfg.has_apar && Cfg.rk, Z *> current;
    const double *coeff, *taps, *stream, *envelope;
    const double *trace;
    [[no_unique_address]] OptionalField<Cfg.rk, const double *> weight;
    const double *kx, *ky, *hyper, *scalars;
    const double *peer, *basis;
    const int *links, *active, *wide, *slots;
    Z *out;
    [[no_unique_address]] OptionalField<Cfg.rk, Z *> stage;
    [[no_unique_address]] OptionalField<Cfg.rk, Z *, 1> q;
    [[no_unique_address]] OptionalField<Cfg.rk, Z *, 2> t;
    int nv, nm, ns, nk, width, count, nf, face_rank, na, reduced;

    __host__ __device__ int current_slot() const {
        if constexpr (Cfg.upwind())
            return 2;
        else
            return 2 + (cur.value.speed_q != nullptr);
    }

    __host__ __device__ int moment_count() const {
        if constexpr (!Cfg.rk)
            return 0;
        else
            return q.value ? current_slot() + Cfg.has_apar : 0;
    }
};

__device__ __forceinline__ double2 load2(const double *ptr) {
    return __ldg(reinterpret_cast<const double2 *>(ptr));
}

__device__ Z iaxpy(Z a, double c, Z b) { return {a.x - c * b.y, a.y + c * b.x}; }
__device__ Z diff(Z a, Z b) { return {a.x - b.x, a.y - b.y}; }

template <VolumeCfg Cfg> __device__ Z physical(const Volume<Cfg> &p, size_t i, int j) {
    if constexpr (Cfg.has_apar) {
        if (p.skin.value) return axpy(p.g[i], p.skin.value[i], __ldg(p.apar.value + j));
    }
    return p.g[i];
}

template <VolumeCfg Cfg>
__device__ Z correction(const Volume<Cfg> &p, int amu, int av, int pos, int next) {
    constexpr int upwind_rank = Cfg.upwind_rank;
    int stride = p.ns * p.nk;
    auto &up = p.up.value;
    Z value{};
#pragma unroll
    for (int r = 0; r < upwind_rank; ++r) {
        size_t b = size_t(amu * upwind_rank + r) * stride;
        size_t i = size_t(av * upwind_rank + r) * stride + pos;
        value = axpy(value, __ldg(up.basis + b + pos), __ldg(up.left + i));
        value = axpy(value, __ldg(up.basis + b + next), __ldg(up.next + i));
    }
    return value;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
constexpr int upwind_max_rows = large_tile, upwind_resident = 3;
#else
constexpr int upwind_max_rows = small_tile, upwind_resident = resident_blocks;
#endif
template <VolumeCfg Cfg> consteval int launch_threads() {
    return (Cfg.upwind() ? upwind_max_rows : volume_rows<Cfg>()) * modes;
}
template <VolumeCfg Cfg> consteval int launch_blocks() {
    return Cfg.upwind() ? upwind_resident : resident_blocks;
}
template <VolumeCfg Cfg>
__global__ __launch_bounds__(launch_threads<Cfg>(),
                             launch_blocks<Cfg>()) void sbp_volume(Volume<Cfg> p) {
    constexpr int halo_rows = Cfg.halo_rows;
    constexpr int padding_words = ring_size<Cfg>(0);
    extern __shared__ Z smem[];
    int lane = threadIdx.x % modes, row = threadIdx.x / modes;
    int kb = blockIdx.x, a = blockIdx.z / p.nm, mu = blockIdx.z % p.nm, amu = blockIdx.z;
    if constexpr (Cfg.upwind()) {
        kb = blockIdx.x / p.nm;
        mu = blockIdx.x - kb * p.nm;
        a = blockIdx.z;
        amu = a * p.nm + mu;
    }
    int k = kb * modes + lane;
    // balance the strips so the wide closure fits at both ends
    int tile = blockDim.x / modes;
    auto [start, stop] = strip_bounds(tile, blockIdx.y, gridDim.y, p.ns);
    int s = start + row;
    // cell indexes (a,mu,s), u adds the fourier point, c includes velocity
    int cell = amu * p.ns + s, j = s * p.nk + k;
    size_t u = size_t(cell) * p.nk + k;
    bool live = s < stop && k < p.nk;
    size_t stride = size_t(p.nm) * p.ns * p.nk;
    size_t base = (size_t(a) * p.nv * p.nm + mu) * p.ns * p.nk;
    // keep the velocity window of each spatial row contiguous
    auto sample = [&](int r, int v) -> Z & {
        return smem[((r + halo_rows) * planes + v) * modes + lane];
    };
    auto moment = [&](int h) -> Z & {
        return smem[padding_words + tile * planes * modes + h * blockDim.x + threadIdx.x];
    };
    auto corr = [&](int buf, int r) -> Z & {
        int base_corr = padding_words + (planes * tile + p.moment_count() * tile) * modes;
        return smem[base_corr + (buf * (tile + 3) + r + 2) * modes + lane];
    };
    if constexpr (Cfg.rk) {
        for (int h = 0; h < p.moment_count(); ++h)
            moment(h) = {};
    }
    int side = s >= p.ns / 2, dist = side ? p.ns - 1 - s : s;
    int link = live ? __ldg(p.links + side * p.nk + k) : -1;
    // physical links also carry the peer trace
    int nrows = stop - start;
    Chain chain{p.links, p.ns, p.nk};
    int halo = -1, halo_s = 0, halo_k = 0;
    bool right = row >= halo_rows;
    int depth = row % halo_rows;
    int target = right ? nrows + depth : -1 - depth;
    if (k < p.nk && row < 2 * halo_rows) {
        int l = start + target;
        if (l >= 0 && l < p.ns) {
            if (depth < (Cfg.upwind() ? 3 : 2)) {
                halo = l * p.nk + k;
                halo_s = l;
                halo_k = k;
            }
        } else {
            int peer = __ldg(p.links + right * p.nk + k);
            if (peer >= 0 && depth < p.width) {
                halo_s = right ? depth : p.ns - 1 - depth;
                halo_k = peer;
                halo = halo_s * p.nk + peer;
            }
        }
    }
    int next_j = 0, next_h = 0;
    if constexpr (Cfg.upwind()) {
        if (live) [[likely]]
            next_j = chain.correction_next(j, s, k);
        if ((row < 2 * halo_rows) && (depth < (right ? 1 : 2)) && halo >= 0)
            next_h = chain.correction_next(halo, halo_s, halo_k);
    }
    // only the current plane crosses threads, v-3 was last read locally at v-1
    if (live) [[likely]] {
        sample(row, 3) = {};
        sample(row, 4) = {};
        sample(row, 0) = physical(p, base + j, j);
        sample(row, 1) = p.nv > 1 ? physical(p, base + stride + j, j) : Z{};
    }
    // Prime the halo and correction buffers before the first velocity barrier.
    if constexpr (Cfg.upwind()) {
        if (row < 2 * halo_rows)
            sample(target, 0) = halo >= 0 ? physical(p, base + halo, halo) : Z{};
        int av0 = a * p.nv;
        if (live) [[likely]]
            corr(0, row) = correction<Cfg>(p, amu, av0, j, next_j);
        if ((row < 2 * halo_rows) && (depth < (right ? 1 : 2)))
            corr(0, target) = halo >= 0 ? correction<Cfg>(p, amu, av0, halo, next_h) : Z{};
    }
#pragma unroll 1
    for (int v = 0; v < p.nv; ++v) {
        size_t off = base + v * stride, i = off + j;
        int av = a * p.nv + v, c = (av * p.nm + mu) * p.ns + s;
        OptionalField<Cfg.rk, float2> nl{};
        if constexpr (!Cfg.upwind() && Cfg.rk) {
            if (live && p.spectrum.value) nl.value = __ldg(p.spectrum.value + i);
        }
        if (live) [[likely]]
            sample(row, (v + 2) % planes) = v + 2 < p.nv ? physical(p, i + 2 * stride, j) : Z{};
        int plane = v % planes;
        if constexpr (!Cfg.upwind()) {
            if (row < 2 * halo_rows)
                sample(target, plane) = halo >= 0 ? physical(p, off + halo, halo) : Z{};
        }
        __syncthreads();
        if constexpr (Cfg.upwind()) {
            if (v + 1 < p.nv) [[likely]] {
                if (row < 2 * halo_rows)
                    sample(target, (v + 1) % planes) =
                        halo >= 0 ? physical(p, off + stride + halo, halo) : Z{};
                int nbuf = (v + 1) & 1;
                if (live) [[likely]]
                    corr(nbuf, row) = correction<Cfg>(p, amu, av + 1, j, next_j);
                if ((row < 2 * halo_rows) && (depth < (right ? 1 : 2)))
                    corr(nbuf, target) =
                        halo >= 0 ? correction<Cfg>(p, amu, av + 1, halo, next_h) : Z{};
            }
        }
        if (live) [[likely]] {
            Z f = sample(row, plane);
            // select the open or linked stencil and outgoing moment weights
            const double *sp = p.stream + (Cfg.upwind() ? 10 : 8) * ((link >= 0) * p.count + c);
            double2 sp01 = load2(sp + 0);
            Z orbit = axpy({}, sp01.x, f);
            orbit = axpy(orbit, sp01.y, diff(sample(row - 2, plane), f));
            double2 sp23 = load2(sp + 2);
            orbit = axpy(orbit, sp23.x, diff(sample(row - 1, plane), f));
            orbit = axpy(orbit, sp23.y, diff(sample(row + 1, plane), f));
            double2 sp45 = load2(sp + 4);
            orbit = axpy(orbit, sp45.x, diff(sample(row + 2, plane), f));
            if constexpr (Cfg.upwind()) {
                double2 sp89 = load2(sp + 8);
                int cbuf = v & 1;
                orbit = axpy(orbit, sp89.x, sample(row - 3, plane));
                orbit = axpy(orbit, sp89.y, sample(row + 3, plane));
                Z flux = axpy(diff(corr(cbuf, row - 2), corr(cbuf, row + 1)), 3,
                              diff(corr(cbuf, row), corr(cbuf, row - 1)));
                orbit = axpy(orbit, -p.scalars[0] * __ldg(p.coeff + 6 * c + 1), flux);
            }
            int wide_s = __ldg(p.wide + s);
            if (wide_s != s) [[unlikely]] {
                orbit = axpy(orbit, sp45.y, diff(sample(wide_s - start, plane), f));
            }
            double envelope = __ldg(p.envelope + av);
            orbit = axpy(orbit, envelope, __ldg(p.field + u + (envelope < 0) * p.reduced));
            const double *coeff = p.coeff + 6 * c;
            if (dist < p.width) [[unlikely]] {
                if (link >= 0) {
                    int width = (Cfg.upwind() || halo_rows == 4) ? halo_rows : p.width;
                    constexpr int taps = (Cfg.upwind() || halo_rows == 4) ? halo_rows : 1;
#pragma unroll taps
                    for (int d = 0; d < width; ++d) {
                        int h = side ? nrows + d : -1 - d;
                        orbit = axpy(orbit, __ldg(p.peer + size_t(c) * width + d), sample(h, plane));
                    }
                } else {
                    int slot = __ldg(p.slots + side * p.nk + k);
                    if (slot >= 0) {
                        Z correction{};
                        for (int r = 0; r < p.face_rank; ++r) {
                            size_t b = (size_t(slot) * p.na * p.nm + amu) * p.face_rank + r;
                            correction = axpy(correction, __ldg(p.basis + b),
                                              __ldg(p.face + size_t(av * p.face_rank + r) * p.nf + slot));
                        }
                        orbit = axpy(orbit, -__ldg(p.trace + dist) * __ldg(coeff + 1), correction);
                    }
                }
            }
            const double *w = p.taps + 5 * c;
            Z local = axpy({}, __ldg(w + 0), sample(row, (v + 3) % planes));
            local = axpy(local, __ldg(w + 1), sample(row, (v + 4) % planes));
            local = axpy(local, __ldg(w + 2), f);
            local = axpy(local, __ldg(w + 3), sample(row, (v + 1) % planes));
            local = axpy(local, __ldg(w + 4), sample(row, (v + 2) % planes));
            Z psi = __ldg(p.psi + u);
            double2 sp67 = load2(sp + 6);
            Z parallel = axpy(axpy(orbit, 1, local), sp67.x, psi);
            double2 cf01 = load2(coeff + 0);
            double2 cf23 = load2(coeff + 2);
            parallel = axpy(parallel, -0.5 * cf23.x, __ldg(p.adjoint + u));
            if constexpr (!Cfg.upwind())
                parallel =
                    axpy(parallel, -p.scalars[0] * cf01.x, __ldg(p.cur.value.projected + u));

            double2 cf45 = load2(coeff + 4);
            double ky_k = __ldg(p.ky + k);
            double drift = cf45.x * __ldg(p.kx + k) + cf45.y * ky_k;
            double drive = cf23.y * ky_k;
            Z y = iaxpy({}, -drift, f);
            y = iaxpy(y, __fma_rn(-drift, cf01.x, drive), psi);
            if constexpr (Cfg.has_apar)
                y = iaxpy(y, drive * p.chi.value[i], __ldg(p.apar.value + j));
            y = axpy(y, __ldg(p.hyper + k), f);
            if (p.coll) y = axpy(y, 1, p.coll[i]);
            if (__ldg(p.active + k)) [[likely]]
                y = axpy(y, 1, parallel);
            else
                y = p.origin ? __ldg(p.origin + c) : Z{};
            if constexpr (!Cfg.rk) {
                p.out[i] = y;
            } else {
                if (p.spectrum.value) {
                    if constexpr (Cfg.upwind()) nl.value = __ldg(p.spectrum.value + i);
                    y = axpy(y, p.plane_scale.value, {double(nl.value.x), double(nl.value.y)});
                } else if (p.extra.value) {
                    y = axpy(y, 1, p.extra.value[i]);
                }
                Z sum{};
                if (p.out) {
                    Z a;
                    if (p.acc.value)
                        a = p.acc.value[i];
                    else {
                        Z g0 = p.prev.value[i];
                        // reconstruct g0 + dt*k1/6 from the mixed half-step
                        Z mixed = f;
                        if constexpr (Cfg.has_apar) {
                            if (p.skin.value) mixed = p.g[i];
                        }
                        a = axpy(g0, 1.0 / 3.0, diff(mixed, g0));
                    }
                    sum = axpy(a, p.scalars[1], y);
                    p.out[i] = sum;
                }
                Z next = sum;
                if (p.stage.value) {
                    next = axpy(p.prev.value[i], p.scalars[2], y);
                    p.stage.value[i] = next;
                }
                double wv = __ldg(p.weight.value + v);
                moment(0) = axpy(moment(0), wv, next);
                moment(1) = axpy(moment(1), sp67.y, next);
                if constexpr (!Cfg.upwind()) {
                    if (p.cur.value.speed_q)
                        moment(2) = axpy(moment(2), wv * __ldg(p.cur.value.speed + v), next);
                }
                if constexpr (Cfg.has_apar)
                    moment(p.current_slot()) =
                        axpy(moment(p.current_slot()), p.ampere.value[i], next);
            }
        }
    }
    if constexpr (Cfg.rk) {
        if (live) {
            p.q.value[u] = moment(0);
            p.t.value[u] = moment(1);
            if constexpr (!Cfg.upwind()) {
                if (p.cur.value.speed_q) p.cur.value.speed_q[u] = moment(2);
            }
            if constexpr (Cfg.has_apar) p.current.value[u] = moment(p.current_slot());
        }
    }
}

// positional inputs to the sbp_volume_ffi call in _sbp.py
enum Operand {
    G, PSI, FIELD, ADJOINT, PROJECTED, APAR, FACE, COLL, PREV, ACC, EXTRA,
    SKIN, CHI, AMPERE, COEFF, TAPS, STREAM, ENVELOPE, SPEED, TRACE, WEIGHT,
    KX, KY, HYPER, SCALARS, LINKS, ACTIVE, WIDE, PEER, BASIS, ORIGIN, SLOTS,
    UP_BASIS, UP_LEFT, UP_NEXT, OPERAND_COUNT
};

ffi::Error launch(cudaStream_t stream, double plane_scale, ffi::RemainingArgs args,
                  ffi::Result<Complex> out, ffi::Result<Complex> stage, ffi::Result<Complex> q,
                  ffi::Result<Complex> t, ffi::Result<Complex> speed_q,
                  ffi::Result<Complex> current) {
    if (args.size() != OPERAND_COUNT)
        return ffi::Error::InvalidArgument("invalid SBP volume arguments");
    auto g = args.get<Complex>(G);
    auto trace = args.get<Real>(TRACE);
    if (!g || !trace || g->dimensions().size() != 6)
        return ffi::Error::InvalidArgument("invalid SBP volume dimensions");
    auto shape = g->dimensions();
    int na = shape[0], nv = shape[1], nm = shape[2], ns = shape[3], nx = shape[4], ny = shape[5];
    int width = trace->element_count();
    size_t nk = size_t(nx) * ny, cells = size_t(na) * nm * ns;
    size_t count = cells * nv, n = count * nk, reduced = cells * nk;
    if ((width != 2 && width != 3 && width != 4) || ns < (width == 2 ? 5 : 8) || nv < 1 ||
        nk == 0 || na * nm < 1 || na * nm > 65535 || reduced > INT_MAX || count > INT_MAX / 16)
        return ffi::Error::InvalidArgument("unsupported SBP volume extent");

    auto basis = args.get<Real>(BASIS);
    if (!basis || basis->dimensions().size() != 4 || basis->dimensions()[0] > 2 * nk ||
        basis->dimensions()[1] != na || basis->dimensions()[2] != nm || basis->dimensions()[3] > nm)
        return ffi::Error::InvalidArgument("invalid SBP face basis");
    auto apar = args.get<Complex>(APAR);
    if (!apar) return ffi::Error::InvalidArgument("invalid SBP apar");
    auto up_basis = args.get<Real>(UP_BASIS);
    if (!up_basis)
        return ffi::Error::InvalidArgument("missing SBP upwind basis");
    int upwind_rank = 0;
    if (up_basis->element_count()) {
        auto dims = up_basis->dimensions();
        if (width < 3 || dims.size() != 6 || (dims[2] != 1 && dims[2] != 2) || count > INT_MAX / 20)
            return ffi::Error::InvalidArgument("invalid SBP upwind basis");
        upwind_rank = dims[2];
    }
    auto prev_arg = args.get<Complex>(PREV);
    auto acc_arg = args.get<Complex>(ACC);
    if (!prev_arg || !acc_arg) return ffi::Error::InvalidArgument("invalid SBP RK buffers");
    bool is_rk = acc_arg->element_count() || prev_arg->element_count();
    if (!is_rk && plane_scale)
        return ffi::Error::InvalidArgument("plane spectrum requires an SBP RK stage");
    auto run = [&]<VolumeCfg Cfg>() -> ffi::Error {
        constexpr int rows = volume_rows<Cfg>();
        if (ns > rows * 65535) return ffi::Error::InvalidArgument("too many SBP strips");
        Volume<Cfg> p{};
        p.reduced = reduced;
        p.na = na;
        p.nf = basis->dimensions()[0];
        p.face_rank = basis->dimensions()[3];
        p.nv = nv;
        p.nm = nm;
        p.ns = ns;
        p.nk = nk;
        p.width = width;
        p.count = count;
        bool valid = true;
        auto read = [&](auto &ptr, auto buffer, size_t size, bool optional = false) {
            if (!buffer ||
                (buffer->element_count() != size && !(optional && !buffer->element_count()))) {
                valid = false;
            } else if (buffer->element_count()) {
                using Ptr = std::remove_reference_t<decltype(ptr)>;
                ptr = reinterpret_cast<Ptr>(buffer->untyped_data());
            }
        };
        auto z = [&](Operand slot, const Z *&ptr, size_t size, bool optional = false) {
            read(ptr, args.get<Complex>(slot), size, optional);
        };
        auto real = [&](Operand slot, const double *&ptr, size_t size, bool optional = false) {
            read(ptr, args.get<Real>(slot), size, optional);
        };
        const Z *unused_z{};
        const double *unused_real{};
        read(p.g, g, n);
        z(PSI, p.psi, reduced);
        z(FIELD, p.field, 2 * reduced);
        z(ADJOINT, p.adjoint, reduced);
        if constexpr (Cfg.upwind())
            z(PROJECTED, unused_z, 0);
        else
            z(PROJECTED, p.cur.value.projected, reduced);
        if constexpr (Cfg.has_apar) read(p.apar.value, apar, ns * nk);
        z(FACE, p.face, size_t(na) * nv * p.face_rank * p.nf);
        z(COLL, p.coll, n, true);
        if constexpr (Cfg.rk) {
            read(p.prev.value, prev_arg, n, true);
            read(p.acc.value, acc_arg, n, true);
            p.plane_scale.value = plane_scale;
            if (plane_scale)
                read(p.spectrum.value, args.get<ffi::Buffer<ffi::DataType::C64>>(EXTRA), n);
            else
                z(EXTRA, p.extra.value, n, true);
        } else {
            z(EXTRA, unused_z, 0);
        }
        if constexpr (Cfg.has_apar) {
            real(SKIN, p.skin.value, n, true);
            real(CHI, p.chi.value, n);
        } else {
            real(SKIN, unused_real, 0);
            real(CHI, unused_real, 0);
        }
        if constexpr (Cfg.has_apar && Cfg.rk)
            real(AMPERE, p.ampere.value, n);
        else
            real(AMPERE, unused_real, 0);
        real(COEFF, p.coeff, 6 * count);
        real(TAPS, p.taps, 5 * count);
        real(STREAM, p.stream, (Cfg.upwind() ? 20 : 16) * count);
        real(ENVELOPE, p.envelope, na * nv);
        if constexpr (Cfg.upwind())
            real(SPEED, unused_real, 0);
        else
            real(SPEED, p.cur.value.speed, nv, true);
        read(p.trace, trace, width);
        if constexpr (Cfg.rk)
            real(WEIGHT, p.weight.value, nv);
        else
            real(WEIGHT, unused_real, 0);
        real(KX, p.kx, nk);
        real(KY, p.ky, nk);
        real(HYPER, p.hyper, nk);
        real(SCALARS, p.scalars, 3);
        read(p.links, args.get<Index>(LINKS), 2 * nk);
        read(p.active, args.get<Index>(ACTIVE), nk);
        read(p.wide, args.get<Index>(WIDE), ns);
        real(PEER, p.peer, count * width);
        read(p.basis, basis, size_t(p.nf) * na * nm * p.face_rank);
        z(ORIGIN, p.origin, count, true);
        read(p.slots, args.get<Index>(SLOTS), 2 * nk);
        if constexpr (Cfg.upwind()) {
            size_t corrections = size_t(na) * nv * upwind_rank * ns * nk;
            read(p.up.value.basis, up_basis, upwind_rank * reduced);
            z(UP_LEFT, p.up.value.left, corrections);
            z(UP_NEXT, p.up.value.next, corrections);
        } else {
            z(UP_LEFT, unused_z, 0);
            z(UP_NEXT, unused_z, 0);
        }
        auto output = [&](ffi::Result<Complex> result, size_t size) -> Z * {
            if (result->element_count() != size) valid = false;
            return size ? reinterpret_cast<Z *>(result->untyped_data()) : nullptr;
        };
        if constexpr (Cfg.rk) {
            // the first stage defers its accumulator
            bool defer = p.prev.value && !p.acc.value && !out->element_count();
            p.out = output(out, defer ? 0 : n);
            p.stage.value = output(stage, p.prev.value ? n : 0);
            p.q.value = output(q, reduced);
            p.t.value = output(t, reduced);
            if constexpr (!Cfg.upwind())
                p.cur.value.speed_q = output(speed_q, p.cur.value.speed ? reduced : 0);
            else
                output(speed_q, 0);
            if constexpr (Cfg.has_apar)
                p.current.value = output(current, reduced);
            else
                output(current, 0);
        } else {
            p.out = output(out, n);
            output(stage, 0);
            output(q, 0);
            output(t, 0);
            output(speed_q, 0);
            output(current, 0);
        }
        if (!valid) return ffi::Error::InvalidArgument("inconsistent SBP volume buffers");

        int max_rows = rows;
        if constexpr (Cfg.upwind()) {
            cudaFuncAttributes attr{};
            auto status = cudaFuncGetAttributes(&attr, sbp_volume<Cfg>);
            if (status != cudaSuccess) return cuda_status(status);
            // use the tile size allowed by the compiled launch bound
            if (attr.maxThreadsPerBlock >= large_tile * modes) max_rows = large_tile;
        }
        int strips = (ns + max_rows - 1) / max_rows;
        int tile = (ns + strips - 1) / strips;
        int nk_blocks = (nk + modes - 1) / modes;
        // group mu blocks per (a, strip, k-tile) on upwind so corrections stay hot in L2
        dim3 grid = Cfg.upwind() ? dim3(nk_blocks * nm, strips, na) : dim3(nk_blocks, strips, na * nm);
        size_t bytes =
            (ring_size<Cfg>(0) + tile * planes * modes + p.moment_count() * tile * modes) *
            sizeof(Z);
        if constexpr (Cfg.upwind()) bytes += 2 * (tile + 3) * modes * sizeof(Z);
        constexpr int max_shared_bytes =
            (ring_size<Cfg>(large_tile) + (3 * large_tile + 2 * (large_tile + 3)) * modes) * sizeof(Z);
        auto status = configure_shared(sbp_volume<Cfg>, bytes, max_shared_bytes);
        if (status != cudaSuccess) return cuda_status(status);
        sbp_volume<Cfg><<<grid, tile * modes, bytes, stream>>>(p);
        return cuda_status(cudaGetLastError());
    };
    auto launch_rk = [&]<int Halo, int Rank, bool HasApar>() {
        if (is_rk)
            return run.template operator()<VolumeCfg{Halo, Rank, HasApar, true}>();
        return run.template operator()<VolumeCfg{Halo, Rank, HasApar, false}>();
    };
    auto launch_rank = [&]<int Halo, int Rank>() {
        if (apar->element_count()) return launch_rk.template operator()<Halo, Rank, true>();
        return launch_rk.template operator()<Halo, Rank, false>();
    };
    auto dispatch = [&]<int Halo>() {
        if (upwind_rank == 2) return launch_rank.template operator()<Halo, 2>();
        if (upwind_rank == 1) return launch_rank.template operator()<Halo, 1>();
        return launch_rank.template operator()<Halo, 0>();
    };
    return width == 4 ? dispatch.template operator()<4>() : dispatch.template operator()<3>();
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
