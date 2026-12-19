#pragma once

#include <gyaradax/execution/sbp/volume.cuh>

namespace sbp {

template <VolumeNumerics N, VolumeWork Work>
__global__ __launch_bounds__(VolumeTile<N>::max_threads, VolumeTile<N>::blocks)
void sbp_volume(Volume<N, Work> p) {
    using namespace stencil;
    constexpr bool rk = Work == VolumeWork::rk;
    using Tile = VolumeTile<N>;
    using Stream = typename Tile::Stream;
    using Ring = typename Tile::Ring;
    constexpr int modes = Tile::modes, halo_rows = Tile::halo_rows, planes = Velocity5::size;
    extern __shared__ Z smem[];
    int lane = threadIdx.x % modes, row = threadIdx.x / modes;
    int kb = blockIdx.x, a = blockIdx.z / p.nm, mu = blockIdx.z % p.nm, amu = blockIdx.z;
    if constexpr (N.upwind()) {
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
    Ring sample{smem, lane};
    auto moment = [&](int h) -> Z & {
        return smem[Ring::elements(0) + tile * planes * modes + h * blockDim.x + threadIdx.x];
    };
    // Capture tile by value. Reloading it through the closure increases
    // register spills in the SM103 upwind kernels.
    auto corr = [&, tile](int buf, int r) -> Z & {
        // Keep the row products together so the compiler folds their common stride.
        int base_corr = Ring::elements(0) + (planes * tile + p.moment_count() * tile) * modes;
        int offset = buf * Tile::correction_rows(tile) + r - Correct4::lower;
        return smem[base_corr + offset * modes + lane];
    };
    if constexpr (rk) {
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
            if (depth < Stream::upper) {
                halo = l * p.nk + k;
                halo_s = l;
                halo_k = k;
            }
        } else {
            int peer = __ldg(p.links + right * p.nk + k);
            if (peer >= 0) {
                halo_s = right ? depth : p.ns - 1 - depth;
                halo_k = peer;
                halo = halo_s * p.nk + peer;
            }
        }
    }
    int next_j = 0, next_h = 0;
    if constexpr (N.upwind()) {
        if (live) [[likely]]
            next_j = chain.correction_next(j, s, k);
        if ((row < 2 * halo_rows) && (depth < (right ? Correct4::upper : -Correct4::lower)) && halo >= 0)
            next_h = chain.correction_next(halo, halo_s, halo_k);
    }
    // only the current plane crosses threads, v-3 was last read locally at v-1
    if (live) [[likely]] {
        int av0 = a * p.nv, c0 = (av0 * p.nm + mu) * p.ns + s;
        sample(row, 3) = {};
        sample(row, 4) = {};
        sample(row, 0) = physical(p, base + j, av0, c0, int(u), j);
        sample(row, 1) =
            p.nv > 1 ? physical(p, base + stride + j, av0 + 1, c0 + p.nm * p.ns, int(u), j) : Z{};
    }
    // Prime the halo and correction buffers before the first velocity barrier.
    if constexpr (N.upwind()) {
        int av0 = a * p.nv;
        if (row < 2 * halo_rows) {
            int ch0 = (av0 * p.nm + mu) * p.ns + halo_s;
            int hu = amu * p.ns * p.nk + halo;
            sample(target, 0) = halo >= 0 ? physical(p, base + halo, av0, ch0, hu, halo) : Z{};
        }
        if (live) [[likely]]
            corr(0, row) = correction(p, amu, av0, j, next_j);
        if ((row < 2 * halo_rows) && (depth < (right ? Correct4::upper : -Correct4::lower)))
            corr(0, target) = halo >= 0 ? correction(p, amu, av0, halo, next_h) : Z{};
    }
#pragma unroll 1
    for (int v = 0; v < p.nv; ++v) {
        size_t off = base + v * stride, i = off + j;
        int av = a * p.nv + v, c = (av * p.nm + mu) * p.ns + s;
        OptionalField<rk, float2> nl{};
        if constexpr (!N.upwind() && rk) {
            if (live && p.spectrum.value) nl.value = __ldg(p.spectrum.value + i);
        }
        if (live) [[likely]]
            sample(row, (v + 2) % planes) =
                v + 2 < p.nv
                    ? physical(p, i + 2 * stride, av + 2, c + 2 * p.nm * p.ns, int(u), j)
                    : Z{};
        int plane = v % planes;
        if constexpr (!N.upwind()) {
            if (row < 2 * halo_rows) {
                int ch = (av * p.nm + mu) * p.ns + halo_s;
                int hu = amu * p.ns * p.nk + halo;
                sample(target, plane) =
                    halo >= 0 ? physical(p, off + halo, av, ch, hu, halo) : Z{};
            }
        }
        // Publish this plane before filling the alternate correction buffer.
        __syncthreads();
        if constexpr (N.upwind()) {
            if (v + 1 < p.nv) [[likely]] {
                if (row < 2 * halo_rows) {
                    int ch = ((av + 1) * p.nm + mu) * p.ns + halo_s;
                    int hu = amu * p.ns * p.nk + halo;
                    sample(target, (v + 1) % planes) =
                        halo >= 0 ? physical(p, off + stride + halo, av + 1, ch, hu, halo) : Z{};
                }
                int nbuf = (v + 1) & 1;
                if (live) [[likely]]
                    corr(nbuf, row) = correction(p, amu, av + 1, j, next_j);
                if ((row < 2 * halo_rows) && (depth < (right ? Correct4::upper : -Correct4::lower)))
                    corr(nbuf, target) =
                        halo >= 0 ? correction(p, amu, av + 1, halo, next_h) : Z{};
            }
        }
        if (live) [[likely]] {
            Z f = sample(row, plane);
            // select the open or linked stencil and outgoing moment weights
            const double *sp = p.stream + N.stream_width() * ((link >= 0) * p.count + c);
            auto field = make_window<Stream>([=](int d) { return sample(row + d, plane); });
            auto [orbit, wide] = folded_stream(sp, field);
            if constexpr (N.upwind()) {
                double2 sp89 = load2(sp + 8);
                int cbuf = v & 1;
                auto flux = make_window<Correct4>([=](int d) { return corr(cbuf, row + d); });
                orbit = upwind_stream(orbit, sp89, field, flux, p.scalars, p.coeff, c);
            }
            int wide_s = __ldg(p.wide + s);
            if (wide_s != s) [[unlikely]] {
                orbit = axpy(orbit, wide, diff(sample(wide_s - start, plane), f));
            }
            double envelope = __ldg(p.envelope + av);
            orbit = axpy(orbit, envelope, __ldg(p.field + u + (envelope < 0) * p.reduced));
            const double *coeff = p.coeff + 6 * c;
            FaceCell face{link, side, k, dist, amu, av, c, nrows};
            orbit = face_lift(p, orbit, face, coeff, [=](int h) {
                return sample(h, plane);
            });

            const double *w = p.taps + Velocity5::size * c;
            auto fv = make_window<Velocity5>([=](int d) {
                if (d == 0) return f;
                return sample(row, (v + (d < 0 ? planes + d : d)) % planes);
            });
            fp64 local{};
            velocity_stencil(local, fv, velocity_weights<fp64>{w});
            Z psi = __ldg(p.psi + u);
            double2 sp67 = load2(sp + 6);
            VolumeCell point{c, av, k, i, j, u};
            Z y = volume_rhs(p, point, f, orbit, local.value, sp67.x, psi, coeff);
            if constexpr (Work == VolumeWork::rhs) {
                p.out[i] = y;
            } else {
                if (p.spectrum.value) {
                    if constexpr (N.upwind()) nl.value = __ldg(p.spectrum.value + i);
                    y = axpy(y, p.plane_scale.value, {double(nl.value.x), double(nl.value.y)});
                } else if (p.extra.value) {
                    y = axpy(y, 1, p.extra.value[i]);
                }
                Z next = advance(p, i, f, y);
                double wv = __ldg(p.weight.value + v);
                moment(0) = axpy(moment(0), wv, next);
                moment(1) = axpy(moment(1), sp67.y, next);
                if constexpr (!N.upwind()) {
                    if (p.cur.value.speed_q)
                        moment(2) = axpy(moment(2), wv * __ldg(p.cur.value.speed + v), next);
                }
                if constexpr (N.has_apar)
                    moment(p.current_slot()) =
                        axpy(moment(p.current_slot()), __ldg(p.ampere_v.value + av), next);
            }
        }
    }
    if constexpr (rk) {
        if (live) {
            p.q.value[u] = moment(0);
            p.t.value[u] = moment(1);
            if constexpr (!N.upwind()) {
                if (p.cur.value.speed_q) p.cur.value.speed_q[u] = moment(2);
            }
            if constexpr (N.has_apar) {
                double scale =
                    __ldg(&gyro_view<const double>{p.ampere_gyro.value}[gyro_index{int(u)}]);
                Z cur = moment(p.current_slot());
                p.current.value[u] = {scale * cur.x, scale * cur.y};
            }
        }
    }
}

} // namespace sbp
