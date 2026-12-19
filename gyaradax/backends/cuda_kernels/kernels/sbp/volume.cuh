#pragma once

#include <gyaradax/ops/sbp/volume.cuh>
#include <gyaradax/execution/sbp/volume.cuh>

namespace sbp {

template <VolumeTerms N, class Schedule>
__global__ __launch_bounds__(Schedule::threads, (VolumePolicy<N, Schedule>::launch_blocks(target_sm)))
void sbp_volume(Volume<N> p) {
    using namespace stencil;
    constexpr bool rk = N.rk;
    using Tile = typename Schedule::tile_type;
    constexpr bool defer = VolumePolicy<N, Schedule>::defer(target_sm);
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
    // balance the strips so the boundary closure fits at both ends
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
    int nrows = stop - start;
    Ring sample{smem, lane, nrows};
    EmLayout layout{p.nm, p.ns, p.nk};
    auto moment = [&](int h) -> Z & {
        return smem[Ring::elements(tile) + h * blockDim.x + threadIdx.x];
    };
    // Capture tile by value. Reloading it through the closure increases
    // register spills in the SM103 upwind kernels.
    auto corr = [&, tile](int buf, int r) -> Z & {
        // Keep the row products together so the compiler folds their common stride.
        int base_corr = Tile{tile, p.moment_count()}.corrections_begin();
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
        int av0 = a * p.nv;
        auto first = layout.at(a, av0, mu, s, j);
        sample.interior(row, 3) = {};
        sample.interior(row, 4) = {};
        sample.interior(row, 0) = physical<N>(p, base + j, first);
        sample.interior(row, 1) =
            p.nv > 1 ? physical<N>(p, base + stride + j, layout.advance(first, 1)) : Z{};
    }
    auto halo_point = [&](int av) {
        return layout.at(a, av, mu, halo_s, halo);
    };
    auto neighbour = [&](int v, int m) -> Z {
        if (m < 0 || m >= p.nm || v >= p.nv) return {};
        int av = a * p.nv + v;
        return physical<N>(p, size_t(av * p.nm + m) * p.ns * p.nk + j,
                           layout.at(a, av, m, s, j));
    };
    using Column = register_window<Z, CollisionVelocity>;
    Column lower{}, upper{};
    if constexpr (N.collisions) {
        if (live) {
            lower.values[1] = neighbour(0, mu - 1);
            upper.values[1] = neighbour(0, mu + 1);
        }
    }
    // Prime the halo and correction buffers before the first velocity barrier.
    if constexpr (N.upwind()) {
        int av0 = a * p.nv;
        if (row < 2 * halo_rows) {
            sample.halo(target, sweep_index{0}) =
                halo >= 0 ? physical<N>(p, base + halo, halo_point(av0)) : Z{};
        }
        if (live) [[likely]]
            corr(0, row) = correction<N>(p, amu, av0, j, next_j);
        if ((row < 2 * halo_rows) && (depth < (right ? Correct4::upper : -Correct4::lower)))
            corr(0, target) = halo >= 0 ? correction<N>(p, amu, av0, halo, next_h) : Z{};
    }
#pragma unroll 1
    for (int v = 0; v < p.nv; ++v) {
        size_t off = base + v * stride, i = off + j;
        int av = a * p.nv + v, c = (av * p.nm + mu) * p.ns + s;
        if constexpr (defer) {
            if (live) {
                auto prefetch = [i](const Z *ptr) {
                    if (ptr) asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr + i));
                };
                prefetch(p.extra.value);
                prefetch(p.prev.value);
                prefetch(p.acc.value);
            }
        }
        OptionalField<rk, float2> nl{};
        if constexpr (!N.upwind() && rk) {
            if (live && p.spectrum.value) nl.value = __ldg(p.spectrum.value + i);
        }
        auto fill_future = [&] {
            if (live) [[likely]] {
                auto current = layout.at(a, av, mu, s, j);
                sample.interior(row, (v + 2) % planes) =
                    v + 2 < p.nv
                        ? physical<N>(p, i + 2 * stride, layout.advance(current, 2))
                        : Z{};
            }
        };
        if constexpr (!defer) fill_future();
        int plane = v % planes;
        if constexpr (!N.upwind()) {
            if (row < 2 * halo_rows) {
                sample.halo(target, sweep_index{v}) =
                    halo >= 0 ? physical<N>(p, off + halo, halo_point(av)) : Z{};
            }
        }
        // Publish this plane before filling the alternate correction buffer.
        __syncthreads();
        if constexpr (defer) fill_future();
        if constexpr (N.upwind()) {
            if (v + 1 < p.nv) [[likely]] {
                if (row < 2 * halo_rows) {
                    sample.halo(target, sweep_index{v + 1}) = halo >= 0
                        ? physical<N>(p, off + stride + halo, halo_point(av + 1))
                        : Z{};
                }
                int nbuf = (v + 1) & 1;
                if (live) [[likely]]
                    corr(nbuf, row) = correction<N>(p, amu, av + 1, j, next_j);
                if ((row < 2 * halo_rows) && (depth < (right ? Correct4::upper : -Correct4::lower)))
                    corr(nbuf, target) =
                        halo >= 0 ? correction<N>(p, amu, av + 1, halo, next_h) : Z{};
            }
        }
        if (live) [[likely]] {
            Z f = sample.interior(row, plane);
            auto fv = make_window<Velocity5>([=](int d) {
                if (d == 0) return f;
                return sample.interior(row, (v + (d < 0 ? planes + d : d)) % planes);
            });
            Z collision{};
            if constexpr (N.collisions) {
                lower.values[2] = neighbour(v + 1, mu - 1);
                upper.values[2] = neighbour(v + 1, mu + 1);
                int pitch = p.nv * p.nm * p.ns;
                auto weights = p.coll + (collision_width - 1) * a * pitch + c;
                CollisionStencil<fp64, int> op{weights, pitch};
                fp64 sum{};
                op.apply(sum, fv, [&](int2 delta) {
                    const auto& column = delta.y < 0 ? lower : upper;
                    return column.values[delta.x - CollisionVelocity::lower];
                });
                collision = sum.value;
                lower = {{lower.values[1], lower.values[2], {}}};
                upper = {{upper.values[1], upper.values[2], {}}};
            }
            auto velocity = [&] {
                fp64 sum{};
                velocity_stencil(sum, fv, velocity_weights<fp64>{p.taps + Velocity5::size * c});
                return sum.value;
            };
            Z local{};
            constexpr bool early_velocity = N.upwind() && rk && N.has_apar;
            if constexpr (early_velocity) local = velocity();
            // select the open or linked stencil and outgoing moment weights
            const double *sp = p.stream + N.stream_width() * ((link >= 0) * p.count + c);
            auto field = make_window<Stream>(
                [=](int d) { return sample.spatial(row + d, sweep_index{v}); });
            auto [orbit, correction_weight] = folded_stream(sp, field);
            if constexpr (N.upwind()) {
                double2 sp89 = load2(sp + 8);
                int cbuf = v & 1;
                auto flux = make_window<Correct4>([=](int d) { return corr(cbuf, row + d); });
                orbit = upwind_stream(orbit, sp89, field, flux, p.scalars, p.coeff, c);
            }
            int correction_s = __ldg(p.correction_row + s);
            if (correction_s != s) [[unlikely]] {
                orbit = axpy(orbit, correction_weight, diff(sample.spatial(correction_s - start, sweep_index{v}), f));
            }
            double envelope = __ldg(p.envelope + av);
            orbit = axpy(orbit, envelope, __ldg(p.field + u + (envelope < 0) * p.reduced));
            const double *coeff = p.coeff + 6 * c;
            FaceCell face{link, side, k, dist, amu, av, c, nrows};
            orbit = face_lift<N>(p, orbit, face, coeff, [=](int h) {
                return sample.halo(h, sweep_index{v});
            });

            if constexpr (!early_velocity) local = velocity();
            Z psi = __ldg(p.psi + u);
            double2 sp67 = load2(sp + 6);
            VolumeCell point{c, av, k, i, j, u};
            Z y = volume_rhs<N>(p, point, Physical{f}, orbit, local, sp67.x, Potential{psi}, coeff, collision);
            if constexpr (!N.rk) {
                p.out[i] = y;
            } else {
                if (p.spectrum.value) {
                    if constexpr (N.upwind()) nl.value = __ldg(p.spectrum.value + i);
                    y = axpy(y, p.spectrum_scale.value, {double(nl.value.x), double(nl.value.y)});
                } else if (p.extra.value) {
                    y = axpy(y, 1, p.extra.value[i]);
                }
                Z next = advance<N>(p, i, f, y);
                double wv = __ldg(p.weight.value + v);
                moment(0) = axpy(moment(0), wv, next);
                moment(1) = axpy(moment(1), sp67.y, next);
                if constexpr (!N.upwind()) {
                    if (p.cur.value.speed_q)
                        moment(2) = axpy(moment(2), wv * __ldg(p.cur.value.speed + v), next);
                }
                if constexpr (N.has_apar) {
                    auto weight = VelocityFactor{p.ampere_v.value};
                    moment(p.current_slot()) =
                        axpy(moment(p.current_slot()), weight.read({av}), next);
                }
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
                double scale = GyroFactor{p.ampere_gyro.value}.read({int(u)});
                Z cur = moment(p.current_slot());
                p.current.value[u] = {scale * cur.x, scale * cur.y};
            }
        }
    }
}

template <int Closure, int Rank, bool Apar, bool RK, bool Collisions, bool Wide>
struct VolumeSweep {
    static constexpr auto name = "sbp::VolumeSweep";
    static_assert(Closure == 3 || Closure == 4);
    static_assert(Rank >= 0 && Rank <= 2);
    static constexpr VolumeTerms terms{Closure, Rank, Apar, RK, Collisions};
    using Family = VolumeFamily<terms>;
    using Schedule = std::conditional_t<Wide, typename Family::Wide, typename Family::Compact>;
    using Argument = Volume<terms>;
    static auto kernel() { return sbp_volume<terms, Schedule>; }
};

} // namespace sbp
