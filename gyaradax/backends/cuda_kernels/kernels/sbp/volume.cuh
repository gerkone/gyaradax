#pragma once

#include <cooperative_groups/reduce.h>
#include <gyaradax/ops/sbp/volume.cuh>
#include <gyaradax/execution/sbp/volume.cuh>

namespace sbp {

template <VolumeTerms N, class Schedule>
__device__ inline void sweep(const Volume<N> &p) {
    using namespace stencil;
    using Tile = typename Schedule::tile_type;
    constexpr bool defer = VolumePolicy<N, Schedule>::defer(target_sm);
    constexpr bool rk = N.rk;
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
    int u = cell * p.nk + k;
    bool live = s < stop && k < p.nk;
    size_t stride = size_t(p.nm) * p.ns * p.nk;
    size_t base = (size_t(a) * p.nv * p.nm + mu) * p.ns * p.nk;
    // keep the velocity window of each spatial row contiguous
    int nrows = stop - start;
    Ring sample{smem, lane, nrows};
    EmLayout layout{p.nm, p.ns, p.nk};
    auto slot = [&](int h) -> Z & {
        return smem[Ring::elements(tile) + h * blockDim.x + threadIdx.x];
    };
    auto moment = [&](int h) -> Z & { return slot(Tile::extra + h); };
    auto corr = [&, tile](int buf, int r) -> Z & {
        int base_corr = Tile{tile, p.moment_count()}.corrections_begin();
        int offset = buf * Tile::correction_rows(tile) + r - Correct4::lower;
        return smem[base_corr + offset * modes + lane];
    };
    if constexpr (rk) {
        for (int h = 0; h < Tile::extra; ++h)
            slot(h) = {};
        for (int h = 0; h < p.moment_count(); ++h)
            moment(h) = {};
    }
    int side = s >= p.ns / 2, dist = side ? p.ns - 1 - s : s;
    int link = live ? p.links.read({side * p.nk + k}) : -1;
    // A reciprocal link needs all four peer rows, including for curvature damping.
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
            int peer = p.links.read({right * p.nk + k});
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
                prefetch(p.bracket.value);
                prefetch(p.prev.value);
                prefetch(p.acc.value);
            }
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
                if constexpr (N.conserve)
                    collision = p.conserve.value.restore({c}, {a * p.ns * p.nk + j}, collision);
                lower = {{lower.values[1], lower.values[2], {}}};
                upper = {{upper.values[1], upper.values[2], {}}};
            }
            auto velocity = [&] {
                fp64 sum{};
                velocity_stencil(sum, fv, velocity_weights<fp64>{&p.taps[{c}]});
                return sum.value;
            };
            Z local{};
            constexpr bool early_velocity = N.upwind() && rk && N.has_apar;
            if constexpr (early_velocity) local = velocity();
            // select the open or linked stencil and outgoing moment weights
            stream_row_index sp{(link >= 0) * p.count + c};
            auto field = make_window<Stream>(
                [=](int d) { return sample.spatial(row + d, sweep_index{v}); });
            auto [orbit, correction_weight] = folded_stream(p.stream, sp, field);
            if constexpr (N.upwind()) {
                double2 sp89 = p.stream.template read_pair<8>(sp);
                int cbuf = v & 1;
                auto flux = make_window<Correct4>([=](int d) { return corr(cbuf, row + d); });
                orbit = upwind_stream<N>(p, orbit, sp89, field, flux, {c});
            }
            int correction_s = p.correction_row.read({s});
            if (correction_s != s) [[unlikely]] {
                orbit = axpy(orbit, correction_weight, diff(sample.spatial(correction_s - start, sweep_index{v}), f));
            }
            double envelope = p.envelope.read({av});
            orbit = axpy(orbit, envelope, p.field.read({size_t(u) + (envelope < 0) * p.reduced}));
            FaceCell face{link, side, k, dist, amu, av, c, nrows};
            orbit = face_lift<N>(p, orbit, face, [=](int h) {
                return sample.halo(h, sweep_index{v});
            });

            if constexpr (!early_velocity) local = velocity();
            Z psi = p.psi.read({u});
            double2 sp67 = p.stream.template read_pair<6>(sp);
            VolumeCell point{layout.at(a, av, mu, s, j), {k}, {i}};
            Z y = volume_rhs<N>(p, point, Physical{f}, orbit, local, sp67.x, Potential{psi}, collision);
            if constexpr (!N.rk) {
                p.out[i] = y;
            } else {
                if (p.bracket.value) {
                    y = axpy(y, 1, p.bracket.value[i]);
                }
                Z next = advance<Tile>(p, point, f, y, slot);
                if constexpr (N.conserve) {
                    double2 w = p.conserve.value.table.template read_pair<0>({c});
                    int h = p.conserved_slot();
                    moment(h) = axpy(moment(h), w.x, next);
                    moment(h + 1) = axpy(moment(h + 1), w.y, next);
                }
                double wv = p.weight.value.read({v});
                moment(0) = axpy(moment(0), wv, next);
                moment(1) = axpy(moment(1), sp67.y, next);
                if constexpr (!N.upwind()) {
                    if (p.cur.value.speed_q)
                        moment(2) = axpy(moment(2), wv * p.cur.value.speed.read({v}), next);
                }
                if constexpr (N.has_apar) {
                    moment(p.current_slot()) =
                        axpy(moment(p.current_slot()), p.ampere_v.value.read({av}), next);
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
                double scale = p.ampere_gyro.value.read({u});
                Z cur = moment(p.current_slot());
                p.current.value[u] = {scale * cur.x, scale * cur.y};
            }
            if constexpr (N.conserve) {
                p.conserve.value.next_momentum[u] = moment(p.conserved_slot());
                p.conserve.value.next_energy[u] = moment(p.conserved_slot() + 1);
            }
        }
    }
    if constexpr (Tile::stage != 0) {
        auto &m = p.measure.value;
        if constexpr (Tile::stage != 1) {
            if (live) {
                m.density[{u}] = slot(Tile::pairs);
                if constexpr (N.has_apar) m.current[{u}] = slot(Tile::pairs + 1);
            }
        }
        namespace cg = cooperative_groups;
        auto group = cg::tiled_partition<modes>(cg::this_thread_block());
        size_t index = size_t(u / p.nk) * mode_groups(p.nk) + (u % p.nk) / modes;
        for (int h = 0; h < Tile::forms; ++h) {
            double x = h % 2 ? slot(h / 2).y : slot(h / 2).x;
            double sum = cg::reduce(group, x, cg::plus<double>{});
            if (group.thread_rank() == 0 && live)
                m.partials[index * Tile::forms + h] = sum;
        }
    }
}

template <VolumeTerms N, class Schedule>
__global__ __launch_bounds__(Schedule::threads, (VolumePolicy<N, Schedule>::launch_blocks(target_sm)))
void sbp_volume(Volume<N> p) {
    sweep<N, Schedule>(p);
}

template <VolumeTerms N, class Schedule>
__global__ __maxnreg__((VolumePolicy<N, Schedule>::measured_registers(target_sm)))
void sbp_volume_measured(Volume<N> p) {
    sweep<N, Schedule>(p);
}

template <int Rank, bool Apar, bool RK, bool Collisions, bool Conserve, bool Wide, int Stage>
struct VolumeSweep {
    static constexpr auto name = "sbp::VolumeSweep";
    static_assert(Rank >= 0 && Rank <= 2);
    static constexpr VolumeTerms terms{Rank, Apar, RK, Collisions, Conserve};
    using Family = VolumeFamily<terms>;
    static_assert(!Stage || (RK && !Wide));
    using Fixed = std::conditional_t<Wide, typename Family::Wide, typename Family::Compact>;
    using Schedule = std::conditional_t<Stage == 0, Fixed, typename Family::template Measured<Stage>>;
    using Argument = Volume<terms>;
    static auto kernel() {
        if constexpr (Stage == 0) return sbp_volume<terms, Schedule>;
        else return sbp_volume_measured<terms, Schedule>;
    }
};

} // namespace sbp
