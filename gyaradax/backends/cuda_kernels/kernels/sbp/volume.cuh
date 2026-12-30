#pragma once

#include <cooperative_groups/reduce.h>
#include <gyaradax/memory/async.cuh>
#include <gyaradax/ops/sbp/volume.cuh>
#include <gyaradax/execution/sbp/volume.cuh>

namespace sbp {

// Each iteration consumes operands issued during the previous one. Phase-space samples and row
// tables reach shared memory asynchronously, so only RK inputs wait for L2.
template <VolumeTerms N, class Schedule>
__device__ inline void sweep(const Volume<N> &p) {
    using namespace stencil;
    using Tile = typename Schedule::tile_type;
    using Stream = typename Tile::Stream;
    using Row = typename Tile::Row;
    using Halo = typename Tile::Halo;
    using Record = RowRecord<N>;
    using Fields = HeldFields<N>;
    constexpr bool rk = N.rk;
    constexpr int modes = Tile::modes, halo_rows = Tile::halo_rows, planes = Velocity5::size;
    extern __shared__ __align__(16) char smem[];
    int lane = threadIdx.x % modes, row = threadIdx.x / modes;
    int kb = blockIdx.x, a = blockIdx.z / p.nm, mu = blockIdx.z % p.nm, amu = blockIdx.z;
    if constexpr (Tile::grouped) {
        kb = blockIdx.x / p.nm;
        mu = blockIdx.x - kb * p.nm;
        a = blockIdx.z;
        amu = a * p.nm + mu;
    }
    int k = kb * modes + lane;
    // balance the strips so the boundary closure fits at both ends
    int tile = blockDim.x / modes;
    auto [start, stop] = strip_bounds(tile, blockIdx.y, gridDim.y, p.ns);
    int s = start + row, nrows = stop - start;
    // cell indexes (a,mu,s), u adds the fourier point, c includes velocity
    int cell = amu * p.ns + s, j = s * p.nk + k;
    int u = cell * p.nk + k;
    bool live = s < stop && k < p.nk;

    auto rows = reinterpret_cast<Row *>(smem);
    auto halos = reinterpret_cast<Halo *>(rows + tile);
    auto &block = *reinterpret_cast<BlockState *>(halos + 2 * halo_rows);
    Row &own = rows[row];
    auto slot = [&](int h) -> Z & { return own.cell[Row::sums + h][lane]; };
    Z sums[Tile::spare ? N.moments() + 1 : 1]{};
    auto moment = [&](int h) -> Z & {
        if constexpr (Tile::spare) return sums[h];
        else return own.cell[Row::moments + h][lane];
    };
    auto corr = [&, tile](int buf, int r) -> Z & {
        auto planes = reinterpret_cast<Z *>(&block + 1);
        return planes[(buf * Tile::correction_rows(tile) + r - Correct4::lower) * modes + lane];
    };
    if constexpr (rk) {
#pragma unroll
        for (int h = Row::sums; h < Row::cells; ++h) own.cell[h][lane] = {};
    }

    int side = s >= p.ns / 2, dist = side ? p.ns - 1 - s : s;
    int link = live ? p.links.read({side * p.nk + k}) : -1;
    // A reciprocal link needs all four peer rows, including for curvature damping.
    Chain chain{p.links, p.ns, p.nk};
    int halo = -1, halo_s = 0, halo_k = 0;
    const bool edge = row < 2 * halo_rows;
    bool right = row >= halo_rows;
    int depth = row % halo_rows;
    int target = right ? nrows + depth : -1 - depth;
    auto halo_row = [&](int r) -> Halo & { return halos[r < 0 ? 2 * halo_rows + r : r - nrows]; };
    Halo &own_halo = halo_row(edge ? target : -1);
    if (edge) {
        int l = start + target;
        bool internal = l >= 0 && l < p.ns;
        halo_s = internal ? l : right ? depth : p.ns - 1 - depth;
        if (k < p.nk) {
            halo_k = internal ? (depth < Stream::upper ? k : -1) : p.links.read({right * p.nk + k});
            if (halo_k >= 0) halo = halo_s * p.nk + halo_k;
        }
    }
    int face_slot = -1;
    if constexpr (N.sbp()) {
        if (live && dist < halo_rows && link < 0) face_slot = p.slots.read({side * p.nk + k});
    }
    int next_j = 0, next_h = 0;
    const bool lifted = edge && depth < (right ? Correct4::upper : -Correct4::lower);
    if constexpr (N.upwind()) {
        if (live) [[likely]]
            next_j = chain.correction_next(j, s, k);
        if (lifted && halo >= 0) next_h = chain.correction_next(halo, halo_s, halo_k);
    }

    // running position of the current plane
    size_t i = (size_t(a) * p.nv * p.nm + mu) * p.ns * p.nk + j;
    int av = a * p.nv, c = (av * p.nm + mu) * p.ns + s;
    const Z *halo_source = p.g + i + (ptrdiff_t(halo) - j);
    int halo_step = int(p.plane);
    bool halo_live = halo >= 0;
    if (N.sbp() && edge) {
        double weight = 0;
        int l = start + target;
        int open = k < p.nk && halo < 0 && depth < p.face_rank && (l < 0 || l >= p.ns)
                       ? p.slots.read({right * p.nk + k}) : -1;
        if (open >= 0) {
            weight = p.basis.read({(size_t(open) * p.na * p.nm + amu) * p.face_rank + depth});
            halo_source = p.face.data + size_t(av * p.face_rank + depth) * p.nf + open;
            halo_step = p.face_rank * p.nf;
            halo_live = true;
        }
        own_halo.basis[lane] = weight;
    }
    if (N.sbp() && lane == 0) {
        own.fold = p.correction_row.read({min(s, p.ns - 1)}) - start;
        own.trace = dist < closure_rows && s < stop ? p.trace.read({dist}) : 0;
    }
    const bool mixed = [&] {
        if constexpr (N.has_apar) return p.mixed.value;
        else return false;
    }();

    // each lane stages the 16-byte parts of the row record that match its index
    constexpr int parts = sizeof(Record) / sizeof(Z), turns = divide_up(parts, modes);
    const double *part[turns];
    int part_step[turns];
#pragma unroll
    for (int h = 0; h < turns; ++h) {
        constexpr int taps = volume_taps / 2, coeffs = taps + volume_coeffs / 2;
        constexpr int linked = coeffs + Record::width / 2, peers = linked + Record::width / 2;
        constexpr int neighbours = peers + (N.sbp() ? closure_rows / 2 : 0), conserved = neighbours + N.neighbour_width() / 2;
        constexpr int weights = parts - sizeof(MeasureRecord) / sizeof(Z);
        int m = lane + h * modes, width = Record::width;
        const double *table = nullptr;
        if (s >= stop || m >= parts || (m >= peers && m < neighbours && dist >= closure_rows)) {
            width = 0;
        } else if (m < taps) {
            table = &p.taps[{c}] + 2 * m;
            width = volume_taps;
        } else if (m < coeffs) {
            table = &p.coeff[{c}] + 2 * (m - taps);
            width = volume_coeffs;
        } else if (m < linked) {
            table = &p.stream[stream_row_index{c}] + 2 * (m - coeffs);
        } else if (m < peers) {
            table = &p.stream[stream_row_index{p.count + c}] + 2 * (m - linked);
        } else if (m < neighbours) {
            if constexpr (N.sbp()) table = &p.peer[{c}] + 2 * (m - peers);
            width = closure_rows;
        } else if (N.measured && m >= weights) {
            if constexpr (N.measured) table = &p.measure.value.weights[{c}];
            width = sizeof(MeasureRecord) / sizeof(double);
        } else if constexpr (N.collisions) {
            if (m < conserved) {
                width = N.neighbour_width();
                table = p.coll + size_t(c) * width + 2 * (m - neighbours);
            } else if constexpr (N.conserve) {
                table = &p.conserve.value.table[{c}] + 2 * (m - conserved);
                width = sizeof(ConservationRecord) / sizeof(double);
            }
        }
        part[h] = table;
        part_step[h] = width * p.plane_cells;
    }
    auto stage_record = [&](int v) {
        auto parts = reinterpret_cast<Z *>(&own.record[v & 1]);
#pragma unroll
        for (int h = 0; h < turns; ++h) {
            if (!part[h]) continue;
            async_copy::issue(parts[lane + h * modes], reinterpret_cast<const Z *>(part[h]), true);
            part[h] += part_step[h];
        }
    };
    // planes past a block of a split velocity grid follow those below it
    auto stage_outside = [&](Z &x, int plane) {
        const Z *source = nullptr;
        if constexpr (N.native) {
            if (p.halo.value && plane < 4)
                source = p.halo.value + ((size_t(a) * 4 + plane) * p.nm + mu) * p.ns * p.nk + j;
        }
        async_copy::issue(x, source, source);
    };
    auto stage_sample = [&](Z &x, int v, size_t at) {
        if (!N.native || v < p.nv) async_copy::issue(x, p.g + at, v < p.nv);
        else stage_outside(x, v - p.nv + 2);
    };
    // the magnetic moments below and above, absent at the ends of the grid
    const bool present[2] = {mu > 0, mu + 1 < p.nm};
    auto across = [&](int h) { return ptrdiff_t(h ? 1 : -1) * p.ns * p.nk; };
    auto neighbour = [&](int h) -> Z & { return own.cell[Row::held + Fields::neighbours + h][lane]; };
    auto stage_neighbours = [&](int v, size_t at) {
#pragma unroll
        for (int h = 0; h < 2; ++h)
            async_copy::issue(neighbour(h), p.g + at + across(h), v < p.nv && present[h]);
    };
    auto stage_halo = [&](int v) {
        if (edge) async_copy::issue(own_halo.plane[v & 1][lane], halo_source, halo_live);
        halo_source += halo_step;
    };
    // read by the other lanes before the next barrier, so it is staged two planes ahead
    const int halo_cell = halo_s - s;
    auto stage_halo_maxwell = [&](int v, int at) {
        if constexpr (N.has_apar) {
            if (!edge || lane) return;
            async_copy::issue(*reinterpret_cast<Z *>(own_halo.skin.maxwell[v & 1]),
                              reinterpret_cast<const Z *>(&p.coeff[{at + halo_cell}]), v < p.nv);
        }
    };
    // one thread per velocity factor, which is absent past the last plane
    const double *factor = nullptr;
    auto bind = [&](int slot, const double *table, int ahead = 0) {
        if (int(threadIdx.x) == slot && table) factor = table + ahead;
    };
    bind(0, &p.envelope[{av}]);
    if constexpr (rk) {
        bind(1, p.weight.value.data);
        if constexpr (N.curvature()) bind(2, p.speed.value.speed.data);
        if constexpr (N.has_apar) bind(3, &p.ampere_v.value[{av}]);
    }
    if constexpr (N.source_projection()) {
        bind(2, p.speed.value.speed.data);
        bind(StepRecord::damp_slot, &p.projection.value.damp[{av}]);
    }
    if constexpr (N.has_apar) {
#pragma unroll
        for (int h = 0; h < 3; ++h) bind(StepRecord::skin_slot + h, &p.vfac.value[{av}], h);
    }
    if constexpr (N.energy_projection()) {
        bind(StepRecord::damp_slot, p.curvature.value.profiles);
        if constexpr (N.has_apar) bind(2, p.curvature.value.profiles + p.nv);
    }
    auto stage_step = [&](int v) {
        if (threadIdx.x >= StepRecord::size) return;
        auto slots = reinterpret_cast<double *>(&block.step[v & 1]);
        const int slot = threadIdx.x;
        int ahead = slot == StepRecord::damp_slot ? 0 : max(slot - StepRecord::skin_slot, 0);
        async_copy::issue(slots[slot], factor + v, factor && v + ahead < p.nv);
    };

    if (threadIdx.x < modes) {
        if (k < p.nk) {
            double active = 1;
            if constexpr (N.sbp()) active = p.active.read({k});
            block.mode[lane] = {p.kx.read({k}), p.ky.read({k}), p.hyper.read({k}), active};
        }
        if (lane < 3) block.scalars[lane] = p.scalars.read({lane});
    }
    bool inward = p.envelope.read({av}) < 0;
    // fields that change only with the velocity sign
    auto stage_streams = [&](bool negative) {
        const size_t at = size_t(u) + negative * p.reduced;
        async_copy::issue(own.cell[Row::held + Fields::stream][lane], p.field.data + at, true);
        if constexpr (N.source_projection()) {
            async_copy::issue(own.cell[Row::held + Fields::damped][lane], p.projection.value.even.data + at, true);
            async_copy::issue(own.cell[Row::held + Fields::damped + 1][lane], p.projection.value.odd.data + at, true);
        }
    };
    if (live) {
        stage_streams(inward);
        if constexpr (N.energy_projection()) {
#pragma unroll
            for (int h = 0; h < 1 + 2 * N.has_apar; ++h)
                async_copy::issue(own.cell[Row::held + Fields::damped + h][lane],
                                  p.curvature.value.fields + size_t(h) * p.reduced + u, true);
        }
        async_copy::issue(own.cell[Row::held + Fields::psi][lane], p.psi.data + u, true);
        if constexpr (N.sbp())
            async_copy::issue(own.cell[Row::held + Fields::adjoint][lane], p.adjoint.data + u, true);
        if constexpr (N.curvature())
            async_copy::issue(own.cell[Row::held + Fields::projected][lane], p.projected.value.data + u, true);
        if constexpr (N.measured)
            async_copy::issue(own.cell[Row::held + Fields::slope][lane], p.measure.value.psi.data + u, true);
        stage_outside(own.cell[3][lane], 0);
        stage_outside(own.cell[4][lane], 1);
#pragma unroll
        for (int v = 0; v <= Velocity5::upper; ++v) stage_sample(own.cell[v][lane], v, i + v * p.plane);
        if constexpr (N.has_apar) {
            double factor = p.bessel.value.read({u});
            Z apar = p.apar.value.read({j});
            own.cell[Row::held + Fields::skin][lane] = {factor * apar.x, factor * apar.y};
            if constexpr (N.measured) {
                Z change = p.measure.value.apar.read({j});
                own.cell[Row::held + Fields::slope + 1][lane] = {factor * change.x, factor * change.y};
            }
        }
    }
    if constexpr (N.has_apar) {
        if (edge) {
            Z skin{};
            if (halo >= 0) {
                double factor = p.bessel.value.read({cell * p.nk - s * p.nk + halo});
                Z apar = p.apar.value.read({halo});
                skin = {factor * apar.x, factor * apar.y};
            }
            own_halo.skin.field[lane] = skin;
        }
    }
    stage_halo(0);
    stage_halo_maxwell(0, c);
    stage_halo_maxwell(1, c + p.plane_cells);
    stage_record(0);
    stage_step(0);
    async_copy::commit();

    // converts the mixed sample of a neighbour with its own gyro average and maxwellian
    auto reconstruct = [&](Z x, int h, double factor, const double *w) -> Z {
        if constexpr (N.has_apar) {
            if (mixed) return axpy(x, factor * w[6 + h], own.cell[Row::held + Fields::neighbour_skins + h][lane]);
        }
        return x;
    };
    CollisionRates rates{};
    if constexpr (N.collisions) {
        if (live) {
            if constexpr (N.has_apar) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    double factor = present[h] ? p.bessel.value.read({int(u + across(h))}) : 0;
                    Z apar = p.apar.value.read({j});
                    own.cell[Row::held + Fields::neighbour_skins + h][lane] = {factor * apar.x, factor * apar.y};
                }
            }
            if constexpr (N.conserve) {
                species_field_index at{a * p.ns * p.nk + j};
                own.cell[Row::held + Fields::conserved][lane] = p.conserve.value.momentum.read(at);
                own.cell[Row::held + Fields::conserved + 1][lane] = p.conserve.value.energy.read(at);
            }
            // the table is cyclic in velocity, its last entry holds the first plane
            double w[N.neighbour_width()];
            auto table = p.coll + size_t(c + (p.nv - 1) * p.plane_cells) * N.neighbour_width();
#pragma unroll
            for (int h = 0; h < N.neighbour_width(); ++h) w[h] = table[h];
            double factor = 0;
            if constexpr (N.has_apar) factor = p.vfac.value.read({av});
            auto first = [&](int h) { return present[h] ? reconstruct(p.g[i + across(h)], h, factor, w) : Z{}; };
            rates.advance(w, first(0), first(1));
            stage_neighbours(1, i + p.plane);
            async_copy::commit();
        }
    }
    // Prime the correction buffers before the first velocity barrier.
    if constexpr (N.upwind()) {
        if (live) [[likely]]
            corr(0, row) = correction<N>(p, amu, av, j, next_j);
        if (lifted) corr(0, target) = halo >= 0 ? correction<N>(p, amu, av, halo, next_h) : Z{};
    }
    async_copy::wait<0>();
    if constexpr (N.has_apar) {
        // the same factors as at the halo rows, so the strips do not change the result
        if (mixed && live) {
            Z field = own.cell[Row::held + Fields::skin][lane];
#pragma unroll
            for (int v = 0; v < Velocity5::upper; ++v) {
                if (v >= p.nv) break;
                double factor = p.vfac.value.read({av + v}) * p.coeff.read({c + v * p.plane_cells});
                own.cell[v][lane] = axpy(own.cell[v][lane], factor, field);
            }
        }
    }

    // converts the halo samples of the next plane
    double skin = 0;
    if constexpr (N.has_apar) {
        __syncthreads();
        if (mixed && edge) skin = p.vfac.value.read({av}) * own_halo.skin.maxwell[0][0];
    }
    // byte offsets of planes v-2 to v+2 from the first ring slot
    constexpr int plane_bytes = modes * sizeof(Z);
    int ring[planes] = {3 * plane_bytes, 4 * plane_bytes, 0, plane_bytes, 2 * plane_bytes};
    char *column = reinterpret_cast<char *>(&own.cell[Row::ring][lane]);
    auto sample = [&](int d) -> Z & { return *reinterpret_cast<Z *>(column + ring[d + 2]); };
    // the spatial neighbours keep their address within a plane
    const char *near[Stream::size];
#pragma unroll
    for (int h = 0; h < Stream::size; ++h) {
        int r = row + h + Stream::lower;
        near[h] = reinterpret_cast<const char *>(unsigned(r) < unsigned(nrows) ? &rows[r].cell[Row::ring][lane]
                                                                              : &halo_row(r).plane[0][lane]);
    }
    const int linked_stream = (link >= 0) * Record::width;
#pragma unroll 1
    for (int v = 0; v < p.nv; ++v) {
        async_copy::wait<0>();
        if constexpr (N.has_apar) {
            if (mixed && edge) {
                Z &x = own_halo.plane[v & 1][lane];
                x = axpy(x, skin, own_halo.skin.field[lane]);
            }
        }
        // publish the halo and the records of this plane
        __syncthreads();
        const Record &record = own.record[v & 1];
        const StepRecord &step = block.step[v & 1];
        const int halo_plane = (v & 1) * plane_bytes;
        if (v + 1 < p.nv) [[likely]] {
            stage_halo(v + 1);
            stage_halo_maxwell(v + 2, c + 2 * p.plane_cells);
            stage_record(v + 1);
            stage_step(v + 1);
            if constexpr (N.upwind()) {
                int nbuf = (v + 1) & 1;
                if (live) [[likely]]
                    corr(nbuf, row) = correction<N>(p, amu, av + 1, j, next_j);
                if (lifted)
                    corr(nbuf, target) = halo >= 0 ? correction<N>(p, amu, av + 1, halo, next_h) : Z{};
            }
            if constexpr (rk) {
                if (live) {
                    const size_t next = i + p.plane;
                    auto prefetch = [&](const Z *ptr) {
                        if (ptr) asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr + next));
                    };
                    prefetch(p.bracket.value);
                    prefetch(p.prev.value);
                    prefetch(p.acc.value);
                }
            }
        }
        if (live) [[likely]] {
            if constexpr (N.has_apar) {
                if (mixed) {
                    Z &x = sample(2);
                    x = axpy(x, step.ahead * record.taps[volume_taps - 1], own.cell[Row::held + Fields::skin][lane]);
                }
            }
            Z f = sample(0);
            auto fv = make_window<Velocity5>([&](int d) { return d ? sample(d) : f; });
            fp64 velocity{};
            // the velocity weights include the collisions at the same magnetic moment
            if constexpr (N.collisions) {
                const double *w = record.collision.neighbour;
                double factor = 0;
                if constexpr (N.has_apar) factor = step.next;
                Z below = reconstruct(neighbour(0), 0, factor, w), above = reconstruct(neighbour(1), 1, factor, w);
                stage_neighbours(v + 2, i + 2 * p.plane);
                velocity.value = rates.advance(w, below, above);
                if constexpr (N.conserve) {
                    const double *restore = record.collision.conserve.factor;
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        velocity.add(own.cell[Row::held + Fields::conserved + h][lane], -restore[h]);
                }
            }
            velocity_stencil(velocity, fv, staged_weights{record.taps});
            // the oldest plane is free once the velocity stencil has read it
            stage_sample(sample(-2), v + 3, i + p.ahead);

            const double *sp = record.stream[0] + linked_stream, *cf = record.coeff;
            auto field = make_window<Stream>([&](int d) {
                if (d == 0) return f;
                bool inside = unsigned(row + d) < unsigned(nrows);
                return *reinterpret_cast<const Z *>(near[d - Stream::lower] + (inside ? ring[2] : halo_plane));
            });
            auto [orbit, correction_weight] = folded_stream(sp, field, velocity.value);
            if constexpr (N.energy_projection()) {
                if constexpr (N.mode_taps)
                    orbit = projected_stream(orbit, field, p.curvature.value.taps + u, p.reduced);
                orbit = axpy(orbit, step.damp, own.cell[Row::held + Fields::damped][lane]);
                if constexpr (N.has_apar) {
                    orbit = axpy(orbit, step.speed, own.cell[Row::held + Fields::damped + 1][lane]);
                    orbit = axpy(orbit, -step.skin * cf[0], own.cell[Row::held + Fields::damped + 2][lane]);
                }
            }
            if constexpr (N.upwind()) {
                int cbuf = v & 1;
                auto flux = make_window<Correct4>([&](int d) { return corr(cbuf, row + d); });
                orbit = upwind_stream(orbit, {sp[8], sp[9]}, block.scalars[volume_damping.offset] * cf[1], field, flux);
            }
            if constexpr (N.sbp()) {
                if (int fold = own.fold; fold != row) [[unlikely]] {
                    auto base = reinterpret_cast<const char *>(&rows[fold].cell[Row::ring][lane]);
                    orbit = axpy(orbit, correction_weight, diff(*reinterpret_cast<const Z *>(base + ring[2]), f));
                }
            }
            if ((step.envelope < 0) != inward) [[unlikely]] {
                inward = !inward;
                const size_t at = size_t(u) + inward * p.reduced;
                own.cell[Row::held + Fields::stream][lane] = p.field.read({at});
                if constexpr (N.source_projection()) {
                    own.cell[Row::held + Fields::damped][lane] = p.projection.value.even.read({at});
                    own.cell[Row::held + Fields::damped + 1][lane] = p.projection.value.odd.read({at});
                }
            }
            orbit = axpy(orbit, step.envelope, own.cell[Row::held + Fields::stream][lane]);
            if constexpr (N.source_projection()) {
                orbit = axpy(orbit, step.damp, own.cell[Row::held + Fields::damped][lane]);
                orbit = axpy(orbit, step.damp * step.speed, own.cell[Row::held + Fields::damped + 1][lane]);
            }
            if constexpr (N.sbp()) {
                FaceCell face{link, face_slot, dist, side, amu, av, nrows};
                orbit = face_lift<N>(p, orbit, face, record.face.peer, own.trace * cf[1],
                                     [&](int r) { return halo_row(r).plane[v & 1][lane]; },
                                     [&](int r) { return halo_row(r).basis[lane]; });
            }

            VolumeCell point{{{av}, {c}, {u}, {j}}, {k}, {i}};
            LaneInputs<N> inputs{cf, block.scalars, block.mode[lane], step, own.cell + Row::held, lane};
            RkInputs previous{};
            if constexpr (rk) previous = RkInputs::read(p, i);
            double psi_weight = 0;
            if constexpr (N.sbp()) psi_weight = sp[6];
            Z y = volume_rhs<N>(p, point, Physical{f}, orbit, psi_weight, inputs);
            if constexpr (!rk) {
                p.out[i] = y;
            } else {
                y = axpy(y, 1, previous.bracket);
                RkUpdate update = advance<N>(p, i, f, y, previous, block.scalars);
                Z next = update.next;
                if constexpr (N.measured) {
                    const MeasureRecord &w = record.measure.value;
                    Z g = f, chi = own.cell[Row::held + Fields::slope][lane];
                    if constexpr (N.has_apar) {
                        if (mixed) g = axpy(f, -(step.skin * cf[0]), own.cell[Row::held + Fields::skin][lane]);
                        chi = axpy(chi, step.skin, own.cell[Row::held + Fields::slope + 1][lane]);
                    }
                    Z change = measure(slot, w, cf[0], chi, g, update);
                    slot(measured_pairs) = axpy(slot(measured_pairs), w.mass * cf[0], change);
                    if constexpr (N.has_apar)
                        slot(measured_pairs + 1) = axpy(slot(measured_pairs + 1), w.mass * cf[0] * step.skin, change);
                }
                moment(0) = axpy(moment(0), step.weight, next);
                if constexpr (N.sbp()) moment(1) = axpy(moment(1), sp[7], next);
                if constexpr (N.speed())
                    moment(p.speed_slot) = axpy(moment(p.speed_slot), step.weight * step.speed, next);
                if constexpr (N.has_apar)
                    moment(p.current_slot) = axpy(moment(p.current_slot), step.current, next);
                if constexpr (N.conserve) {
                    const double *w = record.collision.conserve.weight;
                    moment(p.conserved_slot) = axpy(moment(p.conserved_slot), w[0], next);
                    moment(p.conserved_slot + 1) = axpy(moment(p.conserved_slot + 1), w[1], next);
                }
            }
        }
        async_copy::commit();
        if constexpr (N.has_apar) {
            if (mixed && edge) skin = step.next * own_halo.skin.maxwell[(v + 1) & 1][0];
        }
        i += p.plane;
        c += p.plane_cells;
        ++av;
        int oldest = ring[0];
#pragma unroll
        for (int h = 0; h + 1 < planes; ++h) ring[h] = ring[h + 1];
        ring[planes - 1] = oldest;
    }
    if constexpr (rk) {
        if (live) {
            p.q.value[u] = moment(0);
            if constexpr (N.sbp()) p.t.value[u] = moment(1);
            if constexpr (N.speed()) {
                if (p.speed.value.charge) p.speed.value.charge[u] = moment(p.speed_slot);
            }
            if constexpr (N.has_apar) {
                Z cur = moment(p.current_slot);
                if constexpr (N.energy_projection()) {
                    p.current.value[u] = cur;
                } else {
                    double scale = p.ampere_gyro.value.read({u});
                    p.current.value[u] = {scale * cur.x, scale * cur.y};
                }
            }
            if constexpr (N.conserve) {
                p.conserve.value.next_momentum[u] = moment(p.conserved_slot);
                p.conserve.value.next_energy[u] = moment(p.conserved_slot + 1);
            }
        }
    }
    if constexpr (N.measured) {
        auto &m = p.measure.value;
        double parseval = 0;
        if (live) {
            parseval = m.parseval.read({k});
            Z change = slot(measured_pairs);
            m.density[u] = {parseval * change.x, parseval * change.y};
            if constexpr (N.has_apar) {
                change = slot(measured_pairs + 1);
                m.current[u] = {parseval * change.x, parseval * change.y};
            }
        }
        namespace cg = cooperative_groups;
        auto group = cg::tiled_partition<modes>(cg::this_thread_block());
        size_t index = size_t(u / p.nk) * mode_groups(p.nk) + (u % p.nk) / modes;
        for (int h = 0; h < measured_forms; ++h) {
            double x = h % 2 ? slot(h / 2).y : slot(h / 2).x;
            double sum = cg::reduce(group, parseval * x, cg::plus<double>{});
            if (group.thread_rank() == 0 && live)
                m.partials[index * measured_forms + h] = sum;
        }
    }
}

template <VolumeTerms N, class Schedule>
__global__ __launch_bounds__(Schedule::threads, (VolumePolicy<N, Schedule>::launch_blocks(target_sm)))
void sbp_volume(Volume<N> p) {
    sweep<N, Schedule>(p);
}

template <VolumeTerms N, class Schedule>
__global__ __launch_bounds__(Schedule::threads, (VolumePolicy<N, Schedule>::launch_blocks(target_sm)))
void sbp_volume_measured(Volume<N> p) {
    sweep<N, Schedule>(p);
}

template <int Rank, bool Apar, bool RK, bool Collisions, bool Conserve, bool Wide, bool Measured,
          bool Native, bool Projected, bool ModeTaps>
struct VolumeSweep {
    static constexpr auto name = "sbp::VolumeSweep";
    static_assert(Rank >= 0 && Rank <= 2);
    static constexpr VolumeTerms terms{Rank, Apar, RK, Collisions, Conserve, Measured, Native, Projected, ModeTaps};
    static_assert(!ModeTaps || terms.energy_projection());
    static_assert(!(Native || Projected) || Rank == 0);
    static_assert((RK && Wide) || !Measured);
    using Family = VolumeFamily<terms>;
    using Schedule = std::conditional_t<Wide, typename Family::Wide, typename Family::Compact>;
    using Argument = Volume<terms>;
    static auto kernel() {
        if constexpr (Measured) return sbp_volume_measured<terms, Schedule>;
        else return sbp_volume<terms, Schedule>;
    }
};

} // namespace sbp
