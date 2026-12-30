#include <gyaradax/execution/sbp/faces.cuh>
#include <gyaradax/execution/sbp/projection.cuh>
#include <gyaradax/execution/sbp/upwind.cuh>
#include <gyaradax/execution/sbp/volume.cuh>
#include <algorithm>
#include <climits>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace sbp;
using namespace stencil;
using std::cout;

void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

std::vector<int> read_array(int size, int limit) {
    std::vector<int> data(size);
    for (int& x : data)
        require((std::cin >> x) && x < limit, "Invalid SBP topology index");
    return data;
}

void launch(dim3 grid, dim3 block, size_t bytes) {
    require(grid.y <= SmResources::max_grid_yz && grid.z <= SmResources::max_grid_yz,
            "Unsupported SBP launch grid");
    cout << R"("grid":[)" << grid.x << ',' << grid.y << ',' << grid.z
         << R"(],"block":[)" << block.x << ',' << block.y << ',' << block.z
         << R"(],"shared_bytes":)" << bytes;
}

struct Sweep {
    Chain chain;
    StripPlan plan;
    int64_t internal = 0, linked = 0, open = 0, partial = 0, corrections = 0;

    template<class Visit>
    void enumerate(Visit visit) {
        for (int i = 0; i < plan.strips; ++i) {
            Strip strip = strip_bounds(plan.rows, i, plan.strips, chain.ns);
            partial += strip.stop - strip.start < plan.rows
                ? divide_up(chain.nk, strip_modes) : int(chain.nk % strip_modes != 0);
            for (int k = 0; k < chain.nk; ++k)
                visit(strip, k);
        }
    }

    void halo(int s, int k, bool correction = false) {
        if (chain.cell(s, k) < 0) {
            ++open;
            return;
        }
        if (s >= 0 && s < chain.ns) ++internal;
        else ++linked;
        corrections += correction;
    }

    void report() const {
        cout << R"(,"strips":)" << plan.strips << R"(,"rows":)" << plan.rows
             << R"(,"partial_tiles":)" << partial
             << R"(,"interior_loads":)" << chain.ns * chain.nk
             << R"(,"internal_halo_loads":)" << internal
             << R"(,"linked_halo_loads":)" << linked
             << R"(,"open_halo_slots":)" << open;
    }
};

const char* variant_name(SolveVariant variant) {
    switch (variant) {
    case SolveVariant::dmma_register: return "dmma_register";
    case SolveVariant::dmma_split: return "dmma_split";
    case SolveVariant::dmma: return "dmma";
    case SolveVariant::scalar_cached: return "scalar_cached";
    case SolveVariant::scalar: return "scalar";
    }
    throw std::logic_error("Unknown SBP solve variant");
}
} // namespace

int main() try {
    int ns, nk, na, nv, nm, rank, ke, ko, poles, sm;
    bool upwind, collisions, apar, conserve, paired, face_paired, native, projected, mode_taps;
    int nf, face_rank;
    SharedMemory shared;
    require(bool(std::cin >> ns >> nk >> na >> nv >> nm >> rank >> upwind
                 >> collisions >> apar >> conserve >> paired >> ke >> ko >> poles >> sm
                 >> shared.per_sm >> shared.per_block >> shared.reserved
                 >> nf >> face_rank >> face_paired >> native >> projected >> mode_taps), "Invalid SBP parameters");
    require(!native || !(upwind || nf || face_rank), "The native closure has no open faces or poles");
    require(!upwind || !projected, "Upwinding does not project curvature");
    require(!mode_taps || (projected && !native), "Mode taps require projected SBP curvature");
    require(ns >= (native ? VolumeTile<VolumeTerms{0, false, true, false, false, false, true}>::min_extent : sbp::min_cells) && nk > 0 && na > 0 && nv > 0 && nm > 0 &&
            int64_t(na) * nm <= SmResources::max_grid_yz &&
            int64_t(ns) * nk <= INT_MAX / (na * nm) &&
            int64_t(ns) * nv <= INT_MAX / (upwind ? 20 : 16) / (na * nm),
            "Unsupported SBP volume extent");
    require(upwind ? (rank >= 1 && rank <= ke && ke <= 2 &&
                      (ko == 0 || ko == 1) && poles > 0 && nv > paired &&
                      int64_t(na) * nv <= SmResources::max_grid_yz &&
                      int64_t(ns) * nk * na * rank * (ke + ko) <= INT_MAX)
                   : rank == 0, "Invalid SBP basis or pole configuration");
    auto links = read_array(2 * nk, nk);
    auto slots = read_array(2 * nk, 2 * nk);
    auto correction_row = read_array(ns, ns);
    auto active = read_array(nk, 2);
    for (int mask : active) require(mask >= 0, "Invalid SBP active mask");
    Chain chain{links.data(), ns, nk};
    int64_t open = 0, synthesis = 0, complete = 0, correction_samples = 0, active_samples = 0;
    for (int i = 0; i < 2 * nk; ++i) {
        open += links[i] < 0;
        synthesis += links[i] < 0 && slots[i] >= 0;
    }
    SolvePlan solve{};
    if (upwind) {
        solve = dispatch_solve(ke, ko, rank, paired, [&]<UpwindCfg Cfg>() {
            return solve_plan<Cfg>(ns * nk, na, nv, sm, shared.per_block);
        });
    }
    const bool split = solve.variant == SolveVariant::dmma_split;
    constexpr int cells = DmmaScratch<1, 1>::cells;
    int64_t incident = 0, active_blocks = 0;
    bool any_left = false, any_right = false;
    for (int s = 0; s < ns; ++s) {
        require(correction_row[s] >= 0, "Invalid SBP correction row");
        if (correction_row[s] != s) correction_samples += nk;
        for (int k = 0; k < nk; ++k) {
            bool left = chain.complete(s, k);
            bool right = chain.previous_complete(s, k, chain.cell(s - 1, k));
            complete += left;
            incident += left || right;
            any_left |= left;
            any_right |= right;
            int end = s * nk + k + 1;
            if (end % cells == 0 || end == ns * nk) {
                active_blocks += split ? any_left + any_right : (any_left || any_right);
                any_left = any_right = false;
            }
            active_samples += active[k] != 0;
        }
    }
    int64_t linked = 2 * nk - open;
    const int peers = native ? 0 : closure_rows;
    cout << R"({"topology":{"complete_windows":)" << complete
         << R"(,"incident_cells":)" << incident
         << R"(,"active_dmma_blocks":)" << (upwind &&
                solve.variant != SolveVariant::scalar && solve.variant != SolveVariant::scalar_cached
                ? active_blocks : 0)
         << R"(,"open_faces":)" << open << R"(,"linked_faces":)" << linked
         << R"(,"synthesis_faces":)" << synthesis << R"(},"volume":{)";

    auto volume = [&]<class Schedule>(Plan<Schedule> plan, bool large) {
        using Tile = typename Schedule::tile_type;
        launch(Tile::grid(na, nm, nk, plan.strips()), plan.threads(), Schedule::bytes(plan));
        Sweep sweep{chain, {plan.strips(), plan.rows()}};
        sweep.enumerate([&](Strip strip, int k) {
            for (int row = 0; row < plan.rows() && row < 2 * Tile::halo_rows; ++row) {
                bool right = row >= Tile::halo_rows;
                int depth = row % Tile::halo_rows;
                int s = right ? strip.stop + depth : strip.start - 1 - depth;
                int width = s >= 0 && s < ns ? int(Tile::Stream::upper) : int(Tile::halo_rows);
                int correction = right ? Tile::Correction::upper : -Tile::Correction::lower;
                if (depth < width) sweep.halo(s, k, upwind && depth < correction);
            }
        });
        sweep.report();
        cout << R"(,"wide":)" << std::boolalpha << large
             << R"(,"correction_loads":)" << (upwind ? ns * nk + sweep.corrections : 0);
    };
    auto with_terms = [&](bool coll, bool rk, auto visit) {
        dispatch_volume({rank, apar, rk, coll, conserve, false, native, projected, mode_taps}, visit);
    };
    with_terms(collisions, true, [&]<VolumeTerms N>() {
        using Family = VolumeFamily<N>;
        std::visit([&]<class S>(Plan<S> plan) {
            require(bool(plan), "Unsupported SBP strip count or shared memory budget");
            constexpr bool large = std::is_same_v<S, typename Family::Wide>;
            volume.template operator()<S>(plan, large);
        }, Family::Plans::select(ns, shared));
    });
    cout << R"(,"correction_samples":)" << correction_samples << R"(,"active_samples":)" << active_samples
         << R"(,"closure_samples":)" << int64_t(2) * nk * peers
         << R"(,"peer_samples":)" << linked * peers
         << R"(,"peer_taps":)" << linked * peers * closure_rows
         << R"(,"synthesis_samples":)" << synthesis * closure_rows << '}';
    cout << R"(,"volume_choices":[)";
    bool comma = false;
    auto choice = [&]<VolumeTerms N, class S>(bool large) {
        const int resident = large ? S::resident(ns, shared) : S::blocks;
        auto plan = S::plan(ns, shared, resident);
        if (comma) cout << ',';
        comma = true;
        cout << R"({"collisions":)" << N.collisions << R"(,"moments":)" << N.moments()
             << R"(,"register_floor":)" << S::register_floor
             << R"(,"schedule_blocks":)" << S::blocks
             << R"(,"launch_bound_threads":)" << S::threads
             << R"(,"launch_bound_blocks":)" << VolumePolicy<N, S>::launch_blocks(sm)
             << R"(,"capacity":)" << S::capacity(shared, S::threads, resident) << ',';
        if (!plan)
            cout << R"("wide":)" << large << R"(,"rejected":"Strip capacity or grid limit")";
        else volume.template operator()<S>(plan, large);
        cout << '}';
    };
    for (int coll = 0; coll <= int(collisions); ++coll) {
        for (bool large : {false, true}) {
            for (bool rk : {false, true}) {
                with_terms(coll, rk, [&]<VolumeTerms N>() {
                    using Family = VolumeFamily<N>;
                    if (large) choice.template operator()<N, typename Family::Wide>(true);
                    else choice.template operator()<N, typename Family::Compact>(false);
                });
            }
        }
    }
    cout << ']';
    if (!native) {
        cout << R"(,"fields":{)";
        launch(PointBlock::count(ns * nk), PointBlock::threads, 0);
        cout << '}';
    }
    if (face_rank) {
        require(nf > 0 && nf <= 2 * nk && face_rank > 0 && face_rank <= nm &&
                face_rank <= SmResources::max_grid_yz / 2 &&
                int64_t(na) * nv <= SmResources::max_grid_yz, "Invalid SBP face dimensions");
        int dim = na * (face_paired ? nv / 2 : nv) * face_rank;
        auto faces = FacePlan::select(na, nv, nk, face_rank, dim);
        cout << R"(,"trace":{)";
        launch(faces.trace_grid, PointBlock::threads, 0);
        cout << R"(,"passes":)" << (faces.rank ? 1 : face_rank) << R"(},"characteristics":{)";
        launch(nf, faces.response_threads, 0);
        cout << R"(,"chunks":)" << divide_up(dim, faces.response_threads) << '}';
    }
    if (upwind) {
        auto plan = StripPlan::balance(ns, ProjectTile::max_rows);
        cout << R"(,"project":{)";
        launch(ProjectTile::grid(na, nv, nk, plan.strips), ProjectTile::block(plan.rows),
               ProjectTile::bytes(plan.rows));
        Sweep project{chain, plan};
        project.enumerate([&](Strip strip, int k) {
            for (int row = 0; row < ProjectTile::halos; ++row)
                project.halo(ProjectTile::halo_row(strip, row), k);
        });
        project.report();
        cout << R"(,"complete_windows":)" << complete << R"(},"solve":{)";
        launch(solve.grid, solve.block, solve.bytes);
        cout << R"(,"variant":")" << variant_name(solve.variant) << R"(","poles":)" << poles << '}';
    }
    cout << "}\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
