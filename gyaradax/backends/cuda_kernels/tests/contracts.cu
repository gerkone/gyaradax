// Compile with just the numerical library on the include path. No XLA or GPU required.
#include <gyaradax/execution/native/parallel.cuh>
#include <gyaradax/execution/native/shard_halo.cuh>
#include <gyaradax/execution/native/sweep.cuh>
#include <gyaradax/execution/native/velocity.cuh>
#include <gyaradax/execution/sbp/projection.cuh>
#include <gyaradax/execution/sbp/upwind.cuh>
#include <gyaradax/execution/sbp/volume.cuh>
#include <gyaradax/ops/native/arithmetic.cuh>
#include <gyaradax/types/windows.cuh>
#include <gyaradax/ops/sbp/em.cuh>
#include <gyaradax/ops/sbp/fields.cuh>
#include <gyaradax/ops/sbp/projection.cuh>
#include <gyaradax/ops/sbp/volume.cuh>

namespace contracts {
using namespace stencil;

using Velocity = register_window<double2, Velocity5>;
static_assert(WindowFor<Velocity, Velocity5>);
static_assert(WindowFor<Velocity, CollisionVelocity>);
static_assert(!WindowFor<Velocity, CollisionMu>);
static_assert(!WindowFor<Velocity, Stream5>);
static_assert(!SampleAt<Velocity, -3> && !SampleAt<Velocity, 3>);
static_assert(WindowFor<register_window<double2, Stream7>, Stream5>);
static_assert(WindowFor<sbp::ProjectWindow, Project4>);
static_assert(!WindowFor<sbp::ProjectWindow, Correct4>);
static_assert(!WindowFor<register_window<double2, Correct4>, Project4>);

struct MissingCentre {
    using support_type = Velocity5;
    using value_type = double2;
    template <int D> requires (D != 0)
    constexpr double2 get() const { return {}; }
};
static_assert(!WindowFor<MissingCentre, Velocity5>);

template <class V, class I>
concept Indexable = requires(V v, I i) { v[i]; };

static_assert(Indexable<phase_view<double2>, phase_index<size_t>>);
static_assert(!Indexable<phase_view<double2>, gyro_index>);
static_assert(!Indexable<gyro_view<double2>, field_index>);
static_assert(!Indexable<field_view<double2>, phase_index<int>>);
static_assert(sizeof(phase_view<double2>) == sizeof(double2*));
static_assert(sizeof(Physical) == sizeof(double2));
static_assert(!std::convertible_to<Mixed, Physical>);
static_assert(!std::convertible_to<Response, Physical>);

using Skin = factored_view<sbp::VelocityFactor, view<const double, coeff_index, 6>, sbp::GyroFactor>;
static_assert(Indexable<Skin, sbp::EmPoint>);
static_assert(!Indexable<Skin, point<species_v_index, gyro_index>>);
static_assert(!Indexable<Skin, point<coeff_index, gyro_index>>);
static_assert(sizeof(Skin) == 3 * sizeof(const double*));

constexpr bool factors() {
    constexpr double v[] = {2, 3}, bessel[] = {5, 7, 11, 13};
    double packed[24]{};
    packed[18] = 17;
    constexpr sbp::EmLayout layout{1, 2, 2};
    auto p = layout.advance(layout.at(0, 0, 0, 1, 2), 1);
    Skin skin{{v}, {packed}, {bessel}};
    auto cached = factored_view{fixed_factor<double, species_v_index>{v[1]},
                                view<const double, coeff_index, 6>{packed}, sbp::GyroFactor{bessel}};
    return skin[p] == 3 * 17 * 11 && cached[p] == skin[p] && p.field_index::offset == 2;
}
static_assert(factors());

static_assert(Indexable<view<const int, end_index>, end_index>);
static_assert(!Indexable<view<const int, end_index>, mode_index>);
static_assert(!Indexable<view<const int, kx_index>, mode_index>);
static_assert(!Indexable<view<const double, mode_index>, kx_index>);
static_assert(!Indexable<view<const double, mode_index>, velocity_index>);
static_assert(!Indexable<view<const double, coeff_index, 6>, sbp::stream_row_index>);

constexpr bool records() {
    double table[12]{};
    for (int i = 0; i < 12; ++i) table[i] = i;
    view<const double, coeff_index, 6> rows{table};
    return rows.read({1}, 3) == 9 && rows.read({1}) == 6;
}
static_assert(records());

static_assert(VelocityHalo::index(1, -2, 7) == 4);
static_assert(VelocityHalo::index(1, -1, 7) == 5);
static_assert(VelocityHalo::index(1, 7, 7) == 6);
static_assert(VelocityHalo::index(1, 8, 7) == 7);
static_assert(PointBlock::active(1) == SmResources::warp);
static_assert(PointBlock::active(PointBlock::threads + 1) == PointBlock::threads);
static_assert(!ModeTile::plan(0, 3, 32).count);
static_assert(!ModeTile::plan(1, 0, 32).count);
static_assert(!ModeTile::plan(33, 3, 32).count);
static_assert(ModeTile::plan(19, 35, 512).width == 18);
static_assert(ModeTile{2, 18}.lane(17, 1, 35).ky == 34);
static_assert(!ModeTile{2, 18}.lane(17, 1, 35).live);
static_assert(ModeTile{1, 32}.lane<false>(35, 0, 32).row == 1);

template <class Short>
constexpr bool columns() {
    for (int rows = 1; rows <= ParallelFamily::max_rows; ++rows) {
        for (int modes : {1, 17, 32, 63, 65}) {
            bool valid = ParallelFamily::plan<Short>(rows, modes, false, [&]<class Bounds>(ModeTile tile) {
                return tile.width * rows <= Bounds::threads &&
                       tile.count * tile.width >= modes &&
                       (tile.count - 1) * tile.width < modes &&
                       tile.count == divide_up(modes, Bounds::threads / rows);
            });
            if (!valid) return false;
        }
    }
    return true;
}
static_assert(columns<CompactColumns>());
static_assert(columns<AparColumns>());
static_assert(AparColumns::threads == 384 && AparColumns::blocks == 2);
static_assert(ModeTile::plan(48, 24, AparColumns::threads).width == 8);
constexpr bool wide_offsets() {
    return ParallelFamily::plan<CompactColumns>(8, 8, true, [&]<class Policy>(ModeTile) {
        return std::same_as<typename Policy::offset_type, size_t>;
    });
}
static_assert(wide_offsets());
static_assert(MomentTile::chunks(8, 256) == 8);
static_assert(MomentTile::chunks(1024, 1024) == 256);
static_assert(MomentTile::chunks(16, 1024 * 1024) == 1);
static_assert(CollisionTile::samples == CollisionTile::chunk + 2);

static_assert(ParallelScratch<true>::bytes(512) == 3 * 512 * sizeof(double2));
static_assert(ParallelScratch<false>::bytes(512) == 2 * 512 * sizeof(double2));

// ring, held fields, moments and row records of one row, then its trace weight and fold
constexpr size_t row_bytes(int cells, int entries) {
    return cells * 16 * sizeof(double2) + 2 * entries * sizeof(double) + 16;
}
using Curved = sbp::VolumeTile<VolumeTerms{0, false, true, false}>;
using Upwind = sbp::VolumeTile<VolumeTerms{2, true, true, false}>;
using Spare = sbp::VolumeTile<VolumeTerms{0, false, true, false}, true>;
static_assert(sizeof(Curved::Row) == row_bytes(5 + 4 + 3, 12 + 2 * 8 + 4));
static_assert(sizeof(Upwind::Row) == row_bytes(5 + 4 + 3, 12 + 2 * 10 + 4));
// two samples, two fields and the conserved pair, with 8 collision and 4 conservation entries
using Colliding = sbp::VolumeTile<VolumeTerms{0, true, true, true, true}, true>;
static_assert(sizeof(Colliding::Row) == row_bytes(5 + 5 + 6, 12 + 2 * 8 + 4 + 8 + 4));
static_assert(sizeof(Curved::Row) - sizeof(Spare::Row) == 3 * 16 * sizeof(double2));
static_assert(Curved{13}.bytes() - Curved{12}.bytes() == sizeof(Curved::Row));
static_assert(Upwind{14}.bytes() - Upwind{13}.bytes() == sizeof(Upwind::Row) + 2 * 16 * sizeof(double2));

using Schedules = sbp::VolumeFamily<VolumeTerms{2, true, true, false}>;
using Curvature = sbp::VolumeFamily<VolumeTerms{0, true, true, false}>;
using Family = Schedules::Plans;
constexpr SharedMemory hopper{228 * 1024, 227 * 1024, 1024};
constexpr SharedMemory ga10x{100 * 1024, 99 * 1024, 1024};

// five forms and the two moments of the change, the two fields of the slope and the weights
constexpr VolumeTerms measured{0, true, true, false, false, true};
using Measuring = sbp::VolumeFamily<measured>;
static_assert(sizeof(sbp::VolumeTile<measured, true>::Row) == row_bytes(5 + 5 + 2 + 7, 12 + 2 * 8 + 4 + 2));
static_assert(Measuring::Plans::select(18, hopper).index() == 1);
static_assert(sbp::mode_groups(sbp::strip_modes + 1) == 2);

template <class Choice> constexpr bool is_wide(Choice choice) { return choice.index() == 1; }
template <class Choice> constexpr int strips(Choice choice) {
    return std::visit([](auto plan) { return plan.strips(); }, choice);
}
template <class Choice> constexpr int rows(Choice choice) {
    return std::visit([](auto plan) { return plan.rows(); }, choice);
}

static_assert(!std::is_constructible_v<Plan<Schedules::Compact>, StripPlan>);
static_assert(!std::is_convertible_v<Plan<Schedules::Compact>, Plan<Schedules::Wide>>);

static_assert(SmResources::reg_cap(288, 3) == 72);
static_assert(SmResources::reg_cap(289, 3) == 64);
using Electrostatic = sbp::VolumeFamily<VolumeTerms{0, false, true, false}>::Plans;
static_assert(!is_wide(Electrostatic::select(18, hopper)));
static_assert(is_wide(Electrostatic::select(19, hopper)));
static_assert(is_wide(Family::select(18, hopper)));
static_assert(strips(Family::select(20, hopper)) == 1);
static_assert(strips(Family::select(21, hopper)) == 2);
static_assert(strips(Family::select(24, hopper)) == 2);
static_assert(strips(Family::select(19, ga10x)) == 2);
static_assert(rows(Family::select(37, hopper)) == 19);
static_assert(rows(Family::select(32, hopper)) == 16);
static_assert(strips(Family::select(19, {})) == 0);
static_assert(strips(Family::select(65535 * 20, hopper)) == 65535);
static_assert(strips(Family::select(65535 * 20 + 1, hopper)) == 0);
constexpr int last_extent = 20 * 65535 - 19;
static_assert(strips(Family::select(last_extent, hopper)) == 65535);
static_assert(sbp::strip_bounds(20, 65534, 65535, last_extent).stop == last_extent);
static_assert(is_wide(Family::select(17, ga10x)));
static_assert(is_wide(Family::select(18, hopper, TileLayout::wide)));
static_assert(strips(Family::select(18, hopper, TileLayout::wide)) == 1);
static_assert(!is_wide(Family::select(17, ga10x, TileLayout::compact)));
static_assert(strips(Family::select(7, hopper)) == 0);
static_assert(strips(Family::select(8, hopper)) == 1);

template <class Policies>
constexpr bool valid_plans(SharedMemory shared) {
    using Tile = typename Policies::Wide::tile_type;
    for (int ns = Tile::min_extent; ns <= 256; ++ns) {
        for (auto layout : {TileLayout::automatic, TileLayout::compact, TileLayout::wide}) {
            bool valid = std::visit([&]<class S>(Plan<S> plan) {
                if (!plan) return layout != TileLayout::automatic;
                return plan.rows() * plan.strips() >= ns &&
                       (plan.rows() - 1) * plan.strips() < ns && plan.threads() <= S::threads &&
                       plan.rows() >= S::min_rows &&
                       S::bytes(plan) <= shared.budget(1);
            }, Policies::Plans::select(ns, shared, layout));
            if (!valid) return false;
        }
    }
    return true;
}
using CollidingUpwind = sbp::VolumeFamily<VolumeTerms{2, true, true, true, true}>;
static_assert(valid_plans<CollidingUpwind>(hopper) && valid_plans<CollidingUpwind>(ga10x));
static_assert(valid_plans<Measuring>(hopper) && valid_plans<Measuring>(ga10x));

// the small device has no plan for these field lines only
template <VolumeTerms N>
constexpr bool rejects(int first, int last) {
    using Plans = sbp::VolumeFamily<N>::Plans;
    for (int ns = sbp::min_cells; ns <= 256; ++ns) {
        bool planned = strips(Plans::select(ns, ga10x)) > 0;
        if (planned == (ns >= first && ns <= last)) return false;
    }
    return valid_plans<sbp::VolumeFamily<N>>(hopper);
}
static_assert(rejects<VolumeTerms{0, true, true, true, true, true}>(14, 14));
static_assert(rejects<VolumeTerms{2, true, true, true, false, true}>(14, 14));
static_assert(rejects<VolumeTerms{2, true, true, true, true, true}>(13, 14));
static_assert(valid_plans<Schedules>(hopper) && valid_plans<Schedules>(ga10x));
static_assert(valid_plans<Curvature>(hopper) && valid_plans<Curvature>(ga10x));

static_assert(sbp::ProjectTile::bytes(18) == 2 * 21 * 16 * sizeof(double2));
static_assert(sbp::PoleScratch<2, 1>::bytes<true>(9) ==
              sbp::PoleScratch<2, 1>::bytes<false>(9) + 2 * 9 * 4 * 8 * sizeof(double2));
static_assert(sbp::DmmaScratch<2, 1>::bytes<false>(9) ==
              sbp::DmmaScratch<2, 1>::bytes<true>(9) + 9 * 36 * sizeof(double));
static_assert(sbp::DmmaScratch<2, 1>::register_output(2, 16));
static_assert(!sbp::DmmaScratch<2, 1>::register_output(3, 16));
static_assert(!sbp::DmmaScratch<2, 2>::register_output(1, 16));
using IncidentTile = sbp::DmmaScratch<3, 2, true>;
static_assert(IncidentTile::register_output(2, 16));
static_assert(!IncidentTile::register_output(2, 15));
static_assert(!IncidentTile::register_output(1, 16));
static_assert(IncidentTile::bytes<true>(32) == (16 * 52 + 32 * 36) * sizeof(double));
} // namespace contracts

int main() {
    // At most four complete ky columns fit here. A third tile is essential.
    using namespace electrostatic;
    SweepGrid grid{8, 2, 128, 11, 9, 1, {}};
    auto status = SweepFamily<false, Boundary::zero>::select(grid, [&]<class Schedule>() {
        return Schedule::chunk == 8 ? cudaSuccess : cudaErrorInvalidConfiguration;
    });
    if (status != cudaSuccess) return 4;
    if (grid.modes.count != 3 || grid.modes.width != 3) return 1;
    int threads = grid.threads();
    if (Scratch<double2>::bytes(threads) != 6 * 384 * sizeof(double2)) return 2;
    if (Scratch<cds>::bytes(threads) != 6 * 384 * sizeof(cds)) return 3;
    return 0;
}
