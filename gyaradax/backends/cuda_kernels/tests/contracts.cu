// Compile with just the numerical library on the include path. No XLA or GPU required.
#include <gyaradax/execution/native/parallel.cuh>
#include <gyaradax/execution/native/sweep.cuh>
#include <gyaradax/execution/sbp/projection.cuh>
#include <gyaradax/execution/sbp/upwind.cuh>
#include <gyaradax/execution/sbp/volume.cuh>
#include <gyaradax/ops/native/arithmetic.cuh>
#include <gyaradax/types/windows.cuh>
#include <gyaradax/ops/sbp/fields.cuh>
#include <gyaradax/ops/sbp/projection.cuh>

namespace contracts {
using namespace stencil;

using Velocity = register_window<double2, Velocity5>;
static_assert(WindowFor<Velocity, Velocity5>);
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

static_assert(ParallelBlock{512, 16, 32}.valid());
static_assert(!ParallelBlock{256, 16, 32}.valid());
static_assert(!ParallelBlock{512, 16, 32, true}.valid());
static_assert(ParallelScratch<true>::bytes(512) == 3 * 512 * sizeof(double2));
static_assert(ParallelScratch<false>::bytes(512) == 2 * 512 * sizeof(double2));

using Curved = sbp::VolumeTile<sbp::VolumeNumerics{3, 0, false}>;
using Upwind = sbp::VolumeTile<sbp::VolumeNumerics{4, 2, true}>;
static_assert(Curved{13, 0}.bytes() == 19 * 5 * 16 * sizeof(double2));
static_assert(Upwind{14, 3}.bytes() == (22 * 5 + 14 * 3 + 17 * 2) * 16 * sizeof(double2));
static_assert(sbp::ProjectTile::bytes(18) == 2 * 21 * 16 * sizeof(double2));
static_assert(sbp::PoleScratch<2, 1>::bytes<true>(9) ==
              sbp::PoleScratch<2, 1>::bytes<false>(9) + 2 * 9 * 4 * 8 * sizeof(double2));
static_assert(sbp::DmmaScratch<2, 1>::bytes<false>(9) ==
              sbp::DmmaScratch<2, 1>::bytes<true>(9) + 9 * 36 * sizeof(double));
} // namespace contracts

int main() {
    // At most four complete ky columns fit here. A third tile is essential.
    using namespace electrostatic;
    auto grid = SweepGrid::tile(Grid{1, 8, 2, 128, 11, 9, 1});
    if (grid.n_tiles != 3 || grid.ky_tile != 3) return 1;
    int threads = SweepGrid::threads(grid.ns, grid.ky_tile);
    if (Scratch<double2>::bytes(threads) != 6 * 384 * sizeof(double2)) return 2;
    if (Scratch<cds>::bytes(threads) != 6 * 384 * sizeof(cds)) return 3;
    return 0;
}
