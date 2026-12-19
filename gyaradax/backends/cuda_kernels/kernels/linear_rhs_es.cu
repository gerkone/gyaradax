#include "layout.cuh"
#include "recipe.cuh"
#include "native/linear_rhs_es.cuh"

template <> struct stencil::Wire<electrostatic::ds> { using type = ffi::Buffer<ffi::F32>; };

namespace {
using namespace electrostatic;
using namespace stencil;

template <class Math, bool RK>
ffi::Error sweep(Submit& submit, ffi::RemainingArgs args, ffi::RemainingRets rets, ffi::Dictionary attrs) {
    using Scalar = typename Math::Scalar;
    using Storage = Scratch<typename Math::Value>;
    Layout layout{args, rets, attrs};
    Grid g{layout.integer(attr::nsp), layout.integer(attr::nv), layout.integer(attr::nmu), layout.integer(attr::ns),
           layout.integer(attr::nkx), layout.integer(attr::nky), layout.integer(attr::n_class)};
    const bool colliding = layout.integer(attr::has_coll), vp = layout.integer(attr::has_vp_halo),
               mu = layout.integer(attr::has_mu_halo);
    if (g.ns <= 0 || g.nky <= 0 || g.ns > max_rows || g.nsp < 1 ||
        g.nv < 1 || g.nmu < 1 || g.nkx < 1)
        return ffi::Error::InvalidArgument("invalid electrostatic RHS dimensions");
    if (g.points() >= (1LL << 31))
        return ffi::Error::InvalidArgument("electrostatic RHS grid too large for 32-bit indices");

    layout.set_batch(g.points());
    auto df = layout.input<double2>(), phi = layout.input<double2>();
    auto bessel = layout.input<Scalar>(), upar = layout.input<Scalar>(), t7 = layout.input<Scalar>();
    auto par_class = layout.input<int>();
    auto maps = layout.input<int2>();
    auto wvp = layout.input<Scalar>(), drift_x = layout.input<Scalar>(), drift_y = layout.input<Scalar>();
    auto drive_a = layout.input<Scalar>(), drive_b = layout.input<Scalar>(), hyper = layout.input<Scalar>();
    auto kx = layout.input<Scalar>(), ky = layout.input<Scalar>(), coll = layout.input<Scalar>();
    auto out = layout.output();
    Port<const double2> prev{}, acc{}, bracket{}, collision_rhs{};
    Port<const double> coef{};
    Port<double2> stage{};
    bool has_bracket = false, has_stage = false;
    bool has_collision_rhs = false;
    if constexpr (RK) {
        prev = layout.input<double2>();
        acc = layout.input<double2>();
        bracket = layout.input<double2>();
        collision_rhs = layout.input<double2>();
        coef = layout.input<double>();
        stage = layout.output();
        has_bracket = layout.integer(attr::has_bracket);
        has_stage = layout.integer(attr::has_stage);
        has_collision_rhs = layout.integer(attr::has_collision_rhs);
    }
    auto vp_halo = layout.input<double2>(), mu_halo = layout.input<double2>();
    if (!layout.complete()) return ffi::Error::InvalidArgument("invalid electrostatic RHS arguments");

    SweepGrid grid{g.nv, g.nmu, g.ns, g.nkx, g.nky, g.n_class, {}};
    constexpr bool ds = std::is_same_v<Math, DoubleSingle>;
    auto select = [&]<bool Coll, bool Sharded>() {
        constexpr Boundary edges = Sharded ? Boundary::sharded : Boundary::zero;
        constexpr ElectrostaticTerms terms{ds, Coll, RK};
        using Family = SweepFamily<terms.compact(), edges>;
        return Family::select(grid, [&]<class Schedule>() {
            int nt = grid.threads();
            Launch launch{dim3(Schedule::grid_size(grid, g.nsp)), dim3(nt), Storage::bytes(nt),
                          Storage::bytes(Schedule::threads)};
            auto bind = [=](Buffers b, int64_t i) {
                Args<Scalar> a{};
                a.grid = grid;
                a.df = df(b, i);
                a.phi = phi(b, i);
                a.bessel = bessel(b, i);
                a.s_upar_tab = upar(b, i);
                a.s_t7_tab = t7(b, i);
                a.par_class = par_class(b, i);
                a.packed_maps = maps(b, i);
                a.wvp = wvp(b, i);
                a.drift_x = drift_x(b, i);
                a.drift_y = drift_y(b, i);
                a.drive_a = drive_a(b, i);
                a.drive_b = drive_b(b, i);
                a.hyper = hyper(b, i);
                a.kx_vals = kx(b, i);
                a.ky_vals = ky(b, i);
                a.coll = coll(b, i);
                if (vp) a.vp_halo = vp_halo(b, i);
                if (mu) a.mu_halo = mu_halo(b, i);
                a.out = out(b, i);
                if constexpr (RK) {
                    a.rk = {coef(b, i), prev(b, i), acc(b, i), has_bracket ? bracket(b, i) : nullptr,
                            has_collision_rhs ? collision_rhs(b, i) : nullptr,
                            has_stage ? stage(b, i) : nullptr};
                }
                return a;
            };
            using Recipe = Electrostatic<ds, Coll, RK, Sharded, Schedule::chunk,
                                         std::is_same_v<typename Schedule::bounds, TallBounds>>;
            static_assert(std::is_same_v<Schedule, typename Recipe::Schedule>);
            return prepare_recipe(submit, launch, Recipe{}, bind, layout.batch);
        });
    };
    return launch_status(specialize(select, colliding, vp || mu));
}
} // namespace

extern "C" int gyaradax_sweep_rows() { return electrostatic::max_rows; }

XLA_FFI_DEFINE_HANDLER_SYMBOL(linear_rhs_es_ffi_initialize, (initialize<sweep<Fp64, false>>), bind_initialize());
XLA_FFI_DEFINE_HANDLER_SYMBOL(linear_rhs_ds_ffi_initialize, (initialize<sweep<DoubleSingle, false>>), bind_initialize());
XLA_FFI_DEFINE_HANDLER_SYMBOL(linear_rhs_es_rk_ffi_initialize, (initialize<sweep<Fp64, true>>), bind_initialize());
XLA_FFI_DEFINE_HANDLER_SYMBOL(linear_rhs_ds_rk_ffi_initialize, (initialize<sweep<DoubleSingle, true>>), bind_initialize());
