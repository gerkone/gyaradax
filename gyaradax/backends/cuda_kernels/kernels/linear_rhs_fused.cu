#include "layout.cuh"
#include "recipe.cuh"
#include "native/parallel.cuh"

namespace {
using namespace stencil;
using namespace native;

ffi::Error parallel_rhs(Submit& submit, ffi::RemainingArgs args, ffi::RemainingRets rets, ffi::Dictionary attrs) {
    Layout layout{args, rets, attrs};
    const int nsp = layout.integer(attr::nsp), nv = layout.integer(attr::nv), nmu = layout.integer(attr::nmu),
              ns = layout.integer(attr::ns), nkx = layout.integer(attr::nkx), nky = layout.integer(attr::nky),
              n_class = layout.integer(attr::n_class);
    const bool has_apar = layout.integer(attr::has_apar), has_bpar = layout.integer(attr::has_bpar),
               has_dpc = layout.integer(attr::has_dpc), halo = layout.integer(attr::has_halo);
    const register_window<double, Velocity5> d1{layout.real(attr::c_d1_0), layout.real(attr::c_d1_1), 0.0,
                                                layout.real(attr::c_d1_3), layout.real(attr::c_d1_4)};
    const register_window<double, Velocity5> d4{layout.real(attr::c_d4_0), layout.real(attr::c_d4_1), layout.real(attr::c_d4_2),
                                                layout.real(attr::c_d4_3), layout.real(attr::c_d4_4)};
    const double dvp = layout.real(attr::dvp), disp_vp = layout.real(attr::disp_vp), drive_scale = layout.real(attr::drive_scale);
    if (ns < 1 || ns > ParallelFamily::max_rows || nky < 1 ||
        nsp < 1 || nv < 1 || nmu < 1 || nkx < 1)
        return ffi::Error::InvalidArgument("invalid linear RHS dimensions");
    layout.set_batch(nsp, nv, nmu, ns, nkx, nky);
    auto df = layout.input<double2>(), phi = layout.input<double2>();
    auto bessel = layout.input<double>(), upar = layout.input<double>(), t7 = layout.input<double>();
    auto par_class = layout.input<int>();
    auto maps = layout.input<int2>();
    auto utrap = layout.input<double>(), abs_vp = layout.input<double>();
    auto drift_x = layout.input<double>(), drift_y = layout.input<double>();
    auto dmaxwel = layout.input<double>(), fmaxwl = layout.input<double>(), hyper = layout.input<double>();
    auto kx = layout.input<double>(), ky = layout.input<double>(), signz0 = layout.input<double>(), tmp0 = layout.input<double>();
    auto apar = layout.input<double2>();
    auto chi_vfac = layout.input<double>(), g2f_vfac = layout.input<double>();
    auto bpar = layout.input<double2>();
    auto bpar_chi = layout.input<double>(), disp = layout.input<double>();
    auto m0 = layout.input<double2>(), m1 = layout.input<double2>();
    auto e0 = layout.input<double>(), e1 = layout.input<double>();
    Port<const double2> df_halo{};
    Port<const double> fm_halo{}, g2f_halo{};
    auto out = layout.output();
    const bool rk = rets.size() == 2;
    Port<const double> coll{}, coef{};
    Port<const double2> prev{}, acc{}, extra{};
    Port<const float2> plane{};
    Port<double2> stage{};
    bool collisions = false, write_stage = false, has_extra = false;
    double scale = 0;
    if (rk) {
        if (halo) return ffi::Error::InvalidArgument("native RK requires local velocities");
        coll = layout.input<double>();
        coef = layout.input<double>();
        prev = layout.input<double2>();
        acc = layout.input<double2>();
        extra = layout.input<double2>();
        plane = layout.input<float2>();
        stage = layout.output();
        collisions = layout.integer(attr::has_coll);
        write_stage = layout.integer(attr::has_stage);
        has_extra = layout.integer(attr::has_extra);
        scale = layout.real(attr::plane_scale);
    } else {
        df_halo = layout.input<double2>();
        fm_halo = layout.input<double>();
        g2f_halo = layout.input<double>();
    }
    if (!layout.complete()) return ffi::Error::InvalidArgument("invalid linear RHS arguments");

    if (rk) {
        const size_t points = size_t(nsp) * nv * nmu * ns * nkx * nky;
        auto fits = [&](auto port, size_t count) {
            return layout.size(port) == count * (port.stride ? layout.batch : 1);
        };
        if (!fits(acc, points) || !fits(coef, 2) ||
            (write_stage && (!fits(prev, points) || !fits(stage, points))) ||
            (has_extra && !fits(extra, points)) || (scale && !fits(plane, points)) ||
            (collisions && !fits(coll, size_t(nsp) * collision_width * nv * nmu * ns)))
            return ffi::Error::InvalidArgument("inconsistent native RK buffers");
    }

    auto large = [&](auto port) { return layout.size(port) > UINT_MAX; };
    const bool wide = large(df) || large(maps) || large(t7) ||
                      (halo && large(df_halo)) || (collisions && large(coll));
    auto select = [&]<bool RK, class Bounds>(ModeTile modes) {
        auto bind = [=](Buffers b, int64_t i) {
            LinearRhsArgs a{
                df(b, i), phi(b, i), bessel(b, i), upar(b, i), t7(b, i), par_class(b, i), maps(b, i),
                utrap(b, i), abs_vp(b, i), drift_x(b, i), drift_y(b, i), dmaxwel(b, i), fmaxwl(b, i),
                hyper(b, i), kx(b, i), ky(b, i), signz0(b, i), tmp0(b, i), apar(b, i), chi_vfac(b, i),
                g2f_vfac(b, i), bpar(b, i), bpar_chi(b, i), disp(b, i), m0(b, i), m1(b, i), e0(b, i),
                e1(b, i), out(b, i), nsp, nv, nmu, ns, nkx, nky, n_class, modes, d1, d4,
                dvp, disp_vp, drive_scale, halo ? df_halo(b, i) : nullptr,
                halo ? fm_halo(b, i) : nullptr, halo ? g2f_halo(b, i) : nullptr, {}};
            if constexpr (RK) {
                a.rk = {collisions ? coll(b, i) : nullptr, coef(b, i), prev(b, i), acc(b, i),
                        {has_extra ? extra(b, i) : nullptr, scale ? plane(b, i) : nullptr, scale},
                        write_stage ? stage(b, i) : nullptr};
            }
            return a;
        };
        auto generate = [&]<bool A, bool B, bool Conservative, bool Tiled, bool Halo, bool Coll>() {
            using Recipe = Parallel<A, B, Conservative, Halo, std::is_same_v<Bounds, WideColumns>, Tiled, RK, Coll>;
            static_assert(std::is_same_v<Bounds, typename Recipe::Bounds>);
            using Storage = typename Recipe::Storage;
            const int blocks = nsp * nv * nmu * nkx * modes.count, threads = ns * modes.width;
            Launch launch{dim3(blocks), dim3(threads), Storage::bytes(threads),
                          Storage::bytes(Bounds::threads), Storage::reciprocals * sizeof(double)};
            return prepare_recipe(submit, launch, Recipe{}, bind, layout.batch);
        };
        return specialize([&]<bool A, bool B, bool D, bool T, bool Auxiliary>() {
            if constexpr (RK)
                return generate.template operator()<A, B, D, T, false, Auxiliary>();
            else
                return generate.template operator()<A, B, D, T, Auxiliary, false>();
        }, has_apar, has_bpar, has_dpc, modes.count > 1, RK ? collisions : halo);
    };
    return launch_status(specialize([&]<bool RK>() {
        using Short = std::conditional_t<RK, StageColumns, CompactColumns>;
        return ParallelFamily::plan<Short>(ns, nky, wide, [&]<class Bounds>(ModeTile modes) {
            return select.template operator()<RK, Bounds>(modes);
        });
    }, rk));
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(linear_rhs_fused_ffi_initialize, initialize<parallel_rhs>, bind_initialize());
