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
    auto df_halo = layout.input<double2>();
    auto fm_halo = layout.input<double>(), g2f_halo = layout.input<double>();
    auto out = layout.output();
    if (!layout.complete()) return ffi::Error::InvalidArgument("invalid linear RHS arguments");

    auto large = [&](auto port) { return layout.size(port) > UINT_MAX; };
    const bool wide = large(df) || large(maps) || large(t7) || large(df_halo);
    auto select = [&]<class Bounds>(ModeTile modes) {
        auto bind = [=](Buffers b, int64_t i) {
            return LinearRhsArgs{
                df(b, i), phi(b, i), bessel(b, i), upar(b, i), t7(b, i), par_class(b, i), maps(b, i),
                utrap(b, i), abs_vp(b, i), drift_x(b, i), drift_y(b, i), dmaxwel(b, i), fmaxwl(b, i),
                hyper(b, i), kx(b, i), ky(b, i), signz0(b, i), tmp0(b, i), apar(b, i), chi_vfac(b, i),
                g2f_vfac(b, i), bpar(b, i), bpar_chi(b, i), disp(b, i), m0(b, i), m1(b, i), e0(b, i),
                e1(b, i), out(b, i), nsp, nv, nmu, ns, nkx, nky, n_class, modes, d1, d4,
                dvp, disp_vp, drive_scale, halo ? df_halo(b, i) : nullptr,
                halo ? fm_halo(b, i) : nullptr, halo ? g2f_halo(b, i) : nullptr};
        };
        return specialize([&]<bool A, bool B, bool Conservative, bool Halo, bool Tiled>() {
            using Recipe = Parallel<A, B, Conservative, Halo, std::is_same_v<Bounds, WideColumns>, Tiled>;
            using Storage = typename Recipe::Storage;
            const int blocks = nsp * nv * nmu * nkx * modes.count, threads = ns * modes.width;
            Launch launch{dim3(blocks), dim3(threads), Storage::bytes(threads),
                          Storage::bytes(Bounds::threads), Storage::reciprocals * sizeof(double)};
            return prepare_recipe(submit, launch, Recipe{}, bind, layout.batch);
        }, has_apar, has_bpar, has_dpc, halo, modes.count > 1);
    };
    return launch_status(ParallelFamily::plan(ns, nky, wide, select));
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(linear_rhs_fused_ffi_initialize, initialize<parallel_rhs>, bind_initialize());
