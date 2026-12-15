#include <type_traits>

#include "native/linear_rhs_es.cuh"
#include "radius_batch.cuh"
#include "stencil_ffi.cuh"

namespace {
using namespace electrostatic;
using namespace stencil;
using Spectrum = ffi::Buffer<ffi::DataType::C64>;
using Output = ffi::Result<Complex>;

template <class Math, Collisions Coll, class Schedule>
cudaError_t launch(const Args<typename Math::Scalar>& a, int nsp, cudaStream_t stream) {
    const int nt = SweepGrid::threads(a.grid.ns, a.grid.ky_tile);
    const int blocks = Schedule::blocks(a.grid, nsp);
    const size_t smem = Scratch<typename Math::Value>::bytes(nt);
    auto kernel = a.extra.plane
        ? linear_rhs_es_kernel<Work<Math, Coll, Plane::prefetched>, Schedule>
        : linear_rhs_es_kernel<Work<Math, Coll, Plane::absent>, Schedule>;
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
    if (e != cudaSuccess) return e;
    kernel<<<blocks, nt, smem, stream>>>(a);
    return cudaGetLastError();
}

template <class Math, Collisions Coll, Boundary Edges>
cudaError_t launch_chunk(const Args<typename Math::Scalar>& a, int nsp, cudaStream_t stream) {
    if (a.grid.nv % 32 == 0) return launch<Math, Coll, Sweep<32, Edges>>(a, nsp, stream);
    if (a.grid.nv % 16 == 0) return launch<Math, Coll, Sweep<16, Edges>>(a, nsp, stream);
    return launch<Math, Coll, Sweep<8, Edges>>(a, nsp, stream);
}

template <class Math>
struct Handler {
    using Scalar = typename Math::Scalar;
    using Table = std::conditional_t<std::is_same_v<Scalar, double>, Real, ffi::Buffer<ffi::DataType::F32>>;

    struct Inputs {
        Complex df, phi;
        Table bessel, upar, t7;
        Index par_class, maps;
        Table wvp, drift_x, drift_y, drive_a, drive_b, hyper, kx, ky, coll;
        Complex vp_halo, mu_halo;
        int has_coll, has_vp, has_mu;
    };

    template <class SetOutput>
    static ffi::Error run(cudaStream_t stream, Grid g, const Inputs& in, Complex out, SetOutput set_output) {
        if (g.ns <= 0 || g.nky <= 0 || g.ns > SweepGrid::max_threads)
            return ffi::Error::InvalidArgument("electrostatic RHS needs 0 < ns <= 576 and nky > 0");
        if (g.points() >= (1LL << 31))
            return ffi::Error::InvalidArgument("electrostatic RHS grid too large for 32-bit indices");

        const SweepGrid grid = SweepGrid::tile(g);
        const int64_t n = batch_count(out, g.points());
        for (int64_t i = 0; i < n; ++i) {
            auto table = [&](Table b) { return batch_at<const Scalar>(b, n, i); };
            Args<Scalar> a{};
            a.grid = grid;
            a.df = batch_at<const double2>(in.df, n, i);
            a.phi = batch_at<const double2>(in.phi, n, i);
            a.bessel = table(in.bessel);
            a.s_upar_tab = table(in.upar);
            a.s_t7_tab = table(in.t7);
            a.par_class = batch_at<const int>(in.par_class, n, i);
            a.packed_maps = batch_at<const int2>(in.maps, n, i);
            a.wvp = table(in.wvp);
            a.drift_x = table(in.drift_x);
            a.drift_y = table(in.drift_y);
            a.drive_a = table(in.drive_a);
            a.drive_b = table(in.drive_b);
            a.hyper = table(in.hyper);
            a.kx_vals = table(in.kx);
            a.ky_vals = table(in.ky);
            a.coll = table(in.coll);
            a.vp_halo = in.has_vp ? batch_at<const double2>(in.vp_halo, n, i) : nullptr;
            a.mu_halo = in.has_mu ? batch_at<const double2>(in.mu_halo, n, i) : nullptr;
            set_output(a, n, i);

            const bool halo = a.vp_halo || a.mu_halo;
            cudaError_t err;
            if (in.has_coll)
                err = halo ? launch_chunk<Math, Collisions::fused, Boundary::sharded>(a, g.nsp, stream)
                           : launch_chunk<Math, Collisions::fused, Boundary::zero>(a, g.nsp, stream);
            else
                err = halo ? launch_chunk<Math, Collisions::separate, Boundary::sharded>(a, g.nsp, stream)
                           : launch_chunk<Math, Collisions::separate, Boundary::zero>(a, g.nsp, stream);
            if (err != cudaSuccess) return launch_status(err);
        }
        return ffi::Error::Success();
    }

    static ffi::Error rhs(
        cudaStream_t stream, Complex df, Complex phi, Table bessel, Table upar, Table t7,
        Index par_class, Index maps, Table wvp, Table drift_x, Table drift_y,
        Table drive_a, Table drive_b, Table hyper, Table kx, Table ky, Table coll,
        Complex vp_halo, Complex mu_halo, Output out,
        I32<attr::nsp> nsp, I32<attr::nv> nv, I32<attr::nmu> nmu, I32<attr::ns> ns, I32<attr::nkx> nkx,
        I32<attr::nky> nky, I32<attr::n_class> n_class,
        I32<attr::has_coll> has_coll, I32<attr::has_vp_halo> has_vp, I32<attr::has_mu_halo> has_mu) {
        return run(stream, {*nsp, *nv, *nmu, *ns, *nkx, *nky, *n_class},
                   {df, phi, bessel, upar, t7, par_class, maps, wvp, drift_x, drift_y, drive_a,
                    drive_b, hyper, kx, ky, coll, vp_halo, mu_halo, *has_coll, *has_vp, *has_mu},
                   *out, [&](Args<Scalar>& a, int64_t n, int64_t i) {
                       a.rhs_out = batch_at<double2>(*out, n, i);
                   });
    }

    static ffi::Error rk(
        cudaStream_t stream, Complex df, Complex phi, Table bessel, Table upar, Table t7,
        Index par_class, Index maps, Table wvp, Table drift_x, Table drift_y,
        Table drive_a, Table drive_b, Table hyper, Table kx, Table ky, Table coll,
        Complex prev, Complex acc, Complex extra, Spectrum plane, Real coef,
        Complex vp_halo, Complex mu_halo, Output out, Output stage,
        I32<attr::nsp> nsp, I32<attr::nv> nv, I32<attr::nmu> nmu, I32<attr::ns> ns, I32<attr::nkx> nkx,
        I32<attr::nky> nky, I32<attr::n_class> n_class,
        I32<attr::has_coll> has_coll, I32<attr::has_extra> has_extra,
        F64<attr::plane_scale> plane_scale, I32<attr::has_stage> has_stage,
        I32<attr::has_vp_halo> has_vp, I32<attr::has_mu_halo> has_mu) {
        return run(stream, {*nsp, *nv, *nmu, *ns, *nkx, *nky, *n_class},
                   {df, phi, bessel, upar, t7, par_class, maps, wvp, drift_x, drift_y, drive_a,
                    drive_b, hyper, kx, ky, coll, vp_halo, mu_halo, *has_coll, *has_vp, *has_mu},
                   *out, [&](Args<Scalar>& a, int64_t n, int64_t i) {
                       a.prev = batch_at<const double2>(prev, n, i);
                       a.acc_in = batch_at<const double2>(acc, n, i);
                       a.extra = {*has_extra ? batch_at<const double2>(extra, n, i) : nullptr,
                                  *plane_scale ? batch_at<const float2>(plane, n, i) : nullptr, *plane_scale};
                       a.coef = batch_at<const double>(coef, n, i);
                       a.acc_out = batch_at<double2>(*out, n, i);
                       a.stage_out = *has_stage ? batch_at<double2>(*stage, n, i) : nullptr;
                   });
    }
};

using Es = Handler<Fp64>;
using Ds = Handler<DoubleSingle>;
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(linear_rhs_es_ffi, Es::rhs);
XLA_FFI_DEFINE_HANDLER_SYMBOL(linear_rhs_ds_ffi, Ds::rhs);
XLA_FFI_DEFINE_HANDLER_SYMBOL(linear_rhs_es_rk_ffi, Es::rk);
XLA_FFI_DEFINE_HANDLER_SYMBOL(linear_rhs_ds_rk_ffi, Ds::rk);
