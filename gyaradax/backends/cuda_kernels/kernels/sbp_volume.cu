#include "sbp.cuh"
#include "sbp/volume.cuh"

namespace {
using namespace sbp;
using namespace stencil;


// positional inputs to the sbp_volume_ffi call in _sbp.py
enum Operand {
    G, PSI, FIELD, ADJOINT, PROJECTED, APAR, FACE, COLL, PREV, ACC, EXTRA,
    BESSEL, VFAC, AMPERE_V, AMPERE_GYRO, COEFF, TAPS, STREAM, ENVELOPE, SPEED, TRACE, WEIGHT,
    KX, KY, HYPER, SCALARS, LINKS, ACTIVE, CORRECTION_ROW, PEER, BASIS, ORIGIN, SLOTS,
    UP_BASIS, UP_LEFT, UP_NEXT, OPERAND_COUNT
};

ffi::Error launch(cudaStream_t stream, double plane_scale, int32_t mixed_arg,
                  int32_t layout_arg, ffi::RemainingArgs args,
                  ffi::Result<Complex> out, ffi::Result<Complex> stage, ffi::Result<Complex> q,
                  ffi::Result<Complex> t, ffi::Result<Complex> speed_q,
                  ffi::Result<Complex> current) {
    if (args.size() != OPERAND_COUNT)
        return ffi::Error::InvalidArgument("invalid SBP volume arguments");
    auto g = args.get<Complex>(G);
    auto trace = args.get<Real>(TRACE);
    if (!g || !trace || g->dimensions().size() != 6)
        return ffi::Error::InvalidArgument("invalid SBP volume dimensions");
    auto shape = g->dimensions();
    int na = shape[0], nv = shape[1], nm = shape[2], ns = shape[3], nx = shape[4], ny = shape[5];
    int width = trace->element_count();
    size_t nk = size_t(nx) * ny, cells = size_t(na) * nm * ns;
    size_t count = cells * nv, n = count * nk, reduced = cells * nk;
    if ((width != 3 && width != 4) || ns < min_cells || nv < 1 ||
        nk == 0 || na * nm < 1 || na * nm > 65535 || reduced > INT_MAX || count > INT_MAX / 16)
        return ffi::Error::InvalidArgument("unsupported SBP volume extent");

    auto basis = args.get<Real>(BASIS);
    if (!basis || basis->dimensions().size() != 4 || basis->dimensions()[0] > 2 * nk ||
        basis->dimensions()[1] != na || basis->dimensions()[2] != nm || basis->dimensions()[3] > nm)
        return ffi::Error::InvalidArgument("invalid SBP face basis");
    auto apar = args.get<Complex>(APAR);
    if (!apar) return ffi::Error::InvalidArgument("invalid SBP apar");
    auto up_basis = args.get<Real>(UP_BASIS);
    if (!up_basis)
        return ffi::Error::InvalidArgument("missing SBP upwind basis");
    int upwind_rank = 0;
    if (up_basis->element_count()) {
        auto dims = up_basis->dimensions();
        if (dims.size() != 6 || (dims[2] != 1 && dims[2] != 2) || count > INT_MAX / 20)
            return ffi::Error::InvalidArgument("invalid SBP upwind basis");
        upwind_rank = dims[2];
    }
    auto prev_arg = args.get<Complex>(PREV);
    auto acc_arg = args.get<Complex>(ACC);
    if (!prev_arg || !acc_arg) return ffi::Error::InvalidArgument("invalid SBP RK buffers");
    bool is_rk = acc_arg->element_count() || prev_arg->element_count();
    if (!is_rk && plane_scale)
        return ffi::Error::InvalidArgument("plane spectrum requires an SBP RK stage");
    if (layout_arg < 0 || layout_arg > int32_t(TileLayout::wide))
        return ffi::Error::InvalidArgument("invalid SBP volume layout");
    auto tile_layout = TileLayout(layout_arg);
    auto run = [&]<VolumeNumerics N, VolumeWork Work>() -> ffi::Error {
        constexpr bool rk = Work == VolumeWork::rk;
        Volume<N, Work> p{};
        p.reduced = reduced;
        p.na = na;
        p.nf = basis->dimensions()[0];
        p.face_rank = basis->dimensions()[3];
        p.nv = nv;
        p.nm = nm;
        p.ns = ns;
        p.nk = nk;
        p.count = count;
        bool valid = true;
        auto read = [&](auto &ptr, auto buffer, size_t size, bool optional = false) {
            if (!buffer ||
                (buffer->element_count() != size && !(optional && !buffer->element_count()))) {
                valid = false;
            } else if (buffer->element_count()) {
                using Ptr = std::remove_reference_t<decltype(ptr)>;
                ptr = reinterpret_cast<Ptr>(buffer->untyped_data());
            }
        };
        auto z = [&](Operand slot, auto &ptr, size_t size, bool optional = false) {
            read(ptr, args.get<Complex>(slot), size, optional);
        };
        auto real = [&](Operand slot, auto &ptr, size_t size, bool optional = false) {
            read(ptr, args.get<Real>(slot), size, optional);
        };
        const Z *unused_z{};
        const double *unused_real{};
        read(p.g, g, n);
        z(PSI, p.psi, reduced);
        z(FIELD, p.field, 2 * reduced);
        z(ADJOINT, p.adjoint, reduced);
        if constexpr (N.upwind())
            z(PROJECTED, unused_z, 0);
        else
            z(PROJECTED, p.cur.value.projected, reduced);
        if constexpr (N.has_apar) read(p.apar.value, apar, ns * nk);
        z(FACE, p.face, size_t(na) * nv * p.face_rank * p.nf);
        z(COLL, p.coll, n, true);
        if constexpr (rk) {
            read(p.prev.value, prev_arg, n, true);
            read(p.acc.value, acc_arg, n, true);
            p.plane_scale.value = plane_scale;
            if (plane_scale)
                read(p.spectrum.value, args.get<ffi::Buffer<ffi::DataType::C64>>(EXTRA), n);
            else
                z(EXTRA, p.extra.value, n, true);
        } else {
            z(EXTRA, unused_z, 0);
        }
        if constexpr (N.has_apar) {
            real(BESSEL, p.bessel.value, reduced);
            real(VFAC, p.vfac.value, size_t(na) * nv);
            p.mixed.value = mixed_arg != 0;
        } else {
            real(BESSEL, unused_real, 0);
            real(VFAC, unused_real, 0);
        }
        if constexpr (N.has_apar && rk) {
            real(AMPERE_V, p.ampere_v.value, size_t(na) * nv);
            real(AMPERE_GYRO, p.ampere_gyro.value, reduced);
        } else {
            real(AMPERE_V, unused_real, 0);
            real(AMPERE_GYRO, unused_real, 0);
        }
        real(COEFF, p.coeff, 6 * count);
        real(TAPS, p.taps, Velocity5::size * count);
        real(STREAM, p.stream, 2 * N.stream_width() * count);
        real(ENVELOPE, p.envelope, na * nv);
        if constexpr (N.upwind())
            real(SPEED, unused_real, 0);
        else
            real(SPEED, p.cur.value.speed, nv, true);
        read(p.trace, trace, width);
        if constexpr (rk)
            real(WEIGHT, p.weight.value, nv);
        else
            real(WEIGHT, unused_real, 0);
        real(KX, p.kx, nk);
        real(KY, p.ky, nk);
        real(HYPER, p.hyper, nk);
        real(SCALARS, p.scalars, 3);
        read(p.links, args.get<Index>(LINKS), 2 * nk);
        read(p.active, args.get<Index>(ACTIVE), nk);
        read(p.correction_row, args.get<Index>(CORRECTION_ROW), ns);
        real(PEER, p.peer, count * width);
        read(p.basis, basis, size_t(p.nf) * na * nm * p.face_rank);
        z(ORIGIN, p.origin, count, true);
        read(p.slots, args.get<Index>(SLOTS), 2 * nk);
        if constexpr (N.upwind()) {
            size_t corrections = size_t(na) * nv * upwind_rank * ns * nk;
            read(p.up.value.basis, up_basis, upwind_rank * reduced);
            z(UP_LEFT, p.up.value.left, corrections);
            z(UP_NEXT, p.up.value.next, corrections);
        } else {
            z(UP_LEFT, unused_z, 0);
            z(UP_NEXT, unused_z, 0);
        }
        auto output = [&](ffi::Result<Complex> result, size_t size) -> Z * {
            if (result->element_count() != size) valid = false;
            return size ? reinterpret_cast<Z *>(result->untyped_data()) : nullptr;
        };
        if constexpr (rk) {
            // the first stage defers its accumulator
            bool defer = p.prev.value && !p.acc.value && !out->element_count();
            p.out = output(out, defer ? 0 : n);
            p.stage.value = output(stage, p.prev.value ? n : 0);
            p.q.value = output(q, reduced);
            p.t.value = output(t, reduced);
            if constexpr (!N.upwind())
                p.cur.value.speed_q = output(speed_q, p.cur.value.speed ? reduced : 0);
            else
                output(speed_q, 0);
            if constexpr (N.has_apar)
                p.current.value = output(current, reduced);
            else
                output(current, 0);
        } else {
            p.out = output(out, n);
            output(stage, 0);
            output(q, 0);
            output(t, 0);
            output(speed_q, 0);
            output(current, 0);
        }
        if (!valid) return ffi::Error::InvalidArgument("inconsistent SBP volume buffers");

        using Family = VolumeFamily<N>;
        static_assert(Family::Compact::tile_type::min_extent <= min_cells);
        int device, sm_bytes, block_limit, reserved;
        auto status = cudaGetDevice(&device);
        if (status != cudaSuccess) return launch_status(status);
        status = cudaDeviceGetAttribute(&sm_bytes, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device);
        if (status != cudaSuccess) return launch_status(status);
        status = cudaDeviceGetAttribute(&block_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        if (status != cudaSuccess) return launch_status(status);
        status = cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, device);
        if (status != cudaSuccess) return launch_status(status);
        SharedMemory shared{size_t(sm_bytes), size_t(block_limit), size_t(reserved)};
        auto submit = [&]<class Schedule>(Plan<Schedule> plan) -> ffi::Error {
            if (!plan) return ffi::Error::InvalidArgument("unsupported SBP strip count");
            dim3 grid = Schedule::tile_type::grid(na, nm, nk, plan.strips());
            size_t bytes = Schedule::bytes(plan, p.moment_count());
            auto kernel = sbp_volume<N, Work, Schedule>;
            auto error = configure_shared(kernel, bytes, block_limit);
            if (error != cudaSuccess) return launch_status(error);
            kernel<<<grid, plan.threads(), bytes, stream>>>(p);
            return launch_status(cudaGetLastError());
        };
        return std::visit(submit, Family::Plans::select(ns, p.moment_count(), shared, tile_layout));
    };
    auto launch_rk = [&]<int Closure, int Rank, bool HasApar>() {
        constexpr VolumeNumerics N{Closure, Rank, HasApar};
        if (is_rk) return run.template operator()<N, VolumeWork::rk>();
        return run.template operator()<N, VolumeWork::rhs>();
    };
    auto launch_rank = [&]<int Closure, int Rank>() {
        if (apar->element_count()) return launch_rk.template operator()<Closure, Rank, true>();
        return launch_rk.template operator()<Closure, Rank, false>();
    };
    auto dispatch = [&]<int Closure>() {
        if (upwind_rank == 2) return launch_rank.template operator()<Closure, 2>();
        if (upwind_rank == 1) return launch_rank.template operator()<Closure, 1>();
        return launch_rank.template operator()<Closure, 0>();
    };
    return width == 4 ? dispatch.template operator()<4>() : dispatch.template operator()<3>();
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(sbp_volume_ffi, launch,
                              bind_stream()
                                  .Attr<double>("plane_scale")
                                  .Attr<int32_t>("mixed")
                                  .Attr<int32_t>("layout")
                                  .RemainingArgs()
                                  .Ret<Complex>()
                                  .Ret<Complex>()
                                  .Ret<Complex>()
                                  .Ret<Complex>()
                                  .Ret<Complex>()
                                  .Ret<Complex>());
