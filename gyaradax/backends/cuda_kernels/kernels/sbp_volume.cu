#include "layout.cuh"
#include "recipe.cuh"
#include "sbp/volume.cuh"

namespace {
using namespace sbp;
using namespace stencil;


ffi::Error volume(Submit& submit, ffi::RemainingArgs args, ffi::RemainingRets rets, ffi::Dictionary attrs) {
    Layout layout{args, rets, attrs};
    const double plane_scale = layout.real(attr::plane_scale);
    const bool mixed = layout.integer(attr::mixed);
    const int32_t layout_arg = layout.integer(attr::layout);
    const bool fused = layout.integer(attr::has_coll);
    auto g = layout.input<Z>(), psi = layout.input<Z>(), field = layout.input<Z>(), adjoint = layout.input<Z>();
    auto projected = layout.input<Z>(), apar = layout.input<Z>(), face = layout.input<Z>();
    Port<const Z> coll{};
    Port<const double> weights{};
    if (fused) weights = layout.input<double>();
    else coll = layout.input<Z>();
    auto prev = layout.input<Z>(), acc = layout.input<Z>();
    Port<const float2> spectrum{};
    Port<const Z> extra{};
    if (plane_scale) spectrum = layout.input<float2>();
    else extra = layout.input<Z>();
    auto bessel = layout.input<double>(), vfac = layout.input<double>();
    auto ampere_v = layout.input<double>(), ampere_gyro = layout.input<double>();
    auto coeff = layout.input<double>(), taps = layout.input<double>(), spatial = layout.input<double>();
    auto envelope = layout.input<double>(), speed = layout.input<double>(), trace = layout.input<double>();
    auto weight = layout.input<double>(), kx = layout.input<double>(), ky = layout.input<double>();
    auto hyper = layout.input<double>(), scalars = layout.input<double>();
    auto links = layout.input<int>(), active = layout.input<int>(), correction_rows = layout.input<int>();
    auto peer = layout.input<double>(), basis = layout.input<double>();
    auto origin = layout.input<Z>();
    auto slots = layout.input<int>();
    auto up_basis = layout.input<double>();
    auto up_left = layout.input<Z>(), up_next = layout.input<Z>();
    auto out = layout.output(), stage = layout.output(), q = layout.output(), t = layout.output();
    auto speed_q = layout.output(), current = layout.output();
    if (!layout.complete()) return ffi::Error::InvalidArgument("invalid SBP volume arguments");
    auto shape = layout.shape(g);
    if (shape.size() != 6) return ffi::Error::InvalidArgument("invalid SBP volume dimensions");
    int na = shape[0], nv = shape[1], nm = shape[2], ns = shape[3], nx = shape[4], ny = shape[5];
    int width = layout.size(trace);
    size_t nk = size_t(nx) * ny, cells = size_t(na) * nm * ns;
    size_t count = cells * nv, n = count * nk, reduced = cells * nk;
    if ((width != 3 && width != 4) || ns < min_cells || nv < 1 ||
        nk == 0 || na * nm < 1 || na * nm > SmResources::max_grid_yz || reduced > INT_MAX || count > INT_MAX / 16)
        return ffi::Error::InvalidArgument("unsupported SBP volume extent");

    auto basis_shape = layout.shape(basis);
    if (basis_shape.size() != 4 || basis_shape[0] > 2 * nk ||
        basis_shape[1] != na || basis_shape[2] != nm || basis_shape[3] > nm)
        return ffi::Error::InvalidArgument("invalid SBP face basis");
    int upwind_rank = 0;
    if (layout.size(up_basis)) {
        auto dims = layout.shape(up_basis);
        if (dims.size() != 6 || (dims[2] != 1 && dims[2] != 2) || count > INT_MAX / 20)
            return ffi::Error::InvalidArgument("invalid SBP upwind basis");
        upwind_rank = dims[2];
    }
    const bool has_prev = layout.size(prev), has_acc = layout.size(acc);
    const bool is_rk = has_acc || has_prev;
    if (!is_rk && plane_scale)
        return ffi::Error::InvalidArgument("plane spectrum requires an SBP RK stage");
    if (layout_arg < 0 || layout_arg > int32_t(TileLayout::wide))
        return ffi::Error::InvalidArgument("invalid SBP volume layout");
    auto tile_layout = TileLayout(layout_arg);
    auto run = [&]<VolumeTerms N>() -> ffi::Error {
        constexpr bool rk = N.rk;
        Volume<N> p{};
        p.reduced = reduced;
        p.na = na;
        p.nf = basis_shape[0];
        p.face_rank = basis_shape[3];
        p.nv = nv;
        p.nm = nm;
        p.ns = ns;
        p.nk = nk;
        p.count = count;
        const int nf = p.nf, face_rank = p.face_rank;
        bool valid = true;
        auto check = [&](auto port, size_t size, bool optional = false) {
            size_t actual = layout.size(port);
            if (actual != size && !(optional && !actual)) valid = false;
            return actual != 0;
        };
        check(psi, reduced);
        check(field, 2 * reduced);
        check(adjoint, reduced);
        check(projected, N.upwind() ? 0 : reduced);
        check(apar, N.has_apar ? ns * nk : 0);
        check(face, size_t(na) * nv * face_rank * nf);
        bool has_coll = false;
        if constexpr (N.collisions) check(weights, collision_width * count);
        else has_coll = check(coll, n, true);
        check(prev, n, true);
        check(acc, n, true);
        if (plane_scale) check(spectrum, n);
        const bool has_extra = !plane_scale && check(extra, rk ? n : 0, rk);
        check(bessel, N.has_apar ? reduced : 0);
        check(vfac, N.has_apar ? size_t(na) * nv : 0);
        check(ampere_v, N.has_apar && rk ? size_t(na) * nv : 0);
        check(ampere_gyro, N.has_apar && rk ? reduced : 0);
        check(coeff, 6 * count);
        check(taps, Velocity5::size * count);
        check(spatial, 2 * N.stream_width() * count);
        check(envelope, na * nv);
        const bool has_speed = check(speed, N.upwind() ? 0 : nv, !N.upwind());
        check(weight, rk ? nv : 0);
        check(kx, nk);
        check(ky, nk);
        check(hyper, nk);
        check(scalars, 3);
        check(links, 2 * nk);
        check(active, nk);
        check(correction_rows, ns);
        check(peer, count * width);
        const bool has_origin = check(origin, count, true);
        check(slots, 2 * nk);
        size_t corrections = size_t(na) * nv * upwind_rank * ns * nk;
        check(up_basis, upwind_rank * reduced);
        check(up_left, corrections);
        check(up_next, corrections);
        const bool defer = has_prev && !has_acc && !layout.size(out);
        check(out, defer ? 0 : n);
        check(stage, has_prev ? n : 0);
        int moments = check(q, rk ? reduced : 0);
        moments += check(t, rk ? reduced : 0);
        moments += check(speed_q, rk && has_speed ? reduced : 0);
        moments += check(current, rk && N.has_apar ? reduced : 0);
        if (!valid) return ffi::Error::InvalidArgument("inconsistent SBP volume buffers");

        if constexpr (N.has_apar) p.mixed.value = mixed;
        if constexpr (rk) p.plane_scale.value = plane_scale;
        auto bind = [=](Buffers b) {
            auto v = p;
            v.g = g(b);
            v.psi = psi(b);
            v.field = field(b);
            v.adjoint = adjoint(b);
            v.face = face(b);
            if constexpr (N.collisions) v.coll = weights(b);
            else if (has_coll) v.coll = coll(b);
            if (has_origin) v.origin = origin(b);
            if (!defer) v.out = out(b);
            if constexpr (N.upwind()) {
                v.up.value = {up_basis(b), up_left(b), up_next(b)};
            } else {
                v.cur.value.projected = projected(b);
                if (has_speed) v.cur.value.speed = speed(b);
                if (rk && has_speed) v.cur.value.speed_q = speed_q(b);
            }
            if constexpr (N.has_apar) {
                v.apar.value = apar(b);
                v.bessel.value = bessel(b);
                v.vfac.value = vfac(b);
                if constexpr (rk) {
                    v.ampere_v.value = ampere_v(b);
                    v.ampere_gyro.value = ampere_gyro(b);
                    v.current.value = current(b);
                }
            }
            if constexpr (rk) {
                if (has_prev) {
                    v.prev.value = prev(b);
                    v.stage.value = stage(b);
                }
                if (has_acc) v.acc.value = acc(b);
                if (plane_scale) v.spectrum.value = spectrum(b);
                if (has_extra) v.extra.value = extra(b);
                v.weight.value = weight(b);
                v.q.value = q(b);
                v.t.value = t(b);
            }
            v.coeff = coeff(b);
            v.taps = taps(b);
            v.stream = spatial(b);
            v.envelope = envelope(b);
            v.trace = trace(b);
            v.kx = kx(b);
            v.ky = ky(b);
            v.hyper = hyper(b);
            v.scalars = scalars(b);
            v.links = links(b);
            v.active = active(b);
            v.correction_row = correction_rows(b);
            v.peer = peer(b);
            v.basis = basis(b);
            v.slots = slots(b);
            return v;
        };
        using Family = VolumeFamily<N>;
        static_assert(Family::Compact::tile_type::min_extent <= min_cells);
        SharedMemory shared{};
        auto status = device_memory(shared);
        if (status != cudaSuccess) return launch_status(status);
        auto select = [&]<class Schedule>(Plan<Schedule> plan) -> ffi::Error {
            if (!plan) return ffi::Error::InvalidArgument("unsupported SBP strip count");
            constexpr bool wide = std::is_same_v<Schedule, typename Family::Wide>;
            using Recipe = VolumeSweep<N.closure, N.upwind_rank, N.has_apar, rk, N.collisions, wide>;
            static_assert(std::is_same_v<typename Recipe::Schedule, Schedule>);
            dim3 grid = Schedule::tile_type::grid(na, nm, nk, plan.strips());
            size_t bytes = Schedule::bytes(plan, moments);
            Launch launch{grid, unsigned(plan.threads()), bytes, shared.per_block};
            return launch_status(prepare_recipe(submit, launch, Recipe{}, bind));
        };
        return std::visit(select, Family::Plans::select(ns, moments, shared, tile_layout));
    };
    return specialize([&]<bool FourRowClosure, bool Apar, bool RK, bool Coll>() {
        constexpr int closure = FourRowClosure ? 4 : 3;
        if (upwind_rank == 2) return run.template operator()<VolumeTerms{closure, 2, Apar, RK, Coll}>();
        if (upwind_rank == 1) return run.template operator()<VolumeTerms{closure, 1, Apar, RK, Coll}>();
        return run.template operator()<VolumeTerms{closure, 0, Apar, RK, Coll}>();
    }, width == 4, bool(layout.size(apar)), is_rk, fused);
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(sbp_volume_ffi_initialize, initialize<volume>, bind_initialize());
