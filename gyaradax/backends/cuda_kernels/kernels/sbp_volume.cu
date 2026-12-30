#include "layout.cuh"
#include "recipe.cuh"
#include "sbp/volume.cuh"

namespace {
using namespace sbp;
using namespace stencil;


ffi::Error volume(Submit& submit, ffi::RemainingArgs args, ffi::RemainingRets rets, ffi::Dictionary attrs) {
    Layout layout{args, rets, attrs};
    const bool mixed = layout.integer(attr::mixed);
    const int32_t layout_arg = layout.integer(attr::layout);
    const bool fused = layout.integer(attr::has_coll), native = layout.integer(attr::native);
    auto g = layout.input<Z>(), psi = layout.input<Z>(), field = layout.input<Z>(), adjoint = layout.input<Z>();
    auto projected = layout.input<Z>(), apar = layout.input<Z>(), face = layout.input<Z>();
    Port<const Z> coll{};
    Port<const double> weights{};
    if (fused) weights = layout.input<double>();
    else coll = layout.input<Z>();
    auto prev = layout.input<Z>(), acc = layout.input<Z>();
    auto bracket = layout.input<Z>();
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
    auto metric = layout.input<double>(), parseval = layout.input<double>();
    auto dpsi = layout.input<Z>(), dapar = layout.input<Z>();
    auto conservation = layout.input<double>();
    auto conserved = layout.input<Z>();
    auto damped = layout.input<Z>();
    auto damp = layout.input<double>();
    auto curvature = layout.input<double>();
    auto lift = layout.input<Z>();
    auto profiles = layout.input<double>();
    auto halo = layout.input<Z>();
    auto out = layout.output(), stage = layout.output(), q = layout.output(), t = layout.output();
    auto speed_q = layout.output(), current = layout.output();
    auto density = layout.output(), flow = layout.output();
    auto momentum = layout.output(), energy = layout.output();
    auto partials = layout.output<double>();
    if (!layout.complete()) return ffi::Error::InvalidArgument("invalid SBP volume arguments");
    auto shape = layout.shape(g);
    if (shape.size() != 6) return ffi::Error::InvalidArgument("invalid SBP volume dimensions");
    int na = shape[0], nv = shape[1], nm = shape[2], ns = shape[3], nx = shape[4], ny = shape[5];
    size_t nk = size_t(nx) * ny, cells = size_t(na) * nm * ns;
    size_t count = cells * nv, n = count * nk, reduced = cells * nk;
    if (ns < (native ? 4 : min_cells) || nv < 1 ||
        nk == 0 || na * nm < 1 || na * nm > SmResources::max_grid_yz || reduced > INT_MAX || count > INT_MAX / 16)
        return ffi::Error::InvalidArgument("unsupported SBP volume extent");

    auto basis_shape = layout.shape(basis);
    if (!native && (layout.size(trace) != closure_rows || basis_shape.size() != 4 || basis_shape[0] > 2 * nk ||
                    basis_shape[1] != na || basis_shape[2] != nm || basis_shape[3] > nm))
        return ffi::Error::InvalidArgument("invalid SBP face basis");
    int upwind_rank = 0;
    if (layout.size(up_basis)) {
        auto dims = layout.shape(up_basis);
        if (native || dims.size() != 6 || (dims[2] != 1 && dims[2] != 2) || count > INT_MAX / 20)
            return ffi::Error::InvalidArgument("invalid SBP upwind basis");
        upwind_rank = dims[2];
    }
    const bool has_prev = layout.size(prev), has_acc = layout.size(acc);
    const bool is_rk = has_acc || has_prev;
    if (layout_arg < 0 || layout_arg > int32_t(TileLayout::wide))
        return ffi::Error::InvalidArgument("invalid SBP volume layout");
    auto tile_layout = TileLayout(layout_arg);
    auto run = [&]<VolumeTerms N>() -> ffi::Error {
        constexpr bool rk = N.rk;
        Volume<N> p{};
        p.reduced = reduced;
        p.na = na;
        if constexpr (N.sbp()) {
            p.nf = basis_shape[0];
            p.face_rank = basis_shape[3];
        }
        p.nv = nv;
        p.nm = nm;
        p.ns = ns;
        p.nk = nk;
        p.count = count;
        p.plane = size_t(nm) * ns * nk;
        p.ahead = 3 * p.plane;
        p.plane_cells = nm * ns;
        const int nf = p.nf, face_rank = p.face_rank;
        bool valid = true;
        auto check = [&](auto port, size_t size, bool optional = false) {
            size_t actual = layout.size(port);
            if (actual != size && !(optional && !actual)) valid = false;
            return actual != 0;
        };
        check(psi, reduced);
        check(field, 2 * reduced);
        check(adjoint, N.sbp() ? reduced : 0);
        check(projected, N.curvature() ? reduced : 0);
        check(damped, N.source_projection() ? 4 * reduced : 0);
        check(damp, N.source_projection() ? size_t(na) * nv : 0);
        check(curvature, N.mode_taps ? 5 * reduced : 0);
        check(lift, N.energy_projection() ? (1 + 2 * N.has_apar) * reduced : 0);
        check(profiles, N.energy_projection() ? (1 + N.has_apar) * size_t(nv) : 0);
        const bool has_halo = check(halo, N.native ? 4 * cells * nk : 0, true);
        check(apar, N.has_apar ? ns * nk : 0);
        check(face, size_t(na) * nv * face_rank * nf);
        bool has_coll = false;
        if constexpr (N.collisions) check(weights, N.neighbour_width() * count);
        else has_coll = check(coll, n, true);
        check(prev, n, true);
        check(acc, n, true);
        const bool has_bracket = check(bracket, rk ? n : 0, rk);
        check(bessel, N.has_apar ? reduced : 0);
        check(vfac, N.has_apar ? size_t(na) * nv : 0);
        check(ampere_v, N.has_apar && rk ? size_t(na) * nv : 0);
        check(ampere_gyro, N.has_apar && rk && !N.energy_projection() ? reduced : 0);
        check(coeff, volume_coeffs * count);
        check(taps, volume_taps * count);
        check(spatial, 2 * N.stream_width() * count);
        check(envelope, na * nv);
        const bool has_speed = check(speed, N.speed() ? nv : 0, N.curvature());
        check(weight, rk ? nv : 0);
        check(kx, nk);
        check(ky, nk);
        check(hyper, nk);
        check(scalars, 3);
        check(links, 2 * nk);
        check(active, N.sbp() ? nk : 0);
        check(correction_rows, N.sbp() ? ns : 0);
        check(peer, N.sbp() ? count * closure_rows : 0);
        const bool has_origin = check(origin, N.sbp() ? count : 0, true);
        check(slots, N.sbp() ? 2 * nk : 0);
        size_t corrections = size_t(na) * nv * upwind_rank * ns * nk;
        check(up_basis, upwind_rank * reduced);
        check(up_left, corrections);
        check(up_next, corrections);
        const bool defer = has_prev && !has_acc && !layout.size(out);
        check(out, defer ? 0 : n);
        check(stage, has_prev ? n : 0);
        check(q, rk ? reduced : 0);
        check(t, rk && N.sbp() ? reduced : 0);
        check(speed_q, rk && has_speed ? reduced : 0);
        check(current, rk && N.has_apar ? reduced : 0);
        check(conservation, N.conserve ? 4 * count : 0);
        check(conserved, N.conserve ? 2 * na * ns * nk : 0);
        check(momentum, rk && N.conserve ? reduced : 0);
        check(energy, rk && N.conserve ? reduced : 0);
        if (N.measured && (!has_prev || !has_acc)) valid = false;
        check(metric, N.measured ? 2 * count : 0);
        check(parseval, N.measured ? nk : 0);
        check(dpsi, N.measured ? reduced : 0);
        check(dapar, N.measured && N.has_apar ? ns * nk : 0);
        check(density, N.measured ? reduced : 0);
        check(flow, N.measured && N.has_apar ? reduced : 0);
        check(partials, N.measured ? cells * mode_groups(nk) * measured_forms : 0);
        if (!valid) return ffi::Error::InvalidArgument("inconsistent SBP volume buffers");

        if constexpr (N.has_apar) p.mixed.value = mixed;
        auto bind = [=](Buffers b) {
            auto v = p;
            v.g = g(b);
            v.psi = {psi(b)};
            v.field = {field(b)};
            if constexpr (N.sbp()) {
                v.adjoint = {adjoint(b)};
                v.face = {face(b)};
                v.trace = {trace(b)};
                v.active = {active(b)};
                v.correction_row = {correction_rows(b)};
                v.peer = {peer(b)};
                v.basis = {basis(b)};
                v.slots = {slots(b)};
            } else if (has_halo) {
                v.halo.value = halo(b);
            }
            if constexpr (N.collisions) v.coll = weights(b);
            else if (has_coll) v.coll = coll(b);
            if (has_origin) v.origin = {origin(b)};
            if (!defer) v.out = out(b);
            if constexpr (N.upwind()) {
                v.up.value = {{up_basis(b)}, {up_left(b)}, {up_next(b)}};
            }
            if constexpr (N.curvature()) v.projected.value = {projected(b)};
            if constexpr (N.speed()) {
                if (has_speed) v.speed.value.speed = {speed(b)};
                if (rk && has_speed) v.speed.value.charge = speed_q(b);
            }
            if constexpr (N.energy_projection())
                v.curvature.value = {curvature(b), lift(b), profiles(b)};
            if constexpr (N.source_projection()) {
                const Z *fields = damped(b);
                v.projection.value = {{fields}, {fields + 2 * reduced}, {damp(b)}};
            }
            if constexpr (N.has_apar) {
                v.apar.value = {apar(b)};
                v.bessel.value = {bessel(b)};
                v.vfac.value = {vfac(b)};
                if constexpr (rk) {
                    v.ampere_v.value = {ampere_v(b)};
                    if constexpr (!N.energy_projection()) v.ampere_gyro.value = {ampere_gyro(b)};
                    v.current.value = current(b);
                }
            }
            if constexpr (rk) {
                if constexpr (N.measured) {
                    auto &m = v.measure.value;
                    m.weights = {metric(b)};
                    m.parseval = {parseval(b)};
                    m.psi = {dpsi(b)};
                    m.partials = partials(b);
                    m.density = density(b);
                    if constexpr (N.has_apar) {
                        m.apar = {dapar(b)};
                        m.current = flow(b);
                    }
                }
                if (has_prev) {
                    v.prev.value = prev(b);
                    v.stage.value = stage(b);
                }
                if (has_acc) v.acc.value = acc(b);
                if (has_bracket) v.bracket.value = bracket(b);
                v.weight.value = {weight(b)};
                v.q.value = q(b);
                if constexpr (N.sbp()) v.t.value = t(b);
            }
            if constexpr (N.conserve) {
                auto &m = v.conserve.value;
                const Z *rates = conserved(b);
                m.table = {conservation(b)};
                m.momentum = {rates};
                m.energy = {rates + na * ns * nk};
                if constexpr (rk) {
                    m.next_momentum = momentum(b);
                    m.next_energy = energy(b);
                }
            }
            v.coeff = {coeff(b)};
            v.taps = {taps(b)};
            v.stream = {spatial(b)};
            v.envelope = {envelope(b)};
            v.kx = {kx(b)};
            v.ky = {ky(b)};
            v.hyper = {hyper(b)};
            v.scalars = {scalars(b)};
            v.links = {links(b)};
            return v;
        };
        using Family = VolumeFamily<N>;
        SharedMemory shared{};
        auto status = device_memory(shared);
        if (status != cudaSuccess) return launch_status(status);
        auto launch = [&]<class Schedule>(Plan<Schedule> plan) {
            dim3 grid = Schedule::tile_type::grid(na, nm, nk, plan.strips());
            return Launch{grid, unsigned(plan.threads()), Schedule::bytes(plan), shared.per_block};
        };
        auto select = [&]<class Schedule>(Plan<Schedule> plan) -> ffi::Error {
            if (!plan) return ffi::Error::InvalidArgument("unsupported SBP strip count");
            constexpr bool wide = std::is_same_v<Schedule, typename Family::Wide>;
            if constexpr (N.measured && !wide) {
                return ffi::Error::InvalidArgument("measured SBP sweeps use the wide layout");
            } else {
                using Recipe = VolumeSweep<N.upwind_rank, N.has_apar, rk, N.collisions, N.conserve, wide, N.measured,
                                           N.native, N.projected, N.mode_taps>;
                static_assert(std::is_same_v<typename Recipe::Schedule, Schedule>);
                return launch_status(prepare_recipe(submit, launch(plan), Recipe{}, bind));
            }
        };
        return std::visit(select, Family::Plans::select(ns, shared, tile_layout));
    };
    const bool conserve = layout.size(conservation);
    if (conserve && !fused) return ffi::Error::InvalidArgument("conservation needs fused collisions");
    const bool has_apar = layout.size(apar), measured = layout.size(metric);
    if (measured && !is_rk) return ffi::Error::InvalidArgument("measurement needs an RK stage");
    const bool mode_taps = layout.size(curvature);
    if ((mode_taps || layout.size(profiles)) && (native || upwind_rank))
        return ffi::Error::InvalidArgument("projected curvature requires SBP curvature");
    const bool project = native ? layout.size(damp) : layout.size(profiles);
    return dispatch_volume({upwind_rank, has_apar, is_rk, fused, conserve, measured, native, project, mode_taps}, run);
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(sbp_volume_ffi_initialize, initialize<volume>, bind_initialize());


extern "C" int gyaradax_sbp_measured_forms(int nk, int* forms) {
    *forms = sbp::measured_forms;
    return sbp::mode_groups(nk);
}
