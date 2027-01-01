"""Collisionless characteristics in GKW units. No solver imports or sampled solver metrics."""

from functools import lru_cache

import numpy as np
from scipy.integrate import cumulative_trapezoid, quad, simpson, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import ellipk, erf, i0e, j0

CASES = ("P1", "P2", "P3", "P4", "D1", "D2", "D3", "M1", "M2", "M3", "M4", "T1")
M3_VARIANTS = ("M3a", "M3b", "M3c", "M3d")
DRIFTS = {"combined": (0.8, 0.5), "curvature": (0.8, 0.0), "gradB": (0.0, 0.5)}
Q, EPS, KAPPA, KTH = 1.4, 0.2, 1.35, 0.35
MU, OMEGA = 0.5, 4.0
SIGMA = 0.11


def packet(x):
    return np.exp(-0.5 * (x / SIGMA) ** 2 + 8j * x)


def packet_energy(length, distance):
    """Fraction remaining for a packet centred half a block from the inlet."""
    left = erf(0.5 / SIGMA)
    return (erf((length - 0.5 - distance) / SIGMA) + left) / (erf((length - 0.5) / SIGMA) + left)


def drift_rates(meta):
    return np.array(DRIFTS[meta["drift"]]) * meta["temperature"] / meta["charge"]


def density(t, a, b):
    return (1 + 1j * a * t) ** -0.5 / (1 + 0.5j * b * t)


def harmonic(s, v, t):
    """Pull back a smooth off-axis bump by exact rotation in (omega*s,v)."""
    x = OMEGA * s
    angle = OMEGA * t
    v0 = v * np.cos(angle) + x * np.sin(angle)
    r2 = (x**2 + v**2 - 1.6 * v0 + 0.64) / 0.95**2
    return np.exp(1 - 1 / np.maximum(1 - r2, 1e-12))


def mirror(s):
    return 1 + np.sin(np.pi * s) ** 2, np.ones_like(s), np.pi * np.sin(2 * np.pi * s), 0.0


@lru_cache
def _surface_profiles(model):
    """Independent zero-shear circular or concentric elliptical Miller surface.

    Use the physical angle and local normal/tangent frame for the orbit,
    vertical projections and binormal pressure drift.
    """
    theta = np.linspace(-np.pi, np.pi, 16385)
    c, h = np.cos(theta), np.sin(theta)
    r = 1 + EPS * c
    s = (theta + EPS * h) / (2 * np.pi)
    k = KAPPA if model == "miller" else 1.0
    flux = EPS * k / (Q * np.sqrt(1 - EPS**2))
    length = EPS * np.hypot(h, k * c)
    grad = length / (EPS * k)
    pol = flux * grad
    b = np.hypot(1, pol) / r
    stream = flux / (2 * np.pi * EPS * k * b)
    tangent = CubicSpline(theta, b)(theta, 1) / length
    db = tangent * length * (2 * np.pi / r)
    metric = (1 + pol**-2) / (2 * np.pi * r) ** 2
    if model == "circ":
        radial = b * (-c / r + EPS / ((1 - EPS**2) * (EPS**2 + Q**2 * (1 - EPS**2))))
        shear = -Q * h / (2 * np.pi * r * np.sqrt(1 - EPS**2))
    else:
        # zero shear and pressure gradient fix the derivative of R B_t by periodicity
        cosine = EPS * k * c / length
        curvature = EPS**2 * k / length**3
        first = length * (curvature * r - cosine) / (np.pi * r**2 * pol**2)
        second = length * metric * 2 * np.pi * r / pol
        prime = -np.trapezoid(first, theta) / np.trapezoid(second, theta)
        winding = cumulative_trapezoid(first + prime * second, theta, initial=0)
        shear = pol * (winding - winding[len(theta) // 2])
        radial = -(cosine + pol**2 * r * curvature) / (b * r**3)
    drift = (
        2 * np.pi * flux * grad / b**3 * (metric * radial - shear * tangent / (2 * np.pi * r * pol))
    )
    ky = KTH / np.sqrt(metric[len(theta) // 2])
    # Vertical projections of grad(psi) and grad(zeta) in the poloidal plane.
    normal_z = EPS * h / length
    tangent_z = EPS * k * c / length
    hx = -grad * normal_z / b
    hy = -(shear * normal_z + tangent_z / (2 * np.pi * r * pol)) / b
    exb = 1 / (4 * np.pi * flux)

    def periodic(*values):
        profiles = np.stack(values)
        profiles[:, -1] = profiles[:, 0]
        return CubicSpline(s, profiles, axis=1, bc_type="periodic")

    return periodic(b, stream, db, ky * drift), periodic(
        b, hx, ky * hy, ky * exb / b**2, ky * exb / b, ky * np.sqrt(metric + shear**2)
    )


def torus(model):
    """Field strength, parallel speed, mirror gradient and binormal drift."""
    return _surface_profiles(model)[0]


def rotation_profiles(model):
    """B, Hx, ky Hy, pressure and flow factors, and k_perp at kx=0."""
    return _surface_profiles(model)[1]


def well(meta):
    return torus(meta["geometry"]) if meta["case"] == "T1" else mirror


def orbit(meta):
    """Midplane speed, turn location, period and signed drift phase."""
    profile = well(meta)
    m = meta["pitch"]
    low, high = profile(0)[0], profile(0.5)[0]
    v0 = np.sqrt(2 * MU * m * (high - low))
    turn = brentq(lambda s: profile(s)[0] - low - v0**2 / (2 * MU), 0, 0.5) if m < 1 else 0.5
    if meta["case"] == "M3":
        period = (4 * ellipk(m) if m < 1 else 2 * ellipk(1 / m) / np.sqrt(m)) / np.pi
        return v0, turn, period, 0.0

    def integrand(angle, phase):
        # s = turn*sin(angle) removes the integrable singularity at the bounce
        b, f, _, drift = profile(turn * np.sin(angle))
        v2 = v0**2 - 2 * MU * (b - low)
        dt = turn * np.cos(angle) / (f * np.sqrt(v2))
        return dt * (drift * (v2 + MU * b) if phase else 1)

    def integral(phase):
        return (4 if m < 1 else 2) * quad(integrand, 0, np.pi / 2, args=(phase,))[0]

    return v0, turn, integral(False), integral(True)


def shell_parameters(meta):
    """Centre and half-width in the normalized energy invariant."""
    variant = meta.get("variant")
    if variant in ("M3a", "M3d"):
        return 1.0, 0.55
    pitch = meta["pitch"]
    if meta["case"] == "T1":
        return pitch, min(0.45, abs(pitch - 1))
    return pitch, 0.05


def midplane_intervals(meta):
    """Check the M3 launch and count velocity intervals across its positive support."""
    centre, width = shell_parameters(meta)
    if centre + width > meta["vpmax"] ** 2:
        raise ValueError("Shell exceeds the velocity box")
    span = np.sqrt(centre + width) - np.sqrt(max(0, centre - width))
    intervals = span * meta["nvpar"] / (2 * meta["vpmax"])
    if meta["variant"] in ("M3b", "M3c"):
        if centre <= width or abs(centre - 1) < width - 1e-14:
            raise ValueError("Fixed-width shell must stay on one side of the separatrix")
        if intervals < 8:
            raise ValueError("M3 packet needs at least eight velocity intervals at the midplane")
    return intervals


def shell_coordinate(meta, s, v):
    profile = well(meta)
    low, high = profile(0)[0], profile(0.5)[0]
    m = (v**2 / (2 * MU) + profile(s)[0] - low) / (high - low)
    centre, width = shell_parameters(meta)
    return (m - centre) / width


def shell(meta, s, v):
    r2 = shell_coordinate(meta, s, v) ** 2
    envelope = np.exp(1 - 1 / np.maximum(1 - r2, 1e-12))
    if meta.get("variant") == "M3a":
        return envelope
    if meta.get("variant") == "M3d":
        return envelope * np.cos(2 * np.pi * s)
    return envelope * np.exp(3 * (np.cos(2 * np.pi * s) - 1)) * (1 + np.tanh(5 * v)) / 2


def pullback(meta, s, v, times):
    """Integrate back from the Eulerian observation nodes, including drift phase."""
    profile = well(meta)
    s, v = np.broadcast_arrays(s, v)
    inside = abs(shell_coordinate(meta, s, v)) < 1
    if not inside.any():
        raise ValueError("Unresolved shell, refine the velocity and parallel grids")

    def rhs(_, state):
        x, u, _ = state.reshape(3, -1)
        b, f, db, drift = profile(x)
        return np.concatenate((-f * u, MU * f * db, drift * (u**2 + MU * b)))

    start = np.concatenate((s[inside], v[inside], np.zeros(inside.sum())))
    sol = solve_ivp(
        rhs, (0, times[-1]), start, t_eval=times, method="DOP853", atol=2e-12, rtol=2e-11
    )
    if not sol.success:
        raise ValueError(sol.message)
    x, u, phase = sol.y.T.reshape(len(times), 3, -1).transpose(1, 0, 2)
    result = np.zeros((len(times), *s.shape), complex)
    result[:, inside] = shell(meta, x, u) * np.exp(-1j * phase)
    return result


def characteristics(k, mass_ratio, beta, mu, weights):
    """Two velocities (+/-1), unit temperatures and opposite unit charges."""
    m = np.array([1.0, mass_ratio])
    u = 1 / np.sqrt(m)  # v_parallel nodes are +/-1 in each species' own units
    fm = np.exp(-1 - 2 * mu) / np.pi**1.5
    gyro = j0(k * np.sqrt(2 * m[:, None] * mu))
    w = 4.0 * ((gyro**2 * fm) @ weights)
    polar = np.sum(1 - i0e(0.5 * m * k**2))
    amp = beta * w * u / (k**2 + 2 * beta * (w @ u**2))
    even = np.eye(2) + w[None, :] / polar
    odd = np.eye(2) - 2 * np.outer(u, amp)
    # c^2 e = U O U E e, with g_tau = Z F J0 (e + tau o).
    matrix = (u[:, None] * odd * u) @ even
    (a, b), (d, f) = matrix
    fast2 = (a + f + np.sqrt((a - f) ** 2 + 4 * b * d)) / 2
    slow2 = (a * f - b * d) / fast2
    for root in (slow2, fast2):
        e = np.array([b, root - a])
        e /= np.linalg.norm(e)
        for c in (np.sqrt(root), -np.sqrt(root)):
            o = u * (even @ e) / c
            coef = np.stack((e - o, e + o), axis=1)
            g = (np.array([1.0, -1.0])[:, None] * fm * gyro)[:, None, :] * coef[..., None]
            yield c, g, w @ e / polar, amp @ o


def grid(meta):
    ns, nv, nm, vmax = (meta[k] for k in ("ns", "nvpar", "nmu", "vpmax"))
    s = (np.arange(ns) + 0.5) / ns - 0.5
    v = (2 * (np.arange(nv) + 0.5) / nv - 1) * vmax
    perp = (np.arange(nm) + 0.5) * vmax / nm
    mu = np.array([MU]) if meta["case"].startswith(("M", "T")) else perp**2 / 2
    return s, v, mu


def perpendicular_weights(meta, mu):
    """Midpoint cell weights in units of the cell width, with any factors of the operator."""
    return np.sqrt(2 * mu) * np.asarray(meta.get("mu_factors", 1.0))


def cell_weights(meta):
    """Parallel weights of one block relative to a uniform cell."""
    weights = np.ones(meta["ns"])
    if meta["parallel_closure"] == "sbp_4_2_linked":
        weights[:4] = np.array([433, 285, 451, 367]) / 384
        weights[-4:] = weights[:4][::-1]
    elif meta["parallel_closure"] != "native":
        raise ValueError(f"Unknown collocated closure {meta['parallel_closure']}")
    return weights


def packet_waves(meta):
    mu = grid(meta)[2]
    weights = 2 * np.pi * perpendicular_weights(meta, mu) * meta["vpmax"] / meta["nmu"]
    return list(characteristics(0.3, 0.04, 0.01, mu, weights))


def mode(meta):
    """Signed speed and velocity/field polarizations for a linked packet."""
    if meta["case"] != "P4":
        return meta["direction"], None, None, None
    waves = packet_waves(meta)
    return waves[2 * int(meta["branch"] == "fast") + int(meta["direction"] < 0)]


def duration(meta):
    case = meta["case"]
    if case in ("P2", "P3", "P4"):
        distance = meta["blocks"] - int(case == "P2")
        return distance / abs(mode(meta)[0])
    if case == "P1":
        return meta["nvpar"] / (2 * meta["vpmax"] * meta["harmonic"])
    if case in ("M2", "M4"):
        return meta["bounces"] * 2 * np.pi / OMEGA
    if meta.get("variant") in ("M3a", "M3b", "M3d"):
        return 2.0
    if case in ("M3", "T1"):
        return 1.25 * orbit(meta)[2]
    return {"D1": 0.25, "D2": 3.0, "D3": 1.0, "M1": 1.0}[case]


def exact(meta, times):
    """Scalar reference on active phase-space nodes, with time first."""
    case = meta["case"]
    s, v, mu = grid(meta)
    if case in ("P2", "P3", "P4"):
        x = (np.arange(meta["blocks"])[:, None] + s).ravel()
        start = x - abs(mode(meta)[0]) * times[:, None]
        return np.where(start >= -0.5, packet(start), 0.0)
    if case.startswith(("M", "T")):
        v = v[:, None]
        if case == "M1":
            energy = v**2 + 2 * MU * mirror(s)[0]
            profile = {
                "maxwell": 1.0,
                "temperature": energy - 1.5,
                "polynomial": energy**2 - 5 * energy + 3.75,
                "shell": np.exp(-(((energy - 2.1) / 0.45) ** 2)),
            }[meta["profile"]]
            return np.broadcast_to(profile * np.exp(-energy), (len(times), len(v), len(s)))
        if case in ("M2", "M4"):
            offset = np.pi / (2 * OMEGA) if case == "M4" else 0.0
            return harmonic(s, v, times[:, None, None] + offset)
        if meta.get("variant") == "M3a":
            return np.broadcast_to(shell(meta, s, v), (len(times), len(v), len(s)))
        if times[-1] == 0:
            return shell(meta, s, v)[None]
        return pullback(meta, s, v, times)
    t = times[:, None, None, None]
    v, mu = v[:, None, None], mu[:, None]
    fm = np.exp(-(v**2) - 2 * mu)
    if case == "P1":
        return fm * np.exp(2j * np.pi * meta["harmonic"] * (s - v * t))
    if case == "D3":
        integral = t * (0.5 + 0.4 * np.sinc(v * t) * np.cos(2 * np.pi * (s - v * t / 2)))
        return fm * np.exp(2j * np.pi * (s - v * t) - 1j * (v**2 + mu) * integral)
    a, b = drift_rates(meta)
    return np.broadcast_to(
        fm * np.exp(-1j * (a * v**2 + b * mu) * t), (len(t), len(v), len(mu), len(s))
    )


def _end_traces(values):
    """Quadratic extrapolation in the unfolded direction of propagation."""
    trace = np.array([15, -10, 3]) / 8
    return values[..., :3] @ trace, values[..., -3:] @ trace[::-1]


def _interior_flux(h, mv, cut):
    """Signed energy transfer by centred stencil pairs across the cut before cell cut."""

    def pair(i, j):
        return (h[..., i].conj() * mv * h[..., j]).real.sum(axis=1)

    return (8 * pair(cut - 1, cut) - pair(cut - 2, cut) - pair(cut - 1, cut + 1)) / 6


def packet_balance(history, dt):
    """Integrate the discrete end power, internal transfer and numerical work."""
    total, core, outward, inward, defect, loss, core_loss, upstream = history.T
    if total[0] <= 0:
        raise ValueError("Expected positive initial packet energy")
    duration = dt * (len(total) - 1)
    numerical = simpson(loss, dx=dt) / total[0]
    outflow = simpson(outward, dx=dt) / total[0]
    return {
        "upstream_residual_fraction": upstream[-1] / total[0],
        "residual_energy_fraction": total[-1] / total[0],
        "net_outflow_fraction": outflow,
        "numerical_loss_fraction": numerical,
        "energy_balance_defect": 1 - total[-1] / total[0] - outflow - numerical,
        "interior_balance_defect": (core[-1] - core[0] - simpson(inward - core_loss, dx=dt))
        / total[0],
        "max_work_defect": np.max(abs(defect)) * duration / total[0],
    }


def packet_results(d, ref):
    m, t, y = d["meta"], d["t"], d["y"]
    c, _, phi, apar = mode(m)
    ns, length = m["ns"], m["blocks"]
    staggered = m["parallel_closure"] == "staggered"
    if m["case"] == "P4":
        for name, scale in (("phi", phi), ("apar", apar)):
            yield name + "_relative_error", 0.0, np.max(abs(d[name] / scale - ref))
        mu = grid(m)[2]
        waves = packet_waves(m)
        basis = np.stack([g.ravel() for _, g, _, _ in waves], axis=1)
        coeff = np.linalg.pinv(basis) @ y
        opposite = [i for i, w in enumerate(waves) if c * w[0] < 0]
        backward = basis[:, opposite] @ coeff[:, opposite]
        yield (
            "opposite_wave_norm",
            0.0,
            np.linalg.norm(backward.reshape(len(t), -1), axis=1).max() / np.linalg.norm(y[0]),
        )
        if not staggered:
            # g* M h includes the polarisation and Ampere work, even for reflected modes.
            mass = np.array([1.0, 0.04])[:, None, None]
            speed = np.array([-1.0, 1.0])[None, :, None] / np.sqrt(mass)
            fm = np.exp(-1 - 2 * mu) / np.pi**1.5
            gyro = np.array([1.0, -1.0])[:, None, None] * fm * j0(0.3 * np.sqrt(2 * mass * mu))
            g = y.reshape(len(t), 2, 2, 4, -1)
            h = g + gyro[..., None] * (
                d["phi"][:, None, None, None, :]
                - 2 * speed[..., None] * d["apar"][:, None, None, None, :]
            )
            weight = perpendicular_weights(m, mu) / fm
            energy = np.einsum("tavmx,tavmx,m->tx", g.conj(), h, weight).real
            # The spatial axis follows the packet, while V keeps its physical sign.
            mv = (m["direction"] * weight * speed).ravel()
            h = h.reshape(y.shape)
        y = coeff[:, next(i for i, w in enumerate(waves) if w[0] == c)]
    distance = abs(c) * t
    j = np.argmin(abs(distance - (length - 1)))
    transfer = np.vdot(ref[j], y[j]) / np.vdot(ref[j], ref[j])
    yield "transmission_amplitude", 1.0, abs(transfer)
    yield "phase_radians", 0.0, np.angle(transfer)
    if m["case"] == "P2":
        return
    if staggered:
        history = d.get("budget")
        if history is None or history.shape != (m["samples"] * m["substeps"] + 1, 8):
            raise ValueError("Expected a complete staggered packet budget at the RK4 timestep")
        power = history[:: m["substeps"], 0]
        balance = packet_balance(history, m["dt"])
        for name in (
            "residual_energy_fraction",
            "upstream_residual_fraction",
            "energy_balance_defect",
            "interior_balance_defect",
            "max_work_defect",
        ):
            yield name, 0.0, balance[name]
        yield "net_outflow_fraction", 1.0, balance["net_outflow_fraction"]
        yield "numerical_loss_fraction", 0.0, balance["numerical_loss_fraction"]
    else:
        if m["case"] == "P3":
            energy = abs(y) ** 2
            h, mv = y[:, None, :], np.array([abs(c)])
        weighted = energy * np.tile(cell_weights(m), length) / ns
        power = weighted.sum(axis=1)
        yield "residual_energy_fraction", 0.0, power[-1] / power[0]
        yield "upstream_residual_fraction", 0.0, weighted[-1, : -(ns // 2)].sum() / power[0]
        # g_t + V h_s = 0 gives physical flux h* M V h at each end.
        inlet, outlet = _end_traces(h)
        net_flux = (abs(outlet) ** 2 - abs(inlet) ** 2) @ mv
        outflow = np.trapezoid(net_flux, t) / power[0]
        yield "net_outflow_fraction", 1.0, outflow
        yield "energy_balance_defect", 0.0, 1 - power[-1] / power[0] - outflow
        if m["disp_par"] == 0:
            # Exclude the four closure rows at each outer end, retaining the internal links.
            core = weighted[:, 4:-4].sum(axis=1)
            flux = _interior_flux(h, mv, -4) - _interior_flux(h, mv, 4)
            defect = (core[0] - core[-1] - np.trapezoid(flux, t)) / power[0]
            yield "interior_balance_defect", 0.0, defect
    if m["case"] == "P3":
        # compare the same high-frequency band across operators
        theta = 2 * np.pi * np.fft.fftfreq(len(y[-1]))
        back = 4 * np.cos(theta) < np.cos(2 * theta)
        spectrum = np.fft.fft(y[-1] - ref[-1], norm="ortho")
        norm = np.sum(abs(y[0]) ** 2) if staggered else ns * power[0]
        yield "backward_band_fraction", 0.0, np.sum(abs(spectrum[back]) ** 2) / norm
    yield (
        "remaining_energy_max_error",
        0.0,
        np.max(abs(power / power[0] - packet_energy(length, distance))),
    )
    _, face = _end_traces(y)
    flux = abs(c) * abs(face) ** 2
    ideal = abs(c) * abs(packet(length - 0.5 - distance)) ** 2
    yield "peak_normalized_flux_error", 0.0, np.max(abs(flux - ideal)) / abs(c)
    yield (
        "incident_mode_outflow_fraction",
        1.0,
        np.trapezoid(flux, t) / (np.sum(abs(ref[0]) ** 2) / ns),
    )


def mirror_results(d, ref):
    m, t, y = d["meta"], d["t"], d["y"]
    s, v, _ = grid(m)
    high = abs(np.fft.fftfreq(len(s))) >= 3 / 8

    def power(signal):
        coeff = np.fft.fft(signal, axis=-1, norm="ortho")[..., high]
        return np.sum(abs(coeff) ** 2, axis=(1, 2)) / np.sum(abs(ref[0]) ** 2)

    expected, measured = power(ref), power(y)
    worst = np.argmax(abs(measured - expected))
    yield "upper_band_power", expected[worst], measured[worst]
    yield "upper_band_error_power", 0.0, np.max(power(y - ref))
    if m["case"] in ("M2", "M4"):
        z = v[:, None] + 1j * OMEGA * s
        centroid = np.sum(abs(y) ** 2 * z, axis=(1, 2)) / np.sum(abs(y) ** 2, axis=(1, 2))
        yield "bounce_frequency", OMEGA, np.polyfit(t, np.unwrap(np.angle(centroid)), 1)[0]
        if m["case"] == "M2":
            yield "first_turn_s", 0.8 / OMEGA, centroid[2].imag / OMEGA
        outer = abs(z) >= 1.75
        yield (
            "outside_support_fraction",
            0.0,
            np.max(np.sum(abs(y[:, outer]) ** 2, axis=1)) / np.sum(abs(y[0]) ** 2),
        )
        for n in sorted({1, 10, m["bounces"]}):
            if n <= m["bounces"]:
                yield (
                    f"return_error_{n}",
                    0.0,
                    np.linalg.norm(y[n * 8] - y[0]) / np.linalg.norm(y[0]),
                )
        if m["case"] == "M4":
            edge = [0, 1, -2, -1]
            yield "edge_max_error", 0.0, np.max(abs(y[:, edge] - ref[:, edge]))
            yield "core_max_error", 0.0, np.max(abs(y[:, abs(v) < 1.0] - ref[:, abs(v) < 1.0]))
        return
    if m["case"] == "M1":
        yield "equilibrium_max_change", 0.0, np.max(abs(y - y[0]))
        return
    profile = well(m)
    b, f, _, _ = profile(s)
    trapped = v[:, None] ** 2 < 2 * MU * (profile(0.5)[0] - b)
    variant = m.get("variant")
    if variant in ("M3a", "M3d"):
        # Compare with the reference on the same nodes to remove sampling drift.
        norm = np.sum(abs(ref[0]) ** 2)
        for label, mask in (("trapped", trapped), ("passing", ~trapped)):
            observed = np.sum(abs(y[:, mask]) ** 2, axis=1)
            expected = np.sum(abs(ref[:, mask]) ** 2, axis=1)
            yield label + "_power_error", 0.0, np.max(abs(observed - expected)) / norm
        if variant == "M3a":
            yield "equilibrium_max_change", 0.0, np.max(abs(y - y[0]))
        return
    wrong = trapped if m["pitch"] > 1 else ~trapped
    power = abs(y) ** 2 / abs(f)
    yield "separatrix_leakage", 0.0, np.max(power[:, wrong].sum(axis=1)) / power[0].sum()
    if m["case"] == "M3":
        yield "first_sample_leakage", 0.0, power[1, wrong].sum() / power[0].sum()
        yield "final_leakage", 0.0, power[-1, wrong].sum() / power[0].sum()
        if variant == "M3b":
            return
    v0, turn, period, phase = orbit(m)
    if v0 > v[-1]:
        raise ValueError("Reference crossing is outside the velocity grid")
    # Interpolate the return signal at the launch point. The time window excludes t=0.
    # Evaluate one plane at a time to bound spline storage on refined grids.
    signal = np.array([CubicSpline(v, CubicSpline(s, plane, axis=1)(0))(v0) for plane in y])
    amplitude = abs(signal)
    peak = np.argmax(np.where((t >= 0.8 * period) & (t <= 1.2 * period), amplitude, -1))
    left, mid, right = amplitude[peak - 1 : peak + 2]
    resolved = mid > max(left, right)
    yield "return_peak_resolved", 1.0, float(resolved)
    fraction = 0.5 * (left - right) / (left - 2 * mid + right) if resolved else 0.0
    measured = t[peak] + fraction * t[1]
    yield "transit_period" if m["pitch"] > 1 else "bounce_period", period, measured
    yield "return_amplitude", 1.0, abs(CubicSpline(t, signal)(period) / signal[0])
    if m["pitch"] < 1:
        turn_profile = CubicSpline(t, [CubicSpline(v, abs(plane))(0.0) for plane in y])(period / 4)
        yield "turn_s", turn, s[np.argmax(turn_profile)]
    if m["case"] == "T1":
        # Follow the same orbit through the sampled numerical field to unwrap the phase.
        def characteristic(_, state):
            x, u = state
            _b, f, db, _ = profile(x)
            return f * u, -MU * f * db

        times = t[t < period * (1 - 1e-12)]
        sol = solve_ivp(
            characteristic,
            (0, period),
            [0, v0],
            t_eval=times,
            method="DOP853",
            rtol=1e-11,
            atol=1e-12,
        )
        if not sol.success:
            raise ValueError(sol.message)
        samples = []
        extended = np.r_[s, s[0] + 1]
        for plane, (x, u) in zip(y[: len(times)], sol.y.T, strict=True):
            line = CubicSpline(v, plane)(u)
            samples.append(CubicSpline(extended, np.r_[line, line[0]], bc_type="periodic")(x))
        samples.append(CubicSpline(t, signal)(period))
        measured_phase = -np.unwrap(np.angle(samples))
        delta = measured_phase[-1] - measured_phase[0]
        yield "drift_phase", phase, delta
        yield "mean_drift", phase / period, delta / period
        yield (
            "orbit_amplitude_max_error",
            0.0,
            np.max(abs(abs(np.asarray(samples) / samples[0]) - 1)),
        )


def measurements(case, d):
    """Compare measured samples against references reconstructed from the input parameters."""
    m, t, y = d["meta"], d["t"], d["y"]
    if (
        m["case"] != case
        or len(t) != m["samples"] + 1
        or t.ndim != 1
        or m["substeps"] < 1
        or m["dt"] <= 0
        or t[0] != 0
        or t[-1] <= 0
        or not np.isclose(t[-1], duration(m), rtol=1e-12)
        or not np.allclose(np.diff(t), m["dt"] * m["substeps"], rtol=1e-11, atol=0)
        or any(not np.isfinite(a).all() for k, a in d.items() if k != "meta")
    ):
        raise ValueError(f"{case}: inconsistent or nonfinite orbit trace")
    if case == "M3" and not np.isclose(midplane_intervals(m), m["midplane_support_intervals"]):
        raise ValueError("Inconsistent M3 midplane support")
    ref = exact(m, t)
    if case == "P4":
        for key in ("phi", "apar"):
            if d[key].shape != ref.shape:
                raise ValueError("Missing field samples")
        target = mode(m)[1].reshape(1, -1, 1) * ref[:, None]
    else:
        target = ref
        if d["leakage"].shape != (len(t), 3):
            raise ValueError("Missing passive diagnostics")
        for key, value in zip(
            ("phi_max", "ion_sum_max", "electron_max"), d["leakage"].max(axis=0), strict=True
        ):
            yield key, 0.0, value
    if case in ("P1", "D2") and (
        d["weights"].shape != target.shape[1:3] or np.any(d["weights"] <= 0)
    ):
        raise ValueError("Invalid velocity quadrature")
    first = d.get("first_sample", target[0])
    if y.shape != target.shape or not np.allclose(y[0], first, rtol=1e-10, atol=1e-11):
        raise ValueError("Inconsistent initial distribution or trace shape")
    scale = np.linalg.norm(target[0])
    if scale < 1e-10:
        raise ValueError("Unresolved initial condition")
    error = np.linalg.norm((y - target).reshape(len(t), -1), axis=1) / scale
    yield "max_relative_l2", 0.0, error.max()
    yield "final_relative_l2", 0.0, error[-1]
    if "blocks" in m:
        yield from packet_results(d, ref)
    elif case.startswith(("M", "T")):
        yield from mirror_results(d, ref)
    elif case == "D1":
        _, v, mu = grid(m)
        a, b = drift_rates(m)
        freq = -np.angle(y[1, :, :, 0] / y[0, :, :, 0]) / t[1]
        x = np.stack(np.broadcast_arrays(v[:, None] ** 2, mu[None, :]), axis=-1).reshape(-1, 2)
        if max(abs(x @ [a, b])) * t[1] >= np.pi or np.linalg.matrix_rank(x) < 2:
            raise ValueError("Aliased or underdetermined drift frequencies")
        fit = np.linalg.lstsq(x, freq.ravel(), rcond=None)[0]
        yield "curvature", a, fit[0]
        yield "grad_B", b, fit[1]
        yield "frequency_max_error", 0.0, max(abs(x @ [a, b] - freq.ravel()))
    elif case in ("D2", "P1"):
        s, v, _ = grid(m)
        harmonic = m.get("harmonic", 0)
        wave = np.exp(-2j * np.pi * harmonic * s)
        moment = np.einsum("tvms,vm,s->t", y, d["weights"], wave)
        moment /= moment[0]
        if case == "P1":
            # Demodulate by the continuum phase before unwrapping the dispersion error.
            index = np.argmin(abs(v - 1.0))
            channel = np.einsum("ts,s->t", y[:, index, 0], wave)
            residual = np.unwrap(np.angle(channel * np.exp(2j * np.pi * harmonic * v[index] * t)))
            speed = v[index] - np.polyfit(t, residual, 1)[0] / (2 * np.pi * harmonic)
            yield "phase_speed", v[index], speed
            yield "harmonic_amplitude", 1.0, abs(channel[-1] / channel[0])
            recurrence = (-1.0) ** (len(v) - 1)
            yield "recurrence_real", recurrence, moment[-1].real
            yield "recurrence_imag", 0.0, moment[-1].imag
            ideal = np.exp(-((np.pi * harmonic * t) ** 2))
            stop = len(t) // 2 + 1
            yield "phase_mixing_error", 0.0, max(abs(moment[:stop] - ideal[:stop]))
        else:
            ideal = density(t, *drift_rates(m))
            yield "density_max_error", 0.0, max(abs(moment - ideal))
            yield "density_real", ideal[-1].real, moment[-1].real
            yield "density_imag", ideal[-1].imag, moment[-1].imag
    if case == "D3":
        transfer = np.vdot(target[-1], y[-1]) / scale**2
        yield "amplitude", 1.0, abs(transfer)
        yield "phase_error", 0.0, np.angle(transfer)
