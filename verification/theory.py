"""Score independent theory against validation traces. See docs/validation/closed-form.md."""

import argparse
import json
from pathlib import Path

import numpy as np

from verification import collisions as co
from verification import common as cm
from verification import electromagnetic as em
from verification import kinetic as kn
from verification import orbit_theory as ot
from verification import wave_theory as wt
from verification import zonal_gam as zg


def result(case, section, method, observable, reference, measured, **inputs):
    """Use absolute errors even when the expected value vanishes."""
    if not np.isfinite([reference, measured]).all():
        raise ValueError(f"{case} {observable}: nonfinite reference or measurement")
    return dict(
        case=case,
        section=section,
        method=method,
        observable=observable,
        inputs=inputs,
        reference=float(reference),
        measured=float(measured),
        absolute_error=float(abs(measured - reference)),
    )


def poles(case, section, method, target, fit, **inputs):
    for name, value, measurement in zip(("omega", "gamma"), target, fit, strict=True):
        yield result(case, section, method, name, value, measurement, **inputs)


def wave(case, t, y, *, kpar, kx=None, tau=None, kde=None, beta=None, me=em.ME):
    """Compare both components in units of k_parallel v_th,i."""
    if kpar <= 0 or np.all(y == y[0]):
        raise ValueError("Expected positive kpar and a time-dependent wave")
    if case == "K1":
        scaled = t * kpar
        if np.count_nonzero((scaled >= 2) & (scaled <= 20)) < 20:
            raise ValueError("K1 needs at least 20 samples in the fit window")
        root = kn.iaw_root(kx, tau)
        fit = kn.fit_wave(scaled, y, 2.0, min(scaled[-1], 20.0))
        inputs = dict(kx=kx, tau=tau)
        method = "iaw_root"
    else:
        if np.count_nonzero((t >= 0.12) & (t <= 0.6)) < 16:
            raise ValueError("E1 needs at least 16 samples in the initial fit window")
        root = em.kaw_theory_curve([kde], beta, me=me)[0]
        fit = np.asarray(em.fit_kaw(t, y)) / kpar
        inputs = dict(kde=kde, beta=beta, me=me)
        method = "kaw_theory_curve"
    yield from poles(case, "B.2", method, (root.real, root.imag), fit, kpar=kpar, **inputs)


def slowing(d):
    m = d["meta"]
    t, u = d["t"], d["u"]
    if t[0] != 0 or not np.all(np.diff(t) > 0) or not np.any(u != u[0]):
        raise ValueError("S1 needs a changing trace starting at zero")
    u0, gamma = m["u0"], m["gamma"]
    bg = [(gamma, 1.0, 1.0)]
    if "gamma_ie" in m:
        bg.append((m["gamma_ie"], 1 / em.ME, np.sqrt(em.ME)))
    slope = -u0 * co.nu_s_sum(u0, bg)
    yield result(
        "S1",
        "B.1",
        "nu_s_sum",
        "initial_slope",
        slope,
        (u[1] - u[0]) / t[1],
        dt=t[1],
        u0=u0,
        backgrounds=bg,
    )
    history = co.slowing_down_ode(t, u0, gamma, bg)
    for time, ref, obs in zip(t, history, u, strict=True):
        yield result("S1", "B.2", "slowing_down_ode", "U", ref, obs, t=time, u0=u0, backgrounds=bg)


def invariants(d):
    for op, conserved in (("pitch", (0, 2)), ("test_particle", (0,)), ("conserving", (0, 1, 2))):
        moments = d[op + "_mom"]
        if not np.isfinite(moments).all():
            raise ValueError(f"Nonfinite S2 moments for {op}")
        if op == "pitch":
            evolving = not np.allclose(moments[:, 1], moments[0, 1])
        else:
            distance = d[op + "_dist"]
            evolving = np.isfinite(distance).all() and distance[-1] < distance[0]
        if not evolving:
            raise ValueError(f"No S2 relaxation for {op}")
        for i in conserved:
            name = ("density", "momentum", "energy")[i]
            drift = np.max(abs(moments[:, i] - moments[0, i]))
            yield result("S2", "A", op, name + "_max_drift", 0, drift)


def score(case, d):
    """Use the scan coordinates and initial-state conventions of the notebook drivers."""
    m = d["meta"]
    if case in ot.CASES:
        method = "toroidal_quadrature" if case == "T1" else "characteristics"
        if case == "M3":
            method = {
                "M3a": "stationarity",
                "M3b": "characteristics",
                "M3c": "elliptic_orbit",
                "M3d": "characteristics",
            }[m["variant"]]
        for key, ref, observed in ot.measurements(case, d):
            yield result(
                case,
                "B.2" if case == "T1" else "A",
                method,
                key,
                ref,
                observed,
                **{k: v for k, v in m.items() if k != "case"},
            )
        if case == "M3" and m["variant"] == "M3d":
            # Resolve the velocity integral independently of the filament on the run grid.
            ref = ot.exact(dict(m, nvpar=1024), d["t"][[0, -1]]).mean(axis=1)
            moment = d["y"][-1].mean(axis=0)
            yield result(
                case,
                "A",
                method,
                "refined_moment_error",
                0,
                np.linalg.norm(moment - ref[1]) / np.linalg.norm(ref[0]),
                reference_nvpar=1024,
            )
        return
    if "model" in m:
        yield from experiment_results(case, d)
        return
    if case == "S1":
        yield from slowing(d)
        return
    if case == "S2":
        yield from invariants(d)
        return
    for i in range(len(d["y"])):
        t, y = cm.trace(d, i)
        # Only trailing NaNs are valid padding. Never silently fit around a failed sample.
        raw = d["y"][i]
        if (
            len(t) < 2
            or not np.isfinite(raw[: len(t)]).all()
            or not np.isnan(raw[len(t) :]).all()
            or not np.all(np.diff(t) > 0)
        ):
            raise ValueError(f"{case} point {i}: invalid samples")
        if case in ("K1", "E1", "Z4") and not np.allclose(np.diff(t), t[1] - t[0], rtol=1e-5):
            raise ValueError("Matrix pencil fits require uniform time sampling")
        if case in ("K1", "E1"):
            kp = np.asarray(m["kpar"]) if "kpar" in m else 1 / float(m["q"])
            kp = float(np.broadcast_to(kp, (len(d["y"]),))[i])
            if case == "K1":
                if "kx" not in d and "te_ti" not in d:
                    raise ValueError("K1 needs a kx or te_ti scan")
                kx = d["kx"][i] if "kx" in d else m.get("kx", kn.K1["kx_tau"])
                tau = d["te_ti"][i] if "te_ti" in d else m.get("tau", 1.0)
                yield from wave(case, t, y, kpar=kp, kx=kx, tau=tau)
            else:
                yield from wave(case, t, y, kpar=kp, kde=d["kde"][i], beta=m["beta"], me=m["me"])
        elif case == "C1":
            if m["background"] != "ii" or m["collisions"] != co.C1_OPS["c1"]:
                raise ValueError("C1 requires ion-only pitch scattering with momentum restoration")
            q, eps, nu = m["q"], d["eps"][i], d["nu"][i]
            decay = co.efold_time(t, y.real, q, eps) * nu
            yield result(
                case,
                "B.1",
                "tau_xcd",
                "tau_d/tau_ii",
                co.tau_xcd(eps, q),
                decay,
                q=q,
                eps=eps,
                nu=nu,
            )
        elif case == "Z4":
            q = d["q"][i]
            kx = float(np.broadcast_to(m["kx"], (len(d["y"]),))[i])
            fit = zg.gam_fit(d, i, m["code"], kx)
            for section, theory in (("B.1", zg.gam_explicit), ("B.2", zg.gam_implicit)):
                yield from poles(case, section, theory.__name__, theory(q, 1, kx), fit, q=q, kx=kx)
        elif case in ("Z1", "Z2", "Z3"):
            defaults = getattr(zg, case)
            q = m.get("q", defaults["q"])
            eps = d["eps"][i] if case == "Z1" else m.get("eps", defaults["eps"])
            value = zg.fit_residual(t, y.real)
            if case == "Z3":
                kappa = d["kappa"][i]
                yield result(
                    case,
                    "B.1",
                    "residual_shaping",
                    "residual",
                    zg.residual_shaping(q, eps, kappa),
                    value,
                    q=q,
                    eps=eps,
                    kappa=kappa,
                )
                continue
            kx = d["kx"][i] if case == "Z2" else np.broadcast_to(m["kx"], (len(d["y"]),))[i]
            start = zg.INIT_OF[m["code"]]
            if case == "Z1":
                yield result(
                    case,
                    "B.1",
                    "residual_long",
                    "residual",
                    zg.residual_long(q, eps),
                    value,
                    q=q,
                    eps=eps,
                    kx=kx,
                )
            orbit = zg.residual_orbit(kx / np.sqrt(2), q, eps)[start]
            yield result(
                case,
                "B.2",
                "residual_orbit",
                "residual",
                orbit,
                value,
                q=q,
                eps=eps,
                kx=kx,
                start=start,
            )
        else:
            raise ValueError(f"Unknown case {case}")


def fit_mode(point, t, signals, start, target):
    """Fit poles first, then identify the branch and recover all complex residues."""
    selected = t >= start
    if np.count_nonzero(selected) < 32 or start < t[0]:
        raise ValueError("Insufficient fit window")
    values = signals[selected]
    time = t[selected] - t[selected][0]
    channel = {"E2": 2 if point.beta >= 1 else 0, "E1": 1, "E3": 1}.get(point.case, 0)
    y = values[:, channel]
    if np.all(y == y[0]) or abs(target.real) * time[1] >= np.pi:
        raise ValueError("Stationary or undersampled wave")
    roots, coeff = cm.matrix_pencil(values, time[1], 12 if point.case == "K3" else 8)
    amplitudes = coeff[:, channel]
    # Reject negligible SVD poles. Do not force the fitted sign or damping.
    resolved = abs(amplitudes) > 1e-5 * np.max(abs(amplitudes))
    if point.case == "E2" and point.beta >= 1:
        # The compressive branch is nonpropagating. A weak shear wave can
        # be closer to the continuum root when compression is overdamped.
        resolved &= abs(roots.real) * time[-1] < 0.1
    if not np.isfinite(roots).all() or not resolved.any():
        raise ValueError("No resolved pole")
    index = np.argmin(np.where(resolved, abs(roots - target), np.inf))
    basis = np.exp(-1j * np.outer(time, roots))
    residual = np.linalg.norm(y - basis @ coeff[:, channel]) / np.linalg.norm(y)
    return roots[index], coeff[index], float(residual)


def mode_results(d):
    m = d["meta"]
    point = wt.Model(**m["model"])
    case = point.case
    t, signals = d["t"], d["signals"]
    if m.get("t_rec") is not None and t[-1] >= m["t_rec"]:
        raise ValueError("Trace includes velocity-grid recurrence")
    if np.all(signals == signals[0]):
        raise ValueError("Stationary trace")
    if m["channels"] != point.channels or signals.shape != (len(t), len(point.channels)):
        raise ValueError("Incorrect channel layout")
    if case == "C2":
        ref = wt.pitch_trace(point, t)
        for channel, errors in zip(point.channels, (signals - ref).T, strict=True):
            yield result(
                case,
                "B.2",
                "Legendre_Volterra",
                channel + "_max_error",
                0,
                np.max(abs(errors)),
                nu=point.nu,
                k=point.k,
            )
        return
    target = wt.frequency(point)
    ref = wt.polarization(point, target)
    w, fit, residual = fit_mode(point, t, signals, m["fit_start"], target)
    inputs = dict(
        k=point.k, beta=point.beta, fit_start=m["fit_start"], fit_end=t[-1], fit_residual=residual
    )
    if case == "K4":
        inputs["a"] = point.species[0][-1] * point.k
    yield from poles(
        case, "B.2", "dispersion", (target.real, target.imag), (w.real, w.imag), **inputs
    )
    pivot = int(np.argmax(abs(ref[: len(point.fields)])))
    if abs(fit[pivot]) < 1e-12 * np.max(abs(fit)):
        raise ValueError("Unresolved field for polarization")
    ref = ref / ref[pivot]
    fit = fit / fit[pivot]
    channels = point.channels
    for species in range(len(point.species)):
        density = channels.index(f"density_{species}")
        temp = channels.index(f"Tperp_{species}")
        channels.append(f"Pperp_{species}")
        ref = np.append(ref, ref[density] + ref[temp])
        fit = np.append(fit, fit[density] + fit[temp])
    if point.beta:
        # GKW's normalized vector potential enters chi as -2 v_parallel A_parallel.
        channels.append("Epar")
        ref = np.append(ref, 1j * (2 * target * ref[1] - ref[0]))
        fit = np.append(fit, 1j * (2 * w * fit[1] - fit[0]))
    for i, name in enumerate(channels):
        if i == pivot:
            continue
        for part in ("real", "imag"):
            yield result(
                case,
                "B.2",
                "polarization",
                f"{name}/{channels[pivot]}.{part}",
                getattr(ref[i], part),
                getattr(fit[i], part),
                **inputs,
            )
    if not point.beta and target.imag > 1e-7 and "final_f" in d:
        vp, y = d["vp"][:, None], d["yperp"][None, :]
        fm = np.exp(-(vp**2) - y) / np.pi**1.5
        exact = wt.distribution(point, target, vp, y)
        # Compare the entire final state, including any initial-value transient.
        measured = d["final_f"] / (signals[-1, pivot] * fm)
        weight = d["weights"] * fm
        for i, error in enumerate(measured - exact):
            norm = np.sum(weight * abs(exact[i]) ** 2)
            yield result(
                case,
                "B.2",
                "eigenfunction",
                f"relative_L2_{i}",
                0,
                np.sqrt(np.sum(weight * abs(error) ** 2) / norm),
                **inputs,
            )


def nonlinear_results(d, point):
    m, time, signal = d["meta"], d["t"], d["signals"]
    if signal.shape != (2, len(time), 5, 2) or np.all(signal == signal[:, :1]):
        raise ValueError("N1 requires both amplitudes and five modes")
    if tuple(map(tuple, m["modes"])) != wt.COLLISION_MODES:
        raise ValueError("Unexpected N1 wavevectors")
    ideal = wt.collision_modes(point, time, m["amplitude"])
    for i, order in enumerate((1, 1, 2, 3, 3)):
        for j, field in enumerate(("phi", "psi")):
            name = f"{field}_{i}"
            target = ideal[:, i, j]
            peak = np.argmax(abs(target))
            if peak == 0:
                peak = np.argmax(abs(ideal[:, i, 1]))
            inputs = dict(mode=m["modes"][i], amplitude=m["amplitude"], t=time[peak])
            for part in ("real", "imag"):
                yield result(
                    "N1",
                    "B.1",
                    "RMHD",
                    name + "." + part,
                    getattr(target[peak], part),
                    getattr(signal[0, peak, i, j], part),
                    **inputs,
                )
            yield result(
                "N1",
                "B.1",
                "RMHD",
                name + "_max_error",
                0,
                np.max(abs(signal[0, :, i, j] - target)),
                **inputs,
            )
            if np.any(target):
                norms = np.linalg.norm(signal[:, :, i, j], axis=1)
                yield result(
                    "N1",
                    "B.1",
                    "amplitude_scaling",
                    name + "_power",
                    order,
                    np.log2(norms[0] / norms[1]),
                    **inputs,
                )


def threshold_results(drives, rates, critical):
    """Local sign-changing interpolation. Never extrapolate a marginal point."""
    if (
        not np.all(np.diff(drives) > 0)
        or not np.all(np.diff(rates) > 0)
        or not rates[0] <= 0 <= rates[-1]
    ):
        raise ValueError("K4 needs a monotone bracket around zero growth")
    estimate = np.interp(0, rates, drives)
    yield result("K4", "B.1", "pure_ITG", "critical_a", critical, estimate)
    yield result("K4", "B.1", "pure_ITG", "fractional_shift", 0, estimate / critical - 1)


def experiment_results(case, d):
    m = d["meta"]
    point = wt.Model(**m["model"])
    t = d["t"]
    if (
        case != point.case
        or t.ndim != 1
        or len(t) < 2
        or t[0] != 0
        or t[1] <= 0
        or not np.allclose(np.diff(t), t[1], rtol=1e-8, atol=0)
        or not np.isfinite(d["signals"]).all()
        or np.all(d["signals"] == 0)
    ):
        raise ValueError("Invalid wave trace or case mismatch")
    if case == "N1":
        yield from nonlinear_results(d, point)
    elif "scan" in m:
        if case != "K4" or len(m["scan"]) != len(d["signals"]) or len(m["scan"]) < 2:
            raise ValueError("Invalid K4 scan")
        drives, rates, frequencies = [], [], []
        for i, meta in enumerate(m["scan"]):
            sample = wt.Model(**meta["model"])
            if (
                sample.case != case
                or sample.k != point.k
                or sample.adiabatic != point.adiabatic
                or sample.beta
                or sample.drift
                or sample.nu
                or len(sample.species) != 1
                or tuple(sample.species[0][:-1]) != (1, 1, 1, 1, 0)
            ):
                raise ValueError("Only the K4 temperature gradient may vary")
            trace = dict(d, meta=meta, signals=d["signals"][i])
            if "final_f" in d:
                trace["final_f"] = d["final_f"][i]
            rows = list(mode_results(trace))
            yield from rows
            drives.append(rows[1]["inputs"]["a"])
            rates.append(rows[1]["measured"])
            frequencies.append(rows[0]["measured"])
        zc, ac = wt.marginal(point.k, 1 / point.adiabatic)
        yield from threshold_results(drives, rates, ac)
        yield result(
            "K4", "B.1", "pure_ITG", "critical_omega", zc, np.interp(0, rates, frequencies)
        )
    else:
        yield from mode_results(d)


def run_wave(args, *, substeps=None):
    from verification import wave_run

    nvpar = args.nvpar if args.nvpar is not None else {"K3": 144, "N1": 32}.get(args.case, 128)
    if args.nu is not None and args.case != "C2":
        raise ValueError("--nu applies only to C2")
    if args.amplitude is not None and args.case != "N1":
        raise ValueError("--amplitude applies only to N1")
    if (
        args.ns < 8
        or nvpar < 4
        or args.nmu < 2
        or not 0 < args.safety <= 1
        or not np.isfinite(args.strength)
        or args.strength < 0
    ):
        raise ValueError("Invalid grid, damping or timestep safety")
    grid = dict(ns=args.ns, nvpar=nvpar, nmu=args.nmu, vpmax=4.0)
    config = dict(
        k=args.kperp, te=args.te, me=args.me, beta=args.beta, nu=0.1 if args.nu is None else args.nu
    )
    options = (grid, args.damping, args.strength, args.safety)
    if args.threshold:
        if args.case != "K4" or args.drive is not None:
            raise ValueError("--threshold selects the K4 drives automatically")
        traces = [
            wave_run.run(wt.model("K4", drive=f, **config), *options, substeps=substeps)
            for f in (0.9, 0.97, 1.0, 1.03, 1.1)
        ]
        data = dict(traces[2], meta=dict(traces[2]["meta"], scan=[d["meta"] for d in traces]))
        for key in ("signals", "final_f"):
            data[key] = np.stack([d[key] for d in traces])
        return data
    point = wt.model(args.case, drive=args.drive, **config)
    if args.case == "N1":
        return wave_run.collide(
            point, *options, 8.0 if args.amplitude is None else args.amplitude, substeps=substeps
        )
    return wave_run.run(point, *options, substeps=substeps)


def slab_results(ns, strength):
    from verification.sbp_slab import check, recurrence

    if ns < 10 or strength < 0 or not np.isfinite(strength):
        raise ValueError("The interior speed probe needs ns >= 10 and finite nonnegative strength")
    for row in check(ns, strength):
        yield result("slab", "A", "two_speed", "c", row["c"], row["measured_c"], ns=ns)
        loss = 2 * strength * ns * np.sin(np.pi / ns) ** 6
        yield result(
            "slab",
            "C",
            "initial_rate",
            "loss_per_transit",
            loss,
            row["initial_loss"],
            ns=ns,
            strength=strength,
            c=row["c"],
        )
    (row,) = recurrence(ns, strengths=(strength,), steps=max(128, 2 * ns))
    for key, target in (
        ("half_carrier", 0),
        ("half_error", 0),
        ("returned", 1),
        ("error", 0),
        ("loss", 0),
    ):
        yield result(
            "recurrence", "A", "ideal_return", key, target, row[key], ns=ns, strength=strength
        )
    yield result(
        "recurrence",
        "C",
        "asymptotic_loss",
        "loss",
        row["leading_loss"],
        row["loss"],
        ns=ns,
        strength=strength,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    read = sub.add_parser("score")
    read.add_argument(
        "case", choices=[*wt.CASES, *ot.CASES, "Z1", "Z2", "Z3", "Z4", "C1", "S1", "S2"]
    )
    read.add_argument("trace", type=Path)
    slab = sub.add_parser("slab")
    slab.add_argument("--ns", type=int, default=36)
    slab.add_argument("--strength", type=float, default=0.1)
    orbit = sub.add_parser("orbit", argument_default=argparse.SUPPRESS)
    orbit.add_argument("case", choices=ot.CASES)
    orbit.add_argument("--closure", choices=["native", "sbp_4_2_linked"])
    orbit.add_argument("--damping", choices=["curvature", "upwind"])
    for key in ("ns", "nvpar", "nmu", "substeps", "blocks", "iy", "harmonic", "bounces"):
        orbit.add_argument("--" + key, type=int)
    for key in ("vpmax", "strength", "pitch"):
        orbit.add_argument("--" + key, type=float)
    for key in ("direction", "shear", "field-sign"):
        orbit.add_argument("--" + key, type=int, choices=[-1, 1])
    orbit.add_argument("--branch", choices=["slow", "fast"])
    orbit.add_argument("--samples-per-block", type=int, help="P3/P4 flux sampling per block")
    orbit.add_argument("--charge", type=int)
    orbit.add_argument("--temperature", type=float)
    orbit.add_argument("--drift", choices=ot.DRIFTS)
    orbit.add_argument("--profile", choices=["maxwell", "temperature", "polynomial", "shell"])
    orbit.add_argument("--variant", choices=ot.M3_VARIANTS)
    orbit.add_argument("--geometry", choices=["circ", "miller"])
    orbit.add_argument("--save", type=Path, default=None)
    run = sub.add_parser("wave")
    run.add_argument("case", choices=wt.CASES)
    run.add_argument("--ns", type=int, default=32)
    run.add_argument("--nvpar", type=int)
    run.add_argument("--nmu", type=int, default=16)
    run.add_argument("--kperp", type=float, help="k_perp rho_ref")
    run.add_argument("--me", type=float, help="electron/reference mass ratio")
    run.add_argument("--te", type=float, help="T_e / T_i")
    run.add_argument("--beta", type=float)
    run.add_argument("--drive", type=float, help="K4/K6 threshold multiple, K5 R/L_n, K7 R/L_T")
    run.add_argument("--threshold", action="store_true", help="K4 marginal scan")
    run.add_argument("--nu", type=float, help="C2 self pitch coefficient")
    run.add_argument("--amplitude", type=float, help="N1 primary phi coefficient")
    run.add_argument("--safety", type=float, default=0.75, help="fraction of RK4 stability limit")
    run.add_argument("--strength", type=float, default=0.1)
    run.add_argument("--damping", choices=["upwind", "curvature"], default="upwind")
    run.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.action != "score":
        from gyaradax.core.jax_config import enable_x64

        enable_x64()
    if args.action == "slab":
        rows = list(slab_results(args.ns, args.strength))
        meta = dict(
            code="gyaradax",
            parallel_closure="sbp_4_2_linked",
            sbp_damping="upwind",
            disp_par=args.strength,
            ns=args.ns,
            nvpar=2,
            nmu=4,
            sidebands=10,
            steps_per_half=max(128, 2 * args.ns),
        )
    elif args.action in ("wave", "orbit"):
        if args.action == "orbit":
            from verification.orbit_run import run as run_orbit

            data = run_orbit(**{k: v for k, v in vars(args).items() if k not in ("action", "save")})
        else:
            data = run_wave(args)
        if args.save:
            cm.save_npz(args.save.resolve(), **data)
    else:
        data = cm.load_npz(args.trace)
    if args.action != "slab":
        rows = list(score(args.case, data))
        meta = data["meta"]
    if not rows:
        raise ValueError("No scan points")
    print(json.dumps(dict(meta=meta, results=rows), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
