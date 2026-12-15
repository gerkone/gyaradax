"""Predeclared absolute error limits from the production RK4 regressions."""

from argparse import Namespace
from dataclasses import dataclass

from verification import orbit_theory as ot
from verification import theory


@dataclass(frozen=True)
class Case:
    name: str
    model: str
    options: dict
    limits: dict


def orbit_case(model, options, limit):
    name = options.get("variant", model)
    if options.get("branch") == "slow":
        name = "P4-slow"
    limits = {"max_relative_l2": limit}
    if model == "P4":
        limits.update(
            opposite_wave_norm=1e-10,
            residual_energy_fraction=1e-4,
            net_outflow_fraction=5e-4,
            energy_balance_defect=5e-4,
        )
    else:
        limits.update(phi_max=1e-10, electron_max=1e-10, ion_sum_max=1e-10)
    if model == "P3":
        limits.update(net_outflow_fraction=0.01, energy_balance_defect=0.01)
    if model in ("P3", "P4"):
        limits.update(interior_balance_defect=5e-4)
    if name in ("M3a", "M3d"):
        limits.update(trapped_power_error=0.05, passing_power_error=0.05)
    if name == "M3d":
        limits.update(refined_moment_error=0.005)
    if name == "T1":
        from verification.orbit_run import configuration

        config = configuration(model, **{k: v for k, v in options.items() if k != "substeps"})
        period = ot.orbit(config)[2]
        limits["separatrix_leakage"] = 0.015
        key = "transit_period" if config["pitch"] > 1 else "bounce_period"
        limits[key] = float(0.02 * period)
    if model == "D2":
        limits.update(density_max_error=0.01)
    if model == "D1":
        limits.update(curvature=1e-6, grad_B=1e-6)
    return Case(name, model, options, limits)


def wave_options(model, ns, nvpar, nmu, *, beta=None, threshold=False):
    return dict(
        case=model,
        ns=ns,
        nvpar=nvpar,
        nmu=nmu,
        kperp=None,
        me=None,
        te=None,
        drive=None,
        nu=None,
        amplitude=None,
        safety=0.75,
        threshold=threshold,
        beta=beta,
        damping="upwind",
        strength=0.1,
    )


def regressions():
    for model, options, limit in (
        ("P1", {"nvpar": 12, "nmu": 4, "substeps": 30}, 0.015),
        ("P2", {"direction": -1, "iy": 2, "shear": -1, "substeps": 12}, 0.07),
        ("P3", {"field_sign": -1, "closure": "native", "substeps": 12}, 0.12),
        ("P4", {"direction": -1, "substeps": 12}, 0.06),
        ("P4", {"branch": "slow", "samples_per_block": 32, "substeps": 32}, 0.06),
        ("D1", {"drift": "gradB", "charge": -2, "temperature": 1.5, "substeps": 6}, 1e-8),
        ("D2", {"substeps": 60}, 1e-7),
        ("D3", {"substeps": 14}, 0.02),
        ("M1", {"profile": "temperature", "substeps": 32}, 0.01),
        ("M2", {"substeps": 48}, 0.16),
        ("M4", {"substeps": 48}, 0.16),
        ("M3", {"variant": "M3a", "ns": 64, "nvpar": 128, "substeps": 32}, 0.06),
        ("M3", {"variant": "M3b", "ns": 192, "nvpar": 512, "substeps": 128}, 1.5),
        ("M3", {"variant": "M3d", "ns": 128, "nvpar": 256, "substeps": 48}, 0.8),
        ("T1", {"ns": 64, "nvpar": 128, "geometry": "miller", "substeps": 54}, 0.68),
    ):
        yield orbit_case(model, options, limit)
    yield Case(
        "K4",
        "K4",
        dict(wave_options("K4", 12, 56, 16), substeps=None),
        dict(omega=0.02, gamma=0.01, relative_L2_0=0.2),
    )


def decide(case, rows):
    """Apply strict bounds to absolute errors, retaining all diagnostics."""
    errors = {r["observable"]: r["absolute_error"] for r in rows}
    checks = [
        dict(observable=k, error=errors[k], limit=v, passed=errors[k] < v)
        for k, v in case.limits.items()
    ]
    if case.name == "M3b":
        first, peak = errors["first_sample_leakage"], errors["separatrix_leakage"]
        checks.append(
            dict(
                observable="0 < first_sample_leakage <= separatrix_leakage",
                first=first,
                peak=peak,
                passed=0 < first <= peak,
            )
        )
    if any(r["observable"] == "return_peak_resolved" and not r["measured"] for r in rows):
        return dict(status="missing", reason="Unresolved return peak", checks=checks)
    status = "diagnostic"
    if checks:
        status = "pass" if all(c["passed"] for c in checks) else "fail"
    return dict(status=status, checks=checks)


def run(case):
    """Produce one trace with the same solver entry points used by the theory CLI."""
    if case.model in ot.CASES:
        from verification.orbit_run import run as orbit

        return orbit(case.model, **case.options)
    from verification.wave_run import run_wave

    args = Namespace(**case.options)
    return run_wave(args, substeps=args.substeps)


def evaluate(case, data):
    rows = list(theory.score(case.model, data))
    if not rows:
        raise ValueError("No measurements")
    return dict(meta=data["meta"], results=rows, limits=case.limits, **decide(case, rows))
