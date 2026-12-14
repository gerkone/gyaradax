"""Four-code collision diagnostics with the original finite-interval conventions."""

import numpy as np

from verification import collisions as co
from verification import common as cm
from verification.reports import Score, convergence, load


def c1_trace(code, case, tag=""):
    required = {"disp_par": 0.0} if code in ("gyaradax", "GKW") else {}
    if code == "gyaradax":
        required.update(background="all" if tag == "_bgall" else "ii", collisions=co.C1_OPS[case])
    return load(co.GROUP, code, case, tag, **required)


def decay(data, i, code):
    """Reject divergent traces before measuring the last smoothed threshold crossing."""
    t, y = cm.trace(data, i)
    if np.any(abs(y.real) >= 10) or t[-1] <= 6 * np.pi:
        return np.nan
    return co.efold_time(t, y.real, co.C1["q"], data["eps"][i]) * data["nu"][i]


def decay_times(data):
    return np.array([decay(data, i, data["meta"]["code"]) for i in range(len(data["eps"]))])


def c1_scan(case):
    base = {c: c1_trace(c, case) for c in cm.CODES}
    times = {c: decay_times(d) for c, d in base.items() if d is not None}
    rows = []
    for code, d in base.items():
        for e, nu in co.c1_points("base"):
            value = None
            if d is not None:
                sel = np.isclose(d["eps"], e) & np.isclose(d["nu"], nu)
                if sel.any():
                    value = times[code][sel][0]
            rows.append(Score(code, f"eps={e} nu={nu:g}", value, co.tau_xcd(e, co.C1["q"]),
                              0.15 if e < 0.15 else 0.25, case == "c1"))
    bg = c1_trace("gyaradax", case, "_bgall")
    return base, times, rows, None if bg is None else decay_times(bg)


def backgrounds(data):
    meta = data["meta"]
    bg = [(meta["gamma"], 1.0, 1.0)]
    if "gamma_ie" in meta:
        me = co.ELECTRON_MASS_DEUTERIUM
        bg.append((meta["gamma_ie"], 1 / me, np.sqrt(me)))
    return bg


def identity(data):
    """Compare the interpolated derivative with cylindrical velocity quadrature."""
    vp, vperp = data["vpar"][:, None], data["vperp"][None, :]
    nus = co.nu_s_sum(np.sqrt(vp**2 + vperp**2), backgrounds(data))
    rhs = np.array([-(vperp * f * nus * vp).sum() / (vperp * f).sum() for f in data["f"]])
    lhs = np.interp(data["t_f"], data["t"], np.gradient(data["u"], data["t"]))
    return data["t_f"], lhs, rhs


def s1_scores(code, grid, data):
    if data is None:
        return [Score(code, grid, None, np.nan, 0.01)]
    t, u = data["t"], data["u"]
    if t[0] != 0 or not np.all(np.diff(t) > 0):
        raise ValueError("S1 needs increasing times starting at zero")
    # Compare secants over the first output interval. The instantaneous slope
    # at prescribed u0 in theory.slowing answers a different question.
    ode = co.slowing_down_ode(np.linspace(0, t[1], 50), u[0], data["meta"]["gamma"], backgrounds(data))
    rows = [Score(code, f"{grid} dU/dt(0)", (u[1]-u[0])/t[1], (ode[-1]-ode[0])/t[1], 0.01)]
    tf, lhs, rhs = identity(data)
    for k in range(1, len(tf)-1, max(1, (len(tf)-2)//10)):
        rows.append(Score(code, f"{grid} identity t={tf[k]:g}", lhs[k], rhs[k], 0.02))
    if len(tf) < 3:
        rows.append(Score(code, f"{grid} identity", None, np.nan, 0.02))
    return rows


def collision_convergence(base, s1, fine):
    grids = {c: c1_trace(c, "c1", "_fine") for c in cm.CODES}
    lines = convergence("C1", base, grids, ["eps", "nu"], decay)
    if s1 is None or fine is None or not np.isclose(s1["t"][-1], fine["t"][-1]):
        lines.append("S1 incomplete or unmatched final times")
    else:
        lines.append(f"S1 final mean velocity base {s1['u'][-1]:.5g} fine {fine['u'][-1]:.5g} "
                     f"grids {s1['meta']['grid']} and {fine['meta']['grid']}")
    return lines


S2_LIMITS = {"pitch": (1e-4, None, 1e-3), "test_particle": (1e-4, None, None),
             "conserving": (1e-4, 1e-8, 1e-8)}
RELAXATION_LIMIT = 1e-2


def s2_scores(data):
    """Endpoint changes, distinct from the maximum absolute drift in theory.invariants."""
    rows = []
    for op, limits in S2_LIMITS.items():
        m = data[f"{op}_mom"] if data is not None else None
        for i, name in enumerate(("density", "momentum", "energy")):
            rows.append(Score("gyaradax", f"{op} {name}", None if m is None else m[-1, i],
                              np.nan if m is None else m[0, i], limits[i] or np.nan, limits[i] is not None))
    return rows


def relaxation(data):
    if data is None or not np.isfinite(data["test_particle_dist"][-1]):
        return "incomplete"
    return "pass" if data["test_particle_dist"][-1] < RELAXATION_LIMIT else "FAIL"
