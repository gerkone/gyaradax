"""Flux-surface potential fits for the archived circular and Miller scans."""

from functools import cache

import numpy as np

from verification import common as cm
from verification import zonal_gam as zg
from verification.reports import Score, convergence, load


def scan(case, tag="", codes=cm.CODES):
    return {
        code: load(zg.GROUP, code, case, tag, **({"disp_par": 0.0} if code in ("gyaradax", "GKW") else {}))
        for code in codes
    }


def residual_fit(data, i, code):
    return zg.fit_residual(*zg.real_trace(data, i))


def residual_scan(case):
    key = {"z1": "eps", "z2": "kx", "z3": "kappa"}[case]
    controls = getattr(zg, case.upper())
    points = controls["kx_gkw" if case == "z2" else key]
    base = scan(case)
    fits, errors, rows = {}, {}, []
    # All four initial conditions are returned by one orbit quadrature.
    orbit = cache(zg.residual_orbit)
    q = controls["q"]

    def reference(code, v):
        if case == "z3":
            return zg.residual_shaping(q, controls["eps"], v)
        eps = v if case == "z1" else controls["eps"]
        kx = v if case == "z2" else controls["kx"]
        return orbit(kx / np.sqrt(2), q, eps)[zg.INIT_OF[code]]

    for code, data in base.items():
        x, values = np.array([]), np.array([])
        if data is not None:
            x, values = data[key], zg.residuals(data, key)
            if case == "z2":
                # Keep the first observation where dense and wide scans overlap.
                first = np.sort(np.unique(x.round(6), return_index=True)[1])
                x, values = x[first], values[first]
            fits[code] = (x / np.sqrt(2) if case == "z2" else x), values
        if data is not None and case != "z1":
            errors[code] = 100 * (values / np.array([reference(code, v) for v in x]) - 1)
        for point in points:
            mask = x.round(4) == round(point, 4) if case == "z2" else np.isclose(x, point)
            value = values[mask][0] if mask.any() else None
            v = x[mask][0] if case == "z2" and mask.any() else point
            label = f"{key}={v:.2f}"
            judged = case != "z1" or v <= 0.2
            if case == "z2":
                label = f"krho_i={v / np.sqrt(2):.4f}"
                judged = v / np.sqrt(2) <= 0.5
            rows.append(Score(code, label, value, reference(code, v), 0.05, judged))
    lines = convergence(case.upper(), base, scan(case, "_fine"), [key], residual_fit, points)
    return base, fits, errors, rows, lines


def gam_scan():
    base, fine = scan("z4"), scan("z4", "_fine")
    wide = scan("z4", "_wide", ("gyaradax", "CGYRO"))
    lines = convergence("Z4", base, fine, ["q"], zg.gam_fit)
    for code, label in (("gyaradax", "v_max 3 to 4.5"), ("CGYRO", "E_MAX 8 to 16")):
        lines.extend(convergence(f"Z4 {label}", {code: base[code]}, wide, ["q"], zg.gam_fit))
    # E_MAX=8 misses the resonances at the endpoints. Only E_MAX=16 is judged.
    selected = dict(base, CGYRO=wide["CGYRO"])
    fits, omega, gamma = {}, [], []
    for code, data in selected.items():
        if data is not None:
            qs = data["q"]
            fits[code] = qs, np.array([zg.gam_fit(data, i, code) for i in range(len(qs))])
        for q in zg.Z4["q"]:
            we, ge = zg.gam_explicit(q, 1.0, zg.Z4["kx"])
            j = np.flatnonzero(np.isclose(data["q"], q)) if data is not None else []
            w, g = fits[code][1][j[0]] if len(j) else (None, None)
            omega.append(Score(code, f"q={q:.2f}", w, we, 0.05))
            gamma.append(Score(code, f"q={q:.2f}", g, ge, 0.5))
    return selected, fits, omega, gamma, lines
