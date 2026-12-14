"""Near-uniform circular K1 and E1 scans, including the GENE slab reference."""

import numpy as np

from verification import common as cm
from verification import electromagnetic as em
from verification import kinetic as kn
from verification.reports import Score, convergence, load

BETAS = (em.ME, 0.1 * em.ME)


def k1_fit(data, i, code):
    """The archive uses the scan mean k_parallel, or unity in GENE slab units."""
    meta = data["meta"]
    if code == "GENE":
        kp = 1.0
    elif "kpar" in meta:
        kp = float(np.mean(meta["kpar"]))
    else:
        kp = 1 / float(meta.get("q", kn.K1["q"]))
    t, y = cm.trace(data, i)
    scaled = t * kp
    if np.count_nonzero((scaled >= 2) & (scaled <= 20)) < 20:
        return np.nan, np.nan
    return kn.fit_wave(scaled, y, 2.0, min(scaled[-1], 20.0))


def k1_scan(case):
    if case == "k1kx":
        key, points = "kx", kn.K1["kx_scan"]
        roots = [kn.iaw_root_kx([points[0], k], 1.0)[-1] for k in points]
    elif case == "k1":
        key, points = "te_ti", kn.K1["tau_scan"]
        roots = [kn.iaw_root(kn.K1["kx_tau"], tau) for tau in points]
    else:
        raise ValueError(case)
    fits, base, fine = {}, {}, {}
    omega, gamma = [], []
    for code in cm.CODES:
        required = {"precision": "fp64"} if code == "gyaradax" else {}
        data = base[code] = load(kn.GROUP, code, case, **required)
        fine[code] = load(kn.GROUP, code, case, "_fine", **required)
        if data is not None:
            fits[code] = data[key], np.array([k1_fit(data, i, code) for i in range(len(data[key]))])
        for x, root in zip(points, roots, strict=True):
            matches = np.flatnonzero(np.isclose(data[key], x)) if data is not None else []
            w, g = fits[code][1][matches[0]] if len(matches) else (None, None)
            omega.append(Score(code, f"{key}={x}", w, root.real, 0.02))
            gamma.append(Score(code, f"{key}={x}", g, root.imag, 0.05))
    return fits, omega, gamma, convergence("K1", base, fine, [key], k1_fit)


def e1_fits(data, beta):
    """Use absolute frequencies at nominal k_parallel=1, including combined reference files."""
    rows = []
    if data is not None:
        betas = data.get("beta", data["meta"].get("beta"))
        for i, b in enumerate(np.broadcast_to(betas, data["kde"].shape)):
            if not np.isclose(float(b), beta, rtol=1e-3, atol=0):
                continue
            t, y = cm.trace(data, i)
            fit = (np.nan, np.nan)
            if np.count_nonzero((t >= 0.12) & (t <= 0.6)) >= 16:
                fit = em.fit_kaw(t, y)
            rows.append((data["kde"][i], *fit))
    return np.asarray(rows).reshape(-1, 3)


def e1_scores(code, beta, fits):
    omega, gamma = [], []
    roots = em.kaw_theory_curve(fits[:, 0], beta)
    for (k, w, g), root in zip(fits, roots, strict=True):
        point = f"beta={beta:.2e} kde={k:.3f}"
        omega.append(Score(code, point, w, root.real, 0.002))
        gamma.append(Score(code, point, g, root.imag, 0.10, abs(root.imag) / root.real >= 1e-3))
    # Reference files have their own sampling. Only the two drivers define a fixed scan.
    if code in ("gyaradax", "GKW"):
        expected = (em.E1 if code == "gyaradax" else em.GKW_E1)["kde"]
        missing = [k for k in expected if not np.any(np.isclose(k, fits[:, 0]))]
    else:
        missing = [] if len(fits) else [None]
    for k in missing:
        label = f"beta={beta:.2e}" + ("" if k is None else f" kde={k:.3f}")
        omega.append(Score(code, label, None, np.nan, 0.002))
        gamma.append(Score(code, label, None, np.nan, 0.10))
    return omega, gamma


def e1_scan():
    fits, omega, gamma, lines = {}, [], [], []
    for code in cm.CODES:
        grids = {"gyaradax": ("base", "conv", "fine"), "GKW": ("conv",)}.get(code, ("base", "fine"))
        for beta in BETAS:
            for grid in grids:
                driver = code in ("gyaradax", "GKW")
                tag = em.trace_tag(beta, grid) if driver else ("_fine" if grid == "fine" else "")
                data = load(em.GROUP, code, "e1", tag)
                if driver and data is not None and not np.isclose(
                    data["meta"]["beta"], beta, rtol=1e-3, atol=0
                ):
                    raise ValueError(f"{code} E1 beta disagrees with {tag}")
                f = e1_fits(data, beta)
                if grid == ("conv" if driver else "base"):
                    fits[code, beta] = f
                    w, g = e1_scores(code, beta, f)
                    omega.extend(w)
                    gamma.extend(g)
                if code == "GKW" or (not driver and grid == "base"):
                    continue
                label = f"{code} {grid} beta={beta:.3e}"
                if not len(f):
                    lines.append(f"{label} incomplete")
                    continue
                for (k, w, g), root in zip(f, em.kaw_theory_curve(f[:, 0], beta), strict=True):
                    if grid == "fine" or np.any(np.isclose(k, em.E1["kde_fine"], rtol=0.05)):
                        lines.append(f"{label} kde={k:.3f} omega/theory-1 {w/root.real-1:+.2e} "
                                     f"gamma {g:.5f} (theory {root.imag:.5f}) grid {data['meta'].get('grid')}")
    return fits, omega, gamma, lines
