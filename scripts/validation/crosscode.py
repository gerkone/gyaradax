"""Figures of the cross-code comparison in docs/validation/crosscode.md.

With ``CROSSCODE_RUNS`` set to the directory of the matched runs, every code's output is read
through ``gyaradax.interop`` (the cross-code translation layer, its own pull request), converted
to gyaradax units and stored in ``scripts/validation/crosscode_results.json``. The figures in
``docs/_static/figs/crosscode/`` are drawn from that file, so without ``CROSSCODE_RUNS`` the
script only redraws them and needs no other code.

Usage::

    python scripts/validation/crosscode.py
    CROSSCODE_RUNS=/path/to/runs python scripts/validation/crosscode.py
"""

import glob
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(REPO, "scripts", "validation", "crosscode_results.json")
FIGS = os.path.join(REPO, "docs", "_static", "figs", "crosscode")
RUNS = os.environ.get("CROSSCODE_RUNS", "")
CODES = ("GENE", "CGYRO", "GX", "GKW")
# fraction of each trace used for averages and convergence checks
WINDOW = 0.3
# linear points whose growth rate still moves by more than this over the window are marked
DRIFT_TOL = 0.02

# run directories under $CROSSCODE_RUNS; for one ky, a later pattern replaces an earlier one
LINEAR = {
    "cbc_ad": {
        "gyaradax": ["gyaradax/out"],
        "GKW": ["gkw2"],
        "CGYRO": ["cgyro2/ky*", "cgyro_res/v48/ky*"],
        "GENE": ["gene/ky*", "gene_long/ky*"],
        "GX": ["gx/cbc_ad.out.nc"],
    },
    "cbc_sa": {
        "gyaradax": ["gyaradax/out"],
        "GKW": ["gkw"],
        "GENE": ["gene/ky*", "gene_long/ky*"],
        "GX": ["gx/cbc_sa.out.nc"],
    },
    "cbc_ke": {
        "gyaradax": ["gyx_conv/dp01_np4_s64_v64/out"],
        "GKW": ["gyx_conv/gkw_dp01_np4_s64_v64"],
        "CGYRO": ["cgyro_nr/ky*_nr8_xi48"],
        "GENE": ["gene/ky*", "gene_long/ky*"],
        "GX": ["gx/cbc_ke.out.nc"],
    },
    "cbc_ke_std": {
        "gyaradax": ["gyaradax2/out"],
        "GKW": ["gkw2"],
        "CGYRO": ["cgyro/ky*"],
    },
}
# run directory of a case when it differs from the case name
CASE_DIR = {"cbc_ke_std": "cbc_ke"}
NONLINEAR = {
    "case": "cbc_nl",
    "gyaradax": "gyaradax/out",
    "GKW": "gkw",
    "CGYRO": "cgyro",
    "GENE": "gene",
    "GX": "gx/cyclone.out.nc",
    "gyaradax_fine": "gyaradax_fine/out",
}
# cases with figures; cbc_ke_std is table only
FIG_CASES = ("cbc_ad", "cbc_sa", "cbc_ke")
# start of the longer averaging window of the nonlinear case, after the initial burst in every code
LONG_START = 60.0


def _window(t, frac=WINDOW, t_end=None):
    t = np.asarray(t, dtype=float)
    t1 = t[-1] if t_end is None else t_end
    return (t >= t1 * (1.0 - frac)) & (t <= t1 + 1e-9)


def _drift(t, g):
    # largest excursion of the growth rate over the window, relative to its mean
    if t is None or g is None or len(t) < 4:
        return None
    sel = _window(t)
    g = np.asarray(g, dtype=float)[sel]
    g = g[np.isfinite(g)]
    if len(g) < 2 or np.mean(g) == 0:
        return None
    return float((g.max() - g.min()) / abs(g.mean()))


def _read_linear(code, path):
    """List of (ky, gamma, omega, drift) in gyaradax units from one run."""
    from gyaradax.interop import gene, gkw, gx, run
    from gyaradax.interop.cgyro import input as cgyro

    if code == "gyaradax":
        # growth rate from growth.npz (amplitude ratio, as gkw growth.dat), frequency from the final eigenvalue
        r = run.read_output(path)
        w = run.read_output(path, frequencies=True).final()["omega"]
        g = r.final()["gamma"]
        return [(k, g[i], w[i], _drift(r.time, r.gamma[:, i])) for i, k in enumerate(r.ky)]
    if code == "GKW":
        r = gkw.read_output(path)
        f = r.final()
        return [
            (k, f["gamma"][i], f["omega"][i], _drift(r.time, r.gamma[:, i]))
            for i, k in enumerate(r.ky)
        ]
    if code == "GX":
        r = gx.read_output(path).to_gkw()
        # gx test-suite convention: mean over the second half of the run
        sel = r.time >= r.time[-1] / 2
        g, w = r.gamma[sel].mean(0), r.omega[sel].mean(0)
        return [(k, g[i], w[i], _drift(r.time, r.gamma[:, i])) for i, k in enumerate(r.ky)]
    if code == "CGYRO":
        if not os.path.exists(os.path.join(path, "out.cgyro.freq")):
            return []
        r = cgyro.read_output(path).to_gkw()
        f = r.final()
        return [
            (k, f["gamma"][i], f["omega"][i], _drift(r.time, r.gamma[:, i]))
            for i, k in enumerate(r.ky)
        ]
    if code == "GENE":
        if (
            not os.path.exists(os.path.join(path, "omega.dat"))
            or os.path.getsize(os.path.join(path, "omega.dat")) == 0
        ):
            return []
        r = gene.read_output(path)
        if r.gamma is None or r.gamma[-1][0] == 0:
            return []
        r = r.to_gkw()
        f = r.final()
        return [(k, f["gamma"][i], f["omega"][i], None) for i, k in enumerate(r.ky)]
    raise ValueError(code)


def collect_linear(case):
    case_dir = CASE_DIR.get(case, case)
    meta = json.load(open(os.path.join(RUNS, case_dir, "meta.json")))
    kth = np.asarray(meta["kthrho"])
    out = {"kthrho": kth.tolist()}
    for code, patterns in LINEAR[case].items():
        rows = {}
        for pat in patterns:
            for path in sorted(glob.glob(os.path.join(RUNS, case_dir, pat))):
                for k, g, w, d in _read_linear(code, path):
                    i = int(np.argmin(abs(kth - k)))
                    if abs(kth[i] - k) < 1e-3 * kth[i]:
                        rows[i] = (float(g), float(w), d)
        n = len(kth)
        out[code] = {
            "gamma": [rows[i][0] if i in rows else None for i in range(n)],
            "omega": [rows[i][1] if i in rows else None for i in range(n)],
            "drift": [rows[i][2] if i in rows else None for i in range(n)],
        }
    return out


def _read_flux(code, path):
    """(t, Q_i) in gyaradax units."""
    from gyaradax.interop import gene, gkw, gx, run
    from gyaradax.interop.cgyro import input as cgyro

    if code == "gyaradax":
        r = run.read_output(path)
    elif code == "GKW":
        r = gkw.read_output(path)
    elif code == "GX":
        r = gx.read_output(path).to_gkw()
    elif code == "CGYRO":
        r = cgyro.read_output(path).to_gkw()
    elif code == "GENE":
        r = gene.read_output(path).to_gkw()
    else:
        raise ValueError(code)
    return np.asarray(r.time, dtype=float), np.asarray(r.heat_flux, dtype=float)[:, 0]


def collect_nonlinear():
    case = NONLINEAR["case"]
    meta = json.load(open(os.path.join(RUNS, case, "meta.json")))
    t_end = float(meta["t_end_gkw"])
    out = {"t_end": t_end, "window": [t_end * (1.0 - WINDOW), t_end]}
    for code, rel in NONLINEAR.items():
        path = os.path.join(RUNS, case, rel)
        if code == "case" or not os.path.exists(path):
            continue
        try:
            t, q = _read_flux(code.split("_")[0], path)
        except (FileNotFoundError, ValueError, IndexError) as e:
            print(f"{code}: no flux trace ({e}); skipped")
            continue
        sel = _window(t, t_end=t_end)
        if t[-1] < t_end * 0.999:
            print(f"{code}: run ends at t = {t[-1]:.1f}, before {t_end:.1f}; skipped")
            continue
        qw, tw = q[sel], t[sel]
        half = tw < tw.mean()
        out[code] = {
            "t": t[t <= t_end * 1.2].tolist(),
            "q": q[t <= t_end * 1.2].tolist(),
            "mean": float(qw.mean()),
            "std": float(qw.std()),
            # first and second half of the window, to check that the flux stopped growing
            "halves": [float(qw[half].mean()), float(qw[~half].mean())],
            "mean_long": float(q[(t >= LONG_START) & (t <= t_end + 1e-9)].mean()),
            "std_long": float(q[(t >= LONG_START) & (t <= t_end + 1e-9)].std()),
        }
    return out


def code_style(code):
    """Marker style of each code: gyaradax filled blue circles, the reference codes open markers."""
    from gyaradax.diagnostics.plot_utils import JAX_COLORS

    open_marker = dict(mfc="none", ms=7, mew=1.3, ls="none", zorder=5)
    return {
        "gyaradax": dict(
            marker="o", color=JAX_COLORS["blue"], mfc=JAX_COLORS["blue"], ms=6, ls="none", zorder=6
        ),
        "GKW": dict(marker="s", color=JAX_COLORS["red"], **open_marker),
        "CGYRO": dict(marker="^", color=JAX_COLORS["green"], **open_marker),
        "GENE": dict(marker="D", color=JAX_COLORS["purple"], **open_marker),
        "GX": dict(marker="v", color=JAX_COLORS["cyan"], **open_marker),
    }[code]


def _arr(v):
    return np.array([np.nan if x is None else x for x in v], dtype=float)


def plot_linear(case, data, code):
    import matplotlib.pyplot as plt

    k = np.asarray(data["kthrho"])
    ref, oth = data["gyaradax"], data[code]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.6))
    for name, d in (("gyaradax", ref), (code, oth)):
        st = code_style(name)
        drift = _arr([np.nan if x is None else x for x in d["drift"]])
        ok = ~(drift > DRIFT_TOL)
        for ax, q in zip(axes[:2], ("gamma", "omega")):
            y = _arr(d[q])
            ax.plot(k[ok], y[ok], label=name, **st)
            if (~ok).any():
                ax.plot(k[~ok], y[~ok], **{**st, "mfc": "none", "alpha": 0.45})
    for q, ls in (("gamma", "-"), ("omega", "--")):
        rel = 100.0 * (_arr(oth[q]) - _arr(ref[q])) / np.abs(_arr(ref[q]))
        axes[2].plot(
            k,
            rel,
            ls,
            marker=code_style(code)["marker"],
            color=code_style(code)["color"],
            mfc="none",
            lw=1.2,
            label=r"$\gamma$" if q == "gamma" else r"$\omega$",
        )
    axes[2].axhline(0.0, color="k", lw=0.6)
    axes[0].set_ylabel(r"$\gamma\ [v_{th}/R]$")
    axes[1].set_ylabel(r"$\omega\ [v_{th}/R]$")
    axes[2].set_ylabel(f"{code} - gyaradax [%]")
    for ax in axes:
        ax.set_xlabel(r"$k_\theta\rho$")
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, f"{case}_{code.lower()}.png"), dpi=130)
    plt.close(fig)


def plot_nonlinear(data, code):
    import matplotlib.pyplot as plt

    t0, t1 = data["window"]
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.axvspan(t0, t1, color="0.9", zorder=0)
    for name in ("gyaradax", code):
        d = data[name]
        c = code_style(name)["color"]
        ax.plot(d["t"], d["q"], color=c, lw=1.2 if name == "gyaradax" else 1.0, label=name)
        ax.hlines(d["mean"], t0, t1, color=c, lw=2.0, ls="--")
    ax.set_xlim(0, t1 * 1.02)
    ax.set_xlabel(r"$t\ [R/v_{th}]$")
    ax.set_ylabel(r"$Q_i\ [\mathrm{gyaradax}]$")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, f"cbc_nl_{code.lower()}.png"), dpi=130)
    plt.close(fig)


def print_tables(cache):
    for case, data in cache["linear"].items():
        print(
            f"\n{case}: gamma (omega), * = growth rate still moving by more than {100 * DRIFT_TOL:.0f}%"
        )
        codes = ["gyaradax"] + [c for c in CODES if c in data]
        print("kthrho  " + "  ".join(f"{c:>17s}" for c in codes))
        for i, k in enumerate(data["kthrho"]):
            cells = []
            for c in codes:
                g, w, d = data[c]["gamma"][i], data[c]["omega"][i], data[c]["drift"][i]
                mark = "*" if d is not None and d > DRIFT_TOL else " "
                cells.append(f"{g:7.4f} ({w:6.3f}){mark}" if g is not None else " " * 17)
            print(f"{k:6.3f}  " + "  ".join(cells))
    nl = cache.get("nonlinear", {})
    if nl:
        print(f"\nnonlinear Q_i over t = {nl['window'][0]:.1f}-{nl['window'][1]:.1f} R/v_th")
        for c in ["gyaradax", "gyaradax_fine", *CODES]:
            if c in nl:
                d = nl[c]
                h = d["halves"]
                print(
                    f"  {c:13s} {d['mean']:6.2f} +- {d['std']:5.2f}  halves {h[0]:6.2f} {h[1]:6.2f}"
                    f"  from t = {LONG_START:.0f}: {d['mean_long']:6.2f} +- {d['std_long']:5.2f}"
                )


def main():
    import matplotlib

    matplotlib.use("Agg")
    from gyaradax.diagnostics import plot_utils  # noqa: F401  (rc style)

    if RUNS:
        cache = {
            "linear": {case: collect_linear(case) for case in LINEAR},
            "nonlinear": collect_nonlinear(),
        }
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        with open(CACHE, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=1)
    with open(CACHE, encoding="utf-8") as f:
        cache = json.load(f)
    print_tables(cache)
    os.makedirs(FIGS, exist_ok=True)
    for case, data in cache["linear"].items():
        for code in CODES:
            if code in data and case in FIG_CASES:
                plot_linear(case, data, code)
    nl = cache.get("nonlinear", {})
    for code in CODES:
        if code in nl and "gyaradax" in nl:
            plot_nonlinear(nl, code)


if __name__ == "__main__":
    main()
