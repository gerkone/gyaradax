"""Figures of the cross-code comparison in docs/validation/crosscode.md.

Run ``python scripts/validation/crosscode.py`` to redraw the figures from the archived JSON.
"""

import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(REPO, "scripts", "validation", "crosscode_results.json")
FIGS = os.path.join(REPO, "docs", "_static", "figs", "crosscode")
CODES = ("GENE", "CGYRO", "GX", "GKW")
DRIFT_TOL = 0.02
FIG_CASES = ("cbc_ad", "cbc_sa", "cbc_ke")
LONG_START = 60.0


def plotted_indices(case, kthrho):
    # the last kinetic mode was still evolving when the runs stopped
    stop = len(kthrho) - 1 if case == "cbc_ke" else len(kthrho)
    return slice(0, stop)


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

    selected = plotted_indices(case, data["kthrho"])
    k = np.asarray(data["kthrho"])[selected]
    ref, oth = data["gyaradax"], data[code]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.6))
    for name, d in (("gyaradax", ref), (code, oth)):
        st = code_style(name)
        drift = _arr(d["drift"])[selected]
        ok = ~(drift > DRIFT_TOL)
        for ax, q in zip(axes[:2], ("gamma", "omega")):
            y = _arr(d[q])[selected]
            ax.plot(k[ok], y[ok], label=name, **st)
            if (~ok).any():
                ax.plot(k[~ok], y[~ok], **{**st, "mfc": "none", "alpha": 0.45})
    for q, ls in (("gamma", "-"), ("omega", "--")):
        reference = _arr(ref[q])[selected]
        comparison = _arr(oth[q])[selected]
        rel = np.full_like(reference, np.nan)
        np.divide(100.0 * (comparison - reference), np.abs(reference), out=rel, where=reference != 0.0)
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
        for i, k in enumerate(data["kthrho"][plotted_indices(case, data["kthrho"])]):
            cells = []
            for c in codes:
                g, w, d = data[c]["gamma"][i], data[c]["omega"][i], data[c]["drift"][i]
                mark = "*" if d is not None and d > DRIFT_TOL else " "
                cells.append(f"{g:7.4f} ({w:6.3f}){mark}" if g is not None else " " * 17)
            print(f"{k:6.3f}  " + "  ".join(cells))
    rerun = cache["kinetic_miller_rerun"]
    mass_check = rerun["electron_mass_check"]
    print(f"\nkinetic Miller rerun on {rerun['stack_revision']} at t = {rerun['t_end']:.1f}")
    print(f"  electron mass: {mass_check['control_mass_ratio']:.7g} (control), {mass_check['test_mass_ratio']:.7g} (test)")
    print("  kthrho  archived   control      test      mass effect   gap after mass change")
    archived = cache["linear"]["cbc_ke"]["gyaradax"]["gamma"]
    selected = plotted_indices("cbc_ke", rerun["kthrho"])
    for k, old, control, test in zip(
        rerun["kthrho"][selected], archived[selected], rerun["stack_gamma"][selected],
        mass_check["gamma"][selected], strict=True,
    ):
        print(
            f"  {k:6.3f}    {old:.4f}    {control:.4f}       {test:.4f}       "
            f"{100 * (test / control - 1):+8.3g}%         {100 * (test / old - 1):+5.1f}%"
        )
    nl = cache["nonlinear"]
    print(f"\nnonlinear Q_i over t = {nl['window'][0]:.1f}-{nl['window'][1]:.1f} R/v_th")
    for c in ("gyaradax", "gyaradax_fine", *CODES):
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

    with open(CACHE, encoding="utf-8") as f:
        cache = json.load(f)
    print_tables(cache)
    os.makedirs(FIGS, exist_ok=True)
    for case, data in cache["linear"].items():
        for code in CODES:
            if code in data and case in FIG_CASES:
                plot_linear(case, data, code)
    for code in CODES:
        plot_nonlinear(cache["nonlinear"], code)


if __name__ == "__main__":
    main()
