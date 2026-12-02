"""Re-score the complete slab and zonal cross-code campaign from its field histories."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import i0e

from e1_slab_pole import slab_pole
from e1_uniform_analysis import envelope_pole, write_rows
from zonal_reference import CASES, elongation


def volterra(k, h):
    """Trapezoid product integration for the normalized Maxwellian launch through t=10."""
    x = np.arange(round(10/h)+1)*h
    g = i0e(k*k/2)
    free = np.exp(-x*x/4)
    memory = -.5*x*free*g/(2-g)
    y = free.copy()
    for j in range(1, len(x)):
        y[j] += h*(memory[j]/2 + np.dot(memory[1:j], y[1:j][::-1]))
    return x, y


def acoustic(directory):
    rows = []
    for k in (.5, 1.):
        x, ref = volterra(k, .0005)
        coarse_x, coarse = volterra(k, .001)
        np.testing.assert_allclose(ref[::2], coarse, atol=6e-8, rtol=0)
        np.testing.assert_allclose(x[::2], coarse_x)
        b = k*k/2
        launch = np.exp(-b/2)/(2-i0e(b))
        for ns in (32, 64):
            for code in ("cgyro", "gyaradax"):
                with np.load(directory/f"slab-{code}-{k:g}-{ns}.npz") as a:
                    t = a["t"]
                    if code == "cgyro":
                        raw = directory / f"slab-cgyro-{k:g}-{ns}"
                        box = float((raw/"out.cgyro.grids").read_text().split()[8])
                        np.testing.assert_allclose(2*np.pi*np.sqrt(2)/box, k, rtol=2e-6)
                        bmag = np.fromfile(raw/"bin.cgyro.geo", dtype="f8").reshape(13, ns)[2]
                        np.testing.assert_allclose(bmag, 1., atol=2e-9, rtol=0)
                    traces = [("cgyro", a["y"])] if code == "cgyro" else zip(a["models"], a["phi"][:, 0]/launch)
                    use = (t > .05) & (t < 10.01)
                    np.testing.assert_allclose(t[use], np.arange(1, 101)*.1, atol=1e-8)
                    for model, signal in traces:
                        error = abs(signal[use] - np.interp(t[use], x, ref))
                        rows.append(dict(k=k, ns=ns, model=model, max_complex_error=error.max(),
                                         t_at_max=t[use][error.argmax()], rms_error=np.mean(error**2)**.5))
    return rows


def oscillation(t, y, start, end):
    mask = (t >= start-1e-8) & (t <= end+1e-8)
    x = t[mask]-start
    def error(v):
        c, a, b, w, g = v
        return c + np.exp(g*x)*(a*np.cos(w*x)+b*np.sin(w*x))-y[mask]
    sol = least_squares(error, [.02, .2, .2, 1.76, -.01],
                        bounds=([-1,-2,-2,1.4,-.3], [1,2,2,2.,.01]), gtol=1e-13)
    if not sol.success:
        raise ValueError(sol.message)
    return sol.x[3], sol.x[4], np.mean(sol.fun**2)**.5


def zonal(directory):
    from zonal_gam import residual_orbit, residual_shaping, gam_implicit
    rows = []
    for case, (q, eps, k) in CASES.items():
        if case == "gam":
            gam = gam_implicit(q, 1., k)
        elif case == "elongated":
            level = residual_shaping(q, eps, elongation(case))
            theory = dict(j0=level, maxwellian=level)
        else:
            theory = residual_orbit(k/np.sqrt(2), q, eps, ny=64, nl=512, nt=96)
            check = residual_orbit(k/np.sqrt(2), q, eps)
            for ic in ("j0", "maxwellian"):
                np.testing.assert_allclose(theory[ic], check[ic], atol=1e-7, rtol=0)
        if case == "elongated":
            runs = [(model, "True") for model in ("corrected", "native", "off", "cgyro")]
            runs.append(("gkw", ""))
        elif case.startswith("candy"):
            runs = [("corrected", "True"), ("native", "True"), ("cgyro", "False"), ("cgyro", "True")]
        else:
            runs = [(model, str(fine)) for model in ("corrected", "native", "cgyro")
                    for fine in (False, True)]
            runs.append(("gkw", ""))
        if case in ("long", "orbit"):
            runs.extend([(model, "True-v320") for model in ("native", "corrected")])
            runs.append(("off", "True"))
        if case == "long":
            runs.extend([("gkw", "d0"), ("gkw", "d1")])
            runs.extend([(model, "True-s96") for model in ("corrected", "off")])
            runs.extend([("corrected", f"True-d{s:g}") for s in (.01, .1, .3)])
            runs.extend([("corrected", f"True-switch{start}") for start in (10, 40, 80)])
        for model, tag in runs:
            fname = "-".join(s for s in (model, case, tag) if s)
            grid = tag.replace("True", "fine").replace("False", "base") or "reference"
            root = directory / "zonal-verified" if model == "corrected" else directory
            with np.load(root/f"{fname}.npz") as a:
                t, y = a["t"], a["y"]
                if "switch" in tag:
                    with np.load(directory/"off-long-True.npz") as undamped:
                        prefix = t <= int(tag.split("switch")[1])
                        np.testing.assert_allclose(y[prefix], undamped["y"][prefix], atol=1e-10, rtol=0)
                np.testing.assert_allclose(y[0], 1.)
                np.testing.assert_allclose(t[-1], 100., atol=1e-6)
                if case != "gam":
                    for start, end in [(40,60), (60,80), (80,100)]:
                        # Time-average the signed FSA projection, interpolating both endpoints.
                        use = (t > start+1e-8) & (t < end-1e-8)
                        times = np.r_[start, t[use], end]
                        level = np.trapezoid(np.interp(times, t, y.real), times)/(end-start)
                        rows.append(dict(case=case, model=model, grid=grid, observable="mean_phi",
                                         start=start, end=end, value=level,
                                         theory=theory["maxwellian" if model=="gkw" else "j0"],
                                         fit_rms=""))
                else:
                    for start, end in [(8,40), (12,50)]:
                        w, g, rms = oscillation(t, y.real, start, end)
                        for label, value, target in zip(("omega","gamma"), (w,g), gam):
                            rows.append(dict(case=case, model=model, grid=grid, observable=label,
                                             start=start, end=end, value=value, theory=target, fit_rms=rms))
    return rows


def alfven(directory):
    rows = []
    for m, ns in [(2,64), (4,64), (4,128), (4,256)]:
        models = ["apar-native", "apar-centered"]
        if ns < 256:
            models.append("cgyro")
        for model in models:
            with np.load(directory / f"em-{model}-{m}-{ns}.npz") as a:
                y = np.mean(a["apar"]*np.exp(-1j*m*a["angle"]), axis=1)
                t = m*a["t"]
            cont = slab_pole(2.7244e-5, .03, "theory", ns, m)[0]
            symbol = {"apar-native":"native", "apar-centered":"charge-row"}.get(model)
            discrete = slab_pole(2.7244e-5, .03, symbol, ns, m)[0] if symbol else None
            for start, end in [(.2,.4), (.25,.45)]:
                pole = m*envelope_pole(t, y, .3, start, end)
                if discrete is not None:
                    np.testing.assert_allclose(pole.real, discrete.real, rtol=2e-6)
                    np.testing.assert_allclose(pole.imag, discrete.imag, rtol=.01, atol=6e-6)
                rows.append(dict(m=m, ns=ns, model=model, scaled_start=start, scaled_end=end,
                                 omega=pole.real, gamma=pole.imag, theory_w=cont.real, theory_g=cont.imag,
                                 discrete_w=discrete.real if discrete else "",
                                 discrete_g=discrete.imag if discrete else ""))
    return rows


def plot(output, zonal_rows, em_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 4), layout="constrained")
    colors = {"Native": "#a64b37", "Corrected": "#16679a", "CGYRO": "#28816c"}
    for model, label in [("apar-native", "Native"), ("apar-centered", "Corrected"), ("cgyro", "CGYRO")]:
        rows = [r for r in em_rows if r["m"] == 4 and r["model"] == model and r["scaled_start"] == .2]
        left.plot([r["ns"]/4 for r in rows], [r["gamma"]/r["theory_g"] for r in rows],
                  "o-", color=colors[label], label=label)
    left.axhline(1., color="0.35", ls=":", label="Continuum")
    left.set(yscale="log", xscale="log", xlabel="Parallel points per wavelength",
             ylabel="Measured damping / physical damping", title="Fourth Alfvén harmonic")
    left.set_xticks([16,32,64], ["16","32","64"])
    left.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
    left.legend(frameon=False, fontsize=9)

    rows = {(r["model"], r["grid"]): r for r in zonal_rows if r["case"]=="long" and r["start"]==80}
    strengths = [0., .01, .1, .3, 1.]
    levels = [rows["off","fine"]["value"]] + [rows["corrected", "fine-d"+str(s)]["value"]
                                               for s in strengths[1:-1]] + [rows["corrected","fine"]["value"]]
    right.plot(strengths, levels, "o-", color=colors["Corrected"], label="Corrected Gyaradax")
    right.axhline(rows["cgyro","fine"]["value"], color=colors["CGYRO"], ls="--", label="CGYRO")
    right.axhline(rows["corrected","fine"]["theory"], color="0.35", ls=":", label="Orbit integral")
    right.set(xlabel="Parallel damping coefficient", ylabel="Mean potential / launch potential",
              title="Long-wavelength zonal flow")
    right.legend(frameon=False, fontsize=9)
    for ax in (left, right):
        ax.grid(axis="y", alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
    fig.savefig(output/"crosscode-damping.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    acoustic_rows = acoustic(args.archive)
    zonal_rows = zonal(args.archive)
    em_rows = alfven(args.archive)
    for label, rows in [("acoustic-transient", acoustic_rows), ("zonal-transient", zonal_rows),
                        ("inertial-harmonics", em_rows)]:
        write_rows(args.output / (label+".csv"), rows)
    plot(args.output, zonal_rows, em_rows)
