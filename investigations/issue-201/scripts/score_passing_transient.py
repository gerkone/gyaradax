"""Compare the long-zonal transient on the barely passing rows of the 48x160 grid."""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


TIMES = (2, 5, 10, 20, 40, 60, 80)
FINE = "off192v640"
MEDIUM = "off96v320"
COARSE = "off48v160"
CHECK = "off384v1280"
PAIRS = [(COARSE, FINE), (MEDIUM, FINE), ("off48v320", FINE), ("off96v160", FINE),
         ("native48v160", FINE), ("native48v160", COARSE), (FINE, CHECK), (MEDIUM, CHECK), (COARSE, CHECK)]


def interpolation(grid, target, order, periodic):
    spacing = grid[1]-grid[0]
    x = (target-grid[0])/spacing
    start = np.floor(x).astype(int) - (order-1)//2
    if not periodic:
        assert target.min() >= grid[0] and target.max() <= grid[-1]
        start = np.clip(start, 0, len(grid)-order-1)
    indices = start[:, None] + np.arange(order+1)
    weights = np.ones(indices.shape)
    for i in range(order+1):
        for j in range(order+1):
            if i != j:
                weights[:, i] *= (x-indices[:, j])/(i-j)
    return indices % len(grid), weights


def stencil_taps(ref, geom, rows, order):
    """Match E, mu, signed velocity branch and field-line position at each stencil tap."""
    iv, im, js = rows
    np.testing.assert_array_equal(ref["mu"], geom["mu"])
    mu = ref["mu"][im]
    v = ref["v"][iv]
    taps = []
    for offset in range(-2, 3):
        j = (js+offset) % len(ref["s"])
        si, sw = interpolation(geom["s"], ref["s"][j], order, True)
        b_target = np.sum(geom["b"][si]*sw, axis=1)
        v2 = v*v + 2*mu*(ref["b"][j]-b_target)
        assert np.min(v2) > 0
        vi, vw = interpolation(geom["v"], np.sign(v)*np.sqrt(v2), order, False)
        taps.append((vi[:, :, None], si[:, None, :], vw[:, :, None]*sw[:, None, :]))

    return taps


def sampler(ref, geom, rows, order):
    taps = stencil_taps(ref, geom, rows, order)
    im = rows[1]

    def evaluate(f):
        vals = [np.sum(w*f[vi, im[:, None, None], si], axis=(1, 2)) for vi, si, w in taps]
        d4 = -vals[0]+4*vals[1]-6*vals[2]+4*vals[3]-vals[4]
        return vals[2], d4
    return evaluate


def score(folder, output):
    ref = dict(np.load(folder/COARSE/"geometry.npz"))
    v, mu, b = ref["v"][:, None, None], ref["mu"][None, :, None], ref["b"]
    eta = (v**2/(2*mu)+b-b.max())/np.ptp(b)
    assert np.max(ref["v"]) > np.sqrt(2*mu.max()*1.25*np.ptp(b))
    rows = np.where((eta >= 0) & (eta < .25))
    mass = (2*b*ref["ints"]*ref["intmu"][None, :, None]*ref["intvp"][:, None, None]/ref["fm"])[rows]
    results = []
    for order in (3, 1):
        samples = {}
        for name in sorted({name for pair in PAIRS for name in pair}):
            directory = folder/name
            sample = sampler(ref, dict(np.load(directory/"geometry.npz")), rows, order)
            initial, _ = sample(np.load(directory/"f0.npy", mmap_mode="r"))
            for t in (TIMES[:4] if name == CHECK else TIMES):
                state = np.load(directory/f"f{t}.npy", mmap_mode="r")
                f, d4 = sample(state)
                if name == COARSE and t == 10:
                    direct = (-np.roll(state, 2, 2) + 4*np.roll(state, 1, 2) - 6*state
                              + 4*np.roll(state, -1, 2) - np.roll(state, -2, 2))
                    np.testing.assert_allclose(f, state[rows], rtol=0, atol=1e-12)
                    np.testing.assert_allclose(d4, direct[rows], rtol=0, atol=1e-12)
                samples[name, t] = (f-initial, d4)
        for left, right in PAIRS:
            for t in (TIMES[:4] if right == CHECK else TIMES):
                for k, quantity in enumerate(("distribution_change", "fourth_difference")):
                    a, bval = (samples[name, t][k]*np.sqrt(mass) for name in (left, right))
                    na, nb = np.linalg.norm(a), np.linalg.norm(bval)
                    results.append(dict(order=order, trial=left, reference=right, time=t,
                                        observable=quantity, rows=len(a),
                                        reference_norm=nb, norm_ratio=na/nb,
                                        relative_error=np.linalg.norm(a-bval)/nb,
                                        overlap=np.vdot(bval, a).real/(na*nb)))
    with (output/"zonal-passing-transient.csv").open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True)
    for ax, quantity, title in zip(axes, ("distribution_change", "fourth_difference"),
                                   ("Change from initial distribution", "Coarse-width fourth difference")):
        for name, label in ((COARSE, "48 × 160"), ("off48v320", "48 × 320"),
                            ("off96v160", "96 × 160"), (MEDIUM, "96 × 320"),
                            ("native48v160", "48 × 160, damped")):
            values = [r for r in results if r["observable"] == quantity and r["order"] == 3
                      and r["trial"] == name and r["reference"] == FINE]
            ax.plot(TIMES, [r["relative_error"] for r in values], marker=".",
                    linestyle="--" if name == "native48v160" else "-", label=label)
        ax.set(title=title, xlabel="Time (R / thermal ion speed)", yscale="log")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Relative error against 192 × 640")
    axes[0].legend(title="Field-line × velocity cells", fontsize=8)
    fig.tight_layout()
    fig.savefig(output/"zonal-passing-transient.png", dpi=180)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    score(args.folder, args.output)
