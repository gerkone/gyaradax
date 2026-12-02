"""Measure spurious orbit advection of two smooth stationary ion distributions."""
import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.backends import create_ops
from gyaradax.operators.precompute import linear_precompute
from zonal_reference import gyaradax_setup


def measure(ns, nv):
    geom, params = gyaradax_setup("long", fine=True, ntheta=ns, nvpar=nv, nmu=24, strength=0.)
    pre = linear_precompute(geom, params)
    ops = create_ops(pre, backend="jax", mixed_precision=False)
    kx = np.asarray(geom["kxrh"])
    zero, = np.flatnonzero(kx == 0.)
    assert np.all(np.asarray(pre["par_stencil_class"]) == 2)
    assert np.all(np.asarray(geom["krho"]) == 0.)
    mode = jnp.asarray(kx == 0., dtype=jnp.complex128)[None, :, None]
    phi = jnp.zeros((ns, len(kx), 1), dtype=mode.dtype)

    def rhs(f):
        df = f[..., None, None] * mode
        return ops.linear_rhs(df, phi, geom, params, pre)[..., zero, 0].real

    vp = geom["vpgr"][:, None, None]
    mu = geom["mugr"][None, :, None]
    b = geom["bn"]
    energy = vp**2 + 2*mu*b
    boundary = energy - 2*mu*b.max()
    eta = boundary / (2*mu*(b.max()-b.min()))
    # Smooth cutoff in energy, identically zero well before the velocity-grid ends.
    thermal = jnp.where(energy < 12., jnp.exp(-energy-energy/jnp.maximum(12.-energy, 1.e-10)), 0.)
    probes = {"thermal": thermal, "transition": thermal*(1.+0.5*jnp.tanh(boundary/.05))}
    masks = {"all": jnp.ones_like(eta, dtype=bool),
             "deep_trapped": eta < -.25, "barely_trapped": (eta >= -.25) & (eta < 0.),
             "barely_passing": (eta >= 0.) & (eta < .25), "other_passing": eta >= .25}
    weight = (2*b*geom["ints"]*geom["intmu"][None, :, None]*geom["intvp"][:, None, None])
    masks = {key: np.asarray(value) for key, value in masks.items()}
    w = np.asarray(weight)
    np.testing.assert_array_equal(sum(masks[k].astype(int) for k in masks if k != "all"), 1)
    np.testing.assert_array_less(0., w)

    @jax.jit
    def tendency_and_control(f):
        # A nonstationary polynomial checks signs and normalization independently of the probes.
        return rhs(f), rhs(jnp.broadcast_to(vp, f.shape))

    @jax.jit
    def integrate(f, dt, steps):
        def step(_, old):
            return jax.lax.fori_loop(0, 4, lambda j, y: old + dt/(4-j)*rhs(y), old)
        return jax.lax.fori_loop(0, steps, step, f)

    for name, f in probes.items():
        rate, velocity_control = tendency_and_control(f)
        np.testing.assert_allclose(np.asarray(velocity_control)[2:-2],
                                   np.asarray(jnp.broadcast_to(pre["utrap"][..., 0, 0], f.shape))[2:-2],
                                   atol=1e-12, rtol=1e-11)
        # Verify the finest velocity cells see zero on the full initial stencil.
        assert not np.any(np.asarray(f)[[0, 1, 2, 3, -4, -3, -2, -1]])
        steps = max(512, 4*ns)
        end = integrate(f, 8./steps, steps)
        if name == "transition" and (ns, nv) == (48, 160):
            half_step = integrate(f, 4./steps, 2*steps)
            step_change = np.sqrt(np.sum(w*np.asarray(end-half_step)**2)/np.sum(w*np.asarray(end-f)**2))
            print(f"Relative change in t=8 defect on halving dt: {step_change:.3g}", flush=True)
            assert step_change < 1.e-5
        square = np.asarray(f)**2
        rate2 = np.asarray(rate)**2
        drift2 = np.asarray(end-f)**2
        for region, mask in masks.items():
            denominator = np.sum(w[mask]*square[mask])
            yield (ns, nv, name, region, np.sqrt(np.sum(w[mask]*rate2[mask])/denominator),
                   np.sqrt(np.sum(w[mask]*drift2[mask])/denominator),
                   np.sum(w[mask]*rate2[mask])/np.sum(w*rate2))


def plot_comparison(invariant_csv, zonal_csv, figure):
    import matplotlib.pyplot as plt

    traces = {(48, 160): "off-long-True", (48, 320): "off-long-True-v320-s48-t200",
              (96, 160): "off-long-True-s96", (96, 320): "off-long-True-v320-s96-t200",
              (192, 640): "off-long-True-v640-s192"}
    with invariant_csv.open() as source:
        changes = {(int(r["ns"]), int(r["nvpar"]), r["pitch_region"]): float(r["relative_change_l2_t8"])
                   for r in csv.DictReader(source) if r["probe"] == "transition"}
    with zonal_csv.open() as source:
        residuals = {r["trace"]: float(r["mean"]) for r in csv.DictReader(source)
                     if (r["observable"], r["start"], r["end"]) == ("potential", "80", "100")}
    grids = list(traces)
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.5, 3.4), layout="constrained", sharey=True)
    y = np.arange(len(grids))
    for offset, region, label, marker, color in [
        (-.11, "barely_trapped", "Barely trapped", "o", "#205e80"),
        (.11, "barely_passing", "Barely passing", "s", "#c45b33"),
    ]:
        left.scatter([changes[(*g, region)] for g in grids], y+offset, color=color, marker=marker, label=label)
    left.set_xscale("log")
    left.set_xlabel("Relative distribution change at t = 8")
    left.set_title("Stationary orbit probe")
    left.set_yticks(y, [f"{ns} × {nv}" for ns, nv in grids])
    left.set_ylabel("Field-line × parallel-velocity cells")
    left.invert_yaxis()
    left.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncol=2, frameon=False, fontsize=8)
    right.scatter([residuals[traces[g]] for g in grids], y, color="#205e80")
    right.axvline(.070419, color="#505858", lw=1.2, ls="--", label="Stationary reference")
    right.set_xlabel("Mean potential over t = 80–100")
    right.set_title("Undamped zonal run")
    right.legend(loc="upper center", bbox_to_anchor=(.5, -.22), frameon=False, fontsize=8)
    for ax in (left, right):
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figure, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--figure", type=Path, help="plot against the existing undamped zonal means")
    args = parser.parse_args()
    rows = []
    for grid in [(48, 160), (48, 320), (96, 160), (96, 320), (192, 640)]:
        print(f"Measuring {grid}", flush=True)
        rows.extend(measure(*grid))
        jax.clear_caches()
    assert np.isfinite(np.array([row[4:] for row in rows])).all()
    with args.output.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["ns", "nvpar", "probe", "pitch_region", "relative_rhs_l2",
                         "relative_change_l2_t8", "rhs_squared_fraction"])
        writer.writerows(rows)
    if args.figure:
        zonal_csv = Path(__file__).resolve().parents[1] / "results" / "undamped-zonal.csv"
        plot_comparison(args.output, zonal_csv, args.figure)
