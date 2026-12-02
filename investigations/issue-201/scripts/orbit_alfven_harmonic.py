"""Evolve the closed Fourier harmonic of the A-parallel-only uniform E1 slab."""
import argparse
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks

from gyaradax.core.params import GKParams
from gyaradax.geometry import compute_geometry
from gyaradax.geometry.registry import register_geometry_model
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.driver import _ensure_species_arrays
from e1_slab_pole import MASS, THERMAL, slab_pole
from e1_uniform_geometry import E1Slab
from e1_uniform_analysis import envelope_pole, write_rows


def slab_coefficients(beta, kde):
    # All coefficients are independent of position. Apply the Fourier symbols
    # at the requested resolution after extracting a single spatial cell.
    nv, nm, ns = 256, 32, 8
    geom = compute_geometry(geom_type=E1Slab.name, ns=ns, nvpar=nv, nmu=nm,
                            vpar_max=4., nkx=3, nky=1, kxmax=kde*np.sqrt(beta/MASS[1]),
                            krhomax=0., eps=0., shat=0., q=1., Rref=1.)
    params = GKParams(beta=beta, mas=jnp.array(MASS), signz=jnp.array([1., -1.]),
                      vthrat=jnp.array(THERMAL), de=jnp.ones(2), tmp=jnp.ones(2),
                      rlt=jnp.zeros(2), rln=jnp.zeros(2), nlapar=True, nlbpar=False,
                      disp_par=0., adiabatic_electrons=False)
    geom = _ensure_species_arrays(geom, params)
    pre = linear_precompute(geom, params)

    def cell(name):
        return np.broadcast_to(np.asarray(pre[name]), (2, nv, nm, ns, 3, 1))[:, :, :, 0, 2, 0]

    # The evolved vector is sum_mu(phi_weight * g) for each species and vp.
    # Streaming and damping are independent of mu, so this moment closes.
    charge = cell("phi_weight")
    response = np.asarray(params.signz)[:, None, None] * cell("fmaxwl") * cell("bessel")
    lift = (charge * response).sum(axis=2)
    transform = (charge * cell("g2f_factor")).sum(axis=2)
    vel = THERMAL[:, None] * np.asarray(geom["vpgr"])
    current = beta * vel / float(pre["apar_diag"][0, 2, 0])
    pol = -float(pre["phi_diag"][0, 2, 0])
    g0 = np.zeros_like(lift, dtype=complex)
    g0[1] = (charge[1]*cell("fmaxwl")[1]).sum(axis=1)*np.asarray(geom["vpgr"])
    rate = cell("abs_dum2_par")[:, :, 0] * (2*np.pi)
    return lift, transform, vel, current, pol, g0, rate


def evolve(coeffs, ns, m, model, time, tol):
    lift, transform, vel, current, pol, g0, rate = coeffs
    spacing = 2*np.pi/ns
    phase = m*spacing
    k = (8*np.sin(phase)-np.sin(2*phase))/(6*spacing)
    nu = rate * (16*np.sin(phase/2)**4/(12*spacing))
    use_h = model.startswith("h-")
    weighted = model.endswith("-weighted")

    def rhs(t, flat):
        g = flat.reshape(g0.shape)
        f = g + transform * np.sum(current*g)
        field = lift*(f.sum()/pol)
        h = f + field
        d = -nu*(h if use_h else f)
        if weighted:
            d -= lift*(d.sum()/(pol+lift.sum()))
        return (-1j*k*vel*h + d).ravel()

    sol = solve_ivp(rhs, (0., time[-1]), g0.ravel(), t_eval=time, method="DOP853",
                    atol=tol*max(abs(g0.ravel()))*1e-4, rtol=tol)
    if not sol.success:
        raise RuntimeError(sol.message)
    g = sol.y.reshape(*g0.shape, -1)
    return np.einsum("sv,svt->t", current, g)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--control-traces", type=Path, help="archived inertial-harmonic RK4 runs")
    args = parser.parse_args()
    register_geometry_model(E1Slab())
    rows = []
    for beta, grids in [(MASS[1]*.1, [(1,64),(2,64),(4,64),(4,128),(4,256),(4,512),(4,1024),(4,2048)]),
                        (MASS[1], [(1,64)])]:
        coeffs = slab_coefficients(beta, .03)
        for m, ns in grids:
            theory = slab_pole(beta, .03, "theory", ns, m)[0]
            period = 2*np.pi/theory.real
            # Include every nominal period boundary and 64 samples per cycle.
            time = np.arange(20*64+1)*period/64
            for model in ("f-raw", "f-weighted", "h-raw", "h-weighted"):
                y = evolve(coeffs, ns, m, model, time, 2e-10)
                if model == "h-raw":
                    refined = evolve(coeffs, ns, m, model, time, 2e-11)
                    np.testing.assert_allclose(y/y[0], refined/y[0], atol=2e-7, rtol=0.)
                    y = refined
                np.savez_compressed(args.archive/f"wave-{beta:g}-{m}-{ns}-{model}.npz", t=time, apar=y)
                signal = (y/y[0]).real
                np.testing.assert_allclose((y/y[0]).imag, 0., atol=2e-8)
                peaks = find_peaks(signal[:129])[0]
                peaks = [i for i in peaks if signal[i] > 0 and signal[:i].min() < 0]
                # Score a pole only if the wave swings through both signs above
                # 1e-5 of launch in every nominal cycle across the fit windows.
                cycles = signal[64:18*64].reshape(-1, 64)
                resolved = (cycles.max(axis=1).min() > 1e-5 and
                            cycles.min(axis=1).max() < -1e-5)
                scale = theory.real/191.5
                peak = peaks[0] if peaks else None
                control_error = ""
                if (args.control_traces and beta < MASS[1] and model.startswith("f-")
                        and (m, ns) in ((2,64),(4,64),(4,128),(4,256))):
                    name = "apar-native" if model == "f-raw" else "apar-centered"
                    with np.load(args.control_traces/f"em-{name}-{m}-{ns}.npz") as ref:
                        baseline = np.mean(ref["apar"]*np.exp(-1j*m*ref["angle"]), axis=1)
                        valid = time <= ref["t"][-1]
                        check = CubicSpline(ref["t"], baseline)(time[valid])
                    control_error = np.max(abs(check-y[valid]))/abs(y[0])
                    assert control_error < 5e-5, control_error
                for start, end in ((.2,.4), (.25,.45)):
                    pole = (scale*envelope_pole(scale*time, y, .3, start, end)
                            if resolved else None)
                    rows.append(dict(beta=beta, kde=.03, m=m, ns=ns, model=model,
                                     theory_omega=theory.real, theory_gamma=theory.imag,
                                     first_return_peak=signal[peak] if peaks else "",
                                     peak_t_over_period=peak/64 if peaks else "",
                                     scaled_start=start, scaled_end=end,
                                     omega=pole.real if resolved else "",
                                     gamma=pole.imag if resolved else "",
                                     control_max_trace_error=control_error))
            print(beta, m, ns, flush=True)
    write_rows(args.results, rows)


if __name__ == "__main__":
    main()
