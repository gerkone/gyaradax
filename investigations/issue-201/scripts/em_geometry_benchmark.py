"""Run the shaped Alfvén and slab full-field initial-value benchmarks."""
import argparse
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

from gyaradax.core.params import GKParams
from gyaradax.geometry import compute_geometry
from gyaradax.geometry.registry import register_geometry_model
from gyaradax.operators.fields import _compute_fields
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.cfl import estimate_linear_timestep
from gyaradax.solver.driver import _ensure_species_arrays, gk_run
from gyaradax.solver.rk4 import default_state
from e1_uniform_geometry import E1Slab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("miller", "compression", "kinetic-alfven", "miller-pressure", "inertial-harmonic"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--kappa", type=float, default=1.)
    parser.add_argument("--fine", action="store_true")
    parser.add_argument("--model", choices=("full", "apar", "apar-native", "apar-centered", "full-orbit-h-raw"), default="full")
    parser.add_argument("--ntheta", type=int, help="override the slab Alfvén parallel grid")
    parser.add_argument("--harmonic", type=int, choices=(1, 2, 4), default=1)
    args = parser.parse_args()
    inertial = args.case == "inertial-harmonic"
    if inertial and args.model not in ("apar-native", "apar-centered"):
        parser.error("select an active parallel damping model for inertial-harmonic")
    if args.ntheta is not None and (args.case not in ("inertial-harmonic", "kinetic-alfven")
                                   or args.ntheta < max(5, 2*args.harmonic+1)):
        parser.error("--ntheta requires a slab Alfvén grid resolving the launch")
    if not inertial and args.harmonic != 1:
        parser.error("--harmonic requires inertial-harmonic")
    compression = args.case == "compression"
    shaped_pressure = args.case == "miller-pressure"
    pressure_launch = compression or shaped_pressure
    slab = args.case in ("compression", "kinetic-alfven")
    if shaped_pressure and args.model != "full":
        parser.error("the Miller pressure benchmark requires all three fields")
    orbit_h = args.model == "full-orbit-h-raw"
    if orbit_h and args.case != "kinetic-alfven":
        parser.error("full-orbit-h-raw requires the uniform kinetic-alfven geometry")
    if slab and (args.kappa != 1 or args.model not in ("full", "full-orbit-h-raw")):
        parser.error("the slab cases require the full-field model")
    ns, nv, nm = (48, 128, 32) if args.fine else (32, 96, 24)
    masses = jnp.array([1., 1. if pressure_launch else 2.7244e-4])
    beta, kx, samples = (1., 0.7, 180) if pressure_launch else (2.7244e-4, 0.05, 192)
    if args.case == "kinetic-alfven":
        ns, nv, nm = (32, 512, 24) if args.fine else (24, 384, 16)
        ns = args.ntheta or ns
        beta = 0.02
        kx = 1.
    if inertial:
        slab = True
        ns, nv, nm = (128 if args.fine else 64), 256, 32
        ns = args.ntheta or ns
        beta = 2.7244e-5
        kx = .03 * np.sqrt(beta/2.7244e-4)
    eps = 0. if slab else 0.002
    delta = 0.
    if shaped_pressure:
        eps, delta, samples = 0.16, 0.3, 4
    if slab:
        register_geometry_model(E1Slab())
    geom = compute_geometry(geom_type=E1Slab.name if slab else "miller", kappa=args.kappa, delta=delta,
                            ns=ns, nvpar=nv, nmu=nm, vpar_max=4. if inertial else 4.5, nkx=3, nky=1,
                            kxmax=kx, krhomax=0., q=1., eps=eps, shat=0., Rref=1.)
    params = GKParams(beta=beta, mas=masses, signz=jnp.array([1., -1.]), vthrat=1/jnp.sqrt(masses),
                      tmp=jnp.ones(2), de=jnp.ones(2), rlt=jnp.zeros(2), rln=jnp.zeros(2),
                      nlapar=True, nlbpar=args.model == "full" or orbit_h, adiabatic_electrons=False, backend="jax",
                      non_linear=False, disable_per_ky_norm=True, naverage=10**8,
                      disp_par=float(args.model == "apar-native"), disp_vp=0., disp_x=0., disp_y=0.,
                      sgr_dist=float(geom["sgr_dist"]), dvp=float(geom["dvp"]))
    geom = _ensure_species_arrays(geom, params)
    pre = linear_precompute(geom, params)
    cadence = 0.1 if compression else 2*np.pi*np.sqrt(beta)/24
    if inertial:
        cadence = .001 / args.harmonic
        samples = 650
    if shaped_pressure:
        cadence = 0.001
    nsub = int(np.ceil(cadence / (0.55 * float(estimate_linear_timestep(pre, params=params)))))
    if inertial:
        nsub = max(nsub, 10)
    params = replace(params, dt=cadence/nsub)
    pre = linear_precompute(geom, params)
    stencil = nullcontext()
    if args.model == "apar-centered" or orbit_h:
        from centered_square import periodic_coefficients, periodic_square, scalar_square
        from gyaradax.backends._jax import JAXOps
        from gyaradax.core.state import GKPre

        if orbit_h:
            # Straight orbits advance by one parallel cell in either direction.
            # The Maxwellian and mass weight are constant along each orbit.
            response = (params.signz / params.tmp)[:, None, None, None, None, None]
            weights = dict(trial_response=response * pre["fmaxwl"] * pre["bessel"],
                           trial_kappa=pre["abs_dum2_par"] / (12 * pre["sgr_dist"]))
        else:
            weights = periodic_coefficients(geom, replace(params, disp_par=1.), pre)
        pre = GKPre({**dict(pre.items()), **weights})
        baseline_rhs = JAXOps.linear_rhs

        def with_square(self, df, phi, geometry, params, pre, **fields):
            if orbit_h:
                h = df + pre["trial_response"] * phi
                damping = scalar_square(h, 1., pre["trial_kappa"], periodic=True)
            else:
                damping = periodic_square(df, pre)
            return baseline_rhs(self, df, phi, geometry, params, pre, **fields) + damping

        stencil = patch.object(JAXOps, "linear_rhs", with_square)

    angle = 2*np.pi*np.asarray(geom["sgrid"])
    v = np.asarray(geom["vpgr"])[:, None, None]
    mu = np.asarray(geom["mugr"])[None, :, None]
    fm = np.exp(-v*v - 2*mu*np.asarray(geom["bn"])) / np.pi**1.5
    harmonic = np.exp(1j*args.harmonic*angle)
    g = np.zeros((2, nv, nm, ns, 3, 1), complex)
    if pressure_launch:
        g[:, :, :, :, 2, 0] = fm*harmonic
    else:
        g[1, :, :, :, 2, 0] = v*fm*harmonic
    # The negative radial Fourier coefficient enforces a real physical perturbation.
    g[..., 0, 0] = g[..., 2, 0].conj()
    g = jnp.asarray(g)
    state = default_state(nky=1)
    if args.case == "kinetic-alfven":
        samples = int(3.6/cadence)
    traces = []
    with stencil:
        for step in range(samples+1):
            fields = _compute_fields(g, geom, params, pre)
            traces.append([np.asarray(field[:, 2, 0]) for field in fields if field is not None])
            if step < samples:
                g, _, _, state = gk_run(g, geom, params, state, nsub, pre=pre)
    traces = np.array(traces)
    if not np.isfinite(traces).all():
        raise FloatingPointError("nonfinite field history")
    metric = {}
    if shaped_pressure:
        metric = dict(bn=geom["bn"], grad_r_sq=geom["little_g"][:, 2], drift_r=geom["dfun"][:, 0])
    np.savez_compressed(args.output, case=args.case, kappa=args.kappa, ns=ns, nv=nv, nmu=nm,
                        kx=kx, beta=beta, eps=eps, dt=params.dt, angle=angle,
                        t=np.arange(samples+1)*cadence, phi=traces[:, 0], apar=traces[:, 1],
                        model=args.model, harmonic=args.harmonic, delta=delta, **metric, **({"bpar": traces[:, 2]} if params.nlbpar else {}))
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
