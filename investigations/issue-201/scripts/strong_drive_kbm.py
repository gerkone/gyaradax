"""Evolve a single open ballooning chain for Aleynikova & Zocco Fig. 2."""

import argparse
from contextlib import ExitStack
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from centered_square import inverse_weight, scalar_square

from gyaradax.backends import create_ops
from gyaradax.core.params import GKParams
from gyaradax.core.state import GKPre
from gyaradax.geometry import compute_geometry
from gyaradax.operators.fields import g_to_f
from gyaradax.operators.open_orbit import OpenOrbit, without_native_orbit
from gyaradax.operators.poisson import precompute_phi_kinetic
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.driver import _ensure_species_arrays


def run(args):
    q, shear, eps = 1.4, 0.786, 0.18
    pressure_gradient = 2 * args.beta_i * (35 + 2.22)
    alpha = q**2 * pressure_gradient
    ky = np.sqrt(2.0) * args.ky  # thermal-ion vs sound gyroradius
    ns = args.points * args.turns
    if args.turns % 2 != 1:
        raise ValueError("the extended chain requires an odd number of turns")
    geo = compute_geometry(
        q,
        shear,
        eps,
        ns,
        1,
        1,
        args.nv,
        args.nmu,
        4.0,
        nperiod=(args.turns + 1) // 2,
        krhomax=ky,
        geom_type="s-alpha",
        Rref=1.0,
    )
    # Build the coefficients for this single kx=0 mode in the paper's coordinates.
    theta = 2 * jnp.pi * geo["sgrid"]
    h = shear * theta - alpha * jnp.sin(theta)
    scale = geo["kthnorm"]
    B = geo["bn"]
    geo["little_g"] = geo["little_g"].at[:, 0].set(scale**2 * B**2 * (1 + h * h))
    geo["dfun"] = geo["dfun"].at[:, 1].set(-scale * (jnp.cos(theta) + h * jnp.sin(theta)))
    np.testing.assert_allclose(geo["efun"], -0.5 * scale, atol=1e-12)
    np.testing.assert_allclose(
        geo["krho"] ** 2 * geo["little_g"][:, 0] / (2 * B**2), args.ky**2 * (1 + h * h), rtol=2e-13
    )
    # Integrate the magnetic moment on a common interval at every theta.
    nodes, weights = np.polynomial.legendre.leggauss(args.nmu)
    geo.update(mugr=jnp.asarray(7.0 * (1 + nodes)), intmu=jnp.asarray(14 * np.pi * weights))
    geo["mugr_rms"] = jnp.sqrt(jnp.mean(geo["mugr"] ** 2))
    masses = jnp.array([1.0, 1 / 1836])
    p = GKParams(
        beta=args.beta_i,
        betaprime=-pressure_gradient * args.curvature_factor,
        mas=masses,
        vthrat=1 / jnp.sqrt(masses),
        signz=jnp.array([1.0, -1.0]),
        tmp=jnp.ones(2),
        de=jnp.ones(2),
        rln=jnp.full(2, 2.22),
        rlt=jnp.full(2, 35.0),
        nlapar=True,
        nlbpar=True,
        adiabatic_electrons=False,
        disp_par=args.disp_par,
        disp_vp=0.2,
        disp_x=0.0,
        disp_y=0.0,
        mixed_precision=False,
        backend="jax",
        sgr_dist=geo["sgr_dist"],
        dvp=geo["dvp"],
    )
    geo = _ensure_species_arrays(geo, p)
    # Change only ion gyroaverage arguments, including the Maxwellian moments
    # in both field solves. The field-line bending k_perp^2 stays fixed.
    from gyaradax.operators import ampere, poisson, precompute

    with ExitStack() as substitutions:
        if args.ion_flr == "local-B":
            radius_ratio = jnp.stack([1 / B, jnp.ones_like(B)])[:, None, None, :, None, None]
            for module, name, power in (
                (precompute, "j0", 1), (poisson, "j0", 1), (ampere, "j1_hat", 1),
                (poisson, "i0e", 2), (ampere, "i0e", 2), (ampere, "i1e", 2),
            ):
                fn = getattr(module, name)
                factor = radius_ratio**power
                substitutions.enter_context(patch.object(module, name, lambda x, f=fn, r=factor: f(x*r)))
        pre = linear_precompute(geo, p)
        weight, diag = precompute_phi_kinetic(geo)
        _, gamma0 = poisson._species_bessel_gamma(geo)
    ion_polarization = 1 - np.asarray(gamma0[0]).ravel()
    mid = int(np.argmin(abs(np.asarray(theta))))
    print("midplane theta, ion polarization", float(theta[mid]), ion_polarization[mid], flush=True)
    center = pre["par_stencil_class"] == 2
    np.testing.assert_array_equal(center.ravel(), (np.arange(ns) >= 2) & (np.arange(ns) < ns - 2))

    def axis(a, i):
        shape = [1] * 6
        shape[i] = -1
        return jnp.reshape(a, shape)

    if args.model != "native":
        # Use the physical Poisson charge row, prior to magnetic-pressure elimination.
        response = axis(p.signz / p.tmp, 0) * pre["fmaxwl"] * pre["bessel"]
        mass = (
            axis(geo["intvp"], 1)
            * axis(geo["intmu"], 2)
            * axis(p.de * p.tmp, 0)
            / (abs(axis(geo["ffun"], 3)) * pre["fmaxwl"])
        )
        kappa = p.disp_par * pre["abs_dum2_par"] / (12 * pre["sgr_dist"])
        off = linear_precompute(geo, replace(p, disp_par=0.0))
        table = pre["s_upar_tab"].at[..., 2, :].set(off["s_upar_tab"][..., 2, :])
        pre = GKPre({**dict(pre.items()), "s_upar_tab": table})
    if args.model == "open-flux":
        orbit = OpenOrbit(pre, mass, axis(p.signz / p.tmp, 0) * pre["fmaxwl"])
        pre = without_native_orbit(pre, off)
    ops = create_ops(pre, backend="jax", mixed_precision=False)

    def rhs(g):
        phi, apar, bpar = ops.compute_fields(g, geo, p, pre)
        f = g_to_f(g, apar, p, pre)
        out = ops.linear_rhs(f, phi, geo, p, pre, apar=apar, bpar=bpar)
        if args.model != "native":
            damping = scalar_square(f, mass, kappa, periodic=False)
            if args.model != "square-only":
                damping = inverse_weight(damping, response, weight, -diag)
            out = out + jnp.where(center, damping, 0.0)
        if args.model == "open-flux":
            out = out + orbit(orbit.conjugate(f, phi, bpar))
        return out

    dt = args.step or 0.032 / args.points
    nsteps = int(np.ceil(2 / dt))
    dt = 2 / nsteps

    @jax.jit
    def advance(x, steps):
        # Horner form of the classical RK4 stability polynomial for a linear RHS.
        def step(_, g):
            return jax.lax.fori_loop(0, 4, lambda j, y: g + (dt / (4 - j)) * rhs(y), g)

        return jax.lax.fori_loop(0, steps, step, x)

    # Break parity slightly to allow competing modes of either parity to appear.
    x = (
        pre["fmaxwl"]
        * axis(jnp.exp(-0.4 * theta**2) * (1 + 0.05 * jnp.sin(theta)), 3)
        * axis(jnp.array([1.0, 0.99]), 0)
    )
    if args.seed == "current":
        # A spatially broadband electron current excites short parallel waves.
        rng = np.random.default_rng(201)
        carrier = rng.normal(size=ns) + 1j * rng.normal(size=ns)
        x = (
            pre["fmaxwl"]
            * axis(jnp.array([0.0, 1.0]), 0)
            * axis(geo["vpgr"], 1)
            * axis(jnp.asarray(carrier), 3)
        )
    x = x.astype(jnp.complex128)
    if args.restart is not None:
        x = jnp.asarray(np.load(args.restart)["state"])
        if x.shape != pre["fmaxwl"].shape[:4] + (1, 1):
            raise ValueError(f"restart shape {x.shape} does not match the grid")
    times, rates, residuals, fields = [], [], [], []
    x /= jnp.linalg.norm(x)
    initial = x
    log_norms, overlaps = [], []
    log_norm = 0.0
    previous = 0
    schedule = list(range(nsteps, round(args.end / dt) + 1, nsteps))
    if args.restart is not None:
        schedule = sorted(
            set(schedule + [round(t / dt) for t in (0.0, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0)])
        )
    if args.smoke:
        schedule = [0, 1]
    for step in schedule:
        t = step * dt
        x = advance(x, step - previous)
        previous = step
        norm = float(jnp.linalg.norm(x))
        log_norm += np.log(norm)
        x /= norm
        log_norms.append(log_norm)
        overlaps.append(complex(jnp.vdot(initial, x)))
        vals = ops.compute_fields(x, geo, p, pre)
        dx = rhs(x)
        dphi = ops.compute_fields(dx, geo, p, pre)[0]
        lam = complex(jnp.vdot(vals[0], dphi) / jnp.vdot(vals[0], vals[0]))
        residual = float(jnp.linalg.norm(dx - lam * x) / jnp.linalg.norm(dx))
        if not np.isfinite(residual):
            raise FloatingPointError((t, lam, residual))
        times.append(t)
        rates.append(lam)
        residuals.append(residual)
        fields.append(np.stack([np.asarray(v).ravel() for v in vals]))
        print(t, lam, residual, flush=True)
        if args.resolve and t in (4, 12):
            # Form a time-snapshot subspace, then project the instantaneous RHS.
            # The derivative supplies the signed frequencies without a sampling alias.
            y = x
            snapshots = []
            for _ in range(24):
                snapshots.append(np.asarray(y).reshape(-1))
                y = advance(y, round(0.05 / dt))
                y /= jnp.linalg.norm(y)
            u, sigma, _ = np.linalg.svd(np.stack(snapshots, axis=1), full_matrices=False)
            u = u[:, sigma > sigma[0] * 1.0e-9]
            rhs_jit = jax.jit(rhs)
            au = np.stack(
                [np.asarray(rhs_jit(jnp.asarray(col.reshape(x.shape)))).ravel() for col in u.T],
                axis=1,
            )
            poles, vectors = np.linalg.eig(u.conj().T @ au)
            for k in np.argsort(-poles.real):
                state = (u @ vectors[:, k]).reshape(x.shape)
                derivative = np.asarray(rhs_jit(jnp.asarray(state)))
                error = np.linalg.norm(derivative - poles[k] * state) / np.linalg.norm(derivative)
                if error > 2.0e-5 or poles[k].real <= 0:
                    continue
                profiles = ops.compute_fields(jnp.asarray(state), geo, p, pre)
                dest = args.output.with_name(f"{args.output.stem}-t{t:g}-pole{k}.npz")
                np.savez_compressed(
                    dest,
                    state=state,
                    fields=np.stack(profiles).reshape(3, -1),
                    theta=theta,
                    rate=poles[k],
                    residual=error,
                )
                print("pole", t, poles[k], error, flush=True)
        if t >= 4 and residual < 1.0e-6 and len(rates) > 1 and abs(rates[-2] - lam) < 1.0e-5:
            break
    np.savez_compressed(
        args.output,
        t=times,
        rate=rates,
        residual=residuals,
        fields=fields,
        theta=theta,
        ion_polarization=ion_polarization,
        dt=dt,
        alpha=alpha,
        log_norm=log_norms,
        seed_overlap=overlaps,
        **{k: v for k, v in vars(args).items() if k not in ("output", "restart")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("native", "corrected", "square-only", "open-flux"))
    parser.add_argument("points", type=int)
    parser.add_argument("ky", type=float, help="binormal wavenumber times sound gyroradius")
    parser.add_argument("output", type=Path)
    parser.add_argument("--ion-flr", choices=("paper", "local-B"), default="paper")
    parser.add_argument("--smoke", action="store_true", help="measure launch and one RK4 step")
    parser.add_argument("--resolve", action="store_true")
    parser.add_argument("--restart", type=Path)
    parser.add_argument("--seed", choices=("density", "current"), default="density")
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--nv", type=int, default=32)
    parser.add_argument("--nmu", type=int, default=12)
    parser.add_argument("--beta-i", type=float, default=0.0075)
    parser.add_argument(
        "--curvature-factor",
        type=float,
        default=1.0,
        help="scale only the equilibrium pressure contribution to curvature drift",
    )
    parser.add_argument("--disp-par", type=float, default=0.5)
    parser.add_argument("--step", type=float)
    parser.add_argument("--end", type=int, default=24)
    jax.config.update("jax_enable_x64", True)
    run(parser.parse_args())
