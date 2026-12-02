"""Measure the electrostatic slab ITG pole and neutral pair streaming in Gyaradax."""
import argparse
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import patch
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from centered_square import inverse_weight, scalar_square, periodic_coefficients, slab_orbit_correction
from e1_uniform_geometry import E1Slab
from gyaradax.backends import create_ops
from gyaradax.core.params import GKParams
from gyaradax.core.state import GKPre
from gyaradax.geometry import compute_geometry
from gyaradax.geometry.registry import register_geometry_model
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.driver import _ensure_species_arrays, gk_run
from gyaradax.solver.rk4 import default_state


def geometry(ns, nv, nm, ky=0.05):
    # Start with a closed line. In this unsheared slab its wrapping also applies
    # to the nonzonal Fourier mode. Field routines read the actual ky below.
    geom = compute_geometry(q=1., shat=0., eps=0., geom_type=E1Slab.name, Rref=1.,
                            ns=ns, nvpar=nv, nmu=nm, vpar_max=6., nkx=1, nky=1, krhomax=0.)
    geom['krho'] = jnp.array([ky])
    geom['kymax'] = ky
    # Gauss-Legendre mu quadrature resolves both the density and temperature moments.
    nodes, weights = np.polynomial.legendre.leggauss(nm)
    geom.update(mugr=jnp.asarray(9*(1+nodes)), intmu=jnp.asarray(18*np.pi*weights))
    geom['mugr_rms'] = jnp.sqrt(jnp.mean(geom['mugr']**2))
    return geom


def parameters(geom):
    return GKParams(rln=0., rlt=0., disp_par=0., disp_vp=0., disp_x=0., disp_y=0.,
                    backend='jax', mixed_precision=False, disable_per_ky_norm=True,
                    naverage=10**8, dt=0.01, sgr_dist=geom['sgr_dist'], dvp=geom['dvp'])


def streaming(geom, outfile, skew_orbit=False):
    one = jnp.ones(2)
    p = replace(parameters(geom), adiabatic_electrons=False, signz=jnp.array([1., -1.]),
                tmp=one, mas=one, de=one, vthrat=one, rlt=0*one, rln=0*one)
    geom = _ensure_species_arrays(geom, p)
    pre = linear_precompute(geom, p)
    ops = create_ops(pre, backend='jax', mixed_precision=False)
    harmonic = jnp.exp(2j*np.pi*geom['sgrid'])
    f = pre['fmaxwl'] * harmonic[:, None, None]
    state = default_state(nky=1)
    weights = geom['intvp'][:, None] * geom['intmu']
    density, potential = [], []
    context = nullcontext()
    if skew_orbit:
        from gyaradax.backends._jax import JAXOps

        coefficients = periodic_coefficients(geom, p, pre)
        response = coefficients['trial_response']
        symmetric = slab_orbit_correction(pre, response, -pre['phi_diag'], coefficients['trial_mass'])
        baseline = JAXOps.linear_rhs

        def skew_rhs(self, f, phi, geometry, params, pre, **fields):
            return baseline(self, f, phi, geometry, params, pre, **fields) - symmetric(f + response*phi)

        context = patch.object(JAXOps, 'linear_rhs', skew_rhs)
    with context:
        for i in range(41):
            density.append(np.asarray(jnp.einsum('avmsxy,vm,s->a', f, weights, harmonic.conj())/len(harmonic)))
            potential.append(float(jnp.max(jnp.abs(ops.compute_fields(f, geom, p, pre)[0]))))
            if i < 40:
                f, _, _, state = gk_run(f, geom, p, state, 10, pre=pre)
    np.savez(outfile, t=np.arange(41)/10, density=density, phi_peak=potential, skew_orbit=skew_orbit)


def itg(geom, outfile, twice_from, drives=None, skew_orbit=False):
    ky = float(geom['krho'][0])
    # Choose the sign of the gradient so omega_*T/(k_parallel v_thi) is positive.
    p = replace(parameters(geom), rlt=1/float(geom['efun'][0]*ky))
    pre = linear_precompute(geom, p)
    native = linear_precompute(geom, replace(p, disp_par=1.))
    assert np.all(np.asarray(pre['par_stencil_class']) == 2)
    ops = create_ops(pre, backend='jax', mixed_precision=False)
    harmonic = jnp.exp(2j*np.pi*geom['sgrid'])
    x = pre['fmaxwl'] * harmonic[:, None, None]
    response = pre['fmaxwl'] * pre['bessel']
    # Boltzmann electrons add unity to the nonzonal quasineutrality diagonal.
    pol = 2 - pre['phi_gamma']
    if skew_orbit:
        mass = (geom['intvp'][:, None, None, None, None] * geom['intmu'][None, :, None, None, None]
                / (jnp.abs(geom['ffun'])[:, None, None] * pre['fmaxwl']))
        symmetric = slab_orbit_correction(pre, response, pol, mass)
    kappa = native['abs_dum2_par'] / (12*pre['sgr_dist'])
    dt, substeps = 0.025, 4

    @jax.jit
    def trace(drive, model):
        table = jnp.where(model == 1, native['s_upar_tab'], pre['s_upar_tab'])
        coefficients = GKPre({**dict(pre.items()), 's_upar_tab': table,
                              'dmaxwel_fm_ek': drive*pre['dmaxwel_fm_ek']})

        def rhs(f):
            phi = ops.compute_fields(f, geom, p, coefficients)[0]
            base = ops.linear_rhs(f, phi, geom, p, coefficients)

            def correction():
                # On this uniform line mass is constant along each velocity row.
                raw = scalar_square(f, 1., kappa, periodic=True)
                damping = inverse_weight(raw[None], response[None], pre['phi_weight'][None], pol)[0]
                if skew_orbit:
                    damping -= symmetric(f + response*phi)
                return damping

            return jax.lax.cond(model == 2, lambda: base + correction(), lambda: base)

        def sample(f, _):
            def step(_, old):
                return jax.lax.fori_loop(0, 4, lambda j, y: old + (dt/(4-j))*rhs(y), old)
            f = jax.lax.fori_loop(0, substeps, step, f)
            phi = ops.compute_fields(f, geom, p, coefficients)[0][:, 0, 0]
            return f, jnp.mean(phi*harmonic.conj())
        return jax.lax.scan(sample, x, None, length=260)[1]

    if drives is None:
        drives = np.array([0., 1.99, 2., 2.01, 2.02, 2.04, 2.05, 2.06, 2.07, 2.08, 4.])
    if twice_from is not None:
        from electrostatic_slab_score import critical_drive, pole
        with np.load(twice_from) as scan:
            thresholds = []
            for history in scan['phi']:
                poles = np.array([pole(scan['t'], signal) for signal in history])
                thresholds.append(critical_drive(scan['drives'], poles))
            drives = 2*np.array(thresholds)
        traces = np.array([np.asarray(trace(jnp.float64(drive), jnp.int32(i)))
                           for i, drive in enumerate(drives)])
    else:
        traces = np.array([[np.asarray(trace(jnp.float64(drive), jnp.int32(model)))
                            for drive in drives] for model in range(3)])
    if not np.all(np.isfinite(traces)):
        raise ValueError("Nonfinite potential history")
    np.savez(outfile, t=np.arange(1, 261)*dt*substeps, phi=traces, drives=drives, ky=ky,
             models=['off', 'native', 'skew' if skew_orbit else 'corrected'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('streaming', 'itg'))
    parser.add_argument('ns', type=int)
    parser.add_argument('output', type=Path)
    parser.add_argument('--twice-from', type=Path, help='run at twice each measured ITG threshold')
    parser.add_argument("--skew-orbit", action="store_true")
    args = parser.parse_args()
    jax.config.update('jax_enable_x64', True)
    register_geometry_model(E1Slab())
    geom = geometry(args.ns, 128, 24)
    if args.case == 'itg':
        itg(geom, args.output, args.twice_from, skew_orbit=args.skew_orbit)
    else:
        streaming(geom, args.output, args.skew_orbit)
