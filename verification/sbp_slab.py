"""Periodic slabs with constant geometry and the exact nonlinear recurrence.

See docs/numerics/sbp-upwind.md for the two-speed dispersion relation.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import j0, jn_zeros, jv

from gyaradax.backends import create_ops
from gyaradax.core.params import GKParams
from gyaradax.geometry import compute_geometry
from gyaradax.geometry.topology import _build_parallel_shift_maps, _build_pos_par_grid_classes
from verification.orbit_theory import characteristics


@jax.jit
def evolve(u, g, p, pre, dt, steps):
    """Run the production RK4 step with no linear chain renormalization."""
    from gyaradax.solver.rk4 import default_state, gkstep_single

    params = replace(p, disable_per_ky_norm=True)
    state = default_state(u.shape[-1])

    def step(_, x):
        return gkstep_single(x, g, params, state, create_ops(pre, params), dt_override=dt)[0]

    return jax.lax.fori_loop(0, steps, step, u)


def relink(geom, plus, minus):
    """Set the parallel links and every stencil map derived from them."""
    plus, minus = np.asarray(plus), np.asarray(minus)
    ns = len(geom["sgrid"])
    maps = _build_parallel_shift_maps(plus, minus, -1, ns)
    geom.update(
        ixplus=jnp.asarray(plus),
        ixminus=jnp.asarray(minus),
        pos_par_grid_class=jnp.asarray(_build_pos_par_grid_classes(plus, minus, ns)),
        **{k: jnp.asarray(v) for k, v in zip(("s_shift", "kx_shift", "valid_shift"), maps)},
    )


def periodic_geometry(ns, nx, ny, kxmax, kymax, nvpar, nmu, vpmax, ffun):
    """Constant unit metric and reciprocal self-links for every Fourier mode."""
    geom = compute_geometry(
        q=1.0,
        shat=0.0,
        eps=0.1,
        ns=ns,
        nkx=nx,
        nky=ny,
        krhomax=kymax,
        kxmax=kxmax,
        nvpar=nvpar,
        nmu=nmu,
        vpar_max=vpmax,
    )
    links = jnp.broadcast_to(jnp.arange(nx)[:, None], (nx, ny))
    relink(geom, links, links)
    # the analytic slab replaces the circular equilibrium, including its endpoint samples
    for name in ("face_bn", "face_ffun", "face_little_g"):
        geom.pop(name)
    geom.update(
        efun=-jnp.ones(ns),
        bn=jnp.ones(ns),
        ffun=jnp.full(ns, ffun),
        gfun=jnp.zeros(ns),
        dfun=jnp.zeros_like(geom["dfun"]),
        little_g=jnp.tile(jnp.array([1.0, 0.0, 1.0]), (ns, 1)),
    )
    return geom


def slab(ns, *, kx, mass_ratio, sidebands=None):
    """Use the ordinary velocity quadrature with constant geometry and periodic links."""
    nonlinear = sidebands is not None
    width = sidebands if nonlinear else 1
    nx, ny = 2 * width + 1, 2 if nonlinear else 1
    geom = periodic_geometry(ns, nx, ny, kx * width, float(nonlinear), 2, 4, 2.0, 1.0)
    mass = jnp.array([1.0, mass_ratio])
    p = GKParams(
        backend="jax",
        parallel_closure="sbp_4_2_linked",
        sbp_origin="frozen",
        sbp_damping="upwind",
        sbp_disp=0.0,
        adiabatic_electrons=False,
        nlapar=True,
        nlbpar=False,
        beta=0.01,
        mas=mass,
        vthrat=1 / jnp.sqrt(mass),
        signz=jnp.array([1.0, -1.0]),
        de=jnp.ones(2),
        tmp=jnp.ones(2),
        rlt=jnp.zeros(2),
        rln=jnp.zeros(2),
        drive_scale=0,
        disp_vp=0,
        disp_x=0,
        disp_y=0,
        mixed_precision=False,
        non_linear=nonlinear,
        adaptive_dt=False,
    )
    return geom, p


def recurrence_launch(geom, p):
    """Build the travelling pump and return the exact neutral solution at any time."""
    sidebands = len(geom["kxrh"]) // 2
    # Equal masses leave the species sum field-free. The fast branch drives the shear.
    c, g, phi, apar = max(
        characteristics(1.0, 1.0, p.beta, np.asarray(geom["mugr"]), np.asarray(geom["intmu"])),
        key=lambda mode: mode[0],
    )
    v = float(geom["vpgr"][0])
    period = 1 / (c - v)
    zero = jn_zeros(0, 1)[0]
    ky = float(geom["krho"][1])
    chi = j0(np.sqrt(2 * float(geom["mugr"][0]))) * (phi - 2 * v * apar)
    scale = zero * np.pi * (c - v) / (ky * chi)
    s = np.asarray(geom["sgrid"])
    pump = scale / 2 * g[..., None] * np.exp(2j * np.pi * s)
    initial = np.zeros((*pump.shape, len(geom["kxrh"]), len(geom["krho"])), complex)
    initial[..., sidebands + 1, 0] = pump
    initial[..., sidebands - 1, 0] = pump.conj()
    initial[:, 0, 0, :, sidebands, 1] = 1.0
    modes = np.arange(-sidebands, sidebands + 1)

    def neutral_exact(time):
        phase = 2 * np.pi * (s - (v + c) * time / 2)
        return jv(modes, zero * np.sin(np.pi * time / period)) * np.exp(1j * np.outer(phase, modes))

    return initial, period, neutral_exact
