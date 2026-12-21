from dataclasses import replace

import jax.numpy as jnp

from gyaradax.core.params import GKParams
from gyaradax.operators.collisions import _apply_stencil, _pad
from gyaradax.geometry import compute_geometry


def _base_params(geom, **overrides):
    p = GKParams(
        dt=0.012,
        naverage=50,
        disp_par=1.0,
        disp_vp=0.0,
        dvp=float(geom["dvp"]),
        sgr_dist=float(geom["sgr_dist"]),
        kxmax=float(geom["kxmax"]),
        kymax=float(geom["kymax"]),
        rlt=6.9,
        rln=2.2,
        mas=1.0,
        tmp=1.0,
        de=1.0,
        signz=1.0,
        vthrat=1.0,
        shat=1.07,
        q=1.57,
        eps=0.177,
        kthnorm=1.0,
        adiabatic_electrons=True,
        collisions=True,
        coll_freq=0.1,
        coll_freq_override=True,
        coll_mass_conserve=True,
    )
    return replace(p, **overrides)


def _geom(nvpar=32, nmu=8, ns=8):
    return compute_geometry(
        q=1.57,
        shat=1.07,
        eps=0.177,
        ns=ns,
        nkx=1,
        nky=1,
        nvpar=nvpar,
        nmu=nmu,
        nperiod=1,
        krhomax=0.5,
    )


def _fmax(geom):
    vpgr = jnp.asarray(geom["vpgr"], dtype=jnp.float64)
    mugr = jnp.asarray(geom["mugr"], dtype=jnp.float64)
    bn = jnp.asarray(geom["bn"], dtype=jnp.float64)
    energy = vpgr[:, None, None] ** 2 + 2.0 * mugr[None, :, None] * bn[None, None, :]
    return (jnp.exp(-energy) / (jnp.sqrt(jnp.pi) ** 3)).astype(jnp.float64)


def _kinetic_params(te=1.0, mi=1.0, **overrides):
    mas = jnp.array([mi, 2.72e-4])
    tmp = jnp.array([1.0, te])
    overrides = {"coll_freq_override": True, "coll_mass_conserve": True, **overrides}
    return GKParams(
        adiabatic_electrons=False,
        collisions=True,
        mas=mas,
        tmp=tmp,
        de=jnp.array([1.0, 1.0]),
        signz=jnp.array([1.0, -1.0]),
        vthrat=jnp.sqrt(tmp / mas),
        rlt=jnp.array([6.9, 6.9]),
        rln=jnp.array([2.2, 2.2]),
        **overrides,
    )


def collision_rhs(df, stencil):
    """Apply one collision stencil to a 5D distribution, zero outside the grid."""
    return _apply_stencil(_pad(df), stencil)
