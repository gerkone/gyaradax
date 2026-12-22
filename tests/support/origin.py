from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from gyaradax.core.params import (
    GKParams,
)
from gyaradax.geometry import compute_geometry
from gyaradax.operators.sbp_origin import _energy_box


def _case(ns, nv, nmu, model, sign, te, disp, eps=0.19, nkx=1):
    geom = compute_geometry(
        q=1.5,
        shat=0.35,
        eps=eps,
        ns=ns,
        nkx=nkx,
        nky=2,
        nvpar=nv,
        nmu=nmu,
        geom_type=model,
        signB=sign,
        ikxspace=1,
    )
    params = GKParams(
        parallel_closure="sbp_4_2_linked",
        sbp_origin="constrained",
        backend="jax",
        tmp_e=te,
        disp_vp=disp / 3,
        sbp_disp=disp,
        dt=1e-4,
        naverage=10,
        mixed_precision=False,
    )
    return geom, params


def _theta(geom):
    """Cut-cell weights of the origin energy box in (vpar, mu, s) order."""
    v, mu, bn, intvp = (np.ravel(geom[k]) for k in ("vpgr", "mugr", "bn", "intvp"))
    dv = float(geom["dvp"])
    return np.stack([_energy_box(v, m, bn, dv, intvp) for m in mu]).transpose(2, 0, 1)


def _check(label, difference, scale, tol=1e-12):
    residual = np.max(np.abs(difference)) / max(float(np.max(np.abs(scale))), 1e-300)
    print(f"{label}={residual:.3e}")
    assert residual <= tol, label


def _kinetic(p, ratio, te):
    return replace(
        p,
        adiabatic_electrons=False,
        signz=jnp.array([1.0, -1.0]),
        mas=jnp.array([1.0, ratio]),
        tmp=jnp.array([1.0, te]),
        de=jnp.ones(2),
        vthrat=jnp.array([1.0, np.sqrt(te / ratio)]),
        rln=jnp.ones(2),
        rlt=jnp.full(2, 3.0),
    )


def _dense_landau(blocks, nv, nr, ns):
    """Expand parity sectors for independent nodal moment and spectrum checks."""
    if len(blocks) != ns:
        blocks = np.concatenate((blocks, blocks[: ns // 2][::-1]))
    width = blocks.shape[-1]
    half = (nv + 1) // 2
    rows = np.arange(width).reshape(-1, half, nr)
    index = np.concatenate((rows, rows[:, : nv // 2][:, ::-1]), axis=1).ravel()
    sign = np.sign((nv - 1) / 2 - np.arange(nv))
    sign = np.broadcast_to(sign[None, :, None], (len(rows), nv, nr)).ravel()
    even, odd = np.asarray(blocks).transpose(1, 0, 2, 3)
    matrix = even[:, index[:, None], index] + sign[:, None] * sign * odd[:, index[:, None], index]
    return matrix / np.where(sign == 0, 1, 2)


def _electron_background(p):
    mass = 0.000272
    return replace(
        p,
        coll_bg_mas=(p.mas, mass),
        coll_bg_signz=(p.signz, -1.0),
        coll_bg_tmp=(p.tmp, p.tmp_e),
        coll_bg_de=(p.de, p.signz * p.de),
        coll_bg_vthrat=(p.vthrat, np.sqrt(p.tmp_e / mass)),
    )
