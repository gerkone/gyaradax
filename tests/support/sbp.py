"""Shared controlled geometries and states for SBP operator comparisons."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from gyaradax.backends import create_ops
from gyaradax.core.params import GKParams
from gyaradax.geometry import compute_geometry
from gyaradax.operators.precompute import (
    linear_precompute,
    stage_coefficients,
)


def _case(
    model,
    *,
    box=True,
    ns=8,
    signB=1.0,
    nmu=2,
    nvpar=4,
    compute=linear_precompute,
    damping="curvature",
    **geometry,
):
    adiabatic = model.startswith("adiabatic")
    params = GKParams(
        parallel_closure="sbp_4_2_linked",
        sbp_origin="frozen",
        backend="jax",
        sbp_damping=damping,
        adiabatic_electrons=adiabatic,
        nlapar=model in ("em", "compressive", "adiabatic_em"),
        nlbpar=model in ("compressive", "bpar_only"),
        beta=0.01,
        drive_scale=0,
        disp_vp=0,
        disp_x=0,
        disp_y=0,
        sbp_disp=0.38,
        disp_par_conserve=2,
        mixed_precision=False,
        dt=1e-4,
        non_linear=box,
    )
    if not adiabatic:
        params = replace(
            params,
            mas=jnp.array([1.0, 0.04]),
            signz=jnp.array([1.0, -1.0]),
            vthrat=jnp.array([1.0, 5.0]),
            de=jnp.ones(2),
            tmp=jnp.ones(2),
            rlt=jnp.ones(2),
            rln=jnp.ones(2),
        )
    geom = compute_geometry(
        q=1.5,
        shat=0.35,
        eps=0.12,
        ns=ns,
        nkx=5 if box else 1,
        nky=3 if box else 1,
        signB=signB,
        nvpar=nvpar,
        nmu=nmu,
        **geometry,
        ikxspace=1,
        krhomax=1.0,
    )
    if adiabatic:
        # Exercise N/c on a surface with nonconstant c = B |b_s|.
        geom["ffun"] *= 1 + 0.2 * jnp.cos(2 * jnp.pi * jnp.arange(ns) / ns)
    pre = compute(geom, params)
    return geom, params, pre, create_ops(pre, params)


def _mode_weights(shape):
    weight = np.random.default_rng(413).uniform(0.1, 1, shape)
    weight[..., 0] = (weight[..., 0] + weight[:, ::-1, 0]) / 2
    return weight


def _state(pre):
    rng = np.random.default_rng(42)
    shape = np.broadcast_shapes(pre.species.fmaxwl.shape, pre.species.bessel.shape)
    g = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    if shape[-1] > 1:
        g[..., 0] = (g[..., 0] + g[..., ::-1, 0].conj()) / 2
        g[..., pre.grid.ixzero, pre.grid.iyzero] = 0
    return jnp.asarray(g) * jnp.sqrt(pre.species.fmaxwl)


def _grid_case(model, nvpar, quadrature=None, **kwargs):
    """Case on a velocity grid with paired, one-sided or first-moment balanced weights."""
    geom, params, _, _ = _case(model, nvpar=nvpar, compute=stage_coefficients, **kwargs)
    if quadrature is not None:
        w = geom["intvp"]
        geom["intvp"] = w.at[0].multiply(1.05)
        if quadrature == "balanced":
            v = geom["vpgr"]
            z = v * jnp.exp(-(v**2))
            geom["intvp"] = geom["intvp"].at[-2].add(-0.05 * w[-1] * z[0] / z[-2])
    pre = stage_coefficients(geom, params)
    assert (pre.sbp.face_even_odd is not None) != (pre.sbp.face_correction is not None)
    assert (pre.sbp.face_even_odd is not None) == (quadrature is None)
    return geom, params, pre, create_ops(pre, params)


def _assert_close(actual, expected, rtol):
    scale = np.max(np.abs(expected))
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=rtol * scale)


def quadrature_id(value):
    """The unmodified velocity rule has reflection-paired nodes and weights."""
    return "paired" if value is None else None
