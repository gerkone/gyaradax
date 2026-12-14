from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.geometry import compute_geometry
from gyaradax.operators.collisions import collision_term
from tests.support.collisions import _base_params, _fmax, _geom, _kinetic_params


@pytest.mark.parametrize("closure", ("native", "sbp_4_1", "sbp_4_2"))
def test_kinetic_timestep_bound_includes_electron_collisions(closure):
    """Electron collisions shorten the timestep of the coupled stage."""
    from gyaradax.operators.precompute import linear_precompute
    from gyaradax.solver.cfl import estimate_linear_timestep
    from gyaradax.solver.prepare import gk_init

    geom = _geom(nvpar=16, nmu=8, ns=8)
    p = replace(
        _kinetic_params(te=0.9, coll_freq=5.0),
        parallel_closure=closure,
        dvp=float(geom["dvp"]),
        sgr_dist=float(geom["sgr_dist"]),
    )
    _, geom, _ = gk_init(geom, p)
    pre = linear_precompute(geom, p)
    st = np.asarray(pre.collisions.stencil)
    assert np.abs(st[1, 0]).max() > 10 * np.abs(st[0]).max()
    dt = float(estimate_linear_timestep(pre, params=p))
    collisionless = replace(p, collisions=False)
    free_dt = estimate_linear_timestep(linear_precompute(geom, collisionless), collisionless)
    assert 0 < dt < float(free_dt)


@pytest.mark.parametrize("closure", ("native", "sbp_4_1", "sbp_4_2"))
@pytest.mark.parametrize("krhomax", (0.0, 0.5), ids=("origin", "finite_ky"))
def test_stage_rhs_applies_collisions(closure, krhomax):
    """Assembled linear_rhs includes the collision operator for every parallel closure."""
    from gyaradax.backends import create_ops
    from gyaradax.operators.precompute import linear_precompute

    geom = compute_geometry(
        q=1.57,
        shat=1.07,
        eps=0.177,
        ns=8,
        nkx=1,
        nky=1,
        nvpar=16,
        nmu=8,
        nperiod=1,
        kxmax=0.0,
        krhomax=krhomax,
    )
    p_on = _base_params(geom, parallel_closure=closure, collisions=True, coll_freq=0.5)
    p_off = replace(p_on, collisions=False)
    pre_on = linear_precompute(geom, p_on)
    pre_off = linear_precompute(geom, p_off)
    ops_on = create_ops(pre_on, p_on)
    ops_off = create_ops(pre_off, p_off)

    vpgr = jnp.asarray(geom["vpgr"], dtype=jnp.float64)
    df = ((_fmax(geom) * vpgr[:, None, None])[:, :, :, None, None] + 0j).astype(jnp.complex128)
    phi, apar, bpar = ops_on.compute_fields(df, geom, p_on, pre_on)

    rhs_on = ops_on.linear_rhs(df, phi, geom, p_on, pre_on, apar=apar, bpar=bpar)
    rhs_off = ops_off.linear_rhs(df, phi, geom, p_off, pre_off, apar=apar, bpar=bpar)
    expected = collision_term(df, p_on, pre_on.collisions)

    assert float(jnp.max(jnp.abs(expected))) > 0
    if closure != "native" and krhomax == 0.0:
        expected = jnp.zeros_like(expected)
    np.testing.assert_allclose(
        np.asarray(rhs_on - rhs_off), np.asarray(expected), rtol=1e-12, atol=1e-13
    )
