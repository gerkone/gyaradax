"""AD, JIT and traced-topology tests for compute_continuous_geometry."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from gyaradax.geometry import build_topology, compute_continuous_geometry


def test_compute_continuous_geometry_is_grad_able():
    """jax.grad through compute_continuous_geometry w.r.t. q returns finite non-zero."""
    ns, nkx, nky, ikxspace = 16, 85, 32, 5
    topo = build_topology(nkx, nky, ikxspace, ns)

    def loss(q):
        g = compute_continuous_geometry(
            q=q, shat=0.8, eps=0.18, ns=ns, nkx=nkx, nky=nky,
            nvpar=32, nmu=8, vpar_max=3.0, nperiod=1,
            kxmax=1.0, krhomax=1.4, ikxspace=ikxspace,
            signB=1.0, Rref=100.0, geom_type="circ", topology=topo,
        )
        return jnp.sum(g["little_g"])

    grad = float(jax.grad(loss)(jnp.array(1.4, dtype=jnp.float64)))
    assert np.isfinite(grad) and grad != 0.0


def test_compute_continuous_geometry_is_jit_able():
    """jax.jit of compute_continuous_geometry matches non-jit bit-for-bit."""
    ns, nkx, nky, ikxspace = 16, 85, 32, 5
    topo = build_topology(nkx, nky, ikxspace, ns)

    def f(q, shat, eps):
        return compute_continuous_geometry(
            q=q, shat=shat, eps=eps, ns=ns, nkx=nkx, nky=nky,
            nvpar=32, nmu=8, vpar_max=3.0, nperiod=1,
            kxmax=1.0, krhomax=1.4, ikxspace=ikxspace,
            signB=1.0, Rref=100.0, geom_type="circ", topology=topo,
        )

    q0, s0, e0 = jnp.array(1.4), jnp.array(0.8), jnp.array(0.18)
    out_ref = f(q0, s0, e0)
    out_jit = jax.jit(f)(q0, s0, e0)
    for k in out_ref:
        a = np.asarray(out_ref[k]); b = np.asarray(out_jit[k])
        if np.issubdtype(a.dtype, np.floating):
            assert np.allclose(a, b, atol=1e-12), f"jit mismatch on key {k}"
        else:
            assert np.array_equal(a, b), f"jit mismatch (int/bool) on key {k}"


@pytest.mark.parametrize("shat", [0.8, -0.8])
@pytest.mark.parametrize("nperiod,signJ", [(1, 1.0), (2, -1.0)])
def test_prebuilt_topology_follows_traced_shear(shat, nperiod, signJ):
    """Under jit, a both-orientation topology connects kx as the concrete topology=None path does."""
    ns, nkx, nky, ikxspace = 16, 43, 16, 5
    topo = build_topology(nkx, nky, ikxspace, ns, nperiod=nperiod)
    kw = dict(ns=ns, nkx=nkx, nky=nky, nvpar=16, nmu=4, vpar_max=3.0, nperiod=nperiod, signJ=signJ, kxmax=1.0,
              krhomax=1.4, ikxspace=ikxspace, signB=1.0, Rref=100.0, geom_type="circ")
    ref = compute_continuous_geometry(q=1.4, shat=shat, eps=0.18, **kw)
    got = jax.jit(lambda s: compute_continuous_geometry(q=1.4, shat=s, eps=0.18, topology=topo, **kw))(
        jnp.array(shat)
    )
    for k in ("ixplus", "ixminus", "pos_par_grid_class", "s_shift", "kx_shift", "valid_shift"):
        assert np.array_equal(np.asarray(got[k]), np.asarray(ref[k])), k


def _check_boundaries(g, periodic):
    nx, ny = g["ixplus"].shape
    ix = np.broadcast_to(np.arange(nx)[:, None], (nx, ny))
    for key in ("ixplus", "ixminus"):
        np.testing.assert_array_equal(g[key], ix if periodic else -1)
    assert np.unique(g["mode_label"]).size == nx * ny
    if periodic:
        np.testing.assert_array_equal(g["pos_par_grid_class"], 0)
    else:
        np.testing.assert_array_equal(g["pos_par_grid_class"][:, 0, 0], [-2, -1, 0, 0, 0, 0, 1, 2])
    for offset in range(-4, 5):
        for s in range(8):
            valid = periodic or 0 <= s + offset < 8
            idx = (offset + 4, s)
            np.testing.assert_array_equal(g["valid_shift"][idx], valid)
            if valid:
                np.testing.assert_array_equal(g["kx_shift"][idx], ix)
                np.testing.assert_array_equal(g["s_shift"][idx], (s + offset) % 8)


def test_zero_shear_self_links_and_independent_mode_labels():
    grid = dict(nkx=7, nky=4, ns=8, ikxspace=2)
    kw = dict(**grid, q=1.4, eps=0.19, nvpar=4, nmu=2, kxmax=1.5, krhomax=0.3)
    _check_boundaries(compute_continuous_geometry(**kw, shat=0.0), True)
    topo = build_topology(**grid)

    @jax.jit
    def geometry(shat):
        return compute_continuous_geometry(**kw, shat=shat, topology=topo)

    for shear in (0.8, 0.0, -0.8):
        g = geometry(shear)
        if shear == 0:
            _check_boundaries(g, True)
        else:
            assert int(g["ixplus"][3, 1]) == (5 if shear > 0 else 1)


def test_single_mode_uses_physical_ky_with_prebuilt_topology():
    grid = dict(nkx=1, nky=1, ns=8, ikxspace=1)
    kw = dict(**grid, q=1.4, shat=0.78, eps=0.19, nvpar=4, nmu=2)
    topo = build_topology(**grid)

    @jax.jit
    def geometry(ky):
        return compute_continuous_geometry(**kw, krhomax=ky, topology=topo)

    for ky in (0.3, 1e-13, 0.0):
        for g in (compute_continuous_geometry(**kw, krhomax=ky), geometry(ky)):
            _check_boundaries(g, ky == 0)
            assert g["parseval"][0] == (1 if ky == 0 else 2)
