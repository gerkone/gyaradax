"""Numerical invariants of species preparation on the two phase-space layouts."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.core.params import GKParams
from gyaradax.geometry import compute_geometry
from gyaradax.operators.precompute import _linear_coefficients
from gyaradax.solver.krylov import slice_ky_geometry


@pytest.fixture(scope="module")
def geometry():
    return compute_geometry(
        q=1.5,
        shat=0.35,
        eps=0.12,
        ns=8,
        nkx=5,
        nky=3,
        nvpar=4,
        nmu=2,
        ikxspace=1,
        krhomax=1.0,
    )


def _kinetic(nsp):
    return GKParams(
        parallel_closure="native",
        adiabatic_electrons=False,
        mas=jnp.array([1.0, 0.04])[:nsp],
        signz=jnp.array([1.0, -1.0])[:nsp],
        vthrat=jnp.array([1.0, 5.0])[:nsp],
        de=jnp.ones(nsp),
        tmp=jnp.ones(nsp),
        rlt=jnp.ones(nsp),
        rln=jnp.ones(nsp),
    )


@pytest.mark.parametrize("idisp", [1, 2])
def test_one_kinetic_species_retains_leading_axis(geometry, idisp):
    grid = dict(geometry, vpgr_rms=0.73, mugr_rms=1.23)
    settings = dict(idisp=idisp, betaprime=0.15, vcor=0.2, uprim=0.3)
    ion = _linear_coefficients(grid, GKParams(parallel_closure="native", **settings))
    kinetic = _linear_coefficients(grid, replace(_kinetic(1), **settings))

    def mapped(pre):
        return pre.species, pre.grid.kx_b, pre.grid.ky_b, pre.native.streaming

    jax.tree.map(
        lambda x, y: np.testing.assert_array_equal(x, y[None]), mapped(kinetic), mapped(ion)
    )

    if idisp == 2:
        par = abs(grid["ffun"] * 0.73)
        trap = abs(grid["bn"] * grid["gfun"] * 1.23)
        np.testing.assert_array_equal(
            ion.species.abs_dum2_par[:, 0, :, 0, 0], jnp.tile(par, (4, 1))
        )
        np.testing.assert_array_equal(
            ion.species.abs_dum2_vp[0, :, :, 0, 0], jnp.tile(trap, (2, 1))
        )
    else:
        np.testing.assert_array_equal(ion.species.abs_dum2_par, abs(ion.species.upar))
        np.testing.assert_array_equal(ion.species.abs_dum2_vp, abs(ion.species.utrap))


@pytest.mark.parametrize("kinetic", [False, True])
@pytest.mark.parametrize("mode", [1, 2, 3])
def test_projection_normalization_and_ky_cut(geometry, kinetic, mode):
    params = replace(
        _kinetic(2) if kinetic else GKParams(parallel_closure="native"),
        disp_par_conserve=mode,
        disp_par_conserve_kycut=float(geometry["krho"][1] * geometry.get("kthnorm", 1.0)),
    )
    pre = _linear_coefficients(geometry, params)
    # Each active dual moment pairs to one with its basis on just the first finite ky.
    proj = pre.native.streaming.projection
    assert (proj.density is None) == (mode != 2)
    weight = pre.fields.field_vp * proj.gyro_weight
    response = pre.species.bessel * pre.species.fmaxwl
    factors = [(proj.speed, proj.current)]
    if proj.density is not None:
        factors.append((1.0, proj.density))
    for i, (left, _) in enumerate(factors):
        for j, (right, norm) in enumerate(factors):
            gram = jnp.sum(weight * left * response * right * norm, axis=(-5, -4))
            expected = jnp.zeros_like(gram)
            if i == j:
                expected = expected.at[..., 1].set(1.0)
            np.testing.assert_allclose(gram, expected, atol=1e-14, rtol=0)


def test_traced_ky_slice_and_rms_gradient(geometry):
    params = replace(_kinetic(2), disp_par_conserve=2, disp_par_conserve_kycut=2.0)

    def prepare(iky, rms):
        block = slice_ky_geometry(geometry, iky)
        pre = _linear_coefficients(dict(block, vpgr_rms=rms), params)
        return pre.native.streaming.projection.current, pre.species.abs_dum2_par

    (basis, damping), (_, tangent) = jax.jit(
        lambda iky, rms: jax.jvp(lambda r: prepare(iky, r), (rms,), (1.0,))
    )(1, 0.75)
    full = _linear_coefficients(geometry, params)
    np.testing.assert_allclose(
        basis, full.native.streaming.projection.current[..., 1:2], rtol=1e-13
    )
    np.testing.assert_allclose(tangent, damping / 0.75, rtol=1e-14)


@pytest.mark.parametrize("kinetic,bpar", [(False, False), (True, False), (True, True)])
def test_sbp_separates_velocity_weights_and_preserves_collisions(geometry, kinetic, bpar):
    params = replace(
        _kinetic(2) if kinetic else GKParams(parallel_closure="native"),
        nlbpar=bpar,
        beta=0.01,
        collisions=True,
        coll_freq_override=True,
        coll_freq=0.1,
    )
    native = _linear_coefficients(geometry, params)
    sbp = _linear_coefficients(geometry, replace(params, parallel_closure="sbp_4_2_linked", sbp_origin="frozen"))
    np.testing.assert_array_equal(native.collisions.stencil, sbp.collisions.stencil)
    assert np.any(native.collisions.stencil)
    for field in ("phi", "bpar") if bpar else ("phi",):
        np.testing.assert_allclose(
            getattr(sbp.fields, f"{field}_mu_weight"),
            getattr(native.fields, f"{field}_mu_weight"),
            rtol=1e-13,
            atol=1e-15,
        )
