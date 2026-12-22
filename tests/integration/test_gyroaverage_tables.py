import jax
import numpy as np
import pytest
import scipy.special as ss

from gyaradax.core.params import GKParams, gkparams_from_config, load_config
from gyaradax.geometry import (
    build_topology,
    compute_continuous_geometry,
    compute_geometry_from_config,
)
from gyaradax.operators.precompute import stage_coefficients
from tests.support.cases import config_path


@pytest.mark.parametrize("kinetic", [False, True])
def test_high_shear_precompute_tables(kinetic):
    config = (
        "kinetic/nonlinear/low_te_gradient.yaml"
        if kinetic
        else "adiabatic/nonlinear/itg_high_shear.yaml"
    )
    cfg = load_config(config_path(config))
    params = gkparams_from_config(cfg, sbp_origin="frozen", nlbpar=kinetic, beta=0.01 if kinetic else 0.0)
    geom = compute_geometry_from_config(cfg)
    pre = stage_coefficients(geom, params)

    ky, kx = np.meshgrid(geom["krho"], geom["kxrh"])
    gyy, gxy, gxx = np.asarray(geom["little_g"]).T[:, :, None, None]
    k = np.sqrt(np.maximum(ky**2 * gyy + 2 * ky * kx * gxy + kx**2 * gxx, 0.0))
    mu = np.asarray(geom["mugr"])[:, None]
    vperp = np.sqrt(2 * mu / np.asarray(geom["bn"]))
    species = np.atleast_1d(np.asarray(params.mas) * params.vthrat / params.signz)
    x = species[:, None, None, None, None] * vperp[:, :, None, None] * k
    if not kinetic:
        assert np.max(x) == pytest.approx(60.22414810990433)
    actual = np.asarray(pre.species.bessel).reshape(x.shape)
    np.testing.assert_allclose(actual, ss.jv(0, x), rtol=0, atol=8e-15)
    if kinetic:
        reference = np.divide(2 * ss.jv(1, x), x, out=np.ones_like(x), where=x != 0)
        factor = (2 * np.asarray(params.tmp) / params.signz)[:, None] * mu.T
        actual = np.asarray(pre.fields.bpar_chi_factor).reshape(x.shape)
        normalized = actual / factor[:, :, None, None, None]
        np.testing.assert_allclose(normalized, reference, rtol=0, atol=8e-15)


def test_fixed_topology_precompute_shear_gradient():
    topo = build_topology(9, 4, 2, 8)
    params = GKParams(backend="jax", parallel_closure="native", adiabatic_electrons=True)

    def edge_weight(shear):
        geom = compute_continuous_geometry(
            q=4.57,
            shat=shear,
            eps=0.19,
            ns=8,
            nkx=9,
            nky=4,
            nvpar=4,
            nmu=4,
            ikxspace=2,
            krhomax=1.4,
            topology=topo,
        )
        return stage_coefficients(geom, params).species.bessel[0, -1, 0, -1, -1]

    shear, step = 3.07514, 1e-5
    finite_difference = (edge_weight(shear + step) - edge_weight(shear - step)) / (2 * step)
    derivative = jax.jit(jax.grad(edge_weight))(shear)
    assert abs(derivative) > 1e-4
    np.testing.assert_allclose(derivative, finite_difference, rtol=2e-7)
