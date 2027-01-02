from dataclasses import replace
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import i0e

from gyaradax.core.params import GKParams
from gyaradax.io.gkw import poten_files
from gyaradax.operators.poisson import (
    calculate_phi,
    calculate_phi_adiabatic,
    geom_tensors,
    precompute_phi_adiabatic,
)


def _small_adiabatic_geometry():
    nky, ns, nvpar, nmu = 1, 4, 4, 3
    krho = jnp.array([0.426], dtype=jnp.float64)
    kxrh = jnp.array([0.0], dtype=jnp.float64)
    return {
        "krho": krho,
        "kxrh": kxrh,
        "ints": jnp.ones(ns),
        "intmu": jnp.ones(nmu),
        "intvp": jnp.ones(nvpar),
        "vpgr": jnp.linspace(-3, 3, nvpar),
        "mugr": jnp.linspace(0, 1, nmu),
        "bn": jnp.ones(ns),
        "ffun": jnp.ones(ns),
        "efun": jnp.ones(ns),
        "rfun": jnp.ones(ns),
        "bt_frac": jnp.ones(ns),
        "parseval": jnp.ones(nky),
        "little_g": jnp.zeros((ns, 3)).at[:, 0].set(1.0),
        "mas": 1.0,
        "tmp": 1.0,
        "de": 1.0,
        "signz": 1.0,
        "signB": 1.0,
        "vthrat": 1.0,
    }


def test_phi_adiabatic_electron_temperature():
    """Adiabatic phi uses the electrons' own temperature and density."""
    geometry = cast(dict[str, jnp.ndarray], _small_adiabatic_geometry())
    df = jax.random.normal(jax.random.PRNGKey(0), (4, 3, 4, 1, 1)).astype(jnp.complex128)

    base = GKParams(adiabatic_electrons=True, parallel_closure="native")
    phi_default = calculate_phi(geom_tensors(geometry, base), df)
    explicit = replace(base, tmp_e=1.0, de_e=1.0)
    assert jnp.array_equal(calculate_phi(geom_tensors(geometry, explicit), df), phi_default)

    params = replace(base, tmp_e=2.0, de_e=1.0)
    gt = jax.tree.map(
        lambda v: jnp.squeeze(v, axis=0) if v.ndim == 6 else v, geom_tensors(geometry, params)
    )
    weight = gt.signz * gt.de * gt.intmu * gt.intvp * gt.bessel * gt.bn
    raw = jnp.sum(weight * df, axis=(0, 1))
    denom = gt.polarization + 1.0 / 2.0
    expected = raw / jnp.squeeze(denom, axis=(0, 1))
    np.testing.assert_allclose(
        calculate_phi(geom_tensors(geometry, params), df), expected, rtol=1e-12
    )


@pytest.mark.parametrize("scale", [1.0, 1e16, 1e-16])
@pytest.mark.parametrize("axis", [[0.0, 0.6], [0.6]])
def test_adiabatic_zonal_density(scale, axis):
    """Compare the potential with the coupled surface equation."""
    geometry = _small_adiabatic_geometry()
    geometry.update(
        krho=jnp.array([0.0]),
        kxrh=jnp.array(axis),
        ints=jnp.array([0.1, 0.2, 0.3, 0.4]),
        little_g=jnp.ones((4, 3)).at[:, 1].set(0),
        bn=jnp.linspace(0.8, 1.2, 4),
    )
    p = GKParams(parallel_closure="native", signz=2.0, de=0.4 * scale, de_e=0.7 * scale, tmp_e=1.5)
    gt = geom_tensors(geometry, p)
    df = jax.random.normal(jax.random.key(42), (4, 3, 4, len(axis), 1), dtype=jnp.complex128)
    charge = p.signz * p.de * jnp.sum(gt.bn * gt.bessel * df, axis=(0, 1, 2))
    b = 0.5 * (axis[-1] / (p.signz * np.asarray(geometry["bn"]))) ** 2
    polar = p.signz**2 * p.de * (1 - i0e(b)) / p.tmp
    weights = np.asarray(geometry["ints"])
    matrix = np.diag(polar) + p.de_e / p.tmp_e * (np.eye(4) - weights)
    expected = np.linalg.solve(matrix, charge[:, -1, 0])
    phi = calculate_phi(geometry, df, p)
    np.testing.assert_allclose(phi[:, -1, 0], expected, rtol=2e-13)
    if axis[0] == 0:
        q = charge[:, 0, 0]
        np.testing.assert_allclose(phi[:, 0, 0], (q - weights @ q) * (p.tmp_e / p.de_e), rtol=2e-13)


def test_adiabatic_small_polarization():
    """Recover a constant zonal solution below the cancellation scale of one minus Gamma."""
    geometry = _small_adiabatic_geometry()
    geometry.update(
        krho=jnp.zeros(1), kxrh=jnp.array([1e-9]), little_g=jnp.eye(3)[2][None, :].repeat(4, 0)
    )
    p = GKParams(parallel_closure="native")
    gt = geom_tensors(geometry, p)
    df = jnp.full((4, 3, 4, 1, 1), 0.5e-18 / 12)
    np.testing.assert_allclose(
        calculate_phi_adiabatic(df, *precompute_phi_adiabatic(gt)), 1.0, rtol=1e-13
    )


def test_poten_files(tmp_path):
    for name in ("Poten00000018", "Poten00000003", "Poten00000009", "K01", "input.dat"):
        (tmp_path / name).write_text("")
    names, slices = poten_files(str(tmp_path))
    assert names == ["Poten00000003", "Poten00000009", "Poten00000018"]
    np.testing.assert_array_equal(slices, [2, 8, 17])
