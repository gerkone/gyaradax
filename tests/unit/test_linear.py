from dataclasses import replace
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.core.params import GKParams
from gyaradax.io.gkw import poten_files
from gyaradax.operators.poisson import (
    _phi_adiabatic,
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
        "iyzero": 0,
        "ixzero": 0,
    }


def test_phi_adiabatic_no_zonal_bug():
    """Confirms Fix: calculate_phi_adiabatic works correctly when has_zonal=0."""
    nkx, nky, ns, nvpar, nmu = 1, 1, 4, 4, 3

    geometry = _small_adiabatic_geometry()

    params = GKParams(adiabatic_electrons=True, parallel_closure="native")
    typed_geometry = cast(dict[str, jnp.ndarray], geometry)
    gt = geom_tensors(typed_geometry, params=params)

    # has_zonal should be 0.0 because krho[0] != 0
    assert gt.has_zonal == 0.0

    key = jax.random.PRNGKey(42)
    df = jax.random.normal(key, (nvpar, nmu, ns, nkx, nky)).astype(jnp.complex128)

    # Reference
    phi_ref = _phi_adiabatic(gt, df)

    # Optimized path
    phi_new = calculate_phi_adiabatic(df, *precompute_phi_adiabatic(gt))

    diff = float(jnp.linalg.norm(phi_new - phi_ref))
    assert diff < 1e-12, f"calculate_phi_adiabatic deviates from _phi_adiabatic; diff={diff:.3e}"


def test_phi_adiabatic_electron_temperature():
    """Adiabatic phi uses the electrons' own temperature and density."""
    geometry = cast(dict[str, jnp.ndarray], _small_adiabatic_geometry())
    df = jax.random.normal(jax.random.PRNGKey(0), (4, 3, 4, 1, 1)).astype(jnp.complex128)

    base = GKParams(adiabatic_electrons=True, parallel_closure="native")
    phi_default = _phi_adiabatic(geom_tensors(geometry, base), df)
    explicit = replace(base, tmp_e=1.0, de_e=1.0)
    assert jnp.array_equal(_phi_adiabatic(geom_tensors(geometry, explicit), df), phi_default)

    params = replace(base, tmp_e=2.0, de_e=1.0)
    gt = jax.tree.map(
        lambda v: jnp.squeeze(v, axis=0) if v.ndim == 6 else v, geom_tensors(geometry, params)
    )
    weight = gt.signz * gt.de * gt.intmu * gt.intvp * gt.bessel * gt.bn
    raw = jnp.sum(weight * df, axis=(0, 1))
    denom = gt.signz ** 2 * gt.de * (1.0 - gt.gamma) / gt.tmp + 1.0 / 2.0
    expected = raw / jnp.squeeze(denom, axis=(0, 1))
    np.testing.assert_allclose(_phi_adiabatic(geom_tensors(geometry, params), df), expected, rtol=1e-12)


def test_poten_files(tmp_path):
    for name in ("Poten00000018", "Poten00000003", "Poten00000009", "K01", "input.dat"):
        (tmp_path / name).write_text("")
    names, slices = poten_files(str(tmp_path))
    assert names == ["Poten00000003", "Poten00000009", "Poten00000018"]
    np.testing.assert_array_equal(slices, [2, 8, 17])
