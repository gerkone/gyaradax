import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.core.params import GKParams
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.initialization import init_f
from gyaradax.solver.rk4 import default_state, gksolve
from tests.support.backends import LINEAR_SOLVERS

pytestmark = pytest.mark.reference


@jax.jit
def _step_jitted(prev_df, geom, params, state, pre):
    return gksolve(prev_df, geom, params, state, n_steps=1, pre=pre)


def test_geometry_has_connectivity_and_active_linear_keys(lin_geom):
    geom = lin_geom
    ns = len(geom["ints"])
    nkx = len(geom["kxrh"])
    nky = len(geom["krho"])

    expected_keys = [
        "gfun",
        "dfun",
        "mode_label",
        "ixplus",
        "ixminus",
        "ixzero",
        "iyzero",
        "pos_par_grid_class",
        "s_shift",
        "kx_shift",
        "valid_shift",
    ]
    for key in expected_keys:
        assert key in geom

    assert geom["gfun"].shape == (ns,)
    assert geom["dfun"].shape == (ns, 3)
    assert geom["mode_label"].shape == (nkx, nky)

    ixzero = int(geom["ixzero"])
    iyzero = int(geom["iyzero"])
    assert ixzero == int(np.argmin(np.abs(np.asarray(geom["kxrh"]))))
    assert iyzero == int(np.argmin(np.abs(np.asarray(geom["krho"]))))


@pytest.mark.parametrize("normalize", [True, False], ids=["normalized", "raw"])
def test_init_f_contract(lin_geom, lin_shape, normalize):
    df = init_f(
        lin_geom,
        amp_init_real=1.0e-4,
        normalize_per_toroidal_mode=normalize,
    )
    assert df.shape == lin_shape
    assert df.dtype == jnp.complex128


@pytest.mark.parametrize("backend", LINEAR_SOLVERS)
def test_gksolve_contract(lin_geom, lin_shape, backend):
    prev_df = jnp.zeros(lin_shape, dtype=jnp.complex128)
    params = GKParams(dt=0.01, naverage=40, backend=backend)
    state = default_state(nky=len(lin_geom["krho"]))

    next_df, (phi, fluxes), _ = gksolve(prev_df, lin_geom, params, state, n_steps=1)
    pflux, eflux, vflux = fluxes

    assert next_df.shape == lin_shape
    assert phi.shape == (lin_shape[2], lin_shape[3], lin_shape[4])
    assert all(isinstance(f, jnp.ndarray) and f.shape == () for f in [pflux, eflux, vflux])


@pytest.mark.parametrize("backend", LINEAR_SOLVERS)
def test_gksolve_zero_input_invariance(lin_geom, lin_shape, backend):
    prev_df = jnp.zeros(lin_shape, dtype=jnp.complex128)
    params = GKParams(dt=0.01, naverage=40, backend=backend)
    state = default_state(nky=len(lin_geom["krho"]))

    pre = linear_precompute(lin_geom, params)
    next_df, (phi, fluxes), next_state = _step_jitted(prev_df, lin_geom, params, state, pre)

    assert jnp.allclose(next_df, 0.0)
    assert jnp.allclose(phi, 0.0)
    assert all(jnp.allclose(f, 0.0) for f in fluxes)
    assert next_state.step == 1
