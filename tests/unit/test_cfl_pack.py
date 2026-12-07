"""The gather used by the nonlinear CFL estimate matches the scatter it replaces, bit for bit."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import noisy_case  # type: ignore[import-not-found]

import gyaradax.solver.cfl as cfl
import gyaradax.solver.rk4 as rk4
from gyaradax.precompute import linear_precompute
from gyaradax.operators.precompute import (
    build_jind,
    pack_half_spectrum,
    pack_half_spectrum_gather,
)
from gyaradax.solver import gksolve

GRID = dict(nvpar=8, nmu=2, ns=8, nkx=11, nky=5)


def _bits(x):
    return np.atleast_1d(np.asarray(x)).view(np.uint8)


@pytest.mark.parametrize("nkx,nky,mrad,mphiw3", [(11, 5, 18, 8), (85, 32, 128, 49), (255, 64, 384, 97)])
@pytest.mark.parametrize("dtype", [np.complex128, np.float64])
def test_gather_matches_scatter(nkx, nky, mrad, mphiw3, dtype):
    rng = np.random.default_rng(nkx)
    jind = build_jind(nkx, mrad, (nkx - 1) // 2)
    x = jnp.asarray(rng.standard_normal((3, 2, nkx, nky)).astype(dtype))
    ref = pack_half_spectrum(x, jind, mrad, mphiw3)
    out = pack_half_spectrum_gather(x, jind, mrad, mphiw3)
    assert out.dtype == ref.dtype and out.shape == ref.shape
    np.testing.assert_array_equal(_bits(out), _bits(ref))
    vmapped = jax.jit(jax.vmap(lambda y: pack_half_spectrum_gather(y, jind, mrad, mphiw3)))(x)
    np.testing.assert_array_equal(_bits(vmapped), _bits(ref))


def _em_case(**overrides):
    return noisy_case(
        "em/nl_em_apar.yaml",
        GRID,
        dict(non_linear=True, adaptive_dt=True, backend="jax", **overrides),
    )


def test_nl_timestep_matches_scatter(monkeypatch):
    _, geometry, params, _ = _em_case()
    pre = linear_precompute(geometry, params)
    ns, nkx, nky = len(geometry["ints"]), len(geometry["kxrh"]), len(geometry["krho"])
    rng = np.random.default_rng(0)

    def estimate(phi, apar):
        return jax.jit(lambda p, a: cfl.estimate_nl_timestep(p, pre, None, 1e30, 0.95, apar=a))(phi, apar)

    fields = []
    for amp in (1e-8, 1e-3, 1.0, 1e3):
        phi = amp * (rng.standard_normal((ns, nkx, nky)) + 1j * rng.standard_normal((ns, nkx, nky)))
        apar = amp * (rng.standard_normal((ns, nkx, nky)) + 1j * rng.standard_normal((ns, nkx, nky)))
        fields.append((jnp.asarray(phi), jnp.asarray(apar)))
    new = [estimate(p, a) for p, a in fields] + [estimate(p, None) for p, _ in fields]
    monkeypatch.setattr(cfl, "pack_half_spectrum_gather", pack_half_spectrum)
    jax.clear_caches()
    old = [estimate(p, a) for p, a in fields] + [estimate(p, None) for p, _ in fields]
    for a, b in zip(new, old):
        np.testing.assert_array_equal(_bits(a), _bits(b))


def test_adaptive_trajectory_matches_scatter(monkeypatch):
    df, geometry, params, state = _em_case(fac_dtim_nl=1e-5)
    pre = linear_precompute(geometry, params)

    def run():
        jax.clear_caches()
        df_out, (phi, _), _, info = gksolve(df, geometry, params, state, 4, pre=pre, return_dt_info=True)
        dt_used = np.asarray(info["dt_used"])
        dt_nl = np.asarray(info["dt_nl"])
        # A substage estimate from step i must set the timestep for step i+1.
        binding = dt_nl[:-1] < np.minimum(info["dt_input"], info["dt_lin"][:-1])
        assert np.any(binding & (dt_used[1:] == dt_nl[:-1])), (
            "nonlinear CFL never set the next timestep"
        )
        return df_out, phi, dt_used, dt_nl

    new = run()
    monkeypatch.setattr(rk4, "pack_half_spectrum_gather", pack_half_spectrum)
    monkeypatch.setattr(cfl, "pack_half_spectrum_gather", pack_half_spectrum)
    old = run()
    for a, b in zip(new, old):
        np.testing.assert_array_equal(_bits(a), _bits(b))
