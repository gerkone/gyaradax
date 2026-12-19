"""The gather used by the nonlinear CFL estimate matches the scatter it replaces, bit for bit."""

import jax
import jax.numpy as jnp
import numpy as np

import gyaradax.solver.cfl as cfl
from gyaradax.backends.jax import spectral
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.rk4 import gksolve
from tests.support.cases import noisy_case

GRID = dict(nvpar=8, nmu=2, ns=8, nkx=11, nky=5)


def _reference_pack(x, jind, mrad, width):
    out = jnp.zeros((*x.shape[:-2], mrad, width), dtype=jnp.complex128)
    return out.at[..., jind, : x.shape[-1]].set(x)


def _bits(x):
    return np.atleast_1d(np.asarray(x)).view(np.uint8)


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
        return jax.jit(lambda p, a: cfl.estimate_nl_timestep(p, pre, 1e30, 0.95, apar=a))(phi, apar)

    fields = []
    for amp in (1e-8, 1e-3, 1.0, 1e3):
        phi = amp * (rng.standard_normal((ns, nkx, nky)) + 1j * rng.standard_normal((ns, nkx, nky)))
        apar = amp * (
            rng.standard_normal((ns, nkx, nky)) + 1j * rng.standard_normal((ns, nkx, nky))
        )
        fields.append((jnp.asarray(phi), jnp.asarray(apar)))
    new = [estimate(p, a) for p, a in fields] + [estimate(p, None) for p, _ in fields]
    monkeypatch.setattr(cfl, "pack_half_spectrum", _reference_pack)
    jax.clear_caches()
    old = [estimate(p, a) for p, a in fields] + [estimate(p, None) for p, _ in fields]
    for a, b in zip(new, old):
        np.testing.assert_array_equal(_bits(a), _bits(b))


def test_adaptive_trajectory_matches_scatter(monkeypatch):
    df, geometry, params, state = _em_case(fac_dtim_nl=1e-5)
    pre = linear_precompute(geometry, params)

    def run():
        jax.clear_caches()
        df_out, (phi, _), _, info = gksolve(
            df, geometry, params, state, 4, pre=pre, return_dt_info=True
        )
        dt_used = np.asarray(info["dt_used"])
        dt_nl = np.asarray(info["dt_nl"])
        # A substage estimate from step i must set the timestep for step i+1.
        binding = dt_nl[:-1] < np.minimum(info["dt_input"], info["dt_lin"][:-1])
        assert np.any(binding & (dt_used[1:] == dt_nl[:-1])), (
            "nonlinear CFL never set the next timestep"
        )
        return df_out, phi, dt_used, dt_nl

    new = run()
    monkeypatch.setattr(cfl, "pack_half_spectrum", _reference_pack)
    monkeypatch.setattr(spectral, "pack_half_spectrum", _reference_pack)
    old = run()
    for a, b in zip(new, old):
        np.testing.assert_array_equal(_bits(a), _bits(b))
