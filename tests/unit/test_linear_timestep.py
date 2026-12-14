"""Fixed-dt runs: an input dt above the linear stability estimate is reduced to it, as in GKW."""

import os
from dataclasses import replace

import jax
import numpy as np
import pytest
from conftest import noisy_case  # type: ignore[import-not-found]
from omegaconf import OmegaConf

from gyaradax.solver.cfl import estimate_linear_timestep
from gyaradax.cli import main
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.rk4 import gksolve

GRID = dict(nvpar=8, nmu=2, ns=8, nkx=11, nky=5)
N_STEPS = 6
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _case(dt_factor):
    df, geometry, params, state = noisy_case(
        "kinetic/nonlinear/benchmark.yaml",
        GRID,
        dict(non_linear=False, adaptive_dt=False, backend="jax"),
    )
    pre = linear_precompute(geometry, params)
    dt_lin = float(estimate_linear_timestep(pre, params=params))
    return df, geometry, replace(params, dt=dt_factor * dt_lin), state, pre, dt_lin


def test_dt_above_the_estimate_runs_as_if_the_estimate_were_given():
    df, geometry, params, state, pre, dt_lin = _case(3.0)
    out = gksolve(df, geometry, params, state, N_STEPS, pre=pre, return_dt_info=True)
    ref = gksolve(df, geometry, replace(params, dt=dt_lin), state, N_STEPS, pre=pre)
    np.testing.assert_array_equal(np.asarray(out[3]["dt_used"]), dt_lin)
    np.testing.assert_array_equal(np.asarray(out[3]["dt_lin"]), dt_lin)
    assert float(out[2].time) == pytest.approx(N_STEPS * dt_lin, rel=1e-12)
    np.testing.assert_array_equal(np.asarray(out[0]), np.asarray(ref[0]))
    # growth rates are taken over the time actually stepped
    np.testing.assert_array_equal(
        np.asarray(out[2].last_growth_rate), np.asarray(ref[2].last_growth_rate)
    )


def test_dt_below_the_estimate_is_kept():
    df, geometry, params, state, pre, _ = _case(0.5)
    out = gksolve(df, geometry, params, state, N_STEPS, pre=pre, return_dt_info=True)
    np.testing.assert_array_equal(np.asarray(out[3]["dt_used"]), params.dt)
    assert float(out[2].time) == pytest.approx(N_STEPS * params.dt, rel=1e-12)


def test_traced_precompute_caps_the_step_dt():
    df, geometry, params, state, pre, dt_lin = _case(3.0)
    run = jax.jit(
        lambda d, p: gksolve(d, geometry, params, state, N_STEPS, pre=p, return_dt_info=True)
    )
    traced = run(df, pre)
    concrete = gksolve(df, geometry, params, state, N_STEPS, pre=pre)
    np.testing.assert_allclose(np.asarray(traced[3]["dt_used"]), dt_lin, rtol=1e-14)
    assert float(traced[2].time) == pytest.approx(N_STEPS * dt_lin, rel=1e-12)
    np.testing.assert_allclose(
        np.asarray(traced[0]), np.asarray(concrete[0]), rtol=1e-10, atol=1e-20
    )
    np.testing.assert_allclose(
        np.asarray(traced[2].last_growth_rate), np.asarray(concrete[2].last_growth_rate), rtol=1e-8
    )


def test_cli_reports_and_uses_the_reduced_dt(tmp_path, capsys):
    cfg = OmegaConf.load(
        os.path.join(REPO_ROOT, "configs", "kinetic", "nonlinear", "benchmark.yaml")
    )
    for key, value in GRID.items():
        cfg.grid[key] = value
    cfg.solver.non_linear = False
    cfg.solver.adaptive_dt = False
    cfg.solver.dt = 1.0
    path = tmp_path / "linear.yaml"
    OmegaConf.save(cfg, path)
    out = str(tmp_path / "run")
    argv = [
        "run",
        str(path),
        "--from-scratch",
        "--backend",
        "jax",
        "--n-steps",
        "4",
        "--output-dir",
        out,
    ]
    assert main(argv) == 0
    assert "linear timestep automatically reduced: dt 1.0000e+00 ->" in capsys.readouterr().out
    snap = max(f for f in os.listdir(out) if f.startswith("step_") and f.endswith(".npz"))
    with np.load(os.path.join(out, snap)) as ck:
        assert 0.0 < float(ck["time"]) < 4 * 1.0 * 0.5


@pytest.mark.parametrize("model", ["adiabatic", "kinetic_es", "kinetic_em"])
@pytest.mark.parametrize("collisions", [False, True], ids=["collisionless", "collisional"])
def test_filtered_cap_against_the_full_operator(model, collisions):
    """Use the full-grid stage for the reference, including its zonal response and collisions."""
    import jax.numpy as jnp
    from scipy.optimize import brentq

    from gyaradax.backends import create_ops
    from gyaradax.core.params import GKParams
    from gyaradax.geometry import compute_geometry

    geo = compute_geometry(
        q=1.5,
        shat=3.0,
        eps=0.18,
        ns=8,
        nkx=3,
        nky=2,
        nvpar=4,
        nmu=2,
        ikxspace=1,
        krhomax=0.4,
        kxmax=0.5,
    )
    p = GKParams(
        backend="jax",
        collisions=collisions,
        coll_freq=0.2 if collisions else 0.0,
        coll_freq_override=collisions,
    )
    if model != "adiabatic":
        em = model == "kinetic_em"
        p = replace(
            p,
            adiabatic_electrons=False,
            beta=0.005 if em else 0.0,
            nlapar=em,
            nlbpar=em,
            mas=jnp.array([1.0, 0.04]),
            vthrat=jnp.array([1.0, 5.0]),
            signz=jnp.array([1.0, -1.0]),
            tmp=jnp.ones(2),
            de=jnp.ones(2),
            rlt=jnp.ones(2),
            rln=jnp.ones(2),
        )
    pre = linear_precompute(geo, p)
    ops = create_ops(pre, p)
    shape = jnp.broadcast_shapes(pre.species.bessel.shape, pre.species.fmaxwl.shape)
    n = np.prod(shape[:-1])

    def column(x):
        g = jnp.broadcast_to(x.reshape(shape[:-1] + (1,)), shape)
        return ops.linear_stage(g, geo, p, pre)[0].reshape(n, shape[-1])

    cols = jax.jit(jax.vmap(column))(jnp.eye(n, dtype=jnp.complex128))
    spectrum = np.linalg.eigvals(np.asarray(cols).transpose(2, 1, 0)).ravel()
    damped = spectrum[spectrum.real <= 0]

    def gain(h):
        z = h * damped
        return np.max(np.abs(1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24))

    # Stationary modes can give exactly unit gain throughout the stable interval.
    # Solve on each nonzero ray independently.
    def crossing(value):
        ray = value / abs(value)

        def boundary(r):
            z = r * ray
            return abs(1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24) - 1

        return brentq(boundary, 2.5, 3.1) / abs(value)

    expected = min(crossing(v) for v in damped if v != 0)
    limit = float(pre.linear_dt_limit)
    assert 0.80 * expected <= limit <= expected * (1 + 1e-12)
    assert gain(float(estimate_linear_timestep(pre, p))) <= 1 + 1e-12


def test_filtered_cap_on_origin_only_collisional_grid():
    """Origin-only (kx=0, ky=0) collisional grid produces a tight, valid RK4 modal cap."""
    import jax.numpy as jnp
    from scipy.optimize import brentq

    from gyaradax.backends import create_ops
    from gyaradax.core.params import GKParams
    from gyaradax.geometry import compute_geometry

    geo = compute_geometry(
        q=1.5, shat=0.8, eps=0.15, ns=8, nkx=1, nky=1, nvpar=8, nmu=4, kxmax=0.0, krhomax=0.0
    )
    p = GKParams(backend="jax", collisions=True, coll_freq=0.5, coll_freq_override=True)
    pre = linear_precompute(geo, p)
    ops = create_ops(pre, p)
    shape = jnp.broadcast_shapes(pre.species.bessel.shape, pre.species.fmaxwl.shape)
    n = np.prod(shape)

    def column(x):
        return ops.linear_stage(x.reshape(shape), geo, p, pre)[0].reshape(n)

    cols = jax.jit(jax.vmap(column))(jnp.eye(n, dtype=jnp.complex128))
    spectrum = np.linalg.eigvals(np.asarray(cols).T)
    damped = spectrum[spectrum.real <= 1e-12]

    def crossing(value):
        ray = (min(value.real, 0.0) + 1j * value.imag) / abs(value)
        return brentq(
            lambda r: abs(1 + r * ray * (1 + r * ray * (0.5 + r * ray * (1 / 6 + r * ray / 24)))) - 1,
            2.5,
            3.1,
        ) / abs(value)

    expected = min(crossing(v) for v in damped if abs(v) > 1e-12)
    limit = float(pre.linear_dt_limit)
    assert 0.80 * expected <= limit <= expected * (1 + 1e-12)


def test_filtered_probe_on_dense_nonnormal_and_slow_operators():
    import jax.numpy as jnp
    from scipy.optimize import brentq

    from gyaradax.solver.filtered_probe import block_stability_limit

    def crossing(value):
        def boundary(radius):
            z = radius * value / abs(value)
            return abs(1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24) - 1

        return brentq(boundary, 2.5, 3.1) / abs(value)

    # Non-normal upper-triangular mixture with stationary, damped, oscillatory, and growing modes.
    modes = jnp.array([0.0, -70.0, 90j, -40.0 - 85j, 1.0 + 3j], dtype=jnp.complex128)
    upper = jnp.diag(modes) + jnp.diag(jnp.array([0.0, 15.0, 20.0, 10.0], dtype=jnp.complex128), k=1)
    q, _ = jnp.linalg.qr(jax.random.normal(jax.random.key(42), (5, 5), dtype=jnp.complex128))
    operator = q @ upper @ q.conj().T
    cap = float(
        jax.jit(lambda key: block_stability_limit(lambda g: operator @ g, (5,), key))(
            jax.random.key(4)
        )
    )
    first_exit = min(crossing(complex(v)) for v in modes[1:4])
    assert 0.85 * first_exit <= cap <= first_exit

    # Slow operator with h* > 5 must not be clamped to tau <= 1.
    slow_modes = jnp.array([0.0, -0.4, 0.5j], dtype=jnp.complex128)
    slow_op = jnp.diag(slow_modes)
    slow_cap = float(
        jax.jit(lambda key: block_stability_limit(lambda g: slow_op @ g, (3,), key))(
            jax.random.key(7)
        )
    )
    slow_exit = min(crossing(complex(v)) for v in slow_modes[1:])
    assert slow_exit > 5.0
    assert 0.85 * slow_exit <= slow_cap <= slow_exit


def test_filtered_probe_on_stationary_operator_is_finite():
    import jax.numpy as jnp

    from gyaradax.solver.filtered_probe import block_stability_limit

    cap = jax.jit(lambda: block_stability_limit(jnp.zeros_like, (5,), jax.random.key(42)))()
    assert 0 < float(cap) < np.inf


def test_linear_stability_limit_rejects_nan_operator():
    import jax.numpy as jnp

    from gyaradax.core.params import GKParams
    from gyaradax.geometry import compute_geometry
    from gyaradax.solver.cfl import linear_stability_limit

    geo = compute_geometry(q=1.5, shat=0.8, eps=0.15, ns=8, nkx=1, nky=1, nvpar=4, nmu=2, krhomax=0.4)
    p = GKParams(backend="jax")
    pre = linear_precompute(geo, p)
    bad_pre = replace(pre, species=replace(pre.species, fmaxwl=jnp.full_like(pre.species.fmaxwl, jnp.nan)))
    with pytest.raises((ValueError, jax.errors.JaxRuntimeError), match="RK4 CFL stability estimate failed"):
        linear_stability_limit(geo, p, bad_pre)
