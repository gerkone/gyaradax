"""Adaptive steps on a small grid, and the gather used by the advection bound."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax import sharding
from gyaradax.backends import create_ops
from gyaradax.backends.ops import em_chi_correction
from gyaradax.operators.precompute import linear_precompute, stage_coefficients
from gyaradax.solver import cfl
from gyaradax.solver.rk4 import _finish_step, gksolve
from gyaradax.solver.stability import drive_power, free_energy_metric, step_damping, step_work
from gyaradax.solver.stages import first_stages, stage_carry
from tests.support.cases import noisy_case

GRID = {"nvpar": 8, "nmu": 2, "ns": 9, "nkx": 11, "nky": 5}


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


def test_advection_bound_matches_scatter(monkeypatch):
    _, geometry, params, _ = _em_case()
    pre = linear_precompute(geometry, params)
    ns, nkx, nky = len(geometry["ints"]), len(geometry["kxrh"]), len(geometry["krho"])
    rng = np.random.default_rng(0)

    def estimate(phi, apar):
        return jax.jit(lambda p, a: cfl.advection_bound(p, a, None, pre))(phi, apar)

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
    for a, b in zip(new, old, strict=True):
        np.testing.assert_array_equal(_bits(a), _bits(b))


def _turbulent(scale):
    """Finite free energy up to the velocity ends, with a bracket faster than the linear terms."""
    df, geometry, params, state = _em_case()
    params = replace(params, dt=1.0, mixed_precision=False)
    pre = linear_precompute(geometry, params)
    return scale * df * pre.species.fmaxwl, geometry, params, state, pre


def test_adaptive_steps_follow_the_measurement():
    df, geometry, params, state, pre = _turbulent(2e4)
    out, _, final, info = gksolve(df, geometry, params, state, 30, pre, True)
    info = {k: np.asarray(v) for k, v in info.items()}
    dt, edge = info["dt_used"], info["dt_edge"]
    assert np.isfinite(out).all()
    bracket = cfl.advection_bound(
        *create_ops(pre, params).compute_fields(df, geometry, params), pre
    )
    assert np.sqrt(8) / bracket < info["dt_lin"], "the bracket must set the step"
    np.testing.assert_allclose(dt[0], cfl.initial_timestep(bracket, pre), rtol=1e-12)
    assert np.all(dt <= info["dt_lin"])
    # an accepted step never exceeds the gain that one target step undoes
    assert np.all(dt < 1.1 * edge)
    assert np.all(dt[1:] <= np.maximum(1.05 * dt[:-1], 0) * (1 + 1e-14))
    np.testing.assert_allclose(final.time, dt.sum(), rtol=1e-14)
    assert final.next_dt > 0
    for name in ("damping", "drive"):
        assert np.isnan(info[name][:-1]).all() and np.isfinite(info[name][-1])


def test_blocks_do_not_change_the_step_sequence():
    df, geometry, params, state, pre = _turbulent(2e4)
    whole, _, end, info = gksolve(df, geometry, params, state, 6, pre, True)
    sizes = []
    for _ in range(3):
        df, _, state, part = gksolve(df, geometry, params, state, 2, pre, True)
        sizes.extend(np.asarray(part["dt_used"]))
    np.testing.assert_allclose(sizes, info["dt_used"], rtol=1e-12)
    np.testing.assert_allclose(df, whole, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(state.next_dt, end.next_dt, rtol=1e-12)


@pytest.fixture(scope="module")
def oversized_case():
    df, geometry, params, state = _em_case(dt=1.0, mixed_precision=False)
    pre = replace(stage_coefficients(geometry, params), linear_dt_limit=jnp.array(10.0))
    df = 2e4 * df * pre.species.fmaxwl
    _, _, _, first = gksolve(df, geometry, params, state, 1, pre, True)
    oversized = replace(state, next_dt=3 * first["dt_edge"][0])
    return df, geometry, params, state, pre, oversized


def test_oversized_trial_restarts_from_incoming_state(oversized_case):
    df, geometry, params, state, pre, oversized = oversized_case
    out, (phi, _), final, info = gksolve(df, geometry, params, oversized, 1, pre, True)
    dt = info["dt_used"][0]
    assert info["retries"][0] >= 1 and 0 < dt < oversized.next_dt
    assert final.time == dt and final.step == 1
    fixed = replace(params, adaptive_dt=False, dt=float(dt))
    expected, (phi_expected, _), expected_state = gksolve(df, geometry, fixed, state, 1, pre)
    np.testing.assert_allclose(out, expected, rtol=2e-12, atol=1e-12)
    np.testing.assert_allclose(phi, phi_expected, rtol=2e-12, atol=1e-12)
    for actual, ref in zip(
        jax.tree.leaves(replace(final, next_dt=0.0)), jax.tree.leaves(expected_state), strict=True
    ):
        np.testing.assert_allclose(actual, ref, rtol=2e-12, atol=1e-12)


def test_empty_adaptive_block_has_no_report(oversized_case):
    df, geometry, params, state, pre, _ = oversized_case
    _, _, final, info = gksolve(df, geometry, params, state, 0, pre, True)
    assert final.step == state.step and final.time == state.time
    for name in ("dt_used", "dt_edge", "retries", "damping", "drive"):
        assert info[name].shape == (0,)


def test_reporting_step_uses_the_accepted_scan_state(oversized_case):
    df, geometry, params, _, pre, oversized = oversized_case
    whole, _, end, info = gksolve(df, geometry, params, oversized, 2, pre, True)
    assert info["retries"][0] >= 1
    first, _, state = gksolve(df, geometry, params, oversized, 1, pre)
    last, _, final, report = gksolve(first, geometry, params, state, 1, pre, True)
    np.testing.assert_allclose(whole, last, rtol=2e-10, atol=1e-10)
    np.testing.assert_allclose(end.next_dt, final.next_dt, rtol=2e-12)
    for name in ("damping", "drive"):
        assert np.isnan(info[name][0]) and np.isfinite(info[name][1])
        np.testing.assert_allclose(info[name][1], report[name][0], rtol=2e-10)


def test_failed_scan_does_not_restart_on_reporting_step(oversized_case):
    df, geometry, params, state, pre, _ = oversized_case
    state = replace(state, time=jnp.float64(1e30))
    out, _, final, info = gksolve(df, geometry, params, state, 2, pre, True)
    assert final.step == state.step and final.time == state.time
    assert np.isnan(out).all() and np.isnan(final.next_dt)
    np.testing.assert_array_equal(info["retries"], [7, 0])
    for name in ("dt_used", "damping", "drive"):
        assert np.isnan(info[name]).all()


def test_failed_reporting_step_keeps_last_accepted_time(oversized_case):
    df, geometry, params, state, pre, _ = oversized_case
    # the spacing doubles at one, so only the first step can advance time
    time = jnp.nextafter(jnp.float64(1), 0)
    state = replace(state, time=time, next_dt=0.75 * (1 - time))
    out, _, final, info = gksolve(df, geometry, params, state, 2, pre, True)
    assert final.step == state.step + 1 and final.time == 1
    assert np.isnan(out).all() and np.isnan(final.next_dt)
    np.testing.assert_array_equal(info["retries"], [0, 7])
    assert info["dt_used"][0] == state.next_dt and np.isnan(info["dt_used"][1])


def test_reporting_preserves_gradient_across_steps(oversized_case):
    df, geometry, params, _, pre, oversized = oversized_case

    def loss(x, report):
        out = gksolve(x, geometry, params, oversized, 2, pre, return_dt_info=report)[0]
        return jnp.vdot(out, out).real

    gradient = jax.grad(loss)
    expected = gradient(df, False)
    actual = gradient(df, True)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=1e-10)


@pytest.mark.parametrize("report", [False, True])
def test_retry_gradient_matches_the_accepted_rk_step(oversized_case, report):
    df, geometry, params, state, pre, oversized = oversized_case
    _, _, _, info = gksolve(df, geometry, params, oversized, 1, pre, True)
    assert info["retries"][0] >= 1
    fixed = replace(params, adaptive_dt=False, dt=float(info["dt_used"][0]))

    def gradient(p, initial):
        def loss(x):
            out = gksolve(x, geometry, p, initial, 1, pre, return_dt_info=report)[0]
            return jnp.vdot(out, out).real

        lowered = jax.jit(jax.grad(loss)).lower(df)
        shape = "x".join(map(str, df.shape))
        assert f"8x{shape}x" not in lowered.as_text()
        return lowered.compile()(df)

    actual = gradient(params, oversized)
    expected = gradient(fixed, state)
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=1e-10)


@pytest.mark.multi_device
def test_sharded_adaptive_retry_matches_single_device(oversized_case):
    df, geometry, params, _, pre, oversized = oversized_case
    expected, _, _, reference = gksolve(df, geometry, params, oversized, 2, pre, True)
    assert reference["retries"][0] >= 1
    distributed = replace(params, n_gpus_mu=2)
    mesh = sharding.build_mesh(distributed.execution)
    grid = sharding.grid_shape_from(distributed, geometry)
    local = sharding.shard_df(df, mesh, grid)
    coeff = sharding.shard_coefficients(pre, mesh, grid)
    actual, _, _, info = gksolve(local, geometry, distributed, oversized, 2, coeff, True)
    np.testing.assert_array_equal(info["retries"], reference["retries"])
    np.testing.assert_allclose(info["dt_used"], reference["dt_used"], rtol=2e-12)
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=1e-10)


@pytest.mark.parametrize("closure", ["native", "sbp_4_2_linked"])
@pytest.mark.parametrize("fields", ["es", "apar", "bpar"])
def test_reported_work_closes_the_free_energy_balance(closure, fields):
    """Damping and drive against the energy and the right-hand side evaluated directly."""
    df, geometry, params, state = noisy_case(
        "em/nl_em_waltz_b01.yaml",
        GRID,
        {
            "non_linear": True,
            "parallel_closure": closure,
            "nlapar": fields != "es",
            "nlbpar": fields == "bpar",
        },
        backend="jax",
        mixed_precision=False,
    )
    pre = stage_coefficients(geometry, params)
    ops = create_ops(pre, params)
    metric = free_energy_metric(geometry, params, pre)
    df = 20 * df * pre.species.fmaxwl
    zonal = df[..., 0]
    df = (
        df.at[..., 0]
        .set((zonal + jnp.conj(zonal[..., ::-1])) / 2)
        .at[..., pre.grid.ixzero, 0]
        .set(0)
    )

    def conjugate(g):
        phi, apar, bpar = ops.compute_fields(g, geometry, params)
        chi = pre.species.bessel * phi
        correction = em_chi_correction(pre, apar, bpar)
        return metric.mass * (
            g + metric.maxwell * (chi if correction is None else chi + correction)
        )

    def rhs(g, p=params):
        op = create_ops(pre if p is params else stage_coefficients(geometry, p), p)
        slope, phi, apar, bpar = op.linear_stage(g, geometry, p)
        return slope + op.nonlinear_term_iii(g, phi, apar=apar, bpar=bpar)

    def dot(a, b):
        return np.vdot(a, b).real

    dt = 0.01
    carry, plan = stage_carry(df, params, pre), ops.plan(df, params)
    start = first_stages(df, geometry, params, ops, dt, carry, plan, metric)
    end, fields, _, _ = _finish_step(start, geometry, params, state, ops, dt, plan)
    work = step_work(start.sums, start.fields, params)
    damping = step_damping(work, start.df, end, start.fields[-1], fields, dt, pre, metric)
    power, stage = 0, df
    for weight, step in ((1, dt / 2), (2, dt / 2), (2, dt), (1, 0)):
        slope = rhs(stage)
        power += weight / 6 * dot(conjugate(stage), slope)
        stage = df + step * slope
    change = (dot(conjugate(end), end) - dot(conjugate(df), df)) / 2
    np.testing.assert_allclose(damping, power - change / dt, rtol=1e-9)
    flat = replace(
        params, rlt=0 * params.rlt, rln=0 * params.rln, uprim=0 * jnp.asarray(params.uprim)
    )
    drive = drive_power(df, start.fields[0], params, pre, metric)
    np.testing.assert_allclose(drive, dot(conjugate(df), rhs(df) - rhs(df, flat)), rtol=1e-9)


@pytest.mark.parametrize("shape", ["density", "flow", "tail", "adiabatic"])
@pytest.mark.parametrize("fields", ["es", "apar", "bpar"])
def test_measured_load_against_frozen_operator(fields, shape):
    """States driven through the potentials or the mirror force, against power iteration.

    The bound is exact for a skew mirror term and holds to its truncation error on a grid.
    """
    grid = {"nvpar": 48, "nmu": 4, "ns": 17, "nkx": 11, "nky": 5}
    df, geometry, params, _ = noisy_case(
        "em/nl_em_waltz_b01.yaml",
        grid,
        {"non_linear": True, "nlapar": fields != "es", "nlbpar": fields == "bpar"},
        backend="jax",
        mixed_precision=False,
    )
    pre = stage_coefficients(geometry, params)
    ops = create_ops(pre, params)
    metric = free_energy_metric(geometry, params, pre)
    rng = np.random.default_rng(1)

    def random(*size):
        return jnp.asarray(rng.standard_normal(size) + 1j * rng.standard_normal(size))

    def conjugate(g):
        phi, apar, bpar = ops.compute_fields(g, geometry, params)
        chi = pre.species.bessel * phi
        correction = em_chi_correction(pre, apar, bpar)
        return g + metric.maxwell * (chi if correction is None else chi + correction)

    if shape == "tail":
        df = random(*df.shape).at[..., 0, -1, :, :, :].multiply(1e3)
    elif shape == "adiabatic":
        # a long wave whose electrons respond almost adiabatically, at negligible amplitude
        kx = jnp.arange(grid["nkx"]) - grid["nkx"] // 2
        df = (
            1e-9 * jnp.exp(-(kx[:, None] ** 2) / 4) * random(1, 1, grid["nky"]) * jnp.ones(df.shape)
        )
    else:
        velocity = (
            1.0
            if shape == "density"
            else jnp.linspace(-1, 1, grid["nvpar"]).reshape(-1, 1, 1, 1, 1)
        )
        df = velocity * random(*df.shape[-3:]) * jnp.ones(df.shape)
    df = (pre.species.fmaxwl * df).at[..., 0].set(0)
    if shape == "adiabatic":
        df = 1.01 * df - conjugate(df)
    frozen = ops.compute_fields(df, geometry, params)

    def rate(g):
        slope, *_ = ops.linear_stage(g, geometry, params)
        phi, apar, bpar = frozen
        return slope + ops.nonlinear_term_iii(g, phi, apar=apar, bpar=bpar)

    def norm(g):
        return jnp.sqrt(jnp.sum(metric.mass * (g * jnp.conj(conjugate(g))).real))

    @jax.jit
    def largest(g):
        def iterate(_, carry):
            g, size = carry
            g = rate(g / size)
            return g, norm(g)

        return jax.lax.fori_loop(0, 200, iterate, (g, norm(g)))[1]

    start = (pre.species.fmaxwl * random(*df.shape)).at[..., 0].set(0)
    dt = 0.5 * cfl.SQRT8 / largest(start)
    carry, plan = stage_carry(df, params, pre), ops.plan(df, params)
    start = first_stages(df, geometry, params, ops, dt, carry, plan, metric)
    assert 0.25 < step_work(start.sums, start.fields, params).load < 0.5 * 1.1
