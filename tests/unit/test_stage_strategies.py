"""RK4 schedule, buffer identities, and CFL checks independent of device kernels."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec

from gyaradax import sharding
from gyaradax.backends.planning import (
    BracketPlan,
    BracketStrategy,
    CollisionStrategy,
    ExecutionPlan,
    LinearStrategy,
    RKStrategy,
)
from gyaradax.core.params import GKParams
from gyaradax.core.state import FieldCoefficients
from gyaradax.solver.cfl import advection_bound
from gyaradax.solver.stability import (
    MAX_GAIN,
    TARGET,
    Metric,
    StepWork,
    step_damping,
    step_work,
)
from gyaradax.solver.stages import StageFields
from tests.support.sharding import collective_sizes
from tests.support.solver import run_stages


def _coefficients(charge, **features):
    """Unit velocity quadrature whose potential is ``charge`` times the distribution."""
    return SimpleNamespace(
        **{
            "sbp": None,
            "origin": None,
            "collisions": None,
            "native": SimpleNamespace(streaming=SimpleNamespace(projection=None)),
            "fields": FieldCoefficients(
                field_vp=1.0, phi_mu_weight=jnp.full((1,) * 6, -charge), phi_diag=1.0
            ),
            **features,
        }
    )


class _ScalarOps:
    """Apply y' = y and record the interface seen by a fused kernel."""

    def __init__(self, strategy):
        self.execution = ExecutionPlan(
            strategy,
            LinearStrategy.VOLUME if strategy is RKStrategy.VOLUME else LinearStrategy.DS,
            CollisionStrategy.OFF,
            BracketPlan(BracketStrategy.OFF),
            GKParams().numerics.parallel,
            GKParams().execution,
        )
        self.calls = []

    def linear_stage(self, dg, geometry, params, *, solved, plan):
        return dg, dg, None, None

    def rk_stage(
        self, dg, fields, params, prev, acc, c_acc, c_stage, moments, *, plan, measure=None
    ):
        assert plan is self.execution
        self.calls.append((prev, acc, c_acc, c_stage, moments))
        if c_acc is not None:
            if acc is None:
                acc = prev + (dg - prev) / 3.0
            acc = acc + c_acc * dg
        stage = prev + c_stage * dg if prev is not None else None
        sums = None
        if stage is not None or plan.rk is RKStrategy.VOLUME:
            outgoing = acc if stage is None else stage
            sums = ((outgoing, outgoing, None, None), None)
        return acc, stage, sums, None


@pytest.mark.parametrize("strategy", list(RKStrategy))
def test_running_sum_and_buffers(strategy):
    ops = _ScalarOps(strategy)
    df = jnp.ones((1,) * 6)
    dt = jnp.array(0.75)
    sbp = strategy is RKStrategy.VOLUME
    carry = ((df, df, None, None), None) if sbp else None
    ops.pre = _coefficients(1.0, sbp=object() if sbp else None)
    result = run_stages(df, {}, GKParams(), ops, dt, carry, ops.execution)
    k1 = df
    k2 = df + 0.5 * dt * k1
    k3 = df + 0.5 * dt * k2
    k4 = df + dt * k3
    expected = df + dt / 6 * k1 + dt / 3 * k2 + dt / 3 * k3 + dt / 6 * k4
    np.testing.assert_array_equal(result.df, expected)
    for field, stage in zip(result.fields, (k1, k2, k3, k4), strict=True):
        np.testing.assert_array_equal(field.phi.squeeze(), stage.squeeze())
        assert field.apar is None

    if strategy is RKStrategy.EXPLICIT:
        assert not ops.calls
        assert result.carry is None
        return

    first, second, third, last = ops.calls
    assert all(call[0] is df for call in (first, second, third))
    assert last[0] is None
    assert [call[3] for call in ops.calls] == [0.375, 0.375, 0.75, 0.0]
    assert [call[2] for call in ops.calls] == [None if sbp else 0.125, 0.25, 0.25, 0.125]
    if sbp:
        assert first[1] is second[1] is None
        assert first[4] is carry[0]
        assert result.carry[0][0] is result.df
    else:
        assert first[1] is df
        assert result.carry is None


def test_explicit_barriers_only_on_intermediate_stages():
    ops = _ScalarOps(RKStrategy.EXPLICIT)
    ops.pre = _coefficients(1.0)

    def advance(df, dt):
        return run_stages(df, {}, GKParams(), ops, dt, None, ops.execution).df

    graph = jax.make_jaxpr(advance)(jnp.ones((1,) * 6), 0.25)
    assert sum(eq.primitive.name == "optimization_barrier" for eq in graph.jaxpr.eqns) == 3


def _drift_coefficients(bessel):
    kx = jnp.array([-2.0, 0.0, 2.0])
    ky = jnp.array([0.0, 3.0])
    return SimpleNamespace(
        spectral=SimpleNamespace(
            mrad=8, mphi=8, mphiw3=5, jind=jnp.array([7, 0, 1]), dum_s=jnp.array([-2.0, 0.5])
        ),
        grid=SimpleNamespace(kx_b=kx, ky_b=ky),
        species=SimpleNamespace(bessel=bessel),
        fields=SimpleNamespace(
            apar_chi_vfac=jnp.array([4.0, 1.0, -3.0]).reshape(3, 1, 1, 1, 1),
            bpar_chi_factor=jnp.array(-0.25),
        ),
    )


def test_advection_bound_includes_electromagnetic_peak():
    pre = _drift_coefficients(jnp.array(0.75))
    # sin(kx*x) + sin(ky*y) has derivative peaks |kx| and |ky|.
    mode = jnp.zeros((2, 3, 2), dtype=complex)
    mode = mode.at[:, 0, 0].set(0.5j).at[:, 2, 0].set(-0.5j).at[:, 1, 1].set(-0.5j)
    mode = mode * jnp.array([1.0, 3.0])[:, None, None]
    # the positive velocity endpoint gives chi = 8.5 * mode on the first plane
    np.testing.assert_allclose(advection_bound(2 * mode, 2 * mode, -4 * mode, pre), 2 * 8.5 * 12)
    np.testing.assert_allclose(advection_bound(3 * mode, None, None, pre), 2 * 2.25 * 12)


@pytest.mark.multi_device
@pytest.mark.parametrize("axis", ["n_gpus_sp", "n_gpus_mu"])
def test_drift_fft_keeps_velocity_blocks_local(axis):
    mesh = sharding.build_mesh(GKParams(**{axis: 2}).execution)
    layout = NamedSharding(mesh, PartitionSpec("sp", None, "mu"))
    bessel = jax.ShapeDtypeStruct((2, 1, 4, 2, 3, 2), jnp.float64, sharding=layout)
    field = jax.ShapeDtypeStruct((2, 3, 2), jnp.complex128)

    def bound(j0, phi, apar):
        return advection_bound(phi, apar, None, _drift_coefficients(j0))

    compiled = jax.jit(bound).lower(bessel, field, field).compile().as_text()
    assert not list(collective_sizes(compiled, "all-gather"))
    assert max(collective_sizes(compiled, "all-reduce")) == np.dtype(np.float64).itemsize


class _ModeOps(_ScalarOps):
    """Independent modes y' = rate * y without fields."""

    def __init__(self, rate):
        super().__init__(RKStrategy.EXPLICIT)
        self.rate = rate
        self.pre = _coefficients(
            0.0,
            grid=SimpleNamespace(ky_b=0.0),
            species=SimpleNamespace(bessel=0.0, drive_per_ky=0.0),
        )

    def linear_stage(self, dg, geometry, params, *, solved, plan):
        return self.rate(dg), jnp.zeros(dg.shape[-3:], dg.dtype), None, None


def _measure(rate, df, dt):
    ops = _ModeOps(rate)
    params = GKParams(mixed_precision=False)
    metric = Metric(jnp.ones((1,) * 6), jnp.zeros((1,) * 6), jnp.ones((1,) * 6), jnp.ones(1))
    result = run_stages(df, {}, params, ops, dt, None, ops.execution, metric)
    return result, step_work(result.sums, result.fields, params)


@pytest.mark.parametrize("angle", [90, 100, 120, 150, 180])
def test_measured_mode_reaches_the_rk4_boundary(angle):
    """At the step predicted by the measurement the actual amplification is one."""
    lam = 3.7 * np.exp(1j * np.radians(angle))
    df = jnp.full((1,) * 6, 0.3 - 0.2j)
    for dt in (0.02, 0.4, 0.8):
        result, work = _measure(lambda y: lam * y, df, dt)
        np.testing.assert_allclose(abs(result.df / df).item(), work.gain, rtol=1e-9)
        out = _measure(lambda y: lam * y, df, dt / work.load)[0].df
        np.testing.assert_allclose(abs(out / df).item(), 1, atol=2e-5)
    assert _measure(lambda y: -1j * np.sqrt(7) * y, df, 1.0)[1].load == pytest.approx(TARGET)


def test_real_mode_at_the_roundoff_boundary():
    from gyaradax.solver.stability import _rates

    # the square of the rounded root exceeds two
    load, gain = _rates(1.0, -3 * np.sqrt(2.0), 18.0)
    assert np.isfinite(load)
    np.testing.assert_allclose(gain, 13 / 6 - 4 * np.sqrt(2.0) / 3)


def test_growth_and_rounding_do_not_limit_the_step():
    df = jnp.ones((1, 1, 3, 1, 1, 1), complex)
    # a growing block, a stationary block and a block at the rounding level
    rate = jnp.array([0.3, 0.0, 1e-9j]).reshape(1, 1, 3, 1, 1, 1)
    load = _measure(lambda y: rate * y, df, 1.0)[1].load
    assert 0 < load < 0.15


def test_integrator_work_of_a_nonlinear_step():
    """The stage sums reproduce the energy change that the slopes do not explain."""
    key = jax.random.split(jax.random.PRNGKey(4), 2)
    shape = (1, 2, 3, 2, 4, 3)
    df = jax.random.normal(key[0], shape) + 1j * jax.random.normal(key[1], shape)

    def rate(y):
        return (1j * jnp.roll(y, 1, -1) - 0.2 * y) * (1 + abs(y) ** 2)

    dt = 0.11
    result, work = _measure(rate, df, dt)
    out = result.df
    k1 = rate(df)
    k2 = rate(df + dt / 2 * k1)
    k3 = rate(df + dt / 2 * k2)
    k4 = rate(df + dt * k3)
    stages = (df, df + dt / 2 * k1, df + dt / 2 * k2, df + dt * k3)
    power = sum(
        b * np.vdot(y, k).real
        for b, y, k in zip((1 / 6, 1 / 3, 1 / 3, 1 / 6), stages, (k1, k2, k3, k4), strict=True)
    )
    change = (np.vdot(out, out) - np.vdot(df, df)).real / 2
    metric = Metric(jnp.ones((1,) * 6), jnp.zeros((1,) * 6), jnp.ones((1,) * 6), jnp.ones(1))
    fields = result.fields[-1]
    pre = SimpleNamespace(species=SimpleNamespace(bessel=0.0))
    damping = step_damping(work, stages[-1], out, fields, fields, dt, pre, metric)
    np.testing.assert_allclose(damping, power - change / dt, rtol=1e-10)


@jax.tree_util.register_static
class _TrialOps:
    pre = SimpleNamespace(linear_dt_limit=1.0)


def _mock_step(monkeypatch, body):
    """Replace the RK stages by ``body(df, dt) -> (candidate, load, gain)``."""
    from dataclasses import replace

    from gyaradax.solver import rk4

    def finish(candidate, geometry, params, state, ops, dt, plan):
        state = replace(state, time=state.time + dt, step=state.step + 1)
        return candidate[0], StageFields(candidate[0], None, None), state, None

    monkeypatch.setattr(
        rk4, "first_stages", lambda df, geometry, params, ops, dt, *args: body(df, dt)
    )
    monkeypatch.setattr(
        rk4, "_measured_work", lambda start, params: StepWork(*start[1:], jnp.float64(0))
    )
    monkeypatch.setattr(rk4, "_finish_step", finish)
    # nonfinite fields leave a nonfinite bound
    monkeypatch.setattr(rk4, "advection_bound", lambda phi, *args: 0 * jnp.max(jnp.abs(phi)))
    ops = _TrialOps()

    def advance(df, dt, ceiling=1.0):
        carry = (df, rk4.default_state(), jnp.float64(dt), None, jnp.float64(0))
        return rk4._adaptive_rk_step(carry, {}, GKParams(), ops, None, None, ceiling, report=False)

    return advance


def test_batched_retries_scale_the_proposal_tangent(monkeypatch):
    def body(df, dt):
        gain = jnp.where(dt > 0.25, jnp.nan, 1.0)
        return df * (1 + dt), gain, gain

    advance = _mock_step(monkeypatch, body)

    def loss(df, dt):
        return advance(df, dt)[0][0]

    values = jnp.array([2.0, 3.0, 4.0])
    proposals = jnp.array([0.2, 0.4, 0.8])
    grad = jax.jit(jax.vmap(jax.grad(loss, (0, 1))))
    d_df, d_dt = grad(values, proposals)
    np.testing.assert_allclose(d_df, 1.2)
    np.testing.assert_allclose(d_dt, [2.0, 1.5, 1.0])


def test_nonfinite_trial_retries_and_differentiates_accepted_step(monkeypatch):
    def body(df, dt):
        bad = dt > 0.25
        load = jnp.where(bad, jnp.nan, dt)
        return jnp.where(bad, jnp.nan, df * (1 + dt)), load, load

    advance = _mock_step(monkeypatch, body)

    def evolve(df):
        out, info = advance(df, 0.4)
        return out[0], (info[0], info[-1])

    (output, (dt, retries)), gradient = jax.value_and_grad(evolve, has_aux=True)(2.0)
    np.testing.assert_allclose([dt, output, gradient, retries], [0.2, 2.4, 1.2, 1])


@pytest.mark.parametrize("bad", [jnp.nan, jnp.inf])
def test_overflow_of_the_last_stage_fails_the_step(monkeypatch, bad):
    """No incoming state is left to retry from, so the last accepted time is kept."""
    advance = _mock_step(monkeypatch, lambda df, dt: (df * bad, 0.1, 0.1))
    out, info = advance(1.0, 0.4)
    assert np.isnan(out[0]) and np.isnan(out[2]) and np.isnan(info[0])
    assert out[1].step == 0 and out[1].time == 0 and info[-1] == 0


def test_overflowed_sums_reject_the_step():
    """Infinite forms must not count as a rate below the rounding floor."""
    result, _ = _measure(lambda y: 1j * y, jnp.full((1,) * 6, 1.0 + 0j), 1.0)
    forms = jax.tree.map(lambda x: jnp.full_like(x, jnp.inf), result.sums[:2])
    sums = result.sums._replace(blocks=forms[0], total=forms[1])
    assert not step_work(sums, result.fields, GKParams(mixed_precision=False)).gain <= MAX_GAIN


def test_controller_targets_the_measured_edge(monkeypatch):
    """Growth is limited, the ceiling holds and only damping gains beyond one step retry."""
    rate = 2.0  # the edge lies at dt = 0.5
    advance = _mock_step(monkeypatch, lambda df, dt: (df + dt, rate * dt, (rate * dt) ** 7))
    for dt, following in ((0.1, 0.105), (0.48, TARGET / rate), (0.5, TARGET / rate)):
        out, info = advance(1.0, dt)
        np.testing.assert_allclose([info[0], out[2], info[1]], [dt, following, 0.5])
    np.testing.assert_allclose(advance(1.0, 0.1, ceiling=0.1)[0][2], 0.1)
    assert (1.06) ** 7 < MAX_GAIN < 1.2**7
    assert advance(1.0, 0.53)[1][-1] == 0
    out, info = advance(1.0, 0.6)
    np.testing.assert_allclose([info[0], info[-1]], [TARGET / rate, 1])


def test_last_trial_and_nonfinite_step(monkeypatch):
    def body(df, dt):
        gain = jnp.where(dt > 2**-7, jnp.nan, 1.0)
        return df + dt, gain, gain

    advance = _mock_step(monkeypatch, body)
    out, info = advance(1.0, 1.0)
    np.testing.assert_array_equal([out[0], info[0], info[-1]], [1 + 2**-7, 2**-7, 7])
    for dt, retries in ((2.0, 7), (jnp.nan, 0)):
        out, info = advance(1.0, dt)
        assert np.isnan(out[0]) and np.isnan(info[0])
        assert out[1].step == 0 and info[-1] == retries


def test_batched_retry_exhaustion_preserves_other_run(monkeypatch):
    def body(df, dt):
        load = jnp.where(df < 0, jnp.nan, 0.1)
        return df + dt, load, load

    advance = _mock_step(monkeypatch, body)

    def solve(df):
        out, info = advance(df, 0.1, 0.1)
        return out[0], out[1].step, out[1].time, info[0]

    values, steps, times, dt = jax.jit(jax.vmap(solve))(jnp.array([-1.0, 1.0]))
    assert np.isnan(values[0]) and np.isnan(dt[0])
    np.testing.assert_array_equal(steps, [0, 1])
    np.testing.assert_allclose(times, [0.0, 0.1])
    np.testing.assert_allclose([values[1], dt[1]], [1.1, 0.1])
