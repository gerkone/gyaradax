"""Public setup, static plan reuse, and real compiled solver blocks."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from gyaradax import GKPre, gk_init, gkparams_from_config, gksolve, load_config, prepare_solver
from gyaradax.backends.planning import BracketStrategy, LinearStrategy, RKStrategy
from gyaradax.geometry import compute_geometry_from_config
from gyaradax.solver.rk4 import mode_amplitude
from tests.support.cases import config_path, rel_l2
from tests.support.matrix import FFT_CASES


def _case(config, *, nonlinear):
    cfg = load_config(config_path(config))
    cfg.grid.update(dict(nvpar=8, nmu=2, ns=8, nkx=7, nky=3))
    params = gkparams_from_config(
        cfg, backend="jax", parallel_closure="native", non_linear=nonlinear,
        adaptive_dt=False, finit="noise", dt=1e-4,
    )
    return compute_geometry_from_config(cfg), params


@pytest.mark.parametrize(
    "config,rank",
    [
        pytest.param("adiabatic/nonlinear/itg_high_shear.yaml", 5, id="adiabatic"),
        pytest.param("kinetic/nonlinear/benchmark.yaml", 6, id="kinetic"),
    ],
)
@pytest.mark.parametrize("nonlinear", [False, True], ids=["linear", "nonlinear"])
def test_prepared_blocks_reuse_the_plan(monkeypatch, config, rank, nonlinear, record_property):
    geometry, params = _case(config, nonlinear=nonlinear)
    solver = prepare_solver(geometry, params)
    record_property("requested_plan", {"backend": "jax", "config": config, "nonlinear": nonlinear})
    record_property("resolved_plan", str(solver.plan))
    assert isinstance(solver.pre, GKPre)
    assert solver.plan.linear is LinearStrategy.JAX
    assert solver.plan.rk is RKStrategy.EXPLICIT
    expected_bracket = BracketStrategy.JAX if nonlinear else BracketStrategy.OFF
    assert solver.plan.bracket.strategy is expected_bracket
    assert "backend=jax" in str(solver.plan)
    initial = solver.initialize(seed=19)
    assert initial.df.ndim == rank
    np.testing.assert_array_equal(initial.df, solver.initialize(seed=19).df)
    assert not np.array_equal(initial.df, solver.initialize(seed=20).df)
    reference = gksolve(initial.df, solver.geometry, params, initial.time_state, 2, pre=solver.pre)

    def unexpected(*args):
        pytest.fail("A prepared block must use the existing execution plan")

    monkeypatch.setattr(type(solver.ops), "plan", unexpected)
    block = solver.run(initial, steps=2)
    first = solver.run(initial, steps=1, return_dt_info=True)
    assert first.dt_info["dt_used"].shape == (1,)
    last = solver.run(first.state, steps=1)
    assert last.dt_info is None
    for result in (block, last):
        actual = result.state.df, (result.phi, result.fluxes), vars(result.state.time_state)
        expected = reference[0], reference[1], vars(reference[2])
        assert jax.tree.structure(actual) == jax.tree.structure(expected)
        for (path, x), y in zip(
            jax.tree_util.tree_leaves_with_path(actual), jax.tree.leaves(expected), strict=True
        ):
            assert np.isfinite(x).all()
            if result is last and path[-1] == jax.tree_util.DictKey("last_growth_rate"):
                # split scans round the log-amplitude ratio before division by elapsed time
                elapsed = float(last.state.time_state.time)
                np.testing.assert_allclose(x, y, rtol=0, atol=4 * np.finfo(float).eps / elapsed)
            else:
                np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError, match="Distribution shape"):
        solver.run(initial._replace(df=initial.df[0]), steps=1)


def test_frozen_sbp_growth_window_uses_the_coupled_stage_potential():
    geometry, base = _case("kinetic/nonlinear/benchmark.yaml", nonlinear=False)
    params = replace(
        base,
        parallel_closure="sbp_4_2_linked",
        sbp_origin="frozen",
        nlapar=True,
        nlbpar=True,
        beta=0.01,
    )
    solver = prepare_solver(geometry, params)
    start = solver.initialize(seed=8)
    df, _, history = gk_init(geometry, params, seed=8)
    np.testing.assert_array_equal(df, start.df)
    phi, _, _ = solver.ops.compute_fields(
        df, solver.geometry, params, strategy=solver.plan.fields
    )
    expected = mode_amplitude(phi, solver.geometry, params.integration.norm_eps)
    for state in (start.time_state, history):
        np.testing.assert_allclose(
            state.window_start_amp, expected, rtol=8 * np.finfo(float).eps, atol=0
        )


def test_coefficient_metadata_and_gradient_are_independent():
    from gyaradax.operators.precompute import stage_coefficients

    geometry, params = _case("kinetic/nonlinear/benchmark.yaml", nonlinear=False)
    pre = stage_coefficients(geometry, params)
    changed = replace(pre, grid=replace(pre.grid, ixzero=pre.grid.ixzero + 1))
    assert jax.tree.structure(pre) != jax.tree.structure(changed)
    assert jax.tree.structure(pre) == jax.tree.structure(jax.tree.map(lambda x: x * 2, pre))

    def loss(rlt):
        p = replace(params, rlt=rlt)
        return stage_coefficients(geometry, p).species.dmaxwel_fm_ek.sum()

    grad = jax.jit(jax.grad(loss))(params.rlt)
    assert np.isfinite(grad).all() and np.any(grad)


@pytest.mark.parametrize(
    "options, strategy",
    [
        ({"fused_linear": True}, LinearStrategy.ES),
        ({"linear_arith": "ds", "fused_linear": True}, LinearStrategy.DS),
        ({"nlapar": True, "beta": 0.01, "non_linear": True}, LinearStrategy.GENERAL),
        ({"parallel_closure": "sbp_4_2_linked", "sbp_damping": "upwind"}, LinearStrategy.SBP),
    ],
    ids=["native-fp64", "native-ds", "electromagnetic", "sbp-upwind"],
)
@pytest.mark.cuda
def test_prepared_cuda_matches_standalone(options, strategy, record_property):
    cfg = load_config(config_path("kinetic/nonlinear/benchmark.yaml"))
    cfg.grid.update(dict(nvpar=8, nmu=2, ns=16, nkx=7, nky=3))
    params = gkparams_from_config(
        cfg, backend="cuda", adaptive_dt=False, dt=1e-5,
        **{"parallel_closure": "native", "non_linear": False, **options},
    )
    solver = prepare_solver(compute_geometry_from_config(cfg), params)
    record_property("requested_plan", {"backend": "cuda", **options})
    record_property("resolved_plan", str(solver.plan))
    assert solver.plan.linear is strategy
    start = solver.initialize()
    expected = gksolve(start.df, solver.geometry, params, start.time_state, 2, pre=solver.pre)
    result = solver.run(start, steps=2)
    np.testing.assert_array_equal(result.state.df, expected[0])


@pytest.mark.slow
@pytest.mark.parametrize("case", FFT_CASES, ids=lambda case: case.id)
def test_nonlinear_fft_equivalence(case, record_property):
    config = {
        "adiabatic": "adiabatic/nonlinear/itg_high_shear.yaml",
        "kinetic": "kinetic/nonlinear/benchmark.yaml",
    }[case.electrons]
    geometry, base = _case(config, nonlinear=True)
    params = replace(base, **case.options, use_z2z=False, mixed_precision=False)
    real = prepare_solver(geometry, params)
    complex_fft = prepare_solver(geometry, replace(params, use_z2z=True))
    record_property("requested_plan", case.id)
    record_property("resolved_plan", {"r2c": str(real.plan), "z2z": str(complex_fft.plan)})
    for solver, z2z in ((real, False), (complex_fft, True)):
        assert solver.plan.bracket.strategy is BracketStrategy.JAX
        assert solver.ops.use_z2z is z2z
        assert not solver.ops.mixed_precision
        assert not solver.plan.diagnostics
    start = real.initialize(seed=19)
    reference = real.run(start, steps=1)
    result = complex_fft.run(start, steps=1)
    # Compare increments so the common initial distribution cannot hide an error.
    delta = reference.state.df - start.df
    assert np.linalg.norm(delta) > 0
    assert rel_l2(result.state.df - start.df, delta) < 1e-11
    assert rel_l2(result.phi, reference.phi) < 1e-12
