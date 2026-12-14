from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

from gyaradax import gk_init, gk_run
from gyaradax.backends import create_ops
from gyaradax.core.params import (
    gkparams_from_config,
    load_config,
)
from gyaradax.operators.poisson import (
    calculate_phi_adiabatic,
    geom_tensors,
    precompute_phi_adiabatic,
)
from gyaradax.operators.precompute import (
    _linear_coefficients,
    linear_precompute,
    stage_coefficients,
)
from gyaradax.operators.sbp_origin import (
    _potential,
    origin_rate,
    precompute_sbp_origin,
    project_origin,
)
from gyaradax.operators.sbp_parallel import sbp_moments, sbp_parallel_rhs, slice_sbp_ky
from gyaradax.solver.krylov import slice_ky_geometry
from gyaradax.solver.rk4 import gksolve
from tests.support.origin import _case, _check, _electron_background, _kinetic


@pytest.mark.parametrize("sign", [1, -1])
def test_nearly_uniform_production(sign):
    geom, p = _case("sbp_4_2", 9, 16, 4, "circ", sign, 1.72, 0.0, eps=1e-6)
    pre = stage_coefficients(geom, p)
    o = pre.sbp.origin
    assert np.all(o.theta > 0)
    print(f"near_uniform_cut={float(jnp.max(jnp.abs(o.theta - 1))):.3e}")
    flat = {**geom, "bn": jnp.ones_like(geom["bn"])}
    uniform = precompute_sbp_origin(flat, p, _linear_coefficients(flat, p))
    np.testing.assert_array_equal(uniform.theta, np.ones_like(o.theta))
    rng = np.random.default_rng(12)
    z = rng.normal(size=o.fm.shape)
    f = o.fm * (z - z[::-1])
    df = jnp.zeros(f.shape + geom["ixplus"].shape, dtype=complex).at[..., 0, 0].set(f)
    phi = calculate_phi_adiabatic(df, *precompute_phi_adiabatic(geom_tensors(geom, p)))
    _check(
        "neutral_field",
        phi[:, 0, 0] - _potential(f, p, o),
        np.sum(abs(o.charge * f), axis=(0, 1)),
    )
    stage = sbp_parallel_rhs(df, phi * 0, None, p, pre, sbp_moments(df, pre))[..., 0, 0]
    _check("production", origin_rate(df, p, o) - stage, stage, 1e-6)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_steps(nonlinear):
    geom, p = _case("sbp_4_1", 9, 8, 2, "circ", 1, 1.72, 0.6, nkx=3)
    p = replace(p, non_linear=nonlinear)
    if not nonlinear:
        p = _electron_background(
            replace(
                p,
                tmp_e=1.0,
                collisions=True,
                coll_freq_override=True,
                coll_freq=0.1,
                coll_mom_conservation=True,
                coll_ene_conservation=True,
            )
        )
    frozen = replace(p, sbp_origin="frozen")
    df, geom, state = gk_init(geom, p)
    pre = linear_precompute(geom, p)
    assert np.isfinite(pre.linear_dt_limit) and pre.linear_dt_limit > 0
    print(f"cfl={float(pre.linear_dt_limit):.6g}")
    other = linear_precompute(geom, frozen)
    o = pre.sbp.origin
    ix = int(o.ix)
    rng = np.random.default_rng(50)
    initial_df = df
    df = df + 1e-4 * o.fm[..., None, None] * rng.normal(size=df.shape)
    original = project_origin(df, p, o)
    ops = create_ops(other, frozen)
    rhs, phi, *_ = ops.linear_stage(df, geom, frozen, other)
    assert not np.any(rhs[..., ix, 0])
    init_x = initial_df[..., ix, 0] / o.fm
    assert abs(jnp.sum(o.mass * init_x)) < 1e-14
    assert not np.any(init_x[o.theta == 0])
    assert not np.any(ops.nonlinear_term_iii(df, phi, geom)[..., ix, 0])

    def invariants(dist):
        f = dist[..., ix, 0]
        x = f / o.fm
        h = x + (p.signz / p.tmp) * _potential(f, p, o)
        energy = 0.5 * jnp.sum(o.mass * x.conj() * h).real
        charge = jnp.abs(jnp.sum(o.mass * x))
        return float(energy), float(charge)

    energy, _ = invariants(original)
    initial = energy
    drift = increase = 0.0
    f0, _, _, frozen_state = gk_run(df, geom, frozen, state, 1, pre=other)
    direct, (reported, _), _ = gksolve(df, geom, p, state, 1, pre=pre)
    df, _, _, state = gk_run(original, geom, p, state, 1, pre=pre)
    np.testing.assert_allclose(df, direct, atol=1e-14)
    np.testing.assert_allclose(reported[:, ix, 0], _potential(direct[..., ix, 0], p, o), atol=1e-14)
    mask = np.asarray(pre.sbp.active)
    for step in range(50):
        if step:
            df, _, state = gksolve(df, geom, p, state, 1, pre=pre)
            f0, _, frozen_state = gksolve(f0, geom, frozen, frozen_state, 1, pre=other)
        next_energy, charge = invariants(df)
        increase = max(increase, (next_energy - energy) / energy)
        drift = max(drift, charge)
        energy = next_energy
        assert df[..., mask].tobytes() == f0[..., mask].tobytes()
    assert 0 < energy < initial
    _check("step_energy_growth", increase, 1)
    _check("step_charge", drift, 1)


def test_single_ky_blocks():
    geom, p = _case("sbp_4_2", 9, 15, 3, "circ", 1, 1.72, 0.6)
    pre = stage_coefficients(geom, p)
    o = pre.sbp.origin
    rng = np.random.default_rng(42)
    df = jnp.asarray(
        rng.normal(size=pre.species.bessel.shape) * o.fm[..., None, None], dtype=complex
    )
    full = create_ops(pre, p).linear_stage(df, geom, p, pre)[0]
    for iy in range(2):
        geom_ky = slice_ky_geometry(geom, iy)
        coeff = stage_coefficients(geom_ky, p)
        sbp = slice_sbp_ky(pre.sbp, iy)
        assert bool(sbp.origin.present) == (iy == 0)
        block = replace(coeff, sbp=sbp)
        f = df[..., iy : iy + 1]
        rate = create_ops(block, p).linear_stage(f, geom_ky, p, block)[0]
        _check("sliced_stage", rate - full[..., iy : iy + 1], full[..., iy : iy + 1])
        if iy:
            assert coeff.sbp.origin is None


@pytest.mark.parametrize("scheme", ["sbp_4_1", "sbp_4_2"])
def test_parallel_damping_matches_production(scheme):
    """On cell-neutral states the origin damping removes energy at the stage's rate."""
    geom, p = _case(scheme, 9, 16, 4, "circ", 1, 1.72, 0.6, eps=1e-6)
    p = replace(p, disp_vp=0.0, idisp=2)
    pre = stage_coefficients(geom, p)
    o = pre.sbp.origin
    rng = np.random.default_rng(7)
    z = rng.normal(size=o.fm.shape)
    x = z - jnp.sum(o.mass * z, axis=(0, 1)) / jnp.sum(o.mass, axis=(0, 1))
    f = o.fm * x
    df = jnp.zeros(f.shape + geom["ixplus"].shape, dtype=complex).at[..., 0, 0].set(f)
    zero = jnp.zeros(df.shape[2:])
    p0 = replace(p, disp_par=0.0)
    pre0 = stage_coefficients(geom, p0)
    damped = origin_rate(df, p, o) - origin_rate(df, p0, pre0.sbp.origin)
    stage = (
        sbp_parallel_rhs(df, zero, None, p, pre, sbp_moments(df, pre))
        - sbp_parallel_rhs(df, zero, None, p0, pre0, sbp_moments(df, pre0))
    )[..., 0, 0]
    metric = np.asarray(pre.sbp.mass * pre.sbp.norm)
    metric = np.broadcast_to(metric, df.shape)[..., 0, 0]
    rate = jnp.sum(o.mass * x * damped / o.fm).real
    reference = jnp.sum(metric * f.conj() * stage).real
    assert reference < 0
    _check("damping_rate", rate - reference, reference, 1e-5)


def test_k_file_projects_before_initial_amplitude(tmp_path, monkeypatch):
    from gyaradax.core import params as config
    from gyaradax.io import gkw
    from gyaradax.solver import driver
    from gyaradax.solver.rk4 import mode_amplitude

    geom, p = _case("sbp_4_1", 9, 8, 2, "circ", 1, 1.72, 0)
    pre = stage_coefficients(geom, p)
    o = pre.sbp.origin
    values = np.random.default_rng(42).normal(size=(*o.fm.shape, 1, 2))
    raw = jnp.asarray(values, dtype=jnp.complex128)
    monkeypatch.setattr(driver, "load_geometry", lambda path: geom)
    monkeypatch.setattr(config, "gkparams_from_input_and_geometry", lambda *args: p)
    monkeypatch.setattr(gkw, "K_files", lambda path: ["K"])
    monkeypatch.setattr(gkw, "load_gkw_dump", lambda *args, **kwargs: (raw, {"time": 0.0}))
    df, _, _, state, _ = driver.gk_from_gkw_dir(str(tmp_path))
    expected = project_origin(raw, p, o)
    np.testing.assert_array_equal(df, expected)
    phi = _potential(expected[..., 0, 0], p, o)
    np.testing.assert_allclose(
        state.window_start_amp[0], mode_amplitude(phi[:, None, None], geom, p.norm_eps)[0]
    )


@pytest.mark.parametrize("nonlinear", [False, True])
@pytest.mark.parametrize("em", ["es", "a", "b"])
def test_kinetic_steps(nonlinear, em):
    geom, p = _case("sbp_4_1", 9, 8, 2, "circ", 1, 1.0, 0.6, nkx=3)
    p = replace(
        _kinetic(p, 0.000272, 1.0),
        non_linear=nonlinear,
        naverage=2,
        nlapar=em != "es",
        nlbpar=em == "b",
        beta=0.04,
    )
    frozen = replace(p, sbp_origin="frozen")
    df, geom, state = gk_init(geom, p)
    pre, other = (linear_precompute(geom, params) for params in (p, frozen))
    o = pre.sbp.origin
    m, fm, ix = o.mass, o.fm, o.ix
    mask = np.asarray(pre.sbp.active)
    rng = np.random.default_rng(12)
    df += 1e-4 * fm[..., None, None] * rng.normal(size=df.shape)
    frozen_df, frozen_state = df, state
    x = project_origin(df, p, o)[..., ix, 0] / fm

    def energy_of(x):
        kinetic = jnp.sum(m * abs(x) ** 2)
        if p.nlbpar:
            pressure = (o.pressure * x).sum((0, 1, 2))
            kinetic -= jnp.sum(o.kappa * abs(pressure) ** 2)
        return kinetic

    if p.nlapar:
        phi, apar, bpar = create_ops(pre, p).compute_fields(df, geom, p, pre)
        np.testing.assert_array_equal(phi[:, ix, 0], 0)
        np.testing.assert_array_equal(apar[:, ix, 0], 0)
        if p.nlbpar:
            field = bpar[:, ix, 0]
            h = df[..., ix, 0] / fm + o.zeta * field
            velocity_weight = geom["bn"] * geom["intvp"][:, None, None] * geom["intmu"][:, None]
            thermal_weight = (p.tmp * p.de)[:, None, None, None] * o.theta * fm
            pressure = (geom["mugr"][:, None] * thermal_weight * velocity_weight * h).sum((0, 1, 2))
            _check("reported_pressure", field + p.beta * pressure, field)
    energy = energy_of(x)
    for step in range(3):
        if step == 0:
            df, _, _, state = gk_run(df, geom, p, state, 1, pre=pre)
            frozen_df, _, _, frozen_state = gk_run(
                frozen_df, geom, frozen, frozen_state, 1, pre=other
            )
        else:
            df, _, state = gksolve(df, geom, p, state, 1, pre=pre)
            frozen_df, _, frozen_state = gksolve(
                frozen_df, geom, frozen, frozen_state, 1, pre=other
            )
        x = df[..., ix, 0] / fm
        next_energy = energy_of(x)
        assert 0 < next_energy <= energy
        energy = next_energy
        for weight, derivative in (
            (fm * o.charge, jnp.eye(9)),
            (o.u * o.current, jnp.eye(9) if p.nlapar else o.s),
        ):
            moment = weight * x
            _check(
                "step_constraint", derivative @ moment.sum((0, 1, 2)), abs(moment).sum((0, 1, 2))
            )
        assert df[..., mask].tobytes() == frozen_df[..., mask].tobytes()


def test_kinetic_config_grid(tmp_path):
    config = Path(__file__).resolve().parents[2] / "configs/kinetic/nonlinear/benchmark.yaml"
    cfg = load_config(config)
    cfg.solver.parallel_closure = "sbp_4_1"
    cfg.solver.sbp_origin = "constrained"
    path = tmp_path / "kinetic.yaml"
    OmegaConf.save(cfg, path)
    p = gkparams_from_config(load_config(path))
    assert p.sbp_origin == "constrained" and not p.adiabatic_electrons
    geom, _ = _case("sbp_4_1", 10, 8, 2, "circ", 1, 1.0, 0.6)
    with pytest.raises(ValueError, match="odd ns"):
        precompute_sbp_origin(geom, p, _linear_coefficients(geom, p))
    finite = slice_ky_geometry(geom, 1)
    assert linear_precompute(finite, p).sbp.origin is None
    cfg.grid.ns = 8
    cfg.solver.nlbpar = True
    OmegaConf.save(cfg, path)
    with pytest.raises(ValueError, match="requires nlapar"):
        gkparams_from_config(load_config(path))
    cfg.solver.nlapar = True
    OmegaConf.save(cfg, path)
    em = gkparams_from_config(load_config(path))
    assert em.sbp_origin == "constrained" and em.nlapar and em.nlbpar


def test_kinetic_origin_fields():
    """The reported potential must recover the constrained field after moment reduction."""
    from gyaradax.operators.poisson import calculate_phi
    from gyaradax.operators.sbp_origin import reported_origin_phi

    geom, params = _case("sbp_4_2", 9, 8, 2, "circ", 1, 1.0, 0.6, nkx=3)
    params = _kinetic(params, 0.01, 1.0)
    pre = stage_coefficients(geom, params)
    origin = pre.sbp.origin
    ix, iy = origin.ix, origin.iy
    fm = origin.fm
    noise = np.random.default_rng(42).standard_normal(fm.shape + geom["ixplus"].shape)
    df = project_origin(fm[..., None, None] * noise, params, origin)
    phi = create_ops(pre, params).compute_fields(df, geom, params, pre)[0]
    expected = reported_origin_phi(jnp.zeros_like(phi), df, params, origin)[:, ix, iy]
    assert np.any(expected)
    _check("stage_phi", phi[:, ix, iy] - expected, expected)
    for tables in (pre, None):
        direct = calculate_phi(geom, df, params, tables)
        _check("direct_phi", direct[:, ix, iy] - expected, expected)
