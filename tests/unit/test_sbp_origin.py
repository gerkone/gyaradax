"""Conservation, velocity boundary and production-stage checks for the Fourier origin."""

from dataclasses import replace

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.backends import create_ops
from gyaradax.core.params import (
    GKParams,
    gkparams_from_config,
    load_config,
)
from gyaradax.geometry import compute_geometry
from gyaradax.operators.poisson import calculate_phi_adiabatic, precompute_phi_adiabatic
from gyaradax.operators.precompute import (
    _linear_coefficients,
    linear_precompute,
    stage_coefficients,
)
from gyaradax.operators.sbp_origin import (
    _dissipation,
    _orbit,
    _potential,
    _velocity_flux,
    origin_rate,
    precompute_sbp_origin,
    project_origin,
)
from gyaradax.operators.sbp_parallel import sbp_moments, sbp_parallel_rhs, slice_sbp_ky
from gyaradax.solver.krylov import slice_ky_geometry
from gyaradax.solver.driver import gk_init, gk_run
from gyaradax.solver.rk4 import gksolve


def _case(scheme, ns, nv, nmu, model, sign, te, disp, eps=0.19, nkx=1):
    geom = compute_geometry(
        q=1.5,
        shat=0.35,
        eps=eps,
        ns=ns,
        nkx=nkx,
        nky=2,
        nvpar=nv,
        nmu=nmu,
        geom_type=model,
        signB=sign,
        ikxspace=1,
    )
    params = GKParams(
        parallel_closure=scheme,
        sbp_origin="constrained",
        backend="jax",
        tmp_e=te,
        disp_vp=disp / 3,
        disp_par=disp,
        dt=1e-4,
        naverage=10,
        mixed_precision=False,
    )
    return geom, params


def _check(label, difference, scale, tol=1e-12):
    residual = np.max(np.abs(difference)) / max(float(np.max(np.abs(scale))), 1e-300)
    print(f"{label}={residual:.3e}")
    assert residual <= tol, label


def _primitive(h):
    n = len(h)
    b = np.zeros(n)
    b[:-2] = -(h[:-2] + h[1:-1]) / 12
    c = np.zeros((n, n))
    for k in range(n - 1):
        c[k, k + 1] = h[k] - b[k] - (b[k - 1] if k else 0)
        if k + 2 < n:
            c[k, k + 2] = b[k]
    return c - c.T


def _reference(geom, params, o, x):
    """Assemble folded pair blocks and compare the unbounded interior mirror primitive."""
    nv, nm, ns = x.shape
    v, mu, bn = (np.asarray(geom[k]) for k in ("vpgr", "mugr", "bn"))
    dv = float(geom["dvp"])
    tail_v = v[0] - dv * np.arange(1, 401)
    error = scale = 0.0
    result = np.zeros_like(x)
    for m in range(nm):
        a, theta = o["current"][:, m].T, o["theta"][:, m].T
        c = np.zeros((ns, nv, nv))
        active = theta > 0
        assert np.all(theta[np.argmin(bn)] == 1)
        assert np.all(theta <= 1.5) and np.all(theta >= 0)
        np.testing.assert_array_equal(theta, theta[:, ::-1])
        for i, row in enumerate(active):
            indices = np.flatnonzero(row)
            assert indices.size and np.all(np.diff(indices) == 1)
            c[i][np.ix_(indices, indices)] = _primitive(np.cumsum(a[i, indices]))
        flux = _velocity_flux(
            x[:, m : m + 1], o["velocity_first"][m : m + 1], o["velocity_second"][m : m + 1]
        )
        dense = np.einsum("ivk,ki->vi", c, x[:, m])
        _check("velocity bands", flux[:, 0] - dense, dense, 1e-14)
        factor = (
            params.tmp
            * params.de**2
            / (params.dgrid * np.pi**1.5)
            * params.vthrat
            * np.sign(geom["ffun"])
            * geom["intmu"][m]
        )
        full = []
        for i in range(ns):
            lower = np.sum(dv * tail_v * np.exp(-(tail_v**2) - 2 * mu[m] * bn[i]))
            h = lower + np.cumsum(
                np.asarray(geom["intvp"]) * v * np.exp(-(v**2) - 2 * mu[m] * bn[i])
            )
            full.append(_primitive(h * float(factor[i])))
        blocks = np.zeros((ns, nv, ns, nv))
        for i, j in zip(*np.nonzero(o["s"])):
            small, big = (i, j) if active[i].sum() <= active[j].sum() else (j, i)
            block = (np.diag(a[small] + a[big]) + c[small] - c[big]) / 2
            lo, hi = np.flatnonzero(active[small])[[0, -1]]
            for k in np.flatnonzero(~active[small]):
                block[np.clip(k, lo, hi)] += block[k]
                block[k] = 0
            blocks[i, :, j] = -o["s"][i, j] * (block if small == i else block.T)
            common = (theta[i] == 1) & (theta[j] == 1)
            inner = np.flatnonzero(np.convolve(common, np.ones(5), "valid") == 5) + 2
            if len(inner):
                sub = np.ix_(inner, inner)
                diff = (full[i] - full[j])[sub]
                error = max(error, np.abs((c[i] - c[j])[sub] - diff).max())
                scale = max(scale, np.abs(diff).max())
        result[:, m] = np.einsum("ivjk,kj->vi", blocks, x[:, m])
    _check("mirror", error, scale, 1e-13)
    return result


@pytest.mark.parametrize(
    "case",
    [
        ("sbp_4_1", 9, 16, 4, "circ", 1, 1.0, 0.0),
        ("sbp_4_1", 10, 24, 6, "s-alpha", -1, 1.72, 0.6),
        ("sbp_4_2", 9, 24, 6, "circ", -1, 1.0, 0.6),
        ("sbp_4_2", 10, 16, 4, "s-alpha", 1, 1.72, 0.0),
    ],
)
def test_identities(case):
    geom, params = _case(*case)
    params = replace(
        params,
        de=1.3,
        signz=2.0,
        tmp=1.5,
        tmp_e=params.tmp_e * 1.5,
        de_e=2.6,
        idisp=1 if case[5] == -1 else 2,
    )
    coeff = _linear_coefficients(geom, params)
    o = {k: np.asarray(v) for k, v in precompute_sbp_origin(geom, params, coeff).items()}
    m, a, s, fm = (o[k] for k in ("mass", "current", "s", "fm"))
    act = m > 0
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(2, *m.shape)) * act
    phi = rng.normal(size=m.shape[-1])
    kx, ky = _orbit(x, o), _orbit(y, o)
    ref = _reference(geom, params, o, x)
    _check("pairwise", kx - ref, ref)
    _check("skew", np.sum(x * ky + y * kx), np.sum(abs(x * ky)))
    _check("constant", _orbit(act.astype(float), o), a)
    _check(
        "continuity", kx.sum(axis=(0, 1)) + s @ (a * x).sum(axis=(0, 1)), abs(kx).sum(axis=(0, 1))
    )
    _check("force", _orbit(act * phi, o) + a * (s @ phi), a * (s @ phi))

    def h(z):
        return z + params.signz / params.tmp * _potential(fm * z, params, o) * act

    rho = np.sum(
        params.signz
        * params.de
        * np.asarray(geom["intvp"])[:, None, None]
        * np.asarray(geom["intmu"])[:, None]
        * geom["bn"]
        * o["theta"]
        * fm
        * x,
        axis=(0, 1),
    )
    phi = (params.tmp_e / params.de_e) * (rho - np.dot(o["surface"], rho))
    _check("field", _potential(fm * x, params, o) - phi, phi)
    hx, hy = h(x), h(y)
    _check("metric", np.sum(m * (x * hy - y * hx)), np.sum(abs(m * x * hy)))
    orbit = _orbit(hx, o)
    dx, dy = _dissipation(hx, o), _dissipation(hy, o)
    _check("orbit_power", np.sum(hx * orbit), np.sum(abs(hx * orbit)))
    _check("dissipation_symmetry", np.sum(hx * dy - hy * dx), np.sum(abs(hx * dy)))
    _check("dissipation_constant", _dissipation(act.astype(float), o), dx)
    power = np.sum(hx * dx)
    projected_h = np.where(act, hx - (m * hx).sum(axis=(0, 1)) / m.sum(axis=(0, 1)), 0)
    curvature = (
        np.roll(fm * projected_h, 1, axis=2)
        + np.roll(fm * projected_h, -1, axis=2)
        - 2 * fm * projected_h
    )
    expected_power = np.sum(o["parallel_weight"] * curvature**2)
    expected_power += np.sum(o["velocity_weight"] * np.diff(hx, n=2, axis=0) ** 2)
    _check("dissipation_power", power - expected_power, expected_power)
    assert power >= 0
    f = jnp.stack((fm * x, fm * y), axis=-1)[..., None, :]
    rate = origin_rate(f, params, o) / fm
    _check(
        "energy", np.sum(m * x * h(rate)) + power, np.sum(abs(hx * orbit)) if power == 0 else power
    )
    _check("charge_rate", np.sum(m * rate), np.sum(abs(m * rate)))

    unprojected = f + 1j * f[::-1] + fm[..., None, None] * (~act)[..., None, None]
    projected = project_origin(unprojected, params, o)
    z = projected[..., 0, 0] / fm
    _check("projection_charge", np.sum(m * z), np.sum(abs(m * z)), 1e-14)
    assert not np.any(z[~act])
    _check("idempotence", project_origin(projected, params, o) - projected, projected, 1e-14)
    np.testing.assert_array_equal(projected[..., 1].tobytes(), unprojected[..., 1].tobytes())


@pytest.mark.parametrize("sign", [1, -1])
def test_nearly_uniform_production(sign):
    geom, p = _case("sbp_4_2", 9, 16, 4, "circ", sign, 1.72, 0.0, eps=1e-6)
    pre = stage_coefficients(geom, p)
    o = pre["sbp"]["origin"]
    assert np.all(o["theta"] > 0)
    print(f"near_uniform_cut={float(jnp.max(jnp.abs(o['theta'] - 1))):.3e}")
    flat = {**geom, "bn": jnp.ones_like(geom["bn"])}
    uniform = precompute_sbp_origin(flat, p, _linear_coefficients(flat, p))
    np.testing.assert_array_equal(uniform["theta"], np.ones_like(o["theta"]))
    rng = np.random.default_rng(12)
    z = rng.normal(size=o["fm"].shape)
    f = o["fm"] * (z - z[::-1])
    df = jnp.zeros(f.shape + geom["ixplus"].shape, dtype=complex).at[..., 0, 0].set(f)
    phi = calculate_phi_adiabatic(df, *precompute_phi_adiabatic(geom, p))
    _check(
        "neutral_field",
        phi[:, 0, 0] - _potential(f, p, o),
        np.sum(abs(o["charge"] * f), axis=(0, 1)),
    )
    stage = sbp_parallel_rhs(df, phi * 0, None, p, pre, sbp_moments(df, pre))[..., 0, 0]
    _check("production", origin_rate(df, p, o) - stage, stage, 1e-6)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_steps(nonlinear):
    geom, p = _case("sbp_4_1", 9, 8, 2, "circ", 1, 1.72, 0.6, nkx=3)
    p = replace(p, non_linear=nonlinear)
    frozen = replace(p, sbp_origin="frozen")
    df, geom, state = gk_init(geom, p)
    pre = linear_precompute(geom, p)
    assert np.isfinite(pre["linear_dt_limit"]) and pre["linear_dt_limit"] > 0
    print(f"cfl={float(pre['linear_dt_limit']):.6g}")
    other = linear_precompute(geom, frozen)
    o = pre["sbp"]["origin"]
    ix = int(o["ix"])
    rng = np.random.default_rng(50)
    initial_df = df
    df = df + 1e-4 * o["fm"][..., None, None] * rng.normal(size=df.shape)
    original = project_origin(df, p, o)
    ops = create_ops(other, "jax", mixed_precision=False)
    rhs, phi, *_ = ops.linear_stage(df, geom, frozen, other)
    assert not np.any(rhs[..., ix, 0])
    init_x = initial_df[..., ix, 0] / o["fm"]
    assert abs(jnp.sum(o["mass"] * init_x)) < 1e-14
    assert not np.any(init_x[o["theta"] == 0])
    assert not np.any(ops.nonlinear_term_iii(df, phi, geom)[..., ix, 0])

    def invariants(dist):
        f = dist[..., ix, 0]
        x = f / o["fm"]
        h = x + (p.signz / p.tmp) * _potential(f, p, o)
        energy = 0.5 * jnp.sum(o["mass"] * x.conj() * h).real
        charge = jnp.abs(jnp.sum(o["mass"] * x))
        return float(energy), float(charge)

    energy, _ = invariants(original)
    initial = energy
    drift = increase = 0.0
    f0, _, _, frozen_state = gk_run(df, geom, frozen, state, 1, pre=other)
    direct, (reported, _), _ = gksolve(df, geom, p, state, 1, pre=pre)
    df, _, _, state = gk_run(original, geom, p, state, 1, pre=pre)
    np.testing.assert_allclose(df, direct, atol=1e-14)
    np.testing.assert_allclose(reported[:, ix, 0], _potential(direct[..., ix, 0], p, o), atol=1e-14)
    mask = np.asarray(pre["sbp"]["active"])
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
    o = pre["sbp"]["origin"]
    rng = np.random.default_rng(42)
    df = jnp.asarray(rng.normal(size=pre["bessel"].shape) * o["fm"][..., None, None], dtype=complex)
    full = create_ops(pre, "jax").linear_stage(df, geom, p, pre)[0]
    for iy in range(2):
        geom_ky = slice_ky_geometry(geom, iy)
        coeff = stage_coefficients(geom_ky, p)
        sbp = slice_sbp_ky(pre["sbp"], iy)
        assert bool(sbp["origin"]["present"]) == (iy == 0)
        block = type(pre)({**dict(coeff.items()), "sbp": sbp})
        f = df[..., iy : iy + 1]
        rate = create_ops(block, "jax").linear_stage(f, geom_ky, p, block)[0]
        _check("sliced_stage", rate - full[..., iy : iy + 1], full[..., iy : iy + 1])
        if iy:
            assert coeff["sbp"]["origin"] is None


def test_defaults_and_guards(tmp_path):
    p = GKParams(parallel_closure="sbp_4_1")
    assert p.sbp_origin == "frozen"
    for kw in (
        dict(parallel_closure="native"),
        dict(adiabatic_electrons=False),
        dict(nlapar=True),
        dict(nlbpar=True),
        dict(collisions=True),
    ):
        with pytest.raises(ValueError, match="sbp_origin"):
            replace(p, sbp_origin="constrained", **kw)
    with pytest.raises(ValueError, match="sbp_origin"):
        replace(p, sbp_origin="unknown")
    config = Path(__file__).resolve().parents[2] / "configs/adiabatic/linear/itg_flat_density.yaml"
    text = config.read_text().replace(
        "solver:\n", "solver:\n  parallel_closure: sbp_4_1\n  sbp_origin: constrained\n", 1
    )
    path = tmp_path / "origin.yaml"
    path.write_text(text)
    assert gkparams_from_config(load_config(path)).sbp_origin == "constrained"


@pytest.mark.parametrize("scheme", ["sbp_4_1", "sbp_4_2"])
def test_parallel_damping_matches_production(scheme):
    """On cell-neutral states the origin damping removes energy at the stage's rate."""
    geom, p = _case(scheme, 9, 16, 4, "circ", 1, 1.72, 0.6, eps=1e-6)
    p = replace(p, disp_vp=0.0, idisp=2)
    pre = stage_coefficients(geom, p)
    o = pre["sbp"]["origin"]
    rng = np.random.default_rng(7)
    z = rng.normal(size=o["fm"].shape)
    x = z - jnp.sum(o["mass"] * z, axis=(0, 1)) / jnp.sum(o["mass"], axis=(0, 1))
    f = o["fm"] * x
    df = jnp.zeros(f.shape + geom["ixplus"].shape, dtype=complex).at[..., 0, 0].set(f)
    zero = jnp.zeros(df.shape[2:])
    p0 = replace(p, disp_par=0.0)
    pre0 = stage_coefficients(geom, p0)
    damped = origin_rate(df, p, o) - origin_rate(df, p0, pre0["sbp"]["origin"])
    stage = (
        sbp_parallel_rhs(df, zero, None, p, pre, sbp_moments(df, pre))
        - sbp_parallel_rhs(df, zero, None, p0, pre0, sbp_moments(df, pre0))
    )[..., 0, 0]
    metric = np.asarray(pre["sbp"]["mass"] * pre["sbp"]["norm"])
    metric = np.broadcast_to(metric, df.shape)[..., 0, 0]
    rate = jnp.sum(o["mass"] * x * damped / o["fm"]).real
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
    o = pre["sbp"]["origin"]
    values = np.random.default_rng(42).normal(size=(*o["fm"].shape, 1, 2))
    raw = jnp.asarray(values, dtype=jnp.complex128)
    monkeypatch.setattr(driver, "load_geometry", lambda path: geom)
    monkeypatch.setattr(config, "gkparams_from_input_and_geometry", lambda *args: p)
    monkeypatch.setattr(gkw, "K_files", lambda path: ["K"])
    monkeypatch.setattr(gkw, "load_gkw_k_dump", lambda *args, **kwargs: raw)
    df, _, _, state, _ = driver.gk_from_gkw_dir(str(tmp_path))
    expected = project_origin(raw, p, o)
    np.testing.assert_array_equal(df, expected)
    phi = _potential(expected[..., 0, 0], p, o)
    np.testing.assert_allclose(state.window_start_amp[0], mode_amplitude(phi[:, None, None], geom, p.norm_eps)[0])
