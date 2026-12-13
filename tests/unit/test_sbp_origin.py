"""Conservation, velocity boundary and production-stage checks for the Fourier origin."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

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
from gyaradax.solver.driver import gk_init, gk_run
from gyaradax.solver.krylov import slice_ky_geometry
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
    raw = unprojected[..., 0, 0] / fm
    _check("adiabatic_shift", z - act * (raw - np.sum(m * raw) / np.sum(m)), z)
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
        dict(nlapar=True),
        dict(nlbpar=True),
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


def test_nonuniform_collision_grid():
    geom, p = _case("sbp_4_2", 9, 16, 4, "circ", 1, 1.0, 0)
    coeff = _linear_coefficients(geom, p)
    geom = {**geom, "mugr": geom["mugr"].at[2].multiply(1.01)}
    with pytest.raises(ValueError, match="sbp_origin.*vperp"):
        precompute_sbp_origin(geom, replace(p, collisions=True), coeff)


def _kinetic(p, ratio, te):
    return replace(
        p,
        adiabatic_electrons=False,
        signz=jnp.array([1., -1.]),
        mas=jnp.array([1., ratio]),
        tmp=jnp.array([1., te]),
        de=jnp.ones(2),
        vthrat=jnp.array([1., np.sqrt(te / ratio)]),
        rln=jnp.ones(2),
        rlt=jnp.full(2, 3.),
    )


@pytest.mark.parametrize("scheme,ns,nv,nmu,model,sign,ratio,te,disp,collision,em", [
    ("sbp_4_1", 9, 8, 2, "circ", 1, 0.000272, 1.72, 0., "off", "es"),
    ("sbp_4_2", 11, 16, 4, "s-alpha", -1, 0.01, 1., 0.6, "full", "es"),
    ("sbp_4_2", 9, 8, 2, "circ", 1, 0.01, 1.72, 0., "pitch", "es"),
    ("sbp_4_1", 11, 16, 4, "circ", 1, 0.000272, 1.72, 0.6, "full", "es"),
    ("sbp_4_1", 8, 8, 2, "circ", 1, 0.000272, 1.72, 0., "off", "b"),
    ("sbp_4_2", 9, 16, 4, "s-alpha", -1, 0.01, 1., 0.6, "full", "b"),
    ("sbp_4_2", 8, 8, 2, "circ", 1, 0.01, 1.72, 0.6, "pitch", "a"),
    ("sbp_4_1", 9, 8, 2, "circ", 1, 0.000272, 1.72, 0.6, "full", "b"),
])
def test_kinetic_constraints(scheme, ns, nv, nmu, model, sign, ratio, te, disp, collision, em):
    geom, p = _case(scheme, ns, nv, nmu, model, sign, te, disp)
    p = replace(_kinetic(p, ratio, te), collisions=collision != "off", coll_freq_override=True,
                coll_freq=0.1, coll_en_scatter=collision == "full", coll_friction=collision == "full",
                coll_mom_conservation=True, coll_ene_conservation=True)
    p = replace(p, nlapar=em != "es", nlbpar=em == "b", beta=0.01)
    coeff = _linear_coefficients(geom, p)
    o = precompute_sbp_origin(geom, p, coeff)
    if p.nlbpar and disp:
        moment = (o["zeta"] * o["pressure"]).sum((0, 1, 2))
        p = replace(p, beta=3 * p.beta / float((o["coupling"] * moment).max()))
        o = precompute_sbp_origin(geom, p, coeff)
        np.testing.assert_allclose((o["kappa"] * moment).max(), 0.75)
    m, fm, s, u = (o[key] for key in ("mass", "fm", "s", "u"))
    q, a = o["charge"] * fm, o["current"] * u
    active = m > 0
    axes = (0, 1, 2)
    rng = np.random.default_rng(42)

    def project(z):
        df = (fm * z)[..., None, None]
        return project_origin(df, p, o)[..., 0, 0] / fm

    def rate(z):
        return origin_rate((fm * z)[..., None, None], p, o) / fm

    def h(z):
        if not p.nlbpar:
            return z
        return z - o["zeta"] * o["kappa"] * (o["pressure"] * z).sum(axes)

    if p.nlbpar:
        zeta = o["u"] * coeff["bpar_chi_factor"][..., 0, 0] * active
        _check("stage_coupling", o["zeta"] - zeta, zeta)
        for i in range(ns):
            mi = np.asarray(m[..., i])[active[..., i]]
            pressure = np.asarray(o["pressure"][..., i])[active[..., i]]
            metric = np.diag(mi) - float(o["kappa"][i]) * np.outer(pressure, pressure)
            np.testing.assert_array_equal(metric, metric.T)
            np.linalg.cholesky(metric)

    def check_constraints(z):
        _check("cell_charge", (q * z).sum(axes), abs(q * z).sum(axes))
        current = (a * z).sum(axes)
        _check("current_constraint", current if p.nlapar else s @ current, abs(a * z).sum(axes))

    z, w = rng.normal(size=(2, *m.shape)) + 1j * rng.normal(size=(2, *m.shape))
    banded = _velocity_flux(z, o["velocity_first"], o["velocity_second"])
    dense = np.zeros_like(z)
    for sp, mu, cell in np.ndindex(z.shape[0], nmu, ns):
        indices = np.flatnonzero(active[sp, :, mu, cell])
        values = np.asarray(o["current"])[sp, indices, mu, cell]
        dense[sp, indices, mu, cell] = _primitive(np.cumsum(values)) @ z[sp, indices, mu, cell]
    _check("kinetic velocity bands", banded - dense, dense, 1e-14)
    x, y = project(z), project(w)
    check_constraints(x)
    _check("idempotence", project(x) - x, x)
    _check("orthogonal", jnp.sum(m * (z - x).conj() * h(y)), jnp.sum(abs(m * z * y)))
    phi = rng.normal(size=ns)
    force = _orbit(active * u * phi, o)
    _check("gauge", _orbit(active * u * (1 + phi), o) - force, force)
    response = (o["current_dual"] * force).sum(axes)
    sigma = (a * o["current_dual"]).sum(axes)
    assert np.all(sigma > 0)
    _check("conductivity", response + sigma * (s @ phi), response)
    dx = rate(x)
    check_constraints(dx)
    damping = _dissipation(x, o)
    _check("damping_charge", (u * damping).sum(axes), abs(u * damping).sum(axes))
    f = fm * x
    curvature = jnp.roll(f, 1, axis=-1) - 2 * f + jnp.roll(f, -1, axis=-1)
    raw_power = (o["parallel_weight"] * abs(curvature)**2).sum()
    raw_power += (o["velocity_weight"] * abs(jnp.diff(x, n=2, axis=-3))**2).sum()
    _check("charge_projected_damping", jnp.vdot(h(x), damping) - raw_power, raw_power)
    if p.collisions:
        hx = h(x).reshape(-1, ns)
        weak = jnp.einsum("sij,js->is", _dense_landau(o["landau"], nv, nmu, ns), hx)
        damping += o["collision_mass_ratio"] * weak.reshape(m.shape)
    if not p.nlapar:
        from gyaradax.operators.sbp_origin import reported_origin_phi

        field_phi = reported_origin_phi(jnp.zeros((ns, 1, 1), dtype=x.dtype),
                                        (fm * x)[..., None, None], p, o)[:, 0, 0]
        _check("reported_gauge", jnp.sum(o["surface"] * field_phi), field_phi)
        unconstrained = (o["current_dual"] * (_orbit(x, o) - damping)).sum(axes)
        remaining = unconstrained - o["sigma"] * (s @ field_phi)
        _check("reported_multiplier", remaining - remaining.mean(), unconstrained)
    loss = jnp.vdot(h(x), damping).real
    if te == 1 or not p.collisions:
        assert loss >= 0
    _check("power_balance", jnp.vdot(h(x), m * dx).real + loss, jnp.sum(abs(x * m * dx)))
    if not disp and collision == "off":
        _check("skew", jnp.vdot(h(x), m * rate(y)) + jnp.vdot(dx, m * h(y)), jnp.sum(abs(dx * m * y)))
    if not p.nlbpar and (not p.collisions or te == 1):
        equilibrium = active * jnp.ones_like(x)
        check_constraints(equilibrium)
        undamped = {**o, "parallel_weight": jnp.zeros_like(o["parallel_weight"])}
        equilibrium_rate = origin_rate((fm * equilibrium)[..., None, None], p, undamped)
        _check("neutral_maxwellian", equilibrium_rate / fm, dx)


@pytest.mark.parametrize("nonlinear", [False, True])
@pytest.mark.parametrize("em", ["es", "a", "b"])
def test_kinetic_steps(nonlinear, em):
    geom, p = _case("sbp_4_1", 9, 8, 2, "circ", 1, 1.0, 0.6, nkx=3)
    p = replace(_kinetic(p, 0.000272, 1.), non_linear=nonlinear, naverage=2,
                nlapar=em != "es", nlbpar=em == "b", beta=0.04)
    frozen = replace(p, sbp_origin="frozen")
    df, geom, state = gk_init(geom, p)
    pre, other = (linear_precompute(geom, params) for params in (p, frozen))
    o = pre["sbp"]["origin"]
    m, fm, ix = (o[key] for key in ("mass", "fm", "ix"))
    mask = np.asarray(pre["sbp"]["active"])
    rng = np.random.default_rng(12)
    df += 1e-4 * fm[..., None, None] * rng.normal(size=df.shape)
    frozen_df, frozen_state = df, state
    x = project_origin(df, p, o)[..., ix, 0] / fm

    def energy_of(x):
        kinetic = jnp.sum(m * abs(x)**2)
        if p.nlbpar:
            pressure = (o["pressure"] * x).sum((0, 1, 2))
            kinetic -= jnp.sum(o["kappa"] * abs(pressure)**2)
        return kinetic

    if p.nlapar:
        phi, apar, bpar = create_ops(pre, "jax").compute_fields(df, geom, p, pre)
        np.testing.assert_array_equal(phi[:, ix, 0], 0)
        np.testing.assert_array_equal(apar[:, ix, 0], 0)
        if p.nlbpar:
            field = bpar[:, ix, 0]
            h = df[..., ix, 0] / fm + o["zeta"] * field
            velocity_weight = geom["bn"] * geom["intvp"][:, None, None] * geom["intmu"][:, None]
            thermal_weight = (p.tmp * p.de)[:, None, None, None] * o["theta"] * fm
            pressure = (geom["mugr"][:, None] * thermal_weight * velocity_weight * h).sum((0, 1, 2))
            _check("reported_pressure", field + p.beta * pressure, field)
    energy = energy_of(x)
    for step in range(3):
        if step == 0:
            df, _, _, state = gk_run(df, geom, p, state, 1, pre=pre)
            frozen_df, _, _, frozen_state = gk_run(frozen_df, geom, frozen, frozen_state, 1, pre=other)
        else:
            df, _, state = gksolve(df, geom, p, state, 1, pre=pre)
            frozen_df, _, frozen_state = gksolve(frozen_df, geom, frozen, frozen_state, 1, pre=other)
        x = df[..., ix, 0] / fm
        next_energy = energy_of(x)
        assert 0 < next_energy <= energy
        energy = next_energy
        for weight, derivative in ((fm * o["charge"], jnp.eye(9)), (o["u"] * o["current"], jnp.eye(9) if p.nlapar else o["s"])):
            moment = weight * x
            _check("step_constraint", derivative @ moment.sum((0, 1, 2)), abs(moment).sum((0, 1, 2)))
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
    assert linear_precompute(finite, p)["sbp"]["origin"] is None
    cfg.grid.ns = 8
    cfg.solver.nlbpar = True
    OmegaConf.save(cfg, path)
    with pytest.raises(ValueError, match="requires nlapar"):
        gkparams_from_config(load_config(path))
    cfg.solver.nlapar = True
    OmegaConf.save(cfg, path)
    em = gkparams_from_config(load_config(path))
    assert em.sbp_origin == "constrained" and em.nlapar and em.nlbpar


@pytest.mark.parametrize("gauss", [False, True])
def test_landau_cell_quadrature(gauss):
    from gyaradax.operators.sbp_landau import _cell_rings

    v = np.arange(6) - 2.5
    r = np.arange(3) + 0.5
    mass = r * np.exp(-v[:, None]**2 - r**2)
    mass[0, -1] = 0
    rings = _cell_rings(v, r, 1., mass, 1., gauss=gauss)
    energy = ((v[:, None] ** 2 + r**2) / 2).ravel()
    for gradient, coordinate in zip(rings.gradient, (rings.v, rings.r)):
        np.testing.assert_allclose(gradient @ energy, coordinate, atol=3e-15)
        np.testing.assert_allclose(gradient @ np.ones_like(energy), 0, atol=1e-15)
        np.testing.assert_array_equal(gradient[:, mass.ravel() == 0].toarray(), 0)
    np.testing.assert_allclose(rings.value @ np.ones_like(energy), 1, atol=1e-15)
    assert np.all(rings.weight > 0)
    # The two central cells touch both axes. Test the cylindrical measure
    # directly, independent of the stencil and outer boundary.
    inner = (abs(rings.v) < 1) & (rings.r < 1)
    assert inner.sum() == (8 if gauss else 2)
    z, radius = rings.v[inner], rings.r[inner]
    expected = radius * np.exp(-z**2 - radius**2) / (4 if gauss else 1)
    np.testing.assert_allclose(rings.weight[inner], expected, rtol=2e-15)


def test_landau_field_reuse():
    """Only share reflected cells with matching measures, geometry and cut support."""
    from gyaradax.operators.sbp_landau import apply_landau, landau_blocks

    geom, p = _case("sbp_4_2", 9, 12, 4, "circ", 1, 1.72, 0)
    p = replace(_kinetic(p, 0.000272, 1.72), collisions=True, coll_freq_override=True,
                coll_freq=0.002)
    v, mu = (np.asarray(geom[k]) for k in ("vpgr", "mugr"))
    field = np.array([1., 1.1, np.nextafter(1., 2.)])
    measure = np.array([1., 2., 1.])
    w = np.exp(-v[:, None, None]**2 - 2 * mu[:, None] * field)
    cut = np.ones_like(w)

    def build(i):
        return landau_blocks(v, mu, field[i], w[..., i], cut[..., i], measure[i], p)

    paired = build(slice(None))
    assert len(paired) == 2
    full = np.concatenate([build([i]) for i in range(3)])
    rng = np.random.default_rng(42)
    h = rng.normal(size=(2, *w.shape))
    expected = apply_landau(h, full)
    _check("reflected cells", apply_landau(h, paired) - expected, expected, 2e-13)
    measure[-1] += 1e-6
    assert len(build(slice(None))) == 3
    measure[-1] = 1.
    cut[[0, -1], -1, -1] = 0.
    assert len(build(slice(None))) == 3


@pytest.mark.parametrize("nv", [8, 9])
@pytest.mark.parametrize("complex_input", [False, True])
def test_landau_parity(nv, complex_input):
    from gyaradax.operators.sbp_landau import _parity_blocks, apply_landau

    nr, ns = 3, 5
    rng = np.random.default_rng(16)
    h = rng.normal(size=(3, nv, nr, ns))
    if complex_input:
        h = h + 1j * rng.normal(size=h.shape)
    flip = np.arange(3 * nv * nr).reshape(3, nv, nr)[:, ::-1].ravel()
    k = rng.normal(size=(ns, len(flip), len(flip)))
    k = (k + k[:, flip[:, None], flip]) / 2
    blocks = np.array([_parity_blocks(cell, nv, nr) for cell in k])
    expected = np.einsum("sij,js->is", k, h.reshape(-1, ns)).reshape(h.shape)
    actual = jax.jit(apply_landau)(h, blocks)
    _check("parity", actual - expected, expected, 2e-14)


def _dense_landau(blocks, nv, nr, ns):
    """Expand parity sectors for independent nodal moment and spectrum checks."""
    if len(blocks) != ns:
        blocks = np.concatenate((blocks, blocks[:ns // 2][::-1]))
    width = blocks.shape[-1]
    half = (nv + 1) // 2
    rows = np.arange(width).reshape(-1, half, nr)
    index = np.concatenate((rows, rows[:, :nv // 2][:, ::-1]), axis=1).ravel()
    sign = np.sign((nv - 1) / 2 - np.arange(nv))
    sign = np.broadcast_to(sign[None, :, None], (len(rows), nv, nr)).ravel()
    even, odd = np.asarray(blocks).transpose(1, 0, 2, 3)
    matrix = even[:, index[:, None], index] + sign[:, None] * sign * odd[:, index[:, None], index]
    return matrix / np.where(sign == 0, 1, 2)


@pytest.mark.parametrize("te,impurity", [(1.0, False), (2.0, False), (2.0, True)])
def test_landau_invariants(te, impurity):
    geom, p = _case("sbp_4_2", 9, 12, 4, "circ", 1, te, 0)
    p = replace(_kinetic(p, 0.000272, te), collisions=True, coll_freq_override=True,
                coll_freq=0.002)
    if impurity:
        p = replace(p, mas=jnp.array([1., 0.000272, 6.]), tmp=jnp.array([1., te, 0.8]),
                    signz=jnp.array([1., -1., 3.]), de=jnp.array([0.85, 1., 0.05]),
                    vthrat=jnp.sqrt(jnp.array([1., te / 0.000272, 0.8 / 6.])),
                    rln=jnp.ones(3), rlt=jnp.ones(3))
    o = precompute_sbp_origin(geom, p, _linear_coefficients(geom, p))
    mass = np.asarray(o["mass"])
    stiffness = _dense_landau(o["landau"], 12, 4, 9)
    n = len(p.mas)
    v = np.asarray(geom["vpgr"])[:, None, None]
    energy = (v**2 + 2 * np.asarray(geom["mugr"])[:, None] * geom["bn"])
    energy = np.asarray(p.tmp)[:, None, None, None] * energy
    drift = np.sqrt(2 * np.asarray(p.mas * p.tmp))[:, None, None, None] * v
    for mode in [*np.eye(n)[:, :, None, None, None], drift, energy]:
        phi = np.broadcast_to(mode, mass.shape).reshape(-1, 9).T
        left = np.einsum("si,sij->sj", phi, stiffness)
        _check("landau_left", left, np.abs(phi)[:, None, :] @ abs(stiffness), tol=1e-13)
        if te == 1:
            right = np.einsum("sij,sj->si", stiffness, phi)
            _check("landau_right", right, abs(stiffness) @ abs(phi)[:, :, None], tol=1e-13)
    for k, weights in zip(stiffness, mass.reshape(-1, 9).T):
        np.testing.assert_array_equal(k[weights == 0], 0)
        if te == 1:
            _check("landau_symmetry", k - k.T, k, tol=1e-14)
            root = np.sqrt(weights[weights > 0])
            scaled = k[weights > 0][:, weights > 0] / root / root[:, None]
            eig = np.linalg.eigvalsh(scaled)
            assert np.max(abs(eig[: n + 2])) < 1e-13 * eig[-1]
            assert eig[n + 2] > 1e-13 * eig[-1]
        else:
            assert not np.allclose(k, k.T, atol=1e-15, rtol=1e-13)
    if te != 1:
        common_flow = np.broadcast_to(drift / np.asarray(p.tmp)[:, None, None, None], mass.shape)
        rate = np.einsum("sij,js->si", stiffness, common_flow.reshape(-1, 9))
        assert np.linalg.norm(rate) > 1e-12 * np.linalg.norm(stiffness)
    isolated = {**o, "s": jnp.zeros_like(o["s"])}
    for mode in (drift, energy):
        h = np.broadcast_to(mode, mass.shape).copy()
        h[1:] = 0
        dx = origin_rate((o["fm"] * h)[..., None, None], p, isolated) / o["fm"]
        exchange = (mass / o["collision_mass_ratio"] * mode * dx).sum(axis=(1, 2))
        _check("exchange", exchange.sum(axis=0), exchange, tol=2e-13)


@pytest.mark.parametrize("te,me,ni", [(1., 0.000272, 1.), (2., 0.000272, 1.), (2., 0.5, 0.4)])
def test_landau_drag_refinement(te, me, ni):
    from gyaradax.operators.collisions import _collision_pairs
    from gyaradax.operators.sbp_landau import landau_blocks

    measured = []
    for nv, nr in ((12, 6), (24, 12), (40, 20)):
        geom, p = _case("sbp_4_2", 9, nv, nr, "circ", 1, te, 0)
        p = replace(_kinetic(p, me, te), de=jnp.array([ni, 1.]), coll_freq_override=True, coll_freq=0.002)
        v, mu = (np.asarray(geom[k]) for k in ("vpgr", "mugr"))
        w = np.exp(-(v[:, None] ** 2) - 2 * mu) / np.pi**1.5
        w *= np.asarray(geom["intvp"])[:, None] * np.asarray(geom["intmu"])
        blocks = landau_blocks(v, mu, np.ones(1), w[..., None], np.ones_like(w[..., None]),
                               np.ones(1), p)
        (k,) = _dense_landau(blocks, nv, nr, 1)
        momentum = np.sqrt(2 * np.asarray(p.mas * p.tmp))[:, None, None] * np.broadcast_to(
            v[:, None], w.shape
        )
        h = momentum.copy()
        h[0] = 0
        change = -momentum * (k @ h.ravel()).reshape(h.shape)
        gains = change.sum(axis=(1, 2)) / (w * h[1] ** 2).sum()
        print(f"{nv}x{nr} recoil and drag {gains}")
        np.testing.assert_allclose(gains[0], -gains[1], rtol=2e-13)
        measured.append(-gains[1])
    targets, _, coefficients = _collision_pairs(p)
    ion, electron = zip(*targets)
    gamma = np.sqrt(2) * float(coefficients(electron, ion)[0]) * te**2
    me = float(p.mas[1])
    exact = 2 * gamma * (1 / me + 1) / me * np.sqrt(2 / np.pi) / (3 * (te / me + 1)**1.5)
    print(f"continuum drag {exact:.9f}")
    if te == 1:
        np.testing.assert_allclose(exact, 0.0803627, rtol=1e-6)
    errors = abs(np.array(measured) / exact - 1)
    assert np.all(np.diff(errors) < 0)
    assert errors[-1] < 0.005


@pytest.mark.parametrize("mass", [0.000272, 1.5])
def test_landau_heat_exchange(mass):
    """Heat transferred from a perturbed unit-temperature Maxwellian to its partner."""
    from gyaradax.operators.collisions import _collision_pairs
    from gyaradax.operators.sbp_landau import apply_landau, landau_blocks

    errors = []
    for nv, nr in ((12, 6), (24, 12), (40, 20)):
        geom, p = _case("sbp_4_2", 9, nv, nr, "circ", 1, 1., 0)
        p = replace(_kinetic(p, mass, 1.), coll_freq_override=True, coll_freq=0.002)
        v, mu = (np.asarray(geom[k]) for k in ("vpgr", "mugr"))
        energy = v[:, None] ** 2 + 2 * mu
        w = np.exp(-energy) / np.pi**1.5
        w *= np.asarray(geom["intvp"])[:, None] * np.asarray(geom["intmu"])
        blocks = landau_blocks(v, mu, np.ones(1), w[..., None], np.ones_like(w[..., None]),
                               np.ones(1), p)
        h = np.stack((energy - 1.5, np.zeros_like(energy)))
        rate = -apply_landau(h[..., None], blocks)[..., 0]
        loss, gain = (rate * energy).sum(axis=(1, 2))
        np.testing.assert_allclose(-loss, gain, rtol=2e-12)
        targets, _, coefficients = _collision_pairs(p)
        gamma = np.sqrt(2) * float(coefficients(*zip(*targets))[0])
        exact = 2 * gamma * np.sqrt(2 / np.pi) / ((1 + mass) * np.sqrt(1 + 1 / mass))
        errors.append(abs(float(gain) / exact - 1))
    assert np.all(np.diff(errors) < 0)
    assert errors[-1] < 5e-4


def _electron_background(p):
    mass = 0.000272
    return replace(
        p,
        coll_bg_mas=(p.mas, mass),
        coll_bg_signz=(p.signz, -1.0),
        coll_bg_tmp=(p.tmp, p.tmp_e),
        coll_bg_de=(p.de, p.signz * p.de),
        coll_bg_vthrat=(p.vthrat, np.sqrt(p.tmp_e / mass)),
    )


@pytest.mark.parametrize("nv,nr,tolerance", [(12, 4, 0.01), (24, 12, 0.003)])
def test_landau_adiabatic_background(nv, nr, tolerance):
    from gyaradax.operators.collisions import _collision_pairs, _D_thth, _D_vv

    geom, p = _case("sbp_4_2", 9, nv, nr, "circ", 1, 1.72, 0)
    p = replace(p, collisions=True, coll_freq_override=True, coll_freq=0.002)
    coeff = _linear_coefficients(geom, p)
    ion = precompute_sbp_origin(geom, p, coeff)
    p = replace(
        _electron_background(p), coll_pitch_angle=False, coll_en_scatter=False, coll_friction=False
    )
    o = precompute_sbp_origin(geom, p, coeff)
    k = _dense_landau(o["landau"] - ion["landau"], nv, nr, 9)
    targets, backgrounds, coefficients = _collision_pairs(p)
    gamma, scale, _ = coefficients(next(zip(*targets)), list(zip(*backgrounds))[1])
    v = np.asarray(geom["vpgr"])[:, None, None]
    r = np.sqrt(2 * np.asarray(geom["mugr"])[:, None] * geom["bn"])
    mass = np.asarray(o["mass"])
    expected = np.zeros(mass.shape[-1])
    # Integrate the electron bath analytically at each ion midpoint.
    for s, weight in enumerate(np.moveaxis(mass, -1, 0)):
        active = weight > 0
        left = np.vstack([np.zeros_like(active[:1]), active[:-1]])
        right = np.vstack([active[1:], np.zeros_like(active[:1])])
        inner = np.column_stack([active[:, 0], active[:, :-1]])
        outer = np.column_stack([active[:, 1:], np.zeros_like(active[:, :1])])
        dz = (right.astype(float) - left) * (v[1] - v[0]) / 2
        z = v[:, 0] + dz
        radius = r[:, s] + (outer.astype(float) - inner) * r[0, s]
        speed = np.hypot(z, radius)
        pitch = np.asarray(_D_thth(speed, gamma, scale))
        radial = np.asarray(_D_vv(speed, gamma, scale))
        diffusion = np.divide(
            pitch * radius**2 + radial * z**2, speed**2, where=speed > 0,
            out=np.full_like(speed, 2 * gamma * scale / (3 * np.sqrt(np.pi))),
        )
        drag = 2 * (p.tmp / p.tmp_e - 1) * radial * z**2
        faces = (left.astype(float) + right) * (inner.astype(float) + outer)
        expected[s] = (weight * faces * (diffusion + drag) / 4).sum()
    drift = np.broadcast_to(v, mass.shape).reshape(-1, mass.shape[-1])
    actual = np.einsum("is,sij,js->s", drift, k, drift)
    print("adiabatic drift relative to continuum background convolution", actual / expected)
    np.testing.assert_allclose(actual, expected, rtol=tolerance)
    # a density perturbation of colder ions gains energy from the electron bath
    energy = np.broadcast_to(v**2 + r**2, mass.shape).reshape(-1, mass.shape[-1])
    assert np.all(-np.einsum("is,sij->s", energy, k) > 0)
    _check("background_density", k.sum(axis=1), k)
    stiffness = _dense_landau(o["landau"], nv, nr, 9)
    _check("adiabatic_density", stiffness.sum(axis=1), stiffness)


@pytest.mark.parametrize("dz,ra,rb", [
    (0.0002, 1.0001, 1.), (1., 1., 0.5), (1., 1., 0.001), (1., 0., 0.), (0., 1., 0.)
])
def test_landau_angular_quadrature(dz, ra, rb):
    from types import SimpleNamespace
    from scipy.integrate import quad_vec
    from gyaradax.operators.sbp_landau import _angular_tensors

    a = SimpleNamespace(v=np.array([dz]), r=np.array([ra]), thermal=1.)
    b = SimpleNamespace(v=np.zeros(1), r=np.array([rb]), thermal=1.)

    def projected(theta):
        c, s = np.cos(theta), np.sin(theta)
        velocity = np.array([ra - rb * c, -rb * s, dz])
        dist2 = velocity @ velocity
        kernel = (dist2 * np.eye(3) - np.outer(velocity, velocity)) / dist2**1.5
        axial = [0, 0, 1]
        left, right = np.array([axial, [1, 0, 0]]), np.array([axial, [c, s, 0]])
        return np.stack([left @ kernel @ left.T, right @ kernel @ right.T, left @ kernel @ right.T])

    ref, _ = quad_vec(projected, 0, np.pi, epsrel=1e-12)
    result = np.asarray(_angular_tensors(a, b, slice(None)))[..., 0, 0]
    np.testing.assert_allclose(result, ref / np.pi, rtol=2e-11, atol=2e-13)


def test_landau_fixed_positive_background():
    geom, p = _case("sbp_4_2", 9, 8, 2, "circ", 1, 1, 0)
    p = replace(_kinetic(p, 0.01, 1), collisions=True, coll_freq_override=True, coll_freq=.1)
    coeff = _linear_coefficients(geom, p)
    base = precompute_sbp_origin(geom, p, coeff)["landau"]
    # The finite-wave-number stencil switches must leave the Landau matrix intact.
    disabled = replace(
        p, coll_pitch_angle=False, coll_en_scatter=False, coll_friction=False,
        coll_mom_conservation=True, coll_ene_conservation=True,
    )
    off = _linear_coefficients(geom, disabled)
    np.testing.assert_array_equal(off["coll_stencil"], 0)
    assert np.any(coeff["coll_stencil"])
    np.testing.assert_array_equal(
        precompute_sbp_origin(geom, disabled, off)["landau"], base
    )
    p = replace(p, coll_bg_mas=[1., .01, 4.], coll_bg_signz=[1., -1., 2.],
                coll_bg_tmp=[1., 1., 1.], coll_bg_de=[1., 1., .1],
                coll_bg_vthrat=[1., 10., .5])
    fixed = precompute_sbp_origin(geom, p, coeff)["landau"]
    assert np.linalg.norm(fixed - base) > 0
    with pytest.raises(ValueError, match="background"):
        precompute_sbp_origin(geom, replace(p, coll_bg_tmp=[1., 1., -1.]), coeff)
    fixed_only = replace(p, coll_bg_mas=[4.], coll_bg_signz=[2.], coll_bg_tmp=[1.],
                         coll_bg_de=[.1], coll_bg_vthrat=[.5])
    bath = precompute_sbp_origin(geom, fixed_only, coeff)["landau"]
    half = bath.shape[-1] // 2
    for target in (slice(half), slice(half, None)):
        block = bath[..., target, target]
        delta = (fixed - base)[..., target, target]
        np.testing.assert_allclose(delta / np.linalg.norm(delta), block / np.linalg.norm(block),
                                   rtol=2e-10, atol=1e-14)
    np.testing.assert_array_equal(bath[..., :half, half:], 0)
    np.testing.assert_array_equal(bath[..., half:, :half], 0)
    with pytest.raises(ValueError, match="nonreciprocal"):
        precompute_sbp_origin(geom, replace(fixed_only, coll_bg_mas=[1.], coll_bg_signz=[1.],
                                             coll_bg_de=[1.], coll_bg_vthrat=[1.]), coeff)


def test_kinetic_origin_fields():
    """The reported potential must recover the constrained field after moment reduction."""
    from gyaradax.operators.poisson import calculate_phi
    from gyaradax.operators.sbp_origin import reported_origin_phi

    geom, params = _case("sbp_4_2", 9, 8, 2, "circ", 1, 1.0, 0.6, nkx=3)
    params = _kinetic(params, 0.01, 1.0)
    pre = stage_coefficients(geom, params)
    origin = pre["sbp"]["origin"]
    ix, iy = origin["ix"], origin["iy"]
    fm = origin["fm"]
    noise = np.random.default_rng(42).standard_normal(fm.shape + geom["ixplus"].shape)
    df = project_origin(fm[..., None, None] * noise, params, origin)
    phi = create_ops(pre, "jax").compute_fields(df, geom, params, pre)[0]
    expected = reported_origin_phi(jnp.zeros_like(phi), df, params, origin)[:, ix, iy]
    assert np.any(expected)
    _check("stage_phi", phi[:, ix, iy] - expected, expected)
    for tables in (pre, None):
        direct = calculate_phi(geom, df, params, tables)
        _check("direct_phi", direct[:, ix, iy] - expected, expected)
