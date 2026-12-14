"""Conservation, velocity boundary and production-stage checks for the Fourier origin."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.core.params import (
    GKParams,
    gkparams_from_config,
    load_config,
)
from gyaradax.operators.precompute import (
    _linear_coefficients,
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
from tests.support.origin import _case, _check, _dense_landau, _kinetic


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
        a, theta = o.current[:, m].T, o.theta[:, m].T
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
            x[:, m : m + 1], o.velocity_first[m : m + 1], o.velocity_second[m : m + 1]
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
        for i, j in zip(*np.nonzero(o.s)):
            small, big = (i, j) if active[i].sum() <= active[j].sum() else (j, i)
            block = (np.diag(a[small] + a[big]) + c[small] - c[big]) / 2
            lo, hi = np.flatnonzero(active[small])[[0, -1]]
            for k in np.flatnonzero(~active[small]):
                block[np.clip(k, lo, hi)] += block[k]
                block[k] = 0
            blocks[i, :, j] = -o.s[i, j] * (block if small == i else block.T)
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
    o = jax.tree.map(np.asarray, precompute_sbp_origin(geom, params, coeff))
    m, a, s, fm = o.mass, o.current, o.s, o.fm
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
        * o.theta
        * fm
        * x,
        axis=(0, 1),
    )
    phi = (params.tmp_e / params.de_e) * (rho - np.dot(o.surface, rho))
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
    expected_power = np.sum(o.parallel_weight * curvature**2)
    expected_power += np.sum(o.velocity_weight * np.diff(hx, n=2, axis=0) ** 2)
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


def test_nonuniform_collision_grid():
    geom, p = _case("sbp_4_2", 9, 16, 4, "circ", 1, 1.0, 0)
    coeff = _linear_coefficients(geom, p)
    geom = {**geom, "mugr": geom["mugr"].at[2].multiply(1.01)}
    with pytest.raises(ValueError, match="sbp_origin.*vperp"):
        precompute_sbp_origin(geom, replace(p, collisions=True), coeff)


@pytest.mark.parametrize(
    "scheme,ns,nv,nmu,model,sign,ratio,te,disp,collision,em",
    [
        ("sbp_4_1", 9, 8, 2, "circ", 1, 0.000272, 1.72, 0.0, "off", "es"),
        ("sbp_4_2", 11, 16, 4, "s-alpha", -1, 0.01, 1.0, 0.6, "full", "es"),
        ("sbp_4_2", 9, 8, 2, "circ", 1, 0.01, 1.72, 0.0, "pitch", "es"),
        ("sbp_4_1", 11, 16, 4, "circ", 1, 0.000272, 1.72, 0.6, "full", "es"),
        ("sbp_4_1", 8, 8, 2, "circ", 1, 0.000272, 1.72, 0.0, "off", "b"),
        ("sbp_4_2", 9, 16, 4, "s-alpha", -1, 0.01, 1.0, 0.6, "full", "b"),
        ("sbp_4_2", 8, 8, 2, "circ", 1, 0.01, 1.72, 0.6, "pitch", "a"),
        ("sbp_4_1", 9, 8, 2, "circ", 1, 0.000272, 1.72, 0.6, "full", "b"),
    ],
)
def test_kinetic_constraints(scheme, ns, nv, nmu, model, sign, ratio, te, disp, collision, em):
    geom, p = _case(scheme, ns, nv, nmu, model, sign, te, disp)
    p = replace(
        _kinetic(p, ratio, te),
        collisions=collision != "off",
        coll_freq_override=True,
        coll_freq=0.1,
        coll_en_scatter=collision == "full",
        coll_friction=collision == "full",
        coll_mom_conservation=True,
        coll_ene_conservation=True,
    )
    p = replace(p, nlapar=em != "es", nlbpar=em == "b", beta=0.01)
    coeff = _linear_coefficients(geom, p)
    o = precompute_sbp_origin(geom, p, coeff)
    if p.nlbpar and disp:
        moment = (o.zeta * o.pressure).sum((0, 1, 2))
        p = replace(p, beta=3 * p.beta / float((o.coupling * moment).max()))
        o = precompute_sbp_origin(geom, p, coeff)
        np.testing.assert_allclose((o.kappa * moment).max(), 0.75)
    m, fm, s, u = o.mass, o.fm, o.s, o.u
    q, a = o.charge * fm, o.current * u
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
        return z - o.zeta * o.kappa * (o.pressure * z).sum(axes)

    if p.nlbpar:
        zeta = o.u * coeff.fields.bpar_chi_factor[..., 0, 0] * active
        _check("stage_coupling", o.zeta - zeta, zeta)
        for i in range(ns):
            mi = np.asarray(m[..., i])[active[..., i]]
            pressure = np.asarray(o.pressure[..., i])[active[..., i]]
            metric = np.diag(mi) - float(o.kappa[i]) * np.outer(pressure, pressure)
            np.testing.assert_array_equal(metric, metric.T)
            np.linalg.cholesky(metric)

    def check_constraints(z):
        _check("cell_charge", (q * z).sum(axes), abs(q * z).sum(axes))
        current = (a * z).sum(axes)
        _check("current_constraint", current if p.nlapar else s @ current, abs(a * z).sum(axes))

    z, w = rng.normal(size=(2, *m.shape)) + 1j * rng.normal(size=(2, *m.shape))
    banded = _velocity_flux(z, o.velocity_first, o.velocity_second)
    dense = np.zeros_like(z)
    for sp, mu, cell in np.ndindex(z.shape[0], nmu, ns):
        indices = np.flatnonzero(active[sp, :, mu, cell])
        values = np.asarray(o.current)[sp, indices, mu, cell]
        dense[sp, indices, mu, cell] = _primitive(np.cumsum(values)) @ z[sp, indices, mu, cell]
    _check("kinetic velocity bands", banded - dense, dense, 1e-14)
    x, y = project(z), project(w)
    check_constraints(x)
    _check("idempotence", project(x) - x, x)
    _check("orthogonal", jnp.sum(m * (z - x).conj() * h(y)), jnp.sum(abs(m * z * y)))
    phi = rng.normal(size=ns)
    force = _orbit(active * u * phi, o)
    _check("gauge", _orbit(active * u * (1 + phi), o) - force, force)
    response = (o.current_dual * force).sum(axes)
    sigma = (a * o.current_dual).sum(axes)
    assert np.all(sigma > 0)
    _check("conductivity", response + sigma * (s @ phi), response)
    dx = rate(x)
    check_constraints(dx)
    damping = _dissipation(x, o)
    _check("damping_charge", (u * damping).sum(axes), abs(u * damping).sum(axes))
    f = fm * x
    curvature = jnp.roll(f, 1, axis=-1) - 2 * f + jnp.roll(f, -1, axis=-1)
    raw_power = (o.parallel_weight * abs(curvature) ** 2).sum()
    raw_power += (o.velocity_weight * abs(jnp.diff(x, n=2, axis=-3)) ** 2).sum()
    _check("charge_projected_damping", jnp.vdot(h(x), damping) - raw_power, raw_power)
    if p.collisions:
        hx = h(x).reshape(-1, ns)
        weak = jnp.einsum("sij,js->is", _dense_landau(o.landau, nv, nmu, ns), hx)
        damping += o.collision_mass_ratio * weak.reshape(m.shape)
    if not p.nlapar:
        from gyaradax.operators.sbp_origin import reported_origin_phi

        field_phi = reported_origin_phi(
            jnp.zeros((ns, 1, 1), dtype=x.dtype), (fm * x)[..., None, None], p, o
        )[:, 0, 0]
        _check("reported_gauge", jnp.sum(o.surface * field_phi), field_phi)
        unconstrained = (o.current_dual * (_orbit(x, o) - damping)).sum(axes)
        remaining = unconstrained - o.sigma * (s @ field_phi)
        _check("reported_multiplier", remaining - remaining.mean(), unconstrained)
    loss = jnp.vdot(h(x), damping).real
    if te == 1 or not p.collisions:
        assert loss >= 0
    _check("power_balance", jnp.vdot(h(x), m * dx).real + loss, jnp.sum(abs(x * m * dx)))
    if not disp and collision == "off":
        _check(
            "skew", jnp.vdot(h(x), m * rate(y)) + jnp.vdot(dx, m * h(y)), jnp.sum(abs(dx * m * y))
        )
    if not p.nlbpar and (not p.collisions or te == 1):
        equilibrium = active * jnp.ones_like(x)
        check_constraints(equilibrium)
        undamped = replace(o, parallel_weight=jnp.zeros_like(o.parallel_weight))
        equilibrium_rate = origin_rate((fm * equilibrium)[..., None, None], p, undamped)
        _check("neutral_maxwellian", equilibrium_rate / fm, dx)
