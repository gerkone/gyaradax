from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.operators.precompute import (
    _linear_coefficients,
)
from gyaradax.operators.sbp_origin import (
    origin_rate,
    precompute_sbp_origin,
)
from tests.support.origin import _case, _check, _dense_landau, _electron_background, _kinetic

pytestmark = pytest.mark.verification


@pytest.mark.parametrize("gauss", [False, True])
def test_landau_cell_quadrature(gauss):
    from gyaradax.operators.sbp_landau import _cell_rings

    v = np.arange(6) - 2.5
    r = np.arange(3) + 0.5
    mass = r * np.exp(-(v[:, None] ** 2) - r**2)
    mass[0, -1] = 0
    rings = _cell_rings(v, r, 1.0, mass, 1.0, gauss=gauss)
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
    expected = radius * np.exp(-(z**2) - radius**2) / (4 if gauss else 1)
    np.testing.assert_allclose(rings.weight[inner], expected, rtol=2e-15)


def test_landau_field_reuse():
    """Only share reflected cells with matching measures, geometry and cut support."""
    from gyaradax.operators.sbp_landau import apply_landau, landau_blocks

    geom, p = _case("sbp_4_2", 9, 12, 4, "circ", 1, 1.72, 0)
    p = replace(
        _kinetic(p, 0.000272, 1.72), collisions=True, coll_freq_override=True, coll_freq=0.002
    )
    v, mu = (np.asarray(geom[k]) for k in ("vpgr", "mugr"))
    field = np.array([1.0, 1.1, np.nextafter(1.0, 2.0)])
    measure = np.array([1.0, 2.0, 1.0])
    w = np.exp(-(v[:, None, None] ** 2) - 2 * mu[:, None] * field)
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
    measure[-1] = 1.0
    cut[[0, -1], -1, -1] = 0.0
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


@pytest.mark.parametrize("te,impurity", [(1.0, False), (2.0, False), (2.0, True)])
def test_landau_invariants(te, impurity):
    geom, p = _case("sbp_4_2", 9, 12, 4, "circ", 1, te, 0)
    p = replace(
        _kinetic(p, 0.000272, te), collisions=True, coll_freq_override=True, coll_freq=0.002
    )
    if impurity:
        p = replace(
            p,
            mas=jnp.array([1.0, 0.000272, 6.0]),
            tmp=jnp.array([1.0, te, 0.8]),
            signz=jnp.array([1.0, -1.0, 3.0]),
            de=jnp.array([0.85, 1.0, 0.05]),
            vthrat=jnp.sqrt(jnp.array([1.0, te / 0.000272, 0.8 / 6.0])),
            rln=jnp.ones(3),
            rlt=jnp.ones(3),
        )
    o = precompute_sbp_origin(geom, p, _linear_coefficients(geom, p))
    mass = np.asarray(o.mass)
    stiffness = _dense_landau(o.landau, 12, 4, 9)
    n = len(p.mas)
    v = np.asarray(geom["vpgr"])[:, None, None]
    energy = v**2 + 2 * np.asarray(geom["mugr"])[:, None] * geom["bn"]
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
    isolated = replace(o, s=jnp.zeros_like(o.s))
    for mode in (drift, energy):
        h = np.broadcast_to(mode, mass.shape).copy()
        h[1:] = 0
        dx = origin_rate((o.fm * h)[..., None, None], p, isolated) / o.fm
        exchange = (mass / o.collision_mass_ratio * mode * dx).sum(axis=(1, 2))
        _check("exchange", exchange.sum(axis=0), exchange, tol=2e-13)


@pytest.mark.parametrize("te,me,ni", [(1.0, 0.000272, 1.0), (2.0, 0.000272, 1.0), (2.0, 0.5, 0.4)])
def test_landau_drag_refinement(te, me, ni):
    from gyaradax.operators.collisions import _collision_pairs
    from gyaradax.operators.sbp_landau import landau_blocks

    measured = []
    for nv, nr in ((12, 6), (24, 12), (40, 20)):
        geom, p = _case("sbp_4_2", 9, nv, nr, "circ", 1, te, 0)
        p = replace(
            _kinetic(p, me, te), de=jnp.array([ni, 1.0]), coll_freq_override=True, coll_freq=0.002
        )
        v, mu = (np.asarray(geom[k]) for k in ("vpgr", "mugr"))
        w = np.exp(-(v[:, None] ** 2) - 2 * mu) / np.pi**1.5
        w *= np.asarray(geom["intvp"])[:, None] * np.asarray(geom["intmu"])
        blocks = landau_blocks(
            v, mu, np.ones(1), w[..., None], np.ones_like(w[..., None]), np.ones(1), p
        )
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
    exact = 2 * gamma * (1 / me + 1) / me * np.sqrt(2 / np.pi) / (3 * (te / me + 1) ** 1.5)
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
        geom, p = _case("sbp_4_2", 9, nv, nr, "circ", 1, 1.0, 0)
        p = replace(_kinetic(p, mass, 1.0), coll_freq_override=True, coll_freq=0.002)
        v, mu = (np.asarray(geom[k]) for k in ("vpgr", "mugr"))
        energy = v[:, None] ** 2 + 2 * mu
        w = np.exp(-energy) / np.pi**1.5
        w *= np.asarray(geom["intvp"])[:, None] * np.asarray(geom["intmu"])
        blocks = landau_blocks(
            v, mu, np.ones(1), w[..., None], np.ones_like(w[..., None]), np.ones(1), p
        )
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
    k = _dense_landau(o.landau - ion.landau, nv, nr, 9)
    targets, backgrounds, coefficients = _collision_pairs(p)
    gamma, _ = coefficients(next(zip(*targets)), list(zip(*backgrounds))[1])
    scale = p.vthrat / p.coll_bg_vthrat[1]
    v = np.asarray(geom["vpgr"])[:, None, None]
    r = np.sqrt(2 * np.asarray(geom["mugr"])[:, None] * geom["bn"])
    mass = np.asarray(o.mass)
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
            pitch * radius**2 + radial * z**2,
            speed**2,
            where=speed > 0,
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
    stiffness = _dense_landau(o.landau, nv, nr, 9)
    _check("adiabatic_density", stiffness.sum(axis=1), stiffness)


@pytest.mark.parametrize(
    "dz,ra,rb",
    [(0.0002, 1.0001, 1.0), (1.0, 1.0, 0.5), (1.0, 1.0, 0.001), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
)
def test_landau_angular_quadrature(dz, ra, rb):
    from types import SimpleNamespace

    from scipy.integrate import quad_vec

    from gyaradax.operators.sbp_landau import _angular_tensors

    a = SimpleNamespace(v=np.array([dz]), r=np.array([ra]), thermal=1.0)
    b = SimpleNamespace(v=np.zeros(1), r=np.array([rb]), thermal=1.0)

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
    p = replace(_kinetic(p, 0.01, 1), collisions=True, coll_freq_override=True, coll_freq=0.1)
    coeff = _linear_coefficients(geom, p)
    base = precompute_sbp_origin(geom, p, coeff).landau
    # The finite-wave-number stencil switches must leave the Landau matrix intact.
    disabled = replace(
        p,
        coll_pitch_angle=False,
        coll_en_scatter=False,
        coll_friction=False,
        coll_mom_conservation=True,
        coll_ene_conservation=True,
    )
    off = _linear_coefficients(geom, disabled)
    np.testing.assert_array_equal(off.collisions.stencil, 0)
    assert np.any(coeff.collisions.stencil)
    np.testing.assert_array_equal(precompute_sbp_origin(geom, disabled, off).landau, base)
    p = replace(
        p,
        coll_bg_mas=[1.0, 0.01, 4.0],
        coll_bg_signz=[1.0, -1.0, 2.0],
        coll_bg_tmp=[1.0, 1.0, 1.0],
        coll_bg_de=[1.0, 1.0, 0.1],
        coll_bg_vthrat=[1.0, 10.0, 0.5],
    )
    fixed = precompute_sbp_origin(geom, p, coeff).landau
    assert np.linalg.norm(fixed - base) > 0
    with pytest.raises(ValueError, match="background"):
        precompute_sbp_origin(geom, replace(p, coll_bg_tmp=[1.0, 1.0, -1.0]), coeff)
    fixed_only = replace(
        p,
        coll_bg_mas=[4.0],
        coll_bg_signz=[2.0],
        coll_bg_tmp=[1.0],
        coll_bg_de=[0.1],
        coll_bg_vthrat=[0.5],
    )
    bath = precompute_sbp_origin(geom, fixed_only, coeff).landau
    half = bath.shape[-1] // 2
    for target in (slice(half), slice(half, None)):
        block = bath[..., target, target]
        delta = (fixed - base)[..., target, target]
        np.testing.assert_allclose(
            delta / np.linalg.norm(delta), block / np.linalg.norm(block), rtol=2e-10, atol=1e-14
        )
    np.testing.assert_array_equal(bath[..., :half, half:], 0)
    np.testing.assert_array_equal(bath[..., half:, :half], 0)
    with pytest.raises(ValueError, match="nonreciprocal"):
        precompute_sbp_origin(
            geom,
            replace(
                fixed_only,
                coll_bg_mas=[1.0],
                coll_bg_signz=[1.0],
                coll_bg_de=[1.0],
                coll_bg_vthrat=[1.0],
            ),
            coeff,
        )
