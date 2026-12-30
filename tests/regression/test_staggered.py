"""Identities and analytic cases of the staggered prototype."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.verification


def test_parallel_winding_and_critical_drive():
    from verification.common import winding
    from verification.staggered.checks.parallel import dispersion, response
    from verification.wave_theory import marginal

    box = dispersion.Window()
    w = box.contour(512)
    count, moment = winding(lambda z: (z - 1j) * (z - 1 - 2j) * (z + 1j), w)
    assert count == 2
    assert moment == pytest.approx(1 + 3j, abs=1e-4)
    with pytest.raises(ValueError, match="Singular"):
        winding(lambda z: z - w[0], w)
    with pytest.raises(ValueError, match="Underresolved"):
        winding(lambda z: np.where(z == w[1], -1.0, 1.0), w)
    zeta, _ = marginal(0.5)
    for j in (1, 3):
        slab = response.model("K4", drive=j)
        assert abs(slab.dielectric(j, j * zeta)[0, 0]) < 1e-12
    slab = response.model("K4", drive=1.2)
    count, root = dispersion.continuum(slab, 1, box)
    assert count == 1 and box.contains(root)
    assert dispersion.continuum(slab, 2, box) == (0, None)
    # a real growth threshold with an independently known displacement
    onset = dispersion.boundary(slab, 3, np.array([[-3.0]]), np.eye(1), -0.15, 1.0e-6)
    assert onset["relative_shift"] == pytest.approx(0.050001)
    assert "unresolved" in dispersion.boundary(slab, 3, np.zeros((1, 1)), np.eye(1), -9.0, 1e-6)


@pytest.mark.parametrize("nv", [2, 3, 4, 5, 6, 9, 16, 33, 64])
def test_compact_velocity_form(nv):
    from verification.staggered.operators.closure import factor

    v = (2 * np.arange(nv // 2, nv) + 1 - nv) * 4.0 / nv
    mass = np.where(v == 0, 1, 2) * np.exp(-(v**2))
    for odd in (False, True):
        r = factor(v, mass, odd)
        stiffness = r.T @ r
        for degree in (1,) if odd else (0, 2):
            np.testing.assert_allclose(r @ (np.sqrt(mass) * v**degree), 0, atol=1e-14)
        if odd and nv % 2:
            np.testing.assert_array_equal(stiffness[0], 0)
        np.testing.assert_array_equal(np.triu(stiffness, 3), 0)
        rank = max(0, nv // 2 - 1 if odd else len(v) - 2)
        assert np.linalg.matrix_rank(r) == rank
        assert np.linalg.eigvalsh(stiffness)[-1] <= 1 + 1e-13


def test_staggered_solver_contract():
    from verification.coupling import kinetic_slab
    from verification.staggered import Nodal, quadrature

    g, p = kinetic_slab(6, 3, electromagnetic=False)
    op = Nodal(quadrature(g), p, closure=0, constrain_origin=True)
    state = op.project(tuple(np.ones(shape, complex) for shape in op.shapes))
    phi, apar, bpar = op.fields(state)
    assert phi.shape == op.weights[0].shape
    assert apar is None and bpar is None
    for actual, expected in zip(op.project(state), state, strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-13)
    with pytest.raises(ValueError, match="centre and face"):
        op.project(state[::-1])


@pytest.mark.parametrize("nv", [2, 8])
def test_compact_frozen_origin(nv):
    from gyaradax.core.params import GKParams
    from verification.sbp_slab import periodic_geometry
    from verification.staggered import Nodal, quadrature

    g = periodic_geometry(8, 3, 2, 0.6, 0.4, nv, 2, 4.0, 1.0)
    p = GKParams(
        backend="jax", mixed_precision=False, sbp_disp=0.0, disp_x=0.0, disp_y=0.0, disp_vp=0.0
    )
    op = Nodal(quadrature(g), p, closure=1.0, constrain_origin=False)
    state = tuple(np.ones(s, complex) for s in op.shapes)
    rates, work = op.closure(state)
    assert work < 1e-22
    state = tuple(x * np.cos(2 * np.pi * np.arange(x.shape[-3])[:, None, None] / 8) for x in state)
    rates, work = op.closure(state)
    for x in rates:
        np.testing.assert_array_equal(x[..., ~op.active], 0)
    if nv == 2:
        assert work == 0
        for x in rates:
            np.testing.assert_array_equal(x, 0)
    else:
        assert work > 0
        assert op.closure(tuple(x * ~op.active for x in state))[1] == 0


@pytest.mark.parametrize(
    "name,n,nv,spatial",
    [
        ("AB", 8, 10, 0.0),
        ("K7", 9, 10, 0.0),
        ("K1", 8, 9, 0.0),
        ("AB", 8, 9, 0.2),
        ("K1", 9, 10, 0.2),
    ],
)
def test_parallel_blocks(monkeypatch, name, n, nv, spatial):
    from verification.staggered.checks.parallel import dispersion, harmonics, probe, response

    slab = response.model(name)
    ref = response.Discrete(slab, nv, 2, 4.0)
    op = probe.operator(slab, {"ns": n, "nvpar": nv, "nmu": 2, "vpmax": 4.0}, 0.5, spatial=spatial)
    monkeypatch.setattr(dispersion, "continuum", lambda *_: (0, None))

    def measure(block, j):
        return harmonics.compare(
            ref, block, j, 0.5, dispersion.Window(), [1 + 0.5j], 0.01, spatial=spatial
        )

    blocks = dict(probe.blocks(op, ref))
    assert list(blocks) == list(range(n // 2 + 1))
    for j, block in blocks.items():
        row = measure(block, j)
        assert max(row["errors"].values()) < 1e-10
        assert row["checks"]["loss nonpositive"]
        if name == "AB":
            assert row["checks"]["conservative work"]
    assert row["loss"]["min_rate"] < 0
    assert not row["checks"]["screening velocity"]
    altered = replace(block, conservative=block.conservative + np.eye(len(ref.mass)), leakage=1.0)
    bad = measure(altered, j)
    assert not bad["checks"]["generator"]
    assert not bad["checks"]["leakage"]
    assert not bad["checks"]["forced"]
    assert not bad["checks"]["undamped count"]


@pytest.mark.parametrize(
    "nv,nu,alpha,tolerance", [(32, 0, 1.25, 0.03), (48, 0, 1.5, 0.01), (32, 0.01, 0.625, 0.01)]
)
def test_staggered_velocity_return(nv, nu, alpha, tolerance):
    from scipy.linalg import expm

    from verification import wave_run
    from verification.staggered.checks.adapter import Staggered
    from verification.staggered.checks.parallel import probe, response

    slab = response.model("AB", k=0.3, beta=0.1, me=0.04)
    grid = {"ns": 8, "nvpar": nv, "nmu": 4, "vpmax": 4.0}
    operator = Staggered(alpha)
    g, p = wave_run.inputs(operator, slab.point, grid)
    if nu:
        p = replace(
            p,
            collisions=True,
            coll_mass_conserve=True,
            coll_en_scatter=True,
            coll_friction=True,
            coll_freq=nu,
        )
    op = operator.solver(g, p)
    ref = response.Discrete(slab, nv, 4, 4.0)
    block = next(b for j, b in probe.blocks(op, ref) if j == 1)
    velocity = np.asarray(g["vpgr"])
    ring = np.sqrt(2 * np.asarray(g["mugr"]))
    for s, (m, _, t, *_) in enumerate(slab.point.species):
        # remove the charge and pressure components of the ring profile
        lift = ref.lift.reshape(*ref.shape, 3)[s, nv // 2]
        q = np.linalg.qr(lift[:, [0, 2]])[0]
        u = ring**4.5 * np.exp(-(ring**2) / 2)
        x = np.zeros(ref.shape)
        x[s] = np.exp(-(velocity[:, None] ** 2) / 2) * (u - q @ (q.T @ u))
        x = x.ravel() / np.linalg.norm(x)
        assert np.linalg.norm(ref.field @ x) < 1e-12
        speed = np.sqrt(t / m)
        period = 2 * np.pi / (speed * g["dvp"])
        step = expm(block.total * (period / 128))
        y = np.linalg.matrix_power(step, 112) @ x
        for _ in range(33):
            assert abs(x @ y) < 0.1
            y = step @ y
        echoes = []
        for matrix in (block.conservative, block.total):
            y = expm(matrix * (4 / speed)) @ x
            echoes.append(np.vdot(y, ref.metric @ y).real)
        assert abs(echoes[1] - echoes[0]) < tolerance
        if not nu:
            assert echoes[0] == pytest.approx(1.0, abs=1e-11)
            assert echoes[0] - echoes[1] > 0


def test_parallel_wrapped_zonal_transfer():
    from verification.staggered.checks.parallel.triads import triads

    result = triads(8, zonal=True, em=True)
    assert all(result["checks"].values())
    assert len(result["rows"]) == 4 * 9**2
    for row in result["rows"]:
        if row["parents"] == [4, 4] and row["parities"] == [1, 1]:
            assert row["wrapped"]
            assert row["sampled_error"] == pytest.approx(2)
            assert row["galerkin_error"] == pytest.approx(1)
            break
    else:
        pytest.fail("Missing odd-odd Nyquist product")


def test_parallel_transit_refinement():
    from verification.staggered.checks.parallel.driver import refinement
    from verification.staggered.checks.parallel.geometry import transit

    points = [
        transit({"ns": n, "nvpar": 4, "nmu": 2, "vpmax": 3.0}, 0.4, coupled=True) for n in (10, 18)
    ]
    assert all(all(row["checks"].values()) for row in points)
    coarse, fine = points
    coarse["ns"], fine["ns"] = 10, 18
    refinement(coarse, fine, ["error", "upper_error"])
    assert all(fine["checks"].values())


def test_parallel_transit_rejects_wrong_speed(monkeypatch, tmp_path):
    from verification.staggered.checks.parallel import driver
    from verification.staggered.cli import main

    def wrong_speed(*args, **kwargs):
        return {"error": 1.0, "upper_error": 0.0, "checks": {"work": True, "field": True}}

    monkeypatch.setattr(driver.geometry, "transit", wrong_speed)
    assert main(["parallel", "--out", str(tmp_path), "passive"]) == 1
    report = json.loads((tmp_path / "passive-12.json").read_text())
    assert not report["checks"]["transit rate"]


def test_parallel_unresolved_exit(monkeypatch, tmp_path):
    from verification.staggered.checks.parallel import driver
    from verification.staggered.cli import main

    def result(args, n, name):
        return {"error": np.nan if n == 8 else 1 / n, "checks": {"field": True}}, ["error"]

    monkeypatch.setattr(driver, "run", result)
    assert (
        main(
            ["parallel", "--out", str(tmp_path), "--ns", "8", "--ns", "9", "--ns", "10", "passive"]
        )
        == 1
    )
    reports = [json.loads((tmp_path / f"passive-{n}.json").read_text()) for n in (8, 9, 10)]
    assert [r["status"] for r in reports] == ["fail", "pass", "fail"]
    assert "reason" in reports[0]
    assert reports[2]["from_ns"] == 8
    assert not reports[2]["checks"]["refinement resolved"]


def test_cb7_staggered_residual():
    from verification import wave_run, wave_theory
    from verification.checkerboard_theory import charge_response, kinetic_roots
    from verification.staggered.checks.adapter import Staggered, unpack

    me = 0.000272
    point = wave_theory.model("K7", k=0.25)
    point = replace(point, adiabatic=0.0, species=(*point.species, (me, -1, 1, 1, 0, 0)))
    kpar = 0.1 * np.sqrt(me) * 18
    grid = {"ns": 36, "nvpar": 6, "nmu": 8, "vpmax": 4.0}
    operator = Staggered()
    g, p = wave_run.inputs(operator, point, grid, ffun=kpar / (36 * np.pi))
    op = operator.solver(g, p)
    v, u, lift, b, polar = charge_response(point.k, me, 6, 8, 4.0, operator.mu_factors(8))
    roots, velocity = kinetic_roots(point, kpar, v, u, b, polar)
    omega = roots[0]
    velocity *= lift
    profile = (-1.0 + 0j) ** np.arange(36)
    x = operator.lift(velocity, profile)[..., None] * profile
    value, residuals = op.mode_estimate(unpack(x[..., None, None]), 0)
    assert complex(value) == pytest.approx(-1j * omega)
    assert max(map(float, residuals.values())) < 1e-10


def test_staggered_axis_quadrature():
    from verification import wave_run, wave_theory
    from verification.operators import Collocated
    from verification.staggered import Nodal, quadrature
    from verification.staggered.checks.parallel.response import axis_factors

    point = wave_theory.model("C2", nu=0.1)
    grid = {"ns": 8, "nvpar": 8, "nmu": 16, "vpmax": 4.0}
    raw, p = wave_run.inputs(Collocated(), point, grid)
    p = replace(p, coll_mass_conserve=True, coll_mom_conservation=True, coll_ene_conservation=True)
    g = quadrature(raw)
    np.testing.assert_allclose(g["intmu"] / raw["intmu"], axis_factors(16), rtol=1e-14)
    y = 2 * np.asarray(g["mugr"])
    for power, exact in enumerate((1, 1, 2)):
        assert g["intmu"] @ (y**power * np.exp(-y)) == pytest.approx(np.pi * exact, rel=2e-4)
    with pytest.raises(ValueError, match="corrected"):
        Nodal(raw, p, closure=0.0, constrain_origin=False)

    op = Nodal(g, p, closure=0.0, constrain_origin=False)
    rng = np.random.default_rng(5)
    state = op.project([rng.normal(size=s) * t.fm for s, t in zip(op.shapes, op.grids)])
    weight = np.outer(op.g["intvp"], g["intmu"])
    v = np.asarray(op.g["vpgr"])[:, None]
    even, odd = (np.asarray(c)[..., 0, 0] for c in op.parts(state)[0]["collisions"])
    for rate, moment in ((even, 1.0), (even, v**2 + y), (odd, v)):
        terms = (weight * moment)[..., None] * rate
        assert abs(terms.sum(axis=(-3, -2))).max() < 1e-12 * abs(terms).sum()


def test_parallel_resolves_electron_scale_and_small_channels():
    from verification.staggered.checks.parallel import dispersion, response

    slab = response.model("K6")
    box = dispersion.Window.for_slab(slab)
    count, root = dispersion.continuum(slab, 1, box)
    assert count == 1 and root.real < -6 and root.imag > 1
    assert dispersion.coverage(np.array([root]), 1, box)[0] == 1
    narrow = dispersion.Window()
    count, excluded = dispersion.coverage(np.array([root]), 1, narrow)
    assert count == 0
    np.testing.assert_array_equal(excluded, [root])
    mixture = response.model("K3")
    assert dispersion.continuum(mixture, 1, dispersion.Window.for_slab(mixture)) == (0, None)
    field = np.array([[0.1, 8.0], [1.0e-3, 1.0]])
    changed = field.copy()
    changed[1, 0] *= 1.25
    assert dispersion.channel_error(changed, field, 1.0) == pytest.approx(0.25)
    assert dispersion.channel_error(np.array([0.0036]), np.array([0.003]), 1.0) == pytest.approx(
        0.2
    )
    assert dispersion.channel_error(np.array([1.0e-15]), np.zeros(1), 1.0) < 1.0e-6


def test_parallel_driven_survey():
    from verification.staggered.checks.parallel import dispersion, harmonics, response

    slab = response.model("K4", drive=2.9)
    result = harmonics.survey(
        slab,
        {"ns": 8, "nvpar": 12, "nmu": 4, "vpmax": 4.0},
        0.0,
        dispersion.Window.for_slab(slab),
        [1 + 0.5j],
        0.01,
        1.0e-6,
    )
    rows = result["rows"]
    assert [r["continuum_count"] for r in rows] == [0, 1, 1, 0, 0]
    assert all(r["checks"]["undamped count"] for r in rows)
    first = rows[1]
    assert first["undamped_root_error"].real > 0
    assert not first["checks"]["undamped frequency"]
    assert "undamped polarization" not in first["checks"]
    onset = first["undamped_boundary"]["onset_ratio"]
    assert onset > 1.01
    for row in rows[1:]:
        assert row["undamped_boundary"]["onset_ratio"] == pytest.approx(onset)
        assert not row["checks"]["undamped onset"]
        assert row["drive_ratio"] == pytest.approx(2.9 / row["harmonic"])


def test_parallel_driven_polarization():
    from verification.staggered.checks.parallel import dispersion, harmonics, probe, response

    slab = response.model("AB-ITG")
    ref = response.Discrete(slab, 10, 3, 4.0)
    op = probe.operator(slab, {"ns": 8, "nvpar": 10, "nmu": 3, "vpmax": 4.0}, 1.0)
    block = next(b for j, b in probe.blocks(op, ref) if j == 1)
    row = harmonics.compare(
        ref,
        block,
        1,
        1.0,
        dispersion.Window.for_slab(slab),
        [1 + 0.5j],
        0.01,
    )
    assert row["checks"]["undamped count"]
    assert row["continuum_count"] == 1
    assert max(row["undamped_polarization_errors"].values()) > 0.01
    vector = np.linalg.svd(slab.dielectric(1, row["continuum_root"]))[2][-1].conj()
    measured = vector * (1 - 3j)
    assert max(dispersion.polarization_errors(ref, measured, vector).values()) < 1e-12
    for i, field in enumerate(slab.fields):
        changed = measured.copy()
        changed[i] = 0
        anchor = np.argmax(abs(np.diag(dispersion.vacuum_matrix(ref))) * abs(vector) ** 2)
        if i == anchor:
            with pytest.raises(ValueError, match="anchor"):
                dispersion.polarization_errors(ref, changed, vector)
        else:
            assert dispersion.polarization_errors(ref, changed, vector)[field] == pytest.approx(1)
    assert not row["checks"]["undamped polarization"]


def test_parallel_refinement_rejects_plateau():
    from verification.staggered.checks.parallel.driver import refinement

    previous = {"ns": 8, "error": 0.5}
    fine = {"ns": 16, "error": 0.49, "checks": {}}
    refinement(previous, fine, ["error"])
    assert not fine["checks"]["refine error"]
    assert fine["observed_order"]["error"] < 1


def test_parallel_resolved_kinetic_screening():
    from verification.staggered.checks.parallel import dispersion, probe, response

    slab = response.model("K1")
    ref = response.Discrete(slab, 24, 16, 4.0)
    op = probe.operator(slab, {"ns": 8, "nvpar": 24, "nmu": 16, "vpmax": 4.0}, 0.0)
    block = next(b for j, b in probe.blocks(op, ref) if j == 1)
    result = dispersion.frequency_response(ref, block, 1, 1 + 0.5j)
    for k in ("velocity_error", "total_error", "charge_velocity_error", "charge_total_error"):
        assert result[k] < 0.01


def test_staggered_landau_build_failure(monkeypatch, tmp_path):
    import subprocess

    from verification.staggered.checks import driver
    from verification.staggered.cli import main
    from verification.staggered.operators import landau

    def missing(*args, **kwargs):
        raise FileNotFoundError("missing g++")

    def build(*args):
        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "run", missing)
            landau._moments.__wrapped__()

    def passing(*args):
        return {"meta": {}, "rows": [{"observable": "field", "reference": 0.0, "measured": 0.0}]}

    for name, run in (("identities", build), ("waves", passing)):
        monkeypatch.setitem(driver.CASES, name, replace(driver.CASES[name], run=run))
    assert main(["nodal", "identities", "waves", "--ns", "16", "--out", str(tmp_path)]) == 1
    reports = [json.loads((tmp_path / f"{x}.json").read_text()) for x in ("identities", "waves")]
    broken, good = (r["results"][0]["series"][0] for r in reports)
    assert broken["status"] == "unresolved"
    assert "missing g++" in broken["points"][0]["unresolved"]
    assert good["status"] == "identities hold"


@pytest.mark.parametrize("grid", [(16, 8, 4.0), (24, 12, 4.0)])
def test_staggered_landau_exchange(grid):
    from verification import landau, landau_reference
    from verification.staggered.operators.landau import Pairs

    me = 0.04
    p = replace(landau.params(me), coll_mass_conserve=True)
    z, r, w = landau.velocity(grid)
    energy = (z**2 + r**2).ravel()
    thermal = np.r_[energy - 1.5, 1.5 - energy]
    matrix = Pairs(p, 32).matrix(z[:, 0], r[0], w, 0.0)
    assert thermal @ matrix @ thermal / 3 == pytest.approx(landau_reference.rates(me)[1], rel=0.01)

    # a unit fractional density perturbation samples the Maxwellian exchange at fixed Coulomb log
    te = 1.5
    temps = np.array([1.0, te])
    p = replace(p, tmp=temps, vthrat=np.sqrt(temps / [1, me]))
    matrix = Pairs(p, 32).matrix(z[:, 0], r[0], w, 0.0)
    scale = np.sqrt(2) * (14.8 - 0.5 * np.log(0.1) + np.log(te)) / (17.3 - 0.5 * np.log(0.2))
    loss = 2 * np.sqrt(2 / np.pi) * scale * (1 - te) / (me * (1 + te / me) ** 1.5)
    for density in np.eye(2):
        rate = matrix @ np.repeat(density, len(energy))
        exchange = temps * (rate.reshape(2, -1) @ energy)
        np.testing.assert_allclose(exchange, [loss, -loss], rtol=0.01)
        assert abs(exchange.sum()) < 1e-10


def test_staggered_landau_gyrophases():
    from verification.staggered.operators.landau import ring_tensor

    def ring(v, r):
        return SimpleNamespace(v=np.array([v]), r=np.array([r]), thermal=1.0)

    def gradients(ring, q, angle):
        radial = np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
        velocity = ring.r * radial + ring.v * np.array([0, 0, 1])
        axial = np.broadcast_to([0, 0, 1], radial.shape)
        phase = np.broadcast_to([1j * q, 0, 0], radial.shape)
        gradient = np.stack((axial, radial, phase), axis=1)
        return velocity, gradient * np.exp(1j * q * velocity[:, 0])[:, None, None]

    a, b = ring(-0.4, 0.8), ring(0.7, 1.3)
    qa, qb = 0.75, -0.3
    angles = 2 * np.pi * np.arange(64) / 64
    va, ga = gradients(a, qa, angles)
    vb, gb = gradients(b, qb, angles)
    relative = va[:, None] - vb[None, :]
    speed = np.linalg.norm(relative, axis=-1)
    unit = relative / speed[..., None]
    kernel = (np.eye(3) - unit[..., :, None] * unit[..., None, :]) / speed[..., None, None]

    def average(left, right):
        return (left.conj() @ kernel @ right.swapaxes(-1, -2)).mean(axis=(0, 1)).real

    left, right = ga[:, None], gb[None, :]
    aa, bb, ab = average(left, left), average(right, right), average(left, right)
    ix = ([0, 0, 1, 2], [0, 1, 1, 2])
    expected = np.r_[aa[ix], bb[ix], ab.ravel()]
    actual = ring_tensor(a, b, slice(None), qa, qb, 32)[0, 0]
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)


def test_staggered_landau_work(monkeypatch):
    from verification.staggered.checks import identities as audit

    reference = audit.Nodal

    def corrupt_one_table(g, p, **kwargs):
        op = reference(g, p, **kwargs)
        if p.adiabatic_electrons:
            table = op.tables[0]
            table.blocks = table.blocks.at[-1].multiply(-1)
        return op

    monkeypatch.setattr(audit, "Nodal", corrupt_one_table)
    rows = audit.identities(None, 8, 0.04, 0.4, True, 0.0)
    failed = {row["observable"]: row["measured"] for row in rows if row["measured"] > 1e-10}
    assert failed == {"collision_table_gain": pytest.approx(1)}


@pytest.mark.parametrize("ns", [8, 9, 17])
def test_staggered_open_moments(ns):
    from verification.staggered.core.chain import Chain, dense
    from verification.staggered.core.interpolation import centre_to_face

    a = Chain(ns, 1, False)
    result = a.check()
    assert result["rank"] == ns + 1 and result["divergence_rank"] == ns
    assert max(result["balance"], result["moments"]) < 1e-12
    for nodes, mass in ((a.x, a.wc), (a.y, a.wf)):
        assert np.all(mass > 0)
        for k in range(4):
            assert mass @ (nodes / ns) ** k == pytest.approx(ns / (k + 1), rel=1e-13)
    matrix = dense(centre_to_face(a), len(a.x))
    for k in (0, 1):
        np.testing.assert_allclose(matrix @ a.x**k, a.y**k, atol=1e-13, rtol=0)
        weak = matrix.T @ (a.wf * a.y**k)
        np.testing.assert_allclose(weak, a.wc * a.x**k, atol=1e-13, rtol=0)


@pytest.mark.parametrize("ns,blocks", [(8, 1), (9, 2), (19, 39)])
def test_staggered_open_sampling(ns, blocks):
    from verification.staggered.core.chain import Chain
    from verification.staggered.initialization import Sampling

    grid = Chain(ns, blocks, False)
    sample = Sampling(SimpleNamespace(grid=grid))
    x, y = grid.x[1:-1] / grid.n, grid.y / grid.n
    for k in range(4):
        np.testing.assert_allclose(sample.lift(x**k), y**k, atol=2e-15, rtol=2e-15)
        np.testing.assert_allclose(sample.observe(y**k), x**k, atol=2e-15, rtol=2e-15)
    matrix = np.asarray(sample.lift(np.eye(grid.n))).T
    assert np.linalg.norm(matrix, np.inf) <= 6
    assert np.linalg.norm(matrix, 1) <= 15 / 4
    alternating = (-1j) * (-1.0) ** np.arange(grid.n)
    faces = np.asarray(sample.lift(alternating))
    np.testing.assert_array_equal(faces[2:-2], 0)
    np.testing.assert_array_equal(abs(faces[[0, 1, -2, -1]]), [6, 1, 1, 6])


@pytest.mark.parametrize("case,direction", [("P3", 1), ("P4", -1)])
def test_staggered_packet_launch(case, direction):
    from verification import orbit_run
    from verification.staggered import initialize
    from verification.staggered.checks.adapter import Staggered
    from verification.staggered.core.velocity import split

    m = orbit_run.configuration(case, ns=9, direction=direction)
    operator = Staggered()
    m.update(operator.labels(m["ns"], m["nmu"]))
    g, p, ix = orbit_run.setup(m, operator)
    op = operator.solver(g, p)
    shape = (len(p.mas), 2, m["nmu"], m["ns"], *op.active.shape)
    cells = orbit_run.packet_initial(m, shape, np.arange(m["ns"]) + 0.5)
    faces = orbit_run.packet_initial(m, shape, np.arange(m["ns"] + 1))
    even, odd = initialize(op, cells, faces=faces)
    np.testing.assert_array_equal(even[..., op.cells, :, :], split(cells)[0])
    np.testing.assert_array_equal(odd, split(faces)[1])
    np.testing.assert_array_equal(
        even[..., (0, -1), :, :], split(faces)[0][..., (0, -1), :, :] * op.present[[0, -1]]
    )
    direct = initialize(op, cells)[1]
    samples = np.asarray(split(cells)[1])[..., -1][..., ix]
    values = np.asarray(direct)[..., -1][..., ix]
    for i in range(len(ix) - 1):
        left, right = samples[..., ::direction, i], samples[..., ::direction, i + 1]
        join = (-left[..., -2] + 9 * (left[..., -1] + right[..., 0]) - right[..., 1]) / 16
        np.testing.assert_allclose(values[..., ::direction, i][..., -1], join, atol=1e-15)
        np.testing.assert_allclose(values[..., ::direction, i + 1][..., 0], join, atol=1e-15)
    assert not np.allclose(direct, odd)


@pytest.mark.parametrize("ns", [32, 45])
def test_staggered_open_characteristics(ns):
    """Measure return through the launch end independently of face-to-centre sampling."""
    from scipy.integrate import simpson
    from scipy.linalg import expm

    from verification.orbit_theory import packet
    from verification.staggered.core.chain import Chain, dense

    a = Chain(ns, 2, False)
    n = a.n
    q = dense(a.q, len(a.x))
    t, f = (np.eye(len(x))[[0, -1]] for x in (a.x, a.y))
    cross = q.T + t.T @ np.diag([0.5, -0.5]) @ f
    mass = np.r_[a.wc, a.wf]
    weak = np.block([[-t.T @ t / 2, cross], [-cross.T, -f.T @ f / 2]])
    generator = weak / np.sqrt(mass[:, None] * mass)
    assert np.linalg.norm(expm(2 * n * generator), 2) ** 2 < 0.01
    step = expm(generator / 4)
    for direction, side in ((1, 0), (-1, -1)):
        z = direction * (np.r_[a.x, a.y] / ns - 1) + 0.5
        u = packet(z) * np.exp(1j * (0.65 * np.pi * ns - 8) * z) * np.sqrt(mass)
        u[len(a.x) :] *= direction
        state = expm(n * generator) @ (u / np.linalg.norm(u))
        flux = []
        for _ in range(8 * n + 1):
            e, o = np.split(state / np.sqrt(mass), [len(a.x)])
            left, right = a.traces(e, o)
            flux.append(sum(abs(x) ** 2 for x in (left, right)[side]))
            state = step @ state
        assert simpson(flux, dx=0.25) < 0.005


def test_staggered_linked_slab_and_transfer(tmp_path):
    from verification.staggered.cli import main

    args = ["nodal", "waves", "packets", "transfer", "--ns", "10", "--out", str(tmp_path)]
    assert main(args) == 0


@pytest.mark.parametrize("name,ns", [("P2", 16), ("CB8", 10), ("CB9", 10)])
def test_staggered_shared_cases(name, ns):
    from verification import report
    from verification.staggered.checks.adapter import Staggered
    from verification.suite import CASES

    result = report.report(CASES[name], Staggered(), axes=("ns",), values=[ns])
    assert report.passed(result), report.render(result)
    assert result["series"][0]["status"] == "identities hold"


@pytest.mark.parametrize("ns,nx,ny,em", [(8, 3, 2, True), (11, 5, 3, False)])
def test_staggered_mixed_bracket(monkeypatch, ns, nx, ny, em):
    import jax
    import jax.numpy as jnp

    from gyaradax.backends.jax import spectral
    from gyaradax.core.params import GKParams
    from gyaradax.geometry import compute_geometry
    from verification.coupling import kinetic_params
    from verification.staggered import Nodal, quadrature

    g = compute_geometry(1.0, 0.4, 0.1, ns, nx, ny, 8, 3, krhomax=0.3, ikxspace=1)
    g = quadrature(g)
    p = (
        kinetic_params(True)
        if em
        else GKParams(
            backend="jax", non_linear=True, sbp_disp=0.0, disp_x=0.0, disp_y=0.0, disp_vp=0.0
        )
    )

    def build(mixed):
        return Nodal(g, replace(p, mixed_precision=mixed), closure=0.0, constrain_origin=True)

    ref = build(False)
    rng = np.random.default_rng(42)
    state = ref.project(
        tuple(
            (rng.normal(size=s) + 1j * rng.normal(size=s)) * grid.fm
            for s, grid in zip(ref.shapes, ref.grids, strict=True)
        )
    )
    field = ref.lift(state)[1]
    expected = jax.jit(ref.bracket)(state, field)
    if em:
        e, o = state
        transpose = jax.linear_transpose(ref.bracket.faces, e)(o)[0]
        np.testing.assert_allclose(ref.bracket.centres(o), transpose, rtol=1e-13, atol=1e-14)
        monkeypatch.setattr(spectral, "_NL_CHUNK_BYTES", 1)
    op = build(True)
    assert op.bracket.blocks == (4 if em else 1)
    for product, x in zip(op.bracket.products, state, strict=True):
        assert jax.eval_shape(product.gradients, x).dtype == jnp.complex64
    actual = jax.jit(op.bracket)(state, field)
    for x, y in zip(actual, expected, strict=True):
        assert x.dtype == jnp.complex128
        assert np.linalg.norm(x - y) < 1e-6 * np.linalg.norm(y)


def test_staggered_gx_linked_rates():
    from gyaradax.geometry import compute_geometry
    from verification.coupling import kinetic_params
    from verification.staggered import GXHyperviscosity, Nodal, quadrature

    for kwargs in (
        {"rmaj": 0},
        {"rmaj": np.inf},
        {"rmaj": 3, "strength": -1},
        {"rmaj": 3, "strength": np.nan},
        {"rmaj": 3, "ky_scale": 0},
    ):
        with pytest.raises(ValueError):
            GXHyperviscosity(**kwargs)

    shear = 0.4
    g = compute_geometry(1.3, shear, 0.17, 8, 5, 3, 8, 3, krhomax=0.3, ikxspace=1)
    op = Nodal(
        quadrature(g),
        kinetic_params(True),
        closure=0,
        constrain_origin=True,
        perpendicular=GXHyperviscosity(rmaj=3),
    )
    rng = np.random.default_rng(42)
    state = op.project(
        tuple(rng.normal(size=s) * t.fm for s, t in zip(op.shapes, op.grids, strict=True))
    )
    terms, powers = op.parts(state)
    # gx twist and shift gives delta kx / delta ky = 2 pi |shear| for jtwist = 1
    k2 = (2 * np.pi * shear * np.arange(-2, 3)[:, None]) ** 2 + np.arange(3) ** 2
    rate = (0.05 * 3 / np.sqrt(2)) * (k2 / k2.max()) ** 2
    face = np.broadcast_to(rate, (9, 5, 3)).copy()
    for left, right, y in op.links:
        face[-1, left, y] = face[0, right, y] = (rate[left, y] + rate[right, y]) / 2
    assert np.any(face[0] != rate)
    expected = (-rate * state[0], -face * state[1])
    assert powers["perpendicular"] > 0
    for actual, target in zip(terms["perpendicular"], expected, strict=True):
        np.testing.assert_allclose(actual, target, rtol=1e-13)
    full, physical = op.rhs(state), op.rhs(state, dissipative=False)
    for a, b, target in zip(full, physical, expected, strict=True):
        np.testing.assert_allclose(a - b, target, rtol=1e-10, atol=1e-13)


def test_staggered_gx_periodic_decay():
    from verification.coupling import kinetic_params
    from verification.sbp_slab import periodic_geometry
    from verification.staggered import GXHyperviscosity, Nodal, quadrature

    g = quadrature(periodic_geometry(8, 5, 3, 0.6, 0.4, 8, 3, 4.0, 1.0))
    model = GXHyperviscosity(rmaj=2, strength=0.1, ky_scale=1)
    op = Nodal(g, kinetic_params(True), closure=0, constrain_origin=True, perpendicular=model)
    # a single zonal harmonic constant along the line has no physical evolution
    state = op.project(
        tuple(t.fm * (abs(g["kxrh"][:, None]) == 0.3) * (g["krho"] == 0) for t in op.grids)
    )
    rate = 0.1 * np.sqrt(2) * (0.3**2 / (0.6**2 + float(g["krho"][-1]) ** 2)) ** 2
    dt = 0.001
    final, _ = op.advance(state, dt, 2)
    for x, y in zip(state, final, strict=True):
        assert np.linalg.norm(x) > 0
        np.testing.assert_allclose(y, np.exp(-2 * dt * rate) * x, rtol=1e-12, atol=1e-15)


def test_staggered_rotating_identities():
    from verification.staggered.checks.identities import identities

    rows = list(identities(None, 10, 0.04, 0.4, False, 0.1))
    assert rows and all(row["measured"] < 1e-10 for row in rows), rows


def test_staggered_linear_dense():
    """Recover the fastest discrete mode from RK4 products and compare with dense diagonalization."""
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree

    from verification.staggered import linear
    from verification.staggered.checks import spectra

    cfg, comparison = linear.configuration("cbc_ad", (8, 1, 4, 2), None)
    assert set(comparison) == {"GENE", "GX", "CGYRO", "GKW"}
    op, order = linear.build(cfg, 0.0, 0.0)
    x, unpack = ravel_pytree(tuple(jnp.zeros(s, dtype=jnp.complex128) for s in op.shapes))

    def column(v):
        return ravel_pytree(op.rhs(unpack(v)))[0]

    matrix = jax.jit(jax.vmap(column))(jnp.eye(x.size, dtype=x.dtype)).T
    exact = np.linalg.eigvals(matrix)
    args = SimpleNamespace(dt=0.01, steps=200, modes=2, seed=3, cycles=2, ncv=54, tol=1e-6)
    modes, _ = spectra.solve(op, order, args)
    for (row, fields), target in zip(modes, sorted(exact, key=lambda z: -z.real)[:2], strict=True):
        assert row["resolved"], row
        assert complex(row["gamma"], row["phase_rate"]) == pytest.approx(target, abs=1e-7)
        assert row["balance_error"] < 1e-10
        assert fields["phi"].shape == (8,)
        assert sum(row["phi_spectrum"]) == pytest.approx(1.0)
        assert sum(row["velocity_spectrum"][0]) == pytest.approx(1.0)


def test_staggered_linear_spectra():
    from verification.staggered.linear import spectrum

    for n in (9, 10):
        x = np.cos(2 * np.pi * (n // 2) * np.arange(n) / n)
        power = spectrum(x, 0)
        assert len(power) == n // 2 + 1
        assert power[-1] == pytest.approx(n * np.vdot(x, x).real)


@pytest.mark.parametrize("name", ["mtm", "hybrid"])
def test_staggered_linear_step(name):
    from gyaradax.core.params import gkparams_from_config
    from verification.staggered.linear import configuration

    cfg, comparison = configuration(name, (10, 3, 8, 4), None)
    p = gkparams_from_config(cfg)
    assert comparison["ky_rhos"] == pytest.approx(0.19)
    assert not (p.coll_mom_conservation or p.coll_ene_conservation)
    assert p.collisions and p.nlapar and p.nlbpar == (name == "hybrid")
    assert len(p.mas) == 3 and not p.non_linear
    assert not any((p.sbp_disp, p.disp_x, p.disp_y, p.disp_vp))


def test_staggered_step_windows(tmp_path):
    from verification.staggered.cli import main

    out = tmp_path / "mtm"
    args = [
        "run",
        "mtm",
        "--out",
        str(out),
        "--grid",
        "8",
        "3",
        "6",
        "3",
        "--dt",
        "5e-5",
        "--steps",
        "2",
        "--windows",
        "2",
        "--workers",
        "2",
    ]
    assert main([*args, "--dry-run"]) == 0
    assert not out.exists()
    assert main(args) == 1
    report = json.loads((out / "report.json").read_text())
    assert report["collisions"] == "Landau"
    assert report["comparison"]["ky_rhos"] == pytest.approx(0.19)
    result = report["result"]
    assert not result["converged"] and result["stop"] == "window limit"
    assert result["step"] == 4 and result["t"] == pytest.approx(4 * 5e-5 * np.sqrt(2))
    assert 0 < result["edge_fraction"] < 1
    with np.load(out / "checkpoint.npz") as data:
        assert data["step"] == result["step"]
        assert data["phi"].shape == (24,) and data["apar"].shape == (25,)
        assert np.isfinite(data["even"]).all() and np.isfinite(data["odd"]).all()
        np.testing.assert_array_equal(data["odd"][..., -1, :-1, 0], data["odd"][..., 0, 1:, 0])
    with pytest.raises(SystemExit, match="2"):
        main(args)


@pytest.mark.parametrize("case", ["P2", "P3", "P4"])
def test_staggered_observed_launch(case):
    from verification import orbit_theory as ot
    from verification import theory
    from verification.orbit_run import configuration
    from verification.staggered.checks.adapter import Staggered
    from verification.staggered.core.interpolation import interpolate

    m = configuration(case, ns=16, direction=-1)
    operator = Staggered()
    m.update(operator.labels(m["ns"], m["nmu"]))
    t = np.linspace(0, ot.duration(m), 33)
    m.update(samples=32, dt=t[1], substeps=1)
    ref = ot.exact(m, t)
    n = ref.shape[-1]
    faces = np.arange(n + 1)
    observed = interpolate(faces, faces[:-1] + 0.5) @ ot.packet(faces / m["ns"] - 0.5)
    d = {"meta": m, "t": t}
    if case == "P4":
        _, g, phi, apar = ot.mode(m)
        y = g.reshape(-1, 1) * ref[:, None]
        odd = (g - g[:, ::-1]).reshape(-1, 1) / 2
        y[0] += odd * (observed - ref[0])
        d.update(phi=phi * ref, apar=apar * ref)
    else:
        y = ref.copy()
        y[0] = (ref[0] + observed) / 2
        d["leakage"] = np.zeros((len(t), 3))
    d.update(y=y, first_sample=operator.first_sample(m, ref[0]))
    errors = {row["observable"]: row["absolute_error"] for row in theory.score(case, d)}
    assert errors["max_relative_l2"] > 0
    y[0, ..., 0] += 1e-5
    with pytest.raises(ValueError, match="initial distribution"):
        list(theory.score(case, d))
