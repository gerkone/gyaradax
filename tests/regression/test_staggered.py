"""Identities and analytic cases of the staggered prototype."""

import json
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree
from scipy.integrate import simpson
from scipy.linalg import expm
from scipy.special import i0e, j0

from gyaradax.backends.jax import spectral
from gyaradax.core.params import GKParams, gkparams_from_config
from gyaradax.geometry import compute_geometry
from gyaradax.solver.filtered_probe import ray_radius
from verification import landau, landau_reference, orbit_run, report, theory, wave_run, wave_theory
from verification import orbit_theory as ot
from verification.__main__ import main
from verification.checkerboard_theory import charge_response, kinetic_roots
from verification.common import winding
from verification.coupling import kinetic_params, kinetic_slab
from verification.operators import Collocated
from verification.sbp_slab import periodic_geometry
from verification.staggered import (
    GXHyperviscosity,
    Nodal,
    cli,
    initialize,
    linear,
    quadrature,
    run,
    timestep,
)
from verification.staggered.checks import identities as audit
from verification.staggered.checks import linked, packets, spectra
from verification.staggered.checks.adapter import Staggered, unpack
from verification.staggered.checks.cases import CASES
from verification.staggered.checks.parallel import dispersion, harmonics, probe, response, triads
from verification.staggered.core.chain import Chain, Line, dense
from verification.staggered.core.interpolation import interpolate
from verification.staggered.core.mesh import Mesh
from verification.staggered.core.velocity import split
from verification.staggered.initialization import Sampling
from verification.staggered.operators import landau as staggered_landau
from verification.staggered.operators.closure import factor
from verification.staggered.operators.transport import mirror_map
from verification.suite import IDENTITY

pytestmark = pytest.mark.verification


def _case(name, *sizes, fixed=None, physics=None):
    """Check identities through the verification registry and return the refinement rows."""
    result = report.report(
        CASES[name], Staggered(), axes=("ns",), values=sizes, fixed=fixed, physics=physics
    )
    (series,) = result["series"]
    assert series["status"] == "identities hold", report.render(result)
    return {row["observable"]: row for row in series["observables"]}


@pytest.mark.parametrize(
    "name,ns", [("waves", 10), ("packets", 10), ("P2", 16), ("CB8", 10), ("CB9", 10)]
)
def test_staggered_slab_cases(name, ns):
    _case(name, ns)


def test_staggered_rotating_identities():
    rows = _case("identities", 10, physics={"me": 0.04, "vcor": 0.1})
    for name in ("pressure_balance", "mirror_moments"):
        assert rows[name]["kind"] == IDENTITY


def test_staggered_mixed_endpoint():
    sizes = (16, 32)
    row = _case("transfer", *sizes)["electrostatic_mixed_endpoint"]
    assert row["converging"], row
    # the four-plane mean of the sine profile is bounded by the mean of its arguments
    assert np.all(np.array(row["error"]) <= 9 / (8 * np.array(sizes))), row


def test_parallel_transit_refinement():
    rows = _case("transit", 10, 18, fixed={"nvpar": 4, "nmu": 2, "vpmax": 3.0})
    assert min(rows[k]["order"][0] for k in ("rate", "upper_band_rate")) > 3


# fields and origin constraints


def test_staggered_solver_contract():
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


@pytest.mark.parametrize("model", ["adiabatic", "ES"])
@pytest.mark.parametrize("ns,nv", [(8, 6), (11, 7)])
def test_staggered_electrostatic_quadrature(model, ns, nv):
    """Check Maxwellian equilibrium and electrostatic work with paired unequal weights."""
    g = linked.geometry(ns, nv, 3, "circ", 0.4)
    g["intvp"] = g["intvp"].at[jnp.array([0, -1])].multiply(0.75)
    p = linked.parameters(model, 0.04, 0.0, collisions=False)
    if p.adiabatic_electrons:
        p = replace(p, de_e=0.8, tmp_e=1.5)
    op = Nodal(g, replace(p, beta=0.0), closure=0, constrain_origin=True)
    x = linked.sample(op, np.random.default_rng(42))
    y = linked.sample(op, np.random.default_rng(43))
    phi, apar, bpar = op.fields(x)
    assert apar is None and bpar is None
    assert np.linalg.norm(phi[op.cells, 0, 0]) > 0
    if p.adiabatic_electrons:
        bn = np.asarray(g["bn"])
        w = 1 / (bn * abs(np.asarray(g["ffun"])))
        w /= w.sum()
        k = abs(g["kxrh"][0]) * np.sqrt(g["little_g"][:, 2])
        polar = 1 - i0e(0.5 * (k / bn) ** 2)
        ring = j0(k * np.sqrt(2 * g["mugr"][:, None] / bn))
        e = np.asarray(x[0][..., op.cells, 0, 0])
        signed = np.concatenate((e[::-1][: nv // 2], e))
        q = bn * np.einsum("v,m,ms,vms->s", g["intvp"], g["intmu"], ring, signed)
        potential = np.asarray(phi[op.cells, 0, 0])
        response = polar * potential + p.de_e / p.tmp_e * (potential - w @ potential)
        np.testing.assert_allclose(response, q, rtol=2e-12, atol=2e-14)
    dual = op.dual(x)
    np.testing.assert_allclose(linked.inner(dual, y), linked.inner(x, op.dual(y)), rtol=1e-12)

    for line in op.chains:
        if line.grid.closed:
            assert line.mirror
            e = jnp.ones_like(line.gather(x[0], 0))
            o = line.gather(x[1], 1)
            even, odd = line.interior(e, o)
            assert np.max(abs(odd)) < 1e-12 * np.max(abs(line.current))
            flux = line.grid.qt((line.current * o).sum(axis=0))
            np.testing.assert_allclose(even.sum(axis=0), flux, atol=1e-12 * np.max(abs(even)))

    rate = op.rhs(x)
    loss = op.stage(x).powers["stream"]
    np.testing.assert_allclose(linked.inner(dual, rate).real, -loss, rtol=1e-11)


@pytest.mark.parametrize("endpoint", [1.0, 0.75])
def test_mirror_return_refinement(endpoint):
    """Compare the mass adjoint on an odd sine with its analytic return in velocity."""
    errors = []
    for nv in (32, 64, 128):
        dv = 8 / nv
        v = (np.arange(nv // 2) + 0.5) * dv
        w = np.full(nv, dv)
        w[[0, -1]] *= endpoint
        root = np.sqrt(2 * w[nv // 2 :])
        d = mirror_map({"dvp": dv, "intvp": w}, np.full(nv // 2, 2))
        k = np.pi / 4
        odd = np.sin(k * v)
        expected = -k * np.cos(k * v) + v * odd
        actual = (d.T @ (root * odd)) / root
        errors.append(np.linalg.norm(root * (actual - expected)))
    order = np.log2(np.asarray(errors[:-1]) / errors[1:])
    if endpoint == 1:
        assert np.all(order > 1.9) and errors[-1] < 1e-6
    else:
        assert np.all(order > 0.4) and errors[-1] < 0.1


def test_mirror_oscillatory_weights():
    g = linked.geometry(8, 12, 3, "circ", 0.4)
    oscillation = np.cos((np.arange(12) + 0.5) * np.pi / 2)
    g["intvp"] *= 1 + 0.5 * np.round(oscillation, 12)
    p = linked.parameters("adiabatic", 0.04, 0.0, collisions=False)
    with pytest.raises(ValueError, match="midpoint weights"):
        Nodal(g, p, closure=0, constrain_origin=True)


def test_staggered_small_adiabatic_weight():
    g = linked.geometry(8, 6, 3, "circ", 0.4)
    g["intvp"] = g["intvp"].at[jnp.array([0, -1])].set(1e-11)
    p = linked.parameters("adiabatic", 0.04, 0.0, collisions=False)
    op = Nodal(g, p, closure=0, constrain_origin=True)
    x = linked.sample(op, np.random.default_rng(42))
    e, o = x
    a = e.at[:-1].set(0), jnp.zeros_like(o)
    b = e.at[-1].set(0), jnp.zeros_like(o)
    np.testing.assert_allclose(
        linked.inner(op.dual(a), b), linked.inner(a, op.dual(b)), rtol=1e-11, atol=0
    )


@pytest.mark.parametrize("apar", [False, True])
def test_staggered_pressure_metric(apar):
    """Reject an indefinite slab and recover the constrained pressure on a resolved grid."""
    p = linked.parameters("AB" if apar else "B", 1.0, 0.0, collisions=False)
    p = replace(p, beta=1.0, non_linear=False)

    def build(nmu):
        g = periodic_geometry(8, 3, 2, 0.01, 0.01, 24, nmu, 6.0, 1.0)
        return Nodal(quadrature(g), p, closure=0, constrain_origin=True)

    with pytest.raises(
        ValueError, match=r"centre field metric at ix=0, iy=0, s=0, minimum eigenvalue=-"
    ):
        build(2)
    op = build(8)
    e = np.broadcast_to(op.c.fm, op.shapes[0]).astype(complex)
    state = op.project((e, np.zeros(op.shapes[1])))
    b = op.fields(state)[2][op.ix]
    h = op.lift(state)[0][0][op.ix]
    assert np.all(b.real < 0)
    np.testing.assert_allclose(
        h, state[0][op.ix] + 2 * op.c.fm * op.g["mugr"][:, None, None, None] * b
    )


def test_staggered_rotation_return():
    """A constant in kinetic coordinates must return unchanged through every join."""
    g = linked.geometry(10, 6, 3, "circ", 0.4)
    p = linked.parameters("ES", 0.04, 0.1, collisions=False)
    op = Nodal(g, replace(p, non_linear=False), closure=0, constrain_origin=False)
    e, o = (np.zeros(shape, complex) for shape in op.shapes)
    o += 1 / np.sqrt(op.f.mass)
    parts = op.stage(op.project((e, o))).rates
    expected = -1j * op.c.cross * op.present * op.active / np.sqrt(op.c.mass)
    assert np.max(abs(expected)) > 0
    np.testing.assert_allclose(parts["drift"][0], expected, atol=1e-13, rtol=1e-12)


def test_staggered_shear_drive():
    """Compare the precomputed shear factors with the mass-scaled field couplings."""
    g = linked.geometry(10, 6, 3, "circ", 0.4)
    p = linked.parameters("AB", 0.04, 0.0, collisions=False)
    op = Nodal(g, replace(p, non_linear=False, uprim=0.2), closure=0, constrain_origin=False)
    x = linked.sample(op, np.random.default_rng(42))
    _, (chi, flutter), _ = op.lift(x)
    rc, rf = (np.sqrt(t.mass) for t in op.grids)
    expected = (
        1j * op.c.shear * op.to_centres(rf * op.f.fz * flutter) / (rc * op.c.fz),
        1j * op.to_faces(rc * op.c.shear * chi) / rf,
    )
    for actual, target in zip(op.stage(x).rates["drive"], expected, strict=True):
        assert np.max(abs(target)) > 0
        np.testing.assert_allclose(actual, target, atol=1e-13, rtol=1e-12)


# parallel grids, reflection and nonlinear transfer


@pytest.mark.parametrize("ns", [8, 9, 17])
def test_staggered_open_moments(ns):
    a = Chain(ns, 1, False)
    result = a.check()
    assert result["rank"] == ns + 1 and result["divergence_rank"] == ns
    assert max(result["balance"], result["moments"]) < 1e-12
    for nodes, mass in ((a.x, a.wc), (a.y, a.wf)):
        assert np.all(mass > 0)
        for k in range(4):
            assert mass @ (nodes / ns) ** k == pytest.approx(ns / (k + 1), rel=1e-13)
    matrix = dense(a.mirror, len(a.x))
    np.testing.assert_allclose(dense(a.mirror_t, len(a.y)), matrix.T, atol=1e-14)
    for k in (0, 1):
        np.testing.assert_allclose(matrix @ a.x**k, a.y**k, atol=1e-13, rtol=0)
        weak = matrix.T @ (a.wf * a.y**k)
        np.testing.assert_allclose(weak, a.wc * a.x**k, atol=1e-13, rtol=0)


@pytest.mark.parametrize("ns,blocks", [(8, 1), (9, 2), (19, 39)])
def test_staggered_open_sampling(ns, blocks):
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


def test_open_interpolation_refinement():
    """Refine the two strong maps on smooth nonperiodic data including the endpoints."""
    errors = []
    for ns in (16, 32, 64):
        g = {
            "bn": np.ones(ns),
            "sgr_dist": 1 / ns,
            "ixminus": np.array([[-1], [0]]),
            "kxrh": np.arange(2),
            "krho": np.ones(1),
        }
        line = Line([([0, 1], 0)], False, g)
        line.shape = ()
        mesh = Mesh(g, False, [line])
        a = line.grid
        x = mesh.scatter([np.exp(a.x / a.n)], 0)
        y = mesh.scatter([np.exp(a.y / a.n)], 1)
        errors.append([np.max(abs(mesh.to_faces(x) - y)), np.max(abs(mesh.to_centres(y) - x))])
    assert np.all(np.diff(errors, axis=0) < 0)
    assert np.all(np.log2(np.divide(errors[-2], errors[-1])) > 1.8)


@pytest.mark.parametrize("n", [8, 9])
def test_staggered_mirror_reflection(n):
    """Check the parity and nullity of the coupled transport in a symmetric well."""
    operator = Staggered()
    g, p, _ = orbit_run.setup(orbit_run.configuration("M1", ns=n, nvpar=8), operator)
    line = next(c for c in operator.solver(g, p).chains if 1 in c.iys)
    a = line.grid
    sample = Sampling(line)
    x = (-1.0) ** np.arange(n)
    np.testing.assert_allclose(sample.observe(sample.lift(x)), x, atol=1e-14)
    if n % 2 == 0:
        np.testing.assert_allclose(a.mirror(x), 0, atol=1e-14)
        np.testing.assert_allclose(a.q(x), -np.pi * x, atol=1e-14)

    def column(z):
        u = z.reshape(-1, 1, n)
        return line.interior(u, jnp.zeros_like(u))[1].ravel()

    matrix = np.asarray(jax.jit(jax.vmap(column))(jnp.eye(line.current.size))).T
    # right faces reflect about the wrap face
    count = len(line.current)
    centre = np.eye(n)[::-1]
    face = np.roll(centre, -1, axis=0)
    defect = matrix @ np.kron(np.eye(count), centre) + np.kron(np.eye(count), face) @ matrix
    assert np.linalg.norm(defect) < 1e-13 * np.linalg.norm(matrix)
    assert np.linalg.matrix_rank(matrix) == count * (n - 1)


def test_parallel_wrapped_zonal_transfer():
    rows = triads.transfer(8, zonal=True, em=True)
    assert len(rows) == 4 * 9**2
    assert max(row["stencil_error"] for row in rows) < 1e-10
    for row in rows:
        if row["parents"] == [4, 4] and row["parities"] == [1, 1]:
            assert row["wrapped"]
            assert row["sampled_error"] == pytest.approx(2)
            assert row["galerkin_error"] == pytest.approx(1)
            break
    else:
        pytest.fail("Missing odd-odd Nyquist product")


@pytest.mark.parametrize("ns,nx,ny,em", [(8, 3, 2, True), (11, 5, 3, False)])
def test_staggered_mixed_bracket(monkeypatch, ns, nx, ny, em):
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
    state = linked.sample(ref, np.random.default_rng(42))
    field = ref.lift(state)[1]
    expected = jax.jit(ref.bracket)(state, field)
    if em:
        e, o = state
        transpose = jax.linear_transpose(ref.to_faces, e)(o)[0]
        np.testing.assert_allclose(ref.faces_transpose(o), transpose, rtol=1e-13, atol=1e-14)
        monkeypatch.setattr(spectral, "_NL_CHUNK_BYTES", 1)
    op = build(True)
    assert op.bracket.blocks == (4 if em else 1)
    for product, x in zip(op.bracket.products, state, strict=True):
        assert jax.eval_shape(product.gradients, x).dtype == jnp.complex64
    actual = jax.jit(op.bracket)(state, field)
    for x, y in zip(actual, expected, strict=True):
        assert x.dtype == jnp.complex128
        assert np.linalg.norm(x - y) < 1e-6 * np.linalg.norm(y)


# open boundaries and packet budgets


@pytest.mark.parametrize("ns", [32, 45])
def test_staggered_open_characteristics(ns):
    """Measure return through the launch end independently of face-to-centre sampling."""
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
        u = ot.packet(z) * np.exp(1j * (0.65 * np.pi * ns - 8) * z) * np.sqrt(mass)
        u[len(a.x) :] *= direction
        state = expm(n * generator) @ (u / np.linalg.norm(u))
        flux = []
        for _ in range(8 * n + 1):
            e, o = np.split(state / np.sqrt(mass), [len(a.x)])
            left, right = a.traces(e, o)
            flux.append(sum(abs(x) ** 2 for x in (left, right)[side]))
            state = step @ state
        assert simpson(flux, dx=0.25) < 0.005


def _packet_meta(operator, case, ns, direction):
    meta = orbit_run.configuration(case, ns=ns, direction=direction)
    meta.update(operator.labels(ns, meta["nmu"]))
    return meta


@pytest.mark.parametrize("case,direction", [("P3", 1), ("P4", -1)])
def test_staggered_packet_launch(case, direction):
    operator = Staggered()
    m = _packet_meta(operator, case, 9, direction)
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


@pytest.mark.parametrize("case", ["P2", "P3", "P4"])
def test_staggered_observed_launch(case):
    operator = Staggered()
    m = _packet_meta(operator, case, 16, -1)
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
    if case in ("P3", "P4"):
        with pytest.raises(ValueError, match="complete staggered packet budget"):
            list(theory.score(case, d))
        d["budget"] = np.zeros((len(t), 8))
        d["budget"][:, 0] = ot.packet_energy(m["blocks"], abs(ot.mode(m)[0]) * t)
        with pytest.raises(ValueError, match="complete staggered packet budget"):
            list(theory.score(case, dict(d, budget=d["budget"][:-1])))
    errors = {row["observable"]: row["absolute_error"] for row in theory.score(case, d)}
    assert errors["max_relative_l2"] > 0
    y[0, ..., 0] += 1e-5
    with pytest.raises(ValueError, match="initial distribution"):
        list(theory.score(case, d))


@pytest.mark.parametrize("case,ns,direction", [("P3", 8, -1), ("P4", 9, 1)])
def test_staggered_packet_cut(case, ns, direction):
    """Check the crossing blocks against dense Q even when the weak rates are wrong."""
    operator = Staggered(spatial=0.01)
    meta = _packet_meta(operator, case, ns, direction)
    g, p, _ = orbit_run.setup(meta, operator)
    op = operator.solver(g, p)
    rng = np.random.default_rng(42)
    state = op.project(tuple(rng.normal(size=s) + 1j * rng.normal(size=s) for s in op.shapes))
    budget = packets.PacketBudget(op, direction)
    final, history = budget.advance(state, 1e-4, 2)
    plain = op.advance(state, 1e-4, 2)
    for x, y in zip(final, plain, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-13, rtol=1e-13)

    h, _, _ = op.lift(state)
    inward = upstream = 0.0
    for line in op.ends.lines:
        for i, nodes in enumerate((line.grid.x, line.grid.y)):
            x = line.gather(state[i], i)
            z = line.gather(h[i] / op.grids[i].fm, i)
            distance = line.grid.n - nodes if direction > 0 else nodes
            density = (x.conj() * z * line.weak_mass[i]).real / 2
            upstream += density[..., 2 * distance >= ns].sum()
        e, o = (line.gather(x / t.fm, i) for i, (x, t) in enumerate(zip(h, op.grids, strict=True)))
        q = dense(line.grid.q, e.shape[-1])
        cut = np.zeros_like(q)
        cut[:, 4:-4] += q[:, 4:-4]
        cut[4:-4, :] -= q[4:-4, :]
        inward += np.vdot(line.current * o, e @ cut.T).real
    assert history[0, 3] == pytest.approx(inward, rel=1e-12, abs=1e-12)
    assert history[0, 7] == pytest.approx(float(upstream), rel=1e-12, abs=1e-12)
    first = op.stage(state)
    wrong = first._replace(weak=[(-even, odd) for even, odd in first.weak])
    changed = budget.measure(state, wrong)
    assert changed[3] == pytest.approx(inward, rel=1e-12, abs=1e-12)
    assert abs(changed[4]) > 1e-6


@pytest.mark.parametrize("case,direction", [("P3", -1), ("P4", 1)])
def test_staggered_packet_energy(case, direction):
    """Use both parity norms, the characteristic flux and the enabled loss in the orbit score."""
    d = orbit_run.run(
        case,
        ns=12,
        direction=direction,
        substeps=36,
        operator=Staggered(spatial=0.01),
    )
    rows = {r["observable"]: r["measured"] for r in theory.score(case, d)}
    assert len(d["budget"]) == 36 * (len(d["t"]) - 1) + 1
    assert rows["numerical_loss_fraction"] > 0
    assert CASES[case].kinds["max_work_defect"] == IDENTITY
    assert rows["max_work_defect"] < 1e-10
    assert abs(rows["energy_balance_defect"]) < 1e-5
    assert abs(rows["interior_balance_defect"]) < 1e-5
    assert rows["residual_energy_fraction"] == pytest.approx(d["budget"][-1, 0] / d["budget"][0, 0])


# velocity closure and spatial damping


@pytest.mark.parametrize("nv", [2, 3, 4, 5, 6, 9, 16, 33, 64])
def test_compact_velocity_form(nv):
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


@pytest.mark.parametrize("nv", [2, 8])
def test_compact_frozen_origin(nv):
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
    "nv,nu,alpha,tolerance", [(32, 0, 1.25, 0.03), (48, 0, 1.5, 0.01), (32, 0.01, 0.625, 0.01)]
)
def test_staggered_velocity_return(nv, nu, alpha, tolerance):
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


def test_staggered_gx_periodic_decay():
    g = quadrature(periodic_geometry(8, 5, 3, 0.6, 0.4, 8, 3, 4.0, 1.0))
    model = GXHyperviscosity(rmaj=2, strength=0.1, ky_scale=1)
    op = Nodal(g, kinetic_params(True), closure=0, constrain_origin=True, perpendicular=model)
    # a single zonal harmonic constant along the line has no physical evolution
    state = op.project(
        tuple(t.fm * (abs(g["kxrh"][:, None]) == 0.3) * (g["krho"] == 0) for t in op.grids)
    )
    rate = 0.1 * np.sqrt(2) * (0.3**2 / (0.6**2 + float(g["krho"][-1]) ** 2)) ** 2
    dt = 0.001
    final = op.advance(state, dt, 2)
    for x, y in zip(state, final, strict=True):
        assert np.linalg.norm(x) > 0
        np.testing.assert_allclose(y, np.exp(-2 * dt * rate) * x, rtol=1e-12, atol=1e-15)


def test_staggered_gx_linked_rates():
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
    stage = op.stage(state)
    terms, powers = stage.rates, stage.powers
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


# harmonics and kinetic response


@pytest.mark.parametrize(
    "name,n,nv,spatial",
    [
        ("AB", 8, 10, 0.0),
        ("K7", 9, 10, 0.0),
        ("K1", 8, 9, 0.0),
        ("K2", 8, 9, 0.0),
        ("AB", 8, 9, 0.2),
        ("K1", 9, 10, 0.2),
    ],
)
def test_parallel_blocks(name, n, nv, spatial):
    slab = response.model(name)
    ref = response.Discrete(slab, nv, 2, 4.0)
    operator = Staggered(0.5, spatial)
    op = probe.solver(operator, slab, {"ns": n, "nvpar": nv, "nmu": 2, "vpmax": 4.0})
    blocks = dict(probe.blocks(op, ref))
    assert list(blocks) == list(range(n // 2 + 1))
    exact = {k for k, kind in CASES["harmonics"].kinds.items() if kind == IDENTITY}
    if ref.drive.any():
        exact.remove("conservative_work")
    for j, block in blocks.items():
        errors = harmonics.block_errors(ref, block, operator, j)
        assert all(errors[k] < report.ROUNDOFF for k in exact), errors
    assert errors["fastest_loss"] > 0
    altered = replace(block, conservative=2 * block.conservative, leakage=1.0)
    bad = harmonics.block_errors(ref, altered, operator, j)
    assert min(bad["generator"], bad["leakage"]) > 1e-3


@pytest.mark.parametrize("name", ["K1", "K2"])
def test_staggered_electrostatic_wave(name):
    """Advance the fundamental and compare both parities with the exact slab evolution."""
    slab = response.model(name)
    grid = {"ns": 8, "nvpar": 9, "nmu": 2, "vpmax": 4.0}
    op = probe.solver(Staggered(), slab, grid)
    ref = response.Discrete(slab, grid["nvpar"], grid["nmu"], grid["vpmax"])
    generator = ref.generator(1)
    duration = 0.5 / max(abs(np.linalg.eigvals(generator)))
    n = grid["ns"]

    def harmonic(vector):
        shape = (*op.shapes[0][:-5], op.nv, grid["nmu"], 1, 1, 1)
        e, o = split((vector / ref.mass).reshape(shape))
        centre = np.exp(2j * np.pi * np.arange(n) / n)
        face = np.exp(2j * np.pi * (np.arange(n + 1) - 0.5) / n)
        return e * centre[:, None, None], o * face[:, None, None]

    initial = harmonic(ref.charge)
    expected = harmonic(expm(duration * generator) @ ref.charge)
    errors = []
    for steps in (4, 8):
        final = op.advance(initial, duration / steps, steps)
        error = jax.tree.map(jnp.subtract, final, expected)
        errors.append(float(timestep.norm(op, error)))
    assert errors[1] < 1e-6 * timestep.norm(op, expected)
    assert 14 < errors[0] / errors[1] < 18


def test_cb7_staggered_residual():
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


def test_parallel_winding_and_critical_drive():
    slab = response.model("K4", drive=1.2)
    w = dispersion.contour(slab, 512)
    count, moment = winding(lambda z: (z - 1j) * (z - 1 - 2j) * (z + 1j), w)
    assert count == 2
    assert moment == pytest.approx(1 + 3j, abs=1e-4)
    with pytest.raises(ValueError, match="Singular"):
        winding(lambda z: z - w[0], w)
    with pytest.raises(ValueError, match="Underresolved"):
        winding(lambda z: np.where(z == w[1], -1.0, 1.0), w)
    zeta, _ = wave_theory.marginal(0.5)
    for j in (1, 3):
        assert abs(response.model("K4", drive=j).dielectric(j, j * zeta)[0, 0]) < 1e-12
    count, root = dispersion.continuum(slab, 1)
    assert count == 1 and root.imag > dispersion.FLOOR
    assert dispersion.continuum(slab, 2) == (0, None)


def test_parallel_resolves_electron_scale_and_small_channels():
    count, root = dispersion.continuum(response.model("K6"), 1)
    assert count == 1 and root.real < -6 and root.imag > 1
    assert dispersion.continuum(response.model("K3"), 1) == (0, None)
    field = np.array([[0.1, 8.0], [1.0e-3, 1.0]])
    changed = field.copy()
    changed[1, 0] *= 1.25
    assert dispersion.channel_error(changed, field, 1.0) == pytest.approx(0.25)
    assert dispersion.channel_error(np.array([0.0036]), np.array([0.003]), 1.0) == pytest.approx(
        0.2
    )
    assert dispersion.channel_error(np.array([1.0e-15]), np.zeros(1), 1.0) < 1.0e-6


def test_parallel_driven_survey():
    grid = {"ns": 8, "nvpar": 12, "nmu": 4, "vpmax": 4.0}
    rows = harmonics.harmonics(Staggered(), **grid, model="K4", drive=2.9)
    errors = {row["observable"]: row["measured"] for row in rows}
    assert errors["root_count"] == 0
    assert 0 < errors["frequency"] < 1
    assert "polarization" not in errors and "conservative_work" not in errors
    (row,) = harmonics.onset(Staggered(), **grid, k=None, te=None, margin=1e-6)
    assert row["measured"] > 1.01


def test_parallel_driven_polarization():
    slab = response.model("AB-ITG")
    ref = response.Discrete(slab, 10, 3, 4.0)
    grid = {"ns": 8, "nvpar": 10, "nmu": 3, "vpmax": 4.0}
    blocks = probe.blocks(probe.solver(Staggered(1.0), slab, grid), ref)
    block = next(b for j, b in blocks if j == 1)
    errors = harmonics.root_errors(ref, replace(block, loss=0 * block.loss), 1)
    assert errors["root_count"] == 0
    assert errors["polarization"] > 0.01
    _, root = dispersion.continuum(slab, 1)
    vector = np.linalg.svd(slab.dielectric(1, root))[2][-1].conj()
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


def test_parallel_resolved_kinetic_screening():
    slab = response.model("K1")
    ref = response.Discrete(slab, 24, 16, 4.0)
    op = probe.solver(Staggered(), slab, {"ns": 8, "nvpar": 24, "nmu": 16, "vpmax": 4.0})
    block = next(b for j, b in probe.blocks(op, ref) if j == 1)
    errors = dispersion.frequency_response(ref, block.total, block.fields, 1, 1 + 0.5j)
    assert max(errors.values()) < 0.01


# collisions and velocity quadrature


def test_staggered_axis_quadrature():
    point = wave_theory.model("C2", nu=0.1)
    grid = {"ns": 8, "nvpar": 8, "nmu": 16, "vpmax": 4.0}
    raw, p = wave_run.inputs(Collocated(), point, grid)
    p = replace(p, coll_mass_conserve=True, coll_mom_conservation=True, coll_ene_conservation=True)
    g = quadrature(raw)
    np.testing.assert_allclose(g["intmu"] / raw["intmu"], response.axis_factors(16), rtol=1e-14)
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
    even, odd = (np.asarray(c)[..., 0, 0] for c in op.stage(state).rates["collisions"])
    for rate, moment in ((even, 1.0), (even, v**2 + y), (odd, v)):
        terms = (weight * moment)[..., None] * rate
        assert abs(terms.sum(axis=(-3, -2))).max() < 1e-12 * abs(terms).sum()


def test_staggered_landau_gyrophases():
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
    actual = staggered_landau.ring_tensor(a, b, slice(None), qa, qb, 32)[0, 0]
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("grid", [(16, 8, 4.0), (24, 12, 4.0)])
def test_staggered_landau_exchange(grid):
    me = 0.04
    p = replace(landau.params(me), coll_mass_conserve=True)
    z, r, w = landau.velocity(grid)
    energy = (z**2 + r**2).ravel()
    thermal = np.r_[energy - 1.5, 1.5 - energy]
    matrix = staggered_landau.Pairs(p, 32).matrix(z[:, 0], r[0], w, 0.0)
    assert thermal @ matrix @ thermal / 3 == pytest.approx(landau_reference.rates(me)[1], rel=0.01)

    # a unit fractional density perturbation samples the Maxwellian exchange at fixed Coulomb log
    te = 1.5
    temps = np.array([1.0, te])
    p = replace(p, tmp=temps, vthrat=np.sqrt(temps / [1, me]))
    matrix = staggered_landau.Pairs(p, 32).matrix(z[:, 0], r[0], w, 0.0)
    scale = np.sqrt(2) * (14.8 - 0.5 * np.log(0.1) + np.log(te)) / (17.3 - 0.5 * np.log(0.2))
    loss = 2 * np.sqrt(2 / np.pi) * scale * (1 - te) / (me * (1 + te / me) ** 1.5)
    for density in np.eye(2):
        rate = matrix @ np.repeat(density, len(energy))
        exchange = temps * (rate.reshape(2, -1) @ energy)
        np.testing.assert_allclose(exchange, [loss, -loss], rtol=0.01)
        assert abs(exchange.sum()) < 1e-10


def test_staggered_landau_work(monkeypatch):
    def corrupt_one_table(g, p, **kwargs):
        op = Nodal(g, p, **kwargs)
        if p.adiabatic_electrons:
            table = op.tables[0]
            table.blocks = table.blocks.at[-1].multiply(-1)
        return op

    monkeypatch.setattr(audit, "Nodal", corrupt_one_table)
    rows = audit.identities(None, 8, 0.04, 0.4, True, 0.0)
    errors = {row["observable"]: row["measured"] for row in rows}
    assert errors.keys() == CASES["identities"].kinds.keys()
    assert errors.pop("collision_table_gain") == pytest.approx(1)
    assert all(value < report.ROUNDOFF for value in errors.values()), errors


def test_staggered_landau_build_failure(monkeypatch, tmp_path):
    def missing(*args, **kwargs):
        raise FileNotFoundError("missing g++")

    def build(*args):
        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "run", missing)
            staggered_landau._moments.__wrapped__()

    def passing(*args):
        return {"meta": {}, "rows": [{"observable": "field", "reference": 0.0, "measured": 0.0}]}

    runs = {"identities": build, "waves": passing}
    cases = {name: replace(CASES[name], run=run) for name, run in runs.items()}
    out = tmp_path / "report.json"
    operator = f"{Staggered.__module__}:{Staggered.__name__}"
    assert main(["run", "waves", "--operator", operator], cases=cases) == 0
    args = ["run", *cases, "--operator", operator, "--out", str(out)]
    assert main(args, cases=cases) == 1
    broken, good = (r["series"][0] for r in json.loads(out.read_text())["results"])
    assert broken["status"] == "unresolved"
    assert "missing g++" in broken["points"][0]["unresolved"]
    assert good["status"] == "identities hold"


# linear modes and time stepping


def test_staggered_linear_dense():
    """Recover the fastest discrete mode from RK4 products and compare with dense diagonalization."""
    cfg, comparison = linear.configuration("cbc_ad", (8, 1, 4, 2), None)
    assert set(comparison) == {"GENE", "GX", "CGYRO", "GKW"}
    op, order = linear.build(cfg, 0.0, 0.0)
    x, unpack = ravel_pytree(tuple(jnp.zeros(s, dtype=jnp.complex128) for s in op.shapes))

    def column(v):
        return ravel_pytree(op.rhs(unpack(v)))[0]

    matrix = jax.jit(jax.vmap(column))(jnp.eye(x.size, dtype=x.dtype)).T
    exact = np.linalg.eigvals(matrix)
    args = SimpleNamespace(steps=200, modes=2, seed=3, cycles=2, ncv=54, tol=1e-6)
    modes, _ = spectra.solve(op, order, args, dt=0.01)
    for (row, fields), target in zip(modes, sorted(exact, key=lambda z: -z.real)[:2], strict=True):
        assert row["resolved"], row
        assert complex(row["gamma"], row["phase_rate"]) == pytest.approx(target, abs=1e-7)
        assert row["balance_error"] < 1e-10
        assert fields["phi"].shape == (8,)
        assert sum(row["phi_spectrum"]) == pytest.approx(1.0)
        assert sum(row["velocity_spectrum"][0]) == pytest.approx(1.0)


@pytest.mark.parametrize("ns", [8, 12])
def test_staggered_adaptive_rk4(ns):
    """Check the cap, leading defect and temporal accuracy against the projected matrix."""
    cfg, _ = linear.configuration("cbc_ad", (ns, 3, 4, 2), None)
    op, _ = linear.build(cfg, 0.0, 0.0)
    state = linear.noise(op, 17)
    scale = timestep.norm(op, state)
    state = tuple(x / scale for x in state)
    vector, unpack = ravel_pytree(state)

    def column(x):
        return ravel_pytree(op.rhs(op.project(unpack(x))))[0]

    matrix = np.asarray(jax.jit(jax.vmap(column))(jnp.eye(vector.size, dtype=vector.dtype))).T
    values = np.linalg.eigvals(matrix)
    modes = values[(values.real <= 0) & (abs(values) > 1e-10)]
    crossing = min(ray_radius(modes / abs(modes)) / abs(modes))
    limit = timestep.stability_limit(op)
    assert 0.8 * crossing < limit <= crossing
    ceiling = op.p.fac_dtim_est * limit
    first = op.rhs(state)
    _, _, estimate = timestep.trial(op, state, first, ceiling)
    leading = np.linalg.matrix_power(ceiling * matrix, 5) @ vector / 120
    assert float(estimate) == pytest.approx(float(timestep.norm(op, unpack(leading))), rel=1e-11)

    @jax.jit
    def advance(slope, rtol):
        control = timestep.Control(ceiling, 1.0)
        return timestep.advance(op, state, slope, control, 6, ceiling, rtol)

    window = advance(first, 1e-6)
    assert window.accepted == 6 and window.rejected > 0
    assert 0 < window.min_dt < window.max_dt <= ceiling
    assert window.max_error <= 1e-6
    assert 6 * window.min_dt <= window.elapsed <= 6 * window.max_dt
    exact = expm(float(window.elapsed) * matrix) @ vector

    def error(pair):
        return float(timestep.norm(op, unpack(ravel_pytree(pair)[0] - exact)))

    assert error(window.state) < 6e-6
    coarse, fine = [error(op.advance(state, window.elapsed / steps, steps)) for steps in (6, 12)]
    assert 14 < coarse / fine < 18

    invalid = advance(tuple(jnp.full_like(x, jnp.nan) for x in first), 1e-6)
    assert invalid.rejected == timestep.MAX_RETRIES and invalid.accepted == 0
    assert invalid.elapsed == 0
    for actual, expected in zip(invalid.state, state, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_staggered_linear_spectra():
    for n in (9, 10):
        x = np.cos(2 * np.pi * (n // 2) * np.arange(n) / n)
        power = linear.spectrum(x, 0)
        assert len(power) == n // 2 + 1
        assert power[-1] == pytest.approx(n * np.vdot(x, x).real)


@pytest.mark.parametrize("name", ["mtm", "hybrid"])
def test_staggered_linear_step(name):
    cfg, comparison = linear.configuration(name, (10, 3, 8, 4), None)
    p = gkparams_from_config(cfg)
    assert comparison["ky_rhos"] == pytest.approx(0.19)
    assert not (p.coll_mom_conservation or p.coll_ene_conservation)
    assert p.collisions and p.nlapar and p.nlbpar == (name == "hybrid")
    assert len(p.mas) == 3 and not p.non_linear
    assert not any((p.sbp_disp, p.disp_x, p.disp_y, p.disp_vp))


@pytest.mark.parametrize(("frequency", "bias"), [(-2.0, 0.0), (2.0, 0.0), (2.0, 0.5)])
def test_staggered_step_phase(frequency, bias, tmp_path, monkeypatch, capsys):
    """Track a rotating MTM profile through rejections and several turns per window."""
    rate = 0.02 + 1j * frequency

    class Mode:
        p = SimpleNamespace(non_linear=False)
        cells = slice(1, -1)
        n = 2
        rk4_stages = Nodal.rk4_stages

        def rhs(self, state):
            return tuple(rate * x for x in state)

        def dual(self, state, *, with_phi=False):
            return (state, self.fields(state)[0]) if with_phi else state

        def fields(self, state):
            # unrelated endpoint signals must stay out of the midpoint overlap
            phi = state[0].at[0].set(10).at[-1].set(10)
            return phi, state[1], None

        def mode_estimate(self, state, iy):
            return rate + 1j * bias, {"energy": 0.0}

    def launch(op, seed):
        return tuple(
            jnp.asarray(x, dtype=jnp.complex128)[:, None, None] for x in ([0, 1, -1, 0], [1, 1, 1])
        )

    monkeypatch.setattr(linear, "noise", launch)
    args = SimpleNamespace(
        case="mtm",
        seed=0,
        out=tmp_path,
        steps=256,
        windows=2,
        mode_windows=2,
        rtol=1e-6,
        tol=5e-4,
        max_gain=10,
        checkpoint_seconds=300,
        max_seconds=None,
    )
    divisor = np.sqrt(2)
    result = run.evolve(Mode(), [0], args, divisor, 0.5, lambda: False)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert result["converged"] == (bias == 0)
    assert result["streak"] == (2 if bias == 0 else 0)
    assert rows[0]["window_rejected"] > 0
    previous = 0.0
    for row in rows:
        interval = row["t"] - previous
        assert abs(frequency / divisor) * interval > 4 * np.pi
        assert row["observed_phase_rate"] == pytest.approx(frequency / divisor, rel=1e-5)
        assert row["observed_gamma"] == pytest.approx(rate.real / divisor, abs=1e-5)
        previous = row["t"]


@pytest.mark.parametrize("case", ["mtm", "hybrid"])
def test_staggered_step_windows(case, tmp_path, capsys):
    out = tmp_path / case
    args = [
        "run",
        case,
        "--out",
        str(out),
        "--grid",
        "8",
        "3",
        "6",
        "3",
        "--steps",
        "2",
        "--windows",
        "2",
        "--workers",
        "2",
    ]
    assert cli.main([*args, "--dt", "5e-5", "--dry-run"]) == 0
    dry = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert dry["timestep"]["ceiling"] == 5e-5
    assert not out.exists()
    assert cli.main(args) == 1
    summary = json.loads((out / "report.json").read_text())
    assert summary["collisions"] == "Landau"
    assert summary["comparison"]["ky_rhos"] == pytest.approx(0.19)
    result = summary["result"]
    assert not result["converged"] and result["stop"] == "window limit"
    ceiling = summary["timestep"]["ceiling"]
    assert ceiling == pytest.approx(dry["timestep"]["modal_limit"] * dry["timestep"]["safety"])
    assert result["step"] == 4 and result["rejected"] > 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()[-2:]]
    duration = sum(row["dt_min"] + row["dt_max"] for row in rows)
    assert result["t"] == pytest.approx(duration * np.sqrt(2))
    assert all(0 < row["dt_min"] <= row["dt_max"] <= ceiling for row in rows)
    assert all(row["max_error"] <= summary["parameters"]["rtol"] for row in rows)
    assert 0 < result["edge_fraction"] < 1
    with np.load(out / "checkpoint.npz") as data:
        for key in ("step", "t", "dt", "next_dt", "rejected"):
            assert data[key] == result[key]
        assert data["phi"].shape == (24,) and data["apar"].shape == (25,)
        assert ("bpar" in data) == (case == "hybrid")
        if case == "hybrid":
            assert data["bpar"].shape == (24,) and np.isfinite(data["bpar"]).all()
        assert np.isfinite(data["even"]).all() and np.isfinite(data["odd"]).all()
        np.testing.assert_array_equal(data["odd"][..., -1, :-1, 0], data["odd"][..., 0, 1:, 0])
    with pytest.raises(SystemExit, match="2"):
        cli.main(args)
