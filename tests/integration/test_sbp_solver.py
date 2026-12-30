"""Summation-by-parts coefficients, field coupling and solver evolution."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.backends import create_ops
from gyaradax.backends._jax import JAXOps
from gyaradax.core.config import SBPDamping
from gyaradax.core.params import GKParams, gkparams_from_config, gkparams_from_runtime, load_config
from gyaradax.core.sbp import SBPCoefficients
from gyaradax.geometry import compute_geometry, geometry_from_geom_dat_and_input
from gyaradax.operators.fields import g_to_f, stage_carry, projected_carry, stage_fields
from gyaradax.operators.poisson import calculate_phi, parallel_moment, phi_from_moment
from gyaradax.operators.precompute import (
    linear_precompute,
    stage_coefficients,
)
from gyaradax.operators.sbp_curvature import curvature_rate, curvature_weights
from gyaradax.operators.sbp_origin import project_origin
from gyaradax.operators.sbp_parallel import (
    _characteristic_form,
    _curvature_rate,
    _derivative,
    _endpoint_response,
    _face_penalties,
    _lift,
    _mode_response,
    _project,
    _reflection,
    _sampled_face_geometry,
    _spatial_rate,
    _third,
    _upwind_flux,
    block_weights,
    precompute_sbp_parallel,
    sbp_moments,
    slice_sbp_ky,
)
from gyaradax.solver.cfl import advection_bound, estimate_linear_timestep, initial_timestep
from gyaradax.solver.eigenvalue import eigensolve
from gyaradax.solver.krylov import slice_ky_stage
from gyaradax.solver.prepare import gk_init, prepare_solver
from gyaradax.solver.rk4 import gksolve, gkstep_single
from tests.support.cases import config_path
from tests.support.sbp import _assert_close, _case, _grid_case, _mode_weights, _state, quadrature_id


def _dense_correction(sbp, i, nvp):
    """Reassemble one face correction in (species, v, rank) order."""
    if sbp.face_correction is not None:
        return np.asarray(sbp.face_correction[i])
    nsp, _, rank = sbp.mu_basis.shape[1:]
    hi, lo, _ = _reflection(nsp, nvp, rank)
    even, odd = np.asarray(sbp.face_even_odd[i])
    c = np.zeros((nsp * nvp * rank,) * 2)
    c[np.ix_(hi, hi)] = c[np.ix_(lo, lo)] = (even + odd) / 2
    c[np.ix_(hi, lo)] = c[np.ix_(lo, hi)] = (even - odd) / 2
    return c


def _stage(g, geom, params, pre, ops):
    phi, apar, bpar = ops.compute_fields(g, geom, params)
    f = g_to_f(g, apar, params, pre)
    z = np.asarray(params.signz).reshape((-1, 1, 1, 1, 1, 1) if g.ndim == 6 else ())
    temp = np.asarray(params.tmp).reshape(z.shape)
    psi = pre.species.bessel * phi
    if bpar is not None:
        psi = psi + pre.fields.bpar_chi_factor * bpar
    return f, f + (z / temp) * pre.species.fmaxwl * psi, (phi, apar, bpar)


def _box_losses(f, h, geom, params, pre):
    """Independent neighbour enumeration and generalized face characteristics."""
    sbp = pre.sbp
    m = np.broadcast_to(np.asarray(sbp.mass), f.shape)
    ns, nx, ny = f.shape[-3:]
    nvel = int(np.prod(f.shape[:-3]))
    f = np.asarray(f)
    # Probe the ordinary stage field solve at the physical endpoints. Only
    # nonzonal modes have open faces, so their response is local in s.
    sample = dict(geom)
    ends = jnp.array([0, ns - 1])
    for key in ("bn", "little_g", "ffun"):
        sample[key] = geom[key].at[ends].set(geom["face_" + key])
    p_sample = replace(params, parallel_closure="native", sbp_disp=None)
    pre_sample = linear_precompute(sample, p_sample)
    ops_sample = create_ops(pre_sample, p_sample)
    m_sample = m * np.asarray(pre.species.fmaxwl / pre_sample.species.fmaxwl)
    m_sample *= np.asarray(abs(geom["ffun"] / sample["ffun"]))[:, None, None]
    eye = np.eye(nvel).reshape((nvel,) + f.shape[:-3] + (1, 1, 1))
    probes = jnp.broadcast_to(eye, (nvel,) + f.shape) / np.sqrt(m_sample)
    H = jax.vmap(lambda g: _stage(g, sample, p_sample, pre_sample, ops_sample)[1])(probes)
    energy = np.asarray(H * np.sqrt(m_sample)).reshape(nvel, nvel, ns, nx, ny)
    energy = energy.transpose(2, 3, 4, 1, 0)
    multiplicity = np.where(np.abs(geom["krho"]) < 1e-10, 1, 2)
    minus, plus = np.asarray(geom["ixminus"]), np.asarray(geom["ixplus"])
    speed = np.broadcast_to(np.asarray(pre.species.upar), f.shape).reshape(nvel, ns, nx, ny)
    scale = abs(speed).max(axis=0)
    velocity = speed[:, 0, 0, 0] / scale[0, 0, 0]
    x = (np.sqrt(scale * m) * h).reshape(nvel, ns, nx, ny)
    trace = np.array([15, -10, 3]) / 8
    face_power = curvature_power = 0.0
    kappa_ds = np.asarray(m * params.numerics.parallel_disp * pre.species.abs_dum2_par / 12)
    for ix, iy in np.ndindex(nx, ny):
        for normal, neighbor in ((-1, minus[ix, iy]), (1, plus[ix, iy])):
            if neighbor >= 0:
                continue
            cells = np.arange(len(trace))
            if normal == 1:
                cells = ns - 1 - cells
            face_energy = energy[cells[0], ix, iy]
            eig, basis = np.linalg.eigh(face_energy)
            assert eig.min() > 0
            root = (basis * np.sqrt(eig)) @ basis.T
            speeds, modes = np.linalg.eigh(root @ np.diag(normal * velocity) @ root)
            xb = np.asarray(x[:, cells, ix, iy]) @ trace
            z = modes.T @ np.linalg.solve(root, xb)
            face_power += multiplicity[iy] * np.dot(abs(speeds), abs(z) ** 2) / 2
        for s in range(ns):
            im = ix if s else minus[ix, iy]
            ip = ix if s < ns - 1 else plus[ix, iy]
            if im < 0 or ip < 0:
                continue
            delta = (
                f[..., (s - 1) % ns, im, iy] - 2 * f[..., s, ix, iy] + f[..., (s + 1) % ns, ip, iy]
            )
            curvature_power += multiplicity[iy] * np.sum(kappa_ds[..., s, ix, iy] * abs(delta) ** 2)
    return face_power, curvature_power


@pytest.mark.verification
@pytest.mark.parametrize("model", ["adiabatic", "kinetic", "bpar_only", "compressive"])
@pytest.mark.parametrize("geom_type", ["circ", "miller"])
@pytest.mark.parametrize(
    "nvpar,quadrature", [(4, None), (9, None), (9, "balanced")], ids=quadrature_id
)
def test_face_reduction(model, geom_type, nvpar, quadrature):
    """Compare every factored face with the full characteristic eigensolve."""
    shape = {"kappa": 1.45, "delta": 0.22} if geom_type == "miller" else {}
    geom, params, pre, _ = _grid_case(
        model, nvpar, quadrature, nmu=4, geom_type=geom_type, **shape
    )
    sbp = pre.sbp
    nsp, _, rank = sbp.mu_basis.shape[1:]
    if quadrature is None:
        # two blocks over nvpar // 2 pairs replace one block over all nodes.
        assert sbp.face_even_odd.shape[1:] == (2,) + (nsp * (nvpar // 2) * rank,) * 2
    response = _endpoint_response(geom, params, pre, sbp.trace)
    velocity = np.repeat(np.asarray(sbp.velocity).ravel(), 4)
    for i, (side, ix, iy) in enumerate(np.asarray(sbp.faces)):
        _, _, col, row = response(ix, iy)
        energy = np.eye(len(velocity)) + col[side] @ row[side].T
        eig, axes = np.linalg.eigh(energy)
        root = (axes * np.sqrt(eig)) @ axes.T
        signed = (2 * side - 1) * velocity
        speed, modes = np.linalg.eigh((root * signed) @ root)
        transform = ((modes.T @ axes) / np.sqrt(eig)) @ axes.T
        expected = transform.T @ (np.maximum(speed, 0)[:, None] * transform)
        basis = np.asarray(sbp.mu_basis[i])
        nsp, nmu, rank = basis.shape
        nvp = len(velocity) // (nsp * nmu)
        lift = np.zeros((nsp, nvp, nmu, nsp, nvp, rank))
        for sp, vp in np.ndindex(nsp, nvp):
            lift[sp, vp, :, sp, vp] = basis[sp]
        lift = lift.reshape(len(velocity), -1)
        correction = _dense_correction(sbp, i, nvp)
        np.testing.assert_array_equal(correction, correction.T)
        actual = np.diag(np.maximum(signed, 0)) + lift @ correction @ lift.T
        assert np.linalg.norm(actual - expected) <= 1e-12 * np.linalg.norm(expected)


@pytest.mark.parametrize(
    "model,nvpar,quadrature",
    [
        ("kinetic", 4, None),
        ("compressive", 9, None),
        ("kinetic", 9, "one-sided"),
        ("em", 9, "balanced"),
    ],
    ids=quadrature_id,
)
def test_ky_slice_streaming(model, nvpar, quadrature):
    """Each per-ky slice applies the same streaming and SATs as the full operator."""
    _, _, pre, _ = _grid_case(model, nvpar, quadrature, nmu=4)
    sbp = pre.sbp
    counts = np.bincount(np.asarray(sbp.faces)[:, 2], minlength=sbp.plus.shape[1])
    assert counts.min() < counts.max()
    x = _state(pre)
    psi = pre.species.bessel * (0.25 + 0.5j)
    full = _spatial_rate(x, psi, sbp, 0.1)
    for iky in range(sbp.plus.shape[1]):
        col = slice(iky, iky + 1)
        part = _spatial_rate(x[..., col], psi[..., col], slice_sbp_ky(sbp, iky), 0.1)
        np.testing.assert_array_equal(part, full[..., col])


@pytest.mark.parametrize("model,ns", [("adiabatic", 16), ("kinetic", 18)])
def test_direct_stencil_and_stage_transpose(model, ns):
    """Check interior taps and the reverse derivative of the complete linear stage."""
    geom, params, pre, ops = _case(model, ns=ns, compute=stage_coefficients)
    g = _state(pre)
    sbp = pre.sbp
    interior = slice(4, -4)
    reference = (
        g[..., :-4, :, :] - 8 * g[..., 1:-3, :, :] + 8 * g[..., 3:-1, :, :] - g[..., 4:, :, :]
    ) / (12 * pre.grid.sgr_dist)
    np.testing.assert_allclose(
        _derivative(g, sbp)[..., interior, :, :],
        reference[..., 2:-2, :, :],
        rtol=2e-13,
        atol=2e-14,
    )

    def stage(x):
        return ops.linear_stage(x, geom, params)[0]

    direction = jnp.roll(g, 1, axis=-3) * (0.25 + 0.75j)
    grad = jax.jit(jax.grad(lambda x: jnp.vdot(g, stage(x)).real))(g)
    expected = jnp.vdot(g, stage(direction)).real
    np.testing.assert_allclose(jnp.sum(grad * direction).real, expected, rtol=2e-12, atol=2e-13)


@pytest.mark.verification
@pytest.mark.parametrize(
    "model", ["kinetic", "em", "bpar_only", "compressive", "adiabatic", "adiabatic_em"]
)
def test_full_box_work(model):
    _check_box_work(*_case(model))


@pytest.mark.verification
@pytest.mark.parametrize(
    "model,nvpar,quadrature",
    [
        ("compressive", 9, None),
        ("adiabatic_em", 9, None),
        ("kinetic", 9, "one-sided"),
        ("em", 9, "balanced"),
    ],
    ids=quadrature_id,
)
def test_box_work_velocity_grids(model, nvpar, quadrature):
    """Energy balance with even/odd faces on odd grids and general faces on unpaired grids."""
    _check_box_work(*_grid_case(model, nvpar, quadrature))


def _check_box_work(geom, params, pre, ops):
    g = _state(pre)
    f, h, (phi, apar, bpar) = _stage(g, geom, params, pre, ops)
    # In particular this tests K^-1 on each active adiabatic zonal line.
    recovered = h - pre.sbp.maxwell * _project(parallel_moment(h, pre.fields.field_vp), pre)
    np.testing.assert_allclose(recovered, f, rtol=2e-13, atol=1e-14)
    if params.adiabatic_electrons:
        np.testing.assert_array_equal(pre.geom_tensors.ints.ravel(), geom["ints"])
        a = pre.sbp.norm.ravel() / (geom["bn"] * abs(geom["ffun"]))
        np.testing.assert_allclose(pre.geom_tensors.zonal_weights.ravel(), a / a.sum(), rtol=3e-15)
    nopen = np.sum(np.asarray(geom["ixplus"]) < 0) + np.sum(np.asarray(geom["ixminus"]) < 0)
    assert pre.sbp.mu_basis.shape[0] == nopen
    assert np.any(np.asarray(geom["ixplus"])[:, 1:] >= 0)
    rhs = ops.linear_rhs(f, phi, params, apar=apar, bpar=bpar)
    nl = ops.nonlinear_term_iii(g, phi, apar=apar, bpar=bpar)
    metric = pre.sbp.mass * pre.sbp.norm * np.where(geom["krho"] == 0, 1, 2)

    # Differentiate W = Re(g* P H g)/2, checking both factors of the quadratic.
    Hrhs = _stage(rhs, geom, params, pre, ops)[1]
    work = np.vdot(h, metric * rhs)
    np.testing.assert_allclose(np.vdot(g, metric * Hrhs), work, rtol=1e-13)
    face, square = _box_losses(f, h, geom, params, pre)
    assert face > 0 and square > 0
    np.testing.assert_allclose(work.real, -face - square, rtol=5e-14)

    # The unchanged bracket can transfer energy between modes on every plane.
    transfers = np.real(np.conj(h) * metric * nl)
    assert np.linalg.norm(transfers) > 0
    assert np.linalg.norm(transfers[..., 0]) > 0
    assert np.max(abs(transfers.sum(axis=(-2, -1)))) < 3e-14 * np.max(abs(transfers))
    np.testing.assert_allclose(np.vdot(h, metric * (rhs + nl)).real, -face - square, rtol=5e-14)


@pytest.mark.verification
def test_sbp_identity_and_cycle_skewness():
    """Verify exact SBP identity, boundary polynomial accuracy, and linked-cycle skewness."""
    ns, order = 8, 2
    _, _, pre, _ = _case("adiabatic", ns=ns, signB=-1.0)
    sbp = pre.sbp
    norm = np.asarray(sbp.norm).ravel()
    ds = float(pre.grid.sgr_dist)
    np.testing.assert_allclose(norm, block_weights(ns) * ds, rtol=1e-14)
    # Build dense derivative on a closed zonal line (iy=0, ix=1) and verify skew-symmetry in N
    shape = np.broadcast_shapes(pre.species.fmaxwl.shape, pre.species.bessel.shape)
    D = np.zeros((ns, ns))
    for j in range(ns):
        e = np.zeros(shape, dtype=np.complex128)
        e[0, 0, j, 1, 0] = 1.0
        D[:, j] = np.asarray(_derivative(jnp.asarray(e), sbp))[0, 0, :, 1, 0].real
    Q = norm[:, None] * D
    np.testing.assert_allclose(Q + Q.T, 0.0, atol=1e-13)
    # Constant vector lies in the null space of both the derivative and damping
    ones = np.zeros(shape, dtype=np.complex128)
    ones[0, 0, :, 1, 0] = 1.0
    np.testing.assert_allclose(
        np.asarray(_derivative(jnp.asarray(ones), sbp))[0, 0, :, 1, 0], 0.0, atol=1e-13
    )
    np.testing.assert_allclose(
        np.asarray(_curvature_rate(jnp.asarray(ones), sbp))[0, 0, :, 1, 0], 0.0, atol=1e-13
    )
    # Open-chain polynomial exactness up to boundary order on a single open block
    _, _, pre_open, _ = _case("compressive", box=False, ns=10)
    sbp_o = pre_open.sbp
    nso = len(sbp_o.norm.ravel())
    s_grid = (np.arange(nso) + 0.5) * float(pre_open.grid.sgr_dist)
    for deg in range(order + 1):
        arr = np.zeros(
            np.broadcast_shapes(pre_open.species.fmaxwl.shape, pre_open.species.bessel.shape),
            dtype=np.complex128,
        )
        arr[0, 0, 0, :, 0, 0] = s_grid**deg
        deriv = np.asarray(_derivative(jnp.asarray(arr), sbp_o))[0, 0, 0, :, 0, 0].real
        expected = np.zeros_like(s_grid) if deg == 0 else deg * s_grid ** (deg - 1)
        np.testing.assert_allclose(deriv, expected, atol=1e-12)


@pytest.mark.verification
def test_adiabatic_electron_temperature_work():
    """Exact K^-1 and free-energy balance hold when adiabatic electrons have tmp_e != tmp."""
    geom, params, _, _ = _case("adiabatic")
    params = replace(params, tmp_e=2.5, de_e=1.0)
    pre = linear_precompute(geom, params)
    ops = create_ops(pre, params)
    g = _state(pre)
    f, h, (phi, apar, bpar) = _stage(g, geom, params, pre, ops)
    recovered = h - pre.sbp.maxwell * _project(parallel_moment(h, pre.fields.field_vp), pre)
    np.testing.assert_allclose(recovered, f, rtol=2e-13, atol=1e-14)
    rhs = ops.linear_rhs(f, phi, params, apar=apar, bpar=bpar)
    metric = pre.sbp.mass * pre.sbp.norm * np.where(geom["krho"] == 0, 1, 2)
    work = np.vdot(h, metric * rhs).real
    face, square = _box_losses(f, h, geom, params, pre)
    np.testing.assert_allclose(work, -face - square, rtol=5e-14)


def test_guards():
    with pytest.raises(ValueError, match="parallel_closure"):
        GKParams(parallel_closure="unknown")
    with pytest.raises(ValueError, match="ns >="):
        _case("adiabatic", ns=7, signB=-1.0)


@pytest.mark.parametrize("defect", ["reciprocity", "cell"])
def test_metric_validation(defect):
    geom, params, pre, _ = _case("kinetic", box=False)
    weights = pre.fields.phi_mu_weight
    if defect == "reciprocity":
        weights = weights.at[0, 0].multiply(2)
        message = "Nonreciprocal cell"
    else:
        weights = -1e4 * weights
        message = "Cell field energy"
    with pytest.raises(ValueError, match=message):
        fields = replace(pre.fields, phi_mu_weight=weights)
        precompute_sbp_parallel(geom, params, replace(pre, fields=fields))


@pytest.mark.slow
@pytest.mark.parametrize(
    "shat,ix,em",
    [(3.0, 7, False), (4.0, 0, True)],
    ids=["shear3-es", "shear4-em"],
)
@pytest.mark.parametrize("cell_only", [False, True], ids=("faces", "cells"))
def test_high_shear_open_block_rollout(shat, ix, em, cell_only):
    """Isolate a failing (kx, ky) from the 65 x 16 high-shear box at its original resolution."""
    dky = 1.4 / 15
    geom = compute_geometry(
        q=1.5, shat=shat, eps=0.18, ns=16, nkx=1, nky=1, nvpar=8, nmu=4, krhomax=14 * dky
    )
    kx = (ix - 32) * 1.5 * shat * dky / (0.18 * 5 * geom["kthnorm"])
    geom.update(kxrh=jnp.array([kx]), kxmax=abs(kx))
    p = GKParams(
        backend="jax",
        parallel_closure="sbp_4_2_linked",
        adiabatic_electrons=False,
        nlapar=em,
        beta=0.005 if em else 0.0,
        mas=jnp.array([1.0, 2.72e-4]),
        signz=jnp.array([1.0, -1.0]),
        vthrat=jnp.array([1.0, 60.6]),
        de=jnp.ones(2),
        tmp=jnp.ones(2),
        rlt=jnp.ones(2),
        rln=jnp.ones(2),
        mixed_precision=False,
        dt=1e-4,
    )
    if cell_only:
        geom = {k: v for k, v in geom.items() if not k.startswith("face_")}
    g, geom, state = gk_init(geom, p)
    pre = linear_precompute(geom, p)
    result, (phi, _), state = gksolve(g, geom, p, state, n_steps=4, pre=pre)
    assert int(state.step) == 4 and np.isfinite(result).all() and np.isfinite(phi).all()
    assert np.linalg.norm(result - g) > 0


@pytest.mark.verification
def test_sampled_geometry_face_work():
    """Manufacture exact face primitives, then probe the stage field solve there."""
    geom, params, _, _ = _case("compressive")
    geom = {k: v for k, v in geom.items() if not k.startswith("face_")}

    def profile(s):
        x = s + 0.3 * s**2
        radial = np.exp(-0.2 * x)
        shear = 2 * x - 0.4
        binormal = np.exp(0.4 * x) + radial * shear**2
        return {
            "bn": jnp.exp(0.3 * x),
            "ffun": -jnp.exp(-0.1 * x),
            "little_g": jnp.stack((binormal, radial * shear, radial), -1),
        }

    geom.update(profile(np.asarray(geom["sgrid"])))
    pre = linear_precompute(geom, params)
    exact = profile(np.array([-0.5, 0.5]))
    reconstructed = _sampled_face_geometry(geom, np.asarray(pre.sbp.trace))
    for key in exact:
        np.testing.assert_allclose(reconstructed[key], exact[key], rtol=3e-15, atol=1e-15)
    ops = create_ops(pre, params)
    g = _state(pre)
    f, h, (phi, apar, bpar) = _stage(g, geom, params, pre, ops)
    rhs = ops.linear_rhs(f, phi, params, apar=apar, bpar=bpar)
    metric = pre.sbp.mass * pre.sbp.norm * geom["parseval"]
    reference = {**geom, **{"face_" + k: v for k, v in exact.items()}}
    face, square = _box_losses(f, h, reference, params, pre)
    assert face > 0 and square > 0
    np.testing.assert_allclose(np.vdot(h, metric * rhs).real, -face - square, rtol=5e-14)


def test_geom_dat_slab_open_faces():
    path = Path(__file__).resolve().parents[1] / "data/gkw_cases/slab_itg/input.dat"
    geom = geometry_from_geom_dat_and_input(str(path))
    params = GKParams(
        backend="jax", parallel_closure="sbp_4_2_linked", dt=1e-4, mixed_precision=False
    )
    g, geom, state = gk_init(geom, params)
    pre = linear_precompute(geom, params)
    sbp = pre.sbp
    assert len(sbp.faces) > 0
    face = _sampled_face_geometry(geom, np.asarray(sbp.trace))
    # GKW's slab has gxx=1, shear=s and residual=1, rounded in geom.dat.
    np.testing.assert_allclose(face["little_g"], [[1.25, -0.5, 1], [1.25, 0.5, 1]], atol=2e-5)
    invalid = {**geom, "little_g": geom["little_g"].at[0, 0].set(0)}
    with pytest.raises(ValueError, match="positive perpendicular Schur complement"):
        _sampled_face_geometry(invalid, np.asarray(sbp.trace))
    out, (phi, _), state = gksolve(g, geom, params, state, n_steps=4, pre=pre)
    assert int(state.step) == 4 and np.isfinite(out).all() and np.isfinite(phi).all()


def test_zonal_inverse_with_guarded_surface_diagonal():
    geom, params, _, _ = _case("adiabatic")
    # a huge density engages the stage's absolute surface floor on an
    # otherwise well-conditioned active radial harmonic
    params = replace(params, de=1e16)
    pre = linear_precompute(geom, params)
    ops = create_ops(pre, params)
    g = _state(pre)
    f, h, (phi, _, _) = _stage(g, geom, params, pre, ops)
    np.testing.assert_allclose(calculate_phi(geom, f, params, pre), phi, atol=1e-14)
    recovered = h - pre.sbp.maxwell * _project(parallel_moment(h, pre.fields.field_vp), pre)
    np.testing.assert_allclose(recovered, f, rtol=2e-13, atol=1e-14)


@pytest.mark.slow
@pytest.mark.parametrize("damping", ["curvature", "upwind"])
def test_gksolve_rollout(damping):
    geom, params, pre, ops = _case("compressive", damping=damping)
    _, geom, state = gk_init(geom, params)
    g = _state(pre)
    out, (phi, _), final = gksolve(g, geom, params, state, n_steps=3, pre=pre)
    assert int(final.step) == 3
    assert np.isfinite(out).all() and np.isfinite(phi).all()
    metric = pre.sbp.mass * pre.sbp.norm * np.where(geom["krho"] == 0, 1, 2)

    def energy(x):
        return np.vdot(x, metric * _stage(x, geom, params, pre, ops)[1]).real / 2

    assert 0 < energy(out) < energy(g)


@pytest.mark.verification
@pytest.mark.parametrize(
    "model,idisp,nvpar,asymmetric",
    [
        ("adiabatic", 2, 32, False),
        ("kinetic", 1, 32, False),
        ("compressive", 1, 32, False),
        ("adiabatic", 1, 9, False),
        ("adiabatic", 1, 9, True),
    ],
    ids=[
        "adiabatic-d2-v32",
        "kinetic-d1-v32",
        "compressive-d1-v32",
        "adiabatic-d1-v9",
        "adiabatic-d1-v9-asymmetric",
    ],
)
def test_compact_moments(model, idisp, nvpar, asymmetric):
    """Check both contractions before any cancellation in the free-energy balance."""
    geom, params, _, _ = _case(
        model,
        compute=stage_coefficients,
        signB=-1.0,
        nvpar=nvpar,
        nmu=4,
    )
    if asymmetric:
        geom["intvp"] = geom["intvp"].at[0].multiply(1.05)
    params = replace(params, idisp=idisp, disp_vp=0.1)
    pre = stage_coefficients(geom, params)
    ops = create_ops(pre, params)
    sbp = pre.sbp
    g = _state(pre)
    f, h, (phi, apar, bpar) = _stage(g, geom, params, pre, ops)
    q, t, speed_q, _ = sbp_moments(f, pre)
    assert q.shape == t.shape == pre.fields.phi_mu_weight.shape
    assert q.shape[-5] == sbp.inverse_rows.shape[-5] == 1
    assert sbp.stream_gradient.shape == q.shape
    assert (speed_q is None) == (idisp == 2)
    assert (sbp.paired_vp is not None) == (not asymmetric)
    np.testing.assert_allclose(q, parallel_moment(f, pre.fields.field_vp), rtol=2e-13, atol=1e-14)
    if speed_q is not None:
        full = parallel_moment(f, pre.fields.field_vp * sbp.speed_v)
        np.testing.assert_allclose(speed_q, full, rtol=2e-13, atol=1e-14)
    if not asymmetric:
        mirrored = jnp.flip(f, axis=-5)
        np.testing.assert_array_equal(sbp_moments(f + mirrored, pre)[1], 0)
        np.testing.assert_array_equal(sbp_moments(f - mirrored, pre)[0], 0)
    if not params.nlapar:
        assert sbp.mu_basis.shape[-1] == 1
        assert (sbp.face_even_odd is not None) == (sbp.face_correction is None) == (not asymmetric)

    metric = sbp.mass * sbp.norm
    fz = sbp.maxwell
    # Independent velocity differentiation matrix with zero exterior samples.
    nv = g.shape[-5]
    d = (8 * np.eye(nv, k=1) - np.eye(nv, k=2)) / (12 * float(pre.grid.dvp))
    lf = pre.species.utrap * jnp.einsum("ij,...jmsxy->...imsxy", d - d.T, fz)
    z = -pre.species.upar * _derivative(fz, sbp) - lf
    psi = pre.species.bessel * phi
    if bpar is not None:
        psi = psi + pre.fields.bpar_chi_factor * bpar
    expected = jnp.sum(metric * z * h, axis=-5, keepdims=True)
    np.testing.assert_allclose(t + sbp.z_response * psi, expected, rtol=2e-12, atol=2e-13)

    # Reference via the transpose of the actual linked difference, including
    # nonzero endpoint columns where the forward operator has zero rows.
    ns, nx, ny = g.shape[-3:]
    index = np.arange(ns * nx * ny).reshape(ns, nx, ny)
    delta = np.zeros((index.size, index.size))
    for i, j, k in np.ndindex(index.shape):
        jm = j if i else int(geom["ixminus"][j, k])
        jp = j if i < ns - 1 else int(geom["ixplus"][j, k])
        if jm >= 0 and jp >= 0:
            row = index[i, j, k]
            delta[row, [index[i - 1, jm, k], row, index[(i + 1) % ns, jp, k]]] = [1, -2, 1]

    def apply(matrix, x):
        return (np.asarray(x).reshape(-1, index.size) @ matrix.T).reshape(x.shape)

    weighted = sbp.mass * pre.species.abs_dum2_par * apply(delta, f)
    raw = -apply(delta.T, weighted) / metric
    speed_v = sbp.speed_v if sbp.speed_v is not None else 1.0
    np.testing.assert_allclose(speed_v * _curvature_rate(f, sbp), raw, rtol=2e-12, atol=2e-13)
    contracted = _curvature_rate(q if speed_q is None else speed_q, sbp)
    np.testing.assert_allclose(
        contracted, parallel_moment(raw, pre.fields.field_vp), rtol=2e-12, atol=2e-13
    )
    standalone = ops.linear_rhs(f, phi, params, apar, bpar)
    np.testing.assert_allclose(ops.linear_stage(g, geom, params)[0], standalone, rtol=2e-13)


@pytest.mark.verification
@pytest.mark.parametrize("idisp", [1, 2])
def test_combined_spatial_rate(idisp):
    """Compare every row with independent streaming, face and damping applications."""
    geom, params, _, _ = _case("kinetic", ns=13, compute=stage_coefficients)
    pre = stage_coefficients(geom, replace(params, idisp=idisp))
    sbp = pre.sbp
    f = _state(pre)
    psi = pre.species.bessel * (0.25 + 0.5j)
    x = sbp.amplitude * (f + sbp.maxwell * psi)
    trace = sbp.trace
    left = sum(c * x[..., i, :, :] for i, c in enumerate(trace))
    right = sum(c * x[..., -1 - i, :, :] for i, c in enumerate(trace))
    penalties = _lift(*_face_penalties(left, right, sbp), trace, x.shape[-3])
    stream = sbp.velocity * _derivative(x, sbp) - penalties / sbp.norm
    expected = sbp.amplitude / sbp.mass * stream
    for damping in (0.0, params.numerics.parallel_disp / 12):
        raw = damping * (sbp.speed_v if sbp.speed_v is not None else 1.0) * _curvature_rate(f, sbp)
        np.testing.assert_allclose(
            _spatial_rate(f, psi, sbp, damping), expected + raw, rtol=2e-12, atol=2e-13
        )


def _direct_stage(g, geom, params, pre, ops):
    """Stage slope and fields with every contraction taken on physical f."""
    apar = None
    if params.nlapar:
        mixed = g[None] if g.ndim == 5 else g
        weight = pre.fields.apar_v_weight * pre.fields.apar_gyro_weight
        apar = jnp.einsum("avmjkl,avmjkl->jkl", weight, mixed) / pre.fields.apar_diag
    f = g_to_f(g, apar, params, pre)
    q = parallel_moment(f, pre.fields.field_vp)
    phi = phi_from_moment(q, f, params, pre)
    bpar = None
    if params.nlbpar:
        bpar = -jnp.sum(pre.fields.bpar_mu_weight * q, axis=(0, 1, 2)) / pre.fields.phi_diag
    rhs = ops.linear_rhs(f, phi, params, apar, bpar)
    if params.non_linear:
        rhs = rhs + ops.nonlinear_term_iii(g, phi, apar=apar, bpar=bpar)
    return rhs, phi, apar, bpar


@pytest.mark.verification
@pytest.mark.parametrize(
    "model,nvpar,idisp",
    [
        ("em", 9, 1),
        ("compressive", 12, 1),
        ("compressive", 11, 2),
        ("adiabatic_em", 8, 1),
    ],
)
def test_em_skin_moments(model, nvpar, idisp):
    """Correct the contractions of g by M(K) A_parallel and compare with f directly."""
    geom, params, _, _ = _case(model, nvpar=nvpar, nmu=3, compute=stage_coefficients)
    params = replace(params, idisp=idisp, non_linear=False)
    pre = stage_coefficients(geom, params)
    ops = create_ops(pre, params)
    sbp = pre.sbp
    g = _state(pre)
    moments, (phi, apar, _) = stage_fields(g, params, pre)
    f = g_to_f(g, apar, params, pre)
    direct = sbp_moments(f, pre)
    assert (direct[2] is None) == (idisp != 1) == (sbp.skin_damping is None)
    for corrected, expected in zip(moments, direct):
        if expected is not None:
            assert corrected.shape == expected.shape
            _assert_close(corrected, expected, 2e-15)
    assert sbp.skin_t.shape == moments[1].shape and not np.iscomplexobj(sbp.skin_t)
    # the odd adjoint correction survives where the even charge correction cancels.
    correction = np.linalg.norm(sbp.skin_t * apar) / np.linalg.norm(direct[1])
    assert correction > 1e-4

    rhs, direct_phi, direct_apar, _ = _direct_stage(g, geom, params, pre, ops)
    _assert_close(apar, direct_apar, 2e-15)
    _assert_close(phi, direct_phi, 1e-14)
    slope = ops.linear_stage(g, geom, params)[0]
    _assert_close(slope, rhs, 2e-13)
    uncorrected = replace(pre, sbp=replace(sbp, skin_t=jnp.zeros_like(sbp.skin_t)))
    wrong = create_ops(uncorrected, params).linear_stage(g, geom, params)[0]
    assert np.linalg.norm(wrong - rhs) > 1e-6 * np.linalg.norm(rhs)


@pytest.mark.parametrize("non_linear", [False, True], ids=("linear", "nonlinear"))
def test_em_rk_step_on_physical_f(non_linear):
    """One carried RK4 step against stages contracted on physical f."""
    geom, params, _, _ = _case("compressive", compute=stage_coefficients)
    params = replace(params, non_linear=non_linear, naverage=10**8)
    _, geom, state = gk_init(geom, params)
    pre = linear_precompute(geom, params)
    ops = create_ops(pre, params)
    g = _state(pre)
    dt = jnp.asarray(params.dt)
    next_g, (phi, dt_edge), _ = jax.jit(
        lambda x: gkstep_single(x, geom, params, state, ops, dt_override=dt)
    )(g)

    assert dt_edge.shape == () and dt_edge > 0
    k1 = _direct_stage(g, geom, params, pre, ops)[0]
    k2 = _direct_stage(g + 0.5 * dt * k1, geom, params, pre, ops)[0]
    k3 = _direct_stage(g + 0.5 * dt * k2, geom, params, pre, ops)[0]
    k4 = _direct_stage(g + dt * k3, geom, params, pre, ops)[0]
    expected = g + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    assert np.linalg.norm(expected - g) > 1e-6 * np.linalg.norm(g)
    _assert_close(next_g, expected, 1e-13)
    _assert_close(phi, _direct_stage(expected, geom, params, pre, ops)[1], 1e-12)


@pytest.mark.parametrize("model", ["em", "compressive"])
@pytest.mark.parametrize("damping", ["curvature", "upwind"])
def test_em_ky_slice_stage(model, damping):
    """The per-ky CFL blocks slice the precomputed skin moments with the operator."""
    geom, params, pre, ops = _case(model, compute=stage_coefficients, damping=damping)
    g = _state(pre)
    full = ops.linear_stage(g, geom, params)[0]
    assert pre.sbp.damping is SBPDamping(damping)
    _check_stage_slices(geom, params, pre, g, full)


def _check_stage_slices(geom, params, pre, g, full):
    for iky in range(g.shape[-1]):
        block, coeff = slice_ky_stage(geom, params, pre, iky)
        assert coeff.sbp.damping is pre.sbp.damping
        if params.nlapar:
            assert coeff.sbp.skin_t.shape[-1] == 1
        col = slice(iky, iky + 1)
        part = create_ops(coeff, params).linear_stage(g[..., col], block, params)[0]
        _assert_close(part, full[..., col], 1e-13)


@pytest.mark.parametrize(
    "solver,mode,nky,projected",
    [
        ("arpack", "rhs", 2, False),
        ("jax", "exp", 2, False),
        ("arpack", "rhs", 1, False),
        ("arpack", "rhs", 2, True),
    ],
)
def test_eigensolve_supplied_operator(solver, mode, nky, projected):
    """Check the selected eigenpair against a stage whose curvature differs from the default."""
    geom = compute_geometry(
        q=1.5, shat=0.35, eps=0.12, ns=8, nkx=1, nky=nky, nvpar=4, nmu=2, krhomax=1.0
    )
    params = GKParams(
        backend="jax",
        adiabatic_electrons=True,
        non_linear=False,
        mixed_precision=False,
        sbp_origin="frozen",
        dt=0.01,
    )
    if projected:
        pre = stage_coefficients(geom, params, curvature_weight=_mode_weights((8, 1, nky)))
    else:
        pre = stage_coefficients(geom, params)
        pre = replace(pre, sbp=replace(pre.sbp, curvature_rows=3 * pre.sbp.curvature_rows))
    options = {"which": "LM"} if solver == "arpack" else {"ncv": 64}
    values, vectors, residuals = eigensolve(
        geom,
        params,
        pre=pre,
        solver=solver,
        mode=mode,
        ky_select=nky - 1,
        k=1,
        tol=1e-10,
        return_residuals=True,
        **options,
    )
    g = jnp.asarray(vectors[0])
    rate = create_ops(pre, params).linear_stage(g, geom, params)[0]
    assert residuals[0] < 1e-8
    _assert_close(rate, values[0] * g, 1e-8)


@pytest.mark.parametrize(
    "model", ["adiabatic", "em", "compressive"]
)
@pytest.mark.parametrize("nonlinear", [False, True], ids=("linear", "nonlinear"))
def test_sbp_scan_moments(model, nonlinear):
    """Restart from the stored distribution after every step, including normalization."""
    geom, params, _, _ = _case(model, compute=stage_coefficients)
    params = replace(params, non_linear=nonlinear, adaptive_dt=nonlinear, naverage=2)
    _, geom, state = gk_init(geom, params)
    pre = linear_precompute(geom, params)
    g = _state(pre)
    out, (phi, _), final, info = gksolve(g, geom, params, state, 3, pre, return_dt_info=True)
    if nonlinear and params.nlapar:
        # the scan seeds its first step from the carried contractions of g.
        ops = create_ops(pre, params)
        _, phi0, apar0, bpar0 = _direct_stage(g, geom, params, pre, ops)
        first = initial_timestep(advection_bound(phi0, apar0, bpar0, pre), pre)
        dt0 = min(params.dt, estimate_linear_timestep(pre, params), first)
        np.testing.assert_allclose(info["dt_used"][0], dt0, rtol=1e-13)
    step = jax.jit(lambda x, s, dt: gkstep_single(x, geom, params, s, create_ops(pre, params), dt_override=dt))
    for dt in info["dt_used"]:
        g, (restarted_phi, _), state = step(g, state, dt)
    np.testing.assert_allclose(out, g, rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(phi, restarted_phi, rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(final.last_growth_rate, state.last_growth_rate, atol=1e-10)
    np.testing.assert_allclose(final.accumulated_norm_factor, state.accumulated_norm_factor)


@pytest.mark.parametrize("model,idisp", [("kinetic", 2), ("compressive", 1)])
def test_projected_carry(model, idisp):
    """Projecting the origin changes just one column of the carried contractions."""
    geom, params, _, _ = _case(model, ns=9, nvpar=8, compute=stage_coefficients)
    params = replace(params, sbp_origin="constrained", idisp=idisp)
    pre = stage_coefficients(geom, params)
    origin = pre.sbp.origin
    ix, iy = origin.ix, origin.iy
    noise = np.random.default_rng(42).standard_normal(origin.fm.shape)
    g = _state(pre).at[..., ix, iy].set(origin.fm * noise)
    carry = stage_carry(g, params, pre)
    projected = project_origin(g, params, origin)
    expected = stage_carry(projected, params, pre)
    assert not np.array_equal(expected[0][0], carry[0][0])
    updated = jax.jit(projected_carry)(projected, params, pre, carry)
    assert jax.tree.structure(updated) == jax.tree.structure(expected)
    for actual, ref, old in zip(*map(jax.tree.leaves, (updated, expected, carry))):
        _assert_close(actual[..., ix, iy], ref[..., ix, iy], 5e-14)
        np.testing.assert_array_equal(actual.at[..., ix, iy].set(old[..., ix, iy]), old)


@pytest.mark.verification
@pytest.mark.parametrize(
    "model,nvpar,quadrature",
    [
        ("adiabatic", 4, None),
        ("adiabatic_em", 9, None),
        ("kinetic", 4, None),
        ("em", 9, None),
        ("bpar_only", 4, None),
        ("compressive", 9, None),
        ("kinetic", 9, "one-sided"),
        ("em", 9, "balanced"),
        ("compressive", 9, "balanced"),
    ],
    ids=quadrature_id,
)
def test_upwind_flux_matches_dense_characteristics(model, nvpar, quadrature):
    """Compare matrix-free Zolotarev-Woodbury upwinding with dense cell characteristics."""
    geom, params, pre, ops = _grid_case(model, nvpar, quadrature, nmu=4, damping="upwind")
    sbp = pre.sbp
    assert (sbp.volume_upwind.xee_tab is not None) == (quadrature is not None)
    assert sbp.volume_basis.shape[2] == (2 if params.nlbpar else 1)
    d = _third(_state(pre), sbp)
    actual = np.asarray(jax.jit(_upwind_flux)(d, sbp, None))
    cells = _mode_response(pre, params, sbp.mass, sbp.maxwell)
    ns, nx, ny = d.shape[-3:]
    nvel = int(np.prod(d.shape[:-3]))
    speed = np.broadcast_to(np.asarray(sbp.velocity), d.shape)[..., 0, 0, 0].ravel()
    b_dense = np.zeros((ns, nx, ny, nvel, nvel))
    for ix, iy in np.ndindex(nx, ny):
        if not sbp.active[ix, iy]:
            continue
        _, _, col, row = cells(ix, iy)
        energy = np.eye(nvel) + col @ row.swapaxes(1, 2)
        b_dense[:, ix, iy] = _characteristic_form(energy, speed[None], absolute=True)
    d_flat = np.asarray(d).reshape(nvel, ns, nx, ny)
    expected = np.zeros_like(d_flat)
    plus = np.asarray(sbp.plus)
    for ix, iy in np.argwhere(np.asarray(sbp.active)):
        for i in range(ns):
            nxt = (i + 1) % ns
            jx = ix if i < ns - 1 else int(plus[ix, iy])
            if jx < 0:
                continue
            avg = 0.5 * (b_dense[i, ix, iy] + b_dense[nxt, jx, iy])
            expected[:, i, ix, iy] = avg @ d_flat[:, i, ix, iy]
    mask = np.broadcast_to(
        ((np.arange(ns)[:, None, None] > 0) | (np.asarray(sbp.minus) >= 0))
        & ((np.arange(ns)[:, None, None] < ns - 2) | (plus >= 0))
        & np.asarray(sbp.active),
        d.shape,
    )
    _assert_close(actual[mask], expected.reshape(d.shape)[mask], 2e-13)

    # verify reverse-mode differentiation through the upwind stage
    g = _state(pre)
    direction = jnp.roll(g, 1, axis=-3) * (0.25 + 0.75j)

    def stage(u):
        return ops.linear_stage(u, geom, params)[0]

    grad = jax.jit(jax.grad(lambda u: jnp.vdot(g, stage(u)).real))(g)
    np.testing.assert_allclose(
        jnp.sum(grad * direction).real, jnp.vdot(g, stage(direction)).real, rtol=2e-12, atol=2e-13
    )


@pytest.mark.verification
@pytest.mark.parametrize("model", ["kinetic", "compressive"])
def test_upwind_dense_work(model):
    """Probe the actual cell field maps and enumerate complete windows independently."""
    geo, p, _, ops = _case(model, signB=-1.0, compute=stage_coefficients)
    p = replace(p, sbp_damping="upwind")
    pre = stage_coefficients(geo, p)
    s = pre.sbp
    g = _state(pre)
    _, h, _ = _stage(g, geo, p, pre, ops)
    nv = int(np.prod(g.shape[:-3]))
    ns, nx, ny = g.shape[-3:]
    root = jnp.sqrt(s.mass)
    eye = jnp.eye(nv).reshape((nv,) + g.shape[:-3] + (1, 1, 1))
    probes = jnp.broadcast_to(eye, (nv,) + g.shape) / root
    maps = jax.vmap(lambda u: root * _stage(u, geo, p, pre, ops)[1])(probes)
    energy = np.asarray(maps).reshape(nv, nv, ns, nx, ny).transpose(2, 3, 4, 1, 0)
    speed = np.broadcast_to(s.velocity, g.shape)[..., 0, 0, 0].ravel()
    x = np.asarray(s.amplitude * h).reshape(nv, ns, nx, ny)
    loss = 0.0
    for ix, iy in np.argwhere(s.active):
        for i in range(ns):
            cells = []
            for j in range(i - 1, i + 3):
                k = ix
                if j < 0 or j >= ns:
                    k = int(geo["ixminus" if j < 0 else "ixplus"][ix, iy])
                if k < 0:
                    break
                cells.append((j % ns, k, iy))
            if len(cells) != 4:
                continue
            delta = sum(a * x[(slice(None),) + cell] for a, cell in zip((-1, 3, -3, 1), cells))
            for cell in cells[1:3]:
                eig, basis = np.linalg.eigh(energy[cell])
                assert eig.min() > 0
                half = (basis * np.sqrt(eig)) @ basis.T
                lam, modes = np.linalg.eigh(half @ np.diag(speed) @ half)
                z = modes.T @ np.linalg.solve(half, delta)
                loss += np.dot(abs(lam), abs(z) ** 2) / 128
    assert loss > 0
    up = create_ops(pre, p)
    rhs = up.linear_stage(g, geo, p)[0]
    zero = replace(p, sbp_damping="curvature", sbp_disp=0.0)
    undamped = ops.linear_stage(g, geo, zero)[0]
    work = np.vdot(h * s.mass * s.norm, rhs - undamped).real
    np.testing.assert_allclose(work, -p.sbp_disp * loss, rtol=2e-12)


def test_upwind_selection(tmp_path, monkeypatch):
    cfg = Path(config_path("adiabatic/linear/itg_flat_density.yaml"))
    path = tmp_path / "upwind.yaml"
    path.write_text(
        cfg.read_text().replace(
            "solver:\n", "solver:\n  parallel_closure: sbp_4_2_linked\n  sbp_damping: upwind\n", 1
        )
    )
    assert gkparams_from_config(load_config(path), backend="jax").sbp_damping == "upwind"
    p = gkparams_from_runtime({"parallel_closure": "sbp_4_2_linked", "sbp_damping": "upwind"})
    assert p.sbp_damping == "upwind"
    for backend in ("auto", "cuda"):
        assert replace(p, backend=backend).backend == backend
        assert gkparams_from_config(load_config(path), backend=backend).backend == backend
    assert GKParams().sbp_damping == "curvature"
    _, params, pre, _ = _case("adiabatic", damping="upwind", compute=stage_coefficients)
    assert isinstance(pre.sbp, SBPCoefficients)
    assert pre.sbp.damping is SBPDamping.UPWIND
    assert pre.sbp.curvature_rows is None
    monkeypatch.setattr("gyaradax.backends.devices", lambda: jax.devices("cpu"))
    assert isinstance(create_ops(pre, replace(params, backend="auto")), JAXOps)


@pytest.mark.parametrize("model", ["kinetic", "compressive"])
def test_upwind_constrained_landau(model):
    """Changing the volume stabilizer leaves the projected collisional origin unchanged."""
    geom, params, _, _ = _case(model, ns=9, nvpar=8, compute=stage_coefficients)
    params = replace(
        params, sbp_origin="constrained", collisions=True, coll_freq_override=True, coll_freq=0.002
    )
    base = stage_coefficients(geom, params)
    origin = base.sbp.origin
    ix, iy = origin.ix, origin.iy
    noise = np.random.default_rng(42).standard_normal(origin.fm.shape)
    state = _state(base).at[..., ix, iy].set(origin.fm * noise)
    g = project_origin(state, params, origin)
    ref = create_ops(base, params).linear_stage(g, geom, params)[0]
    upwind = replace(params, sbp_damping="upwind")
    pre = stage_coefficients(geom, upwind)
    rhs = create_ops(pre, upwind).linear_stage(g, geom, upwind)[0]
    assert np.any(ref[..., ix, iy])
    np.testing.assert_array_equal(rhs[..., ix, iy], ref[..., ix, iy])
    assert np.linalg.norm(rhs - ref) > 0


def _dense_curvature(geom, params, pre, weight, g):
    """Probe the stage on the whole line in sqrt(N M) coordinates and assemble L by rows."""
    sbp = pre.sbp
    ns, nx, ny = g.shape[-3:]
    n = int(np.prod(g.shape[:-2]))
    scale = np.sqrt(np.asarray(sbp.mass * sbp.norm))
    probes = np.eye(n).reshape(n, *g.shape[:-2], 1, 1)
    probes = jnp.broadcast_to(probes / scale, (n, *g.shape))

    def probe(coefficients):
        ops = create_ops(coefficients, params)

        def response(dg):
            _, h, fields = _stage(dg, geom, params, coefficients, ops)
            return h * scale, jnp.stack([f for f in fields if f is not None])

        energy, fields = jax.vmap(response)(probes)
        return tuple(
            np.asarray(a).reshape(n, -1, nx, ny).transpose(2, 3, 1, 0) for a in (energy, fields)
        )

    def root(a):
        values, vectors = np.linalg.eigh(a)
        assert np.min(values) > 0
        return (vectors * np.sqrt(values)[None, :]) @ vectors.conj().T

    metric, fields = probe(pre)
    local = metric
    if params.adiabatic_electrons:
        no_surface = replace(pre.fields, phi_corr_weight=jnp.zeros_like(pre.fields.phi_corr_weight))
        local, _ = probe(replace(pre, fields=no_surface))

    def planes(a):
        return a.reshape(-1, nx, ny).transpose(1, 2, 0)

    def state(a):
        return a.transpose(2, 0, 1).reshape(g.shape)

    x = planes(np.asarray(g) * scale)
    transform = np.zeros_like(metric)
    projector = np.zeros_like(metric)
    active = np.asarray(sbp.active)
    for i, j in np.argwhere(active):
        k = metric[i, j]
        np.testing.assert_allclose(k, k.conj().T, atol=2e-13)
        s = root(local[i, j])
        if params.adiabatic_electrons and j == pre.grid.iyzero:
            inv = np.linalg.inv(s)
            s = root(inv @ k @ inv) @ s
        transform[i, j] = s
        f = fields[i, j] @ np.linalg.inv(s)
        projector[i, j] = np.linalg.pinv(f) @ f

    difference = np.zeros((ns, nx, ny, ns, nx, ny))
    minus, plus = np.asarray(geom["ixminus"]), np.asarray(geom["ixplus"])
    for k, i, j in np.ndindex(ns, nx, ny):
        prev = i if k else minus[i, j]
        nxt = i if k + 1 < ns else plus[i, j]
        if prev < 0 or nxt < 0 or not active[i, j]:
            continue
        row = difference[k, i, j]
        row[(k - 1) % ns, prev, j] = row[(k + 1) % ns, nxt, j] = 1
        row[k, i, j] = -2
    stencil = (difference / np.sqrt(np.asarray(sbp.norm))).reshape(ns * nx * ny, -1)

    def stiffness(y):
        rows = state(y).reshape(-1, len(stencil)) @ stencil.T
        weighted = rows * weight.ravel()
        return planes(weighted @ stencil), np.vdot(rows, weighted).real

    z = np.matvec(transform, x)
    field = np.matvec(projector, z)
    a, work_a = stiffness(field)
    b, work_b = stiffness(z - field)
    rhs = b + np.matvec(projector, a - b)
    rate = np.zeros_like(x)
    neutral = np.zeros_like(x)
    for i, j in np.argwhere(active):
        rate[i, j] = np.linalg.solve(transform[i, j], -rhs[i, j])
        neutral[i, j] = np.linalg.solve(transform[i, j], (z - field)[i, j])
    return state(rate) / scale, state(neutral) / scale, work_a + work_b


@pytest.mark.verification
@pytest.mark.parametrize(
    "model,nvpar,quadrature",
    [
        ("adiabatic", 4, None),
        ("adiabatic_em", 4, None),
        ("kinetic", 5, "one-sided"),
        ("em", 5, "balanced"),
        ("bpar_only", 4, None),
        ("compressive", 4, None),
    ],
    ids=quadrature_id,
)
def test_projected_curvature(model, nvpar, quadrature):
    geom, params, pre, ops = _grid_case(model, nvpar, quadrature)
    g = _state(pre)
    weight = _mode_weights(g.shape[-3:])
    projected = stage_coefficients(geom, params, curvature_weight=weight)
    factors = projected.sbp.projected
    expected, neutral, loss = _dense_curvature(geom, params, pre, weight, g)
    apply = jax.jit(curvature_rate)
    rate = apply(g, pre.sbp, factors)
    _assert_close(rate, expected, 3e-12)
    bound = create_ops(projected, params)
    stage, *fields = bound.linear_stage(g, geom, params)
    undamped = ops.linear_stage(g, geom, replace(params, sbp_disp=0))[0]
    _assert_close(stage, undamped + expected, 3e-12)
    f = g_to_f(g, fields[1], params, projected)
    _assert_close(bound.linear_rhs(f, fields[0], params, *fields[1:]), stage, 3e-12)
    np.testing.assert_array_equal(rate[..., ~pre.sbp.active], 0)
    h = _stage(g, geom, params, pre, ops)[1]
    work = np.vdot(h, pre.sbp.mass * pre.sbp.norm * rate)
    assert loss > 0
    np.testing.assert_allclose(work, -loss, rtol=2e-13)
    neutral_rate = apply(jnp.asarray(neutral), pre.sbp, factors)
    for value, reference in zip(
        ops.compute_fields(neutral_rate, geom, params), ops.compute_fields(rate, geom, params)
    ):
        if value is not None:
            assert np.max(abs(value)) < 3e-12 * np.max(abs(reference))


def test_projected_curvature_zonal_weights():
    geom, params, _, _ = _case("adiabatic", compute=stage_coefficients)
    weight = _mode_weights((8, 5, 3))
    weight[1, 0, 0] += 1
    with pytest.raises(ValueError, match="even in kx"):
        stage_coefficients(geom, params, curvature_weight=weight)
    stage_coefficients(geom, replace(params, non_linear=False), curvature_weight=weight)


def test_curvature_weights():
    shape = (8, 8, 2)
    profile = np.arange(8)
    table = np.arange(np.prod(shape)).reshape(shape)
    np.testing.assert_array_equal(curvature_weights(0.5, shape), 0.5)
    np.testing.assert_array_equal(
        curvature_weights(profile, shape), np.broadcast_to(profile[:, None, None], shape)
    )
    np.testing.assert_array_equal(curvature_weights(table, shape), table)
    for invalid in (-1, np.inf, np.nan, 1j, profile + 1j, table.astype(complex)):
        with pytest.raises(ValueError, match="Curvature row weights"):
            curvature_weights(invalid, shape)
    for invalid in (profile[:, None], table[0], table[:, :1], profile[:1]):
        with pytest.raises(ValueError, match="shape"):
            curvature_weights(invalid, shape)


@pytest.mark.verification
@pytest.mark.parametrize("ky", [1e-5, 1e-6])
def test_projected_curvature_long_wavelength(ky):
    """Measure the energy root on the mass-scaled Ampère direction."""
    geom, params, _, _ = _case("adiabatic_em", box=False, compute=stage_coefficients)
    geom = dict(geom, krho=jnp.array([ky]))
    pre = stage_coefficients(geom, params, curvature_weight=1)
    factors = pre.sbp.projected
    direction = np.sqrt(pre.sbp.mass) * pre.fields.g2f_factor
    compact = np.einsum("vd,vmsxy->dmsxy", factors.profile, direction)
    m = np.einsum("dmrsxy,dmsxy->rsxy", factors.basis[0], compact)
    ratio = np.asarray(pre.fields.kperp_sq).reshape(m.shape[1:]) / pre.fields.apar_diag
    assert 0 < ratio.min() <= ratio.max() < 1e-7
    np.testing.assert_allclose(np.linalg.norm(m, axis=0), np.linalg.norm(direction, axis=(0, 1)))
    for matrix, scale in ((factors.root, np.sqrt(ratio)), (factors.inverse, 1 / np.sqrt(ratio))):
        mapped = np.einsum("ij...,j...->i...", matrix, m)
        np.testing.assert_allclose(
            np.linalg.norm(mapped, axis=0), scale * np.linalg.norm(m, axis=0), rtol=2e-13
        )


@pytest.mark.verification
@pytest.mark.parametrize("ns", [8, 16])
def test_projected_curvature_slab(ns):
    from verification.orbit_theory import characteristics
    from verification.sbp_slab import slab

    geom, params = slab(ns, kx=0.3, mass_ratio=0.04)
    params = replace(params, sbp_damping="curvature", drive_scale=1)
    pre = stage_coefficients(geom, params)
    factors = stage_coefficients(geom, params, curvature_weight=1.0).sbp.projected
    profile = np.exp(2j * np.pi * np.arange(ns) / ns)
    symbol = -((2 * np.sin(np.pi / ns)) ** 4)
    for _, polarization, _, _ in characteristics(
        0.3, 0.04, params.beta, np.asarray(geom["mugr"]), np.asarray(geom["intmu"])
    ):
        g = jnp.zeros_like(_state(pre)).at[..., 2, 0].set(polarization[..., None] * profile)
        expected = symbol * g / pre.sbp.norm
        rate, tangent = jax.jvp(lambda x: curvature_rate(x, pre.sbp, factors), (g,), (1j * g,))
        _assert_close(rate, expected, 2e-12)
        _assert_close(tangent, 1j * expected, 2e-12)


@pytest.mark.parametrize("model", ["adiabatic", "compressive"])
def test_projected_curvature_ky_slice(model):
    geom, params, _, _ = _case(model, compute=stage_coefficients)
    params = replace(params, idisp=1, drive_scale=1)
    weight = _mode_weights((8, 5, 3))
    pre = stage_coefficients(geom, params, curvature_weight=weight)
    assert pre.sbp.curvature_rows is pre.sbp.speed_v is None
    assert (pre.sbp.skin_damping is not None) == params.physics.nlapar
    g = _state(pre)
    full = create_ops(pre, params).linear_stage(g, geom, params)[0]
    _check_stage_slices(geom, params, pre, g, full)


@pytest.mark.parametrize("adaptive", [False, True])
def test_projected_curvature_solver(adaptive):
    """Compare two carried RK4 steps to physical stages plus standalone damping on g."""
    geom, params, _, _ = _case("compressive", compute=stage_coefficients)
    params = replace(params, idisp=1, drive_scale=1, adaptive_dt=adaptive, naverage=10)
    weight = np.linspace(0.05, 0.4, len(geom["ints"]))
    solver = prepare_solver(geom, params, curvature_weight=weight)
    assert "Projected curvature" in str(solver.plan)
    initial = solver.initialize()
    g = _state(solver.pre)
    result = solver.run(initial._replace(df=g), steps=2, return_dt_info=True)
    assert 0 < solver.pre.linear_dt_limit < np.inf
    ceiling = min(params.dt, estimate_linear_timestep(solver.pre, params))
    steps = result.dt_info["dt_used"]
    if adaptive:
        assert np.all((steps > 0) & (steps <= ceiling))
        assert np.all(result.dt_info["dt_edge"] > 0)
    else:
        np.testing.assert_array_equal(steps, [ceiling, ceiling])
    base = replace(params, sbp_disp=0)
    pre = stage_coefficients(solver.geometry, base)
    ops = create_ops(pre, base)

    @jax.jit
    def slope(x):
        physical = _direct_stage(x, solver.geometry, base, pre, ops)[0]
        return physical + curvature_rate(x, pre.sbp, solver.pre.sbp.projected)

    for dt in steps:
        k1 = slope(g)
        k2 = slope(g + 0.5 * dt * k1)
        k3 = slope(g + 0.5 * dt * k2)
        k4 = slope(g + dt * k3)
        g = g + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    _assert_close(result.state.df, g, 2e-13)
    _assert_close(result.phi, ops.compute_fields(g, solver.geometry, base)[0], 2e-12)


def test_projected_curvature_selection():
    geom, params, _, _ = _case("kinetic", compute=stage_coefficients)
    for backend in ("cuda", "auto"):
        pre = stage_coefficients(geom, replace(params, backend=backend), curvature_weight=0.1)
        assert pre.sbp.projected is not None
    for other in (
        replace(params, sbp_damping="upwind"),
        replace(params, parallel_closure="native", sbp_disp=None),
    ):
        with pytest.raises(ValueError, match="curvature_weight"):
            stage_coefficients(geom, other, curvature_weight=0.1)
