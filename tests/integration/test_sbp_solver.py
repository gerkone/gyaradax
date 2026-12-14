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
from gyaradax.operators.ampere import calculate_apar
from gyaradax.operators.fields import g_to_f, sbp_carry, sbp_projected_carry, sbp_stage_fields
from gyaradax.operators.poisson import calculate_phi, parallel_moment, phi_from_moment
from gyaradax.operators.precompute import (
    _linear_coefficients,
    linear_precompute,
    stage_coefficients,
)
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
from gyaradax.solver.cfl import estimate_linear_timestep, estimate_timestep
from gyaradax.solver.krylov import slice_ky_geometry
from gyaradax.solver.prepare import gk_init
from gyaradax.solver.rk4 import gksolve, gkstep_single
from tests.support.cases import config_path
from tests.support.sbp import _assert_close, _case, _grid_case, _state, quadrature_id

SCHEMES = ("sbp_4_1", "sbp_4_2")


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
    phi, apar, bpar = ops.compute_fields(g, geom, params, pre)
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
    p_sample = replace(params, parallel_closure="native")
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
    trace = (
        np.array([3, -1]) / 2
        if params.parallel_closure == SCHEMES[0]
        else np.array([15, -10, 3]) / 8
    )
    face_power = curvature_power = 0.0
    kappa_ds = np.asarray(m * params.disp_par * pre.species.abs_dum2_par / 12)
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
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("model", ["adiabatic", "kinetic", "bpar_only", "compressive"])
@pytest.mark.parametrize("geom_type", ["circ", "miller"])
@pytest.mark.parametrize(
    "nvpar,quadrature", [(4, None), (9, None), (9, "balanced")], ids=quadrature_id
)
def test_face_reduction(scheme, model, geom_type, nvpar, quadrature):
    """Compare every factored face with the full characteristic eigensolve."""
    shape = {"kappa": 1.45, "delta": 0.22} if geom_type == "miller" else {}
    geom, params, pre, _ = _grid_case(
        scheme, model, nvpar, quadrature, nmu=4, geom_type=geom_type, **shape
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
@pytest.mark.parametrize("scheme", ["sbp_4_2", "sbp_4_2_linked"])
def test_ky_slice_streaming(scheme, model, nvpar, quadrature):
    """Each per-ky slice applies the same streaming and SATs as the full operator."""
    _, _, pre, _ = _grid_case(scheme, model, nvpar, quadrature, nmu=4)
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


@pytest.mark.parametrize(
    "scheme,model,ns",
    [("sbp_4_1", "adiabatic", 16), ("sbp_4_2", "kinetic", 18), ("sbp_4_2_linked", "kinetic", 18)],
)
def test_direct_stencil_and_stage_transpose(scheme, model, ns):
    """Check interior taps and the reverse derivative of the complete linear stage."""
    geom, params, pre, ops = _case(scheme, model, ns=ns, compute=stage_coefficients)
    g = _state(pre)
    sbp = pre.sbp
    width = 2 if scheme == "sbp_4_1" else 4
    interior = slice(width, ns - width)
    reference = (
        g[..., :-4, :, :] - 8 * g[..., 1:-3, :, :] + 8 * g[..., 3:-1, :, :] - g[..., 4:, :, :]
    ) / (12 * pre.grid.sgr_dist)
    np.testing.assert_allclose(
        _derivative(g, sbp)[..., interior, :, :],
        reference[..., width - 2 : ns - width - 2, :, :],
        rtol=2e-13,
        atol=2e-14,
    )

    def stage(x):
        return ops.linear_stage(x, geom, params, pre)[0]

    direction = jnp.roll(g, 1, axis=-3) * (0.25 + 0.75j)
    grad = jax.jit(jax.grad(lambda x: jnp.vdot(g, stage(x)).real))(g)
    expected = jnp.vdot(g, stage(direction)).real
    np.testing.assert_allclose(jnp.sum(grad * direction).real, expected, rtol=2e-12, atol=2e-13)


@pytest.mark.verification
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize(
    "model", ["kinetic", "em", "bpar_only", "compressive", "adiabatic", "adiabatic_em"]
)
def test_full_box_work(scheme, model):
    _check_box_work(*_case(scheme, model))


@pytest.mark.verification
@pytest.mark.parametrize(
    "scheme,model,nvpar,quadrature",
    [
        ("sbp_4_1", "compressive", 9, None),
        ("sbp_4_2", "adiabatic_em", 9, None),
        ("sbp_4_2", "kinetic", 9, "one-sided"),
        ("sbp_4_1", "em", 9, "balanced"),
    ],
    ids=quadrature_id,
)
def test_box_work_velocity_grids(scheme, model, nvpar, quadrature):
    """Energy balance with even/odd faces on odd grids and general faces on unpaired grids."""
    _check_box_work(*_grid_case(scheme, model, nvpar, quadrature))


def _check_box_work(geom, params, pre, ops):
    g = _state(pre)
    f, h, (phi, apar, bpar) = _stage(g, geom, params, pre, ops)
    # In particular this tests K^-1 on each active adiabatic zonal line.
    recovered = h - pre.sbp.maxwell * _project(parallel_moment(h, pre.fields.field_vp), pre)
    np.testing.assert_allclose(recovered, f, rtol=2e-13, atol=1e-14)
    if params.adiabatic_electrons:
        np.testing.assert_array_equal(pre.geom_tensors.ints.ravel(), geom["ints"])
        a = pre.sbp.norm.ravel() / (geom["bn"] * abs(geom["ffun"]))
        np.testing.assert_allclose(pre.fields.phi_ints.ravel(), a / a.sum(), rtol=3e-15)
    nopen = np.sum(np.asarray(geom["ixplus"]) < 0) + np.sum(np.asarray(geom["ixminus"]) < 0)
    assert pre.sbp.mu_basis.shape[0] == nopen
    assert np.any(np.asarray(geom["ixplus"])[:, 1:] >= 0)
    rhs = ops.linear_rhs(f, phi, geom, params, pre, apar=apar, bpar=bpar)
    nl = ops.nonlinear_term_iii(g, phi, geom, apar=apar, bpar=bpar)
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
@pytest.mark.parametrize("scheme,ns,order", [("sbp_4_1", 5, 1), ("sbp_4_2", 8, 2)])
def test_sbp_identity_and_cycle_skewness(scheme, ns, order):
    """Verify exact SBP identity, boundary polynomial accuracy, and linked-cycle skewness."""
    _, _, pre, _ = _case(scheme, "adiabatic", ns=ns, signB=-1.0)
    sbp = pre.sbp
    norm = np.asarray(sbp.norm).ravel()
    ds = float(pre.grid.sgr_dist)
    np.testing.assert_allclose(norm, block_weights(scheme, ns) * ds, rtol=1e-14)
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
    _, _, pre_open, _ = _case(scheme, "compressive", box=False, ns=max(ns, 10))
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
@pytest.mark.parametrize("scheme", SCHEMES)
def test_adiabatic_electron_temperature_work(scheme):
    """Exact K^-1 and free-energy balance hold when adiabatic electrons have tmp_e != tmp."""
    geom, params, _, _ = _case(scheme, "adiabatic")
    params = replace(params, tmp_e=2.5, de_e=1.0)
    pre = linear_precompute(geom, params)
    ops = create_ops(pre, params)
    g = _state(pre)
    f, h, (phi, apar, bpar) = _stage(g, geom, params, pre, ops)
    recovered = h - pre.sbp.maxwell * _project(parallel_moment(h, pre.fields.field_vp), pre)
    np.testing.assert_allclose(recovered, f, rtol=2e-13, atol=1e-14)
    rhs = ops.linear_rhs(f, phi, geom, params, pre, apar=apar, bpar=bpar)
    metric = pre.sbp.mass * pre.sbp.norm * np.where(geom["krho"] == 0, 1, 2)
    work = np.vdot(h, metric * rhs).real
    face, square = _box_losses(f, h, geom, params, pre)
    np.testing.assert_allclose(work, -face - square, rtol=5e-14)


def test_guards():
    with pytest.raises(ValueError, match="parallel_closure"):
        GKParams(parallel_closure="unknown")
    for scheme, ns in zip(SCHEMES, (4, 7)):
        with pytest.raises(ValueError, match="ns >="):
            _case(scheme, "adiabatic", ns=ns, signB=-1.0)
    geom, params, pre, _ = _case(SCHEMES[0], "adiabatic")
    with pytest.raises(NotImplementedError, match="multi-GPU"):
        linear_precompute(geom, replace(params, n_gpus_vp=2))
    with pytest.raises(NotImplementedError, match="multi-GPU"):
        JAXOps(pre, mesh=object())


@pytest.mark.parametrize("defect", ["reciprocity", "cell"])
def test_metric_validation(defect):
    geom, params, pre, _ = _case(SCHEMES[0], "kinetic", box=False)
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
    "scheme,shat,ix,em",
    [("sbp_4_2", 3.0, 7, False), ("sbp_4_1", 4.0, 0, True)],
    ids=["sbp42-shear3-es", "sbp41-shear4-em"],
)
@pytest.mark.parametrize("cell_only", [False, True], ids=("faces", "cells"))
def test_high_shear_open_block_rollout(scheme, shat, ix, em, cell_only):
    """Isolate a failing (kx, ky) from the 65 x 16 high-shear box at its original resolution."""
    dky = 1.4 / 15
    geom = compute_geometry(
        q=1.5, shat=shat, eps=0.18, ns=16, nkx=1, nky=1, nvpar=8, nmu=4, krhomax=14 * dky
    )
    kx = (ix - 32) * 1.5 * shat * dky / (0.18 * 5 * geom["kthnorm"])
    geom.update(kxrh=jnp.array([kx]), kxmax=abs(kx))
    p = GKParams(
        parallel_closure=scheme,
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
@pytest.mark.parametrize("scheme,degree", [("sbp_4_1", 1), ("sbp_4_2", 2)])
def test_sampled_geometry_face_work(scheme, degree):
    """Manufacture exact face primitives, then probe the stage field solve there."""
    geom, params, _, _ = _case(scheme, "compressive")
    geom = {k: v for k, v in geom.items() if not k.startswith("face_")}

    def profile(s):
        x = s + 0.3 * s**degree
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
    rhs = ops.linear_rhs(f, phi, geom, params, pre, apar=apar, bpar=bpar)
    metric = pre.sbp.mass * pre.sbp.norm * geom["parseval"]
    reference = {**geom, **{"face_" + k: v for k, v in exact.items()}}
    face, square = _box_losses(f, h, reference, params, pre)
    assert face > 0 and square > 0
    np.testing.assert_allclose(np.vdot(h, metric * rhs).real, -face - square, rtol=5e-14)


def test_geom_dat_slab_open_faces():
    path = Path(__file__).resolve().parents[1] / "data/gkw_cases/slab_itg/input.dat"
    geom = geometry_from_geom_dat_and_input(str(path))
    params = GKParams(parallel_closure="sbp_4_2", dt=1e-4, mixed_precision=False)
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
    geom, params, _, _ = _case(SCHEMES[0], "adiabatic")
    # Keep F_M fixed while changing units so the stage's absolute surface
    # floor engages on an otherwise well-conditioned active radial harmonic.
    params = replace(params, de=1e16, dgrid=1e16)
    pre = linear_precompute(geom, params)
    ops = create_ops(pre, params)
    g = _state(pre)
    f, h, (phi, _, _) = _stage(g, geom, params, pre, ops)
    np.testing.assert_allclose(calculate_phi(geom, f, params, pre), phi, atol=1e-14)
    recovered = h - pre.sbp.maxwell * _project(parallel_moment(h, pre.fields.field_vp), pre)
    np.testing.assert_allclose(recovered, f, rtol=2e-13, atol=1e-14)


@pytest.mark.slow
@pytest.mark.parametrize(
    "scheme,damping",
    [("sbp_4_2", "curvature"), ("sbp_4_2_linked", "upwind"), ("sbp_4_2_linked", "curvature")],
)
def test_gksolve_rollout(scheme, damping):
    geom, params, pre, ops = _case(scheme, "compressive", damping=damping)
    _, geom, state = gk_init(geom, params)
    g = _state(pre)
    out, (phi, _), final = gksolve(g, geom, params, state, n_steps=3, pre=pre)
    assert int(final.step) == 3
    assert np.isfinite(out).all() and np.isfinite(phi).all()
    metric = pre.sbp.mass * pre.sbp.norm * np.where(geom["krho"] == 0, 1, 2)

    def energy(x):
        return np.vdot(x, metric * _stage(x, geom, params, pre, ops)[1]).real / 2

    assert 0 < energy(out) < energy(g)


@pytest.mark.slow
@pytest.mark.verification
def test_cfl_sbp_4_2_streaming_stability():
    """sbp_4_2 periodic/linked cycles need a tighter streaming CFL than native/sbp_4_1."""
    geom = compute_geometry(
        q=0.05, shat=0.0, eps=1e-3, ns=16, nkx=3, nky=1, nvpar=16, nmu=4, kxmax=0.1, krhomax=0.0
    )
    base = GKParams(
        adiabatic_electrons=True,
        non_linear=False,
        disp_par=1.0,
        disp_vp=0.0,
        disp_x=0.0,
        disp_y=0.0,
        drive_scale=0,
        mixed_precision=False,
        q=0.05,
        eps=1e-3,
        shat=0.0,
        dvp=float(geom["dvp"]),
        sgr_dist=float(geom["sgr_dist"]),
        kxmax=float(geom["kxmax"]),
        kymax=0.0,
    )
    dts = {}
    for closure in ("native", "sbp_4_1", "sbp_4_2"):
        p = replace(base, parallel_closure=closure)
        pre = linear_precompute(geom, p)
        dts[closure] = float(estimate_linear_timestep(pre, params=p))
    assert 0 < dts["sbp_4_2"] < min(dts["native"], dts["sbp_4_1"])

    # Periodic streaming-limited rollout must stay bounded at sbp_4_2's CFL step
    p42 = replace(base, parallel_closure="sbp_4_2", dt=dts["sbp_4_2"], naverage=10**8)
    pre42 = linear_precompute(geom, p42)
    _, geom_init, state = gk_init(geom, p42)
    g = _state(pre42)
    out, _, _ = gksolve(g, geom_init, p42, state, n_steps=80, pre=pre42)
    assert np.isfinite(out).all()
    assert float(np.linalg.norm(out)) <= float(np.linalg.norm(g)) * 1.05


@pytest.mark.verification
@pytest.mark.parametrize(
    "model,idisp,nvpar,asymmetric",
    [
        ("adiabatic", 2, 32, False),
        ("kinetic", -1, 32, False),
        ("compressive", 1, 32, False),
        ("adiabatic", 1, 9, False),
        ("adiabatic", 1, 9, True),
    ],
    ids=[
        "adiabatic-d2-v32",
        "kinetic-d-1-v32",
        "compressive-d1-v32",
        "adiabatic-d1-v9",
        "adiabatic-d1-v9-asymmetric",
    ],
)
def test_compact_moments(model, idisp, nvpar, asymmetric):
    """Check both contractions before any cancellation in the free-energy balance."""
    geom, params, _, _ = _case(
        "sbp_4_2",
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
    q, t, speed_q = sbp_moments(f, pre)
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
    standalone = ops.linear_rhs(f, phi, geom, params, pre, apar, bpar)
    np.testing.assert_allclose(ops.linear_stage(g, geom, params, pre)[0], standalone, rtol=2e-13)


@pytest.mark.verification
@pytest.mark.parametrize("scheme", (*SCHEMES, "sbp_4_2_linked"))
@pytest.mark.parametrize("idisp", [1, 2])
def test_combined_spatial_rate(scheme, idisp):
    """Compare every row with independent streaming, face and damping applications."""
    geom, params, _, _ = _case(scheme, "kinetic", ns=13, compute=stage_coefficients)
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
    for damping in (0.0, params.disp_par / 12):
        raw = damping * (sbp.speed_v if sbp.speed_v is not None else 1.0) * _curvature_rate(f, sbp)
        np.testing.assert_allclose(
            _spatial_rate(f, psi, sbp, damping), expected + raw, rtol=2e-12, atol=2e-13
        )


def _direct_stage(g, geom, params, pre, ops):
    """Stage slope and fields with every contraction taken on physical f."""
    apar = None
    if params.nlapar:
        apar = calculate_apar(geom, g[None] if g.ndim == 5 else g, params, pre)
    f = g_to_f(g, apar, params, pre)
    q = parallel_moment(f, pre.fields.field_vp)
    phi = phi_from_moment(q, f, params, pre)
    bpar = None
    if params.nlbpar:
        bpar = -jnp.sum(pre.fields.bpar_mu_weight * q, axis=(0, 1, 2)) / pre.fields.phi_diag
    rhs = ops.linear_rhs(f, phi, geom, params, pre, apar, bpar)
    if params.non_linear:
        rhs = rhs + ops.nonlinear_term_iii(g, phi, geom, apar=apar, bpar=bpar)
    return rhs, phi, apar


@pytest.mark.verification
@pytest.mark.parametrize(
    "scheme,model,nvpar,idisp",
    [
        ("sbp_4_1", "em", 9, 1),
        ("sbp_4_2", "compressive", 12, 1),
        ("sbp_4_2", "compressive", 11, 2),
        ("sbp_4_1", "adiabatic_em", 8, -1),
    ],
)
def test_em_skin_moments(scheme, model, nvpar, idisp):
    """Correct the contractions of g by M(K) A_parallel and compare with f directly."""
    geom, params, _, _ = _case(scheme, model, nvpar=nvpar, nmu=3, compute=stage_coefficients)
    params = replace(params, idisp=idisp, non_linear=False)
    pre = stage_coefficients(geom, params)
    ops = create_ops(pre, params)
    sbp = pre.sbp
    g = _state(pre)
    moments, (phi, apar, _) = sbp_stage_fields(g, params, pre)
    np.testing.assert_array_equal(
        apar, calculate_apar(geom, g[None] if g.ndim == 5 else g, params, pre)
    )
    f = g_to_f(g, apar, params, pre)
    direct = sbp_moments(f, pre)
    assert (direct[2] is None) == (abs(idisp) != 1) == (sbp.skin_speed_q is None)
    for corrected, expected in zip(moments, direct):
        if expected is not None:
            assert corrected.shape == expected.shape
            _assert_close(corrected, expected, 2e-15)
    assert sbp.skin_t.shape == moments[1].shape and not np.iscomplexobj(sbp.skin_t)
    # the odd adjoint correction survives where the even charge correction cancels.
    correction = np.linalg.norm(sbp.skin_t * apar) / np.linalg.norm(direct[1])
    assert correction > 1e-4

    rhs, direct_phi, _ = _direct_stage(g, geom, params, pre, ops)
    _assert_close(phi, direct_phi, 1e-14)
    slope = ops.linear_stage(g, geom, params, pre)[0]
    _assert_close(slope, rhs, 2e-13)
    uncorrected = replace(pre, sbp=replace(sbp, skin_t=jnp.zeros_like(sbp.skin_t)))
    wrong = ops.linear_stage(g, geom, params, uncorrected)[0]
    assert np.linalg.norm(wrong - rhs) > 1e-6 * np.linalg.norm(rhs)


@pytest.mark.parametrize("non_linear", [False, True], ids=("linear", "nonlinear"))
def test_em_rk_step_on_physical_f(non_linear):
    """One carried RK4 step against stages contracted on physical f."""
    geom, params, _, _ = _case("sbp_4_2", "compressive", compute=stage_coefficients)
    params = replace(params, non_linear=non_linear, naverage=10**8)
    _, geom, state = gk_init(geom, params)
    pre = linear_precompute(geom, params)
    ops = create_ops(pre, params)
    g = _state(pre)
    dt = jnp.asarray(params.dt)
    next_g, (phi, _), _ = jax.jit(
        lambda x: gkstep_single(x, geom, params, state, pre, ops, dt_override=dt)
    )(g)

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
    geom, params, pre, ops = _case("sbp_4_2", model, compute=stage_coefficients, damping=damping)
    g = _state(pre)
    full = ops.linear_stage(g, geom, params, pre)[0]
    assert pre.sbp.damping is SBPDamping(damping)
    sliced = jax.jit(slice_sbp_ky)
    for iky in range(g.shape[-1]):
        block = slice_ky_geometry(geom, iky)
        block.update(ixzero=pre.grid.ixzero, dvp=pre.grid.dvp, sgr_dist=pre.grid.sgr_dist)
        coeff = _linear_coefficients(block, params)
        coeff = replace(coeff, sbp=sliced(pre.sbp, iky))
        assert coeff.sbp.damping is pre.sbp.damping
        assert coeff.sbp.skin_t.shape[-1] == 1
        col = slice(iky, iky + 1)
        part = create_ops(coeff, params).linear_stage(g[..., col], block, params, coeff)[0]
        _assert_close(part, full[..., col], 1e-13)


@pytest.mark.parametrize(
    "scheme,model", [("sbp_4_1", "adiabatic"), ("sbp_4_2", "em"), ("sbp_4_1", "compressive")]
)
@pytest.mark.parametrize("nonlinear", [False, True], ids=("linear", "nonlinear"))
def test_sbp_scan_moments(scheme, model, nonlinear):
    """Restart from the stored distribution after every step, including normalization."""
    geom, params, _, _ = _case(scheme, model, compute=stage_coefficients)
    params = replace(params, non_linear=nonlinear, adaptive_dt=nonlinear, naverage=2)
    _, geom, state = gk_init(geom, params)
    pre = linear_precompute(geom, params)
    g = _state(pre)
    out, (phi, _), final, info = gksolve(g, geom, params, state, 3, pre, return_dt_info=True)
    if nonlinear and params.nlapar:
        # the scan seeds its first step from the carried contractions of g.
        ops = create_ops(pre, params)
        _, phi0, apar0 = _direct_stage(g, geom, params, pre, ops)
        dt0 = estimate_timestep(phi0, pre, params.dt, params, apar=apar0)
        np.testing.assert_allclose(info["dt_used"][0], dt0, rtol=1e-13)
    step = jax.jit(lambda x, s, dt: gkstep_single(x, geom, params, s, pre, dt_override=dt))
    for dt in info["dt_used"]:
        g, (restarted_phi, _), state = step(g, state, dt)
    np.testing.assert_allclose(out, g, rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(phi, restarted_phi, rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(final.last_growth_rate, state.last_growth_rate, atol=1e-10)
    np.testing.assert_allclose(final.accumulated_norm_factor, state.accumulated_norm_factor)


@pytest.mark.parametrize("model,idisp", [("kinetic", 2), ("compressive", 1)])
def test_sbp_projected_carry(model, idisp):
    """Projecting the origin changes just one column of the carried contractions."""
    geom, params, _, _ = _case("sbp_4_2", model, ns=9, nvpar=8, compute=stage_coefficients)
    params = replace(params, sbp_origin="constrained", idisp=idisp)
    pre = stage_coefficients(geom, params)
    origin = pre.sbp.origin
    ix, iy = origin.ix, origin.iy
    noise = np.random.default_rng(42).standard_normal(origin.fm.shape)
    g = _state(pre).at[..., ix, iy].set(origin.fm * noise)
    carry = sbp_carry(g, params, pre)
    projected = project_origin(g, params, origin)
    expected = sbp_carry(projected, params, pre)
    assert not np.array_equal(expected[0][0], carry[0][0])
    updated = jax.jit(sbp_projected_carry)(projected, params, pre, carry)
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
    geom, params, pre, ops = _grid_case(
        "sbp_4_2_linked", model, nvpar, quadrature, nmu=4, damping="upwind"
    )
    sbp = pre.sbp
    assert (sbp.volume_upwind.xee_tab is not None) == (quadrature is not None)
    assert sbp.volume_basis.shape[2] == (2 if params.nlbpar else 1)
    d = _third(_state(pre), sbp)
    actual = np.asarray(jax.jit(_upwind_flux)(d, sbp))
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
        return ops.linear_stage(u, geom, params, pre)[0]

    grad = jax.jit(jax.grad(lambda u: jnp.vdot(g, stage(u)).real))(g)
    np.testing.assert_allclose(
        jnp.sum(grad * direction).real, jnp.vdot(g, stage(direction)).real, rtol=2e-12, atol=2e-13
    )


@pytest.mark.verification
@pytest.mark.parametrize("model", ["kinetic", "compressive"])
@pytest.mark.parametrize("scheme", ["sbp_4_2", "sbp_4_2_linked"])
def test_upwind_dense_work(model, scheme):
    """Probe the actual cell field maps and enumerate complete windows independently."""
    geo, p, base, ops = _case(scheme, model, signB=-1.0, compute=stage_coefficients)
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
    rhs = up.linear_stage(g, geo, p, pre)[0]
    zero = replace(p, sbp_damping="curvature", disp_par=0.0)
    undamped = ops.linear_stage(g, geo, zero, base)[0]
    work = np.vdot(h * s.mass * s.norm, rhs - undamped).real
    np.testing.assert_allclose(work, -p.disp_par * loss, rtol=2e-12)


def test_upwind_selection(tmp_path, monkeypatch):
    cfg = Path(config_path("adiabatic/linear/itg_flat_density.yaml"))
    path = tmp_path / "upwind.yaml"
    path.write_text(
        cfg.read_text().replace(
            "solver:\n", "solver:\n  parallel_closure: sbp_4_2_linked\n  sbp_damping: upwind\n", 1
        )
    )
    assert gkparams_from_config(load_config(path), backend="jax").sbp_damping == "upwind"
    p = gkparams_from_runtime({"parallel_closure": "sbp_4_2", "sbp_damping": "upwind"})
    assert p.sbp_damping == "upwind"
    for backend in ("auto", "cuda"):
        assert replace(p, backend=backend).backend == backend
        assert gkparams_from_config(load_config(path), backend=backend).backend == backend
    assert GKParams().sbp_damping == "curvature"
    _, params, pre, _ = _case(
        "sbp_4_2_linked", "adiabatic", damping="upwind", compute=stage_coefficients
    )
    assert isinstance(pre.sbp, SBPCoefficients)
    assert pre.sbp.damping is SBPDamping.UPWIND
    assert pre.sbp.curvature_rows is None
    monkeypatch.setattr("gyaradax.backends.devices", lambda: jax.devices("cpu"))
    assert isinstance(create_ops(pre, replace(params, backend="auto")), JAXOps)


@pytest.mark.parametrize("model", ["kinetic", "compressive"])
def test_upwind_constrained_landau(model):
    """Changing the volume stabilizer leaves the projected collisional origin unchanged."""
    geom, params, _, _ = _case("sbp_4_2_linked", model, ns=9, nvpar=8, compute=stage_coefficients)
    params = replace(
        params, sbp_origin="constrained", collisions=True, coll_freq_override=True, coll_freq=0.002
    )
    base = stage_coefficients(geom, params)
    origin = base.sbp.origin
    ix, iy = origin.ix, origin.iy
    noise = np.random.default_rng(42).standard_normal(origin.fm.shape)
    state = _state(base).at[..., ix, iy].set(origin.fm * noise)
    g = project_origin(state, params, origin)
    ref = create_ops(base, params).linear_stage(g, geom, params, base)[0]
    upwind = replace(params, sbp_damping="upwind")
    pre = stage_coefficients(geom, upwind)
    rhs = create_ops(pre, upwind).linear_stage(g, geom, upwind, pre)[0]
    assert np.any(ref[..., ix, iy])
    np.testing.assert_array_equal(rhs[..., ix, iy], ref[..., ix, iy])
    assert np.linalg.norm(rhs - ref) > 0
