"""Signed fluxes of prescribed real waves in species thermal units."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gyaradax.diagnostics.fluxes import calculate_em_fluxes, calculate_fluxes_kinetic
from gyaradax.operators.precompute import stage_coefficients
from verification.coupling import SPECIES, kinetic_slab, potential_factors

pytestmark = pytest.mark.verification

SLOPE = 0.6


def _measure(g, p, pre, f, field, reduce):
    """Keep the two magnetic channels separate to catch cancellation errors."""
    es = calculate_fluxes_kinetic(g, f, field, reduce=reduce, pre=pre)

    def magnetic(a, b):
        return calculate_em_fluxes(g, f, a, p, b, pre, reduce=reduce)

    a, b = magnetic(field, None), magnetic(None, field)
    assert_allclose(magnetic(field, field), a + b, atol=2e-14, rtol=2e-13)
    return np.asarray([es, a, b])


def _launch(g, modes):
    v = np.asarray(g["vpgr"])[:, None]
    y = 2 * np.asarray(g["mugr"])
    f0 = (1 + SLOPE * v) * np.exp(-(v**2) - y) / np.pi**1.5
    field = np.zeros((8, 3, 3), complex)
    phase = np.zeros_like(field)
    for x, iy, amplitude, alpha in modes:
        field[:, x + 1, iy] = amplitude / 2
        phase[:, x + 1, iy] = np.exp(1j * alpha)
    f = f0[..., None, None, None] * field * phase
    return jnp.asarray(np.stack([f, f])), jnp.asarray(field)


def _real_space(g, modes):
    # Reconstruct real cosines. Averaging over the torus includes both conjugates
    # without using the solver's one-sided Fourier weights or complex product.
    theta = 2 * np.pi * np.arange(11) / 11
    v = np.asarray(g["vpgr"])[:, None]
    y = 2 * np.asarray(g["mugr"])
    weight = np.outer(g["intvp"], g["intmu"]) * (1 + SLOPE * v) * np.exp(-(v**2) - y) / np.pi**1.5
    lever = float(g["signB"]) * np.average(g["rfun"] * g["bt_frac"], weights=g["ints"])
    moments = np.stack(np.broadcast_arrays(1, v**2 + y, v * lever))
    waves = [x * theta[:, None] + iy * theta for x, iy, *_ in modes]
    density = sum(a * np.cos(w + alpha) for w, (_, _, a, alpha) in zip(waves, modes))
    reference = np.zeros((3, 2, 3, 3, 3))
    for w, (x, iy, a, _) in zip(waves, modes):
        ky = 0.4 * iy
        # efun=-1, radial speed = -d_y chi.
        speed = ky * a * np.sin(w)
        chi = potential_factors(g, np.hypot(0.6 * x, ky))
        reference[..., x + 1, iy] = np.mean(density * speed) * np.einsum(
            "csvm,jvm,vm->csj", chi, moments, weight
        )
    return reference


def test_signed_fluxes():
    g, p = kinetic_slab(16, 8)
    g.update(signB=jnp.array(-1.0), ints=jnp.arange(1.0, 9.0))
    pre = stage_coefficients(g, p)
    modes = [(1, 1, 0.8, np.pi / 2), (-1, 2, 0.3, -np.pi / 2), (0, 1, 0.7, 0.0)]
    expected = _real_space(g, modes)
    assert np.min(np.abs(expected[..., 2, 1])) > 1e-4
    for amplitude, sign in ((1, 1), (2, 1), (1, -1)):
        f, field = _launch(g, modes)
        f = amplitude * (f if sign > 0 else f.conj())
        field = amplitude * field
        measured = _measure(g, p, pre, f, field, False)
        target = sign * amplitude**2 * expected
        print("flux max absolute residual", np.max(abs(measured - target)))
        assert_allclose(measured, target, atol=3e-14, rtol=3e-13)
        assert_allclose(
            _measure(g, p, pre, f, field, True), target.sum(axis=(-2, -1)), atol=3e-14, rtol=3e-13
        )


def _continuum():
    # k=(0.6,0.8), |k|=1. Integrate over v and y=v_perp^2 with Maxwellian weight.
    # <J0>=<y J1hat>=exp(-b), their y moments are (1-b) and (2-b) times this.
    rows = []
    for m, z, t in SPECIES:
        b = m * t / (4 * z**2)
        scale = -0.4 * np.exp(-b)
        rows.append(
            [
                scale * np.array([1, 1.5 - b, SLOPE / 2]),
                -2 * np.sqrt(t / m) * scale * np.array([SLOPE / 2, SLOPE * (1.25 - b / 2), 0.5]),
                t / z * scale * np.array([1, 2.5 - b, SLOPE / 2]),
            ]
        )
    return np.asarray(rows).transpose(1, 0, 2)


def test_maxwellian_flux_refinement():
    reference = _continuum()
    errors = []
    for n in (12, 24, 48):
        g, p = kinetic_slab(2 * n, n)
        g.update(rfun=jnp.ones(8), bt_frac=jnp.ones(8))
        pre = stage_coefficients(g, p)
        f, field = _launch(g, [(1, 2, 1.0, np.pi / 2)])
        result = _measure(g, p, pre, f, field, True)
        errors.append(abs(result / reference - 1))
        print("Maxwellian", n, "max relative error", errors[-1].max())
    # Midpoint quadrature is second order or better for each of the 18 integrals.
    assert np.all(np.asarray(errors[1:]) < 0.32 * np.asarray(errors[:-1]))
    assert errors[-1].max() < 0.002


def test_compression_requires_coupled_coefficients():
    from gyaradax.diagnostics.fluxes import get_integrals
    from gyaradax.operators.poisson import calculate_phi

    g, p = kinetic_slab(16, 8)
    p = replace(p, nlapar=False)
    f, _ = _launch(g, [(1, 1, 1.0, 0.0)])
    with pytest.raises(ValueError, match="electron model"):
        get_integrals(f[0], g, p)
    uncoupled = stage_coefficients(g, replace(p, nlbpar=False))
    for pre in (None, uncoupled):
        with pytest.raises(ValueError, match="B_parallel potential"):
            calculate_phi(g, f, p, pre)
        with pytest.raises(ValueError, match="B_parallel potential"):
            get_integrals(f, g, p, pre)


def test_compression_only_run_output(tmp_path):
    """The initial diagnostic and saved history must use the coupled field solve."""
    from gyaradax.diagnostics.fluxes import state_integrals
    from gyaradax.io.rundir import save_dumps
    from gyaradax.operators.fields import _compute_fields
    from gyaradax.solver.prepare import _initial_state
    from gyaradax.solver.rk4 import mode_amplitude

    g, p = kinetic_slab(16, 8)
    p = replace(p, nlapar=False)
    pre = stage_coefficients(g, p)
    f, _ = _launch(g, [(1, 1, 1.0, 0.0)])
    f = f.at[1].multiply(1j)
    phi, _, b = _compute_fields(f, g, p, pre)
    expected = calculate_em_fluxes(g, f, None, p, b, pre)
    assert np.max(abs(expected)) > 1e-5
    initial, flux = state_integrals(f, g, p, pre)
    with pytest.raises(ValueError, match="compression coefficients"):
        calculate_em_fluxes(g, f, None, p, b)
    _, state = _initial_state(f, g, p, pre)
    assert_allclose(state.window_start_amp, mode_amplitude(phi, g, p.norm_eps), rtol=2e-13)
    save_dumps(tmp_path, f, initial, flux, state, g, params=p, pre=pre, save_dumps=False)
    with np.load(tmp_path / "fluxes_em.npz") as data:
        assert_allclose(data["fluxes_em"][0], expected, atol=1e-14, rtol=2e-13)
    assert_allclose(initial, phi, atol=1e-14, rtol=2e-13)
    assert_allclose(flux, calculate_fluxes_kinetic(g, f, phi, pre=pre), atol=1e-14, rtol=2e-13)


def test_single_species_flutter_and_disabled_channels():
    g, p = kinetic_slab(16, 8)
    f, a = _launch(g, [(1, 1, 0.8, np.pi / 2)])
    expected = _real_space(g, [(1, 1, 0.8, np.pi / 2)])[1, 1]
    # isolate the species with non-unit thermal speed in the 5D flutter path
    keys = ("de", "mas", "tmp", "vthrat", "signz", "rlt", "rln")
    single = replace(
        p,
        adiabatic_electrons=True,
        nlbpar=False,
        **{key: getattr(p.physics, key)[1] for key in keys},
    )
    for reduce in (False, True):
        got = calculate_em_fluxes(g, f[1], a, single, reduce=reduce)
        target = expected.sum(axis=(-2, -1)) if reduce else expected
        assert_allclose(got, target, atol=3e-14, rtol=3e-13)
        empty = calculate_em_fluxes(g, f, None, params=p, reduce=reduce)
        assert_allclose(empty, np.zeros((2, *target.shape)), atol=0)
        empty = calculate_em_fluxes(g, f[1], None, single, reduce=reduce)
        assert_allclose(empty, np.zeros_like(target), atol=0)
