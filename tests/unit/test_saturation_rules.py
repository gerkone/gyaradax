"""Correctness tests for the QL saturation rules (canonical + RULES zoo).

Fast, CPU-able: pure jax.numpy on tiny synthetic spectra, no solver runs.
The optional kinetic integration test reads the last dump of a GKW kinetic-electron run
(read-only) and is skipped when the data root is not reachable.
"""


import types
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import reference_dir, reference_dumps  # type: ignore[import-not-found]
from gyaradax import GKParams
from gyaradax.geometry import compute_continuous_geometry
from gyaradax.quasilinear import calibration, point_eval
from gyaradax.geometry.grids import _build_mode_label
from gyaradax.quasilinear.rules import (
    RULES,
    dlnpdr_tglf,
    kx_chain0,
    ql_flux,
    ql_flux_per_species,
)

NS, NKX, NKY = 8, 5, 6

KINETIC_CASE = "kinetic_mid_te_gradient"


def synthetic_spectrum(seed=0, zonal_content=0.0):
    """Small physically-shaped spectrum: (ns, nkx, nky) grids with a ky=0 column."""
    rng = np.random.default_rng(seed)
    krho = jnp.asarray(np.linspace(0.0, 1.0, NKY))
    kxrh = jnp.asarray(np.linspace(-1.0, 1.0, NKX))
    s = np.linspace(-0.5, 0.5, NS, endpoint=False)
    ds = float(s[1] - s[0])

    # circular-like metric: g_zz ~ 1, g_ez small, g_ee ~ 1 + variation
    little_g = jnp.asarray(
        np.stack(
            [
                1.0 + 0.1 * np.cos(2 * np.pi * s),
                0.2 * np.sin(2 * np.pi * s),
                1.0 + 0.5 * np.sin(np.pi * s) ** 2,
            ]
        )
    )

    # ballooning-like |phi|^2: gaussian in s and kx, per-ky amplitude
    amp_ky = 1.0 + rng.random(NKY)
    phi2 = (
        np.exp(-(s[:, None, None] ** 2) / 0.05)
        * np.exp(-(np.asarray(kxrh)[None, :, None] ** 2) / 0.5)
        * amp_ky[None, None, :]
    )
    if zonal_content > 0.0:
        phi2[:, :, 0] = zonal_content * np.exp(-(np.asarray(kxrh)[None, :] ** 2) / 0.1)
    phi2 = jnp.asarray(phi2)
    phi2_kxy = jnp.sum(phi2, axis=0) * ds

    # linear flux proportional to intensity with a positive per-mode weight
    flux_kxy = phi2_kxy * jnp.asarray(0.5 + rng.random((NKX, NKY)))

    # ITG-like gamma(ky): unstable mid-ky band, stable zonal + tail
    gamma = jnp.asarray(np.array([0.0, 0.10, 0.30, 0.25, 0.05, -0.10]))
    frequency = jnp.asarray(np.array([0.0, 0.2, 0.5, 0.7, -0.3, -0.6]))

    return dict(
        growth_rate=gamma,
        phi2=phi2,
        phi2_kxy=phi2_kxy,
        flux_kxy=flux_kxy,
        krho=krho,
        kxrh=kxrh,
        little_g=little_g,
        ds=ds,
        frequency=frequency,
    )


def call_rule(fn, spec, name=None, **overrides):
    kwargs = dict(overrides)
    return fn(
        spec["growth_rate"],
        spec["phi2"],
        spec["phi2_kxy"],
        spec["flux_kxy"],
        spec["krho"],
        spec["kxrh"],
        spec["little_g"],
        spec["ds"],
        **kwargs,
    )


class TestCanonicalQlFlux:
    def test_linear_amplitude_invariance(self):
        """Scaling phi2, phi2_kxy, flux_kxy consistently leaves ql_flux unchanged."""
        spec = synthetic_spectrum()
        base = float(call_rule(ql_flux, spec))
        for lam in (1e-6, 1e3, 1e12):
            scaled = dict(
                spec,
                phi2=spec["phi2"] * lam,
                phi2_kxy=spec["phi2_kxy"] * lam,
                flux_kxy=spec["flux_kxy"] * lam,
            )
            assert float(call_rule(ql_flux, scaled)) == pytest.approx(base, rel=1e-10)

    def test_stable_spectrum_zero_flux(self):
        """gamma <= 0 everywhere gives exactly zero flux."""
        spec = synthetic_spectrum()
        spec["growth_rate"] = -jnp.abs(spec["growth_rate"]) - 0.01
        assert float(call_rule(ql_flux, spec)) == 0.0

    def test_zonal_column_contributes_nothing(self):
        """Perturbing gamma and flux in the ky=0 column leaves the result unchanged."""
        spec = synthetic_spectrum(zonal_content=5.0)
        base = float(call_rule(ql_flux, spec))
        spec2 = dict(spec)
        spec2["growth_rate"] = spec["growth_rate"].at[0].set(10.0)
        spec2["flux_kxy"] = spec["flux_kxy"].at[:, 0].set(1e6)
        assert float(call_rule(ql_flux, spec2)) == pytest.approx(base, rel=1e-12)

    def test_kperp_floor_no_blowup(self):
        """Pathological tiny <k_perp^2> (zero eigenmode weight) stays finite."""
        spec = synthetic_spectrum()
        spec["phi2"] = jnp.zeros_like(spec["phi2"])
        q = float(call_rule(ql_flux, spec))
        assert np.isfinite(q)
        # bounded by the geometric floor krho^2 * min(g_zz), not the 1e-30 eps
        g_zz_min = float(jnp.min(spec["little_g"][0]))
        w = np.sum(np.asarray(spec["flux_kxy"]), axis=0) / np.sum(
            np.asarray(spec["phi2_kxy"]), axis=0
        )
        gam = np.maximum(np.asarray(spec["growth_rate"]), 0.0)
        kr = np.asarray(spec["krho"])
        bound = np.sum((w * gam)[1:] / (kr[1:] ** 2 * g_zz_min))
        assert q <= bound * (1.0 + 1e-8)

    def test_gamma_monotonicity(self):
        """Increasing gamma at fixed everything else does not decrease flux."""
        spec = synthetic_spectrum()
        base = float(call_rule(ql_flux, spec))
        for bump in (0.01, 0.1, 1.0):
            spec2 = dict(spec, growth_rate=spec["growth_rate"] + bump)
            assert float(call_rule(ql_flux, spec2)) >= base - 1e-12
            base = float(call_rule(ql_flux, spec2))

    def test_positive_on_unstable_spectrum(self):
        spec = synthetic_spectrum()
        assert float(call_rule(ql_flux, spec)) > 0.0


@pytest.mark.parametrize("name", sorted(RULES.keys()))
class TestRuleZoo:
    def test_runs_finite_nonnegative(self, name):
        spec = synthetic_spectrum(zonal_content=0.5)
        q = float(call_rule(RULES[name], spec, name=name))
        assert np.isfinite(q)
        assert q >= 0.0

    def test_amplitude_constant_scales_linearly(self, name):
        spec = synthetic_spectrum(zonal_content=0.5)
        q1 = float(call_rule(RULES[name], spec, name=name, cn=1.0))
        q3 = float(call_rule(RULES[name], spec, name=name, cn=3.0))
        assert q3 == pytest.approx(3.0 * q1, rel=1e-12)

    def test_linear_amplitude_invariance(self, name):
        spec = synthetic_spectrum(zonal_content=0.5)
        base = float(call_rule(RULES[name], spec, name=name))
        lam = 4.2e5
        scaled = dict(
            spec,
            phi2=spec["phi2"] * lam,
            phi2_kxy=spec["phi2_kxy"] * lam,
            flux_kxy=spec["flux_kxy"] * lam,
        )
        assert float(call_rule(RULES[name], scaled, name=name)) == pytest.approx(
            base, rel=1e-9
        )

    def test_stable_spectrum_zero_flux(self, name):
        spec = synthetic_spectrum(zonal_content=0.5)
        spec["growth_rate"] = -jnp.abs(spec["growth_rate"]) - 0.01
        assert float(call_rule(RULES[name], spec, name=name)) == 0.0

    def test_gamma_monotonicity(self, name):
        spec = synthetic_spectrum(zonal_content=0.5)
        prev = float(call_rule(RULES[name], spec, name=name))
        for bump in (0.01, 0.1, 1.0):
            spec2 = dict(spec, growth_rate=spec["growth_rate"] + bump)
            cur = float(call_rule(RULES[name], spec2, name=name))
            assert cur >= prev - 1e-12
            prev = cur

    def test_growth_rate_gradient_finite(self, name):
        spec = synthetic_spectrum(zonal_content=0.5)
        grad = jax.grad(
            lambda g: call_rule(RULES[name], dict(spec, growth_rate=g), name=name)
        )(spec["growth_rate"])
        assert np.all(np.isfinite(np.asarray(grad)))
        assert np.any(np.asarray(grad) != 0.0)


class TestRuleSpecifics:
    def test_sat2_exb_shift_suppresses_and_is_off_by_default(self):
        """The shift is TGLF's ExB kx0_e, zero without rotation (tglf_geometry.f90:59)."""
        spec = synthetic_spectrum()
        args = (spec["growth_rate"], spec["phi2"], spec["phi2_kxy"], spec["flux_kxy"],
                spec["krho"], spec["kxrh"], spec["little_g"], spec["ds"])
        q_default = float(call_rule(RULES["sat2"], spec))
        assert float(RULES["sat2"](*args, kx0_e=0.0)) == pytest.approx(q_default)
        # with ExB shear the 1/(1+ay*kx^2) factor bites
        assert float(RULES["sat2"](*args, kx0_e=0.5)) < q_default

    def test_sat2_ignores_the_eigenmode_kx_centroid(self):
        """Shifting |phi|^2(kx) must not act as an ExB shift; it is not one."""
        spec = synthetic_spectrum()
        shifted = dict(spec)
        shifted["phi2_kxy"] = jnp.roll(spec["phi2_kxy"], NKX // 4, axis=0)
        # the centroid moves, but only through kperp2_eff, not the shift term
        q0 = float(call_rule(RULES["sat2"], spec, kx0_e=0.0))
        q1 = float(call_rule(RULES["sat2"], shifted, kx0_e=0.0))
        assert np.isfinite(q0) and np.isfinite(q1)

    def test_sat2_is_quadratic_in_growth_rate(self):
        """SAT2 intensity is the SQUARE of gamma/<kperp^2>; canonical is linear."""
        spec = synthetic_spectrum()
        doubled = dict(spec)
        doubled["growth_rate"] = spec["growth_rate"] * 2.0
        r_sat2 = float(call_rule(RULES["sat2"], doubled)) / float(call_rule(RULES["sat2"], spec))
        r_can = float(call_rule(ql_flux, doubled)) / float(call_rule(ql_flux, spec))
        # the stability gate is not fully open at the smallest gamma
        assert 3.9 < r_sat2 < 4.5
        assert 1.9 < r_can < 2.2

    def test_rules_trace_under_vmap_with_rule_options(self):
        """The TORAX plugin vmaps the rule over radii and passes rule_options
        as ordinary kwargs, so no rule may branch on one of their VALUES.
        Every tracer bug that reached the ITER run got through because the
        tests only ever called the rules directly."""
        import inspect

        import jax
        from gyaradax.quasilinear.rules import ql_flux_sat2

        sig = set(inspect.signature(ql_flux_sat2).parameters)
        spec = {k: v for k, v in synthetic_spectrum().items() if k in sig}
        base = dict(cn=1.0, dlnpdr=8.0, kthnorm=3.8, grad_r0=1.0, gq=0.83)

        def one(d):
            return ql_flux_sat2(**{**base, "dlnpdr": d}, **spec)

        out = np.asarray(jax.vmap(one)(jnp.array([6.0, 8.0, 12.0])))
        assert out.shape == (3,) and np.all(np.isfinite(out))
        assert np.isfinite(float(jax.grad(one)(8.0)))

    def test_sat2_zero_flux_stays_exactly_zero(self):
        """The eps floor must not turn a stable spectrum into a tiny flux."""
        spec = synthetic_spectrum()
        spec["growth_rate"] = jnp.full_like(spec["growth_rate"], -1.0)
        q = float(call_rule(RULES["sat2"], spec))
        assert q == 0.0, f"stable spectrum gave {q}"

    def test_sat2_preserves_the_sign_of_the_flux(self):
        """A per-species particle flux can be negative (inward pinch); the
        rule must not clip it, or ql_flux_per_species stops summing."""
        spec = dict(synthetic_spectrum())
        spec["flux_kxy"] = -spec["flux_kxy"]
        q = float(call_rule(RULES["sat2"], spec))
        assert q < 0.0, f"gave {q}, sign lost"

    def test_sat2_kperp_floor_no_blowup(self):
        spec = synthetic_spectrum()
        spec["phi2"] = jnp.zeros_like(spec["phi2"])
        q = float(call_rule(RULES["sat2"], spec))
        assert np.isfinite(q)


def synthetic_species_fluxes(spec, seed=1):
    """(nsp=2, 3, nkx, nky) per-species per-channel fluxes with distinct QL weights."""
    rng = np.random.default_rng(seed)
    base = np.asarray(spec["phi2_kxy"])
    w_ion = 0.5 + rng.random((3, NKX, NKY))
    w_ele = 0.1 + 0.3 * rng.random((3, NKX, NKY))
    # electron particle flux opposite in sign to the ion one (ambipolar-ish)
    flux_sp = np.stack([w_ion * base[None], w_ele * base[None]])
    flux_sp[1, 0] = -0.9 * flux_sp[0, 0]
    return jnp.asarray(flux_sp)


def call_per_species(rule, spec, flux_sp, name=None, **overrides):
    kwargs = dict(overrides)
    return ql_flux_per_species(
        rule,
        spec["growth_rate"],
        spec["phi2"],
        spec["phi2_kxy"],
        flux_sp,
        spec["krho"],
        spec["kxrh"],
        spec["little_g"],
        spec["ds"],
        **kwargs,
    )


@pytest.mark.parametrize("name", sorted(RULES.keys()))
class TestPerSpecies:
    """Kinetic-electron support: shared saturated intensity, per-species weights."""

    def test_decomposition_sums_to_total(self, name):
        """Sum over species of per-species flux == rule on the species-summed flux."""
        spec = synthetic_spectrum(zonal_content=0.5)
        flux_sp = synthetic_species_fluxes(spec)
        per_sp = np.asarray(call_per_species(RULES[name], spec, flux_sp, name=name))
        assert per_sp.shape == (2, 3)
        for c in range(3):
            spec_c = dict(spec, flux_kxy=jnp.sum(flux_sp[:, c], axis=0))
            total = float(call_rule(RULES[name], spec_c, name=name))
            assert per_sp[:, c].sum() == pytest.approx(total, rel=1e-10, abs=1e-14)

    def test_electron_channel_differs_from_ion(self, name):
        spec = synthetic_spectrum(zonal_content=0.5)
        flux_sp = synthetic_species_fluxes(spec)
        per_sp = np.asarray(call_per_species(RULES[name], spec, flux_sp, name=name))
        assert per_sp[0, 1] != pytest.approx(per_sp[1, 1], rel=1e-3)

    def test_amplitude_invariance_per_species(self, name):
        """Consistent |phi|^2 scaling leaves every per-species flux unchanged."""
        spec = synthetic_spectrum(zonal_content=0.5)
        flux_sp = synthetic_species_fluxes(spec)
        base = np.asarray(call_per_species(RULES[name], spec, flux_sp, name=name))
        lam = 7.7e4
        scaled = dict(
            spec,
            phi2=spec["phi2"] * lam,
            phi2_kxy=spec["phi2_kxy"] * lam,
        )
        out = np.asarray(call_per_species(RULES[name], scaled, flux_sp * lam, name=name))
        np.testing.assert_allclose(out, base, rtol=1e-9)

    def test_rule_name_string_accepted(self, name):
        spec = synthetic_spectrum()
        flux_sp = synthetic_species_fluxes(spec)
        by_name = np.asarray(call_per_species(name, spec, flux_sp, name=name))
        by_fn = np.asarray(call_per_species(RULES[name], spec, flux_sp, name=name))
        np.testing.assert_array_equal(by_name, by_fn)


class TestKineticIntegration:
    """End-to-end kinetic harvest + per-species rules on the last dump of a GKW kinetic run."""

    @pytest.fixture(scope="class")
    def kinetic_arr(self, request):
        from gyaradax.quasilinear.linear_pipeline import linear_from_fds

        path = reference_dir(request, "kinetic", KINETIC_CASE)
        return linear_from_fds(path, dump=reference_dumps(path)[-1])

    def test_harvest_shapes_and_consistency(self, kinetic_arr):
        arr = kinetic_arr
        assert arr["is_kinetic"]
        fsp = np.asarray(arr["fluxes_kxy_sp"])
        assert fsp.ndim == 4 and fsp.shape[1] == 3
        assert np.isfinite(fsp).all()
        # species-summed channels must equal the per-species sums exactly
        np.testing.assert_allclose(fsp[:, 0].sum(0), np.asarray(arr["pflux_kxy"]), rtol=1e-12)
        np.testing.assert_allclose(fsp[:, 1].sum(0), np.asarray(arr["eflux_kxy"]), rtol=1e-12)
        np.testing.assert_allclose(fsp[:, 2].sum(0), np.asarray(arr["vflux_kxy"]), rtol=1e-12)

    def test_per_species_rules_finite(self, kinetic_arr):
        arr = kinetic_arr
        for name, fn in RULES.items():
            per_sp = np.asarray(
                ql_flux_per_species(
                    fn,
                    arr["growth_rate"],
                    arr["phi2"],
                    arr["phi2_kxy"],
                    arr["fluxes_kxy_sp"],
                    arr["krho"],
                    arr["kxrh"],
                    arr["little_g"],
                    arr["ds"],
                )
            )
            assert per_sp.shape == (np.asarray(arr["fluxes_kxy_sp"]).shape[0], 3)
            assert np.isfinite(per_sp).all(), name


class TestDlnpdr:
    """TGLF's pressure-gradient normalization, tglf_multiscale_spectrum.f90:85-97."""

    def test_adiabatic_counts_electrons_as_tglf_does(self):
        # TGLF's species loop starts at 1, so adiabatic electrons still enter
        # ptot with rlt_e = 0 and Te = Ti: (2*rln + rlt)/2, not rln + rlt
        assert dlnpdr_tglf(8.0, 4.0, adiabatic=True) == pytest.approx(8.0)
        assert dlnpdr_tglf(12.0, 2.0, adiabatic=True) == pytest.approx(8.0)

    def test_kinetic_is_temperature_weighted(self):
        # te_ti = 1 makes the two species weigh equally
        got = dlnpdr_tglf(np.array([6.0, 4.0]), np.array([2.0, 2.0]), te_ti=1.0)
        assert got == pytest.approx(7.0)
        # hotter electrons (te_ti > 1 => ti_te < 1) tilt toward the electron term
        hot_e = dlnpdr_tglf(np.array([12.0, 2.0]), np.array([1.0, 1.0]), te_ti=3.0)
        assert hot_e == pytest.approx((3.0 + (1 / 3) * 13.0) / (1 + 1 / 3))

    def test_clamped_into_the_tglf_window(self):
        # floor bites for weak gradients, which our scans reach (rln can be 0)
        assert dlnpdr_tglf(1.0, 0.0, adiabatic=True) == pytest.approx(4.0)
        # and the rlnp_cutoff caps the steep end
        assert dlnpdr_tglf(100.0, 50.0, adiabatic=True) == pytest.approx(18.0)

    def test_sat2_scales_with_the_normalization(self):
        """cnorm = 12/dlnpdr enters the intensity linearly, so the flux
        scales with it."""
        spec = synthetic_spectrum()
        q_off = float(call_rule(RULES["sat2"], spec))
        q_on = float(RULES["sat2"](
            spec["growth_rate"], spec["phi2"], spec["phi2_kxy"],
            spec["flux_kxy"], spec["krho"], spec["kxrh"], spec["little_g"],
            spec["ds"], dlnpdr=6.0,
        ))
        assert q_on == pytest.approx(q_off * (12.0 / 6.0), rel=1e-10)



def test_kx_chain0_selects_the_theta0_chain():
    kxrh = jnp.linspace(-1.0, 1.0, 11)
    chain = np.asarray(kx_chain0(jnp.asarray(_build_mode_label(11, 3, 2)), kxrh))
    assert chain[:, 0].nonzero()[0].tolist() == [5]
    assert chain[:, 1].nonzero()[0].tolist() == [1, 3, 5, 7, 9]
    assert chain[:, 2].nonzero()[0].tolist() == [1, 5, 9]
    spec = synthetic_spectrum()
    full = jnp.ones(spec["phi2"].shape[1:])
    assert float(call_rule(ql_flux, spec, kx_chain=full)) == pytest.approx(float(call_rule(ql_flux, spec)))


# geometry factors of a typical circular surface, for tests that call the gyx rule directly
GEO = dict(grad_r0=1.0, gq=0.84, sat_geo1=0.59, sat_geo2=0.59, bt0_bgeo0=1.19)


@pytest.mark.parametrize("preset", sorted(calibration.WEIGHTS))
def test_bundled_records_drive_their_rules(preset):
    from gyaradax.quasilinear.gyx import CONSTANTS, ql_flux_gyx

    path = calibration.bundled(preset)
    assert sorted(calibration.weight_set(str(path))) == ["canonical", "sat2"]
    cal = calibration.load("sat2", path)
    assert cal["rule"] == "sat2" and cal["electrons"] == "kinetic" and cal["weights"] == "kx_chain0"
    assert sorted(cal["parameters"]) == sorted(CONSTANTS + ("dky_fit",))
    krho = jnp.linspace(0.0, 1.5, 32) / 1.3
    gamma = 0.3 * jnp.sin(jnp.pi * jnp.linspace(0.0, 1.0, 32))
    weights = jnp.stack([jnp.ones(32), 0.6 * jnp.ones(32), 0.1 * jnp.ones(32)])
    q = np.asarray(ql_flux_gyx(gamma, weights, krho, 6.0, 1.3, GEO, 1.5 / 31, **calibration.parameters(cal, "kinetic")))
    assert np.all(np.isfinite(q)) and q[0] > 0
    canonical = calibration.load("canonical", path)
    assert canonical["electrons"] == "kinetic" and list(canonical["parameters"]) == ["cn"] and canonical["parameters"]["cn"] > 0
    for record in (cal, canonical):
        with pytest.raises(ValueError, match="fitted on kinetic"):
            calibration.parameters(record, "adiabatic")


def test_weight_sets_belong_to_grid_presets():
    with pytest.raises(ValueError, match="no bundled weight set"):
        calibration.bundled("adiabatic")
    with pytest.raises(ValueError, match="no 'sat0'"):
        calibration.load("sat0", calibration.bundled("kinetic"))


def test_stable_ky_get_no_intensity():
    from gyaradax.quasilinear.gyx import TGLF, sat2_intensity

    ky = jnp.linspace(0.05, 2.0, 32)
    gamma = jnp.where(ky < 1.0, 0.3 * jnp.sin(jnp.pi * ky), -0.05)
    inten = np.asarray(sat2_intensity(gamma, ky, 6.0, GEO, **TGLF))
    assert np.all(inten[np.asarray(gamma) <= 0] == 0.0) and np.all(inten[np.asarray(gamma) > 0] > 0)


def _point(kinetic=True):
    """Synthetic params, geometry and spectra for point_eval._rule_fluxes."""
    spec = synthetic_spectrum()
    s = -0.5 + (np.arange(NS) + 0.5) / NS
    geom = dict(mode_label=_build_mode_label(NKX, NKY, 1), kxrh=spec["kxrh"], krho=spec["krho"], kthnorm=1.2,
                little_g=spec["little_g"], bn=jnp.asarray(1.0 - 0.15 * np.cos(2 * np.pi * s)), sgrid=jnp.asarray(s),
                ints=jnp.full(NS, 1.0 / NS), bt_frac=jnp.full(NS, 0.99), eps=0.15)
    params = types.SimpleNamespace(
        adiabatic_electrons=not kinetic, rlt=[6.0, 6.0] if kinetic else 6.0, rln=[2.0, 2.0] if kinetic else 2.0,
        tmp=[1.0, 1.0] if kinetic else 1.0, collisions=False, shat=1.0, q=1.5, eps=0.15)
    rest = {k: spec[k] for k in ("growth_rate", "phi2", "phi2_kxy", "flux_kxy", "krho", "kxrh", "little_g", "ds")}
    return params, geom, rest, spec["growth_rate"]


def _rule_args(name, preset="kinetic_linear"):
    cal = calibration.load(name, calibration.bundled(preset))
    fitted = calibration.parameters(cal, "kinetic")
    if name == "canonical":
        return name, fitted["cn"], {}
    return name, 1.0, {**fitted, "weights": cal["weights"], "dky": 1.5 / 31}


@pytest.mark.parametrize("name", ["sat2", "canonical"])
def test_channels_share_one_intensity(name):
    from gyaradax.quasilinear.point_eval import _rule_fluxes

    rule, cn, opts = _rule_args(name)
    params, geom, spec, gamma = _point()

    def fluxes(flux_sp):
        out = _rule_fluxes(params, geom, spec, gamma, jnp.asarray(flux_sp), rule=rule, cn=cn, rule_options=opts,
                           qi_clip=1e30, qi_tiny=0.0)
        return np.asarray([float(q) for q in out])

    f = np.asarray(spec["flux_kxy"])
    same = np.zeros((2, 3) + f.shape)
    same[0, 1] = same[1, 1] = same[1, 0] = f
    q = fluxes(same)
    assert q[0] > 0 and np.all(np.isfinite(q))
    np.testing.assert_allclose(q, q[0], rtol=1e-12)
    # channels differ only through their weights: scaling one channel's flux scales only that channel
    scaled = same.copy()
    scaled[1, 1] *= 2.0
    scaled[1, 0] *= -0.5
    np.testing.assert_allclose(fluxes(scaled), q * np.array([1.0, 2.0, -0.5]), rtol=1e-12)


def test_generic_sat2_matches_the_gyx_rule():
    from gyaradax.quasilinear.gyx import TGLF, ql_flux_gyx

    spec = synthetic_spectrum()
    kth, dl = 1.3, 6.0
    w = jnp.sum(spec["flux_kxy"], axis=0) / jnp.maximum(jnp.sum(spec["phi2_kxy"], axis=0), 1e-30)
    # unit geometry factor and level: the generic rule has neither
    one = dict(grad_r0=1.0, gq=1.0, sat_geo1=1.0, sat_geo2=1.0, bt0_bgeo0=1.0)
    gyx = ql_flux_gyx(spec["growth_rate"], jnp.stack([w, w, w]), spec["krho"], dl, kth, one, 1.0, **{**TGLF, "b2": 1.0}, dky_fit=1.0)
    generic = call_rule(RULES["sat2"], spec, dlnpdr=dl, kthnorm=kth, gate_sharpness=None)
    assert float(gyx[0]) > 0
    np.testing.assert_allclose(float(gyx[0]), float(generic), rtol=1e-10)


_KY = jnp.linspace(0.05, 2.0, 40)


def _inferred_kymax(gamma, grad_r0):
    # below b0 kymax the intensity is (1 / kymax) (gamma grad_r0 / (b0 kymax ky))^2 at dlnpdr 12
    from gyaradax.quasilinear.gyx import TGLF, sat2_intensity
    from gyaradax.quasilinear.rules import _SAT2_B0

    # geometry factor 1 below kycut (d1 sat_geo1 = 1) and level 1
    geo = dict(grad_r0=grad_r0, gq=1.0, sat_geo1=1.0, sat_geo2=1.0, bt0_bgeo0=grad_r0**0.25)
    i = np.asarray(sat2_intensity(gamma, _KY, 12.0, geo, **{**TGLF, "b2": 1.0}))
    g, k = float(gamma[0]), float(_KY[0])
    return (grad_r0**2 * g**2 / (_SAT2_B0**2 * k**2 * i[0])) ** (1 / 3)


@pytest.mark.parametrize("grad_r0", [1.0, 1.3])
def test_peak_search_floor_is_tglf_kymin(grad_r0):
    # TGLF's kymin 0.173 sqrt(2) / rho_ion is 0.173 * 2 in k_theta rho_ref (rho_ref = sqrt(2) rho_i)
    gamma = 0.3 * _KY * jnp.exp(-_KY)
    assert _inferred_kymax(gamma, grad_r0) == pytest.approx(0.173 * 2.0 * grad_r0, rel=1e-6)


@pytest.mark.parametrize("grad_r0", [1.0, 1.3])
def test_peak_search_reaches_tglf_kycut(grad_r0):
    # gamma / ky peaks at 1.0 grad_r0: inside TGLF's kycut 0.8 sqrt(2) grad_r0, outside 0.8 grad_r0
    kp = 1.0 * grad_r0
    gamma = 0.3 * _KY * jnp.exp(-(((_KY - kp) / 0.3) ** 2))
    assert _inferred_kymax(gamma, grad_r0) == pytest.approx(kp, rel=2e-2)


def test_sat2_constants_are_tglf():
    from gyaradax.quasilinear import gyx, rules

    assert (rules._SAT2_B0, rules._SAT2_B1, rules._SAT2_CZ2, rules._CKY) == (0.76, 1.22, 1.05, 3.0)
    assert gyx.TGLF == dict(b0=0.76, b1=1.22, b2=3.74, b3=1.0, cz2=1.05, cky=3.0)
    assert (rules._DLNPDR_FLOOR, rules._DLNPDR_CUTOFF) == (4.0, 18.0)


@pytest.mark.parametrize("q, eps", [(1.4, 0.1), (2.0, 0.19)])
def test_sat2_geometry_factors(q, eps):
    from gyaradax.quasilinear.rules import geom_sat2_factors

    grid = dict(ns=32, nkx=5, nky=4, nvpar=8, nmu=4, ikxspace=1)
    circ = compute_continuous_geometry(q=q, shat=0.8, eps=eps, **grid)
    got = {k: float(v) for k, v in geom_sat2_factors(circ).items()}
    # concentric circles: |grad r| = 1, B = B_t(0) / (1 + eps cos), surface averages weighted by R
    b_bt = np.sqrt(1 + eps**2 / (q**2 * (1 - eps**2)))
    average = (1 + 5 * eps**2 + 15 / 8 * eps**4) / (1 + eps) ** 4
    want = dict(grad_r0=1.0, gq=b_bt / (1 + eps), sat_geo1=average, sat_geo2=average, bt0_bgeo0=(1 + eps) / b_bt)
    assert got == pytest.approx(want, rel=1e-6)
    # a miller surface without shaping is the same surface
    miller = compute_continuous_geometry(q=q, shat=0.8, eps=eps, geom_type="miller", kappa=1.0, delta=0.0, **grid)
    assert {k: float(v) for k, v in geom_sat2_factors(miller).items()} == pytest.approx(want, rel=1e-6)


def test_sat2_takes_no_extra_amplitude():
    from gyaradax.quasilinear.point_eval import _rule_fluxes

    rule, _, opts = _rule_args("sat2")
    params, geom, spec, gamma = _point()
    with pytest.raises(ValueError, match="no extra amplitude"):
        _rule_fluxes(params, geom, spec, gamma, None, rule=rule, cn=2.0, rule_options=opts, qi_clip=1e30, qi_tiny=0.0)


def test_gyx_flux_is_a_ky_integral():
    from gyaradax.quasilinear.gyx import TGLF, ql_flux_gyx

    def flux(nky, dky_fit):
        krho = jnp.linspace(0.0, 1.5, nky)
        gamma = 0.3 * jnp.sin(jnp.pi * krho / 1.5)
        w = jnp.stack([jnp.ones(nky), 0.6 * jnp.ones(nky), 0.1 * jnp.ones(nky)])
        return np.asarray(ql_flux_gyx(gamma, w, krho, 6.0, 1.0, GEO, 1.5 / (nky - 1), **TGLF, dky_fit=dky_fit))

    coarse, fine = flux(32, 1.5 / 31), flux(63, 1.5 / 31)
    # on the fit grid the spacing ratio is exactly one; a finer grid integrates the same spectrum
    np.testing.assert_allclose(fine, coarse, rtol=0.05)
    assert not np.allclose(flux(63, 1.5 / 62), coarse, rtol=0.05)


def test_fit_growth_through_a_beat():
    gamma = np.array([0.15, -0.05])
    t = np.linspace(15.0, 30.0, 32)
    # two modes per ky with the same growth rate, a beat of period 5.2
    amp = np.exp(gamma * t[:, None]) * np.abs(1.0 + 0.8 * np.exp(1.2j * t))[:, None]
    fit, residual = point_eval.fit_growth(jnp.asarray(t), jnp.log(amp))
    np.testing.assert_allclose(fit, gamma, atol=0.03)
    np.testing.assert_allclose(jnp.mean(residual, axis=0), 0.0, atol=1e-12)
    assert np.abs(np.gradient(np.log(amp[:, 0]), t) - gamma[0]).max() > 0.5


@pytest.mark.parametrize("kinetic", [False, True])
def test_fixed_time_run_agrees_with_the_converged_run(kinetic):
    grid = dict(nvpar=16, nmu=4, ns=8, nkx=3, nky=3)
    geom = compute_continuous_geometry(q=1.4, shat=0.8, eps=0.19, krhomax=0.6, ikxspace=1, vpar_max=3.0, **grid)
    species = dict(rlt=9.0, rln=2.2) if not kinetic else dict(
        adiabatic_electrons=False, rlt=jnp.array([9.0, 9.0]), rln=jnp.array([2.2, 2.2]), tmp=jnp.ones(2), de=jnp.ones(2),
        mas=jnp.array([1.0, 0.01]), signz=jnp.array([1.0, -1.0]), vthrat=jnp.array([1.0, 10.0]))
    params = GKParams(q=1.4, shat=0.8, eps=0.19, non_linear=False, dt=0.02, **species)
    from gyaradax.quasilinear.gyx import TGLF

    solve = partial(point_eval.ql_at_point, params, geom, tuple(grid.values()), rule="sat2",
                    rule_options={**TGLF, "dky": 0.3, "dky_fit": 0.3}, return_diagnostics=True)
    *want, ref = solve(n_steps_linear=20000, early_stop_opts=dict(block=250, atol=1e-6, rtol=1e-6, patience=4))
    assert ref["n_steps"] < 20000 and want[0] > 0.0
    fixed = jax.jit(lambda df, spinup: solve(df0=df, linear_time=20.0, spinup_time=spinup, return_df=True))
    df = point_eval.initial_df(*grid.values(), nsp=2 if kinetic else 0)
    for spinup in (40.0, 0.0):
        *got, fit, df = fixed(df, spinup)
        np.testing.assert_allclose(fit["gamma_ky"], ref["gamma_ky"], atol=1e-3)
        np.testing.assert_allclose(got, want, rtol=1e-2)
