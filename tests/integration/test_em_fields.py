"""Field and solver contracts on canonical electromagnetic inputs."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.backends import create_ops
from gyaradax.core.params import (
    gkparams_from_config,
    gkparams_from_input_and_geometry,
    load_config,
)
from gyaradax.diagnostics.fluxes import calculate_em_fluxes
from gyaradax.geometry import compute_geometry_from_input
from gyaradax.operators.ampere import precompute_apar, precompute_bpar
from gyaradax.operators.fields import _compute_fields, g_to_f
from gyaradax.operators.poisson import calculate_phi
from gyaradax.operators.precompute import linear_precompute
from gyaradax.sharding import grid_shape_from
from gyaradax.solver.initialization import init_f
from gyaradax.solver.rk4 import default_state, gksolve, gkstep_single
from workflows.em_validation.matrix import materialize_sources_from_matrix
from tests.support.cases import config_path
from tests.support.em import TEMPLATES, em_case


def _random_complex(shape, seed=0, scale=1e-4):
    key_re, key_im = jax.random.split(jax.random.PRNGKey(seed))
    return (jax.random.normal(key_re, shape) + 1j * jax.random.normal(key_im, shape)).astype(
        jnp.complex128
    ) * scale


def _field_setup(name, **changes):
    geometry, params = em_case(name)
    params = replace(params, **changes)
    grid = grid_shape_from(params, geometry)
    shape = grid.distribution_shape(kinetic=not params.physics.adiabatic_electrons)
    return geometry, params, linear_precompute(geometry, params), shape


def _velocity_weight(fields, name):
    """Weight over both velocities from its shared vpar quadrature and its mu factor."""
    if name == "apar":
        return fields.apar_v_weight * fields.apar_gyro_weight
    return fields.field_vp * getattr(fields, f"{name}_mu_weight")


class TestEMInputs:
    def test_em_params_from_input_dat(self):
        _, params = em_case("em_adiabat_apar")
        assert params.nlapar is True
        assert params.beta > 0

    @pytest.mark.parametrize(
        ("case_name", "config_name", "beta", "n_steps"),
        [
            ("nl_em_waltz_b005", "em/nl_em_waltz_b005.yaml", 0.005, 24000),
            ("nl_em_waltz_b01", "em/nl_em_waltz_b01.yaml", 0.01, 12000),
        ],
        ids=["beta-0.005", "beta-0.01"],
    )
    def test_nl_em_waltz_yaml_matches_gkw_input(
        self, tmp_path, case_name, config_name, beta, n_steps
    ):
        """The nonlinear Waltz EM YAMLs mirror the corresponding GKW input.dat files."""

        if case_name == "nl_em_waltz_b01":
            materialize_sources_from_matrix(
                TEMPLATES.parent / "matrix.json", TEMPLATES, tmp_path, overwrite=False
            )
            input_path = str(tmp_path / "nonlinear_apar_b01.input.dat")
        else:
            input_path = str(TEMPLATES / "nonlinear_apar.input.dat")
        config = load_config(config_path(config_name))

        geometry = compute_geometry_from_input(input_path)
        params_from_input = gkparams_from_input_and_geometry(input_path, geometry)
        params_from_yaml = gkparams_from_config(config)

        assert config.geometry.geometry_model == "circ"
        assert int(config.solver.n_steps) == n_steps
        assert params_from_yaml.nlapar is True
        assert params_from_input.nlapar is True
        assert params_from_yaml.nlbpar is False
        assert params_from_input.nlbpar is False
        assert params_from_yaml.non_linear is True
        assert params_from_input.non_linear is True
        assert params_from_yaml.adiabatic_electrons is False
        assert params_from_input.adiabatic_electrons is False
        assert params_from_yaml.beta == pytest.approx(beta)
        assert params_from_input.beta == pytest.approx(beta)
        assert params_from_yaml.dt == pytest.approx(params_from_input.dt)
        assert params_from_yaml.naverage == params_from_input.naverage
        assert int(config.grid.nvpar) == len(geometry["intvp"])
        assert int(config.grid.nmu) == len(geometry["intmu"])
        assert int(config.grid.ns) == len(geometry["ints"])
        assert int(config.grid.nky) == len(geometry["krho"])


class TestEMPrecompute:
    """Test that linear_precompute produces EM arrays when nlapar=True."""

    @pytest.fixture
    def em_setup(self):
        """Small EM setup for precompute tests."""
        geometry, params = em_case("em_bpar_waltz")
        return geometry, params

    def test_precompute_has_apar_keys(self, em_setup):
        """GKPre contains Ampere solve keys when nlapar=True."""
        geometry, params = em_setup
        assert params.nlapar is True
        pre = linear_precompute(geometry, params)
        assert pre.fields.apar_v_weight is not None
        assert pre.fields.apar_gyro_weight is not None
        assert pre.fields.apar_diag is not None

    def test_precompute_has_g2f_factor(self, em_setup):
        """GKPre contains g2f transform factor when nlapar=True."""
        geometry, params = em_setup
        pre = linear_precompute(geometry, params)
        assert pre.fields.g2f_factor is not None

    def test_apar_diag_shape(self, em_setup):
        """apar_diag has shape (ns, nkx, nky), same as phi."""
        geometry, params = em_setup
        pre = linear_precompute(geometry, params)
        phi_shape = (
            len(geometry["sgrid"]),
            len(geometry["kxrh"]),
            len(geometry["krho"]),
        )
        assert pre.fields.apar_diag.shape == phi_shape

    def test_apar_diag_nonzero(self, em_setup):
        """Ampere denominator is nonzero everywhere (well-posed equation)."""
        geometry, params = em_setup
        pre = linear_precompute(geometry, params)
        assert jnp.all(jnp.abs(pre.fields.apar_diag) > 1e-30)

    def test_no_em_keys_when_disabled(self):
        """No EM precomputed keys when nlapar=False."""
        geometry, params = em_case("em_bpar_waltz")
        params = replace(params, nlapar=False, nlbpar=False, beta=0.0)
        pre = linear_precompute(geometry, params)
        assert pre.fields.apar_v_weight is None
        assert pre.fields.apar_diag is None

    def test_bpar_helper_matches_linear_precompute(self, em_setup):
        """B_parallel helper returns the exact arrays used by linear_precompute."""
        geometry, params = em_setup
        assert params.nlbpar is True
        pre = linear_precompute(geometry, params)
        direct = precompute_bpar(geometry, params, pre.species.bessel)

        actual = {
            "phi_weight": _velocity_weight(pre.fields, "phi"),
            "bpar_weight": _velocity_weight(pre.fields, "bpar"),
            "phi_diag": pre.fields.phi_diag,
            "bpar_chi_factor": pre.fields.bpar_chi_factor,
        }
        for key, field in actual.items():
            assert direct[key].shape == field.shape
            assert jnp.all(jnp.isfinite(direct[key]))
            np.testing.assert_allclose(np.asarray(direct[key]), np.asarray(field), rtol=1e-12)

    def test_adiabatic_bpar_guard(self):
        """Adiabatic-electron B_parallel is rejected until its field solve is implemented."""
        geometry, params = em_case("em_adiabat_apar")
        params = replace(params, nlapar=True, nlbpar=True)

        with pytest.raises(NotImplementedError, match="adiabatic electrons"):
            linear_precompute(geometry, params)

    def test_kinetic_bpar_only_precompute_has_bpar_keys(self, em_setup):
        """Kinetic B_parallel-only precompute keeps coupled phi/Bpar arrays."""
        geometry, params = em_setup
        params = replace(params, nlapar=False, nlbpar=True)

        pre = linear_precompute(geometry, params)

        for key in ("phi_mu_weight", "phi_diag", "bpar_mu_weight", "bpar_chi_factor"):
            field = getattr(pre.fields, key)
            assert field is not None
            assert jnp.all(jnp.isfinite(field))
        assert pre.fields.apar_v_weight is None
        assert pre.fields.apar_diag is None
        assert pre.fields.g2f_factor is None


class TestAmpereSolve:
    """Test the Ampere field solve for A_parallel."""

    @staticmethod
    def _a_only_setup(case_name):

        geometry, params, pre, shape = _field_setup(case_name)
        assert params.nlapar and not params.nlbpar
        return geometry, params, pre, shape

    @pytest.fixture
    def em_full_setup(self):
        return _field_setup("em_bpar_waltz")

    def test_apar_output_shape(self, em_full_setup):
        """A_par solve returns (ns, nkx, nky) array."""

        geometry, params, pre, shape = em_full_setup
        df = jnp.zeros(shape, dtype=jnp.complex128)
        apar = _compute_fields(df, geometry, params, pre)[1]
        expected_shape = shape[3:]  # (ns, nkx, nky)
        assert apar.shape == expected_shape

    def test_apar_zero_df_gives_zero(self, em_full_setup):
        """Zero distribution function gives zero A_parallel."""

        geometry, params, pre, shape = em_full_setup
        df = jnp.zeros(shape, dtype=jnp.complex128)
        apar = _compute_fields(df, geometry, params, pre)[1]
        assert jnp.allclose(apar, 0.0, atol=1e-30)

    def test_apar_dtype_complex128(self, em_full_setup):
        """A_par should be complex128 (same as phi)."""

        geometry, params, pre, shape = em_full_setup
        df = jnp.ones(shape, dtype=jnp.complex128) * 1e-4
        apar = _compute_fields(df, geometry, params, pre)[1]
        assert apar.dtype == jnp.complex128

    def test_compute_fields_apar_uses_mixed_g_source(self):
        """_compute_fields A_parallel matches direct Ampere solve from mixed g."""

        geometry, params, pre, shape = self._a_only_setup("em_cbc_apar")
        dg = _random_complex(shape, seed=101)

        phi, apar, bpar = _compute_fields(dg, geometry, params, pre)
        v_weight, gyro_weight, diag, _ = precompute_apar(geometry, params)
        weight = v_weight * gyro_weight
        np.testing.assert_array_equal(v_weight, pre.fields.apar_v_weight)
        np.testing.assert_array_equal(gyro_weight, pre.fields.apar_gyro_weight)
        np.testing.assert_array_equal(diag, pre.fields.apar_diag)
        direct_apar = jnp.einsum("avmjkl,avmjkl->jkl", weight, dg) / diag

        assert apar is not None
        assert bpar is None
        assert float(jnp.max(jnp.abs(phi))) > 1e-10
        assert float(jnp.max(jnp.abs(apar))) > 1e-10
        np.testing.assert_allclose(apar, direct_apar, rtol=1e-12)

    def test_apar_from_physical_f_differs_from_mixed_g_source(self):
        """Passing physical f into Ampere double-counts g2f and changes A_parallel."""

        geometry, params, pre, shape = self._a_only_setup("em_cbc_apar")
        dg = _random_complex(shape, seed=202)
        correct_apar = _compute_fields(dg, geometry, params, pre)[1]
        df = g_to_f(dg, correct_apar, params, pre)
        wrong_apar = _compute_fields(df, geometry, params, pre)[1]

        diff = float(jnp.max(jnp.abs(wrong_apar - correct_apar)))
        assert float(jnp.max(jnp.abs(correct_apar))) > 1e-10
        assert diff > 1e-8
        assert not jnp.allclose(wrong_apar, correct_apar, rtol=1e-5, atol=1e-10)

    @pytest.mark.parametrize("case_name", ["em_adiabat_apar", "em_cbc_apar"])
    def test_phi_from_g_equals_phi_from_f_for_a_only_symmetric_vpar(self, case_name):
        """A-only g2f correction is odd in v_parallel and cancels from phi."""
        geometry, params, pre, shape = self._a_only_setup(case_name)
        dg = _random_complex(shape, seed=303)
        _phi_fields, apar, bpar = _compute_fields(dg, geometry, params, pre)
        assert apar is not None
        assert bpar is None

        df = g_to_f(dg, apar, params, pre)
        phi_from_g = calculate_phi(geometry, dg, params, pre)
        phi_from_f = calculate_phi(geometry, df, params, pre)

        assert float(jnp.max(jnp.abs(phi_from_g))) > 1e-10
        np.testing.assert_allclose(
            np.asarray(phi_from_f),
            np.asarray(phi_from_g),
            rtol=1e-12,
            atol=1e-14,
        )


class TestBParallel:
    def test_kinetic_bpar_only_compute_fields_returns_bpar_without_apar(self):
        """Bpar-only field solve returns finite phi/Bpar and no A_parallel."""

        geometry, params, pre, shape = _field_setup(
            "em_bpar_waltz", nlapar=False, nlbpar=True, non_linear=False
        )
        dg = _random_complex(shape, seed=505)

        phi, apar, bpar = _compute_fields(dg, geometry, params, pre)

        assert apar is None
        assert bpar is not None
        assert phi.shape == shape[3:]
        assert bpar.shape == shape[3:]
        assert jnp.all(jnp.isfinite(phi))
        assert jnp.all(jnp.isfinite(bpar))
        assert float(jnp.max(jnp.abs(bpar))) > 1e-12

    def test_kinetic_bpar_only_jax_rhs_finite_with_x_and_xi_terms(self):
        """JAX linear RHS accepts apar=None,bpar!=None and includes Terms X/XI."""

        geometry, params, pre, shape = _field_setup(
            "em_bpar_waltz", nlapar=False, nlbpar=True, non_linear=False
        )
        dg = _random_complex(shape, seed=606)
        phi, apar, bpar = _compute_fields(dg, geometry, params, pre)

        ops = create_ops(pre, replace(params, backend="jax"))
        rhs = ops.linear_rhs(dg, phi, params, apar=apar, bpar=bpar)
        sp, streaming = jax.tree.map(lambda x: x[0], (pre.species, pre.native.streaming))
        bpar_factor = pre.fields.bpar_chi_factor[0]
        terms = ops._linear_rhs_terms(
            dg[0], phi, params, pre.grid, sp, streaming, bpar_factor=bpar_factor, bpar=bpar
        )

        assert apar is None
        assert bpar is not None
        assert rhs.shape == dg.shape
        assert jnp.all(jnp.isfinite(rhs))
        assert float(jnp.max(jnp.abs(terms["X_bpar_par"]))) > 1e-14
        assert float(jnp.max(jnp.abs(terms["XI_curv_bpar"]))) > 1e-14

    def test_kinetic_bpar_only_one_gksolve_step_finite(self):
        """One solver step with kinetic Bpar-only remains finite."""
        geometry, params, pre, shape = _field_setup(
            "em_bpar_waltz", nlapar=False, nlbpar=True, non_linear=False
        )
        df = init_f(geometry, finit=params.finit, amp_init_real=params.amp_init, n_species=shape[0])
        state = default_state(nky=shape[-1])

        df_next, (phi, fluxes), state = gksolve(df, geometry, params, state, n_steps=1, pre=pre)

        assert jnp.all(jnp.isfinite(df_next))
        assert jnp.all(jnp.isfinite(phi))
        assert jnp.all(jnp.isfinite(jnp.asarray(fluxes)))
        assert jnp.all(jnp.isfinite(state.time))

    def test_bpar_g2f_parity_cancels_from_phi_and_bpar_weights(self):
        """Symmetric-vpar Bpar weights cancel the odd g2f correction; Apar does not."""
        geometry, params, pre, _shape = _field_setup("em_bpar_waltz")
        assert params.nlapar is True
        assert params.nlbpar is True

        phi_coupling = jnp.einsum(
            "avmjkl,avmjkl->jkl", _velocity_weight(pre.fields, "phi"), pre.fields.g2f_factor
        )
        bpar_coupling = jnp.einsum(
            "avmjkl,avmjkl->jkl", _velocity_weight(pre.fields, "bpar"), pre.fields.g2f_factor
        )
        apar_coupling = jnp.einsum(
            "avmjkl,avmjkl->jkl", _velocity_weight(pre.fields, "apar"), pre.fields.g2f_factor
        )

        np.testing.assert_allclose(np.asarray(phi_coupling), 0.0, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(np.asarray(bpar_coupling), 0.0, rtol=0.0, atol=1e-12)
        assert float(jnp.max(jnp.abs(apar_coupling))) > 1e-6
        # Keep the local variable live so future edits do not accidentally make
        # the setup independent of the Waltz Bpar geometry/parameters.
        assert len(geometry["vpgr"]) == pre.fields.g2f_factor.shape[1]

    def test_bpar_coupled_fields_same_from_g_and_physical_f_for_supported_case(self):
        """Current Waltz Bpar phi/Bpar solve is invariant to g->f by parity."""
        geometry, params, pre, shape = _field_setup("em_bpar_waltz")
        dg = _random_complex(shape, seed=404)
        apar = _compute_fields(dg, geometry, params, pre)[1]
        df = g_to_f(dg, apar, params, pre)

        phi_from_g = calculate_phi(geometry, dg, params=params, pre=pre)
        phi_from_f = calculate_phi(geometry, df, params=params, pre=pre)
        weight = _velocity_weight(pre.fields, "bpar")
        bpar_from_g = -jnp.einsum("avmjkl,avmjkl->jkl", weight, dg) / pre.fields.phi_diag
        bpar_from_f = -jnp.einsum("avmjkl,avmjkl->jkl", weight, df) / pre.fields.phi_diag

        assert float(jnp.max(jnp.abs(apar))) > 1e-10
        np.testing.assert_allclose(
            np.asarray(phi_from_f), np.asarray(phi_from_g), rtol=1e-12, atol=1e-14
        )
        np.testing.assert_allclose(
            np.asarray(bpar_from_f), np.asarray(bpar_from_g), rtol=1e-12, atol=1e-14
        )

    @pytest.mark.verification
    def test_bpar_curvature_rhs_matches_manual_contribution(self):
        """Term XI contributes the manual curvature-drift × bpar expression."""

        geometry, params = em_case("em_bpar_waltz")
        pre = linear_precompute(geometry, params)
        assert params.nlbpar is True
        assert pre.fields.bpar_chi_factor is not None

        shape = (
            len(geometry["vpgr"]),
            len(geometry["mugr"]),
            len(geometry["sgrid"]),
            len(geometry["kxrh"]),
            len(geometry["krho"]),
        )
        df = jnp.zeros(shape, dtype=jnp.complex128)
        phi = jnp.zeros(shape[2:], dtype=jnp.complex128)
        bpar = jnp.ones(shape[2:], dtype=jnp.complex128) * (2.0e-5 + 3.0e-5j)
        sp, streaming = jax.tree.map(lambda x: x[0], (pre.species, pre.native.streaming))
        bpar_factor = pre.fields.bpar_chi_factor[0]

        ops = create_ops(pre, replace(params, backend="jax", mixed_precision=False))
        terms = ops._linear_rhs_terms(
            df, phi, params, pre.grid, sp, streaming, bpar_factor=bpar_factor, bpar=bpar
        )
        kdotvd = sp.drift_x * pre.grid.kx_b[0] + sp.drift_y * pre.grid.ky_b[0]
        gyro_bpar_scaled = bpar_factor * bpar[None, None, :, :, :]
        manual = (
            -1j
            * params.drive_scale
            * sp.signz0
            * kdotvd
            * (sp.fmaxwl / jnp.maximum(sp.tmp0, 1e-15))
            * gyro_bpar_scaled
        )

        assert "XI_curv_bpar" in terms
        assert float(jnp.max(jnp.abs(terms["XI_curv_bpar"]))) > 1e-14
        np.testing.assert_allclose(
            np.asarray(terms["XI_curv_bpar"]), np.asarray(manual), rtol=1e-13, atol=1e-18
        )

    @pytest.mark.verification
    def test_adiabatic_em_flux_uses_j0_gyroaveraged_apar(self):
        """5D EM flux diagnostic uses J0*A_parallel, not bare A_parallel."""

        geometry, params = em_case("em_adiabat_apar")
        pre = linear_precompute(geometry, params)

        shape = (
            len(geometry["vpgr"]),
            len(geometry["mugr"]),
            len(geometry["sgrid"]),
            len(geometry["kxrh"]),
            len(geometry["krho"]),
        )
        vp_profile = jnp.asarray(geometry["vpgr"], dtype=jnp.float64).reshape(-1, 1, 1, 1, 1)
        df = jnp.broadcast_to((1.0e-4 * vp_profile).astype(jnp.complex128), shape)
        apar = jnp.ones(shape[2:], dtype=jnp.complex128) * 1.0j
        got = calculate_em_fluxes(geometry, df, apar, params=params, pre=pre)

        ints = jnp.asarray(geometry["ints"], dtype=jnp.float64)
        fsa = jnp.sum(ints)
        parseval_b = jnp.asarray(geometry["parseval"], dtype=jnp.float64).reshape(1, 1, 1, 1, -1)
        intvp_b = jnp.asarray(geometry["intvp"], dtype=jnp.float64).reshape(-1, 1, 1, 1, 1)
        intmu_b = jnp.asarray(geometry["intmu"], dtype=jnp.float64).reshape(1, -1, 1, 1, 1)
        vpgr_b = jnp.asarray(geometry["vpgr"], dtype=jnp.float64).reshape(-1, 1, 1, 1, 1)
        mugr_b = jnp.asarray(geometry["mugr"], dtype=jnp.float64).reshape(1, -1, 1, 1, 1)
        bn_b = jnp.asarray(geometry["bn"], dtype=jnp.float64).reshape(1, 1, -1, 1, 1)
        ints_b = ints.reshape(1, 1, -1, 1, 1)
        efun_b = jnp.asarray(geometry["efun"], dtype=jnp.float64).reshape(1, 1, -1, 1, 1)
        krho_b = jnp.asarray(geometry["krho"], dtype=jnp.float64).reshape(1, 1, 1, 1, -1)
        rfun_b = jnp.asarray(geometry["rfun"], dtype=jnp.float64).reshape(1, 1, -1, 1, 1)
        bt_frac_b = jnp.asarray(geometry["bt_frac"], dtype=jnp.float64).reshape(1, 1, -1, 1, 1)
        signB = jnp.asarray(geometry["signB"], dtype=jnp.float64)
        d3v = intmu_b * bn_b * intvp_b
        dum = parseval_b * ints_b * (efun_b * krho_b) * df
        apar_ga = pre.species.bessel * apar[jnp.newaxis, jnp.newaxis, :, :, :]
        dum_a = -2.0 * float(params.vthrat) * vpgr_b * dum * jnp.conj(apar_ga)
        manual = (
            jnp.sum(d3v * jnp.imag(dum_a)) / fsa,
            jnp.sum(d3v * (vpgr_b**2 * jnp.imag(dum_a) + 2 * mugr_b * bn_b * jnp.imag(dum_a)))
            / fsa,
            jnp.sum(d3v * (jnp.imag(dum_a) * vpgr_b * rfun_b * bt_frac_b * signB)) / fsa,
        )
        bare_dum_a = (
            -2.0
            * float(params.vthrat)
            * vpgr_b
            * dum
            * jnp.conj(apar[jnp.newaxis, jnp.newaxis, :, :, :])
        )
        bare_pflux = jnp.sum(d3v * jnp.imag(bare_dum_a)) / fsa

        for actual, expected in zip(got, manual):
            np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-13)
        assert abs(float(got[0] - bare_pflux)) > 1e-10


class TestG2FTransform:
    def test_g2f_nonzero_correction(self):
        """When nlapar=True and apar!=0, g!=f."""

        _, params, pre, shape = _field_setup("em_bpar_waltz")

        dg = jnp.ones(shape, dtype=jnp.complex128) * 1e-4
        apar = jnp.ones(shape[-3:], dtype=jnp.complex128) * 1e-6
        df = g_to_f(dg, apar, params, pre)
        # df should differ from dg when apar is nonzero
        assert not jnp.allclose(df, dg, atol=1e-20)

    def test_g2f_roundtrip(self):
        """f -> g -> f should be identity."""

        _, params, pre, shape = _field_setup("em_bpar_waltz")

        df_orig = jnp.ones(shape, dtype=jnp.complex128) * 1e-4
        apar = jnp.ones(shape[-3:], dtype=jnp.complex128) * 1e-6

        dg = df_orig - pre.fields.g2f_factor * apar
        df_back = g_to_f(dg, apar, params, pre)
        np.testing.assert_allclose(df_back, df_orig, rtol=1e-12, atol=0.0)


class TestAlfvenCFL:
    """Test the Alfven CFL constraint."""

    def test_alfven_cfl_finite(self):
        """The coupled electromagnetic stage has a finite RK4 crossing."""
        geometry, params = em_case("em_bpar_waltz")
        limit = float(linear_precompute(geometry, params).linear_dt_limit)
        assert 0 < limit < np.inf


class TestElectrostaticLimit:
    def test_step_is_finite_with_em_disabled(self):
        geometry, params_base = em_case("em_bpar_waltz")
        # EM disabled
        params_es = replace(params_base, nlapar=False, nlbpar=False, beta=0.0)

        nsp = 2
        nvpar = len(geometry["vpgr"])
        nmu = len(geometry["mugr"])
        ns = len(geometry["sgrid"])
        nkx = len(geometry["kxrh"])
        nky = len(geometry["krho"])

        pre = linear_precompute(geometry, params_es)
        rng = jax.random.PRNGKey(42)
        df = jax.random.normal(rng, (nsp, nvpar, nmu, ns, nkx, nky)) * 1e-4
        df = df.astype(jnp.complex128)
        state = default_state(nky=nky)

        next_df, (phi, _), _ = gkstep_single(df, geometry, params_es, state, create_ops(pre, params_es))

        assert jnp.all(jnp.isfinite(next_df))
        assert jnp.all(jnp.isfinite(phi))
        assert float(jnp.max(jnp.abs(next_df))) > 0


@pytest.mark.slow
def test_adiabatic_apar_window_is_finite():

    geometry, params = em_case("em_adiabat_apar")
    pre = linear_precompute(geometry, params)
    nsp = 1 if params.adiabatic_electrons else int(jnp.asarray(params.mas).shape[0])
    df = init_f(geometry, finit=params.finit, amp_init_real=params.amp_init, n_species=nsp)
    state = default_state(nky=len(geometry["krho"]))

    df, (phi, fluxes), state = gksolve(df, geometry, params, state, n_steps=params.naverage, pre=pre)
    # smoke test: state propagated, fluxes finite, fields exist
    assert jnp.all(jnp.isfinite(df))
    assert jnp.all(jnp.isfinite(phi))
    assert all(jnp.isfinite(f) for f in fluxes)
