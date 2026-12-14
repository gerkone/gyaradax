import numpy as np
import pytest

from gyaradax.diagnostics.fluxes import calculate_fluxes_kinetic, get_integrals
from gyaradax.operators.poisson import calculate_phi
from tests.support.cases import noisy_case


def test_kinetic_fluxes_reuse_gyroaverages(monkeypatch):
    from gyaradax.diagnostics.fluxes import calculate_em_fluxes
    from gyaradax.operators import poisson
    from gyaradax.operators.fields import _compute_fields
    from gyaradax.operators.precompute import linear_precompute

    df, geom, params, _ = noisy_case(
        "em/nl_em_waltz_b01.yaml", dict(nvpar=8, nmu=4, ns=16, nkx=5, nky=3),
        backend="jax", mixed_precision=False,
    )
    pre = linear_precompute(geom, params)
    _, apar, _ = _compute_fields(df, geom, params, pre)
    phi = calculate_phi(geom, df, params=params, pre=pre)
    es = calculate_fluxes_kinetic(geom, df, phi)
    em = calculate_em_fluxes(geom, df, apar, params=params)

    def unexpected_call(*args):
        pytest.fail("flux diagnostics rebuilt the gyroaverage after precompute")

    monkeypatch.setattr(poisson, "j0", unexpected_call)
    _, cached_es = get_integrals(df, geom, params=params, pre=pre, adiabatic_electrons=False)
    cached_em = calculate_em_fluxes(geom, df, apar, params=params, pre=pre)
    np.testing.assert_allclose(cached_es, es, rtol=2e-13, atol=1e-16)
    np.testing.assert_allclose(cached_em, em, rtol=2e-13, atol=1e-16)


@pytest.mark.parametrize("apar_on,bpar_on", [(True, False), (False, True), (True, True)], ids=["apar", "bpar", "both"])
def test_kinetic_ql_harvest_keeps_each_species_flutter_flux(apar_on, bpar_on):
    from dataclasses import replace

    import jax

    from gyaradax.operators.fields import _compute_fields, g_to_f
    from gyaradax.operators.precompute import linear_precompute
    from gyaradax.quasilinear.linear_pipeline import _harvest
    from gyaradax.quasilinear.point_eval import _linear_harvest

    df, geom, params, _ = noisy_case(
        "em/nl_em_waltz_b01.yaml", dict(nvpar=8, nmu=4, ns=16, nkx=5, nky=3),
        backend="jax", mixed_precision=False,
    )
    params = replace(params, non_linear=False, nlapar=apar_on, nlbpar=bpar_on)

    @jax.jit
    def harvest(initial):
        spec, _, _, _, fluxes, final = _linear_harvest(
            params, geom, initial.shape[-5:], n_steps_linear=1, early_stop=False,
            early_stop_opts=None, df0=initial,
        )
        g, phi, state, _, _ = final
        return spec["flux_kxy"], fluxes, g, phi, state

    ion_heat, fluxes, g, phi, state = harvest(df)
    pre = linear_precompute(geom, params)
    _, apar, bpar = _compute_fields(g, geom, params, pre)
    f = g_to_f(g, apar, params, pre)
    reference = _harvest(geom, f, phi, state, params=params, apar=apar, bpar=bpar, pre=pre)
    np.testing.assert_allclose(fluxes, reference["fluxes_kxy_sp"], rtol=2e-13, atol=1e-16)
    np.testing.assert_array_equal(ion_heat, fluxes[0, 1])
