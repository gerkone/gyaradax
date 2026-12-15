import os

import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.diagnostics.fluxes import calculate_fluxes_kinetic, get_integrals
from gyaradax.io.gkw import dump_scalar, load_gkw_dump
from gyaradax.operators.poisson import calculate_phi, calculate_phi_kinetic, geom_tensors
from tests.support.references import PHASES, reference_pair

pytestmark = pytest.mark.reference


def _matched_time(directory, dump):
    time = dump_scalar(os.path.join(directory, f"{dump}.dat"), "TIME")
    times = np.loadtxt(os.path.join(directory, "time.dat"))
    index = np.argmin(np.abs(times - time))
    if not np.isclose(times[index], time, rtol=1e-4):
        pytest.fail(f"No matching flux sample for dump {dump}: {times[index]} vs {time}")
    return time, index


@pytest.mark.parametrize("phase", PHASES)
def test_flux_integral_real_data_parity(nonlin_dir, nonlin_geom, nonlin_shape, phase):
    geom = nonlin_geom
    geom["adiabatic"] = jnp.array(1.0, dtype=jnp.float64)

    k_file, _ = reference_pair(nonlin_dir, phase)
    df, _ = load_gkw_dump(os.path.join(nonlin_dir, k_file), nonlin_shape)
    _, (_, eflux_pred, _) = get_integrals(df, geom)

    time_val, ts_idx = _matched_time(nonlin_dir, k_file)

    fluxes = np.loadtxt(os.path.join(nonlin_dir, "fluxes.dat"))
    ref_eflux = fluxes[ts_idx, 1]

    assert np.isclose(eflux_pred, ref_eflux, rtol=1e-2, atol=1e-4), (
        f"eflux mismatch at T={time_val}: {eflux_pred} vs {ref_eflux}"
    )


@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize("endpoint", [0, 1], ids=["start", "end"])
def test_kinetic_flux_integral_per_species_parity(kinetic_dir, kinetic_geom, kinetic_shape, phase, endpoint):
    """per-species eflux matches gkw reference using kinetic quasineutrality."""

    k_file = reference_pair(kinetic_dir, phase)[endpoint]
    df_full, _ = load_gkw_dump(os.path.join(kinetic_dir, k_file), kinetic_shape, n_species=2)

    time_val, ts_idx = _matched_time(kinetic_dir, k_file)

    fluxes_ref = np.loadtxt(os.path.join(kinetic_dir, "fluxes.dat"))
    assert fluxes_ref.shape[1] == 6

    phi = calculate_phi_kinetic(kinetic_geom, df_full)

    ns, nkx, nky = kinetic_shape[2:]
    assert phi.shape == (ns, nkx, nky)
    assert jnp.all(jnp.isfinite(phi))
    assert float(jnp.max(jnp.abs(phi))) > 0

    per_sp_fluxes = calculate_fluxes_kinetic(kinetic_geom, df_full, phi)

    for isp in range(2):
        col_offset = isp * 3
        ref_eflux = fluxes_ref[ts_idx, col_offset + 1]
        sp_name = "ion" if isp == 0 else "electron"
        pred_eflux = float(per_sp_fluxes[isp, 1])

        assert np.isclose(pred_eflux, ref_eflux, rtol=1e-2, atol=1e-4), (
            f"{sp_name} eflux mismatch at T={time_val}: {pred_eflux:.6e} vs {ref_eflux:.6e}"
        )


@pytest.mark.parametrize("phase", PHASES)
def test_spectrum_parity_with_gkw(nonlin_dir, nonlin_geom, nonlin_shape, phase):
    """ky_spec and kx_spec from phi must match GKW's kxspec/kyspec diagnostics.

    GKW conventions:
      ky_spec[ky] = ds * sum_{s,kx} |phi(s,kx,ky)|^2   (per-mode density)
      kx_spec[kx] = ds * sum_{s,ky} P(ky) * |phi|^2     (P=1 for ky=0, 2 for ky>0)
    """
    geom = nonlin_geom
    geom["adiabatic"] = jnp.array(1.0, dtype=jnp.float64)

    ref_kx_path = os.path.join(nonlin_dir, "kxspec")
    ref_ky_path = os.path.join(nonlin_dir, "kyspec")

    k_file, _ = reference_pair(nonlin_dir, phase)
    _, ts_idx = _matched_time(nonlin_dir, k_file)

    df, _ = load_gkw_dump(os.path.join(nonlin_dir, k_file), nonlin_shape)
    phi = calculate_phi(geom_tensors(geom), df)

    ds = float(jnp.asarray(geom["ints"])[0])
    nky = nonlin_shape[-1]
    parseval_ky = jnp.array([1.0] + [2.0] * (nky - 1))
    phi_sq = jnp.abs(phi) ** 2

    pred_ky = np.array(jnp.sum(ds * phi_sq, axis=(0, 1)))
    pred_kx = np.array(jnp.sum(ds * phi_sq * parseval_ky[None, None, :], axis=(0, 2)))

    ref_ky = np.loadtxt(ref_ky_path)[ts_idx]
    ref_kx = np.loadtxt(ref_kx_path)[ts_idx]

    np.testing.assert_allclose(pred_ky, ref_ky, rtol=1e-4, atol=1e-10)
    # kx_spec sums over ky with Parseval weights; the lowest-kx edge mode
    # can differ by ~1-2% due to GKW diagnostic timing vs K-dump timing
    np.testing.assert_allclose(pred_kx, ref_kx, rtol=2e-2, atol=1e-6)
