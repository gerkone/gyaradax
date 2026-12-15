import os

import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.diagnostics.diag import phi_spectra
from gyaradax.diagnostics.fluxes import calculate_fluxes_kinetic, get_integrals
from gyaradax.io.gkw import dump_scalar, load_gkw_dump, load_gkw_table
from gyaradax.operators.poisson import calculate_phi, calculate_phi_kinetic, geom_tensors
from tests.support.references import PHASES, reference_pair

pytestmark = pytest.mark.reference


def _matched_time(directory, dump):
    time = dump_scalar(os.path.join(directory, f"{dump}.dat"), "TIME")
    times = load_gkw_table(os.path.join(directory, "time.dat"))[:, 0]
    index = np.argmin(np.abs(times - time))
    if not np.isclose(times[index], time, rtol=1e-4):
        pytest.fail(f"No matching flux sample for dump {dump}: {times[index]} vs {time}")
    return time, index


@pytest.mark.parametrize("phase", PHASES)
def test_flux_integral_real_data_parity(nonlin_dir, nonlin_run, phase):
    geom = nonlin_run.geometry

    k_file, _ = reference_pair(nonlin_dir, phase)
    df, _ = load_gkw_dump(os.path.join(nonlin_dir, k_file), nonlin_run.shape)
    _, (_, eflux_pred, _) = get_integrals(df, geom)

    time_val, ts_idx = _matched_time(nonlin_dir, k_file)

    fluxes = load_gkw_table(os.path.join(nonlin_dir, "fluxes.dat"))
    ref_eflux = fluxes[ts_idx, 1]

    assert np.isclose(eflux_pred, ref_eflux, rtol=1e-2, atol=1e-4), (
        f"eflux mismatch at T={time_val}: {eflux_pred} vs {ref_eflux}"
    )


@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize("endpoint", [0, 1], ids=["start", "end"])
def test_kinetic_flux_integral_per_species_parity(kinetic_dir, kinetic_run, phase, endpoint):
    """per-species eflux matches gkw reference using kinetic quasineutrality."""

    k_file = reference_pair(kinetic_dir, phase)[endpoint]
    df_full, _ = load_gkw_dump(os.path.join(kinetic_dir, k_file), kinetic_run.shape, n_species=2)

    time_val, ts_idx = _matched_time(kinetic_dir, k_file)

    fluxes_ref = load_gkw_table(os.path.join(kinetic_dir, "fluxes.dat"))
    assert fluxes_ref.shape[1] == 6

    phi = calculate_phi_kinetic(kinetic_run.geometry, df_full)

    ns, nkx, nky = kinetic_run.shape[2:]
    assert phi.shape == (ns, nkx, nky)
    assert jnp.all(jnp.isfinite(phi))
    assert float(jnp.max(jnp.abs(phi))) > 0

    per_sp_fluxes = calculate_fluxes_kinetic(kinetic_run.geometry, df_full, phi)

    for isp in range(2):
        col_offset = isp * 3
        ref_eflux = fluxes_ref[ts_idx, col_offset + 1]
        sp_name = "ion" if isp == 0 else "electron"
        pred_eflux = float(per_sp_fluxes[isp, 1])

        assert np.isclose(pred_eflux, ref_eflux, rtol=1e-2, atol=1e-4), (
            f"{sp_name} eflux mismatch at T={time_val}: {pred_eflux:.6e} vs {ref_eflux:.6e}"
        )


@pytest.mark.parametrize("phase", PHASES)
def test_spectrum_parity_with_gkw(nonlin_dir, nonlin_run, phase):
    """ky_spec and kx_spec from phi must match GKW's kxspec/kyspec diagnostics.

    GKW conventions:
      ky_spec[ky] = ds * sum_{s,kx} |phi(s,kx,ky)|^2   (per-mode density)
      kx_spec[kx] = ds * sum_{s,ky} P(ky) * |phi|^2     (P=1 for ky=0, 2 for ky>0)
    """
    geom = nonlin_run.geometry

    ref_kx_path = os.path.join(nonlin_dir, "kxspec")
    ref_ky_path = os.path.join(nonlin_dir, "kyspec")

    k_file, _ = reference_pair(nonlin_dir, phase)
    _, ts_idx = _matched_time(nonlin_dir, k_file)

    df, _ = load_gkw_dump(os.path.join(nonlin_dir, k_file), nonlin_run.shape)
    phi = calculate_phi(geom_tensors(geom), df)

    pred_ky, pred_kx = phi_spectra(phi, geom)
    ref_ky = load_gkw_table(ref_ky_path)[ts_idx]
    ref_kx = load_gkw_table(ref_kx_path)[ts_idx]

    np.testing.assert_allclose(pred_ky, ref_ky, rtol=1e-4, atol=1e-10)
    # kx_spec sums over ky with Parseval weights; the lowest-kx edge mode
    # can differ by ~1-2% due to GKW diagnostic timing vs K-dump timing
    np.testing.assert_allclose(pred_kx, ref_kx, rtol=2e-2, atol=1e-6)
