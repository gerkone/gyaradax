from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from scripts.issue201_charge_filter import make_charge_correction


@pytest.mark.parametrize("inverse_r,charge_row", [(False, False), (True, False), (False, True)])
def test_neutral_damping_across_linked_harmonics(inverse_r, charge_row):
    # Three seven-cell turns form one open chain. Carry two ky values to check
    # that the nonzonal correction cannot enter the zonal field solve.
    ns, nkx, nky = 7, 3, 2
    z = np.arange(ns)[:, None, None] + ns * np.arange(nkx)[None, :, None]
    z = np.broadcast_to(z, (ns, nkx, nky))
    shifted = z + np.arange(-4, 5)[:, None, None, None]
    valid = (shifted >= 0) & (shifted < ns * nkx)
    classes = np.clip(np.minimum(z, 2) + np.maximum(z - (ns * nkx - 3), 0), 0, 4)
    charge_sign = np.array([1., -1.])[:, None, None, None, None, None]
    weight = charge_sign * (1 + z / 100)
    speed = np.array([1., 5.])[:, None, None, None, None, None]
    pre = {
        "par_stencil_class": classes,
        "valid_shift": valid,
        "s_shift": shifted % ns,
        "kx_shift": np.clip(shifted // ns, 0, nkx - 1),
        "phi_diag": jnp.asarray(np.where(np.arange(nky) == 0, 1., -(1. + z / 10))),
        "phi_weight": jnp.asarray(weight),
        "fmaxwl": jnp.ones_like(weight),
        "bessel": jnp.ones_like(weight),
        "abs_dum2_par": jnp.asarray(speed),
        "sgr_dist": 1.,
    }
    params = SimpleNamespace(
        adiabatic_electrons=False, nlapar=True, nlbpar=False, disp_par_conserve=0,
        signz=(1., -1.), tmp=(1., 1.), disp_par=1.,
    )
    correct = make_charge_correction(
        {"krho": np.array([0., .1])}, params, pre, inverse_r=inverse_r, charge_row=charge_row
    )
    signal = np.cos(2.1 * z)
    neutral = np.broadcast_to(signal, weight.shape).astype(np.complex128)
    update = np.asarray(correct(jnp.asarray(neutral)))
    np.testing.assert_array_equal(update[..., 0], 0)
    rho = (weight * update).sum(axis=(0, 1, 2))
    line = signal[..., 1].T.ravel()
    stencil = -np.diff(line, n=4) / 12
    # Electron damping is five times faster. Its four excess units of charge
    # transfer must be canceled at every center, including both turn seams.
    expected = 4 * (1 + np.arange(2, len(line) - 2) / 100) * stencil
    if inverse_r or charge_row:
        cells = np.arange(2, len(line) - 2)
        charge_norm = 2 * (1 + cells / 100)
        polarization = 1 + cells / 10
        expected *= charge_norm / (polarization + charge_norm)
    np.testing.assert_allclose(rho[..., 1].T.ravel()[2:-2], expected)
    np.testing.assert_array_equal(rho[..., 1].T.ravel()[[0, 1, -2, -1]], 0)
    charged_update = correct(jnp.asarray(charge_sign * neutral))
    if charge_row:
        # Species contributions on this input add with coefficients 1 and 5.
        np.testing.assert_allclose(charged_update, -1.5 * update, atol=1e-14)
    else:
        np.testing.assert_allclose(charged_update, 0, atol=1e-14)
