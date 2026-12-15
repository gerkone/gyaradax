"""Potential spectra for run diagnostics."""

import jax.numpy as jnp


def phi_spectra(phi, geometry):
    """ky and kx spectra of the potential, field-line averaged as in GKW.

    The kx spectrum weights ky = 0 by 1 and the other ky by 2 (Parseval), by
    index, so it assumes the first ky is the zonal mode.

    Args:
        phi: Potential, (ns, nkx, nky).
        geometry: Geometry dict (``ints``).

    Returns:
        ``(ky_spec, kx_spec)``.
    """
    # ky_spec = ds * sum_{s,kx} |phi|^2; kx_spec weights ky > 0 twice (parseval [1, 2, 2, ...])
    ds = float(jnp.asarray(geometry["ints"])[0])
    nky = phi.shape[-1]
    parseval_ky = jnp.array([1.0] + [2.0] * (nky - 1))
    phi_sq = jnp.abs(phi) ** 2
    ky_spec = jnp.sum(ds * phi_sq, axis=(0, 1))
    kx_spec = jnp.sum(ds * phi_sq * parseval_ky[None, None, :], axis=(0, 2))
    return ky_spec, kx_spec
