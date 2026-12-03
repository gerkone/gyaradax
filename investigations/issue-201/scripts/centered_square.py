"""Single-chain fourth-order artificial damping for the issue-201 experiment."""
import jax.numpy as jnp


def scalar_square(f, mass, kappa, *, periodic):
    """Return -M^{-1} B* (M kappa) B f on the parallel axis (third from last)."""
    def second(x):
        return jnp.roll(x, 1, axis=-3) - 2 * x + jnp.roll(x, -1, axis=-3)

    weighted = mass * kappa * second(f)
    if not periodic:
        # Only triples lying inside the chain belong to B.
        weighted = weighted.at[..., 0, :, :].set(0)
        weighted = weighted.at[..., -1, :, :].set(0)
    return -second(weighted) / mass


def inverse_weight(d, response, charge_weight, polarization):
    """Apply the inverse of the local free-energy weight to the damping output."""
    axes = (0, 1, 2)
    norm = jnp.sum(response * charge_weight, axis=axes)
    charge = jnp.sum(charge_weight * d, axis=axes)
    return d - response * (charge / (polarization + norm))


def periodic_coefficients(geom, params, pre):
    """Weights for the A-parallel-only experiment on periodic radial harmonics."""
    import numpy as np

    if params.nlbpar or not np.all(np.asarray(pre["par_stencil_class"]) == 2):
        raise ValueError("The periodic charge weight requires A-parallel-only centered lines")

    def axis(x, i):
        shape = [1] * 6
        shape[i] = -1
        return jnp.reshape(x, shape)

    mass = (axis(geom["intvp"], 1) * axis(geom["intmu"], 2)
            * axis(params.de * params.tmp, 0)
            / (axis(abs(geom["ffun"]), 3) * pre["fmaxwl"]))
    response = axis(params.signz / params.tmp, 0) * pre["fmaxwl"] * pre["bessel"]
    return dict(trial_mass=mass, trial_response=response,
                trial_kappa=params.disp_par * pre["abs_dum2_par"] / (12 * pre["sgr_dist"]),
                trial_active=jnp.ravel(geom["kxrh"])[:, None] != 0.)


def periodic_square(f, pre):
    """Apply the periodic experimental stencil to the physical distribution."""
    raw = scalar_square(f, pre["trial_mass"], pre["trial_kappa"], periodic=True)
    corrected = inverse_weight(raw, pre["trial_response"], pre["phi_weight"], -pre["phi_diag"])
    return jnp.where(pre["trial_active"], corrected, raw)


def slab_orbit_correction(pre, response, polarization, mass):
    """Build the skew correction for a centered periodic, uniform slab."""
    from gyaradax.operators.orbit import orbit_symmetric_part

    velocity_axes = tuple(range(response.ndim - 3))
    charge = pre["phi_weight"]
    susceptibility = polarization + jnp.sum(charge * response, axis=velocity_axes)

    def potential_from_h(h):
        return jnp.sum(charge * h, axis=velocity_axes) / susceptibility

    return orbit_symmetric_part(pre, mass, response, potential_from_h, 1.)
