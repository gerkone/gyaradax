"""End-row substitution for the single three-turn, two-field 3559 experiment."""
import jax.numpy as jnp
import numpy as np

from gyaradax.operators.stencils import D4_IPW_POS


def end_defect(params, pre, wrap):
    """Return new minus old on the four end rows. wrap=None sets crossing taps to zero."""
    if params.nlbpar or not params.nlapar or params.disp_par_conserve:
        raise ValueError("Expected the native two-field operator")
    classes = np.asarray(pre["par_stencil_class"])
    ns = classes.shape[0]
    rows = np.array([0, 1, ns - 2, ns - 1])
    np.testing.assert_array_equal(classes.shape, (ns, 1, 1))
    np.testing.assert_array_equal(classes[rows, 0, 0], [0, 1, 3, 4])
    np.testing.assert_array_equal(classes[2:-2], 2)
    weight = pre["phi_weight"]
    response = (np.asarray(params.signz) / np.asarray(params.tmp))[:, None, None, None, None, None]
    response = response * pre["fmaxwl"] * pre["bessel"]
    response = response / jnp.sum(weight * response, axis=(0, 1, 2), keepdims=True)
    speed = params.disp_par * pre["abs_dum2_par"] / pre["sgr_dist"]
    taps = []
    for offset in range(-2, 3):
        col = rows + offset
        inside = (col >= 0) & (col < ns)
        ix = col % ns
        phase = inside.astype(float) if wrap is None else wrap ** np.floor_divide(col, ns)
        phase = phase.reshape(1, 1, 1, -1, 1, 1)
        coefficients = []
        for key in ("s_upar_tab", "s_t7_tab"):
            table = np.asarray(pre[key])
            current = np.stack([table[..., r, classes[r, 0, 0], 4 + offset] for r in rows], axis=3)
            center = np.take(table[..., 2, 4 + offset], rows, axis=3)
            coefficients.append(center[..., None, None] * phase
                                - (current * inside)[..., None, None])
        taps.append((ix, *coefficients, phase * D4_IPW_POS[2, 4 + offset] / 12))

    def apply(f, phi):
        # Both native end rows and new centered rows act on the physical f.
        # Only the new rows have the neutral-to-charge block removed.
        gyro_phi = pre["bessel"] * phi
        neutral = f - response * jnp.sum(weight * f, axis=(0, 1, 2), keepdims=True)
        diff = 0.
        fourth_neutral = 0.
        for ix, kinetic, electric, fourth in taps:
            diff = diff + kinetic * f[:, :, :, ix] + electric * gyro_phi[:, :, :, ix]
            fourth_neutral = fourth_neutral + fourth * neutral[:, :, :, ix]
        charge = jnp.sum((weight * speed)[:, :, :, rows] * fourth_neutral,
                         axis=(0, 1, 2), keepdims=True)
        return diff - response[:, :, :, rows] * charge
    return rows, apply
