"""C4 drift energy loss with one or both Maxwellians integrated analytically."""

import numpy as np
from scipy.special import erf, gammainc

from gyaradax.core.jax_config import enable_x64
from gyaradax.operators.sbp_landau import _angular_tensors, _cell_rings
from verification.landau import velocity
from workflows.collisions.landau_run import GRIDS


def single(rings, background_mass):
    """Integral of U_zz against a unit-temperature Maxwellian background."""
    v = np.hypot(rings.v, rings.r)
    x = v * np.sqrt(background_mass / 2)
    safe = np.where(x == 0, 1, x)
    radial = gammainc(1.5, x * x) / safe**2
    transverse = erf(x) - radial / 2
    value = np.divide(
        rings.v**2 * radial + rings.r**2 * transverse,
        v**3,
        out=np.full_like(v, 2 / 3 * np.sqrt(2 * background_mass / np.pi)),
        where=v > 0,
    )
    return rings.weight @ value


def parts(grid, me):
    z, r, w = velocity(grid)

    def rings(mass, gauss):
        c = np.sqrt(2 / mass)
        return _cell_rings(z[:, 0] * c, r[0] * c, c, w, 1 / mass, gauss=gauss)

    exact = (2 / 3) * np.sqrt(2 / np.pi) / np.sqrt(1 + 1 / me)
    normalization = (2 * z * z * w).sum()
    ion, electron = rings(1.0, False), rings(me, True)
    # Contract only the parallel tensor component for a uniform relative flow.
    drag = 0.0
    for start in range(0, len(ion.v), 48):
        tile = slice(start, start + 48)
        aa, _, _ = _angular_tensors(ion, electron, tile)
        drag += ion.weight[tile] @ (aa[0, 0] @ electron.weight)
    return np.array(
        [
            single(ion, me) / exact,
            single(electron, 1.0) / exact,
            normalization,
            drag / (exact * normalization),
        ]
    )


if __name__ == "__main__":
    enable_x64()
    for grid in GRIDS:
        print(
            grid,
            "ion midpoint, electron Gauss, flow norm, normalized pair drag",
            parts(grid, 0.00027245),
        )
