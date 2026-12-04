"""One-cell electrostatic pitch experiment with zero incoming kinetic data at both faces."""
import numpy as np

from collision_packed import packed_coefficients
from gyaradax.backends._jax import JAXOps
from gyaradax.core.state import GKPre
from gyaradax.operators.collisions import velocity_collision_term


class MidplaneOps(JAXOps):
    def linear_rhs(self, df, phi, geometry, params, pre, apar=None, bpar=None):
        h = df + pre["signz0"] / pre["tmp0"] * pre["fmaxwl"] * pre["bessel"] * phi
        # The upwind face flux is zero at inflow and carries h at outflow.
        escape = abs(pre["upar"]) / pre["sgr_dist"]
        drift = pre["drift_x"] * pre["kx_b"] + pre["drift_y"] * pre["ky_b"]
        return -(escape + 1j * drift) * h + velocity_collision_term(h, params, pre)


def midplane_operator(geometry, params, native):
    valid = np.asarray(native["valid_shift"]).ravel()
    if (native["valid_shift"].shape != (9, 1, 1, 1)
            or not np.array_equal(valid, np.arange(9) == 4)
            or params.non_linear or params.nlapar or params.nlbpar or params.disp_par
            or params.disp_vp or params.drive_scale != 1
            or not params.collisions or params.coll_en_scatter or params.coll_friction
            or params.coll_mom_conservation or params.coll_ene_conservation
            or any(np.any(native[key]) for key in ("hyper", "utrap", "dmaxwel_fm_ek"))):
        raise ValueError("Expected the undriven electrostatic one-cell open pitch deck")
    tables = {k: v for k, v in native.items() if k not in ("coll_angular", "coll_phase_sq", "coll_on_h")}
    pre = GKPre({**tables, **packed_coefficients(geometry, params)})
    return pre, MidplaneOps(pre, mixed_precision=False)
