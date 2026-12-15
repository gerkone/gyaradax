"""Common differentiable linear experiment for the inverse and sensitivity notebooks."""

from gyaradax import GKParams, compute_geometry, gk_init, gksolve
from gyaradax.operators.precompute import linear_precompute


def linear_geometry():
    return compute_geometry(
        q=1.4,
        shat=0.78,
        eps=0.19,
        ns=16,
        nkx=9,
        nky=8,
        nvpar=24,
        nmu=8,
        vpar_max=3.0,
        nperiod=1,
        krhomax=1.4,
        kxmax=2.0 * 9 * 0.78,
    )


def forward(geometry, rlt, rln=2.22, disp_par=0.1):
    """Return potential and signed growth, retaining the drive inside the AD boundary."""
    keys = (
        "q",
        "shat",
        "eps",
        "kthnorm",
        "Rref",
        "d2X",
        "signB",
        "dvp",
        "sgr_dist",
        "kxmax",
        "kymax",
    )
    params = GKParams(
        dt=0.01,
        naverage=40,
        rlt=rlt,
        rln=rln,
        disp_par=disp_par,
        disp_vp=0.1,
        disp_x=0.1,
        disp_y=0.1,
        non_linear=False,
        finit="cosine2",
        **{key: float(geometry[key]) for key in keys},
    )
    df, _, state = gk_init(geometry, params)
    pre = linear_precompute(geometry, params)
    _, (phi, _), final = gksolve(df, geometry, params, state, n_steps=400, pre=pre)
    return phi, final.last_growth_rate
