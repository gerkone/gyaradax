"""gyaradax's generated mode connectivity vs GKW's own mode_label dumps.

The spectral parallel ("twist-shift") boundary condition connects kx to
kx + (2*nperiod-1)*|q*shat*ky/eps| after one pass through the parallel domain
(GKW mode.f90:776), over a radial grid of spacing
|q*shat*ky_min/(eps*ikxspace)| (mode.f90:698). The kx-index stride is
therefore (2*nperiod-1)*ikxspace*iy and grows with the toroidal mode number.

Regression guard: a fixed ikxspace stride at every ky makes mode iy see an
effective shear of shat/iy and gives it an over-long extended ballooning
domain. That under-damps the high-ky growth-rate tail (~0.16 in gamma against
GKW, up to ~47% of the peak) while leaving ky<=15 untouched, so it survives
any spot check on the peak growth rate.

"""

import numpy as np
import pytest

from gyaradax.geometry.grids import _build_mode_label


@pytest.mark.parametrize(
    "nkx,nky,ikxspace", [(3, 2, 1), (5, 3, 1), (7, 4, 1), (11, 8, 5), (85, 32, 7)]
)
def test_chain_stride_scales_with_ky(nkx, nky, ikxspace):
    """Stride between connected kx grows linearly with the ky mode index."""
    ml = _build_mode_label(nkx, nky, ikxspace, 1)
    for iy in range(1, nky):
        ix = np.arange(nkx)
        same_chain = ml[:, iy, None] == ml[None, :, iy]
        expected = (ix[:, None] - ix[None, :]) % (ikxspace * iy) == 0
        np.testing.assert_array_equal(same_chain, expected, err_msg=f"ky index {iy}")


def test_zonal_mode_is_unconnected():
    """ky=0 gets one label per kx: GKW treats it as periodic, not twist-shifted."""
    ml = _build_mode_label(21, 4, 3, 1)
    assert len(np.unique(ml[:, 0])) == 21


def test_nperiod_defaults_to_one_when_config_omits_it():
    """Omitting nperiod everywhere gives a single poloidal turn, as GKW does."""
    from gyaradax.geometry.spec import geometry_spec_from_config

    cfg = {
        "geometry": {"q": 2.0, "shat": 1.0, "eps": 0.19},
        "grid": {"ns": 16, "nkx": 21, "nky": 4, "nvpar": 16, "nmu": 8, "ikxspace": 3},
    }
    assert geometry_spec_from_config(cfg).nperiod == 1

    nkx, nky, ikxspace = 21, 4, 3
    explicit = _build_mode_label(nkx, nky, ikxspace, 1)
    implicit = _build_mode_label(nkx, nky, ikxspace)
    assert np.array_equal(explicit, implicit)


def test_nperiod_scales_the_stride():
    """nperiod>1 spans (2*nperiod-1) poloidal turns, scaling the shift to match."""
    nkx, nky, ikxspace = 61, 6, 2
    base = _build_mode_label(nkx, nky, ikxspace, 1)
    wide = _build_mode_label(nkx, nky, ikxspace, 2)
    ixzero = (nkx - 1) // 2

    for iy in range(1, nky):
        cb = np.flatnonzero(base[:, iy] == base[ixzero, iy])
        cw = np.flatnonzero(wide[:, iy] == wide[ixzero, iy])
        if len(cb) > 1 and len(cw) > 1:
            assert np.diff(cw)[0] == 3 * np.diff(cb)[0]
