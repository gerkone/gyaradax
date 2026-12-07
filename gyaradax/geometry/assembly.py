"""Final analytic geometry dictionary assembly helpers.

This module contains model-independent assembly of the solver-facing geometry
``dict`` from a normalized ``GeometrySpec``, continuous model geometry, tensor
outputs, grid arrays, and topology arrays.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from gyaradax.geometry.grids import _parallel_weights
from gyaradax.geometry.spec import GeometrySpec


def _f64(x: Any) -> jnp.ndarray:
    return jnp.array(x, dtype=jnp.float64)


def _i32(x: Any) -> jnp.ndarray:
    return jnp.array(x, dtype=jnp.int32)


def _perpendicular_metric(cg):
    return jnp.stack([cg["metric"][:, 1, 1], cg["dzetadeps"], cg["metric"][:, 0, 0]], axis=-1)


def assemble_geometry_dict(
    *,
    spec: GeometrySpec,
    cg: dict[str, Any],
    face: dict[str, Any],
    tensors: tuple[Any, Any, Any, Any, Any, Any],
    sgrid: Any,
    kthnorm: Any,
    kxrh: Any,
    krho: Any,
    vpgr: Any,
    mugr: Any,
    intvp: Any,
    intmu: Any,
    mode_label: Any,
    ixplus: Any,
    ixminus: Any,
    ixzero: Any,
    iyzero: Any,
    pos_par_grid_class: Any,
    s_shift: Any,
    kx_shift: Any,
    valid_shift: Any,
) -> dict[str, Any]:
    """Assemble the geometry dict the solver reads from computed arrays.

    Only packages arrays; the model formulas live in the continuous geometry models.

    Args:
        spec: Geometry specification.
        cg: Continuous geometry of the model.
        face: Continuous geometry at the left and right block endpoints.
        tensors: ``(efun, dfun, hfun, ifun, jfun, kfun)`` drift and metric tensors.
        sgrid: Parallel grid.
        kthnorm: Binormal wavenumber normalisation.
        kxrh: Radial wavenumbers.
        krho: Binormal wavenumbers.
        vpgr: Parallel-velocity grid.
        mugr: Magnetic-moment grid.
        intvp: Parallel-velocity weights.
        intmu: Magnetic-moment weights.
        mode_label: Mode labels of the kx chains.
        ixplus: Connected kx index towards +s (-1 at an open end).
        ixminus: Connected kx index towards -s (-1 at an open end).
        ixzero: Index of kx = 0.
        iyzero: Index of ky = 0.
        pos_par_grid_class: Parallel stencil class of each point.
        s_shift: Parallel index of each stencil offset.
        kx_shift: kx index of each stencil offset.
        valid_shift: Whether each stencil offset is on the grid.

    Returns:
        Geometry dict.
    """
    efun_3x3, dfun, hfun, ifun, jfun, kfun = tensors
    ns = spec.ns
    signB = spec.signB
    Rref = spec.Rref

    bn, R = cg["bn"], cg["R"]

    return {
        "kthnorm": _f64(kthnorm),
        "shat": _f64(spec.shat),
        "q": _f64(spec.q),
        "eps": _f64(spec.eps),
        "kxrh": _f64(kxrh),
        "krho": _f64(krho),
        "parseval": _f64(jnp.where(jnp.abs(krho) < 1e-12, 1.0, 2.0)),
        "intvp": _f64(intvp),
        "vpgr": _f64(vpgr),
        "vpgr_rms": _f64(jnp.sqrt(jnp.mean(vpgr**2))),
        # static python float (uniform grid: mean(diff(vpgr)) == 2*vpar_max/nvpar).
        # Kept un-staged so it stays concrete under jit tracing: it feeds
        # GKPre's static aux (FFT/stencil scaling) in precompute.
        "dvp": float(2.0 * spec.vpar_max / spec.nvpar) if spec.nvpar > 1 else 1.0,
        "intmu": _f64(intmu),
        "mugr": _f64(mugr),
        "mugr_rms": _f64(jnp.sqrt(jnp.mean(mugr**2))),
        "ints": _f64(_parallel_weights(sgrid)),
        "sgrid": _f64(sgrid),
        # static python float (uniform grid: sgrid[1]-sgrid[0] == 2*(nperiod-0.5)/ns)
        "sgr_dist": float(2.0 * (spec.nperiod - 0.5) / ns) if ns > 1 else 1.0,
        "bn": _f64(bn),
        "ffun": _f64(cg["ffun"]),
        "gfun": _f64(cg["gfun"]),
        "bt_frac": _f64(cg["bt_frac"]),
        # gkw sets R = 1 without finite epsilon (s-alpha)
        "rfun": _f64(R if cg.get("finite_epsilon", True) else jnp.ones_like(R)),
        "little_g": _f64(_perpendicular_metric(cg)),
        "face_ffun": _f64(face["ffun"]),
        "face_bn": _f64(face["bn"]),
        "face_little_g": _f64(_perpendicular_metric(face)),
        "dfun": _f64(dfun),
        "hfun": _f64(hfun),
        "ifun": _f64(ifun),
        "efun": _f64(-efun_3x3[:, 0, 1]),
        "efun_3x3": _f64(efun_3x3),
        "jfun": _f64(jfun),
        "kfun": _f64(kfun),
        "R0": _f64(cg.get("R0", cg["R"][ns // 2])),
        "Rref": _f64(abs(Rref)),
        "signz": _f64([1.0]),
        "tmp": _f64([1.0]),
        "mas": _f64([1.0]),
        "de": _f64([1.0]),
        "vthrat": _f64([1.0]),
        "rlt": _f64([1.0]),
        "rln": _f64([1.0]),
        "d2X": _f64(1.0),
        "signB": _f64(signB),
        "mode_label": _i32(mode_label),
        "ixplus": _i32(ixplus),
        "ixminus": _i32(ixminus),
        # static python ints: topology metadata consumed as jit-static aux
        # (GKPre); int() is safe: topology inputs are always concrete.
        "ixzero": int(ixzero),
        "iyzero": int(iyzero),
        "pos_par_grid_class": jnp.array(pos_par_grid_class, dtype=jnp.int8),
        "s_shift": _i32(s_shift),
        "kx_shift": _i32(kx_shift),
        "valid_shift": jnp.array(valid_shift, dtype=jnp.bool_),
        "kxmax": _f64(jnp.max(jnp.abs(kxrh))),
        "kymax": _f64(jnp.max(jnp.abs(krho))),
    }
