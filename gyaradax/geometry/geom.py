"""Geometry construction dispatchers and compatibility entry points.

This module keeps the historical public wrappers while delegating model
formulas, grids, topology, tensor construction, and final dict assembly to the
smaller ``gyaradax.geometry`` submodules.
"""

import os

import numpy as np
import jax
import jax.numpy as jnp
from typing import Dict, Any, Mapping, cast

from gyaradax.geometry.assembly import assemble_geometry_dict
from gyaradax.geometry.circular import register_circular_geometry_models
from gyaradax.geometry.grids import (
    _build_mode_label,
    _build_velocity_grids,
    _build_wavevector_grids,
    _parallel_grid,
    _parallel_weights,
    _zero_shear,
)
from gyaradax.geometry.miller import register_miller_geometry_model
from gyaradax.geometry.registry import ContinuousGeometryModel, get_geometry_model
from gyaradax.geometry.spec import (
    GeometrySpec,
    geometry_spec_from_compute_kwargs,
    geometry_spec_from_config,
)
from gyaradax.geometry.tensors import _calc_geom_tensors
from gyaradax.geometry.topology import (
    connection_flip,
    _build_mode_connectivity,
    _build_parallel_shift_maps,
    _build_pos_par_grid_classes,
)


def _f64(x):
    return jnp.array(x, dtype=jnp.float64)


def _i32(x):
    return jnp.array(x, dtype=jnp.int32)


def _load_1d_array(path):
    """Load a GKW grid file and flatten to 1-d (files may have nky rows)."""
    data = np.loadtxt(path)
    if data.ndim > 1:
        data = data[0]
    return np.atleast_1d(data)


def compute_geometry(
    q: float,
    shat: float,
    eps: float,
    ns: int,
    nkx: int,
    nky: int,
    nvpar: int,
    nmu: int,
    vpar_max: float = 3.0,
    nperiod: int = 1,
    kxmax: float = 0.0,
    krhomax: float = 1.4,
    ikxspace: int = 5,
    signB: float = 1.0,
    signJ: float = 1.0,
    Rref: float = 100.0,
    geom_type: str = "circ",
    **miller_params: Any,
) -> Dict[str, Any]:
    """Geometry dict from local equilibrium parameters and the grid.

    The continuous fields are JAX, differentiable in ``q``, ``shat``, ``eps`` and the
    Miller shape parameters; the mode connectivity is built with numpy.

    Args:
        q: Safety factor.
        shat: Magnetic shear.
        eps: Inverse aspect ratio r/R.
        ns: Parallel grid points.
        nkx: Radial modes.
        nky: Binormal modes.
        nvpar: Parallel-velocity points.
        nmu: Magnetic-moment points.
        vpar_max: Velocity box, in thermal velocities.
        nperiod: The field line covers ``2 nperiod - 1`` poloidal turns.
        kxmax: Largest kx; used with ``nky = 1`` or zero shear or eps (otherwise the shear sets the spacing).
        krhomax: Largest ``k_theta rho``.
        ikxspace: Connected modes are (2 nperiod - 1) * ikxspace * iy kx cells apart at the iy-th ky.
        signB: Sign of the magnetic field.
        signJ: Sign of the Jacobian.
        Rref: Reference major radius.
        geom_type: ``"circ"`` (Lapillonne circular), ``"s-alpha"``
            (``theta = 2 pi s``, ``B = 1 / (1 + eps cos theta)``) or ``"miller"``.
        miller_params: Miller shape parameters (``kappa``, ``delta``, ``square``,
            ``skappa``, ``sdelta``, ``ssquare``, ``Zmil``, ``dRmil``, ``dZmil``).

    Returns:
        Geometry dict: grids, integration weights, metric, ``B(s)``, drift tensors
        and mode connectivity.
    """
    spec = geometry_spec_from_compute_kwargs(
        q=q,
        shat=shat,
        eps=eps,
        ns=ns,
        nkx=nkx,
        nky=nky,
        nvpar=nvpar,
        nmu=nmu,
        vpar_max=vpar_max,
        nperiod=nperiod,
        kxmax=kxmax,
        krhomax=krhomax,
        ikxspace=ikxspace,
        signB=signB,
        signJ=signJ,
        Rref=Rref,
        geom_type=geom_type,
        **miller_params,
    )
    return create_geometry(spec)


def _compute_geometry_impl(
    spec: GeometrySpec, topology: Mapping[str, Any] | None = None
) -> Dict[str, Any]:
    """Build the geometry dict from a spec.

    ``topology`` optionally injects a prebuilt discrete-topology dict (from
    ``build_topology``); without it the connectivity is built with numpy from
    the concrete wavevector grids, which is differentiable but not jittable.
    With it the whole function is pure JAX (the torax-plugin path jits it).
    """
    geom_type = spec.model
    try:
        model = cast(ContinuousGeometryModel, get_geometry_model(geom_type))
    except KeyError as exc:
        raise AssertionError(f"unknown geom_type: {geom_type}") from exc
    q = spec.q
    shat = spec.shat
    eps = spec.eps
    ns = spec.ns
    nkx = spec.nkx
    nky = spec.nky
    nvpar = spec.nvpar
    nmu = spec.nmu
    vpar_max = spec.vpar_max
    nperiod = spec.nperiod
    kxmax = spec.kxmax
    krhomax = spec.krhomax
    ikxspace = spec.ikxspace
    signB = spec.signB
    signJ = spec.signJ
    miller_params = dict(spec.model_params)

    sgrid = _parallel_grid(ns, nperiod)

    model_args = dict(
        q=q,
        shat=shat,
        eps=eps,
        nperiod=nperiod,
        signB=signB,
        signJ=signJ,
        model_params=miller_params,
    )

    cg = model.continuous_geometry(sgrid=sgrid, **model_args)
    ends = jnp.array([0.5 - nperiod, nperiod - 0.5])
    face = model.continuous_geometry(sgrid=ends, **model_args)

    efun_3x3, dfun, hfun, ifun, jfun, kfun = _calc_geom_tensors(cg, signJ=signJ, signB=signB)

    g_zz_mid: Any
    if geom_type == "s-alpha":
        g_zz_mid = (q / (2 * jnp.pi * eps)) ** 2
    elif geom_type == "circ":
        g_zz_mid = (1 / (2 * jnp.pi * (1 + eps))) ** 2 * (1 + (1 - eps**2) * (q / eps) ** 2)
    else:  # miller
        g_zz_mid = cg.get("g_zz_mid", cg["metric"][ns // 2, 1, 1])
    kthnorm = jnp.sqrt(g_zz_mid)

    vpgr, mugr, intvp, intmu = _build_velocity_grids(nvpar, nmu, vpar_max)
    kxrh, krho_raw = _build_wavevector_grids(
        nkx,
        nky,
        kxmax,
        krhomax,
        q=q,
        shat=shat,
        eps=eps,
        ikxspace=ikxspace,
        kthnorm=kthnorm,
    )
    krho = krho_raw / kthnorm

    if topology is None:
        # discrete topology (numpy, not differentiable)
        kxrh_np = np.asarray(jax.lax.stop_gradient(kxrh))
        krho_np = np.asarray(jax.lax.stop_gradient(krho))
        nkx_actual = len(kxrh_np)
        flip = connection_flip(*(np.asarray(jax.lax.stop_gradient(v)) for v in (q, shat, eps)), signB, signJ)
        periodic = nky > 1 and _zero_shear(jax.lax.stop_gradient(shat))
        ml = _build_mode_label(nkx_actual, nky, 0 if periodic else ikxspace, nperiod)
        ml_kxky, ixp, ixm, ixz, iyz, iyz_bc = _build_mode_connectivity(
            ml, kxrh_np, krho_np, flip=flip, periodic=periodic
        )
        pos = _build_pos_par_grid_classes(ixp, ixm, ns)
        ss, ks, vs = _build_parallel_shift_maps(ixp, ixm, iyz_bc, ns, max_shift=4)
    else:
        # prebuilt topology (jit/AD-safe path; see build_topology)
        periodic = _zero_shear(shat) if nky > 1 else abs(krho[0]) < 1e-10
        topo = _oriented_topology(topology, q, shat, eps, signB, signJ, periodic)
        ml_kxky = topo["mode_label"]
        ixp, ixm = topo["ixplus"], topo["ixminus"]
        ixz, iyz = topo["ixzero"], topo["iyzero"]
        pos = topo["pos_par_grid_class"]
        ss, ks, vs = topo["s_shift"], topo["kx_shift"], topo["valid_shift"]

    return assemble_geometry_dict(
        spec=spec,
        cg=cg,
        face=face,
        tensors=(efun_3x3, dfun, hfun, ifun, jfun, kfun),
        sgrid=sgrid,
        kthnorm=kthnorm,
        kxrh=kxrh,
        krho=krho,
        vpgr=vpgr,
        mugr=mugr,
        intvp=intvp,
        intmu=intmu,
        mode_label=ml_kxky,
        ixplus=ixp,
        ixminus=ixm,
        ixzero=ixz,
        iyzero=iyz,
        pos_par_grid_class=pos,
        s_shift=ss,
        kx_shift=ks,
        valid_shift=vs,
    )


register_circular_geometry_models(_compute_geometry_impl)
register_miller_geometry_model(_compute_geometry_impl)


_FLIP_KEYS = ("ixplus", "ixminus", "pos_par_grid_class", "s_shift", "kx_shift", "valid_shift")


def _oriented_topology(topology, q, shat, eps, signB, signJ, periodic):
    """The prebuilt topology for the field-line direction of (q, shat, eps), traced or not."""
    if not isinstance(periodic, jax.core.Tracer) and periodic:
        return {
            **topology,
            **{k: jnp.broadcast_to(v, topology[k].shape) for k, v in topology["periodic"].items()},
        }
    try:
        flip = connection_flip(q, shat, eps, signB, signJ)
    except (TypeError, jax.errors.ConcretizationTypeError, jax.errors.TracerBoolConversionError):
        flip = None
    if topology.get("flip") is not None:
        if flip is not None and bool(topology["flip"]) != flip:
            raise ValueError(
                "prebuilt topology has flip=%s but signB*signJ*q*shat/eps gives flip=%s; "
                "build it with build_topology(..., flip=None) or flip=connection_flip(...)"
                % (topology["flip"], flip)
            )
        oriented = topology
    elif flip is not None:
        oriented = {**topology, **topology["flipped"]} if flip else topology
    else:
        flip_t = signB * signJ * jnp.sign(q * shat * eps) < 0
        oriented = {
            **topology,
            **{k: jnp.where(flip_t, topology["flipped"][k], topology[k]) for k in _FLIP_KEYS},
        }
    if not isinstance(periodic, jax.core.Tracer):
        return oriented
    return {
        **oriented,
        **{k: jnp.where(periodic, v, oriented[k]) for k, v in topology["periodic"].items()},
    }


def build_topology(nkx, nky, ikxspace, ns, max_shift=4, nperiod=1, flip=None):
    """Discrete topology of a grid: mode labels, parallel connectivity, stencil classes.

    Precompute the sheared and periodic alternatives. The physical shear
    selects the topology of a box. A single ky is periodic only when zonal.
    Safe to close over inside ``jax.jit``.

    Args:
        nkx: Radial modes.
        nky: Binormal modes.
        ikxspace: Connected modes are (2 nperiod - 1) * ikxspace * iy kx cells apart at the iy-th ky.
        ns: Parallel grid points.
        max_shift: Half width of the parallel stencil.
        nperiod: Poloidal turns parameter.
        flip: Direction of the field line in kx (see ``connection_flip``); None keeps
            both and picks one from (q, shat, eps) at use.

    Returns:
        Dict of int32 / bool / int8 arrays and Python ints.
    """
    half = (nkx - 1) // 2
    # The single-mode sheared alternative must represent a finite ky.
    kxrh_surrogate = np.arange(-half, half + 1, dtype=np.float64)
    krho_surrogate = np.arange(nky, dtype=np.float64) if nky > 1 else np.ones(1)
    nkx_actual = kxrh_surrogate.shape[0]

    ml = _build_mode_label(nkx_actual, nky, ikxspace, nperiod)

    def oriented(f, ky=krho_surrogate):
        ml_kxky, ixp, ixm, ixz, iyz, iyz_bc = _build_mode_connectivity(
            ml, kxrh_surrogate, ky, flip=f
        )
        pos = _build_pos_par_grid_classes(ixp, ixm, ns)
        ss, ks, vs = _build_parallel_shift_maps(ixp, ixm, iyz_bc, ns, max_shift=max_shift)
        return {
            "mode_label": _i32(ml_kxky),
            "ixplus": _i32(ixp),
            "ixminus": _i32(ixm),
            "ixzero": _i32(ixz),
            "iyzero": _i32(iyz),
            "pos_par_grid_class": jnp.array(pos, dtype=jnp.int8),
            "s_shift": _i32(ss),
            "kx_shift": _i32(ks),
            "valid_shift": jnp.array(vs, dtype=jnp.bool_),
            "flip": bool(f),
        }

    topology = oriented(bool(flip))
    if flip is None:
        flipped = oriented(True)
        topology["flip"] = None
        topology["flipped"] = {k: flipped[k] for k in _FLIP_KEYS}
    # All periodic stencils are identical to the zonal one. Store one ky
    # column and broadcast it at selection time, keeping labels distinct.
    zonal = topology if nky > 1 else oriented(False, ky=np.zeros(1))
    topology["periodic"] = {k: zonal[k][..., :1] for k in _FLIP_KEYS}
    topology["periodic"]["mode_label"] = _i32(_build_mode_label(nkx_actual, nky, 0))
    return topology


def compute_continuous_geometry(
    q,
    shat,
    eps,
    ns: int,
    nkx: int,
    nky: int,
    nvpar: int,
    nmu: int,
    vpar_max: float = 3.0,
    nperiod: int = 1,
    kxmax: float = 0.0,
    krhomax: float = 1.4,
    ikxspace: int = 5,
    signB: float = 1.0,
    Rref: float = 100.0,
    geom_type: str = "circ",
    topology: Mapping[str, Any] | None = None,
    **miller_params: Any,
) -> Dict[str, Any]:
    """Continuous geometry with an optional prebuilt topology; ``jit`` safe with one.

    Differentiable in ``q``, ``shat``, ``eps`` and the Miller parameters. With
    ``topology`` from :func:`build_topology` there is no numpy stage left, so it can
    be jitted over (q, shat, eps), as the TORAX plugin does.

    Args:
        q: Safety factor.
        shat: Magnetic shear.
        eps: Inverse aspect ratio r/R.
        ns: Parallel grid points.
        nkx: Radial modes.
        nky: Binormal modes.
        nvpar: Parallel-velocity points.
        nmu: Magnetic-moment points.
        vpar_max: Velocity box, in thermal velocities.
        nperiod: The field line covers ``2 nperiod - 1`` poloidal turns.
        kxmax: Largest kx; used with ``nky = 1`` or zero shear or eps (otherwise the shear sets the spacing).
        krhomax: Largest ``k_theta rho``.
        ikxspace: Connected modes are (2 nperiod - 1) * ikxspace * iy kx cells apart at the iy-th ky.
        signB: Sign of the magnetic field.
        Rref: Reference major radius.
        geom_type: ``"circ"``, ``"s-alpha"`` or ``"miller"``.
        topology: Prebuilt topology, or None to build it.
        miller_params: Miller shape parameters.

    Returns:
        Geometry dict.
    """
    spec = geometry_spec_from_compute_kwargs(
        q=q,
        shat=shat,
        eps=eps,
        ns=ns,
        nkx=nkx,
        nky=nky,
        nvpar=nvpar,
        nmu=nmu,
        vpar_max=vpar_max,
        nperiod=nperiod,
        kxmax=kxmax,
        krhomax=krhomax,
        ikxspace=ikxspace,
        signB=signB,
        Rref=Rref,
        geom_type=geom_type,
        **miller_params,
    )
    return _compute_geometry_impl(spec, topology=topology)


def create_geometry(spec: GeometrySpec) -> Dict[str, Any]:
    """Geometry dict from a :class:`~gyaradax.geometry.spec.GeometrySpec`, through the model registry.

    Args:
        spec: Geometry specification.

    Returns:
        Geometry dict.
    """
    try:
        model = get_geometry_model(spec.model)
    except KeyError as exc:
        raise AssertionError(f"unknown geom_type: {spec.model}") from exc
    return model.compute(spec)


def geometry_spec_from_input_dat(input_dat_path: str) -> GeometrySpec:
    """:class:`~gyaradax.geometry.spec.GeometrySpec` from a GKW ``input.dat``.

    A missing ``geom_type`` means s-α, as in GKW.

    Args:
        input_dat_path: Path to ``input.dat``.

    Returns:
        GeometrySpec.
    """
    from gyaradax.io.gkw import parse_input_dat

    inp = parse_input_dat(input_dat_path)
    geom_sec = inp.get("geom", {})
    grid_sec = inp.get("gridsize", {})
    mode_sec = inp.get("mode", {})

    q = float(geom_sec.get("q", 1.0))
    shat = float(geom_sec.get("shat", 0.0))
    eps = float(geom_sec.get("eps", 0.0))
    nkx = int(grid_sec.get("nx", 1))
    nky = int(grid_sec.get("nmod", 1))
    ikxspace = int(mode_sec.get("ikxspace", 5))
    geom_type = str(geom_sec.get("geom_type", "s-alpha")).strip("'\"").lower()

    mode_box = mode_sec.get("mode_box", False)
    if not mode_box and "kthrho" in mode_sec and nky == 1:
        krhomax = float(mode_sec["kthrho"])
    else:
        krhomax = float(mode_sec.get("krhomax", 1.4))

    data_dir = os.path.dirname(input_dat_path)

    kxrh_path = os.path.join(data_dir, "kxrh")
    if os.path.exists(kxrh_path):
        kxmax = float(_load_1d_array(kxrh_path)[-1])
    else:
        dky = krhomax / (nky - 1) if nky > 1 else krhomax
        kxmax = 2 * np.pi * abs(shat) * dky / ikxspace * (nkx - 1) / 2

    vpgr_path = os.path.join(data_dir, "vpgr.dat")
    if os.path.exists(vpgr_path):
        vpgr_data = _load_1d_array(vpgr_path)
        vpar_max = float(vpgr_data[-1] + np.mean(np.diff(vpgr_data)) / 2)
    else:
        vpar_max = 3.0

    # Miller shape parameters (only used when geom_type='miller'); the alias
    # map handles GKW's case-insensitive namelist vs. the JAX entry-point.
    miller_params: dict[str, Any] = {}
    if geom_type == "miller":
        alias = {"zmil": "Zmil", "drmil": "dRmil", "dzmil": "dZmil"}
        for k in (
            "kappa",
            "delta",
            "square",
            "zmil",
            "drmil",
            "dzmil",
            "skappa",
            "sdelta",
            "ssquare",
        ):
            if k in geom_sec:
                miller_params[alias.get(k, k)] = float(geom_sec[k])

    return geometry_spec_from_compute_kwargs(
        q=q,
        shat=shat,
        eps=eps,
        ns=int(grid_sec.get("n_s_grid", 16)),
        nkx=nkx,
        nky=nky,
        nvpar=int(grid_sec.get("n_vpar_grid", 32)),
        nmu=int(grid_sec.get("n_mu_grid", 8)),
        vpar_max=vpar_max,
        # GKW gridsize namelist default (grid.F90:416): absent -> single turn
        nperiod=int(grid_sec.get("nperiod", 1)),
        kxmax=kxmax,
        krhomax=krhomax,
        ikxspace=ikxspace,
        signB=float(geom_sec.get("signb", 1.0)),
        signJ=float(geom_sec.get("signj", 1.0)),
        geom_type=geom_type,
        **miller_params,
    )


def compute_geometry_from_config(cfg: Any) -> Dict[str, Any]:
    """Analytic geometry from a YAML config; circular when ``geometry.geometry_model`` is missing.

    Args:
        cfg: Config (OmegaConf or dict).

    Returns:
        Geometry dict.
    """
    return create_geometry(geometry_spec_from_config(cfg))


def compute_geometry_from_input(input_dat_path: str) -> Dict[str, Any]:
    """Analytic geometry from a GKW ``input.dat``.

    Uses ``kxrh`` and ``vpgr.dat`` from the same directory when they exist.

    Args:
        input_dat_path: Path to ``input.dat``.

    Returns:
        Geometry dict.
    """
    return create_geometry(geometry_spec_from_input_dat(input_dat_path))


def geometry_from_geom_dat_and_input(input_dat_path: str) -> Dict[str, Any]:
    """Geometry from a GKW ``geom.dat`` with the grids of ``input.dat``.

    For geometries the analytic models do not cover (e.g. ``slab_periodic``) when
    ``reference/geom.dat`` is available.

    Args:
        input_dat_path: Path to ``input.dat``.

    Returns:
        Geometry dict.
    """
    from gyaradax.io.gkw import parse_input_dat, load_geom_dat_file

    data_dir = os.path.dirname(input_dat_path)
    ref_dir = os.path.join(data_dir, "reference")
    geom_dat_path = os.path.join(ref_dir, "geom.dat")
    if not os.path.exists(geom_dat_path):
        raise FileNotFoundError(f"geom.dat not found at {geom_dat_path}")

    gd: Mapping[str, Any] = load_geom_dat_file(geom_dat_path)
    inp = parse_input_dat(input_dat_path)
    geom_sec = inp.get("geom", {})
    grid_sec = inp.get("gridsize", {})
    mode_sec = inp.get("mode", {})

    q = float(geom_sec.get("q", 1.0))
    shat = float(geom_sec.get("shat", 0.0))
    eps = float(geom_sec.get("eps", 0.0))
    nkx = int(grid_sec.get("nx", 1))
    nky = int(grid_sec.get("nmod", 1))
    nvpar = int(grid_sec.get("n_vpar_grid", 32))
    nmu = int(grid_sec.get("n_mu_grid", 8))
    ns = int(grid_sec.get("n_s_grid", 16))
    # GKW gridsize namelist default (grid.F90:416): absent -> single turn
    nperiod = int(grid_sec.get("nperiod", 1))
    krhomax = float(mode_sec.get("krhomax", 1.4))
    ikxspace = int(mode_sec.get("ikxspace", 5))
    signB = float(geom_sec.get("signb", 1.0))
    signJ = float(geom_sec.get("signj", 1.0))
    Rref = 100.0

    kxrh_path = os.path.join(data_dir, "kxrh")
    if os.path.exists(kxrh_path):
        kxmax = float(_load_1d_array(kxrh_path)[-1])
    else:
        dky = krhomax / (nky - 1) if nky > 1 else krhomax
        kxmax = 2 * np.pi * abs(shat) * dky / ikxspace * (nkx - 1) / 2

    vpgr_path = os.path.join(data_dir, "vpgr.dat")
    if os.path.exists(vpgr_path):
        vpgr_data = _load_1d_array(vpgr_path)
        vpar_max = float(vpgr_data[-1] + np.mean(np.diff(vpgr_data)) / 2)
    else:
        vpar_max = float(grid_sec.get("vpmax", 3.0))

    vpgr, mugr, intvp, intmu = _build_velocity_grids(nvpar, nmu, vpar_max)
    kxrh, krho_raw = _build_wavevector_grids(nkx, nky, kxmax, krhomax)
    kthnorm = float(np.asarray(gd.get("kthnorm", 1.0)).reshape(-1)[0])
    krho = krho_raw / kthnorm

    sgrid = _parallel_grid(ns, nperiod)

    nkx_actual = len(kxrh)
    ml = _build_mode_label(nkx_actual, nky, ikxspace, nperiod)
    ml_kxky, ixp, ixm, ixz, iyz, iyz_bc = _build_mode_connectivity(
        ml, kxrh, krho, flip=connection_flip(q, shat, eps, signB, signJ)
    )
    pos = _build_pos_par_grid_classes(ixp, ixm, ns)
    ss, ks, vs = _build_parallel_shift_maps(ixp, ixm, iyz_bc, ns, max_shift=4)

    bn = np.asarray(gd.get("bn", np.ones(ns)))
    ffun = np.asarray(gd.get("F", np.ones(ns)))
    gfun = np.asarray(gd.get("G", np.zeros(ns)))
    bt_frac = np.asarray(gd.get("Bt_frac", np.ones(ns)))
    rfun = np.asarray(gd.get("R", np.ones(ns)))
    efun = np.asarray(gd.get("E_eps_zeta", np.zeros(ns)))

    g_zz = np.asarray(gd.get("g_zeta_zeta", np.ones(ns)))
    g_ez = np.asarray(gd.get("g_eps_zeta", np.zeros(ns)))
    g_ee = np.asarray(gd.get("g_eps_eps", np.ones(ns)))
    little_g = np.stack([g_zz, g_ez, g_ee], axis=-1)

    d_eps = np.asarray(gd.get("D_eps", np.zeros(ns)))
    d_zeta = np.asarray(gd.get("D_zeta", np.zeros(ns)))
    d_s = np.asarray(gd.get("D_s", np.zeros(ns)))
    dfun = np.stack([d_eps, d_zeta, d_s], axis=-1)

    h_eps = np.asarray(gd.get("H_eps", np.zeros(ns)))
    h_zeta = np.asarray(gd.get("H_zeta", np.zeros(ns)))
    h_s = np.asarray(gd.get("H_s", np.zeros(ns)))
    hfun = np.stack([h_eps, h_zeta, h_s], axis=-1)

    i_eps = np.asarray(gd.get("I_eps", np.zeros(ns)))
    i_zeta = np.asarray(gd.get("I_zeta", np.zeros(ns)))
    i_s = np.asarray(gd.get("I_s", np.zeros(ns)))
    ifun = np.stack([i_eps, i_zeta, i_s], axis=-1)

    Rref_val = abs(float(np.asarray(gd.get("Rref", Rref)).reshape(-1)[0]))

    return {
        "kthnorm": _f64(kthnorm),
        "shat": _f64(shat),
        "q": _f64(q),
        "eps": _f64(eps),
        "kxrh": _f64(kxrh),
        "krho": _f64(krho),
        "parseval": _f64(jnp.where(jnp.abs(krho) < 1e-12, 1.0, 2.0)),
        "intvp": _f64(intvp),
        "vpgr": _f64(vpgr),
        "vpgr_rms": _f64(jnp.sqrt(jnp.mean(vpgr**2))),
        "dvp": float(jnp.mean(jnp.diff(vpgr))) if len(vpgr) > 1 else 1.0,
        "intmu": _f64(intmu),
        "mugr": _f64(mugr),
        "mugr_rms": _f64(jnp.sqrt(jnp.mean(mugr**2))),
        "ints": _f64(_parallel_weights(sgrid)),
        "sgrid": _f64(sgrid),
        "sgr_dist": float(jnp.abs(sgrid[1] - sgrid[0])) if ns > 1 else 1.0,
        "bn": _f64(bn),
        "ffun": _f64(ffun),
        "gfun": _f64(gfun),
        "bt_frac": _f64(bt_frac),
        "rfun": _f64(rfun),
        "little_g": _f64(little_g),
        "dfun": _f64(dfun),
        "hfun": _f64(hfun),
        "ifun": _f64(ifun),
        "efun": _f64(-efun),
        "Rref": _f64(Rref_val),
        "signz": _f64([1.0]),
        "tmp": _f64([1.0]),
        "mas": _f64([1.0]),
        "de": _f64([1.0]),
        "vthrat": _f64([1.0]),
        "rlt": _f64([1.0]),
        "rln": _f64([1.0]),
        "d2X": _f64(1.0),
        "signB": _f64(signB),
        "mode_label": _i32(ml_kxky),
        "ixplus": _i32(ixp),
        "ixminus": _i32(ixm),
        "ixzero": _i32(ixz),
        "iyzero": _i32(iyz),
        "pos_par_grid_class": jnp.array(pos, dtype=jnp.int8),
        "s_shift": _i32(ss),
        "kx_shift": _i32(ks),
        "valid_shift": jnp.array(vs, dtype=jnp.bool_),
        "kxmax": _f64(jnp.max(jnp.abs(kxrh))),
        "kymax": _f64(jnp.max(jnp.abs(krho))),
    }
