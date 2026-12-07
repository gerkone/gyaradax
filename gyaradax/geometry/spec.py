"""Typed geometry construction specifications.

``GeometrySpec`` is neutral configuration data: it records which analytic
geometry model to build plus the grid/equilibrium parameters needed by the
current ``compute_geometry`` public API.  It intentionally does not implement
geometry math; model implementations consume the spec.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping
from warnings import warn


def _section_get(section: Any, key: str, default: Any = None) -> Any:
    """Read a value from either an OmegaConf-style object or a mapping."""
    if isinstance(section, Mapping):
        return section.get(key, default)
    return getattr(section, key, default)


@dataclass(frozen=True)
class GeometrySpec:
    """Normalized specification for analytic geometry construction.

    The fields mirror the existing ``compute_geometry`` arguments so adopting
    the spec can be behavior-preserving.  Model-specific parameters (currently
    Miller shape parameters) are stored separately in ``model_params``.
    """

    model: str
    q: float
    shat: float
    eps: float
    ns: int
    nkx: int
    nky: int
    nvpar: int
    nmu: int
    vpar_max: float = 3.0
    # absent from the config/input.dat -> 1, matching GKW's namelist default
    nperiod: int = 1
    kxmax: float = 0.0
    krhomax: float = 1.4
    ikxspace: int = 5
    signB: float = 1.0
    signJ: float = 1.0
    Rref: float = 100.0
    model_params: Mapping[str, Any] = field(default_factory=dict)

    @property
    def geom_type(self) -> str:
        """Compatibility alias for the historical ``compute_geometry`` name."""
        return self.model

    def compute_kwargs(self) -> dict[str, Any]:
        """Keyword arguments of :func:`~gyaradax.geometry.geom.compute_geometry` for this spec.

        Returns:
            Dict of keyword arguments, model parameters included.
        """
        return {
            "q": self.q,
            "shat": self.shat,
            "eps": self.eps,
            "ns": self.ns,
            "nkx": self.nkx,
            "nky": self.nky,
            "nvpar": self.nvpar,
            "nmu": self.nmu,
            "vpar_max": self.vpar_max,
            "nperiod": self.nperiod,
            "kxmax": self.kxmax,
            "krhomax": self.krhomax,
            "ikxspace": self.ikxspace,
            "signB": self.signB,
            "signJ": self.signJ,
            "Rref": self.Rref,
            "geom_type": self.model,
            **dict(self.model_params),
        }


MILLER_KEYS = ("kappa", "delta", "square", "skappa", "sdelta", "ssquare", "Zmil", "dRmil", "dZmil")
GRADP_TYPES = ("alpha", "alpha_mhd", "pprime", "beta_prime_input", "beta_prime")


def miller_gradp_from_config(geometry: Any, physics: Any) -> dict[str, Any]:
    """Pressure-gradient keys of a Miller geometry from the ``geometry`` and ``physics`` sections.

    ``gradp_type`` names the meaning of ``gradp`` as in GKW's ``geom`` namelist
    (``alpha``, ``alpha_mhd``, ``pprime``, ``beta_prime_input``). ``beta_prime``
    takes ``physics.betaprime`` instead of ``gradp``, so the equilibrium and the
    curvature drift share one value, as GKW's ``gradp_type = 'beta_prime'``.

    Args:
        geometry: The ``geometry`` section.
        physics: The ``physics`` section.

    Returns:
        ``{"gradp", "gradp_type"}`` for the Miller model, empty without either key.
    """
    gradp = _section_get(geometry, "gradp", None)
    gradp_type = _section_get(geometry, "gradp_type", None)
    if gradp is None and gradp_type is None:
        return {}
    if gradp_type is None:
        raise ValueError("geometry: gradp needs gradp_type (" + ", ".join(GRADP_TYPES) + ")")
    gradp_type = str(gradp_type).strip().lower()
    if gradp_type not in GRADP_TYPES:
        raise ValueError(f"geometry: gradp_type {gradp_type!r} is not one of {GRADP_TYPES}")
    if gradp_type == "beta_prime":
        if gradp is not None:
            raise ValueError("geometry: gradp_type beta_prime reads physics.betaprime; drop gradp")
        betaprime = _section_get(physics, "betaprime", None)
        if betaprime is None:
            raise ValueError("geometry: gradp_type beta_prime needs physics.betaprime")
        return {"gradp": float(betaprime), "gradp_type": "beta_prime_input"}
    if gradp is None:
        raise ValueError(f"geometry: gradp_type {gradp_type} needs gradp")
    return {"gradp": float(gradp), "gradp_type": gradp_type}


def geometry_spec_from_compute_kwargs(
    *,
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
    **model_params: Any,
) -> GeometrySpec:
    """:class:`GeometrySpec` from the keyword arguments of :func:`~gyaradax.geometry.geom.compute_geometry`.

    Args:
        q: Safety factor.
        shat: Magnetic shear.
        eps: Inverse aspect ratio.
        ns: Parallel grid points.
        nkx: Radial modes.
        nky: Binormal modes.
        nvpar: Parallel-velocity points.
        nmu: Magnetic-moment points.
        vpar_max: Velocity box.
        nperiod: Poloidal turns parameter.
        kxmax: Largest kx; used with ``nky = 1`` or zero shear or eps.
        krhomax: Largest ``k_theta rho``.
        ikxspace: Connected modes are (2 nperiod - 1) * ikxspace * iy kx cells apart at the iy-th ky.
        signB: Sign of the magnetic field.
        signJ: Sign of the Jacobian.
        Rref: Reference major radius.
        geom_type: Model name.
        model_params: Model shape parameters.

    Returns:
        GeometrySpec.
    """
    return GeometrySpec(
        model=geom_type,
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
        model_params=model_params,
    )


def geometry_spec_from_config(cfg: Any) -> GeometrySpec:
    """:class:`GeometrySpec` from a YAML config.

    Only values present in the config are passed on. Anything it omits takes the
    ``GeometrySpec`` default: ``circ`` geometry and ``nperiod = 1`` (one poloidal
    turn, as GKW's ``gridsize`` namelist). Miller also reads the pressure gradient,
    see :func:`miller_gradp_from_config`.

    Args:
        cfg: Config (OmegaConf or dict).

    Returns:
        GeometrySpec.
    """
    gc = _section_get(cfg, "geometry", {})
    gr = _section_get(cfg, "grid")
    kwargs: dict[str, Any] = {}
    int_keys = {"ns", "nkx", "nky", "nvpar", "nmu", "nperiod", "ikxspace"}
    for key, section in [
        ("q", gc),
        ("shat", gc),
        ("eps", gc),
        ("kxmax", gc),
        ("signB", gc),
        ("signJ", gc),
        ("Rref", gc),
        ("ns", gr),
        ("nkx", gr),
        ("nky", gr),
        ("nvpar", gr),
        ("nmu", gr),
        ("vpar_max", gr),
        ("nperiod", gr),
        ("krhomax", gr),
        ("ikxspace", gr),
    ]:
        val = _section_get(section, key, None)
        if val is not None:
            kwargs[key] = int(val) if key in int_keys else float(val)

    gm = _section_get(gc, "geometry_model", None)
    if gm is not None:
        kwargs["geom_type"] = str(gm)
    if kwargs.get("geom_type") == "miller":
        for key in MILLER_KEYS:
            val = _section_get(gc, key, None)
            if val is not None:
                kwargs[key] = float(val)
        kwargs.update(miller_gradp_from_config(gc, _section_get(cfg, "physics", {})))
    elif any(_section_get(gc, key) is not None for key in ("gradp", "gradp_type")):
        warn("geometry: gradp and gradp_type apply only to Miller geometry", stacklevel=2)
    return geometry_spec_from_compute_kwargs(**kwargs)
