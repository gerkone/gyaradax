"""CGYRO -> gyaradax unit factors of one deck.

A gyaradax (GKW-normalised) quantity is ``factor * CGYRO quantity``. The
references are: gyaradax T_ref, m_ref, n_ref equal CGYRO's T_norm, m_norm,
n_norm; R_ref = RMAJ a, the centre of the flux surface; B_ref = B_unit / b_u,
the vacuum toroidal field at R_ref. CGYRO quantities are its internal ones:
fields without a rho factor (e phi / T_norm, e c_s A_par / T_norm,
B_par / B_unit) and distributions divided by F0 (``bin.cgyro.restart`` h_x,
and H = h_x + (z / T) Psi). CGYRO's moment files hold internal / rho, its field
files the internal fields.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

if TYPE_CHECKING:
    from gyaradax.interop.cgyro.input import CgyroDeck

SQRT2 = math.sqrt(2.0)

# 0-based line of each scalar in out.cgyro.equilibrium (cgyro_write_initdata.f90)
_EQUILIBRIUM_LINES = {"rho": 35, "ky": 36, "betae_unit": 37, "beta_star": 38, "b_gs2": 45}


def miller_reference(
    q: float, shat: float, eps: float, miller: Mapping[str, float]
) -> tuple[float, float]:
    """``(kthnorm, b_u)`` of a gyaradax Miller surface.

    ``kthnorm`` is gyaradax's binormal normalisation, sqrt(g^zz) at theta = 0, and
    ``b_u = B_unit / B_ref = q dpfdpsi / eps`` with dpfdpsi the poloidal flux
    derivative in GKW units.

    Args:
        q: Safety factor.
        shat: Magnetic shear.
        eps: Inverse aspect ratio r / R_ref.
        miller: gyaradax Miller parameters.

    Returns:
        ``(kthnorm, b_u)``.
    """
    import jax.numpy as jnp

    from gyaradax.geometry import get_geometry_model

    cg = get_geometry_model("miller").continuous_geometry(
        sgrid=jnp.zeros(1),
        q=q,
        shat=shat,
        eps=eps,
        nperiod=1,
        signB=1.0,
        signJ=1.0,
        model_params=dict(miller),
    )
    kthnorm = math.sqrt(float(cg["g_zz_mid"]))
    b_u = q * float(cg["dpfdpsi"]) / eps
    return kthnorm, b_u


def read_equilibrium(run_dir: str) -> dict[str, float] | None:
    """rho, ky, betae_unit, beta_star and b_gs2 from ``out.cgyro.equilibrium``, None without it."""
    path = os.path.join(run_dir, "out.cgyro.equilibrium")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    return {k: float(lines[i]) for k, i in _EQUILIBRIUM_LINES.items()}


@dataclass(frozen=True)
class CgyroUnits:
    """Factors from CGYRO's normalisation to gyaradax's for one deck.

    Attributes:
        a: R_ref / a (RMAJ).
        eps: r / R_ref.
        q: Safety factor.
        b_u: B_unit / B_ref.
        kthnorm: gyaradax binormal normalisation of the surface.
        rho: CGYRO ``rho`` = rho_s / a = |KY RMIN / Q|.
        ky_cgyro: CGYRO ``KY``, k_theta rho_s of n = 1.
        dens_ele: Electron density (CGYRO units).
        temp_ele: Electron temperature (CGYRO units).
        betae_unit: CGYRO ``BETAE_UNIT``.
        beta_star: CGYRO beta_* (pressure gradient, ``BETA_STAR_SCALE`` applied).
    """

    a: float
    eps: float
    q: float
    b_u: float
    kthnorm: float
    rho: float
    ky_cgyro: float
    dens_ele: float
    temp_ele: float
    betae_unit: float
    beta_star: float = 0.0

    @property
    def rho_star(self) -> float:
        return SQRT2 * self.b_u * self.rho / self.a

    @property
    def time(self) -> float:
        return SQRT2 / self.a

    @property
    def rate(self) -> float:
        # gamma_gyx = rate gamma_cgyro, omega_gyx = -rate omega_cgyro (opposite time conventions)
        return self.a / SQRT2

    @property
    def length(self) -> float:
        return 1.0 / self.a

    @property
    def kperp(self) -> float:
        # k rho_ref = kperp k rho_s, for k_x and |k_perp|
        return SQRT2 * self.b_u

    @property
    def ky(self) -> float:
        # gyaradax kthrho of the n = 1 mode
        return self.ky_cgyro * SQRT2 * self.b_u * 2.0 * math.pi * self.eps * self.kthnorm / self.q

    @property
    def bfield(self) -> float:
        # b / b_ref = bfield b / b_unit
        return self.b_u

    @property
    def beta(self) -> float:
        return self.betae_unit * self.b_u**2 / (self.dens_ele * self.temp_ele)

    @property
    def betaprime(self) -> float:
        # gkw d beta_ref / d psi (psi = r / r_ref) from cgyro beta_* = -a d beta_unit / dr
        return 0.0 - self.beta_star * self.a * self.b_u**2

    @property
    def phi(self) -> float:
        return 1.0 / self.rho_star

    @property
    def apar(self) -> float:
        return 1.0 / (SQRT2 * self.rho_star)

    @property
    def bpar(self) -> float:
        return self.b_u / self.rho_star

    @property
    def density(self) -> float:
        # delta n / (rho_* n_ref) from delta n / n_norm, same for the energy moment
        return 1.0 / self.rho_star

    @property
    def flow(self) -> float:
        # delta (n v_par) / (rho_* n_ref v_thref) from delta (n v_par) / (n_norm c_s)
        return 1.0 / (SQRT2 * self.rho_star)

    @property
    def moment_file(self) -> float:
        # cgyro moment files hold internal / rho
        return self.rho / self.rho_star

    @property
    def flux_gb(self) -> float:
        # gamma_cgyro / (de pflux_gyx) and q_cgyro / (de tmp eflux_gyx), gyrobohm units of both
        return 2.0 * SQRT2 * self.b_u**2 / self.a**2

    @property
    def momentum_gb(self) -> float:
        # parallel part of pi_cgyro (without its jxvec term) / (mas de vthrat vflux_gyx)
        return 4.0 * self.b_u**2 / self.a

    @property
    def ql_ratio(self) -> float:
        # gyaradax per-mode flux / sum |phi_n|^2 = ql_ratio times the cgyro linear flux
        return SQRT2 * self.ky_cgyro

    # gyaradax f_mn = exp(-e) / pi^1.5 at the cgyro energy e = m v^2 / (2 t), de = 1
    def maxwellian(self, energy: Any) -> Any:
        return np.exp(-np.asarray(energy)) / math.pi**1.5

    # takes a cgyro distribution over f0 (h_x or cap_h) to gyaradax f, g or h at that energy
    def distribution(self, energy: Any) -> Any:
        return self.maxwellian(energy) / self.rho_star

    def as_dict(self) -> dict[str, float]:
        """Inputs and every factor, for logs and notes."""
        names = (
            "rho_star time rate length kperp ky bfield beta betaprime phi apar bpar density flow "
            "moment_file flux_gb momentum_gb ql_ratio"
        ).split()
        out = {k: float(v) for k, v in vars(self).items()}
        out.update({k: float(getattr(self, k)) for k in names})
        return out


def cgyro_units(
    deck: "CgyroDeck", check_equilibrium: bool = True, rtol: float = 1e-4
) -> CgyroUnits:
    """Unit factors of a CGYRO deck.

    With ``check_equilibrium`` the deck's ``out.cgyro.equilibrium``, when present,
    must agree with the computed rho, b_u and beta_* (CGYRO prints B_ref / B_unit
    as b_gs2).

    Args:
        deck: The CGYRO deck.
        check_equilibrium: Compare against CGYRO's printed equilibrium.
        rtol: Relative tolerance of that check; the file has 5 significant digits.

    Returns:
        The unit factors.
    """
    q, rmin = abs(deck["Q"]), deck["RMIN"]
    kthnorm, b_u = miller_reference(q, deck["S"], deck.eps, deck.miller())
    units = CgyroUnits(
        a=deck["RMAJ"],
        eps=deck.eps,
        q=q,
        b_u=b_u,
        kthnorm=kthnorm,
        rho=abs(deck["KY"] * rmin / q),
        ky_cgyro=deck["KY"],
        dens_ele=deck.electron.dens,
        temp_ele=deck.electron.temp,
        betae_unit=deck["BETAE_UNIT"],
        beta_star=deck.beta_star,
    )
    eq = read_equilibrium(deck.path) if check_equilibrium else None
    if eq is not None:
        for name, ours, theirs in (
            # cgyro prints rho with the sign of BTCCW (cgyro_make_profiles.F90 rho = -btccw ...)
            ("rho", units.rho, abs(eq["rho"])),
            ("1/b_gs2", b_u, 1.0 / eq["b_gs2"]),
            ("beta_star", units.beta_star, eq["beta_star"]),
        ):
            if abs(ours - theirs) > rtol * abs(theirs):
                raise ValueError(
                    f"{deck.path}: {name} = {ours:.6g} here, {theirs:.6g} in out.cgyro.equilibrium"
                )
    return units
