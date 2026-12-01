"""Reference units of each code relative to gyaradax (GKW) and the factors between them.

A code's normalisation is described by its reference length, velocity, field,
temperature, density and mass in GKW units (R_ref, v_th,ref = sqrt(2 T_ref / m_ref),
B_ref, T_ref, n_ref, m_ref). Every factor here is "GKW value = factor * code value".
Gyrobohm fluxes are n v rho^2 / L^2 (particles) and n T v rho^2 / L^2 (heat) of each
code's references. Codes that divide the radial flux by the flux-surface average of
abs(grad x) (GX) carry that average in ``flux_area``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

SQRT2 = math.sqrt(2.0)


@dataclass(frozen=True)
class Reference:
    """References of one code's normalisation, in GKW units.

    Attributes:
        code: Code name.
        length: L_code / R_ref.
        velocity: v_code / v_th,ref.
        bfield: B_code / B_ref.
        temperature: T_code / T_ref.
        density: n_code / n_ref.
        mass: m_code / m_ref.
        binormal: kthrho (GKW) per unit of the code's binormal wavenumber.
        flux_area: GKW flux per unit of the code's flux after the gyrobohm factor
            (the average of abs(grad x) for codes that divide by it, else 1).
        frequency_sign: +1 when the code's real frequency has GKW's sign, -1 otherwise.
    """

    code: str
    length: float = 1.0
    velocity: float = 1.0
    bfield: float = 1.0
    temperature: float = 1.0
    density: float = 1.0
    mass: float = 1.0
    binormal: float = 1.0
    flux_area: float = 1.0
    frequency_sign: float = 1.0

    @property
    def time(self) -> float:
        # t_gkw = time * t_code
        return self.length / self.velocity

    @property
    def rate(self) -> float:
        # gamma_gkw = rate * gamma_code, omega_gkw = frequency_sign * rate * omega_code
        return self.velocity / self.length

    @property
    def rho(self) -> float:
        # rho_code / rho_ref
        return self.mass * self.velocity / self.bfield

    @property
    def kperp(self) -> float:
        # k rho_ref = kperp * k rho_code, for k_x and abs(k_perp)
        return 1.0 / self.rho

    @property
    def particle_flux(self) -> float:
        # gyrobohm particle flux of the code over gkw's, times flux_area
        return self.flux_area * self.density * self.velocity * self.rho**2 / self.length**2

    @property
    def heat_flux(self) -> float:
        return self.particle_flux * self.temperature

    @property
    def momentum_flux(self) -> float:
        # parallel momentum flux in n m v^2 rho^2 / L units of each code
        return self.flux_area * self.density * self.mass * self.velocity**2 * self.rho**2 / self.length

    def as_dict(self) -> dict[str, float]:
        """Inputs and derived factors, for logs."""
        out = asdict(self)
        for k in ("time", "rate", "rho", "kperp", "particle_flux", "heat_flux", "momentum_flux"):
            out[k] = getattr(self, k)
        return out


GKW = Reference("gkw")


def convert(value: float, src: Reference, dst: Reference, kind: str) -> float:
    """Convert a value between two codes' units.

    Args:
        value: Value in ``src`` units.
        src: Source references.
        dst: Destination references.
        kind: ``time``, ``rate``, ``frequency``, ``ky``, ``kperp``, ``particle_flux``,
            ``heat_flux`` or ``momentum_flux``.

    Returns:
        The value in ``dst`` units.
    """
    if kind == "frequency":
        return value * src.rate * src.frequency_sign / (dst.rate * dst.frequency_sign)
    if kind == "ky":
        return value * src.binormal / dst.binormal
    factor = {k: getattr(src, k) / getattr(dst, k) for k in ("time", "rate", "kperp", "particle_flux", "heat_flux", "momentum_flux")}
    if kind not in factor:
        raise ValueError(f"unknown kind {kind!r}")
    return value * factor[kind]
