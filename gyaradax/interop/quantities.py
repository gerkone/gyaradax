"""Integrated quantities of a run (time axis, growth rates, frequencies, fluxes) with their units."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from gyaradax.interop.units import Reference


@dataclass(frozen=True)
class Integrated:
    """Time traces of one run in the units named by ``units``.

    Fluxes are per species in the gyrobohm units of the references (reference density
    and temperature, not the species' own). Arrays are (time, ky) for ``gamma`` and
    ``omega`` and (time, species) for the fluxes; any of them may be None.

    Attributes:
        code: Code that produced the run.
        reference: That code's references in GKW units.
        units: ``native`` or ``gkw``.
        time: Time axis.
        ky: Binormal wavenumbers of the ``gamma`` / ``omega`` columns.
        gamma: Growth rates.
        omega: Real frequencies.
        species: Species names, in the code's order.
        particle_flux: Particle fluxes.
        heat_flux: Heat fluxes.
        momentum_flux: Parallel momentum fluxes.
        meta: Free-form notes (files read, flux definitions).
    """

    code: str
    reference: Reference
    units: str = "native"
    time: np.ndarray | None = None
    ky: np.ndarray | None = None
    gamma: np.ndarray | None = None
    omega: np.ndarray | None = None
    species: tuple[str, ...] = ()
    particle_flux: np.ndarray | None = None
    heat_flux: np.ndarray | None = None
    momentum_flux: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def to_gkw(self) -> "Integrated":
        """The same traces in gyaradax (GKW) units."""
        if self.units == "gkw":
            return self
        r = self.reference

        def scale(x, f):
            return None if x is None else np.asarray(x, dtype=float) * f

        return replace(
            self,
            units="gkw",
            reference=r,
            time=scale(self.time, r.time),
            ky=scale(self.ky, r.binormal),
            gamma=scale(self.gamma, r.rate),
            omega=scale(self.omega, r.rate * r.frequency_sign),
            particle_flux=scale(self.particle_flux, r.particle_flux),
            heat_flux=scale(self.heat_flux, r.heat_flux),
            momentum_flux=scale(self.momentum_flux, r.momentum_flux),
        )

    def final(self, window: float = 0.0) -> dict[str, np.ndarray | None]:
        """Growth rate, frequency and fluxes averaged over the last ``window`` of the time axis (last sample at 0)."""
        if self.time is None:
            raise ValueError(f"{self.code}: no time axis")
        t = np.asarray(self.time, dtype=float)
        sel = t >= t[-1] - window if window > 0 else np.arange(len(t)) == len(t) - 1
        out = {}
        for k in ("gamma", "omega", "particle_flux", "heat_flux", "momentum_flux"):
            v = getattr(self, k)
            if v is None:
                out[k] = None
            elif len(v) != len(t):
                # final-only values (e.g. gene omega.dat)
                out[k] = np.asarray(v)[-1]
            else:
                out[k] = np.nanmean(np.asarray(v)[sel], axis=0)
        return out


def growth_from_amplitude(t: np.ndarray, amp: np.ndarray, window: float) -> tuple[float, float]:
    """Growth rate and frequency of a complex mode amplitude over the last ``window`` in time.

    Fits log(amp) by least squares: the real part's slope is the growth rate, the
    unwrapped phase's slope is minus the frequency (GKW's exp(-i omega t)).

    Args:
        t: Times.
        amp: Complex amplitudes.
        window: Fit window at the end of the trace.

    Returns:
        ``(gamma, omega)``.
    """
    t = np.asarray(t, dtype=float)
    amp = np.asarray(amp, dtype=complex)
    sel = t >= t[-1] - window
    gamma = np.polyfit(t[sel], np.log(np.abs(amp[sel])), 1)[0]
    omega = -np.polyfit(t[sel], np.unwrap(np.angle(amp[sel])), 1)[0]
    return float(gamma), float(omega)

