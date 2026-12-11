"""Early stable stop for nonlinear runs: ends a run whose fluxes are tiny and whose every ky mode decays."""

from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np

# thresholds in GKW gyro-Bohm units and R_ref / v_th,ref
T_MIN = 50.0
WINDOW = 40.0
FLUX_MAX = 1e-3
GAMMA_MAX = -0.005
HORIZON = 100.0
MIN_SAMPLES = 6
# a mode decaying faster than this is gone; its rate is held here so round-off does not read as drift
RATE_FLOOR = -1.0


def _slope(t: np.ndarray, y: np.ndarray) -> float:
    t = t - t.mean()
    return float((t * (y - y.mean())).sum() / (t * t).sum())


def mode_rates(times: np.ndarray, energy: np.ndarray) -> np.ndarray:
    """Least-squares growth rate per ky of the amplitude ``sqrt(energy)``, at least ``RATE_FLOOR``.

    A mode whose energy reaches zero (underflow) within the samples is gone and gets ``RATE_FLOOR``.
    """
    out = np.full(energy.shape[1], RATE_FLOOR)
    alive = (energy > 0).all(axis=0)
    for k in np.flatnonzero(alive):
        out[k] = max(0.5 * _slope(times, np.log(energy[:, k])), RATE_FLOOR)
    return out


class StableStop:
    """Stops a nonlinear run as stable once, over the last ``window`` time units after ``t_min``:

    - every particle and heat flux of every species stays below ``flux_max`` in absolute value,
      and the largest of them does not grow over the second half of the window;
    - every ky > 0 mode of phi decays at a rate of at least ``-gamma_max`` over the second half;
    - extrapolating each mode's growth rate linearly over ``horizon`` from its change between the two
      halves still gives a rate below ``gamma_max``, so a decaying transient over a weakly growing
      mode does not count as stable.

    ``ds`` is the field-line weight of ``phi_spectra``, so the phi energies continue the ``ky_spec`` of
    ``kyspec.npz``. A resumed run starts from the history in ``fluxes.npz`` and ``kyspec.npz`` up to its
    restart time.
    """

    exit_code = 0
    stopped = "decayed"

    def __init__(self, run_dir: Optional[str] = None, ds: float = 1.0, t_min: float = T_MIN, window: float = WINDOW,
                 flux_max: float = FLUX_MAX, gamma_max: float = GAMMA_MAX, horizon: float = HORIZON):
        self.ds = float(ds)
        self.t_min, self.window, self.flux_max = float(t_min), float(window), float(flux_max)
        self.gamma_max, self.horizon = float(gamma_max), float(horizon)
        self.times: list[float] = []
        self.flux: list[float] = []
        self.energy: list[np.ndarray] = []
        self.message = ""
        if run_dir:
            self._load(run_dir)

    def _load(self, run_dir: str) -> None:
        fp, kp = os.path.join(run_dir, "fluxes.npz"), os.path.join(run_dir, "kyspec.npz")
        if not (os.path.isfile(fp) and os.path.isfile(kp)):
            return
        with np.load(fp) as f, np.load(kp) as k:
            n = min(len(f["time"]), len(k["time"]))
            q = np.asarray(f["fluxes"], float)[:n]
            self.times = list(np.asarray(f["time"], float)[:n])
            self.flux = list(np.abs(q.reshape(n, -1, 3)[..., :2]).max(axis=(1, 2)))
            self.energy = list(np.asarray(k["ky_spec"], float)[:n])

    def observe(self, state: Any, fluxes: Any, phi: Any) -> Optional[str]:
        t = float(np.ravel(np.asarray(state.time))[0])
        while self.times and self.times[-1] >= t:
            self.times.pop()
            self.flux.pop()
            self.energy.pop()
        q = np.abs(np.asarray(fluxes, float).reshape(-1, 3)[:, :2])
        self.times.append(t)
        self.flux.append(float(q.max()))
        # same normalization as ky_spec in kyspec.npz
        self.energy.append(self.ds * np.sum(np.abs(np.asarray(phi, np.complex128)) ** 2, axis=(0, 1)))
        return self._check()

    def _check(self) -> Optional[str]:
        times = np.asarray(self.times)
        t = times[-1]
        if t < self.t_min or t - times[0] < self.window:
            return None
        w = np.flatnonzero(times >= t - self.window - 1e-9)
        if len(w) < MIN_SAMPLES:
            return None
        flux = np.asarray(self.flux)[w]
        if not np.all(np.isfinite(flux)) or flux.max() >= self.flux_max:
            return None
        half = len(w) // 2
        early, late = w[: half + 1], w[half:]
        if _slope(times[late], np.log(np.maximum(np.asarray(self.flux)[late], np.finfo(float).tiny))) > 0:
            return None
        energy = np.asarray(self.energy)[w, 1:]
        if not np.all(np.isfinite(energy)):
            return None
        early, late = early - w[0], late - w[0]
        times = times[w]
        g_early, g_late = mode_rates(times[early], energy[early]), mode_rates(times[late], energy[late])
        if g_late.max() >= self.gamma_max:
            return None
        span = times[late].mean() - times[early].mean()
        projected = g_late + np.maximum(g_late - g_early, 0.0) / span * self.horizon
        if projected.max() >= self.gamma_max:
            return None
        k = int(np.argmax(projected)) + 1
        self.message = (
            f"stable: fluxes below {self.flux_max:g} and every ky mode decaying over t={t - self.window:.1f}-{t:.1f} "
            f"(slowest ky index {k}, rate {g_late[k - 1]:+.4f}, projected {projected[k - 1]:+.4f} after {self.horizon:g})"
        )
        return "stable"
