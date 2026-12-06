"""Settle stop for linear runs: ends a run once its growth rates have converged or every mode is damped."""

from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np

# exit code of a run stopped because it settled (a normal end)
EXIT_SETTLED = 0
WINDOW = 6.0
RTOL = 1e-5
TOL = 1e-9
GAMMA_MIN = 0.02
SECULAR = 200.0


class SettleStop:
    """Stops a linear run once its growth rates per ky (ky > 0) have settled or are all damped.

    Settled: every ky whose mean growth rate over the last ``window`` time units exceeds
    ``gamma_min`` has a standard deviation below ``tol + rtol * |mean|`` over that window.
    Damped: every ky has a mean growth rate below ``gamma_min`` over the last ``secular`` time
    units (near-degenerate damped modes make the short-window rate swing above zero, so a
    damped run is judged on the long mean). A resumed run starts from the rates in
    ``growth.npz`` up to its restart time.
    """

    def __init__(self, window: float = WINDOW, rtol: float = RTOL, tol: float = TOL,
                 gamma_min: float = GAMMA_MIN, secular: float = SECULAR, history: Optional[str] = None):
        self.window, self.rtol, self.tol = float(window), float(rtol), float(tol)
        self.gamma_min, self.secular = float(gamma_min), float(secular)
        self.times: list[float] = []
        self.rates: list[np.ndarray] = []
        self.message = ""
        self.exit_code = EXIT_SETTLED
        if history and os.path.isfile(history):
            with np.load(history) as h:
                self.times = [float(t) for t in np.ravel(h["time"])]
                self.rates = [np.ravel(g).astype(np.float64) for g in h["growth"]]

    def observe(self, state: Any, fluxes: Any, phi: Any) -> Optional[str]:
        t = float(np.ravel(np.asarray(state.time))[0])
        # rates recorded past the restored state belong to a killed leg
        while self.times and self.times[-1] >= t - 1e-12:
            self.times.pop()
            self.rates.pop()
        self.times.append(t)
        self.rates.append(np.ravel(np.asarray(state.last_growth_rate)).astype(np.float64))
        times, rates = np.asarray(self.times), np.asarray(self.rates)[:, 1:]
        if t - times[0] >= self.secular:
            damped = rates[times > t - self.secular].mean(axis=0)
            if np.all(damped < self.gamma_min):
                self.message = (
                    f"damped: every ky's mean growth rate over the last {self.secular:g} time units "
                    f"is below {self.gamma_min:g} (largest {damped.max():+.4f}) at t={t:.2f}"
                )
                return "settled"
        if t - times[0] < self.window:
            return None
        late = rates[times > t - self.window]
        mean, std = late.mean(axis=0), late.std(axis=0)
        unstable = mean > self.gamma_min
        if unstable.any() and np.all(std[unstable] < self.tol + self.rtol * np.abs(mean[unstable])):
            k = int(np.argmax(mean)) + 1
            self.message = (
                f"settled: the {int(unstable.sum())} unstable ky vary by less than {self.rtol:g} "
                f"relative over {self.window:g} time units; largest growth rate {mean.max():.6f} "
                f"at ky index {k}, t={t:.2f}"
            )
            return "settled"
        return None
