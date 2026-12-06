"""Settle stop for linear runs: ends a run once its growth rates have converged or every mode is damped."""

from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np

GAMMA_MIN = 0.02
WINDOW, RTOL = 6.0, 1e-5
DAMPED_WINDOW = 200.0


class SettleStop:
    """Stops a linear run once every ky > 0 with a mean growth rate above ``GAMMA_MIN`` varies by less
    than ``RTOL`` (relative std) over ``WINDOW``, or every ky's mean over ``DAMPED_WINDOW`` is below
    ``GAMMA_MIN``. A resumed run starts from the rates in ``growth.npz`` up to its restart time."""

    exit_code = 0

    def __init__(self, history: Optional[str] = None):
        self.times: list[float] = []
        self.rates: list[np.ndarray] = []
        self.message = ""
        if history and os.path.isfile(history):
            with np.load(history) as h:
                self.times = list(np.ravel(h["time"]).astype(float))
                self.rates = list(np.asarray(h["growth"], float).reshape(len(self.times), -1))

    def observe(self, state: Any, fluxes: Any, phi: Any) -> Optional[str]:
        t = float(np.ravel(np.asarray(state.time))[0])
        while self.times and self.times[-1] >= t:
            self.times.pop()
            self.rates.pop()
        self.times.append(t)
        self.rates.append(np.ravel(np.asarray(state.last_growth_rate)).astype(float))
        times, rates = np.asarray(self.times), np.asarray(self.rates)[:, 1:]
        if t - times[0] >= DAMPED_WINDOW:
            mean = rates[times > t - DAMPED_WINDOW].mean(axis=0)
            if np.all(mean < GAMMA_MIN):
                self.message = f"damped: largest {DAMPED_WINDOW:g}-t mean growth rate {mean.max():+.4f} at t={t:.2f}"
                return "settled"
        if t - times[0] >= WINDOW:
            late = rates[times > t - WINDOW]
            mean, std = late.mean(axis=0), late.std(axis=0)
            up = mean > GAMMA_MIN
            if up.any() and np.all(std[up] <= RTOL * mean[up]):
                self.message = f"settled: largest growth rate {mean.max():.6f} at t={t:.2f}"
                return "settled"
        return None
