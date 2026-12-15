"""Settle stop for linear runs: ends a run once its growth rates have converged or every mode is damped."""

from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np

GAMMA_MIN = 0.02
WINDOW, RTOL = 6.0, 1e-5
DAMPED_WINDOW = 200.0
MEAN_WINDOW, MEAN_ATOL = 60.0, 1e-4


class SettleStop:
    """Stops a linear run once every ky > 0 with a mean growth rate above ``GAMMA_MIN`` varies by less
    than ``RTOL`` (relative std) over ``WINDOW``, or every ky's mean over ``DAMPED_WINDOW`` is below
    ``GAMMA_MIN``. A resumed run starts from the rates in ``growth.npz`` up to its restart time.

    With ``mean_after`` set, from that time on the run also stops once the mean growth rate of every ky
    above ``GAMMA_MIN`` changes by at most ``MEAN_ATOL`` between two successive ``MEAN_WINDOW`` windows.
    This settles modes that keep oscillating (two eigenmodes of close growth rate beating) and never meet
    the ``RTOL`` rule."""

    exit_code = 0

    def __init__(self, history: Optional[str] = None, mean_after: Optional[float] = None):
        self.times: list[float] = []
        self.rates: list[np.ndarray] = []
        self.message = ""
        self.mean_after = mean_after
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
        if self.mean_after is not None and t >= self.mean_after and t - times[0] >= 2 * MEAN_WINDOW:
            first = rates[(times > t - 2 * MEAN_WINDOW) & (times <= t - MEAN_WINDOW)]
            second = rates[times > t - MEAN_WINDOW]
            if len(first) >= 3 and len(second) >= 3:
                m1, m2 = first.mean(axis=0), second.mean(axis=0)
                up = m2 > GAMMA_MIN
                if up.any() and np.all(np.abs(m2 - m1)[up] <= MEAN_ATOL):
                    self.message = (
                        f"settled (window mean): largest {MEAN_WINDOW:g}-t mean growth rate {m2.max():.6f}, "
                        f"change at most {np.abs(m2 - m1)[up].max():.1e} at t={t:.2f}"
                    )
                    return "settled"
        return None
