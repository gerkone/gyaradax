"""Fit two exponentials to the GX complex rate on the three-turn Cyclone harmonic."""

from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


def fit(time, rate, lo, hi):
    train = (time >= lo) & (time <= hi)
    start = time[train][0]

    def prediction(parameters, t):
        a, b, ratio = parameters.view(complex)
        q = ratio * np.exp((b - a) * (t - start))
        return (a + b * q) / (1 + q)

    def residual(parameters):
        return (prediction(parameters, time[train]) - rate[train]).view(float)

    initial = np.array([.30 + 1.3j, .18 - .7j, .1 + .1j])
    solution = least_squares(residual, initial.view(float))
    if not solution.success:
        raise RuntimeError(solution.message)
    modes = solution.x.view(complex)[:2]
    dominant = max(modes, key=lambda mode: mode.real)
    held_out = (time > hi) & (time <= 20.36)
    print(f"t = {lo:g} to {hi:g}, gamma = {dominant.real:.6f}, omega = {dominant.imag:.6f}")
    if held_out.any():
        error = prediction(solution.x, time[held_out]) - rate[held_out]
        print(f"  held-out complex RMS error = {np.sqrt(np.mean(abs(error)**2)):.6f}")


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "results/cyclone-gx-ky07.csv"
    t, omega, gamma = np.loadtxt(path, delimiter=",", skiprows=1, unpack=True)
    factor = 1.964187074644368  # GX rate to GKW rate for this deck
    for lo, hi in [(11, 18), (9, 20.36), (11, 20.36), (13, 20.36), (15, 20.36)]:
        fit(t / factor, (gamma + 1j * omega) * factor, lo, hi)
