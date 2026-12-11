"""Settle stop of linear runs: settled unstable rates, damped modes on their long mean, resumed history."""

from types import SimpleNamespace

import numpy as np

from gyaradax.diagnostics.settle import SettleStop


def _feed(stop, rate, dt=0.5, t0=0.0, t_end=400.0):
    t = t0
    while t < t_end:
        t += dt
        reason = stop.observe(SimpleNamespace(time=t, last_growth_rate=np.asarray(rate(t))), None, None)
        if reason:
            return reason, t
    return None, t


def test_converged_unstable_rates_settle():
    rate = lambda t: [0.0, 0.1 + 0.01 * np.exp(-t / 4), 0.05, -0.1]
    stop = SettleStop()
    reason, t = _feed(stop, rate)
    assert reason == "settled" and t < 100.0 and stop.message.startswith("settled")


def test_beating_modes_never_settle():
    rate = lambda t: [0.0, 0.1 + 0.02 * np.sin(2 * np.pi * t / 2.5), -0.1]
    assert _feed(SettleStop(), rate)[0] is None


def test_damped_modes_stop_on_their_long_mean():
    # the short-window rate of ky 1 swings above gamma_min, its mean is negative
    rate = lambda t: [0.0, -0.01 + 0.05 * np.sin(2 * np.pi * t / 15), -0.1]
    stop = SettleStop()
    reason, t = _feed(stop, rate)
    assert reason == "settled" and 200.0 <= t < 205.0 and stop.message.startswith("damped")


def test_resume_drops_the_rates_of_a_killed_leg(tmp_path):
    path = tmp_path / "growth.npz"
    t = np.arange(0.5, 150.5, 0.5)
    np.savez(path, time=t, growth=np.tile([0.0, -0.05, -0.1], (t.size, 1)), step=np.arange(t.size))
    stop = SettleStop(history=str(path))
    # restart at t 100: the samples after it are dropped, the run is damped from t 200 on
    reason, t_stop = _feed(stop, lambda t: [0.0, -0.05, -0.1], t0=100.0)
    assert reason == "settled" and 200.0 <= t_stop < 201.0
    assert np.all(np.diff(stop.times) > 0)


def test_beating_modes_settle_on_their_window_mean_after_mean_after():
    rate = lambda t: [0.0, 0.1 + 0.02 * np.sin(2 * np.pi * t / 2.5), -0.1]
    stop = SettleStop(mean_after=100.0)
    reason, t = _feed(stop, rate)
    assert reason == "settled" and 120.0 <= t < 121.0 and stop.message.startswith("settled (window mean)")


def test_drifting_window_mean_does_not_settle():
    # the mean keeps moving by 3e-4 per 60 time units
    rate = lambda t: [0.0, 0.1 + 5e-6 * t + 0.02 * np.sin(2 * np.pi * t / 2.5), -0.1]
    assert _feed(SettleStop(mean_after=0.0), rate)[0] is None
