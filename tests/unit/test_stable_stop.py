"""Early stable stop of nonlinear runs: decaying runs stop, buried growing modes and real fluxes do not."""

from types import SimpleNamespace

import numpy as np

from gyaradax.diagnostics.stable import StableStop

NKY = 6


def _phi(amplitudes):
    # spectral phi (s, kx, ky) whose ky energy is amplitude**2 per ky
    phi = np.zeros((2, 3, NKY), np.complex128)
    phi[0, 0, :] = amplitudes
    return phi


def _feed(stop, amp, flux, dt=2.2, t0=0.0, t_end=500.0):
    t = t0
    while t < t_end - 1e-9:
        t += dt
        fluxes = np.full((2, 3), flux(t))
        reason = stop.observe(SimpleNamespace(time=t), fluxes, _phi(amp(t)))
        if reason:
            return reason, t
    return None, t


def _decaying(t):
    return np.r_[1.0, 1e-3 * np.exp(-np.linspace(0.02, 0.1, NKY - 1) * t)]


def test_decaying_run_stops_after_t_min():
    reason, t = _feed(StableStop(), _decaying, lambda t: 1e-4 * np.exp(-0.05 * t))
    assert reason == "stable" and 50.0 <= t < 60.0


def test_real_flux_never_stops():
    assert _feed(StableStop(), _decaying, lambda t: 2e-3)[0] is None


def test_growing_flux_never_stops():
    assert _feed(StableStop(), _decaying, lambda t: 1e-9 * np.exp(0.01 * t))[0] is None


def test_buried_growing_mode_does_not_stop():
    # a decaying transient over a mode growing at 0.005 and 100 times weaker: ky 2 looks damped early
    def amp(t):
        a = _decaying(t)
        a[2] = 1e-3 * np.exp(-0.08 * t) + 1e-5 * np.exp(0.005 * t)
        return a

    assert _feed(StableStop(), amp, lambda t: amp(t)[2] ** 2)[0] is None


def test_slowly_damped_mode_stops_only_once_its_rate_settles():
    # rate of ky 1 approaches -0.01 from below; the projection holds the stop until it flattens
    def amp(t):
        a = _decaying(t)
        a[1] = 1e-3 * np.exp(-0.01 * t) + 1e-3 * np.exp(-0.2 * t)
        return a

    reason, t = _feed(StableStop(), amp, lambda t: 1e-6 * np.exp(-0.02 * t))
    assert reason == "stable" and t > 50.0


def test_resume_continues_the_run_folder_history(tmp_path):
    t = np.arange(2.2, 44.1, 2.2)
    energy = np.stack([_decaying(x) ** 2 for x in t])
    np.savez(tmp_path / "kyspec.npz", time=t, ky_spec=energy, step=np.arange(t.size))
    np.savez(tmp_path / "fluxes.npz", time=t, fluxes=np.full((t.size, 2, 3), 1e-6), step=np.arange(t.size))
    stop = StableStop(run_dir=str(tmp_path))
    reason, t_stop = _feed(stop, _decaying, lambda t: 1e-6, t0=33.0)
    # samples after the restart time are dropped; the window is full at once
    assert reason == "stable" and 50.0 <= t_stop < 53.0
    assert np.all(np.diff(stop.times) > 0)


def test_collapsed_amplitudes_stop_as_stable_without_floating_point_errors():
    # the amplitude collapses through subnormal energies to exact zero, rates read about -1e10 before the floor
    def amp(t):
        a = _decaying(t)
        if t > 40.0:
            a[1:] = a[1:] * np.exp(-1e10 * (t - 40.0)) if t < 60.0 else 0.0
        return a

    with np.errstate(divide="raise", invalid="raise", over="raise"):
        reason, t = _feed(StableStop(), amp, lambda t: 0.0 if t > 60.0 else 1e-6 * np.exp(-0.05 * t))
    assert reason == "stable" and 50.0 <= t < 60.0


def test_all_modes_at_zero_stop_as_stable():
    stop = StableStop()
    reason, t = _feed(stop, lambda t: np.r_[1.0, np.zeros(NKY - 1)], lambda t: 0.0)
    assert reason == "stable" and 50.0 <= t < 53.0 and stop.message.startswith("stable")


def test_non_finite_fields_or_fluxes_never_stop():
    nan_phi = lambda t: np.r_[1.0, np.full(NKY - 1, np.nan)] if t > 30.0 else _decaying(t)
    inf_phi = lambda t: np.r_[1.0, np.full(NKY - 1, np.inf)] if t > 30.0 else _decaying(t)
    assert _feed(StableStop(), nan_phi, lambda t: 1e-6)[0] is None
    assert _feed(StableStop(), inf_phi, lambda t: 1e-6)[0] is None
    assert _feed(StableStop(), _decaying, lambda t: np.nan if t > 30.0 else 1e-6)[0] is None
