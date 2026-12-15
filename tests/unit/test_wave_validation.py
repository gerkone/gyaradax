"""Wave theory, branch selection, complex diagnostics and matched controls."""

from dataclasses import asdict

import numpy as np
import pytest
from scipy.special import i0e

from verification import theory as th
from verification import wave_theory as wt


def test_slab_marginal_point_and_signed_shift():
    w, a = wt.marginal(0.5)
    np.testing.assert_allclose([w, a], [1.0526308382243859, 2.144598055156229], atol=1e-13)
    for factor, expected in ((0.9, -0.05094072), (1, 0), (1.1, 0.04704821)):
        p = wt.model("K4", drive=factor)
        pole = wt.frequency(p)
        assert pole.imag == pytest.approx(expected, abs=1e-8)
        if factor == 1:
            assert pole.real == pytest.approx(w)
    rows = list(th.threshold_results([0.9 * a, 1.1 * a], [-0.06, 0.04], a))
    assert rows[-1]["measured"] == pytest.approx(0.02)
    with pytest.raises(ValueError, match="bracket"):
        list(th.threshold_results([1, 2], [0.1, 0.2], a))


@pytest.mark.parametrize("case", ["K1", "K2", "K3", "E1", "E4"])
def test_independent_scalar_dispersion(case):
    p = wt.model(case)
    w = wt.frequency(p)
    species = [sp[:4] for sp in p.species]
    residual = th.kn.uniform_dispersion(w, p.k, 1, p.beta, species, 1 if p.adiabatic else None)
    assert abs(residual) < 1e-10
    assert w.imag < 0 < w.real
    if not p.adiabatic:
        assert sum(z * n for _, z, _, n in species) == pytest.approx(0)


def test_physical_electron_damping_and_branch_selection():
    p = wt.model("K2", me=wt.ME, te=20)
    assert wt.frequency(p) == pytest.approx(3.2843090864 - 0.02879560974j)
    for case in ("K5", "K6"):
        w = wt.frequency(wt.model(case))
        assert w.real < 0 < w.imag
    p = wt.model("K7")
    w = wt.frequency(p)
    assert w.imag > 0
    assert abs(wt.response(p, w, order=160)[0][0, 0]) < 1e-7
    with pytest.raises(ValueError, match="Landau"):
        wt.distribution(p, -1j, np.ones((2, 1)), np.ones((1, 2)))


def test_compressive_and_alfven_polarization():
    for beta in (0.1, 1.0, 10.0, 100.0):
        p = wt.model("E2", beta=beta)
        slow = wt.frequency(p)
        assert slow.imag < 0
        if beta >= 1:
            assert abs(slow.real) < 1e-9
        else:
            assert slow.real > 1
        q = wt.model("E3", beta=beta)
        shear = wt.frequency(q)
        assert shear.real > 0 and shear.imag < 0
        assert abs(slow - shear) > 0.05
        for model, w in ((p, slow), (q, shear)):
            v = wt.polarization(model, w)
            assert min(abs(v[:3])) > 1e-6
            assert np.linalg.norm(wt.response(model, w)[0] @ v[:3]) < 1e-10
            # Physical f must source the parallel current directly.
            current = sum(
                z * n * np.sqrt(t / m) * v[4 + i * 4]
                for i, (m, z, t, n, *_) in enumerate(model.species)
            )
            assert model.k**2 * v[1] == pytest.approx(beta * current, abs=1e-10)


def test_complex_pencil_and_rescoring(tmp_path):
    p = wt.model("E3")
    t = np.linspace(0, 16, 200)
    w = wt.frequency(p)
    v = wt.polarization(p, w)
    # A stronger off-branch oscillation must not be assigned to the shear wave.
    signals = np.exp(-1j * w * t[:, None]) * v + 3j * np.exp(1.7j * t[:, None])
    path = tmp_path / "wave.npz"
    th.cm.save_npz(
        path, t=t, signals=signals, meta=dict(model=asdict(p), channels=p.channels, fit_start=2)
    )
    data = th.cm.load_npz(path)
    rows = list(th.score("E3", data))
    assert max(r["absolute_error"] for r in rows) < 1e-9
    assert any("Epar" in r["observable"] for r in rows)
    with pytest.raises(ValueError, match="mismatch"):
        list(th.score("K1", data))
    data["signals"][2, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid"):
        list(th.score("E3", data))


def test_pitch_reference_initial_value_and_refinement():
    p = wt.model("C2")
    t = np.linspace(0, 8, 241)
    ref = wt.pitch_trace(p, t)
    expected = np.exp(-(p.k**2) / 4) / (2 - i0e(p.k**2 / 2))
    assert ref[0, 0] == pytest.approx(expected)
    assert np.max(abs(ref - wt.pitch_trace(p, t, 56, 8))) < 5e-5
    assert np.max(abs(ref - wt.pitch_trace(wt.model("C2", nu=0), t))) > 0.01


def test_alfven_collision_harmonics():
    p = wt.model("N1")
    t = np.linspace(0, 2 * np.pi * np.sqrt(p.beta), 33)
    modes = wt.collision_modes(p, t, 8)
    np.testing.assert_allclose(modes[0, 2:], 0, atol=1e-14)
    np.testing.assert_allclose(modes[8, 2], [0, -0.64j], atol=1e-14)
    assert abs(modes[-1, 2, 1]) < 1e-14
    assert abs(modes[-1, 3, 0]) > 0.01
    half = wt.collision_modes(p, t, 4)
    np.testing.assert_allclose(half * np.array([2, 2, 4, 8, 8])[None, :, None], modes)


def test_recurrence_guard():
    from verification.wave_run import window

    with pytest.raises(ValueError, match="recurrence"):
        window(wt.model("K2", me=wt.ME), dict(nvpar=128, vpmax=4.0))


def test_scan_and_collision_scoring():
    t = np.linspace(0, 10, 161)
    scan, signals = [], []
    for drive in (0.9, 1.0, 1.1):
        p = wt.model("K4", drive=drive)
        w = wt.frequency(p)
        scan.append(dict(model=asdict(p), channels=p.channels, fit_start=2))
        signals.append(np.exp(-1j * w * t[:, None]) * wt.polarization(p, w))
    data = dict(meta=dict(scan[1], scan=scan), signals=np.stack(signals), t=t)
    rows = list(th.score("K4", data))
    assert rows[-1]["observable"] == "critical_omega"
    assert max(r["absolute_error"] for r in rows) < 1e-10
    scan[0]["model"]["k"] = 0.6
    with pytest.raises(ValueError, match="gradient"):
        list(th.score("K4", data))

    p = wt.model("N1")
    t = np.linspace(0, np.pi, 33)
    signals = np.stack([wt.collision_modes(p, t, a) for a in (8, 4)])
    meta = dict(model=asdict(p), amplitude=8, modes=wt.COLLISION_MODES)
    rows = list(th.score("N1", dict(t=t, signals=signals, meta=meta)))
    assert max(r["absolute_error"] for r in rows) < 1e-10


def test_compressive_branch_rejects_nearer_oscillatory_pole():
    point = wt.model("E2", beta=10)
    t = np.linspace(0, 10, 241)
    y = np.exp(-0.53 * t) + 0.01 * np.cos(0.31 * t)
    w, _, _ = th.fit_mode(point, t, np.tile(y[:, None], (1, 3)), 2.0, -0.047j)
    assert w == pytest.approx(-0.53j)


def test_campaign_plan():
    from verification.campaign import plan
    from verification.wave_run import window

    runs = list(plan())
    assert len({name for name, _, _ in runs}) == len(runs)
    assert {args.case for _, args, _ in runs} == set(wt.CASES)
    groups = {}
    for name, args, steps in runs:
        label, tag = name.split("/")
        groups.setdefault(label, []).append((tag, args, steps))
        if args.case != "N1":
            window(wt.model(args.case, beta=args.beta), {"nvpar": args.nvpar, "vpmax": 4.0})
    for group in groups.values():
        spatial = [
            (a, n) for tag, a, n in group if tag.startswith("s") and not tag.startswith("sub")
        ]
        assert len({(a.nvpar, a.nmu, n) for a, n in spatial}) == 1
        assert len({(a.ns, a.damping, a.strength) for a, _ in spatial}) == 15
        for axis in ("nvpar", "nmu", "substeps"):
            base = next(item for item in group if item[0] == "s24-upwind0.1")
            series = [base] + [item for item in group if item[0].startswith(axis)]
            assert len({n if axis == "substeps" else getattr(a, axis) for _, a, n in series}) == 3
            assert (
                len(
                    {
                        tuple((k, v) for k, v in dict(vars(a), substeps=n).items() if k != axis)
                        for _, a, n in series
                    }
                )
                == 1
            )


def test_campaign_rejects_mismatched_timestep():
    import json

    from verification.campaign import plan, verify
    from verification.wave_run import window

    _, args, n = next(plan())
    meta = {
        "grid": {"ns": args.ns, "nvpar": args.nvpar, "nmu": args.nmu, "vpmax": 4.0},
        "model": json.loads(json.dumps(asdict(wt.model(args.case, beta=args.beta)))),
        "dt": 0.1 / n,
        "substeps": n,
        "parallel_closure": "sbp_4_2_linked",
        "sbp_damping": args.damping,
        "disp_par": args.strength,
        "precision": "fp64",
    }
    start, end, rec = window(wt.model(args.case, beta=args.beta), meta["grid"])
    meta.update(fit_start=start, t_rec=rec, dt=end / 240 / n)
    data = {"meta": meta, "t": np.linspace(0, end, 241)}
    verify(data, args, n)
    meta["linear_dt_limit"] = end / 240 / (n - 0.5) / args.safety
    verify(data, args, None)
    meta["linear_dt_limit"] *= 2
    with pytest.raises(ValueError, match="step count"):
        verify(data, args, None)
    meta["dt"] *= 2
    with pytest.raises(ValueError, match="campaign plan"):
        verify(data, args, n)
    # Internally consistent spacing can still omit half the planned observations.
    data["t"] = data["t"][::2]
    with pytest.raises(ValueError, match="campaign plan"):
        verify(data, args, n)
