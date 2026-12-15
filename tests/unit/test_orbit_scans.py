import numpy as np
import pytest

from verification import orbit_theory as ot
from verification.orbit_run import configuration


def test_refinement_axes():
    from workflows.orbits import plan

    for case in ot.CASES:
        for closure in ("native", "sbp_4_2_linked"):
            points = dict(plan(case, closure, 160))
            for name, options in points.items():
                m = configuration(case, **{k: v for k, v in options.items() if k != "substeps"})
                if name.startswith("box"):
                    assert m["vpmax"] / m["nvpar"] == 2.5 / 64
                if not name.startswith("time"):
                    assert options["substeps"] == 160


def test_suite_plan():
    from workflows.orbits import suite

    points = list(suite())
    assert [c for c, name, _ in points if c == name] == list(ot.CASES)
    assert len({name for _, name, _ in points}) == len(points)
    for case, _, opts in points:
        grid = dict(opts)
        assert grid.pop("substeps") > 0
        m = configuration(case, **grid)
        assert m["disp_par"] == 0
        if case == "M4":
            assert m["vpmax"] / m["nvpar"] == 2.5 / 128
    assert [opts["variant"] for case, _, opts in points if case == "M3"] == ["M3d"]
    assert configuration("M3")["variant"] == "M3d"


def test_matched_report(tmp_path, monkeypatch):
    from workflows import orbits

    def campaign():
        yield "M3", "M3", dict(variant="M3c")

    from workflows import physics

    reports = {}
    store = physics.archive(tmp_path)
    monkeypatch.setattr(store, "execute", lambda job, action: reports[job.name])
    for closure in orbits.CLOSURES:
        row = dict(reference=0.0, measured=0.1)
        data = dict(
            meta=configuration("M3", variant="M3c", closure=closure) | dict(dt=0.01),
            results=[
                dict(observable="max_relative_l2", **row),
                dict(observable="return_peak_resolved", reference=1, measured=0),
                dict(observable="bounce_period", reference=2, measured=2.1),
                dict(observable="phi_max", reference=0, measured=float(closure == "native")),
                dict(observable="ion_sum_max", reference=0, measured=0),
                dict(observable="electron_max", reference=0, measured=0),
            ],
        )
        reports[f"{closure}/M3"] = data
    orbits.comparison(store, campaign)
    report = (tmp_path / "comparison.md").read_text()
    assert "unresolved | unresolved" in report
    assert "M3 (native)" in report and "M3 (sbp_4_2_linked)" not in report
    data["meta"]["dt"] *= 2
    with pytest.raises(ValueError, match="Unmatched runs"):
        orbits.comparison(store, campaign)


def test_separatrix_plan():
    from workflows.orbits import separatrix

    points = list(separatrix())
    assert len({name for _, name, _ in points}) == len(points) == 16
    groups = {v: [] for v in ot.M3_VARIANTS}
    for case, _, opts in points:
        m = configuration(case, **{k: v for k, v in opts.items() if k != "substeps"})
        groups[m["variant"]].append(m)
    fixed = groups["M3b"]
    assert {m["pitch"] for m in fixed} == {0.8, 0.9, 0.95, 1.05, 1.1, 1.2}
    assert len({(m["ns"], m["nvpar"], ot.duration(m)) for m in fixed}) == 1
    for m in fixed:
        assert ot.shell_parameters(m)[1] == 0.05
        s, v, _ = ot.grid(m)
        invariant = v[:, None] ** 2 + np.sin(np.pi * s) ** 2
        y = ot.exact(m, np.array([0.0]))[0]
        assert np.any(y)
        assert not np.any(y[(invariant - 1) * (m["pitch"] - 1) <= 0])
    for pitch in (0.95, 1.05):
        group = [m for m in groups["M3c"] if m["pitch"] == pitch]
        spans = [m["midplane_support_intervals"] for m in group]
        np.testing.assert_allclose(spans, [8, 16, 32], rtol=0.1)
        assert all(ot.shell_parameters(m) == (pitch, 0.05) for m in group)
        assert len({(m["vpmax"], m["ns"] / m["nvpar"]) for m in group}) == 1
