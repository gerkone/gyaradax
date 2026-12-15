"""Exercise the same archive, CLI and integrity checks for every plan."""

import json

import numpy as np
import pytest

from verification import theory as th
from workflows.__main__ import main, points


def test_workflow_replay_and_integrity(tmp_path, monkeypatch, capsys):
    from verification.orbit_run import configuration
    from workflows import physics

    case = next(c for c in points("rk") if c.name == "D1")
    store = physics.archive(tmp_path)
    with pytest.raises(ValueError, match="Unknown archive action"):
        store.execute(case, "publish")
    version = store.version.copy()
    monkeypatch.setattr(physics, "archive", lambda root: store)
    args = ["rk", str(tmp_path), "--case", case.name]
    with pytest.raises(SystemExit, match="1"):
        main(["summary", *args])
    assert "D1 missing" in capsys.readouterr().out

    meta = configuration(case.model, **{k: v for k, v in case.options.items() if k != "substeps"})
    t = np.linspace(0, th.ot.duration(meta), 17)
    meta.update(precision="fp64", substeps=6, samples=16, dt=t[1] / 6)
    d = dict(meta=meta, t=t, y=th.ot.exact(meta, t).copy(), leakage=np.zeros((len(t), 3)))
    sparse = {k: v[::2] for k, v in d.items() if k != "meta"}
    sparse["meta"] = dict(meta, samples=8, dt=2 * meta["dt"])
    store.save(case, sparse)
    with pytest.raises(ValueError, match="unexpected orbit inputs"):
        store.execute(case, "summary")
    store.save(case, d)
    main(["re-score", *args])
    path = tmp_path / "D1.json"
    assert json.loads(path.read_text())["status"] == "pass"
    from dataclasses import replace

    revised = dict(version, commit="docs-only", scoring="new scorer")
    stricter = replace(case, limits=dict(case.limits, curvature=0))
    store.version = revised
    report = store.execute(stricter, "re-score")
    assert report["status"] == "fail"
    assert report["limits"] == stricter.limits and report["revision"] == revised
    with pytest.raises(ValueError, match="stale"):
        store.version = dict(version, producer="changed")
        store.load(case)
    store.version = version.copy()
    d["y"][-1] *= 2
    store.save(case, d)
    with pytest.raises(SystemExit, match="1"):
        main(["summary", *args])
    assert "D1 fail" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="1"):
        main(["re-score", *args])
    record = json.loads(path.read_text())
    assert record["status"] == "fail" and record["results"]
    with pytest.raises(ValueError, match="stale"):
        store.version = dict(version, solver="changed")
        store.load(case)
    store.version = version.copy()
    manifest = tmp_path / "D1.run.json"
    original = manifest.read_text()
    manifest.write_text("null")
    with pytest.raises(ValueError, match="invalid run manifest"):
        store.load(case)
    changed = json.loads(original)
    changed["resolved"]["dt"] *= 2
    manifest.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="resolved inputs"):
        store.load(case)
    manifest.write_text(original)
    trace = tmp_path / "D1.npz"
    trace.write_bytes(trace.read_bytes()[:-1])
    with pytest.raises(ValueError, match="checksum"):
        store.load(case)
    trace.unlink()
    with pytest.raises(SystemExit, match="1"):
        main(["summary", *args])
    assert "D1 missing" in capsys.readouterr().out


@pytest.mark.parametrize(
    "plan, count", [("suite", 46), ("separatrix", 32), ("wave", 336), ("linear", 39), ("rk", 16)]
)
def test_shards_partition_the_plan(plan, count, capsys):
    def names(*args):
        main(["plan", plan, *args])
        return [r["name"] for r in json.loads(capsys.readouterr().out)]

    full = names()
    assert len(set(full)) == len(full) == count
    for i in range(3):
        assert names("--count", "3", "--shard", str(i)) == full[i::3]


@pytest.mark.parametrize(
    "args",
    [
        ["plan", "wave", "--group", "missing"],
        ["plan", "linear", "--case", "unknown"],
        ["plan", "rk", "--count", "0"],
        ["plan", "M4"],
        ["plan", "suite", "--substeps", "2"],
        ["report", "wave", "out", "--group", "K4"],
    ],
)
def test_bad_plan_fails_closed(args):
    with pytest.raises(SystemExit, match="2"):
        main(args)
