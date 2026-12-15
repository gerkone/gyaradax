"""Replay a selected linear family through the workflow CLI."""

import json

import numpy as np
import pytest

from workflows import linear
from workflows.__main__ import main


def test_replay_requires_complete_matching_scan(tmp_path, monkeypatch, capsys):
    store = linear.archive(tmp_path)
    monkeypatch.setattr(linear, "archive", lambda root: store)
    points = [p for p in linear.plan() if p.scan == "tem" and p.name != "smoke"]
    for point in points:
        t = np.arange(1, point.windows + 1)
        store.save(
            point,
            {
                "t": t,
                "midplane": np.exp(-1j * point.coordinate * t),
                "growth": np.full_like(t, 2),
                "meta": {},
            },
        )

    args = ["linear", str(tmp_path), "--group", "tem"]
    store.version.update(commit="docs-only", scoring="revised scorer")
    main(["re-score", *args])
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {"diagnostic": 8}
    for point in points:
        report = json.loads((tmp_path / f"{point.name}.json").read_text())
        assert report["results"]["omega"] == pytest.approx(-point.coordinate)

    with monkeypatch.context() as patch:
        patch.setitem(store.version, "producer", "changed")
        with pytest.raises(SystemExit, match="1"):
            main(["summary", *args])
        assert "stale" in capsys.readouterr().out
    (tmp_path / "tem-k0.70.npz").unlink()
    with pytest.raises(SystemExit, match="1"):
        main(["summary", *args])
    assert "tem-k0.70 missing" in capsys.readouterr().out
