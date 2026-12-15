"""Replay saved data through the same interface as the report notebooks."""

import numpy as np
import pytest

from workflows import linear


def test_replay_requires_complete_matching_scan(tmp_path, monkeypatch):
    store = linear.archive(tmp_path)
    version = store.version
    monkeypatch.setattr(linear, "archive", lambda root: store)
    for point in linear.plan():
        if point.scan != "tem":
            continue
        t = np.arange(1, point.windows + 1)
        data = {
            "t": t,
            "midplane": np.exp(-1j * point.coordinate * t),
            "growth": np.full_like(t, 2),
            "meta": {},
        }
        store.save(point, data)

    scan = linear.load_scan("tem", tmp_path)
    np.testing.assert_allclose(scan["omega"], -np.arange(1, 9) / 10)
    version.update(commit="docs-only", scoring="revised scorer")
    np.testing.assert_array_equal(linear.load_scan("tem", tmp_path)["omega"], scan["omega"])
    original = version["producer"]
    version["producer"] = "changed"
    with pytest.raises(ValueError, match="stale"):
        linear.load_scan("tem", tmp_path)
    version["producer"] = original
    (tmp_path / "tem-k0.70.npz").unlink()
    with pytest.raises(FileNotFoundError, match="tem-k0.70"):
        linear.load_scan("tem", tmp_path)
