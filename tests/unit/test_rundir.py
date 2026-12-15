"""Run-directory histories are indexed by absolute step."""

import numpy as np
import pytest

from gyaradax.io.rundir import _append_history


def test_resume_replaces_overlapping_history(tmp_path):
    path = tmp_path / "growth.npz"
    _append_history(path, {"step": np.array([0, 2, 4]), "growth": np.array([[1], [2], [3]])})
    _append_history(path, {"step": np.array([2, 3]), "growth": np.array([[5], [6]])})
    with np.load(path) as data:
        np.testing.assert_array_equal(data["step"], [0, 2, 3])
        np.testing.assert_array_equal(data["growth"], [[1], [5], [6]])


@pytest.mark.parametrize("corrupt", [False, True], ids=["unindexed", "unreadable"])
def test_invalid_history_is_preserved(tmp_path, corrupt):
    path = tmp_path / "growth.npz"
    if corrupt:
        path.write_bytes(b"unreadable")
    else:
        np.savez(path, growth=[1])
    before = path.read_bytes()
    with pytest.raises(ValueError):
        _append_history(path, {"step": np.array([2]), "growth": np.array([5])})
    assert path.read_bytes() == before
