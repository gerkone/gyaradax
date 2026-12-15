"""Integrity checks for the external GKW dataset."""

import hashlib
import os

import pytest

from tests.support.references import verify_files


def test_reference_must_match_size_and_digest(tmp_path):
    path = tmp_path / "dump"
    files = {"dump": {"size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}}
    assert not verify_files(tmp_path, files)
    path.write_bytes(b"ab")
    with pytest.raises(ValueError, match="Incorrect size"):
        verify_files(tmp_path, files)
    path.write_bytes(b"abc")
    assert verify_files(tmp_path, files)
    stamp = path.stat().st_mtime_ns
    path.write_bytes(b"xyz")
    os.utime(path, ns=(stamp, stamp + 1_000_000_000))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_files(tmp_path, files)
