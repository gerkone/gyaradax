"""Resolve GKW runs and verify the checked-in manifest before reading any dumps."""

import hashlib
import json
import os
from functools import cache
from typing import NamedTuple

import pytest

from gyaradax.core.params import GKParams
from gyaradax.io.gkw import run_inputs
from gyaradax.sharding import grid_shape_from

REPO_ID = "gerkone/gyaradax-tests"
DATA_ROOT = os.path.abspath(
    os.path.expanduser(os.environ.get("GYARADAX_TEST_DATA") or "~/.cache/gyaradax/test_data")
)
with open(os.path.join(os.path.dirname(__file__), "..", "data", "gkw_reference.json")) as _f:
    REFERENCE = json.load(_f)
NONLINEAR_CASES = sorted(REFERENCE["cases"]["nonlinear"])
LINEAR_CASES = sorted(REFERENCE["cases"]["linear"])
KINETIC_CASES = sorted(REFERENCE["cases"]["kinetic"])
PHASES = ("early", "mid", "late")


def _download_requested(config):
    return (
        config.getoption("--download-test-data")
        or config.getini("download_test_data")
        or os.environ.get("GYARADAX_DOWNLOAD_TEST_DATA", "").lower() in ("1", "true", "yes")
    )


@cache
def _sha256(path, size, mtime_ns, ctime_ns, inode):
    # Include the file identity and generation in the process-local cache key.
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_files(root, files):
    """Missing cases are optional locally. Corrupt cases must never be scored."""
    for name, metadata in files.items():
        path = os.path.join(root, name)
        try:
            stat = os.stat(path)
        except FileNotFoundError:
            return False
        if stat.st_size != metadata["size"]:
            raise ValueError(f"Incorrect size for GKW reference file {path}")
        digest = _sha256(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
        if digest != metadata["sha256"]:
            raise ValueError(f"SHA-256 mismatch for GKW reference file {path}")
    return True


def reference_dir(request, kind, name):
    """Directory of a reference case, downloaded first when asked; skips when missing."""
    files = REFERENCE["cases"][kind][name]["files"]
    path = os.path.join(DATA_ROOT, kind, name)
    if verify_files(path, files):
        return path
    if _download_requested(request.config):
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            pytest.skip(
                "downloading the GKW reference runs needs huggingface_hub: pip install -e '.[test]'"
            )
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            local_dir=DATA_ROOT,
            allow_patterns=[f"{kind}/{name}/*"],
        )
        if verify_files(path, files):
            return path
    pytest.skip(
        f"GKW reference case {kind}/{name} not found under {DATA_ROOT}. Pass --download-test-data to fetch it"
    )


def reference_case(path):
    """Manifest entry of a reference case directory."""
    kind, name = os.path.split(os.path.normpath(path))[-2:]
    kind = os.path.basename(kind)
    return REFERENCE["cases"][kind][name]


def reference_pair(path, phase):
    """(start, end) dump names of the early, mid or late pair of a case."""
    pair = reference_case(path)["pairs"][phase]
    return pair["start"], pair["end"]


def reference_dumps(path):
    """All dump names of a case, in time order."""
    return [name for phase in PHASES for name in reference_pair(path, phase)]


class ReferenceRun(NamedTuple):
    geometry: dict
    params: GKParams
    shape: tuple[int, ...]


def reference_run(directory):
    """Use the solver's GKW loader and check its grid against the dump manifest."""
    geometry, params, _ = run_inputs(directory, backend="jax", parallel_closure="native")
    grid = grid_shape_from(params, geometry)
    expected = reference_case(directory)["grid"]
    assert grid.nsp == expected["n_species"]
    assert grid[1:] == tuple(expected[key] for key in grid._fields[1:])
    return ReferenceRun(geometry, params, grid[1:])
