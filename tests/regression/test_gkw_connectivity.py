from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest

from gyaradax.geometry import compute_geometry_from_input
from gyaradax.io.gkw import load_gkw_table

GKW_CASES = Path(__file__).resolve().parents[1] / "data/gkw_cases/geometry_parity"


def _chain_partition(mode_label):
    """Set of kx-index chains per ky, independent of how labels are numbered."""
    ml = np.asarray(mode_label)
    return [
        frozenset(
            frozenset(np.flatnonzero(ml[:, iy] == lbl).tolist()) for lbl in np.unique(ml[:, iy])
        )
        for iy in range(ml.shape[1])
    ]


@pytest.mark.parametrize("case", ["miller", "negshat", "salpha", "signb"])
def test_mode_label_matches_gkw(case, tmp_path):
    """Compare every connected component against the bundled GKW partition."""
    # Keep the reference files out of the input directory so the solver must
    # reconstruct the chain partition from the deck alone.
    path = GKW_CASES / case
    deck = copyfile(path / "input.dat", tmp_path / "input.dat")
    predicted = compute_geometry_from_input(str(deck))["mode_label"]
    reference = load_gkw_table(path / "mode_label")
    assert predicted.shape == reference.shape
    assert _chain_partition(predicted) == _chain_partition(reference)
