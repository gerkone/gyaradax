"""Generate and score a structured EM archive with unequal output cadences."""

import json
import os
import subprocess
import sys

import numpy as np

from tests.support.cases import REPO_ROOT
from verification.em_rollout import rollout_cases, summary


def test_relocated_rollout_uses_physical_time(tmp_path):
    registry = tmp_path / "index.json"
    registry.write_text(
        json.dumps(
            {
                "cases": [
                    dict(
                        case="one",
                        regime="linear",
                        stage="fixed_steps",
                        setting="scan",
                        paths={"structured": {"gkw": "/unused"}},
                    )
                ]
            }
        )
    )
    (case,) = rollout_cases(registry, "fixed_steps", tmp_path)
    paths = case["paths"]["structured"]
    gy, gkw = paths["gyaradax"], paths["gkw"]
    gy.mkdir(parents=True)
    gkw.mkdir(parents=True)
    np.save(gy / "time.npy", [0.0, 2.0, 4.0])
    np.save(gy / "fluxes.npy", [1.0, 5.0, 9.0])
    np.savetxt(gkw / "time.dat", [1.0, 2.0, 3.0, 4.0])
    np.savetxt(gkw / "fluxes.dat", [3.0, 5.0, 7.0, 9.0])
    output = subprocess.check_output(
        [
            sys.executable,
            "scripts/compare_em_rollouts.py",
            "--registry",
            str(registry),
            "--stage",
            "fixed_steps",
            "--json",
        ],
        cwd=REPO_ROOT,
        env=dict(os.environ, GYARADAX_EM_ROOT=str(tmp_path)),
        text=True,
    )
    (result,) = json.loads(output)["results"]
    assert result["time_grid"]["pred_rows"] == 3
    assert result["time_grid"]["ref_rows"] == 4
    assert set(result["datasets"]) == {"fluxes"}
    fluxes = result["datasets"]["fluxes"]
    assert fluxes["rows_compared"] == 4
    assert fluxes["max_rel_diff"] == next(summary([case]))["max_rel"] == 0
