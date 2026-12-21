"""Generate and score a structured EM archive with unequal output cadences."""

import json
import os
import subprocess
import sys

import numpy as np

from tests.support.cases import REPO_ROOT
from workflows.em_validation.registry import records


def test_relocated_rollout_uses_physical_time(tmp_path):
    registry = tmp_path / "index.json"
    registry.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "case": "one",
                        "regime": "linear",
                        "stage": "fixed_steps",
                        "setting": "scan",
                    }
                ]
            }
        )
    )
    (case,) = records(registry, tmp_path, stage="fixed_steps")
    paths = case["paths"]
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
            "-m",
            "workflows.em_validation.compare",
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
    assert fluxes["max_rel_diff"] == 0


def test_matrix_drives_all_three_commands(tmp_path):
    registry = tmp_path / "registry"
    root = tmp_path / "data"
    inputs = tmp_path / "inputs"
    subprocess.run(
        [
            sys.executable, "-m", "workflows.em_validation.matrix",
            "--input-dir", str(inputs),
            "--settings-dir", str(registry),
            "--data-root", str(root),
            "--materialize", "--write-settings", "--check",
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    target = "apar_only_steps_001"
    index = registry / "index.json"
    (case,) = records(index, root, cases=[target])
    paths = case["paths"]
    for module, extra, keys in (
        (
            "run_gkw",
            ["--gkw-exe", sys.executable, "--mpi", "never"],
            ["gkw"],
        ),
        ("run_gyaradax", [], ["gkw", "gyaradax"]),
        ("compare", [], ["gkw", "gyaradax"]),
    ):
        output = subprocess.check_output(
            [
                sys.executable, "-m", f"workflows.em_validation.{module}",
                "--dry-run", "--cases", target, *extra,
            ],
            cwd=REPO_ROOT,
            text=True,
            env=dict(os.environ, GYARADAX_EM_ROOT=str(root), GYARADAX_EM_REGISTRY=str(index)),
        )
        for key in keys:
            assert str(paths[key]) in output
            assert not paths[key].exists()
