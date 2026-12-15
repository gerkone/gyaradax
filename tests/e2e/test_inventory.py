"""Exercise selection and exit status through a clean pytest process."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def run_suite(tmp_path):
    (tmp_path / "test_probe.py").write_text(
        """import pytest

def test_record(record_property):
    record_property("requested_plan", {"backend": "jax"})
    record_property("resolved_plan", {"backend": "jax"})

@pytest.mark.skip(reason="absent fixture")
def test_missing():
    pass
"""
    )

    def run(*options, output="result.json", expected=pytest.ExitCode.OK):
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-p",
                "tests.conftest",
                "-p",
                "no:cacheprovider",
                "-q",
                "--inventory",
                output,
                *options,
            ],
            cwd=tmp_path,
            check=False,
            env=dict(
                os.environ,
                PYTHONPATH=str(Path(__file__).resolve().parents[2]),
                PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                PYTEST_ADDOPTS="",
                JAX_PLATFORMS="cpu",
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.returncode == expected, proc.stdout
        return json.loads((tmp_path / output).read_text())

    return run


def test_exact_selection_and_observed_strategy(run_suite):
    plan = run_suite("--collect-only", "-k", "record", output="plan.json")
    assert plan["counts"] == {"planned": 1}
    assert not plan["complete"]
    result = run_suite("--expect-plan", "plan.json", "-k", "record")
    assert result["complete"]
    row = result["cases"]["test_probe.py::test_record"]
    assert row["requested_plan"] == row["resolved_plan"] == {"backend": "jax"}
    changed = run_suite("--expect-plan", "plan.json", expected=pytest.ExitCode.USAGE_ERROR)
    assert not changed["complete"]
    assert changed["counts"] == {"planned": 2}


def test_missing_cases_cannot_satisfy_a_required_run(run_suite):
    result = run_suite()
    assert not result["complete"]
    skipped = result["cases"]["test_probe.py::test_missing"]
    assert skipped["phase"] == "setup"
    assert "absent fixture" in skipped["reason"]
    strict = run_suite("--require-complete", expected=pytest.ExitCode.TESTS_FAILED)
    assert strict["counts"] == {"passed": 1, "skipped": 1}
    empty = run_suite(
        "--require-complete", "-k", "unmatched", expected=pytest.ExitCode.NO_TESTS_COLLECTED
    )
    assert not empty["complete"]


def test_plan_cannot_be_overwritten_or_truncated(run_suite, tmp_path):
    plan = run_suite("--collect-only", output="plan.json")
    unchanged = run_suite(
        "--expect-plan", "./plan.json", output="plan.json", expected=pytest.ExitCode.USAGE_ERROR
    )
    assert unchanged == plan
    del plan["cases"]["test_probe.py::test_missing"]
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    result = run_suite(
        "--expect-plan", "plan.json", "-k", "record", expected=pytest.ExitCode.USAGE_ERROR
    )
    assert result["counts"] == {"planned": 1}
    assert not result["complete"]
