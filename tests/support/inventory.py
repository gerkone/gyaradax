"""Optional pytest reporting. Keep the requested cases even when setup skips or fails."""

import json
from collections import Counter
from pathlib import Path

import pytest


class Inventory:
    def __init__(self, config):
        self.path = config.getoption("--inventory")
        self.expected = config.getoption("--expect-plan")
        if self.path and self.expected and Path(self.path).resolve() == Path(self.expected).resolve():
            raise pytest.UsageError("Use separate paths for --expect-plan and --inventory")
        self.required = config.getoption("--require-complete") or bool(self.expected)
        self.plan_only = config.getoption("collectonly")
        if self.required and self.plan_only:
            raise pytest.UsageError("A required run needs an execution, omit --collect-only")
        self.cases = {}
        self.collection_errors = {}

    def pytest_collectreport(self, report):
        if not report.passed:
            self.collection_errors[report.nodeid] = str(report.longrepr)

    def pytest_collection_finish(self, session):
        for item in session.items:
            if item.nodeid in self.cases:
                raise pytest.UsageError(f"Duplicate case ID: {item.nodeid}")
            self.cases[item.nodeid] = {
                "scope": item.path.parent.name,
                "claim": ((item.obj.__doc__ or "").strip() or item.name).splitlines()[0],
                "markers": sorted(
                    {m.name for m in item.iter_markers()} - {"parametrize", "usefixtures"}
                ),
                "outcome": "planned",
            }
        if self.expected:
            try:
                plan = json.loads(Path(self.expected).read_text())
                cases = plan["cases"]
                if (
                    plan["mode"] != "plan"
                    or plan["collection_errors"] != {}
                    or not isinstance(cases, dict)
                    or not cases
                    or plan["selected"] != len(cases)
                    or any(row["outcome"] != "planned" for row in cases.values())
                ):
                    raise ValueError("Expected a nonempty collection plan without errors")
                expected = set(cases)
            except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
                raise pytest.UsageError(f"Invalid inventory {self.expected}: {exc}") from exc
            missing = sorted(expected - self.cases.keys())
            extra = sorted(self.cases.keys() - expected)
            if missing or extra:
                raise pytest.UsageError(
                    f"Case selection changed. Missing {missing}, unexpected {extra}"
                )

    def pytest_runtest_logreport(self, report):
        row = self.cases[report.nodeid]
        if report.failed or report.skipped:
            if row["outcome"] != "failed":
                row["outcome"] = report.outcome
                row["phase"] = report.when
                row["reason"] = str(report.longrepr)
        elif report.when == "call":
            row["outcome"] = "passed"
        for key, value in report.user_properties:
            if key in ("requested_plan", "resolved_plan"):
                row[key] = value

    def pytest_sessionfinish(self, session, exitstatus):
        counts = Counter(row["outcome"] for row in self.cases.values())
        complete = (
            bool(self.cases)
            and not self.collection_errors
            and counts["passed"] == len(self.cases)
            and exitstatus == pytest.ExitCode.OK
        )
        if self.path:
            result = {
                "mode": "plan" if self.plan_only else "run",
                "selected": len(self.cases),
                "counts": counts,
                "complete": complete,
                "collection_errors": self.collection_errors,
                "cases": self.cases,
            }
            Path(self.path).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        if self.required and not complete and exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
            reporter = session.config.pluginmanager.getplugin("terminalreporter")
            if reporter:
                reporter.write_line(
                    f"Incomplete suite: {counts['passed']}/{len(self.cases)} passed"
                )
