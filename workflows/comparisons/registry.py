"""The EM matrix determines case identity. Resolve locations at execution time."""

import json
import os
from pathlib import Path

from workflows.core import ROOT

EM_ROOT = Path(os.getenv("GYARADAX_EM_ROOT", ROOT.parent / "em_validation"))
REGISTRY = Path(os.getenv("GYARADAX_EM_REGISTRY", ROOT / "gkw_ref/em_validation_cases/index.json"))


def structured_paths(root, regime, stage, case):
    for value in (regime, stage, case):
        if not value or value in {".", ".."} or Path(value).name != value:
            raise ValueError(f"Invalid archive component: {value!r}")
    base = Path(root) / regime
    return {
        "gkw": base / "gkw" / stage / case,
        "gyaradax": base / "gyaradax" / stage / case,
        "rollout_comparison": base / "comparisons" / "rollouts" / f"{case}.json",
    }


def records(registry, root, *, cases=None, regime=None, stage=None, setting=None):
    """Select exactly the requested IDs and reject ambiguous or empty selections."""
    requested = set(cases or ())
    filters = {"regime": regime, "stage": stage, "setting": setting}
    selected = {}
    for row in json.loads(registry.read_text())["cases"]:
        name = row["case"]
        if requested and name not in requested or not requested and row["stage"] == "source":
            continue
        if any(v is not None and row[k] != v for k, v in filters.items()):
            continue
        if name in selected:
            raise ValueError(f"Duplicate registry case: {name}")
        row["paths"] = structured_paths(root, row["regime"], row["stage"], name)
        selected[name] = row
    if missing := requested - selected.keys():
        raise FileNotFoundError("missing registry cases: " + ", ".join(sorted(missing)))
    if not selected:
        raise ValueError(f"No matching cases in {registry}")
    return list(selected.values())


def add_selection(parser):
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--data-root", type=Path, default=EM_ROOT)
    parser.add_argument("--regime", choices=("linear", "nonlinear"))
    parser.add_argument("--setting")
    parser.add_argument(
        "--stage", choices=("fixed_steps", "window_001", "rollout", "rollout_short", "rollout_full")
    )
    parser.add_argument("--cases", nargs="+", help="Exact case IDs in the registry")
    parser.add_argument("--dry-run", action="store_true")


def selection(args):
    return records(
        args.registry,
        args.data_root.resolve(),
        cases=args.cases,
        regime=args.regime,
        stage=args.stage,
        setting=args.setting,
    )
