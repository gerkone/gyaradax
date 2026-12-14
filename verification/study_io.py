"""Bind scientific scores to the requested case, resolved inputs and exact trace."""

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

from verification import common, theory
from verification.decision import decide

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def revision():
    """Identify both the checkout and uncommitted solver/reference edits."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=False, cwd=ROOT, capture_output=True, text=True
    )
    versions = {"commit": head.stdout.strip() if head.returncode == 0 else None}
    for folder in ("gyaradax", "verification"):
        paths = (ROOT / folder).rglob("*.py")
        source = hashlib.sha256()
        for path in sorted(paths):
            source.update(str(path.relative_to(ROOT)).encode())
            source.update(digest(path).encode())
        versions[folder] = source.hexdigest()
    return versions


def write_json(path, record):
    temp = Path(f"{path}.tmp")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def input_digest(case, meta):
    payload = json.dumps([asdict(case), meta], sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def save(root, case, data, version):
    """Commit a manifest only after the complete NPZ has been written."""
    import jax

    trace = root / f"{case.name}.npz"
    common.save_npz(trace, **data)
    write_json(
        root / f"{case.name}.run.json",
        dict(
            case=asdict(case),
            revision=version,
            resolved=data["meta"],
            inputs_sha256=input_digest(case, data["meta"]),
            trace_sha256=digest(trace),
            seed=None,
            jax=jax.__version__,
            backend=jax.default_backend(),
        ),
    )


def load(root, case, version):
    trace = root / f"{case.name}.npz"
    record = json.loads((root / f"{case.name}.run.json").read_text())
    if record["case"] != asdict(case) or record["revision"] != version:
        raise ValueError(f"{case.name}: stale case or source revision")
    if record["trace_sha256"] != digest(trace):
        raise ValueError(f"{case.name}: trace checksum mismatch")
    data = common.load_npz(trace)
    if record["resolved"] != data["meta"] or record["inputs_sha256"] != input_digest(
        case, data["meta"]
    ):
        raise ValueError(f"{case.name}: resolved inputs mismatch")
    return data


def verify_orbit(case, data):
    from verification.orbit_run import configuration

    options = case.options.copy()
    steps = options.pop("substeps")
    per_block = options.pop("samples_per_block", 16)
    expected = configuration(case.model, **options)
    expected.update(substeps=steps, precision="fp64")
    if "blocks" in expected:
        expected["samples"] = per_block * expected["blocks"]
    if any(data["meta"].get(k) != v for k, v in expected.items()):
        raise ValueError(f"{case.name}: unexpected orbit inputs")


def score(case, data):
    rows = list(theory.score(case.model, data))
    if not rows:
        raise ValueError("No measurements")
    return dict(meta=data["meta"], results=rows, **decide(case, rows))


def execute(root, case, action="run", *, version=None):
    """Read back runs through the same checks as offline scoring."""
    version = revision() if version is None else version
    if case.model in theory.ot.CASES:
        from verification.orbit_run import run

        if action == "run":
            save(root, case, run(case.model, **case.options), version)
        data = load(root, case, version)
        verify_orbit(case, data)
    else:
        from verification.campaign import verify

        args = argparse.Namespace(**case.options)
        steps = args.substeps
        if action == "run":
            import jax

            data = theory.run_wave(args, substeps=steps)
            data["meta"].update(
                device=jax.devices()[0].device_kind,
                substeps=steps or round(data["t"][1] / data["meta"]["dt"]),
            )
            save(root, case, data, version)
        data = load(root, case, version)
        verify(data, args, steps or data["meta"]["substeps"])
    record = score(case, data)
    if action != "summary":
        write_json(root / f"{case.name}.json", record)
    return record
