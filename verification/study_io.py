"""Bind scientific scores to the requested case, resolved inputs and exact trace."""

import argparse
import hashlib
import json
import subprocess
import warnings
from dataclasses import asdict
from pathlib import Path

from verification import common, theory
from verification.decision import Case, decide

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_digest(paths):
    source = hashlib.sha256()
    for path in sorted(paths):
        source.update(str(path.relative_to(ROOT)).encode())
        source.update(digest(path).encode())
    return source.hexdigest()


def revision():
    """Track trace producers separately from offline scoring and checkout metadata."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=False, cwd=ROOT, capture_output=True, text=True
    )
    commit = head.stdout.strip() if head.returncode == 0 else None
    if not commit:
        warnings.warn("Unknown Git revision. Recording source hashes only.", stacklevel=2)
    folder = ROOT / "verification"
    # Model definitions and orbit characteristics also supply initial conditions.
    drivers = (
        "orbit_run",
        "orbit_theory",
        "wave_run",
        "wave_theory",
        "sbp_slab",
    )
    return dict(
        commit=commit,
        gyaradax=source_digest(
            path
            for path in (ROOT / "gyaradax").rglob("*.py")
            if "cuda_kernels" not in path.relative_to(ROOT).parts
        ),
        experiments=source_digest(folder / f"{name}.py" for name in drivers),
        linear=digest(folder / "linear_run.py"),
        verification=source_digest(folder.rglob("*.py")),
    )


def controls(case):
    values = asdict(case)
    values.pop("limits", None)
    return values


def write_json(path, record):
    temp = Path(f"{path}.tmp")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def input_digest(case, meta):
    payload = json.dumps([controls(case), meta], sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def save(root, case, data, version):
    """Commit a manifest only after the complete NPZ has been written."""
    import jax

    trace = root / f"{case.name}.npz"
    common.save_npz(trace, **data)
    write_json(
        root / f"{case.name}.run.json",
        dict(
            case=controls(case),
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
    producer = "experiments" if isinstance(case, Case) else "linear"
    if not isinstance(record, dict) or not isinstance(record.get("revision"), dict):
        raise ValueError(f"{case.name}: invalid run manifest")
    saved = record["revision"]
    if record["case"] != controls(case) or any(
        not saved.get(key) or saved[key] != version[key] for key in ("gyaradax", producer)
    ):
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
    from verification.orbit_run import configuration, sample_count

    options = case.options.copy()
    steps = options.pop("substeps")
    per_block = options.pop("samples_per_block", None)
    expected = configuration(case.model, **options)
    expected.update(substeps=steps, precision="fp64", samples=sample_count(expected, per_block))
    if any(data["meta"].get(k) != v for k, v in expected.items()):
        raise ValueError(f"{case.name}: unexpected orbit inputs")


def score(case, data, version):
    rows = list(theory.score(case.model, data))
    if not rows:
        raise ValueError("No measurements")
    return dict(
        meta=data["meta"], results=rows, revision=version, limits=case.limits, **decide(case, rows)
    )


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

            from verification.wave_run import run_wave

            data = run_wave(args, substeps=steps)
            data["meta"].update(
                device=jax.devices()[0].device_kind,
                substeps=steps or round(data["t"][1] / data["meta"]["dt"]),
            )
            save(root, case, data, version)
        data = load(root, case, version)
        verify(data, args, steps)
    record = score(case, data, version)
    if action != "summary":
        write_json(root / f"{case.name}.json", record)
    return record
