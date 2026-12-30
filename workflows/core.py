"""One archive per run directory. Recompute results from checked traces on every read."""

import hashlib
import json
import math
import os
import subprocess
from dataclasses import asdict, dataclass
from inspect import getsource
from pathlib import Path
from tempfile import NamedTemporaryFile

from verification.common import load_npz, save_npz

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Job:
    """One archived trace with the options passed to its driver."""

    name: str
    model: str
    options: dict


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_digest(paths, *, functions=()):
    source = hashlib.sha256()
    for fn in functions:
        source.update(getsource(fn).encode())
    for path in sorted(paths):
        source.update(str(path.relative_to(ROOT)).encode())
        source.update(digest(path).encode())
    return source.hexdigest()


def solver_windows(solver, state, count, steps):
    """Advance the same solver state by a fixed number of steps between observations."""
    for _ in range(count):
        result = solver.run(state, steps=steps)
        state = result.state
        yield result


def git_revision(root):
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def revision(drivers, produce):
    """Only solver and producer changes invalidate a trace. Record scoring sources too."""
    return dict(
        commit=git_revision(ROOT),
        solver=source_digest(
            p for p in (ROOT / "gyaradax").rglob("*.py") if "cuda_kernels" not in p.parts
        ),
        producer=source_digest(
            (ROOT / path for path in drivers), functions=(produce, solver_windows)
        ),
        scoring=source_digest(
            p for folder in ("workflows", "verification") for p in (ROOT / folder).rglob("*.py")
        ),
    )


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, record):
    text = json.dumps(record, indent=2, allow_nan=False, default=os.fspath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as temp:
        staging = Path(temp.name)
        try:
            temp.write(text + "\n")
            temp.flush()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def input_digest(case, meta):
    payload = json.dumps([asdict(case), meta], sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class Archive:
    """The producer returns arrays and metadata. The evaluator validates and scores them."""

    def __init__(self, root, produce, evaluate, drivers):
        self.root = Path(root)
        self.produce = produce
        self.evaluate = evaluate
        self.version = revision(drivers, produce)

    def save(self, case, data):
        import jax

        trace = self.root / f"{case.name}.npz"
        save_npz(trace, **data)
        write_json(
            self.root / f"{case.name}.run.json",
            dict(
                case=asdict(case),
                revision=self.version,
                resolved=data["meta"],
                inputs_sha256=input_digest(case, data["meta"]),
                trace_sha256=digest(trace),
                jax=jax.__version__,
                backend=jax.default_backend(),
                device=jax.devices()[0].device_kind,
            ),
        )

    def load(self, case):
        trace = self.root / f"{case.name}.npz"
        record = json.loads((self.root / f"{case.name}.run.json").read_text())
        if not isinstance(record, dict) or not isinstance(record.get("revision"), dict):
            raise ValueError(f"{case.name}: invalid run manifest")
        if record.get("case") != asdict(case) or any(
            record["revision"].get(k) != self.version[k] for k in ("solver", "producer")
        ):
            raise ValueError(f"{case.name}: stale case or source revision")
        if record.get("trace_sha256") != digest(trace):
            raise ValueError(f"{case.name}: trace checksum mismatch")
        data = load_npz(trace)
        if record.get("resolved") != data["meta"] or record.get("inputs_sha256") != input_digest(
            case, data["meta"]
        ):
            raise ValueError(f"{case.name}: resolved inputs mismatch")
        return data

    def replay(self, case, *, publish=False):
        data = self.load(case)
        report = dict(self.evaluate(case, data), revision=self.version)
        if publish:
            write_json(self.root / f"{case.name}.json", report)
        return data, report

    def execute(self, case, action):
        if action not in ("run", "resume", "summary", "re-score"):
            raise ValueError(f"Unknown archive action: {action}")
        if action == "run" or (
            action == "resume" and not (self.root / f"{case.name}.run.json").exists()
        ):
            self.save(case, self.produce(case))
        return self.replay(case, publish=action != "summary")[1]
