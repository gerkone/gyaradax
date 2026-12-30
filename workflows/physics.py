"""Trace controls for orbit and wave runs."""

from argparse import Namespace

from verification import orbit_run, orbit_theory, theory, wave_run
from verification.operators import Collocated
from workflows import waves
from workflows.core import Archive


def produce(case):
    if case.model in orbit_theory.CASES:
        return orbit_run.run(case.model, **case.options)
    options = dict(case.options)
    options.pop("case")
    operator = Collocated(damping=options.pop("damping"), strength=options.pop("strength"))
    grid = {key: options.pop(key) for key in ("ns", "nvpar", "nmu")} | {"vpmax": 4.0}
    data = wave_run.experiment(operator, case.model, grid, **options)
    data["meta"]["substeps"] = options["substeps"]
    return data


def evaluate(case, data):
    """Score a trace after checking that it follows the plan."""
    if case.model in orbit_theory.CASES:
        options = case.options.copy()
        steps = options.pop("substeps")
        per_block = options.pop("samples_per_block", None)
        expected = orbit_run.configuration(case.model, **options)
        expected.update(
            substeps=steps,
            precision="fp64",
            samples=orbit_run.sample_count(expected, per_block),
        )
        if any(data["meta"].get(k) != v for k, v in expected.items()):
            raise ValueError(f"{case.name}: unexpected orbit inputs")
    else:
        waves.verify(data, Namespace(**case.options), case.options["substeps"])
    rows = list(theory.score(case.model, data))
    report = dict(meta=data["meta"], results=rows, status="diagnostic")
    if any(r["observable"] == "return_peak_resolved" and not r["measured"] for r in rows):
        report.update(status="missing", reason="Unresolved return peak")
    return report


def archive(root):
    drivers = ("orbit_run", "orbit_theory", "wave_run", "wave_theory", "sbp_slab")
    return Archive(root, produce, evaluate, [f"verification/{name}.py" for name in drivers])
