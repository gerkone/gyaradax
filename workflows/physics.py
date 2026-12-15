"""Trace controls for orbit and wave runs, including the calibration wave subset."""

from argparse import Namespace

from verification import cases, orbit_theory, wave_theory
from workflows import waves
from workflows.core import Archive


def produce(case):
    data = cases.run(case)
    if case.model in wave_theory.CASES:
        meta = data["meta"]
        meta["substeps"] = case.options["substeps"] or round(data["t"][1] / meta["dt"])
    return data


def evaluate(case, data):
    if case.model in orbit_theory.CASES:
        from verification.orbit_run import configuration, sample_count

        options = case.options.copy()
        steps = options.pop("substeps")
        per_block = options.pop("samples_per_block", None)
        expected = configuration(case.model, **options)
        expected.update(substeps=steps, precision="fp64", samples=sample_count(expected, per_block))
        if any(data["meta"].get(k) != v for k, v in expected.items()):
            raise ValueError(f"{case.name}: unexpected orbit inputs")
    else:
        waves.verify(data, Namespace(**case.options), case.options["substeps"])
    return cases.evaluate(case, data)


def archive(root):
    drivers = ("orbit_run", "orbit_theory", "wave_run", "wave_theory", "sbp_slab")
    return Archive(root, produce, evaluate, [f"verification/{name}.py" for name in drivers])
