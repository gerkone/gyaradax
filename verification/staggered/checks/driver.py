"""Cases that need the staggered arrays, measured and reported like the verification suite."""

import json

from verification import report
from verification.__main__ import setting
from verification.suite import kinds, slab_case

from ..report import provenance
from . import checkerboards
from .adapter import Staggered
from .identities import identities

CASES = {
    case.name: case
    for case in (
        slab_case(
            "identities",
            identities,
            "Do the work, field, topology and bracket identities hold in a torus?",
            {"ns": 12},
            (("ns",),),
            kinds(
                (
                    *(f"{x}_work" for x in ("stream", "drift", "drive", "bracket", "collisions")),
                    *(f"{x}_work" for x in ("velocity", "spatial", "perpendicular", "total")),
                    *(f"inactive_{x}" for x in ("velocity", "spatial", "perpendicular")),
                    "collision_gain",
                    "collision_table_gain",
                    "reciprocity",
                    "projection",
                    "bracket_moments",
                    "face_continuity",
                    "charge",
                    "current",
                    "rank",
                    "summation_by_parts",
                    "equilibrium",
                    "line_continuity",
                )
            ),
            {"me": 0.0002724486, "shear": 0.4, "collisions": False, "vcor": 0.0},
            factors=(1,),
        ),
        slab_case(
            "carrier",
            checkerboards.carrier,
            "Does the alternating CB1 launch follow the exact finite velocity generator?",
            {"ns": 16, "nvpar": 32, "nmu": 32, "step_factor": 2},
            (("ns",),),
            kinds(("phi_gain", "energy_gain")),
            factors=(1,),
        ),
        slab_case(
            "waves",
            checkerboards.waves,
            "Do electromagnetic waves on closed lines keep their speed, energy and polarization?",
            {"ns": 16},
            (("ns",),),
            kinds(
                (
                    "imaginary",
                    "field",
                    "span",
                    "leakage",
                    "central_rate",
                    "energy_balance",
                    "symbol",
                    "projected_damping",
                    "transit_error",
                    "upper_band_fraction",
                    "opposite_waves",
                    "energy_growth",
                )
            ),
            factors=(1,),
        ),
        slab_case(
            "packets",
            checkerboards.packets,
            "Does the energy of a packet leaving two blocks go into outflow only?",
            {"ns": 16, "steps": 64},
            (("ns",), ("steps",)),
            kinds(
                (
                    "summation_by_parts",
                    "moments",
                    "gradient_rank",
                    "divergence_rank",
                    "energy_rate",
                ),
                ("energy_budget", "interior_budget", "packet_energy"),
                ("carrier_remaining",),
            ),
        ),
        slab_case(
            "transfer",
            checkerboards.constant_transfer,
            "Does the bracket of parallel constants equal the local slab bracket?",
            {"ns": 16},
            (("ns",),),
            kinds(
                f"{name}_{grid}"
                for name in ("electrostatic", "electromagnetic")
                for grid in ("centre", "face")
            ),
            factors=(1,),
        ),
    )
}


def configure(parser):
    parser.add_argument("names", nargs="+", choices=CASES, metavar="case", help=", ".join(CASES))
    parser.add_argument("--ns", nargs="+", type=int, help="increasing cells per turn")
    pairs = {"nargs": "+", "type": setting, "default": [], "metavar": "KEY=VALUE"}
    parser.add_argument("--grid", **pairs, help="replace other default resolutions")
    parser.add_argument("--set", **pairs, help="replace default physics")


def execute(args, parser):
    """Return one if an identity is broken or a case is unresolved."""
    operator = Staggered(args.closure, args.spatial)
    axes = ("ns",) if args.ns else None
    cases, fixed, physics = [CASES[name] for name in args.names], dict(args.grid), dict(args.set)
    try:
        for case in cases:
            report.grids(case, axes or case.refine[0], args.ns, fixed)
            if unknown := physics.keys() - case.physics.keys():
                raise ValueError(f"{case.name} has no parameter {', '.join(sorted(unknown))}")
    except ValueError as exc:
        parser.error(str(exc))
    passed = True
    for case in cases:
        result = report.report(
            case, operator, axes=axes, values=args.ns, fixed=fixed, physics=physics
        )
        print(report.render(result), flush=True)
        text = json.dumps({**provenance(), "results": [result]}, indent=2, allow_nan=False)
        (args.out / f"{case.name}.json").write_text(text + "\n")
        passed &= report.passed(result)
    return int(not passed)
