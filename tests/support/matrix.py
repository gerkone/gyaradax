"""Finite solver planning domain. No device discovery or production planner imports."""

from dataclasses import astuple, dataclass
from itertools import combinations, product, starmap


@dataclass(frozen=True)
class PlanCase:
    backend: str
    electrons: str
    closure: str
    arithmetic: str
    fields: str
    collision: str
    fusion: str
    mesh: str
    evolution: str

    @property
    def id(self):
        return "-".join(astuple(self))

    @property
    def options(self):
        return dict(
            backend=self.backend,
            adiabatic_electrons=self.electrons == "adiabatic",
            parallel_closure=self.closure,
            sbp_origin="frozen",
            linear_arith=self.arithmetic,
            nlapar=self.fields in ("apar", "full-em"),
            nlbpar=self.fields in ("bpar", "full-em"),
            beta=0.01 if self.fields != "es" else 0.0,
            collisions=self.collision != "collisionless",
            coll_mom_conservation=self.collision == "momentum",
            fused_linear=self.fusion == "fused",
            n_gpus_vp=2 if self.mesh == "vp2" else 1,
            non_linear=self.evolution == "nonlinear",
        )


def feasible_cases():
    """Target supported strategies only. Test fallback requests separately."""
    domain = product(
        ("jax", "cuda"),
        ("adiabatic", "kinetic"),
        ("native", "sbp_4_2_linked"),
        ("fp64", "ds"),
        ("es", "apar", "bpar", "full-em"),
        ("collisionless", "collisional", "momentum"),
        ("plain", "fused"),
        ("single", "vp2"),
        ("linear", "nonlinear"),
    )
    for case in starmap(PlanCase, domain):
        if case.fields in ("bpar", "full-em") and case.electrons != "kinetic":
            continue
        if case.backend == "cuda" and case.closure != "native" and case.mesh == "vp2":
            continue
        if case.arithmetic == "ds" or case.fusion == "fused":
            if (case.backend, case.closure) != ("cuda", "native"):
                continue
            if case.fields != "es" and (case.arithmetic == "ds" or case.mesh != "single"):
                continue
        yield case


MANDATORY = (
    PlanCase(
        "jax", "adiabatic", "native", "fp64", "es", "collisionless", "plain", "single", "nonlinear"
    ),
    PlanCase(
        "jax", "kinetic", "native", "fp64", "es", "collisionless", "plain", "single", "nonlinear"
    ),
    PlanCase(
        "jax", "adiabatic", "native", "fp64", "apar", "collisionless", "plain", "single", "linear"
    ),
    PlanCase(
        "cuda", "kinetic", "native", "fp64", "bpar", "collisionless", "plain", "single", "linear"
    ),
    PlanCase(
        "cuda", "kinetic", "native", "fp64", "full-em", "collisionless", "plain", "single", "linear"
    ),
    PlanCase(
        "cuda", "kinetic", "native", "fp64", "full-em", "collisional", "fused", "single", "linear"
    ),
    PlanCase("cuda", "kinetic", "native", "fp64", "es", "momentum", "fused", "single", "linear"),
    PlanCase("cuda", "kinetic", "native", "ds", "es", "collisional", "fused", "vp2", "nonlinear"),
)


def pairwise_cases():
    """Seed required interactions, then greedily cover pairs in product order on ties."""
    pairs = {case: set(combinations(enumerate(astuple(case)), 2)) for case in feasible_cases()}
    missing = set().union(*pairs.values())
    selected = list(MANDATORY)
    for case in selected:
        missing.difference_update(pairs[case])
    while missing:
        case = max(pairs, key=lambda row: len(pairs[row] & missing))
        selected.append(case)
        missing.difference_update(pairs[case])
    return tuple(selected)
