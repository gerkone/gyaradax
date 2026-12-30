"""Registered cases with their physics, grids and the kind of every observable."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

from verification import orbit_run, theory, wave_run, wave_theory

IDENTITY = "identity"
ACCURACY = "accuracy"
DIAGNOSTIC = "diagnostic"


@dataclass(frozen=True)
class Case:
    """An experiment with an independent reference, stated without an operator or a tolerance.

    Attributes:
        name: Identifier used by the command.
        question: What the case measures, in one sentence.
        run: Function of the operator, grid and physics that returns a trace.
        score: Function of the trace that returns rows with observable, reference and measured.
        grid: Default resolution. None leaves the choice to the driver.
        refine: Axes refined together, for each default series.
        kinds: Kind of every observable that ``score`` returns.
        physics: Default physical parameters.
        claims: Observables that are identities only for operators making the named claim.
    """

    name: str
    question: str
    run: Callable
    score: Callable
    grid: dict
    refine: tuple
    kinds: dict
    physics: dict = field(default_factory=dict)
    claims: dict = field(default_factory=dict)

    def kind(self, observable, operator):
        """Return the kind for one operator. An unclaimed identity counts as accuracy."""
        claim = self.claims.get(observable)
        if claim is not None and claim not in operator.claims:
            return ACCURACY
        return self.kinds[observable]


def orbit(model, operator, grid, physics):
    return orbit_run.run(model, operator=operator, **physics, **grid)


def wave(model, operator, grid, physics):
    grid = dict(grid)
    substeps = grid.pop("substeps")
    return wave_run.run(operator, wave_theory.model(model, **physics), grid, substeps=substeps)


def kinds(identity=(), accuracy=(), diagnostic=()):
    return (
        dict.fromkeys(identity, IDENTITY)
        | dict.fromkeys(accuracy, ACCURACY)
        | dict.fromkeys(diagnostic, DIAGNOSTIC)
    )


# opposite charges cancel in every field, and the third species stays empty
PASSIVE = ("phi_max", "ion_sum_max", "electron_max")
DISTRIBUTION = ("max_relative_l2", "final_relative_l2")
TRANSFER = (*DISTRIBUTION, "transmission_amplitude", "phase_radians")
OUTFLOW = (
    "remaining_energy_max_error",
    "residual_energy_fraction",
    "upstream_residual_fraction",
    "net_outflow_fraction",
    "energy_balance_defect",
    "interior_balance_defect",
    "peak_normalized_flux_error",
    "incident_mode_outflow_fraction",
)


def packet(name, question, kinds, physics, **options):
    model = name.partition("-")[0]
    return Case(
        name,
        question,
        partial(orbit, model),
        partial(theory.score, model),
        {"ns": 32, "substeps": None},
        (("ns",),),
        kinds,
        physics,
        **options,
    )


def electromagnetic_packet(name, question, physics):
    return packet(
        name,
        question,
        kinds(
            ("opposite_wave_norm",),
            (*TRANSFER, *OUTFLOW, "phi_relative_error", "apar_relative_error"),
        ),
        physics,
        claims={"opposite_wave_norm": "decoupled waves"},
    )


CASES = {
    case.name: case
    for case in (
        Case(
            "P1",
            "Does a passive harmonic stream, phase mix and recur on a periodic line?",
            partial(orbit, "P1"),
            partial(theory.score, "P1"),
            {"ns": 32, "nvpar": 12, "nmu": 4, "substeps": None},
            (("ns",), ("nvpar",)),
            kinds(
                PASSIVE,
                (
                    *DISTRIBUTION,
                    "phase_speed",
                    "harmonic_amplitude",
                    "recurrence_real",
                    "recurrence_imag",
                    "phase_mixing_error",
                ),
            ),
        ),
        packet(
            "P2",
            "Does a packet cross the links between radial modes without distortion?",
            kinds(PASSIVE, TRANSFER),
            {"direction": -1, "iy": 2, "shear": -1},
        ),
        packet(
            "P3",
            "Does a passive packet leave an open end without reflection?",
            kinds(PASSIVE, (*TRANSFER, *OUTFLOW, "backward_band_fraction")),
            {"field_sign": -1},
        ),
        electromagnetic_packet(
            "P4",
            "Does the fast electromagnetic wave cross a link and leave without reflection?",
            {"direction": -1},
        ),
        electromagnetic_packet(
            "P4-slow",
            "Does the slow electromagnetic wave cross a link and leave without reflection?",
            {"branch": "slow"},
        ),
        Case(
            "K4",
            "Are the frequency, growth and eigenfunction of the slab ITG mode correct?",
            partial(wave, "K4"),
            partial(theory.score, "K4"),
            {"ns": 24, "nvpar": 56, "nmu": 16, "vpmax": 4.0, "substeps": None},
            (("ns",), ("nmu",)),
            # quasineutrality fixes the density per unit potential
            kinds(
                ("density_0/phi.real", "density_0/phi.imag"),
                (
                    "omega",
                    "gamma",
                    *(
                        f"{moment}_0/phi.{part}"
                        for moment in ("flow", "Tpar", "Tperp", "Pperp")
                        for part in ("real", "imag")
                    ),
                ),
                # the undamped ballistic part of the launch remains relative to the growing mode
                ("relative_L2_0",),
            ),
        ),
    )
}
