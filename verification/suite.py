"""Registered cases with their physics, grids and the kind of every observable."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

import numpy as np

from verification import checkerboard, orbit_run, theory, wave_run
from verification.checkerboard import observed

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
        factors: Multiples of the default grid in each default series.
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
    factors: tuple = (1, 2, 4)

    def kind(self, observable, operator):
        """Return the kind for one operator. An unclaimed identity counts as accuracy."""
        claim = self.claims.get(observable)
        if claim is not None and claim not in operator.claims:
            return ACCURACY
        return self.kinds[observable]


def orbit(model, operator, grid, physics):
    return orbit_run.run(model, operator=operator, **physics, **grid)


def orbit_rows(model, data):
    """Mark the period unresolved without an isolated return peak and keep the last return."""
    rows = {row["observable"]: row for row in theory.score(model, data)}
    peak = rows.pop("return_peak_resolved", None)
    if peak is not None and not peak["measured"]:
        name = "transit_period" if data["meta"]["pitch"] > 1 else "bounce_period"
        rows[name] = {"observable": name, "unresolved": "no isolated return peak"}
    for turn in sorted((k for k in rows if k.startswith("return_error_")), key=len):
        rows["return_error"] = dict(rows.pop(turn), observable="return_error")
    return rows.values()


def wave(model, operator, grid, physics):
    grid = dict(grid)
    substeps = grid.pop("substeps")
    return wave_run.experiment(operator, model, grid, substeps=substeps, **physics)


def wave_rows(model, data):
    """Reduce the polarization to the largest error of the fields and of each species."""
    ratios = {}
    for row in theory.score(model, data):
        if row["method"] != "polarization":
            yield row
            continue
        channel = row["observable"].partition("/")[0]
        if channel == "density_0" and data["meta"]["model"]["adiabatic"]:
            name = "quasineutrality"
        else:
            name = f"moments_{channel[-1]}" if "_" in channel else "fields"
        ratios[name] = max(ratios.get(name, 0.0), row["absolute_error"])
    for name, error in ratios.items():
        yield observed(name, error)


def threshold_rows(data):
    return (row for row in theory.score("K4", data) if row["method"] == "pure_ITG")


def collision_rows(data):
    """Reduce the N1 modes to one relative error and one amplitude power per order."""
    rows = {row["observable"]: row for row in theory.score("N1", data)}
    amplitude = data["meta"]["amplitude"]
    yield observed("secondary_potential", rows["phi_2_max_error"]["measured"] / amplitude)
    for name, modes in (("primary", "01"), ("secondary", "2"), ("tertiary", "34")):
        errors, powers = [], []
        for key in (f"{potential}_{i}" for potential in ("phi", "psi") for i in modes):
            if key + "_power" in rows:
                peak = np.hypot(*(rows[f"{key}.{part}"]["reference"] for part in ("real", "imag")))
                errors.append(rows[key + "_max_error"]["measured"] / peak)
                powers.append(rows[key + "_power"]["measured"])
        yield observed(name + "_error", max(errors))
        yield observed(name + "_power", np.mean(powers))


def shear(operator, grid, physics):
    grid = dict(grid)
    substeps = grid.pop("substeps")
    return wave_run.shear(operator, grid, substeps=substeps, **physics)


def shear_rows(data):
    half, final = data["y"][1:]
    ref, norm, centre = data["ref"], data["norm"], data["meta"]["sidebands"]

    def power(x):
        return norm @ np.sum(abs(x) ** 2, axis=-1)

    # equal species carry no field, so both follow the same shear
    yield observed("species_difference", np.max(abs(data["y"][:, 0] - data["y"][:, 1])))
    yield observed("half_error", np.sqrt(power(half[0] - ref[1])))
    yield observed("half_carrier", np.sqrt(norm @ abs(half[0][:, centre]) ** 2))
    yield observed("return_error", np.sqrt(power(final[0] - ref[2])))
    yield observed("energy_loss", 1 - power(final[0]))


def slab(function, operator, grid, physics):
    return {"meta": {}, "rows": list(function(operator, **grid, **physics))}


def slab_rows(data):
    return data["rows"]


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
    "numerical_loss_fraction",
    "energy_balance_defect",
    "interior_balance_defect",
    "peak_normalized_flux_error",
    "incident_mode_outflow_fraction",
)
MIRROR = (*DISTRIBUTION, "upper_band_power", "upper_band_error_power")
WELL = (*MIRROR, "bounce_frequency", "outside_support_fraction", "return_error")
LEAKAGE = ("separatrix_leakage", "first_sample_leakage", "final_leakage")
RETURN = ("bounce_period", "transit_period", "return_amplitude", "turn_s")
MATRICES = ("probe", "central_rate", "damping_rate", "energy_balance")
KINETIC = ("field", "central_rate", "damping_rate")


def orbit_case(name, question, grid, refine, kinds, physics=None, **options):
    model = name[:2]
    grid = {**grid, "substeps": grid.get("substeps")}
    return Case(
        name,
        question,
        partial(orbit, model),
        partial(orbit_rows, model),
        grid,
        refine,
        kinds,
        physics or {},
        **options,
    )


def packet(name, question, kinds, physics, **options):
    return orbit_case(name, question, {"ns": 32}, (("ns",),), kinds, physics, **options)


def electromagnetic_packet(name, question, physics):
    return packet(
        name,
        question,
        kinds(
            ("opposite_wave_norm", "max_work_defect"),
            (*TRANSFER, *OUTFLOW, "phi_relative_error", "apar_relative_error"),
        ),
        physics,
        claims={"opposite_wave_norm": "decoupled waves"},
    )


def mirror(name, question, accuracy, physics=None, *, grid=(32, 64), vpmax=None, **options):
    """A single magnetic moment in a parallel well, refined along both streaming directions."""
    return orbit_case(
        name,
        question,
        {"ns": grid[0], "nvpar": grid[1], "vpmax": vpmax},
        (("ns", "nvpar"),),
        kinds(PASSIVE, accuracy),
        physics,
        **options,
    )


def wave_case(name, question, kinds, physics=None, *, score=None, **grid):
    model = name.partition("-")[0]
    return Case(
        name,
        question,
        partial(wave, model),
        score or partial(wave_rows, model),
        {"ns": 24, "nvpar": 128, "nmu": 16, "vpmax": 4.0, "substeps": None, **grid},
        (("ns",), ("nmu",)),
        kinds,
        physics or {},
    )


def adiabatic(accuracy=(), diagnostic=()):
    # quasineutrality fixes the density per unit potential
    return kinds(("quasineutrality",), ("omega", "gamma", "moments_0", *accuracy), diagnostic)


def two_species(*accuracy):
    return kinds((), ("omega", "gamma", "moments_0", "moments_1", *accuracy))


def slab_case(name, function, question, grid, refine, kinds, physics=None, **options):
    return Case(
        name,
        question,
        partial(slab, function),
        slab_rows,
        grid,
        refine,
        kinds,
        physics or {},
        **options,
    )


ORBITS = (
    orbit_case(
        "P1",
        "Does a passive harmonic stream, phase mix and recur on a periodic line?",
        {"ns": 32, "nvpar": 12, "nmu": 4},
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
        kinds((*PASSIVE, "max_work_defect"), (*TRANSFER, *OUTFLOW, "backward_band_fraction")),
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
    orbit_case(
        "D1",
        "Are the curvature and grad-B drift frequencies correct at every velocity?",
        {"ns": 32, "nvpar": 24, "nmu": 8, "substeps": 1},
        (("substeps",),),
        # the phase of every node is exact in velocity, so only the timestep contributes
        kinds(PASSIVE, (*DISTRIBUTION, "curvature", "grad_B", "frequency_max_error")),
        {"drift": "combined"},
    ),
    orbit_case(
        "D2",
        "Does the density decay by drift phase mixing?",
        {"ns": 32, "nvpar": 24, "nmu": 8},
        (("nmu",), ("nvpar",)),
        kinds(PASSIVE, (*DISTRIBUTION, "density_max_error", "density_real", "density_imag")),
        {"drift": "combined"},
    ),
    orbit_case(
        "D3",
        "Does streaming combine correctly with a drift that varies along the line?",
        {"ns": 16, "nvpar": 2, "nmu": 8},
        (("ns",),),
        kinds(PASSIVE, (*DISTRIBUTION, "amplitude", "phase_error")),
    ),
    mirror(
        "M1",
        "Does a function of the energy stay constant in a mirror field?",
        (*MIRROR, "equilibrium_max_change"),
        {"profile": "temperature"},
    ),
    mirror(
        "M2",
        "Does a displaced distribution return after one bounce in a harmonic well?",
        (*WELL, "first_turn_s"),
    ),
    mirror(
        "M4",
        "Does a packet turn near the edge of the velocity box?",
        (*WELL, "edge_max_error", "core_max_error"),
    ),
    mirror(
        "M3a",
        "Does an energy shell around the separatrix stay stationary?",
        (*MIRROR, "trapped_power_error", "passing_power_error", "equilibrium_max_change"),
        {"variant": "M3a"},
    ),
    mirror(
        "M3b",
        "Does a one-sided shell stay on its side of the separatrix?",
        (*MIRROR, *LEAKAGE),
        {"variant": "M3b"},
        grid=(192, 512),
        vpmax=1.5,
        factors=(1, 2),
    ),
    mirror(
        "M3c",
        "Does a packet next to the separatrix return after its elliptic period?",
        (*MIRROR, *LEAKAGE, *RETURN),
        {"variant": "M3c"},
        grid=(192, 512),
        vpmax=1.5,
        factors=(1, 2),
    ),
    mirror(
        "M3d",
        "Does a moving shell wind up correctly across the separatrix?",
        (*MIRROR, "trapped_power_error", "passing_power_error", "refined_moment_error"),
        {"variant": "M3d"},
    ),
    mirror(
        "T1",
        "Does a trapped packet bounce and precess correctly in a torus?",
        (
            *MIRROR,
            *RETURN,
            "separatrix_leakage",
            "drift_phase",
            "mean_drift",
            "orbit_amplitude_max_error",
        ),
        {"geometry": "miller"},
    ),
)

WAVES = (
    wave_case("K1", "Is the ion acoustic wave with adiabatic electrons correct?", adiabatic()),
    wave_case("K2", "Is the ion acoustic wave with kinetic electrons correct?", two_species()),
    wave_case(
        "K3",
        "Is the ion acoustic wave with two ion species correct?",
        two_species("moments_2"),
        nvpar=144,
    ),
    wave_case(
        "K4",
        "Are the frequency, growth and eigenfunction of the slab ITG mode correct?",
        # the undamped ballistic part of the launch remains relative to the growing mode
        adiabatic(diagnostic=("relative_L2_0",)),
        nvpar=56,
    ),
    wave_case(
        "K4-threshold",
        "Is the critical gradient of the slab ITG mode correct?",
        kinds((), ("critical_a", "fractional_shift", "critical_omega")),
        {"threshold": True},
        score=threshold_rows,
        nvpar=56,
    ),
    wave_case(
        "K5",
        "Is the unsheared universal mode correct?",
        two_species("relative_L2_0", "relative_L2_1"),
    ),
    wave_case(
        "K6",
        "Is the electron temperature gradient mode with kinetic ions correct?",
        two_species("relative_L2_0", "relative_L2_1"),
    ),
    wave_case("K7", "Is the toroidal ITG mode correct?", adiabatic(("relative_L2_0",))),
    wave_case("E1", "Is the kinetic shear Alfven wave correct?", two_species("fields")),
    wave_case("E2", "Is the propagating compressive mode correct?", two_species("fields")),
    wave_case(
        "E2-high",
        "Is the nonpropagating compressive mode correct at high beta?",
        two_species("fields"),
        {"beta": 10.0},
    ),
    wave_case("E3", "Is the shear Alfven wave with compression correct?", two_species("fields")),
    wave_case("E4", "Is the electrostatic high-frequency mode correct?", two_species()),
    wave_case(
        "C2",
        "Is the acoustic wave with pitch-angle scattering correct?",
        kinds((), (f"{x}_max_error" for x in wave_run.model("C2").channels)),
    ),
    wave_case(
        "N1",
        "Do two shear Alfven waves transfer energy at the predicted order?",
        # the reference is the long-wavelength limit, which no grid approaches
        kinds(
            (),
            ("secondary_potential",),
            [f"{x}_{y}" for x in ("primary", "secondary", "tertiary") for y in ("error", "power")],
        ),
        score=collision_rows,
        ns=12,
        nvpar=24,
        nmu=8,
    ),
    Case(
        "recurrence",
        "Does a neutral perturbation return after it was sheared by a travelling wave?",
        shear,
        shear_rows,
        {"ns": 18, "substeps": 128},
        (("ns",),),
        kinds(
            ("species_difference",),
            ("half_error", "half_carrier", "return_error"),
            ("energy_loss",),
        ),
    ),
)

CHECKERBOARDS = (
    slab_case(
        "CB1",
        checkerboard.null_mode,
        "Does a local drive amplify the extra null mode of an even grid?",
        {"ns": 16, "nvpar": 32, "nmu": 32},
        (("ns",), ("nmu",)),
        kinds(
            ("isolation", "undamped_copy"),
            ("gamma", "omega"),
            ("fit_residual", "null_growth_rate", "null_energy_gain"),
        ),
    ),
    slab_case(
        "CB2",
        checkerboard.carrier_decay,
        "Does the damping remove the grid-scale carrier of each electromagnetic wave?",
        {"ns": 16},
        (("ns",),),
        kinds(
            (*MATRICES, "opposite_waves", "energy_growth"),
            (),
            ("remaining_amplitude", "field_peak"),
        ),
        claims={"opposite_waves": "decoupled waves", "energy_growth": "no energy growth"},
    ),
    slab_case(
        "CB3",
        checkerboard.symbol,
        "Do the derivative and the damping of every harmonic match their symbols?",
        {"ns": 16},
        (("ns",),),
        kinds((*MATRICES, "symbol", "projected_damping"), (), ("remainder", "fundamental_loss")),
    ),
    slab_case(
        "CB4",
        checkerboard.transit,
        "Does the fundamental electromagnetic wave return after one transit?",
        {"ns": 16},
        (("ns",),),
        kinds(
            MATRICES,
            (
                f"{prefix}{x}"
                for prefix in ("", "linked_")
                for x in ("transit_error", "upper_band_fraction")
            ),
        ),
    ),
    slab_case(
        "CB5",
        checkerboard.open_packets,
        "Does the energy of a packet leaving two blocks go into outflow and damping only?",
        {"ns": 16},
        (("ns",),),
        kinds(
            MATRICES,
            ("energy_budget", "packet_energy"),
            ("smooth_volume_loss", "carrier_volume_loss"),
        ),
    ),
    slab_case(
        "CB6",
        checkerboard.charge_separation,
        "How much potential does unequal damping of two cancelling charges create?",
        {"ns": 16},
        (("ns",),),
        kinds(
            (*KINETIC, "species_decay", "potential_decay", "energy_growth"),
            (),
            ("peak_charge", "peak_phi", "peak_energy_gain"),
        ),
        {"k": 0.1, "me": 0.04},
        claims={"energy_growth": "no energy growth"},
    ),
    slab_case(
        "CB7",
        checkerboard.kinetic_response,
        "Do driven modes grow at the rate of their physical parallel wavenumber?",
        {"ns": 16, "nvpar": 32, "nmu": 64},
        (("ns",), ("nvpar", "nmu")),
        kinds(
            ("field", "eigenpair"),
            (
                "resolved_wavenumber",
                *(
                    f"{mode}_{comparison}{suffix}"
                    for mode in ("constant", "null", "resolved", "edge")
                    for comparison in ("spatial", "velocity", "combined")
                    for suffix in ("", "_excess_growth")
                ),
            ),
            (
                f"{mode}_{x}"
                for mode in ("constant", "null", "resolved", "edge")
                for x in ("growth", "damped_growth", "gaussian_growth")
            ),
        ),
        {"me": 0.04},
    ),
    slab_case(
        "CB8",
        checkerboard.zonal_transfer,
        "Does the bracket transfer grid-scale parents into the zonal flow correctly?",
        {"ns": 16},
        (("ns",),),
        kinds(("bracket", "zonal"), (), (f"{x}_upper_band" for x in ("smooth", "mixed", "pair"))),
    ),
    slab_case(
        "CB9",
        checkerboard.connection_length,
        "Are the rates correct on a sheared metric at two connection lengths?",
        {"ns": 16},
        (("ns",),),
        kinds((*KINETIC, "energy_growth"), (), ("phi_peak", "phi_upper_band")),
        {"k": 0.1, "me": 0.04, "shear": 1.0},
        claims={"energy_growth": "no energy growth"},
    ),
)

CASES = {case.name: case for case in (*ORBITS, *WAVES, *CHECKERBOARDS)}
