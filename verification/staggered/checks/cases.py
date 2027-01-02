"""Cases that need the staggered arrays, next to the shared ones that apply to the scheme."""

from verification import suite
from verification.suite import kinds, slab_case

from . import checkerboards
from .identities import identities
from .parallel import geometry, harmonics, triads

# these probe a collocated distribution, waves and packets replace them
COLLOCATED = ("CB2", "CB3", "CB4", "CB5")

STAGGERED = (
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
                "interpolation_moments",
                "mirror_moments",
                "face_continuity",
                "charge",
                "pressure_balance",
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
        checkerboards.transfer,
        "Does the bracket preserve constants and resolve a smooth mixed endpoint?",
        {"ns": 16},
        (("ns",),),
        kinds(
            (
                f"{name}_{grid}"
                for name in ("electrostatic", "electromagnetic")
                for grid in ("centre", "face")
            ),
            accuracy=("electrostatic_mixed_endpoint",),
        ),
        factors=(1,),
    ),
    slab_case(
        "harmonics",
        harmonics.harmonics,
        "Does every parallel harmonic respond, grow and lose energy as predicted?",
        {"ns": 8, "nvpar": 12, "nmu": 4, "vpmax": 4.0},
        (("nvpar", "nmu"),),
        kinds(
            ("field", "generator", "loss", "leakage", "loss_gain", "conservative_work"),
            (
                "response",
                "species_charge",
                "root_count",
                "growth",
                "frequency",
                "polarization",
            ),
            ("fastest_loss", "charge_source", "current_source"),
        ),
        {"model": "AB", "k": None, "te": None, "me": 0.04, "beta": 0.01, "drive": None},
        factors=(1, 2),
    ),
    slab_case(
        "onset",
        harmonics.onset,
        "At which fraction of the K4 threshold does a growing mode appear?",
        {"ns": 8, "nvpar": 12, "nmu": 4, "vpmax": 4.0},
        (("nvpar", "nmu"),),
        kinds((), ("critical_drive",)),
        {"k": None, "te": None, "margin": 1e-6},
        factors=(1, 2),
    ),
    slab_case(
        "transit",
        geometry.transit,
        "Does a wave keep its speed where the transit rate varies along the line?",
        {"ns": 10, "nvpar": 12, "nmu": 4, "vpmax": 4.0},
        (("ns",),),
        kinds(("field", "work"), ("rate", "upper_band_rate")),
        {"warp": 0.4, "coupled": True},
    ),
    slab_case(
        "triads",
        triads.triads,
        "Does the bracket transfer every pair of parallel harmonics as predicted?",
        {"ns": 8},
        (("ns",),),
        kinds(
            ("stencil", "even_product"),
            ("smooth_product",),
            ("resolved_product", "aliased_product"),
        ),
        {"zonal": True, "em": True},
        factors=(1, 2),
    ),
)

CASES = {name: case for name, case in suite.CASES.items() if name not in COLLOCATED}
CASES |= {case.name: case for case in STAGGERED}
