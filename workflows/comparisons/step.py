"""STEP equilibrium, unit conversion and mode convergence for both solvers."""

import math
from dataclasses import replace

from gyaradax.interop.case import COLLISION_TERM_DEFAULTS, ELECTRON_MASS_DEUTERIUM, Case, Species
from gyaradax.interop.cgyro.input import reference

R_OVER_A = 2.0
RHO = 0.64


def pilot(branch, electron_gradient, ky_rhos=0.19, transfer_electron_drive=False):
    """Kennedy Table 2, supplemented by Giacomin Table 1 at the same SimDB surface."""
    hybrid = branch == "hybrid"
    species = tuple(
        Species(z, mass, temp, density, R_OVER_A * lt, R_OVER_A * ln)
        for z, mass, temp, density, lt, ln in (
            (1, 1, 1.03, 0.53, 1.82, 1.06),
            (1, 1.4975, 1.03, 0.47, 1.82, 0.99),
            (-1, ELECTRON_MASS_DEUTERIUM, 1, 1, 1.58, electron_gradient),
        )
    )
    if transfer_electron_drive:
        electron = species[-1]
        ion_pressure = sum(s.dens * s.temp for s in species[:-1])
        extra_rlt = electron.dens * electron.temp * electron.rlt / ion_pressure
        species = tuple(replace(s, rlt=s.rlt + extra_rlt) for s in species[:-1]) + (
            replace(electron, rlt=0.0),
        )
    case = Case(
        name=f"step_ec_hd_q35_{branch}",
        species=species,
        adiabatic=False,
        te_ad=1,
        ne_ad=1,
        model="miller",
        q=3.5,
        shat=1.2,
        eps=RHO / R_OVER_A,
        shape={
            "kappa": 2.56,
            "delta": 0.29,
            "dRmil": -0.40,
            "skappa": RHO * 0.06 / 2.56,
            "sdelta": RHO * 0.46 / math.sqrt(1 - 0.29**2),
        },
        beta=0.09,
        betaprime=R_OVER_A * -0.48,
        gradp_type="beta_prime",
        nlapar=True,
        nlbpar=hybrid,
        ns=64 if hybrid else 96,
        nkx=5 if hybrid else 65,
        nvpar=32 if hybrid else 64,
        nmu=24 if hybrid else 32,
        vpar_max=4,
        dissipation={"disp_par": 1.0, "disp_vp": 0.2, "disp_x": 0.0, "disp_y": 0.0},
    )
    units = reference(case, RHO)
    # ky uses the flux-based binormal convention: n=1 gives (q/r)*rho_s/(B_unit/B0).
    return replace(
        case,
        krhomax=ky_rhos * units.binormal,
        collisions={
            "freq_override": True,
            "freq": 0.03 * units.rate * math.sqrt(ELECTRON_MASS_DEUTERIUM),
            **dict.fromkeys(COLLISION_TERM_DEFAULTS, True),
        },
    ), units


def mode_window(branch, even, observed, fitted, errors, tolerance, streak):
    """Track consecutive windows with consistent fields, rates and branch parity."""
    phi, apar = even
    parity = phi > 0.5 > apar if branch == "hybrid" else phi < 0.5 < apar
    mismatch = observed - fitted
    largest = max(*errors, abs(mismatch.real), abs(mismatch.imag))
    passed = tolerance is not None and parity and largest < tolerance
    return parity, streak + 1 if passed else 0
