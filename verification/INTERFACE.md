# Verification suite interface

This page defines how a case, an operator and a report fit together. The operator interface is implemented. The case record, the single command and the failure rule are proposed and not implemented.

## Problem

- The same question is asked in four ways: `theory orbit`, `theory wave`, `checkerboard` and `sbp_slab` each have their own arguments, defaults, output and exit rule. Orbits default to zero damping, waves to upwind 0.1 and checkerboards to curvature.
- Accuracy is decided by limits chosen for one grid, for example 1.5 for M3b, 0.8 for M3d, 0.68 for T1 and 1% for CB7. A pass says that the grid used is the grid the limit was set on. It does not say whether the error converges or what limits it.
- Exact identities and accuracy errors share one list of checks, so a broken energy balance and a coarse grid look the same.

## What refinement shows

Existing cases, FP64 on CPU, SBP closure, one row per refinement. The timestep is refined with the grid. P2, P4, M3d and T1 have no damping, T1 uses Miller geometry. K4 uses upwind 0.1.

| Case and observable | Limit today | Refined | Grids | Error | Observed order |
|---|---:|---|---|---|---|
| P4 relative L2 | 0.06 | `ns` | 32, 64, 128 | 3.9e-2, 3.1e-3, 2.2e-4 | 3.6, 3.8 |
| P2 relative L2 | 0.07 | `ns` | 32, 64, 128 | 4.6e-2, 4.2e-3, 3.2e-4 | 3.4, 3.7 |
| K4 omega | 0.02 | `ns` | 12, 24, 48 | 8.7e-3, 7.6e-3, 7.7e-3 | 0.2, 0.0 |
| K4 omega | 0.02 | `nmu` | 8, 16, 32 | 3.3e-2, 7.7e-3, 1.9e-3 | 2.1, 2.0 |
| M3d relative L2 | 0.8 | `ns`, `nvpar` | 64x128, 128x256, 256x512 | 0.61, 0.44, 0.33 | 0.5, 0.4 |
| M3d trapped power | 0.05 | `ns`, `nvpar` | 64x128, 128x256, 256x512 | 5.6e-2, 2.1e-2, 9.6e-3 | 1.4, 1.1 |
| T1 relative L2 | 0.68 | `ns`, `nvpar` | 32x64, 64x128, 128x256 | 1.04, 0.62, 0.32 | 0.7, 1.0 |
| T1 bounce period | 0.70 | `ns`, `nvpar` | 32x64, 64x128, 128x256 | 0.55, 0.46, 0.26 | 0.3, 0.9 |

K4 passes at all three values of `ns`, because its error comes from the midpoint rule in magnetic moment and not from the parallel operator. P4 converges at close to fourth order. M3d and T1 pass their limits and are not in the asymptotic range at these grids. The present output shows none of this.

## Three parts

```
case       physics, initial state, observables, independent reference
operator   discretization under test, with its own discrete references
report     runs a case on several grids, prints error and order, decides the exit status
```

A case never names an operator. An operator never defines an observable. Neither holds a tolerance.

### Operator (implemented)

[operators.py](operators.py) holds the interface and `Collocated`, which covers `sbp_4_2_linked` and `native` with both damping forms. The [README](README.md#adding-an-operator) lists the members. All orbits, waves and checkerboards take the operator as an argument. An experimental scheme lives in its own package and imports the suite. The suite does not import it.

### Case (proposed)

```python
@dataclass(frozen=True)
class Case:
    name: str        # P4
    question: str    # one sentence, printed by the list command
    grid: dict       # default grid, e.g. {"ns": 64, "nmu": 4}
    refine: tuple    # axes that change the error, e.g. ("ns",) or ("ns", "nvpar")
    run: Callable    # run(operator, grid, **physics) -> iterable of Measurement


@dataclass(frozen=True)
class Measurement:
    observable: str
    kind: str        # identity, accuracy or diagnostic
    reference: float
    measured: float
    scale: float     # divides the error, given by the case and never by the result
```

| Kind | Meaning | Report | Fails |
|---|---|---|---|
| `identity` | Holds for the discrete scheme on every grid | Error in units of `scale` | Above 1e-10, one bound for the suite |
| `accuracy` | Vanishes under refinement of the listed axes | Error per grid and observed order | Never |
| `diagnostic` | No reference, or depends on a chosen strength | Value per grid | Never |

An energy or power identity uses its square root, so that one bound applies to all amplitudes. The order is $\log(e_1/e_2)/\log r$ for refinement ratio $r$ and is left out once the error is below the identity bound. A case that cannot produce its observable, such as a missing return peak or an ambiguous root count, is `unresolved` and gives the reason.

An identity can hold for one operator and not for another. The native stencil has no discrete free-energy balance. An operator lists the identities it claims in `claims`. An identity it does not claim is reported as a diagnostic.

### Command (proposed)

```sh
python -m verification list
python -m verification run P4 --refine ns --grids 32 64 128
python -m verification run K4 T1 CB7 --damping upwind --strength 0.1 --out result.json
python -m verification run P4 --operator package.module:Class
python -m verification compare base.json result.json
```

The defaults are the production operator with zero strength, the default grid of the case and two refinements by a factor of two. All other grid axes stay fixed. Every line of the output states the operator, strength, grid, timestep and precision. `compare` prints the ratio of errors between two reports, which replaces the limits as the way to detect a change against a base commit.

### Exit status (proposed)

The command exits with one if an identity is broken or a case is unresolved, and with zero otherwise. Accuracy errors and their orders are printed and never decide the status. The cost is that a loss of accuracy is no longer caught by the exit status alone. The pytest regressions therefore assert identities and that each accuracy error decreases between two grids, and `compare` shows the size of any change.

## Where the present checks go

| Cases | Identity | Accuracy | Diagnostic |
|---|---|---|---|
| P1 to P4 | Zero potential and passive cancellation, opposite wave of P4 | Distribution error, remaining energy, net outflow, energy balance | |
| D1 to D3 | D1 drift frequencies | D2 density, D3 distribution | |
| M1 to M4, T1 | Zero potential and passive cancellation | Distribution error, trapped and passing power, periods, separatrix leakage | |
| K1 to K7, E1 to E4, C2, N1 | | Frequency, growth, polarization, transfer | Fit residual |
| CB1 | Isolation of the constant mode, undamped copy | Growth and frequency of the driven mode | Suppression at the chosen strength |
| CB2, CB3 | Field, span, central and damping matrices, energy balance, projected damping | | Field content |
| CB4, CB5 | Energy budget | Transit and packet error | Selective damping |
| CB6, CB9 | Field and rate matrices, no energy growth | | Peak charge and potential |
| CB7 | Field and eigenpair | Error against the physical and Maxwellian roots | Gaussian roots |
| CB8 | Bracket and zonal field | | Upper-band content |
| Slab | Characteristic speeds | Transit and recurrence error | Loss at the chosen strength |

## What this removes

- `cases.limits`, `cases.decide`, and `checkerboard.assess` and `refinement`, replaced by the kind of each measurement and one report.
- The separate argument parsers of `theory orbit`, `theory wave`, `checkerboard` and `sbp_slab`.
- From this package, the campaigns that run GENE, CGYRO and GKW: `kinetic`, `collisions`, `electromagnetic`, `zonal_gam` and `reports`. They belong in `workflows/`. Their analytic roots stay here. This is a separate change.

## Order of work

1. Operator interface. Done, with identical results for the production closures.
2. `Case`, `Measurement` and the report, with P1 to P4 and K4 converted first.
3. The remaining orbits, waves, checkerboards and slab. Remove the old commands and limits in the same change.
4. Move the campaigns to `workflows/`.
