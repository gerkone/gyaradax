# Verification suite interface

This page defines how a case, an operator and a report fit together. Every orbit, wave, checkerboard and slab case uses it.

## Why there are no accuracy limits

A limit tuned to one grid does not say whether the error converges or what limits it. The suite reports the error on several grids and the observed order instead. FP64 on CPU, SBP closure, timestep refined with the grid. K4 uses upwind damping 0.1, the others have none. T1 uses Miller geometry.

| Case and observable | Former limit | Refined | Grids | Error | Observed order |
|---|---:|---|---|---|---|
| P4 relative L2 | 0.06 | `ns` | 32, 64, 128 | 3.9e-2, 3.1e-3, 2.2e-4 | 3.6, 3.8 |
| K4 omega | 0.02 | `ns` | 12, 24, 48 | 8.7e-3, 7.6e-3, 7.7e-3 | 0.2, 0.0 |
| K4 omega | 0.02 | `nmu` | 8, 16, 32 | 3.3e-2, 7.7e-3, 1.9e-3 | 2.1, 2.0 |
| M3d relative L2 | 0.8 | `ns`, `nvpar` | 64x128, 128x256, 256x512 | 0.61, 0.44, 0.33 | 0.5, 0.4 |
| T1 relative L2 | 0.68 | `ns`, `nvpar` | 32x64, 64x128, 128x256 | 1.04, 0.62, 0.32 | 0.7, 1.0 |

K4 passed at all three values of `ns`, because its error comes from the midpoint rule in magnetic moment and not from the parallel operator. M3d and T1 passed and are not in the asymptotic range at these grids.

## Three parts

```
case       physics, initial state, observables, independent reference
operator   discretization under test, with its own discrete references
report     runs a case on several grids, prints error and order, decides the exit status
```

A case never names an operator. An operator never defines an observable. Neither holds a tolerance. [report.py](report.py) runs the grids and holds the one roundoff bound.

### Operator

[operators.py](operators.py) holds the interface and `Collocated`, which covers `sbp_4_2_linked` and `native` with both damping forms. The [README](README.md#adding-an-operator) lists the members. All orbits, waves and checkerboards take the operator as an argument. An experimental scheme lives in its own package and imports the suite. The suite does not import it.

### Case

A [case](suite.py) holds its question, default grid and physics, the axes that are refined, a run and a score function, and the kind of every observable. The run function receives the operator, the grid and the physics. The score function compares the trace with the independent reference and returns reference and measured values that the case has already normalized. An observable without a declared kind raises an error.

| Kind | Meaning | Report | Fails |
|---|---|---|---|
| `identity` | Holds for the discrete scheme on every grid | Error per grid | Above 1e-10, one bound for the suite |
| `accuracy` | Vanishes under refinement of the listed axes | Error per grid and observed order | Never |
| `diagnostic` | No reference that refinement approaches, or depends on a chosen strength | Value per grid | Never |

An energy or power identity uses its square root, so that one bound applies to all amplitudes. The order is $\log(e_1/e_2)/\log r$ for refinement ratio $r$ and is left out once the error is below the identity bound. A measurement that cannot be made, such as a missing return peak or an ambiguous root count, is `unresolved` and gives the reason. The other observables of that grid are still reported.

An identity can hold for one operator and not for another. The native stencil has no discrete free-energy balance. An operator lists the properties it has in `claims`, and a case names the claim that an identity needs. Without the claim the observable counts as accuracy, so its error and order are still shown. For example, the opposite wave of P4 stays at roundoff without damping and with upwind damping. Curvature damping couples the waves, and the error vanishes under refinement.

### Command

```sh
python -m verification list
python -m verification run P4
python -m verification run K4 --refine nmu --grids 8 16 32 --grid ns=48
python -m verification run P1 P4 --options damping=upwind strength=0.1 --out result.json
python -m verification run P4 --operator package.module:Class --options key=value
python -m verification compare base.json result.json
```

The default operator is the production closure without damping. `--options` sets its arguments. `--grid` replaces fixed resolutions and `--set` replaces physics. Without `--refine` a case runs each of its own refinements at one, two and four times the default grid. With `--refine` and `--grids` the first axis takes the given values and any further axis scales with it. All other axes stay fixed. The driver chooses the timestep from the stability limit of the operator, so it shrinks with the grid where streaming limits it. Set `--grid substeps=N` to fix the RK4 steps per sample, or refine `substeps` to isolate the error in time. `compare` prints the ratio of errors between two reports, which replaces the limits as the way to detect a change against a base commit.

### Exit status

The command exits with one if an identity is broken or a grid is unresolved, and with zero otherwise. Accuracy errors and their orders are printed and never decide the status. A scheme that does not converge therefore exits with zero. With the native closure P4 keeps a relative error of 0.8 at every grid, because its open ends reflect the fast wave. The report marks every such error as `not converging` and counts them next to the status `no identity claimed`. The mark means that the last refinement reduced the error by less than 10% and that the error is above the roundoff bound. It refers to the refined axes only. K4 does not converge in `ns` because its error comes from `nmu`. The pytest regressions assert that identities hold and that accuracy errors decrease between two grids, and `compare` shows the size of any change.

## Kinds by case

| Cases | Identity | Accuracy | Diagnostic |
|---|---|---|---|
| P1 to P4 | Zero potential and passive cancellation, opposite wave of P4 | Distribution error, remaining energy, net outflow, energy balance | |
| D1 to D3 | Zero potential and passive cancellation | D1 drift frequencies in the timestep, D2 density in the velocity grid, D3 distribution | |
| M1 to M4, T1 | Zero potential and passive cancellation | Distribution error, trapped and passing power, periods, separatrix leakage | |
| K1 to K7, E1 to E4, C2 | Quasineutrality with adiabatic electrons | Frequency, growth, polarization, final eigenfunction | K4 eigenfunction with the launch transient |
| N1 | | Zero secondary potential | Difference from the long-wavelength fluid limit |
| recurrence | Equal response of both species | Half-cycle and return error | Energy loss |
| CB1 | Isolation of the constant mode, undamped copy | Growth and frequency of the driven mode | Growth of the null mode at the chosen strength |
| CB2, CB3 | Field, span, central and damping matrices, energy balance, symbol, projected damping | | Remaining amplitude, loss of the fundamental |
| CB4, CB5 | Matrices as in CB2 | Transit and packet error, energy budget | Selective damping |
| CB6, CB9 | Field and rate matrices, no energy growth | | Peak charge and potential |
| CB7 | Field and eigenpair | Error against the physical and Maxwellian roots | Growth on the grid and for Gaussian velocities |
| CB8 | Bracket and zonal field | | Upper-band content |

## Outside this interface

`kinetic.py`, `electromagnetic.py`, `zonal_gam.py` and `collisions.py` produce the scans of the [validation notebooks](../notebooks/validation/README.md) and keep their own commands. They run gyaradax and GKW. `reports/` compares saved traces of these codes, GENE and CGYRO with theory. The suite uses their analytic formulas. Z1 to Z4, C1, S1 and S2 are not registered as suite cases.
