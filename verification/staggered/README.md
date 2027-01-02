# Staggered nodal gyrokinetics

[The solver](solver.py) advances the even distribution at centres and the odd distribution at faces with RK4 in JAX. Both grids store only nonnegative parallel velocities. The [mesh](core/mesh.py) joins turns and identifies physical ends. The [operators](operators/) provide the field solve, transport, bracket, collisions and damping. See the [formulation](formulation.md) for the discrete equations, conservation identities and limits.

| Command | Purpose |
|---|---|
| [run](run.py) | Evolve a STEP perturbation and track the mode in time |
| [linear](checks/spectra.py) | Estimate eigenpairs with restarted Arnoldi |

`python -m verification.staggered.checks` runs the [verification suite](#verification) on this operator.

## STEP time evolution

The [linear setup](linear.py) selects one open chain for both time evolution and Arnoldi. The [STEP inputs and parity test](../../workflows/comparisons/step.py) are shared with the separate [production comparison](../../workflows/comparisons/step_pilot.py). The grid order is cells per turn, turns, signed parallel speeds and magnetic moments.

Use a new output directory. This small CPU example checks the setup and writes two windows. The run exits with status 1 when it reaches the limit without convergence.

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
set -- run mtm --grid 8 3 6 3 --steps 2 --windows 2 --workers 2 --out "$out/mtm"
python -m verification.staggered "$@" --dry-run
python -m verification.staggered "$@"
```

For the adaptive MTM pilot use `--grid 24 65 16 8` or `--grid 48 65 16 8`, `--steps 128 --windows 60000 --max-seconds 14400 --workers 10 --seed 42`. The collision tables use CPU workers over field strengths and preserve their sorted order. The geometry and STEP normalization use the CPU backend. For a CUDA run expose both backends with `JAX_PLATFORMS=cuda,cpu`. The default device advances the state. Use `--dry-run` to inspect the actual device, grid, active fields and operator before stepping.

Both `run` and `linear` estimate the RK4 modal limit during setup, including `--dry-run`. The report gives the raw limit, safety factor and effective ceiling in native time units. Omit `--dt` for automatic selection or supply it as a tighter upper bound. Recompute the limit when changing the operator.

The [STEP controller](timestep.py) starts at the ceiling and adjusts the step to keep the estimated local error in the free-energy norm below `--rtol` (default $10^{-6}$) relative to the incoming state. A window contains `--steps` accepted steps. Rejected trials leave the state and time unchanged. Eight consecutive rejections stop the run and save the last accepted state. Check accuracy by tightening `--rtol` and comparing at matched physical times. See [linear time integration](formulation.md#linear-time-integration) for the assumptions.

Each window rescales the state to unit energy norm. Growth uses the change in potential amplitude over the window. The observed phase rate sums $\arg(\phi_j^\dagger\phi_{j+1})$ over accepted RK4 steps at cell midpoints and divides by the elapsed STEP time. A coherent mode can rotate many times per window if it advances by less than half a turn per accepted step. Zero overlap makes the phase undefined and triggers the invalid diagnostic check.

The generator supplies an independent rate and residuals. Convergence requires the selected branch parity and both rate discrepancies and all residuals below `--tol` (0.0005) for `--mode-windows` successive windows (5). The output reports the even fractions of both fields and the fraction of potential power in the highest folded parallel bin. The report gives the last accepted `dt`, proposed `next_dt`, window extrema `dt_min` and `dt_max`, largest accepted relative error estimate `max_error`, and window and cumulative rejection counts. The reported STEP time `t` sums accepted timesteps multiplied by `rate_divisor`. Timing excludes the first window from the averages.

The driver prints one JSON record per window. It writes the input settings and final result to `report.json`. It replaces `checkpoint.npz` after the first window, every `--checkpoint-seconds` (300) and on the final window, including a wall limit or SIGTERM. The checkpoint stores both normalized arrays, the profiles, the turn order, the accepted step count, STEP time, last and proposed timesteps and cumulative rejections. Invalid diagnostics or amplification outside `(0, --max-gain)` save `failed.npz` and stop. A time evolution exits successfully only on convergence. Checkpoints are for analysis. The prototype has no resume command.

## Solver interface

Use `project` before evaluating externally supplied states. [Initialization](initialization.py) accepts signed samples on centres and optional analytic face values. The solver exposes `fields` for the tuple `(phi, apar, bpar)` with `None` for disabled fields, `lift` for `(h, (chi, flutter), phi)` with the potential on active modes, and `dual` for the weighted energy pairing.

For a geometry `g`, parameters `p` and initial centre and face arrays, use the public interface below. `quadrature` replaces the midpoint weights in magnetic moment by [the corrected rule](formulation.md#perpendicular-velocity-quadrature), and `Nodal` rejects any other weights. For the mirror force use uniform parallel velocity midpoints and their cell widths as weights. A common positive factor on the two outermost weights is supported with [reduced return accuracy](formulation.md). Set the production dissipation coefficients to zero. The [three numerical losses](formulation.md#closure-of-unresolved-scales) are independent. For a physical-only control set `closure=0`, `spatial=0` and omit `perpendicular`. The nonlinear example assumes $R/a=3$.

```python
from verification.staggered import GXHyperviscosity, Nodal, quadrature

op = Nodal(
    quadrature(g),
    p,
    closure=1.25,
    spatial=0.0025,
    perpendicular=GXHyperviscosity(rmaj=3.0),
    constrain_origin=True,
)
state = op.project((even, odd))
rate = op.rhs(state)
state = op.advance(state, dt, count)
```

`op.shapes` gives the pair of array shapes. Both arrays hold the $\lceil n_v/2\rceil$ nonnegative parallel velocities in increasing order. `split` and `unfold` in [velocity](core/velocity.py) convert from and to signed arrays. The last three axes are the parallel coordinate, radial index and binormal index. A turn stores $n_s$ midpoints and $n_s+1$ faces. A mesh with any open path reserves two additional slots on the even grid. Only physical ends have nonzero weights there. Use `op.cells` to select the midpoints and `op.present` to identify active even nodes. Projection clears the unused slots. `op.stage(state)` exposes individual rates and work terms as `rates` and `powers` before the final constraint projection. For a linear calculation, `value, residuals = op.mode_estimate(state, iy)` fits a nonzonal mode at binormal index `iy` in native time units. The complex rate is $\langle x,Lx\rangle_W/\langle x,x\rangle_W$. The relative residuals use the norm of the corresponding time derivative as denominator. The energy and physical distribution norms include both grids with their own mass and quadrature, including half weights for duplicate linked faces. The stored distribution and individual field residuals use Euclidean norms. A small residual identifies an approximate eigenpair and does not establish that it is the fastest growing mode.

The [packet checks](checks/packets.py) evaluate the first stage on a projected state and pass it to `op.step(state, dt, first=stage)`. This gives the energy budget access to the weak rates and end powers without repeating the stage. Ordinary evolution uses `op.advance` and returns only the final state.

The nonlinear bracket follows `GKParams.mixed_precision`. Set `p = dataclasses.replace(p, mixed_precision=True)` before building `Nodal` for single-precision perpendicular FFTs and real-space products. Use `False` for FP64 work identities. The verification driver sets FP64 explicitly. To check both precisions on a GPU, run `JAX_PLATFORMS=cuda python -m pytest tests/regression/test_staggered.py -k mixed_bracket` on an available device.

## Verification

`python -m verification.staggered.checks` is the command of the [suite](../INTERFACE.md) with the staggered scheme as default operator. It runs the shared orbits, waves and checkerboards through [the adapter](checks/adapter.py) and adds the [cases](checks/cases.py) that need the staggered arrays. The two damping strengths are operator options and default to zero.

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
python -m verification.staggered.checks list
python -m verification.staggered.checks run P2 P4 K4 CB7 recurrence
python -m verification.staggered.checks run K4 carrier --options closure=1.25 spatial=0.0025
python -m verification.staggered.checks run identities --refine ns --grids 17 --set me=0.04 collisions=True
```

The adapter estimates the RK4 limit from the staggered right-hand side with the same probe as the production timestep. CB2 to CB5 probe a collocated distribution and are left out. CB6 and CB9 have no reference for the spatial damping and report the case as unresolved if it is on. P3 and P4 measure energy on both parity grids and integrate end outflow and numerical loss at every RK4 step. The odd part is interpolated to the centres for waveform observation, so the opposite wave of P4 is an accuracy error here and not an identity.

* `identities` reports the largest error over circular and Miller geometry with five field choices. It checks the projected state and rate, origin pressure balance, work, reciprocity, topology and the moments of the mirror, rotation and bracket maps and their mass adjoints. The defaults use 3 by 3 perpendicular indices, 10 by 6 velocity nodes, shear 0.4, beta 0.01, mass ratio 0.0002724486 and zero gradients. The check fixes the velocity and parallel strengths at 1 and uses GX perpendicular damping with $D=0.05$ and $R/a=3$. Set `shear=0` for closed paths only and `vcor` for rotation. `collisions=True` uses the full pair operator at frequency 0.03.
* `waves` replaces CB2 to CB4 on closed lines, without damping. Harmonics are exact eigenvectors here, so the transit error is an identity.
* `packets` replaces CB5. It launches both electromagnetic packets on the staggered arrays, without damping, and accounts for their energy. The budget error comes from the timestep and falls with `steps`, the RK4 steps per cell crossing.
* `carrier` compares the alternating CB1 launch with the exact finite velocity generator at the cutoff, advanced by the same RK4 polynomial. It needs an even grid. The alternating profile has no null mode in this scheme.
* `transfer` checks constant parallel profiles against the local slab bracket with periodic zonals and open nonzonal modes, in electrostatics and with both magnetic fields. It also measures the electrostatic error at an open endpoint for a sinusoidal zonal leg. Use `--refine ns --grids 16 32 64` to check the local order.
* `harmonics`, `onset`, `transit` and `triads` compare the [parallel dynamics](checks/parallel/README.md) with independent predictions.

## Reduced linear spectra

[The linear driver](checks/spectra.py) isolates the connected radial chain through zero at a single nonzero binormal wavenumber. It uses the staggered reference in FP64 with corrected magnetic moment quadrature. Only the finite $k_y$ block enters the operator. The SBP and frozen origin settings in the coefficient input select shared precomputation routines. No zonal mode or origin is present. Both numerical strengths default to zero. Physical end outflow remains active.

| Case | Input and comparison |
|---|---|
| `543`, `775` | Index 2 of the banded deck and control. Supply the archived `stag_compare_20261228` directory with `decks` and `gene/lin`. The comparison uses the three-turn GENE runs at 18 and 36 cells including the 18-cell run with both hyperdiffusions off. |
| `cbc_ad`, `cbc_ke` | Fourth binormal point of the [archived Miller scans](../../docs/validation/crosscode.md). Both use the [reconstructed kinetic case](../../workflows/comparisons/cyclone_kinetic_miller.yaml). The adiabatic variant keeps only the ion, sets beta to zero and switches off both magnetic fields. The archive used other resolutions and the reconstructed kinetic deck has a documented discrepancy. |
| `mtm`, `hybrid` | [Reconstructed STEP pilot](../../workflows/comparisons/step.py) at $k_y\rho_s=0.19$, $a/L_{n_e}=1.06$, with three species and parallel vector potential in both cases. Only hybrid includes magnetic compression. The staggered Landau pair form includes diffusion and drag with no extra model momentum or energy corrections. It differs from the published Sugama comparisons. See the [STEP plan](../../docs/validation/step-section-7-plan.md) for the unresolved inputs and comparison coordinates. |

Run one case and grid at a time. The four grid entries specify cells per turn, linked turns, signed parallel speeds and magnetic moments. Use distinct output directories. For example, a small adiabatic pilot is

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
for ns in 12 18; do
    timeout 180 python -m verification.staggered linear cbc_ad --grid "$ns" 3 12 6 --dt 0.01 --steps 400 --modes 1 --out "$out/$ns"
done
```

Arnoldi applies the same linear map to every vector. It takes `--steps` RK4 steps at the fixed effective ceiling. The example limits the step to 0.01 for adiabatic electrons. Each Arnoldi cycle has dimension `--ncv` and retains `--modes` directions of largest amplification. Increase `--cycles` for additional restarts. The generator quotient gives $\lambda=\gamma+i\,\mathrm{phase\_rate}$ in $v_{th}/R$ for a state proportional to $e^{\lambda t}$. Divide both components by `rate_divisor` for STEP in $c_s/a$. Verify the sign convention before comparing to a frequency defined with $e^{-i\omega t}$. Compare parity and profiles before assigning a branch. MTM requires predominantly odd potential and even parallel vector potential, with the reverse for hybrid.

`report.json` records each candidate, signed work divided by twice the free energy, independent losses in the same units, and the even fraction of each field on the connected chain. `phi_spectrum` folds the per-turn DFT power over radial modes. Its last bin is the exact Nyquist bin only for even grids. The velocity spectra fold the signed distribution separately by species, adding parity powers with their spatial quadrature. Both spectra are normalized diagnostics. `fields.npz` stores the complex profiles by zero-based mode index in link order, with even fields sampled at the midpoints and shared odd faces included once.

A zero exit requires all requested modes to satisfy `--tol` (default $10^{-6}$) for the relative generator residuals in all channels, the RK4 amplification error scaled by $\max(1,|\mu|)$ and the absolute work balance error in native rate units. The last check includes drift work and the difference between signed work and independent loss for each dissipative term. Unresolved candidates remain in the report and give a nonzero exit. These checks identify discrete eigenpairs. They cannot establish completeness of the unstable spectrum, branch identity or agreement with the archive.

For 543 and 775 begin with three turns, then repeat with seven before inferring localization. Compare the Nyquist share and phase rate together with the resolved physical branch. Change cells per turn, chain length, parallel velocity count, magnetic moment count and timestep separately. Keep the time window fixed when halving the timestep. Vary `--seed` and the Krylov dimension to check for missed modes. Compare any nonzero `--closure` or `--spatial` with the zero-strength control at fixed physics and grid.
