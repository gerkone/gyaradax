# Parallel refinement on kinetic archive states

Run `sbp_calibration.py` from the repository root with the project's JAX interpreter
and one assigned GPU. The three kinetic electrostatic decks and their checkpoints
live under the directory specified by `GYARADAX_UKAEA_ROOT` (the parent of `kinetic_rv1_datagen` and `preprocessed_v2`). The output contains distribution
data derived from those files. Use private storage outside the checkout.
The commands below assume `OUT` names a new directory and `CUDA_VISIBLE_DEVICES`
already selects the GPU.

```bash
umask 077
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
study=verification.sbp_calibration
python -m "$study" audit "$OUT"
python -m "$study" spectrum "$OUT" --scheme native --ns 18 --ncv 16
python -m "$study" replay "$OUT"
python -m "$study" spectrum "$OUT" --ncv 20 --interval .5
python -m "$study" compare "$OUT" --case 534
python -m "$study" compare "$OUT/short" --case 534 \
    --window .001 --ns 18 144 288 --restricted-start --probes packet
python -m "$study" spectrum "$OUT/restarted" --scheme sbp_4_2_linked --ns 18 \
    --ncv 36 --interval 1 --restarts 3
python -m "$study" branch "$OUT" --ky 13
for d in .1 1; do
    python -m "$study" branch "$OUT" --ky 13 --ns 18 --d "$d"
done
for case in 749 rv2; do
    python -m "$study" compare "$OUT" --case "$case" --probes smooth zonal
    python -m "$study" compare "$OUT/short" --case "$case" --probes packet \
        --window .001 --ns 18 144 288 --restricted-start
done
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
for case in 534 749 rv2; do
    python -m "$study" nonlinear "$OUT/full" --case "$case" --window .001 --windows 2
done
python -m "$study" nonlinear "$OUT/finer" --case 534 --ns 18 72 108 --window .001 --windows 1
python -m "$study" nonlinear "$OUT/full" --case 534 --window .001 --windows 1 --smooth-start
```

Use a separate output directory for each window or grid sequence. The default
closure is `sbp_4_2_linked`. Linear subproblems keep the original wavevectors, box
normalization and every member of each excited chain. The spectral search and
native eigenvector replay retain all 191 radial entries. The nonlinear tests
retain the entire box. Use a high-memory GPU for the full-box tests. The
72-point collisional run requested a single 98 GiB allocation on an H200.
The platform allocator avoids reserving a fixed-size pool for these runs.
No run changes the archived inputs.

## Reading the results

- **audit** checks the native-grid field and flux diagnostics and verifies
  that species, velocities, perpendicular coordinates and links stay fixed.
  The historical banding statistic uses the archive's real-space reconstruction.
  `spectral_share` includes the full stored spectrum.
- **spectrum** searches for three Ritz pairs at the first finite binormal
  wavenumber. Inspect each relative residual against the continuous-time
  operator, including when the overall restarted Arnoldi search warns.
  The default search without `--ncv` only evaluates the starting state.
  A residual above 1e-4 leaves that estimate unresolved. Increasing the
  Krylov dimension or restart count may be costly. The native run starts
  from the archived linear state. SBP searches start from a combination of
  a smooth wave and each grid's own cutoff wave. This seed is on the
  central chain. The stored `nyquist` and `electron_charge_nyquist`
  are odd–even power fractions of the potential and the electron
  gyrocenter charge density, respectively.
- **replay** starts each damping strength from the same residual-checked native vector.
  The two entries of `ratios` are the distribution's energy norm and the
  potential norm relative to their initial values. Square the first entry
  for the free-energy ratio. The odd–even share is a fraction of the
  remaining potential power. It can rise while the potential decays.
- **branch** follows the dominant smooth instability on the central chain
  by normalized time evolution and records its RHS residual. Use the
  eigenvalue convention `gamma + i imag`. The distribution and field
  overlaps ignore a global complex phase.
- **compare** starts with a prescribed nonadiabatic response and solves
  for the corresponding distribution using the SBP field inverse. The
  packet has seven cycles per turn at binormal index 1, the smooth probe
  has one at index 13, and the zonal probe has one at radial indices ±1.
  The first two use a cosine-to-the-fourth envelope. The transfer fits a
  trigonometric basis over three adjacent blocks with the source SBP
  weights and evaluates the middle block. An open end is reflected only for
  transfer. Evolution uses the original characteristic boundary condition.
  The coarse Nyquist component uses the cell-centred sine convention.
  `--restricted-start` uses the finest restricted state for the coarse
  evolution. Check transfer sensitivity in `initial`, `start_difference`
  and `phi_projection_discrepancy`. The latter compares projected potential
  with the potential recomputed from projected distribution.
- **nonlinear** continues each checkpoint on the fine grids from a common
  interpolant. Every window restarts the 18-point calculation from each
  restricted fine state. With `--smooth-start`, each perpendicular and
  velocity component of the checkpoint distribution is projected onto
  cos⁴(πs) by least squares at 18 points. The resulting amplitudes are
  evaluated with that continuous envelope on each grid. This removes
  the initial odd–even distribution while retaining a finite-amplitude
  spectrum. Error vectors contain relative distribution,
  potential, ion heat flux and electron heat flux errors in that order.
  The first two observables use the coupled energy norm and SBP-weighted
  potential norm. All tested heat fluxes have nonzero denominators.
  `block_energy` partitions the weighted kinetic and polarization squares
  by the within-block Fourier index for zonal and nonzonal modes. The sum
  must equal the direct quadratic energy. Open-chain indices describe
  within-block structure only. `face`, `collisions` and `unit_filter`
  are signed powers. The last is per unit coefficient. `phi_by_sector`
  and `fine_phi_by_sector` give zonal and nonzonal potential errors,
  respectively ordered by zero and finite binormal wavenumber. These
  diagnostics supplement the combined potential acceptance test.

For each projected state, `gram` contains the squared norm of the unit damping
tendency, its real inner product with the missing coarse tendency, and the
squared norm of that discrepancy. The fit minimizes the instantaneous
residual over nonnegative coefficients. A residual ratio near one means
the filter explains little. The pooled fit weights each nonzero discrepancy
by its inverse squared norm. The evolved-response test adds fine-grid
disagreement and timestep-halving errors to the measured coarse error before
checking the pilot tolerances of 5%, 10%, 5% and 5%. An unresolved reference
cannot select a coefficient. A passing short window only tests that transient.
Conclusions about late banding and stationary heat flux require much longer
runs from independently developed SBP turbulence.

## Nonlinear transfer across parallel scales

With the environment above, run each grid on an assigned GPU. The pilot uses
case 749, SBP 4–2 and zero parallel damping. Each window is 0.001 time units.
The second command halves the timestep over the first two windows.

```bash
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_ALLOCATOR=platform
for n in 36 72; do
    python -m verification.sbp_transfer "$OUT/749-$n-split.json" 749 "$n" --substeps 4 --windows 4
    python -m verification.sbp_transfer "$OUT/749-$n.json" 749 "$n" --substeps 8 --windows 2
done
```

At each snapshot the code evaluates the production electrostatic bracket N
and differentiates each quadratic band energy along N, including the response
of the potential. The fine-grid net work is independently evaluated as
Re[(Gu)* N]. Both spectra sum to that work. Positive high-band work means
a gain there. Interpret it as redistribution only after checking that net work
is negligible. Rates use the solver's energy and time units.

* `energy` and `transfer` have zonal and nonzonal rows in FFT order. Sum
  both rows over abs(round(n * fftfreq(n))) > K for the work above K cycles
  per block. The FFT acts on quadrature-weighted energy coordinates.
* `cosine_energy` and `cosine_transfer` have kinetic species rows followed by
  field energy. Sum columns j > 2K. QR orthogonalizes the cell-centred cosine
  basis in the SBP norm, preserving the span through each cutoff. The cosine
  expansion allows unequal endpoint values. Neither partition diagonalizes
  the linked streaming operator. K = 9 excludes the coarse Nyquist itself.
* On the restricted state y = Ru the `coarse` entries ending in `_defect`
  are Re[(Gy)* (R A_f(u) - A_h(y))] for each indicated tendency A. The orbit
  includes the open-face SAT. Subtract the nonlinear, orbit and collision
  contributions from the total to obtain other linear terms. The separate
  `face`, `collisions` and `unit_filter` entries are coarse work rates.
  The restriction is a three-block least-squares fit with open-end reflection.
  Its work defect includes projection effects and need not equal a sharp
  spectral flux. A negative defect divided by negative unit filter work
  matches one scalar budget at that instant only.

For the collisional snapshot, use the same environment and run
`python -m verification.sbp_transfer "$OUT/rv2-$n-split.json" rv2 "$n" --windows 0`
for each grid. The pilot's half-step outputs predate the cosine and separate
orbit diagnostics. Rerunning the current script also includes those arrays.
