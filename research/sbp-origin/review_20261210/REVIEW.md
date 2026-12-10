# Review of `research/sbp-origin` at d5da146

Date: 2026-12-10. Reviewed: the branch `research/sbp-origin` at commit d5da146, that is `research/sbp-origin/` (derivations, prototypes, validation), `docs/numerics/sbp-origin.md`, and the code it describes (`gyaradax/operators/sbp_parallel.py`, `gyaradax/operators/sbp_origin.py`, `gyaradax/solver/filtered_probe.py`, `gyaradax/solver/cfl.py`, `research/sbp-origin/prototypes/landau.py`).

Two statements were checked. First: "At kx = ky = 0 the original SBP closure froze the entire distribution, so even a perturbed plasma could not relax through collisions. Simply unfreezing it would let parallel motion violate local charge neutrality in a varying magnetic field, so the fix changes how particles move along the field and constrains the electric response to preserve neutrality." Second: "The SBP closure should fix our instabilities, or at least some, for example issue 201. The current CFL is still a hack."

Each item below gives the claim, the check and a verdict (holds, fails, unclear). Paths are relative to the repository root. Scripts and outputs named `scripts/...` and `out/...` are in this folder. All numerical checks ran in FP64 on CPU.

**Grids.** Every check in this review uses a small test grid unless it says otherwise. The only production grid used is the spatial grid of `configs/kinetic/nonlinear/benchmark.yaml` (ns 18, nkx 192, nky 32) in the face-energy check, and there with a test velocity grid of 8 x 4. No number below is a production result.

## Verdicts

| Item | Subject | Verdict |
|---|---|---|
| 1 | SBP operators, norms, interface and open-face SAT | holds |
| 1 | Accuracy of the SBP orbit at ns 16 to 24, `sbp_4_1` | problem found (section 1.5) |
| 2 | Why the origin was frozen | holds |
| 2 | Constrained origin: neutrality, continuity, energy identity | holds |
| 2 | Constrained origin: conservation of momentum and energy moments | holds with gaps (section 2.4) |
| 2 | No change away from kx = ky = 0 | holds, bitwise; and no change in a standard run at all (section 2.6) |
| 3 | Origin analysis and charge-continuity audit | algebra holds; audit numbers not reproducible from the branch |
| 4 | Filtered Gaussian probe as an RK4 bound | holds as a probabilistic modal bound; it is not a stability bound (section 4) |
| 4 | Probe-free rectangle bound | holds, and is stronger than the note says |
| 5 | Gyrotropic Landau prototype: conservation, H-theorem | holds at prototype level |
| 6 | Validation supports the claims | partly; several gaps (section 6) |
| - | "SBP fixes issue 201" | unclear: nothing in the branch tests it |

## 1. SBP operators and SAT

### 1.1 Norms and the SBP property

Claim: `sbp_4_1` and `sbp_4_2` are diagonal-norm, cell-centred SBP first-derivative operators (`gyaradax/operators/sbp_parallel.py:21-47`), with $Q+Q^T=t_Rt_R^T-t_Lt_L^T$ and one-sided traces $(3,-1)/2$ and $(15,-10,3)/8$ (`docs/numerics/index.md:116-117`).

Check: `scripts/s1_sbp_operators.py`, exact rational arithmetic, output `out/s1_sbp_operators.txt`. The code tables equal the rational reconstruction to 4e-16. $Q+Q^T-(t_Rt_R^T-t_Lt_L^T)$ is exactly zero for both closures. The norm weights are positive (smallest 23/24 and 95/128). `sbp_4_1`: boundary derivative, trace and quadrature exact to degree 1. `sbp_4_2`: boundary derivative and trace exact to degree 2, quadrature to degree 3. Interior stencil exact to degree 4 in both.

Verdict: holds.

### 1.2 Interface SAT and the periodic chain

Claim: the central interface penalty couples blocks with $t_Rt_L^T/2$ and its negative adjoint, so the assembled $Q$ of a chain is skew except at physical ends (`gyaradax/operators/sbp_parallel.py:75-92`, `research/sbp-origin/derivations/sbp-timestep.md:17`). The periodic chain has $\ker S=\{1\}$ for odd ns and a two-dimensional kernel for even ns (`docs/numerics/sbp-origin.md:100`).

Check: `scripts/s1_sbp_operators.py`. The self-linked chain is skew to roundoff with zero row sums. The kernel dimension is 1 for ns 5, 9, 17, 33 and 2 for ns 8, 16, 32, for both closures.

Verdict: holds. The odd-ns requirement for the kinetic electrostatic origin (`gyaradax/core/params.py:232-234`) follows from this.

### 1.3 Open-face penalty

Claim: at an open face the incoming characteristic penalty $\Sigma=E^{-1/2}(E^{1/2}nVE^{1/2})_+E^{-1/2}$ gives a net face rate $x_f^*(nV/2-\Sigma)x_f\le0$ (`gyaradax/operators/sbp_parallel.py:132-142`, `docs/numerics/index.md:84-100`).

Check: algebra. With $A=E^{1/2}nVE^{1/2}$ Hermitian, $nV/2-\Sigma=E^{-1/2}(A/2-A_+)E^{-1/2}=-E^{-1/2}|A|E^{-1/2}/2$, negative semidefinite for every positive-definite $E$. `scripts/s2_face_energy.py` confirms the identity with random data to 6e-14 (`out/s2_face_energy_8x4.txt`). The face metric only decides which combinations count as incoming, so an inaccurate $E$ costs accuracy, not stability, as long as it stays positive definite.

Verdict: holds.

### 1.4 Positivity of the face energy at high shear

Claim: with analytic geometry at the faces (`gyaradax/operators/sbp_parallel.py:240-276`) the face energy is positive definite; sampled geometry uses a log reconstruction (`:203-237`).

Check: `scripts/s2_face_energy.py` on the spatial grid of `configs/kinetic/nonlinear/benchmark.yaml` (ns 18, nkx 192, nky 32, shat 3.82) with a TEST velocity grid of 8 x 4. All 10512 open faces are positive definite for both closures, for analytic and sampled faces, for electrostatic, $A_\parallel$ at beta 0.005, $A_\parallel+B_\parallel$ at beta 0.005 and at beta 0.05. Smallest face eigenvalue: 1.0, 0.0164, 0.0164, 0.00166. No indefinite face.

Verdict: holds on this grid. Two remarks. The check was not repeated on the 32 x 12 velocity grid. The electromagnetic cell energy is weakly definite: smallest cell eigenvalue 1.5e-4 at beta 0.005 and 1.5e-5 at beta 0.05 relative to the electrostatic value 1, so the energy norm has condition number 1e4 to 1e5 there and an energy bound controls some directions only weakly.

### 1.5 Energy stability and accuracy of the full stage

Check of energy stability: `scripts/t1_stage_energy.py` builds the dense linear stage of one ky block on a TEST grid (kinetic electrons, mass ratio 0.01, circular q 1.4, eps 0.18, ns 8, nkx 5, nky 2, velocity 8 x 3, no drive) and the energy matrix $E=PH$ from the field maps. Table: `out/t1_stage_energy.txt`. For both SBP closures, shat 0.8 and 3.8, zonal and non-zonal blocks, electrostatic and electromagnetic, with and without `disp_par`: $E$ is Hermitian to 1e-20 and positive definite, the largest eigenvalue of $EL+(EL)^*$ is zero to 6e-16 of its scale, and no eigenvalue of $L$ has a positive real part. The native closure on the same grid and with the same undriven setup has eigenvalues with positive real part on the non-zonal block when `disp_par` is 0 (largest real part 3.5e-3 of the spectral radius at shat 0.8, 0.6e-3 electrostatic and 1.2e-3 with $A_\parallel$ at shat 3.8), and none with `disp_par` 1. The native zonal block also contains the kinetic origin, whose regularised field gives growing eigenvalues of its own (section 2.2).

Verdict: the SBP stage is energy stable in the undriven case, as claimed. This is the property that can remove grid-scale parallel instabilities of the native centred scheme.

Check of accuracy: `scripts/t3_orbit_consistency.py` compares the field-free orbit at k = 0 with the analytic streaming and mirror terms for smooth states, for the native terms I + IV, the production SBP orbit (`sbp_parallel_rhs`) and the origin orbit (`out/t3_orbit_consistency.txt`, circular q 1.4, shat 0.8, eps 0.19, TEST grids). Relative error on a smooth state away from the velocity edge, ns 16, 32, 64, 128 at 32 x 12 velocity points:

| Operator | ns 16 | ns 32 | ns 64 | ns 128 | observed order |
|---|---:|---:|---:|---:|---:|
| native I + IV | 4.8e-3 | 3.7e-4 | 1.2e-4 | 1.1e-4 | 4 (then velocity limited) |
| `sbp_4_1` production orbit | 6.0e-2 | 2.1e-2 | 7.4e-3 | 2.6e-3 | 1.5 |
| `sbp_4_2` production orbit | 2.0e-2 | 3.9e-3 | 6.2e-4 | 1.2e-4 | 2.5 |

The Maxwellian is not stationary for the production SBP orbit: relative residual 9.3e-3 (`sbp_4_1`) and 3.8e-3 (`sbp_4_2`) at ns 16, against 5.9e-4 for native. This is the defect that the audit in `research/sbp-origin/derivations/origin-audit.md` measures at the origin. It is present at every k, because every mode other than the origin keeps this orbit.

The reason is structural. Each parallel period is one SBP block, and every twist-and-shift join and the periodic self-link use the boundary closure with an interface penalty. A chain therefore has first-order (`sbp_4_1`) or second-order (`sbp_4_2`) closure rows twice per period, not only at its two physical ends. The native scheme uses the interior fourth-order stencil across joins.

Consequence, measured: `scripts/t6_zonal_kx.py` runs the Rosenbluth-Hinton setup at kx = 0.05, ky = 0 (kinetic ions, adiabatic electrons, circular q 1.4, shat 0.8, eps 0.19, collisionless, all dissipation off, 32 x 12 velocity, TEST case). The origin is not involved. Mean of the normalised zonal potential over 8 GAM periods ending at t = 120 (`out/t6_zonal_kx.jsonl`); the Rosenbluth-Hinton value is 0.122:

| ns | native | `sbp_4_1` | `sbp_4_2` |
|---:|---:|---:|---:|
| 16 | 0.093 | 0.006 | 0.089 |
| 18 | 0.092 | 0.020 | 0.089 |
| 24 | 0.109 | 0.070 | 0.103 |
| 32 | 0.118 | 0.095 | 0.113 |
| 64 | 0.121 | 0.117 | 0.121 |

At ns 18 run to t = 480 (`out/t6_zonal_kx_long.jsonl`) the `sbp_4_1` mean does not settle. It falls from 0.088 through zero to -0.060 at t = 280 and returns to 0.049 at t = 480. Native and `sbp_4_2` stay between 0.060 and 0.100 over the same time. So with `sbp_4_1` at ns 16 to 24 the zonal residual is replaced by a slow oscillation through zero. The stage is still energy stable; this is an accuracy failure, not an instability. It is not a loss of total charge: the charge rate of the production orbit summed over the flux surface is 3e-5 per unit time for a random state at ns 16 (`scripts/t6b_fsa_charge.py`, `out/t6b_fsa_charge.jsonl`). It is the error of the orbit on functions of the invariants, which the residual consists of: 2.2e-2 for `sbp_4_1` and 9.8e-3 for `sbp_4_2` at ns 16 against 1.9e-3 for native (`out/t3_orbit_consistency.txt`, state `energy`).

Verdict: problem. The branch contains no zonal-residual test for the SBP closures (`tests/unit/test_sbp_parallel.py` has none, the Rosenbluth-Hinton unit test uses the native closure). ns 18 is the parallel resolution of the kinetic benchmark config. A wrong zonal residual changes nonlinear saturation, so a nonlinear comparison of `sbp_4_1` against master at ns 16 to 24 would mix this error with any stabilising effect. `sbp_4_2` holds the residual as well as native on this case, at the cost in section 1.6. A fix worth testing: keep the closure rows only at physical open ends and carry the interior stencil across joins and the self-link. The scaled form $A\,S\,A$ stays skew for any skew $S$, so energy stability does not depend on the block closure.

### 1.6 Stiffness

`scripts/s1_sbp_operators.py`: the spectral radius of the periodic $H^{-1}Q$ is 1.756 for `sbp_4_1` and 3.481 for `sbp_4_2`; the interior central stencil alone has 1.372. On the TEST blocks of `scripts/t1_stage_energy.py` the stage spectral radius of `sbp_4_2` is 1.43 times that of `sbp_4_1` at shat 0.8 and 1.02 times at shat 3.8, and `scripts/t2b_freeze.py` gives RK4 caps 0.0648 and 0.0500. The committed ion-acoustic runs use dt 0.0025 and 0.00125. So `sbp_4_2` costs up to a factor 2 in the linear time step where parallel streaming sets it.

## 2. The frozen origin and the constrained origin

### 2.1 Why the origin was frozen

Claim: with `sbp_origin: frozen` the whole distribution at kx = ky = 0 has zero linear rate, collisions included.

Check: the SBP path selects the stage output with `total = jnp.where(pre["sbp"]["active"], total, origin)` (`gyaradax/backends/_jax.py:638-642`), where `active` excludes kx = 0 and |ky| < 1e-10 (`gyaradax/operators/sbp_parallel.py:346`) and `origin` is 0 unless the constrained origin is selected. This is an output mask on the sum of all linear terms. `scripts/t2b_freeze.py` (TEST grid: ions and electrons, mass ratio 0.04, ns 9, 3 x 2 modes, 16 x 6 velocity, all collision terms on): the frozen stage output on the origin plane is exactly 0.0 for a random state; the native stage gives 2.4 and the constrained origin 2.1 in the same units.

Verdict: holds.

### 2.2 Why unfreezing alone is not enough

Claim: the production SBP orbit streams a variable scaled by $A=\sqrt{Ma}\propto F_M^{-1/2}$ (`gyaradax/operators/sbp_parallel.py:370`), so the coupling between cells $i$ and $j$ carries $\exp(\mu(B_j-B_i))$ and the orbit does not conserve charge cell by cell in a varying field (`docs/numerics/sbp-origin.md:25`, `research/sbp-origin/derivations/origin-audit.md`). At the origin the polarisation vanishes, so with kinetic electrons quasineutrality is a constraint and a continuity defect cannot be absorbed by the potential (`docs/numerics/sbp-origin.md:23`).

Check: the amplitude ratio follows from $F_M\propto\exp(-v_\parallel^2-2\mu B)$. The non-stationary Maxwellian and its convergence are measured in section 1.5. The committed `research/sbp-origin/prototypes/real-orbit.jsonl` reports a continuity defect of about 0.04 and Maxwellian residuals 0.056 and 0.029 on the benchmark geometry. The native closure on the isolated kinetic origin has growing eigenmodes because of the regularised field: `scripts/t2b_freeze.py` finds 12 eigenvalues with positive real part, the largest 1.58 at spectral radius 20.8 (TEST grid, ns 9, 12 x 4 velocity), 1.38 with collisions. This agrees with note 2 of `research/sbp-origin/README.md:48`.

Verdict: holds.

### 2.3 The constrained origin: exact identities

Claim (`docs/numerics/sbp-origin.md:27-125`, `gyaradax/operators/sbp_origin.py`): the origin evolves $x=f/F_M$ with the mixed-flux orbit $K^{ij}=-S_{ij}[\mathrm{diag}((a_i+a_j)/2)+\tfrac12(C_i-C_j)]$ on an energy-surface velocity box. The orbit is skew in the mass metric, keeps the Maxwellian stationary, and satisfies continuity per species and cell. The field is a multiplier: with adiabatic electrons $\phi=(T_e/n_e)(\rho-\langle\rho\rangle)$; with kinetic electrons the cell charge and the current divergence are constrained and $\phi$ solves $(S^T\sigma S)\phi=S^TRx$; with $A_\parallel$ the current is zero per cell with a local multiplier; $B_\parallel$ follows from perpendicular pressure balance.

Check: `scripts/t2_origin_dense.py` builds the dense generator from the production function `origin_rate`, not from the prototypes, on TEST grids (circular q 1.4, shat 0.8, eps 0.19, ns 9 and 10, 16 x 6 velocity, mass ratio 0.04), both closures, 36 cases (`out/t2_origin_dense.txt`). On the constraint set, for adiabatic, kinetic electrostatic, $A_\parallel$ and $A_\parallel+B_\parallel$ (beta 0.01 and 0.5) and $T_e/T_i$ 1.72: the constraint set is invariant, continuity holds per species and cell, total density is constant and the projection is idempotent, all to 1e-15. The collisionless energy form is skew to 1e-15 and the largest real part of the spectrum is 1e-14 of the spectral radius. The committed prototype results (`research/sbp-origin/prototypes/prod.json`) agree with the table in `docs/numerics/sbp-origin.md:175-182`.

Continuum limit: expanding $K^{ij}$ for smooth $h$ gives $JF_M\partial_th=v_R(-v_\parallel F_M\partial_sh+\mu\,\partial_sB\,F_M\partial_{v_\parallel}h)$, which is streaming plus mirror (terms I and IV) on $h=f/F_M+Z\phi/T$. The mirror coefficient comes from the difference of the velocity primitive between cells, a midpoint rule, so it is second order in $\Delta v_\parallel$. `scripts/t3_orbit_consistency.py` confirms it: the Maxwellian residual of the origin orbit is 4e-5 at ns 16 and 1e-9 to 3e-10 from ns 32 on, and a function of the invariants alone has interior error 2.2e-3, 2.1e-4, 8.0e-5 at ns 16, 32, 64 (`sbp_4_1`), falling to 1.3e-6 at 128 x 48 velocity points.

Verdict: holds. The fix is consistent: neutrality is exact in a varying field, and the interior reduces to the standard streaming and mirror terms. The origin orbit inherits the closure order of section 1.5 in $s$ (smooth-state error 6.4e-2 at ns 16 for `sbp_4_1`, 1.6e-2 for `sbp_4_2`).

### 2.4 Conservation

Check: `scripts/t2_origin_dense.py`, same grids. Relative rates on the constraint set.

| Quantity | Result | Verdict |
|---|---|---|
| Density per species and cell (continuity), collisionless and with collisions | 1e-15 | holds |
| Cell charge with `disp_par`, `disp_vp` | 1e-16 | holds |
| Density per species with `disp_par` = `disp_vp` = 1, kinetic electrons | continuity broken (0.43 to 0.67), total particle number of each species changes at 6.6e-4 to 1.1e-3 | gap: the parallel damping is projected off the charge mode only |
| Quadratic free energy, collisionless | skew to 1e-15 | holds |
| Free-energy rate with damping and equal-temperature collisions | nonpositive (largest eigenvalue 1e-17 of scale) | holds |
| Total parallel momentum, uniform B | 1e-10 | holds |
| Total parallel momentum, varying B | changes (mirror force) | expected |
| Kinetic-energy moment $\sum(v_\parallel^2+2\mu B)f$, uniform B | 1e-12 | holds |
| Kinetic-energy moment, varying B | 3e-4 to 1e-3 | holds only to truncation error |
| Common temperature perturbation $h=E-\langle E\rangle$ stationary, varying B | rate 6e-3 to 4e-2 on the test grid, converging (section 2.3) | truncation error |
| Momentum and energy with interspecies collisions, uniform B | lost at 1.5e-2 and 8.8e-3 of scale | gap: no field-particle term, as stated in `research/sbp-origin/README.md:49` |
| Free-energy rate at $T_e/T_i$ 1.72 with collisions | positive eigenvalue, 2.1e-4 of the largest; no growing eigenmode on the test grid (largest real part 1e-13) | not sign definite, as `docs/numerics/sbp-origin.md:155` states |

So the exact statements are neutrality, continuity and the quadratic free energy. The linear energy moment and equilibria that are functions of the invariants are approximate, which matters if the origin is ever used for neoclassical or profile quantities.

### 2.5 Smaller points

- The projection after each RK4 step is applied for kinetic electrons only (`gyaradax/solver/rk4.py:490-491`). For adiabatic electrons the projection is orthogonal in the mass metric, not in the energy metric $MH$; the difference is 6.5e-5 relative on the test grid.
- The kinetic electrostatic origin needs odd ns (`gyaradax/core/params.py:232-234`). This changes the parallel grid of every mode, not only of the origin.
- The potential reported by the stage on the origin plane is the regularised one of the field solve, not the multiplier that the origin evolves with.
- The energy box removes or cuts velocity nodes near $|v_\parallel|=V$. With vmax 3 the error of the origin orbit on a function of the energy over the whole box is 4e-3 to 1.2e-2. It is set by the velocity resolution at the cut edge and does not fall with ns. With vmax 4 it is 3e-4 to 4e-4. The native terms have an edge error of similar or larger size, 1.1e-2 to 3.8e-2 at vmax 3 (`out/t3_orbit_consistency.txt`).

### 2.6 Effect away from the origin, and in standard runs

Claim: "The origin is decoupled from every other mode [...] The design therefore changes the origin's own distribution, moments and fields, and nothing else" (`docs/numerics/sbp-origin.md:5`).

Check: `scripts/t2b_freeze.py`. For the same random state, the stage output of `sbp_origin: frozen` and `constrained` is bitwise identical on every mode other than the origin, for both closures, and the RK4 cap of the grid is the same number (0.0648 and 0.0500).

Verdict: holds.

This has a consequence for the second statement under review. The initial condition zeroes the ky = 0 column whenever nky > 1 (`gyaradax/solver/rk4.py:323-329`), the nonlinear term zeroes the origin (`gyaradax/backends/_jax.py:312`), and the origin generator is linear. So in a standard linear or nonlinear run the origin starts at zero and stays at zero with the frozen origin, with the constrained origin, and with the native closure. The constrained origin only acts when the origin is seeded, as in the validation scripts. It cannot change any instability or any flux of a standard run, and it cannot be what fixes issue 201. What can change stability is the SBP closure of the k != 0 modes (section 1.5), which the origin work does not touch.

## 3. Origin analysis and audit

Claim (`research/sbp-origin/derivations/origin-analysis.md`, `origin-audit.md`): the frozen origin is an output mask; the regularised fields at the origin are not the physical ones; the production orbit has a charge-continuity defect in a varying field with off-diagonal entries set by the amplitude ratio; collisions at the origin are masked out.

Check: the mask, the amplitude and the field branches were compared with the code (`gyaradax/backends/_jax.py:638-642`, `gyaradax/operators/sbp_parallel.py:346,370`, `gyaradax/operators/poisson.py:113-116`). The collision witness of `origin-audit.md:11` (unmasked rate nonzero, public stage exactly zero) is the behaviour measured in section 2.1. The continuity defect and its convergence agree in size with section 1.5.

Verdict: the algebra holds. The numbers cannot be reproduced from the branch: `origin-audit.md:83-89` cites `investigations/sbp-origin/audit.py`, `circular-8.npz` and `orbit-refinement.png`, which are not in the branch, and `origin-analysis.md:5,76,108,110` links to an absolute path on the cluster outside the repository. These links should be removed or replaced by files in the branch.

## 4. RK4 time step

### 4.1 Scalar facts

Check: `scripts/s4_rk4_probe.py`, output `out/s4_rk4_probe.txt`. $|R(iy)|^2=1+y^6(y^2-8)/576$ to 5e-14. The first exit radius of the stability region over left-half-plane rays lies in [2.616, 2.9605]; no sampled ray re-enters. `safe_scale` agrees with a brute-force evaluation and is rounded inward.

Verdict: holds.

### 4.2 The Gaussian power bound

Claim (`research/sbp-origin/derivations/filtered-probe.md:27-43`, `gyaradax/solver/filtered_probe.py:107-152`): for a standard complex Gaussian $w$, $U=(\|P^mw\|_2/\epsilon)^{1/m}\ge\rho(P)$ except with probability $\delta$; with $P=p(\tau L)$, $p(z)=zR(z)$, every eigenvalue of $\tau L$ lies in $\{|zR(z)|\le U\}$, and the safe scale $s(U)$ of that set gives a step at which every damped or neutral eigenvalue is inside the RK4 region.

Check: the bound uses a unit left eigenvector $u$, $\|P^mw\|_2\ge|u^*P^mw|=\rho^m|u^*w|$, with $|u^*w|^2$ exponential of mean one. It needs no normality. The code's $\epsilon=\sqrt{-\log(1-\delta/2)}$ gives each of its two probes half of the failure probability. Matrix tests in `scripts/s4_rk4_probe.py` (n = 200): the returned cap is 0.955 to 0.973 of the true first modal crossing for skew and skew plus damping, and the seed spread is below 0.4 percent.

Verdict: holds, as a probabilistic bound on eigenvalues.

### 4.3 Where it is a hack

1. **It is a modal criterion.** The note says so itself (`filtered-probe.md:11`: "There is no asserted power bound"). For a non-normal operator, eigenvalues inside the RK4 region do not bound $\|R(hL)^n\|$. `scripts/s4_rk4_probe.py`: for a Jordan-like matrix (eigenvalue -1, coupling 1e3) the returned cap gives $\|R(hL)\|=208$ and a largest power norm of 1e255; for first-order upwind advection the cap is above the von Neumann limit (1.417/n against 1.393/n) with power norms up to 149. The native stage is not normal in any known norm, so for native the cap is a heuristic. For the SBP stage it works because the stage is close to normal in the energy norm: on the TEST blocks of section 1.5 the RK4 energy norm at the cap is 1.00 to 1.04 and the powers stay at 1.00.
2. **The implementation is not the derivation.** `filtered-probe.md` describes a pilot, a bracket $a\le H_*\le b$, a 10 percent margin theorem and block completion (lines 25, 61-71) with m = 128. The code has no pilot, no upper bound and no completion; it uses m = 256, one probe for the radius and one for the filter, sets $\tau=\sqrt8/\text{radius}$, and returns `max(2.6155/radius, tau*s(U))` (`gyaradax/solver/filtered_probe.py:129-152`). The stated margin does not apply to it. What the code guarantees is only the lower-bound half, on the success event.
3. **Fixed inflation.** $\epsilon^{-1/m}$ at $\delta$ = 1e-16 and m = 256 is 1.076, applied to both the radius and the filter level. The gain of the filter over the plain half-disk bound is at most 8 to 10 percent in all tests here (cap over true crossing 0.93 to 0.97 with the filter, 0.88 to 0.93 without).
4. **Scalar enclosure by sampling.** `safe_scale` minimises over a 16385-ray grid with a bounded local search and an inward shift of 2e-6 (`filtered_probe.py:76-104`). It is not a validated enclosure; `filtered-probe.md:115` notes that unvalidated roots can invalidate the theorem. In practice it agreed with brute force.
5. **Fixed seed.** `jax.random.key(0)` folded with the ky index (`gyaradax/solver/cfl.py:117`). The probability statement holds for an operator chosen independently of the probe, which is the case here, so this is a minor point. All runs share the same draw.
6. **Cost.** 256 + 5 x 256 = 1536 stage applications per ky block at precompute, about 384 RK4 steps. Small for a nonlinear run, not for short linear solves or scans.

### 4.4 The probe-free rectangle bound

Claim (`research/sbp-origin/derivations/sbp-timestep.md:62-70`): in energy coordinates the undriven electrostatic stage is $L=J+K-D_f-D_\delta$ with skew $J,K$ and positive semidefinite $D$; then $-d\le\mathrm{Re}\,\lambda\le0$, $|\mathrm{Im}\,\lambda|\le\omega$, and the largest $h$ with $|R|\le1$ on the scaled rectangle is "a sufficient modal CFL bound".

Check: the two inequalities are bounds on the Hermitian and skew-Hermitian parts of $L$ in the energy norm. They therefore enclose the numerical range $W(L)$, not only the spectrum. By the Crouzeix-Palencia theorem, $\|q(L)\|_E\le(1+\sqrt2)\max_{W(L)}|q|$ for any polynomial $q$, so $|R(hz)|\le1$ on the rectangle gives $\|R(hL)^n\|_E\le1+\sqrt2$ for all $n$. This is a deterministic power bound in the free-energy norm, which the probe cannot give. The note undersells it by calling it modal. `scripts/show_t1.py` evaluates the rectangle from the exact norms of the two parts on the TEST blocks: the rectangle step is 0.72 to 1.00 of the true first modal crossing (probe: 0.93 to 0.97).

Verdict: holds. The numerical example in `sbp-timestep.md:74` uses ns 16 and an 8 x 4 velocity grid, which is a test grid and should be labelled as one. It covers the undriven electrostatic case only.

### 4.5 A principled replacement

For the SBP closures the energy norm exists, so the cap can be a norm bound, not a spectral one.

- Compute $\omega=\|(L-L^\dagger)/2\|_E$ and $d=\|(L+L^\dagger)/2\|_E$ with $L^\dagger=E^{-1}L^*E$, by Lanczos or power iteration. Both parts are normal in the energy norm (skew-Hermitian and Hermitian). $L^*$ is the transpose of the linear stage, available from JAX, and $E$ is the mass times the field map. For a normal operator the power estimate converges to the norm without the non-normal caveats, and the Gaussian bound of section 4.2 can still be used to make it one-sided.
- Take the largest $h$ with $|R(hz)|\le1$ on the rectangle $[-d,\mu]\times[-\omega,\omega]$, where $\mu\ge0$ is the largest eigenvalue of the Hermitian part. $\mu$ is zero without drive. With drive it is a rigorous bound on the growth rate of any solution in the energy norm, and the cap can be taken from the damped part of the rectangle as the present code does for eigenvalues.
- A cheaper variant is $h=2.6155/\|L\|_E$: with a dissipative $L$ the numerical range of $hL$ then lies in the left half-disk inside the RK4 region. On the TEST blocks $\|L\|_E$ is 1.00 to 1.07 times the spectral radius, so this step is 0.83 to 0.92 of the true modal crossing, against 0.88 to 0.92 for the present half-disk cap and 0.93 to 0.97 with the filter, and it comes with the power bound.
- Classical RK4 is not contractive in one step for a general dissipative operator, but it is over two steps under a bound on $h\|L\|_E$ (Sun and Shu, SIAM J. Numer. Anal. 2019; quoted from memory, to be checked). So a norm-based cap also gives energy decay over pairs of steps. The relaxed RK4 of `research/sbp-origin/derivations/linear-timestep.md:51` would give it in every step.

For the native closure no energy norm is known and the stage is not dissipative in the undriven case (section 1.5), so only a modal estimate is available there.

## 5. Gyrotropic Landau prototype

Claim (`research/sbp-origin/derivations/landau.md`, `research/sbp-origin/prototypes/landau.py`): the weak form $g^TKh=\tfrac12\sum_{ab}\Gamma_{ab}\iint F_aF_b'\,d_{ab}(g)^TU(w)\,d_{ab}(h)$ with $d_{ab}=\nabla h_a/m_a-\nabla'h_b/m_b$ conserves each species density, total momentum and total energy exactly on the grid, and $K$ is symmetric positive semidefinite, which is the H-theorem at equal temperatures.

Check: `scripts/t5_landau.py`, output `out/t5_landau.json`. The assembled $K$ equals a direct double sum over corner pairs with explicit three-dimensional vectors to 6e-16 (cut domain, unequal masses). $K$ is symmetric to 1e-17 and positive semidefinite (smallest eigenvalue -4e-16 of the largest), with exactly four null modes; the fifth eigenvalue is 1.8e-3 and 1.7e-5 of the largest at mass ratio 0.01 and 0.000272. $K$ annihilates each species density, total momentum and total energy to 1e-16, and not the momentum or energy of one species alone. The free energy decreases monotonically under the exact propagator and under RK4, and the invariants drift by at most 2.4e-15 over 400 RK4 steps. The analytic drag, energy exchange and isotropisation rates used as theory were confirmed by Monte Carlo integration (ratios 1.0003, 0.9992, 0.9998, standard error 0.001). The 32 x 12 row of the table in `landau.md` is reproduced exactly.

Verdict: holds at prototype level. Limits:

- Equal temperatures only, as `landau.md:3` states. The symmetric form and the H-theorem shown here are for a common background temperature. The kinetic benchmark has $T_e/T_i$ 1.72.
- One spatial cell, dense storage quadratic in the number of velocity nodes (134 MB at 64 x 32), not connected to the origin constraint or the solver.
- The velocity box in the notes is 6 standard deviations, which is 4.24 $v_{th}$. The production box is 3 $v_{th}$, 4.24 standard deviations. On the production box at 32 x 12: drag 0.974, energy exchange 0.956, isotropisation 0.981, conductivity 1.948, thermal force 0.651, spectral radius 134.7 against 49.7 (`out/t5_landau.json`). The stiffness is 2.7 times that of the notes.
- The transport reference "about 1.96 and 0.71" is Braginskii's truncated value. The Spitzer-Härm values are about 1.975 and 0.703 (quoted from memory, to be checked). The refinement series 1.9336, 1.9545, 1.9631 and 0.6301, 0.6797, 0.6894 is still moving and has already passed 1.96, so the comparison is ambiguous at the 1 percent level.
- The thermal force is 11 percent low at 32 x 12.

## 6. Validation in `research/sbp-origin/validation`

| Result claimed in `research/sbp-origin/README.md:36-43` | What the files show | Verdict |
|---|---|---|
| Ion acoustic wave, adiabatic electrons: frequency within 0.19 percent, damping within 1.5 percent | Supported by the committed jsonl. Native has the same errors. | holds; the geometry is near uniform, so the mirror term and the energy box are not tested |
| Ion acoustic wave, kinetic electrons, mass ratio 0.1 and 0.04: 0.51 and 1.6 percent | Supported. | holds |
| Same at mass ratio 0.000272 | Damping error 20 percent with less than 1.5 wave periods in the fit. | weak; note 1 of the README says why |
| Same with $A_\parallel$ | The numbers are identical to the electrostatic ones to all printed digits. | cannot distinguish: the current is zero by symmetry in this case |
| Same with $B_\parallel$ at beta 0.01, within 2.0 percent | The theory used has beta 0; the shift is 0.4 to 0.6 percent, inside the tolerance. | does not validate $B_\parallel$ |
| "Native closure unstable at the kinetic origin" | Confirmed here (section 2.2). | holds; it also means there is no independent reference at the kinetic origin |
| Mirror relaxation at eps 0.19, adiabatic: SBP converges onto native, 0.0045 to 0.0012 | The npz results were removed from the branch and the grids are not stated. Rerun here with the committed script (`out/mirror_rerun.jsonl`, TEST grids): rms difference to native relative to the initial amplitude 0.025 and 0.035 at 16 x 32 x 8, 0.0019 and 0.0045 at 32 x 64 x 16. | convergence onto native confirmed; the quoted numbers cannot be checked |
| Mirror relaxation, kinetic electrons: grid convergence 0.038 to 0.0058, closures agree to 3e-4 | No data in the branch. The comparison is between the two SBP closures and between resolutions of the same scheme. | self-convergence only; both closures share the orbit, so agreement between them does not test it |
| Electron drag within 0.02 percent of Landau theory | No data in the branch. Near-uniform field, ns 9. | not checked; test grid |
| Collision drivers S1, S2 | No data in the branch. | not checked |

Further points.

- The only varying-field validation with an independent reference is the adiabatic mirror relaxation. Everything with kinetic electrons in a varying field rests on the exact identities and on self-convergence.
- One committed result file holds LAPACK error text and no result: `validation/results/iawk-native-32-0.000272-1.jsonl` (native closure at the kinetic origin).
- The open items of `docs/numerics/sbp-origin.md:186-189` (collisional relaxation on production grids, long nonlinear electromagnetic comparisons against master) are the checks the second statement needs, and they have not been run.
- Nothing in the branch tests the SBP closure on a k != 0 physics case: no growth rates against native or GKW, no zonal residual, no nonlinear fluxes. Section 1.5 shows that such a test is not a formality.
- "It fixes issue 201": the branch has no run of that case. The energy stability of the SBP stage (section 1.5) is a plausible mechanism, since the undriven native stage has growing eigenvalues on the test grid and the SBP stage has none, but that is not evidence for the specific case.

## Ranked list of real problems

1. **`sbp_4_1` loses the zonal residual at ns 16 to 24.** On the Rosenbluth-Hinton test case (not a production grid; ns 18 is the parallel resolution of the kinetic benchmark config) the residual at ns 16, 18, 24 is 0.006, 0.020, 0.070 with `sbp_4_1` against 0.09 to 0.11 with native and `sbp_4_2`, and at ns 18 it oscillates through zero over t = 480. The cause is the low-order closure at every twist-and-shift join and at the periodic self-link (observed order 1.5 for `sbp_4_1`, 2.5 for `sbp_4_2`, 4 for native). The branch has no zonal test for the SBP closures. Any nonlinear comparison at ns 16 to 24 with `sbp_4_1` is affected. `sbp_4_2` is accurate enough on this case but can halve the linear time step.
2. **The origin work cannot fix any instability, and the issue 201 claim is not tested.** The origin is zero and stays zero in every standard run, frozen or constrained, and the stage on all other modes is bitwise unchanged. The stabilising property is the energy stability of the SBP stage at k != 0, which holds on the test grids, but the branch contains no k != 0 validation: no growth rates, no zonal residual, no nonlinear run, no run of issue 201.
3. **The RK4 cap is a modal estimate.** It bounds eigenvalues with a fixed-probability argument and gives no bound on powers of the propagator; the implementation drops the bracket and completion of its own derivation; its gain over the half-disk bound is under 10 percent. For the SBP closures a norm bound exists: the rectangle of `sbp-timestep.md` encloses the numerical range in the energy norm and gives $\|R(hL)^n\|_E\le1+\sqrt2$. Computing the norms of the Hermitian and skew parts of the stage in the energy metric would make this general (section 4.5).
4. **Validation of the new physics in a varying field is thin.** Only near-uniform ion acoustic data are committed. The mirror, current-relaxation and collision results were removed, their grids are not stated, the kinetic mirror test is self-convergence, the $A_\parallel$ case is identical to the electrostatic one by symmetry, $B_\parallel$ is compared with beta 0 theory, and the realistic mass ratio has a 20 percent damping error. The audit scripts and data cited by the derivations are not in the branch, and one derivation links to absolute cluster paths.
5. **Conservation gaps at the origin.** Interspecies collisions lose momentum and energy (no field-particle term; the Landau prototype that would fix it is equal-temperature, single-cell and not integrated). Parallel damping with kinetic electrons conserves charge but not the particle number of each species. The energy moment and equilibria that are functions of the invariants hold only to truncation error. With unequal temperatures the free-energy rate is not sign definite.
6. **Practical limits.** The SBP closures run on the JAX backend and a single GPU only (`gyaradax/core/params.py:227-230`). The kinetic electrostatic origin forces odd ns on the whole grid. The electromagnetic energy norm is weakly definite (condition 1e4 to 1e5 at beta 0.005 to 0.05), so energy bounds are weak in some directions. The face-energy positivity was checked on the benchmark spatial grid with an 8 x 4 velocity grid only. The Landau notes use a 4.24 $v_{th}$ box, not the production 3 $v_{th}$ box.

## Files in this folder

Run the scripts with the repository on `PYTHONPATH`, `JAX_PLATFORMS=cpu`, and the repository root as the first argument where the usage line says `CODE`.

| Script | Output | Subject |
|---|---|---|
| `scripts/s1_sbp_operators.py` | `out/s1_sbp_operators.txt` | SBP tables, exact arithmetic |
| `scripts/s2_face_energy.py` | `out/s2_face_energy_8x4.txt` | Penalty algebra, face energies |
| `scripts/s4_rk4_probe.py` | `out/s4_rk4_probe.txt` | RK4 scalar facts, probe on matrices |
| `scripts/t1_stage_energy.py`, `scripts/show_t1.py` | `out/t1_stage_energy.jsonl`, `out/t1_stage_energy.txt` | Energy stability of the stage, caps |
| `scripts/t2_origin_dense.py`, `scripts/show_t2.py` | `out/t2_origin_dense.jsonl`, `out/t2_origin_dense.txt` | Constrained origin identities and conservation |
| `scripts/t2b_freeze.py` | `out/t2b_freeze.json` | Frozen origin, other modes, native kinetic origin |
| `scripts/t3_orbit_consistency.py`, `scripts/show_t3.py` | `out/t3_orbit_consistency.jsonl`, `out/t3_orbit_consistency.txt` | Orbit against analytic streaming and mirror |
| `scripts/t5_landau.py` | `out/t5_landau.json` | Landau prototype |
| `scripts/t6_zonal_kx.py`, `scripts/show_zonal.py` | `out/t6_zonal_kx.jsonl`, `out/t6_zonal_kx_long.jsonl` | Zonal residual at finite kx |
| `scripts/t6b_fsa_charge.py` | `out/t6b_fsa_charge.jsonl` | Total charge rate of each orbit |
| `scripts/show_mirror.py` | `out/mirror_rerun.jsonl` | Rerun of `validation/mirror_origin.py`, difference to native |
