# Collisionless orbit verification

These experiments compare the evolution of a complex Fourier coefficient with characteristics in continuous space and time. They use the production JAX field solve and RK4 stages with fixed time steps and no chain renormalization. The references in `scripts/validation/orbit_theory.py` use NumPy and SciPy independently of the solver.

## Running and scoring

Run all 12 benchmarks with both closures and write the comparison to
`/tmp/orbits/suite/comparison.md`.

~~~sh
python -m scripts.validation.orbit_scan suite /tmp/orbits
~~~

The suite uses 23 configurations per closure in FP64. Each pair shares its physical inputs, grid, RK4 step and diagnostic times. The additional runs cover reverse transmission, a slow electromagnetic wave, finer velocity quadrature, three more equilibrium profiles, 100 harmonic bounces, a smooth perturbation spanning the separatrix, velocity box changes at fixed spacing and Miller geometry. The suite leaves volume damping off. Each closure directory contains the NPZ traces, JSON scores and an `errors.csv` table.

To split the run across devices, run the suite once with `--closure native` and once with `--closure sbp_4_2_linked` in the same output directory. Then run `python -m scripts.validation.orbit_scan report /tmp/orbits`. The report checks for matched inputs and references, labels unresolved returns and flags loss of passive cancellation at the regression threshold. Inspect the distribution error even if the fitted period is accurate.

Run individual experiments or refinement scans as follows.

~~~sh
python -m scripts.validation.theory orbit P2 --direction -1 --shear -1 --iy 2 --blocks 4
python -m scripts.validation.theory orbit P4 --ns 64 --substeps 32 --save /tmp/p4.npz
python -m scripts.validation.theory orbit P4 --branch slow --ns 64 --samples-per-block 256 --substeps 12
python -m scripts.validation.theory score P4 /tmp/p4.npz
python -m scripts.validation.theory orbit D1 --drift gradB --charge -2 --temperature 1.5
python -m scripts.validation.theory orbit M2 --ns 64 --nvpar 128 --bounces 10
python -m scripts.validation.theory orbit M3 --ns 128 --nvpar 256 --substeps 48
python -m scripts.validation.theory orbit T1 --geometry miller --ns 128 --nvpar 256
python -m scripts.validation.orbit_scan M4 /tmp/orbits --substeps 160
python -m pytest -q tests/unit/test_orbit_validation.py
~~~

By default the closure is `sbp_4_2_linked` with zero volume damping. Use `--closure native` for the native stencil. Both accept `--strength` for parallel dissipation. SBP accepts `--damping curvature` or `--damping upwind`. Velocity and perpendicular numerical dissipation, drive gradients, collisions and rotation are zero. An automatic run uses 65% of the estimated RK4 limit, rounded down to reach each sample exactly. `--substeps` fixes the number of RK steps per sample interval instead. The metadata includes the actual timestep, precision, grid and closure.

The scan driver writes an NPZ trace and JSON report per point and an `errors.csv` per case and closure. Choose a step count stable on the finest grid. It varies parallel resolution, time step, applicable velocity coordinates and damping separately. M4 additionally varies the velocity box at constant spacing. P1 ends at a grid-dependent recurrence, so the automated spatial scan keeps its parallel velocity rule fixed. Run additional P1 velocity rules separately.

A trace contains sample times `t`, complex samples `y`, and JSON `meta`. Passive runs include the maximum potential, summed active distribution and third-species signal as `leakage`. P1 and D2 include velocity `weights`. P4 includes `phi` and `apar`. Score reconstructs the reference from the inputs and checks the time grid and initial state. The distribution errors are Euclidean norms on the sampled nodes divided by the initial reference norm. This normalization remains defined after a packet exits. Each scalar is scored separately. Regression bounds detect changes on particular grids and do not certify physical convergence.

## Matched GPU results

The table combines the 23 archived native runs with 23 runs using the [skew SBP links](../numerics/index.md#sbp-linked-interfaces) on NVIDIA H200 GPUs in FP64 with the fourth-order velocity stencil. The first two columns of numbers give the largest sampled distribution error relative to the initial norm. The last column gives a separate check on the physics. A small moment or period error alone does not establish accuracy of the distribution.

| Case | Native | SBP | Additional measurement |
|---|---:|---:|---|
| P1 | 2.92e-5 | 4.18e-5 | The maximum error in the phase-mixing moment through half the recurrence time was below 2.2e-6 for both. |
| P2 | 0.00581 | 0.00421 | Transmission amplitudes were 0.999985 and 0.999992. |
| P3 | 0.00660 | 0.00510 | Residual energy fractions were 4.02e-7 and 3.06e-8. |
| P4 | 0.816 | 0.00312 | The fast wave left 67.2% of its energy in the native run and 2.99e-8 of it in SBP. |
| D1 | 1.72e-14 | 1.72e-14 | The maximum pointwise frequency error was 7.38e-9 for both. |
| D2 | 1.04e-12 | 1.04e-12 | Doubling both velocity counts reduced the density error from 0.001971 to 0.000487 in both runs. |
| D3 | 3.05e-5 | 4.50e-5 | Absolute transit phase errors were 1.74e-9 and 1.94e-6 radians. |
| M1 | 5.13e-6 | 2.31e-6 | The energy shell gave larger relative errors of 0.00375 and 0.00344. |
| M2 | 0.0288 | 0.0295 | The one-bounce frequencies were 3.99945 and 3.99981 against 4. |
| M3d | 0.423 | 0.435 | Peak errors in trapped squared amplitude were 0.84% and 2.07% of the initial total. |
| M4 | 0.0285 | 0.0290 | Shrinking the velocity half-width from 2.5 to 1.25 at fixed spacing raised one-cycle return errors to 0.209 and 0.249. |
| T1 | 0.339 | 0.350 | Circular bounce periods were within 1% of theory. Both accumulated phase errors exceeded 0.13 radians. |

The base runs use 64 cells per block except M3d and T1, which use 128. M1, M2 and M4 use 128 parallel velocities. M3d and T1 use 256. P4 uses the fast wave, M1 the Maxwellian, M2 and M4 one bounce, M3 the moving harmonic and T1 circular geometry. The suite also exposed the following limits.

* **Open ends.** The reverse slow P4 wave left 13.9% of the energy with native and a fraction of 2.99e-8 with SBP. These results apply to the prescribed constant-polarization link and zero incoming characteristics.
* **Long harmonic rotation.** Native lost passive cancellation. The maximum absolute potential first exceeded 1e-10 at 13.625 bounces and reached 2.24e17 by the end. A separate run with 160 instead of 80 substeps per interval crossed the same threshold at the same sample. Discard the native 100-bounce frequency fit. SBP stayed below 2.73e-13 in potential, with distribution return errors of 2.95%, 8.41% and 20.7% after 1, 10 and 100 bounces.
* **Trapped–passing transition.** The M3d initial harmonic is smooth across the separatrix. Fine filaments develop during the run. Compare the distribution with the [velocity integral](#m3d-linked-interface-check) to distinguish these errors.
* **Toroidal geometry.** Miller peak errors were 30.7% and 31.8%. The production-resolution question remains open for both geometries.

## Passive distributions

Initialize two identical populations with opposite perturbations and equilibrium densities $1/2$ each. The third species has the opposite charge, unit density and zero perturbation. The linear electrostatic field solve stays active. The perturbations should cancel in its source at all times. P4 instead excites a self-consistent electromagnetic wave.

Write $v=v_\parallel$ in species thermal units. For unit thermal speed ratio, the passive distribution obeys

$$
\partial_t f + F(s)v\partial_s f - \mu F(s)B'(s)\partial_v f
= -i\omega_d f,\qquad E=v^2+2\mu B(s).
$$

All tests use a nonzero perpendicular wave number. The constrained Fourier origin does not enter. The synthetic geometries prescribe coefficients for isolation. T1 uses the analytic equilibrium builder.

## Parallel propagation

| Case | Initial data and reference | Observables |
|---|---|---|
| P1 | $e^{-v^2-2\mu}e^{2\pi i j(s-vt)}$ with `--harmonic` $j$. | Signed phase speed at the node closest to $+1$, harmonic amplitude, phase mixing and recurrence. |
| P2 | A packet traverses the prescribed number of connected radial modes. Stop at the last block centre. | Complex transmission and full profile. |
| P3 | Continue through the open end with zero inflow until the packet centre is half a block outside. | Remaining energy, upstream residual, backward spectral band and outgoing flux. |
| P4 | The slow or fast electromagnetic characteristic crosses one link and leaves through the open end. | Complex distribution, both fields, counterpropagating characteristic, energy and signed flux. |

P1 compares the ungyroaveraged Fourier moment with $\exp[-(\pi jt)^2]$ through half the recurrence time. At $t=1/(j\Delta v)$ the discrete moment returns with sign $(-1)^{N_v-1}$ on a centred midpoint rule.

In P2 and P3, set `--blocks`, `--iy`, `--shear`, `--field-sign` and `--direction`. The expected radial indices follow from the prescribed Fourier stride and orientation. They are constructed without reading the solver links. In the direction of propagation the unfolded packet is $\exp[-x^2/(2\sigma^2)+8ix]$ with $x=S-1/2-|c|t$, $\sigma=0.11$ and $0<S<L$. Set it to zero where the backtracked point lies outside. Integrating its square gives the remaining energy by a difference of error functions. Transfer is the complex least-squares coefficient against the exact packet at the last block centre.

The open-face flux uses a quadratic extrapolation from the final three cell centres. Its integral uses trapezoidal time quadrature. The P3 backward band uses the negative group velocity region $4\cos\theta-\cos(2\theta)<0$ of the interior fourth-order centred derivative. It estimates grid-scale contamination after exit. The scalar continuum equation has no independent reflected characteristic. The upstream residual counts energy at least half a block from the exit.

P4 uses the [two-speed slab dispersion relation](../numerics/sbp-upwind.md#two-analytic-slab-checks) with $\beta=0.01$, mass ratio $0.04$ and $(k_x,k_y)=(\pm0.18,0.24)$. Connecting the outer modes at stride two preserves $k_\perp=0.3$. Use `--branch slow` or `fast` and either direction. A least-squares decomposition of the mixed distribution $g$ on the four analytic polarizations estimates the backward component. Its norm is divided by the initial distribution norm. SBP imposes the coupled characteristic condition. The native open stencil treats velocity directions separately, so a discrepancy with this outgoing solution can persist under refinement.

### Open-boundary energy balance

For P3 and P4, `incident_mode_outflow_fraction` measures transmission of the launched mode at the exit. A reflected mode can carry part of that energy back. To count all components, write $g_t+Vh_s=0$ in the unfolded coordinate. Here $V$ contains the signed streaming velocities in that coordinate, $h$ includes both field responses and $M$ is the velocity quadrature divided by the Maxwellian. In the scalar case $h=g$, $M=1$ and $V=|c|$. The energy density and signed flux are

$$
w=\operatorname{Re}(g^*Mh),\qquad J=h^*MVh.
$$

`net_outflow_fraction` integrates $J_{\rm exit}-J_{\rm inlet}$ over time and divides by initial energy. `energy_balance_defect` subtracts this fraction and the remaining energy fraction from one. The undamped continuum target is zero. Volume damping, boundary penalties, time integration and trace reconstruction can all contribute to this difference. In particular, extrapolation at a native open end need not reproduce the energy change of that stencil. A negative defect alone does not demonstrate energy creation.

For undamped runs, `interior_balance_defect` repeats the balance after excluding four cells at each outer end, keeping all internal links. The flux across a cut just before cell $i$ follows by cancelling the skew pairs of the centred stencil. With $P_{ab}=\operatorname{Re}(h_a^*MVh_b)$ it is

$$
J_{i-1/2}=(8P_{i-1,i}-P_{i-2,i}-P_{i-1,i+1})/6.
$$

Normalize this defect by the same full initial energy. Refine the time quadrature using `--samples-per-block` (default 16 for P3 and P4). Hold its product with `--substeps` fixed to preserve the RK4 timestep.

## Magnetic drift

D1 and D2 prescribe $\omega_d=(T/Z)(av^2+b\mu)$ at $B=1$. The common magnetic drift coefficient is $b$ and the pressure-gradient correction is $a-b$. Choose `--drift combined`, `curvature` or `gradB` for $(a,b)=(0.8,0.5),(0.8,0),(0,0.5)$. `--temperature` and `--charge` change the species scaling. The active mass equals the temperature to keep the streaming normalization fixed. These manufactured coefficients isolate the velocity dependences. They do not independently establish equilibrium force balance.

D1 fits both coefficients from the first phase increment and checks the maximum frequency error over the velocity grid. D2 compares the normalized ungyroaveraged density with

$$
n(t)/n(0)=(1+i atT/Z)^{-1/2}(1+i btT/(2Z))^{-1}.
$$

The per-node phase is exact in the continuum. The integrated density also tests the finite box and velocity quadrature. D3 adds streaming to $(v^2+\mu)[0.5+0.4\cos(2\pi s)]$. The drift phase follows by integrating the cosine from $s-vt$ to $s$ along the orbit, using a sinc factor at small $v$. The default velocities $\pm1$ complete one transit.

## Mirrors and toroidal orbits

**Open accuracy question for T1.** At pitch 0.55 in circular geometry, the undamped fourth-order SBP run with 128 parallel cells, 256 velocity cells, $|v|<2.5$ and 112 substeps per sample reached 35.0% relative distribution error over 1.25 periods. Halving the timestep left that error unchanged. Velocity refinement reduced the error substantially, and simultaneous refinement of both axes brought it below 1% for this packet. Streaming and mirror errors can partly cancel. A good bounce period alone cannot certify distribution accuracy. The velocity resolution needed at production cost remains open.

The mirror experiments use a single prescribed $\mu=1/2$. M1 and M3 use $F=1$ and $B=1+\sin^2(\pi s)$.

* M1 starts from a function of $E$. Use `--profile maxwell`, `temperature`, `polynomial` or `shell`. All should be stationary in the unbounded continuum.
* M2 uses $B=1+16s^2$. A smooth compact bump of radius 0.95 around $(4s,v)=(0,0.8)$ rotates at frequency 4. Its support stays inside the spatial domain. `--bounces 100` reports returns at 1, 10 and 100 periods. The centroid of $|f|^2$ measures frequency and turning position.
* M4 starts the same bump a quarter period later. The initial packet fits in the smallest scanned velocity box but later encounters its boundary. Errors at the outer two rows and in $|v|<1$ are relative to the unbounded solution. Loss due to truncation is intentional.
* M3b, M3c and T1 use a pulse supported on one side of the trapped-passing boundary. `--pitch` specifies $m=(E-2\mu B_{\min})/[2\mu(B_{\max}-B_{\min})]$. Choose $0<m<1$ for trapped or $m>1$ for passing. The separatrix itself has no finite period. Refine both grids as $m$ approaches one.

For M3c the trapped period is $4K(m)/\pi$, and the passing transit time is $2K(1/m)/(\pi\sqrt m)$ in the elliptic parameter convention. T1 uses circular or concentric elliptical Miller geometry at $q=1.4$, $\epsilon=0.2$, zero shear, $k_\theta\rho=0.35$ and Miller elongation $1.35$. The reference computes the surface in poloidal angle, integrates the zero-shear condition and transforms normal and tangential derivatives independently of the production tensor assembly. It interpolates periodic profiles on 16,385 angle samples. It integrates

$$
dt = \frac{|ds|}{|F|\sqrt{E-2\mu B}},\qquad
\Delta\varphi_d=\oint\omega_d\,dt
$$

with a sine substitution near the turning point. In both tests a separate backward DOP853 solve reconstructs the distribution on the observation grid. The numerical period comes from the peak of the interpolated midplane return signal within 20% of the reference period. Discard a period estimate if `return_peak_resolved` is zero or the maximum sits at the edge of this window. The turning position uses the spatial grid maximum at zero parallel velocity after a quarter bounce. T1 unwraps the numerical phase along the reference trajectory. Check the amplitude before interpreting its phase. Separatrix leakage is the fraction of initial squared amplitude found across the boundary, with measure $ds\,dv/|F|$. It measures numerical mixing of the perturbation, not a physical collision rate.


## M3 separatrix controls

The suite and single-case M3 driver default to the smooth M3d perturbation. Run the 16-point separatrix study per closure, or select one control with `--variant`. The two-closure report is written to
`/tmp/orbits/separatrix/comparison.md`.

~~~sh
python -m scripts.validation.orbit_scan separatrix /tmp/orbits
python -m scripts.validation.orbit_scan report /tmp/orbits --campaign separatrix
python -m scripts.validation.theory orbit M3 --variant M3a --ns 128 --nvpar 256
python -m scripts.validation.theory orbit M3 --variant M3b --pitch 0.9 --ns 384 --nvpar 1024 --vpmax 1.5
python -m scripts.validation.theory orbit M3 --variant M3c --pitch 1.05 --ns 192 --nvpar 512 --vpmax 1.5
python -m scripts.validation.theory orbit M3 --variant M3d --ns 128 --nvpar 256
~~~

Define $m=v_\parallel^2+\sin^2(\pi s)$ and
$H(r)=\exp(1-1/(1-r^2))$ for $|r|<1$, zero elsewhere.
All runs have zero volume damping and 40 equal sampling intervals.
M3a, M3b and M3d end at $t=2$ so that proximity to the separatrix does
not change the elapsed time. The fourth-order velocity stencil is unchanged.

* **M3a, stationary.** Use $H((m-1)/0.55)$ on both sides. The exact solution
  is constant in time. Record maximum pointwise change and distribution error.
* **M3b, fixed invariant width.** Use $H((m-m_0)/0.05)\exp[3(\cos(2\pi s)-1)](1+\tanh(5v_\parallel))/2$ at pitches 0.8, 0.9, 0.95, 1.05, 1.1 and 1.2 on the same
  384 × 1024 grid. The velocity width still varies with pitch. Compare
  leakage at equal physical time, without fitting periods.
* **M3c, refinement.** Use the same fixed-width launch as M3b at 0.95 and 1.05. Double both grid sizes from 192 × 512 through 768 × 2048 at fixed timestep per pitch. Follow 1.25 periods and compare against the elliptic period. Both one-sided controls use a velocity cutoff of 1.5 in the study, which contains their entire support.
* **M3d, moving.** Multiply the stationary profile by $\cos(2\pi s)$.
  Integrate characteristics backwards with DOP853 to evaluate this profile
  at the departure points. M3a and M3d use 64 × 128 and 128 × 256 grids.

For a shell centred at $c$ with half-width $w$, the metadata and report
give the positive midplane support in velocity intervals,
$(\sqrt{c+w}-\sqrt{\max(0,c-w)})/\Delta v_\parallel$. M3c spans approximately 8, 16 and 32 intervals. M3b and M3c require at least eight intervals to keep the launch wider than the five-point stencil. This screening rule does not establish convergence or guarantee resolution later in the orbit.

M3b and M3c report first-sample, peak and final squared amplitude on the
wrong side divided by the initial total squared amplitude. For M3a and M3d
both sides are populated initially. Instead compare the squared amplitude
summed on each side with the independently sampled reference at each time,
then take the largest absolute discrepancy divided by the initial total.
These diagnostics measure net changes and can miss compensating errors.
Always inspect the full distribution error as well.

### M3d linked-interface check

Integrate the passive distribution over velocity at each parallel cell and compare with the characteristic solution on a finer velocity grid. Normalize the spatial error by the initial reference moment norm. The regression test uses 1024 reference velocities at $t=2$ on the 128 × 256 run. For the peak errors below the reference uses 4096 velocities at 41 times from 0 to 2. All runs use zero volume damping.

| Grid | RK4 steps per sample | Peak moment error | Peak distribution error |
|---|---:|---:|---:|
| 64 × 128 | 48 | 3.907% | 60.83% |
| 128 × 256 | 48 | 0.452% | 43.50% |
| 256 × 512 | 96 | 0.149% | 32.90% |

The moment concerns one passive species. It can remain accurate while unresolved filaments produce large distribution errors. At 128 × 256 the skew link reduced the peak moment error from 1.516% to 0.452%, but at $t=1.5$ the error increased from 0.186% to 0.273%.
