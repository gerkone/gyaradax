# Analytic verification cases

A case specifies initial conditions, an observable and a prediction derived from the equations independently of a solver trace. A fit measures the observable. For example, K4 measures the signed frequency and growth of the simulated mode and compares them with the complex dispersion root. A root or an orbit integral may require numerical evaluation. Each case states the assumptions behind its prediction.

| Cases | Prediction |
|---|---|
| [Slab](../docs/numerics/sbp-upwind.md#two-analytic-slab-checks) | Electromagnetic propagation speeds and nonlinear recurrence amplitudes |
| [CB1 to CB9](#checkerboards-cb1-to-cb9) | Driven checkerboards, characteristic damping, wave and packet accuracy, charge separation, kinetic response, zonal transfer and shear |
| [P1–P4, D1–D3, M1–M4 and T1](../docs/validation/orbits.md) | Characteristics, signed phases, orbit periods and cancellation identities |
| [K1–K7, E1–E4, C2 and N1](../docs/validation/waves.md) | Dispersion roots, polarization, pitch scattering and nonlinear transfer |
| [K1, E1, Z1–Z4, C1 and S1–S2](../notebooks/validation/README.md) | Wave, zonal and collision predictions for the four analytical notebooks |
| [C4 and C5](../docs/validation/relaxation.md) | Initial flow and temperature exchange rates |
| [Coupling](../docs/validation/coupling.md) | Signed fluxes, rotation and closed triad dynamics |

## Parallel dynamics

Use the [parallel verification guide](parallel/README.md) for all-harmonic kinetic and electromagnetic dispersion, driven ITG thresholds, screening, dissipation, nonuniform transit coordinates and parallel triads. The [staggered reference](staggered/README.md) also runs the shared orbit, wave and checkerboard cases. Both are verification tools with no production closure registration.

## Run a case

From the checkout root, use the same Python environment as the solver.

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
python -m verification.theory orbit D1 --drift gradB --charge -2 --temperature 1.5 --save /tmp/d1.npz
python -m verification.theory score D1 /tmp/d1.npz
python -m verification.theory wave K4 --ns 12 --nvpar 56 --nmu 16
python -m pytest -q tests/regression/test_orbit_wave.py
```

[Theory scoring](theory.py) reports the reference, measurement and absolute error for each observable. The [registered regression cases](cases.py) apply strict error limits at specific grids and timesteps. An unresolved return peak counts as missing. Agreement with a limiting formula depends on the assumptions in the [case catalogue](../docs/validation/closed-form.md).

Keep parameter tuning, comparisons against other solvers as the target, transport statistics and batch orchestration outside this package.

## Checkerboards (CB1 to CB9)

Run the [checkerboard suite](checkerboard.py) from the checkout root. It needs no archived distributions or CUDA library. Each output line is a JSON object for one resolution, including failed checks. Read `checks` and `refinement.checks` for the decisions. The CLI runs every grid, records a nonfinite case as a failed `resolved` check, and exits with status one if any check fails. It defaults to the production closure, damping and strength. Select the operator with `--closure` and `--damping`. Use at least ten cells per block and increase the grids within each parity. Use `--damping curvature` or `--damping upwind` and set `--strength` explicitly when comparing different normalizations.

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
python -m verification.checkerboard --ns 16 17 32 33 64 65 128 129 --damping upwind --strength 0.1
python -m verification.checkerboard --ns 16 32 --damping upwind --strength 0
python -m verification.checkerboard --ns 16 32 --closure native
python -m pytest -q tests/regression/test_sbp_slab.py -k checkerboard
```

The cases, observables and checks are the same for every parallel operator. CB8 is local along the line and tests the bracket, not the operator. An operator enters through its norm, derivative and damping forms in the reference. The native closure is centred FD4 with a uniform norm on periodic lines. It adds the fourth difference of $f$ to the equation for $g$, which gives the form $(MHG)^* U f/12$. This form need not be symmetric. Its open ends have no discrete energy balance, so it skips CB5. All cases are collisionless and use a frozen Fourier origin with SBP, FP64 and unit length per parallel block. The [reference](checkerboard_theory.py) constructs $Q=ND$ in NumPy. For linked SBP it solves for the minimum weighted norm skew correction using the polynomial moments and the [known cubic residual](../docs/numerics/index.md#sbp-linked-interfaces). The open ends use the prescribed one-sided coefficients. The production JAX stage never supplies the expected derivative, damping, speeds or null vectors. The norm, end coefficients and cubic residual are those of the documented scheme, so these cases verify its implementation and not the choice of coefficients.

### CB1. Driven null mode

On an even periodic block the real skew matrix $Q$ annihilates constants and has even nullity. Find the extra unit vector $q$ from $Qq=0$, $1^T Nq=0$, $q^T Nq=1$. The alternating vector alone need not solve these equations. On odd blocks there is no such extra mode in this family. CB1 applies only on even blocks.

Launch the [K7 toroidal ITG](../docs/validation/waves.md) velocity eigenfunction separately on $1$ and $q$ to measure transfer in both directions. The undamped local drive and field solve are identical along the line. Thus the two projected complex potentials should agree at every sample, even with velocity quadrature and RK4 error. Require maximum relative disagreement below $10^{-10}$. Fit $\exp[(\gamma-i\omega)t]$ by linear regression on log amplitude and unwrapped phase over $2\leq t\leq8$ in $R_{ref}/v_{th,ref}$, with $32\times32$ velocity nodes extending to four thermal speeds. RK4 takes $\lceil n/32\rceil$ substeps per observation interval of $1/32$ at $n$ cells, with an optional integer `step_factor` multiplier in `driven`. The physical growth rate and frequency each have a 1% tolerance against the independent dispersion root. Record the single-pole misfit. A poor fit cannot establish an eigenvalue.

Require transfer from the physical mode to the checkerboard, relative to the evolving physical amplitude, and the reverse transfer, relative to the initial checkerboard amplitude, to stay below $10^{-10}$. With damping, require both the projected checkerboard potential and total perturbation free energy of that launch to decrease from $t=0$ to $8$. The reported net rate is the log potential gain divided by eight. The energy includes the kinetic and polarization terms. The off-null gain is the final energy outside $q$ divided by initial energy. This is a finite-time suppression test. A small potential, shrinking share of a growing signal or negative slope alone cannot establish suppression. A failed `absolute suppression` check means that the chosen strength does not stop the driven mode on that grid.

### CB2 to CB5. Electromagnetic slab

Use the [P4](../docs/validation/orbits.md) two-species velocity grid with $v_\parallel=\pm1$ in species units, four magnetic moments, $m_e/m_i=0.04$, $\beta=0.01$ and $k_\perp=0.3$. Probe the production field solve and RHS on every cell and all four analytic polarizations. Check closure of their span and that no other Fourier mode responds before propagating the measured matrix by exponential action. These cases isolate the spatial operator. Only CB1 time-steps with production RK4.

In unit free-energy coordinates let $G$ collect the analytic waves, $M$ be the kinetic metric and $h=Hg$ include the field response. The columns obey $G^*MHG=I$. Characteristic damping uses $\mathrm{diag}(|c|)/64$. For curvature use $F^* U F/12$ with the weighted physical distributions $F=M^{1/2}f$ and second differences. Assemble the volume quadratic form $R$ with complete differences in chain order. The face form $B$ sums squared end traces weighted by $|c|$. Require maximum absolute errors below $10^{-10}$ in the norm-weighted central and damping matrices and below $10^{-11}$ in $NA+A^*N+d(R+R^*)+B$ for the measured generator $A$ and strength $d$.

| Case | Experiment | Measurement |
|---|---|---|
| CB2 | Launch $q$ or the highest odd-grid harmonic for ten cell crossings on each signed branch | Relative energy, peak transfer to other branches, final and peak field norms over 41 samples. Characteristic transfer must stay below $10^{-20}$ in energy. |
| CB3 | Test every nonnegative discrete harmonic on one periodic block | Check the interior FD4 symbol and the initial projected damping $d n R_{v,ii}(2\sin(\theta/2))^{2p}$ for $n$ cells, velocity weight $R_{v,ii}$ and difference order $p$. Allow a relative error of $10^{-10}$ plus roundoff of $10^{-14}\lvert c\rvert n$. Record the projected frequency and within-branch remainder. Fourier profiles need not be eigenvectors. |
| CB4 | Propagate the fundamental once around one or two periodic blocks | Compare with exact translation. Require decreasing transit error and upper-band fractions on like-parity refinement for each branch. |
| CB5 | Propagate fast and slow packets with and without an alternating carrier through an open pair | Integrate volume and face work separately by Simpson quadrature at 16 samples per cell crossing. Require the remaining energy and both losses to sum to one within $10^{-6}$. The operator balance implies this budget. With damping, the alternating packet must lose more energy to the volume form than the smooth one. Compare the energy of the smooth packet in time with the exact fraction left in the domain. |

Refinement checks require smaller CB4 transit errors (or amplitude errors below $10^{-12}$ at roundoff), CB4 upper-band fractions (or fractions below $10^{-24}$, which is roundoff) and CB5 smooth packet energy errors on the finer grid. If the damping does not couple the branches the fields repeat the profile of $g$, so only $g$ is checked. CB3 is checked on each grid. At fixed physical wavenumber the projected damping scales asymptotically as $n^{-5}$ for sixth differences and $n^{-3}$ for curvature. At fixed grid-relative wavenumber it scales as $n$. Keep even and odd series separate. Two odd blocks together have an even cell count.

### Kinetic electrostatic cases (CB6 to CB9)

Run the [kinetic cases](kinetic_checkerboard.py) separately with `--cases` or omit the selection for the entire family. CB1 applies only on even grids and CB5 requires a closure with an open-end reference. Inapplicable cases are listed with a reason under `skipped`. Selecting only cases that apply to none of the grids is an error.

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
python -m verification.checkerboard --cases CB6 CB7 CB8 CB9 --ns 16 17 32 33
python -m verification.checkerboard --cases CB6 CB9 --ns 16 32 --closure native --me 0.0002724486 --kperp 0.05
python -m verification.checkerboard --cases CB6 CB9 --ns 16 32 --damping upwind --shear 0.35
```

Use `--me` for $m_e/m_i$ in CB6, CB7 and CB9 (default 0.04), `--kperp` for the central wavenumber in CB6 and CB9 (default 0.1) and `--shear` for CB9 (default 1). The kinetic checks require maximum absolute error divided by $\max(1,\max|\mathrm{reference}|)$ below $10^{-10}$ unless stated otherwise. The reference checks verify the implementation. For CB6 and CB9 also require that no state gains free energy. The largest eigenvalue of $HNA+(HNA)^*$ relative to $HN$, divided by the spectral norm of the measured generator $A$, must stay below $10^{-10}$. This holds at any resolution for SBP damping. The native damping acts on $f$ and can add energy when the species speeds differ or the metric varies, which this check reports as a failure. A passing result can include growth of a single field or a driven numerical mode. The reported initial damped rates and finite-window maxima are diagnostics.

**CB6. Charge separation.** Take a uniform, periodic, undriven slab with unit temperatures and densities, opposite unit charges, two parallel velocities $\pm1$ in each species' thermal units and one magnetic moment at $\mu=1/2$. This discrete velocity model isolates the parallel stage. Start with signed gyroaveraged ion and electron charges $+u$ and $-u$ on the same carrier $u$, so $\phi(0)=0$. Use the actual extra derivative null vector on even grids and the highest harmonic on odd grids. Quasineutrality is $P\phi=\rho_i+\rho_e$ with $P=\sum_s[1-\Gamma_0(m_s k_\perp^2/2)]$.

For the periodic native stencil on an even grid, the derivative annihilates $u=(-1)^j$ up to normalization and sign. At strength $d$ the two charges decay independently with $\nu_i=4dn/(3\cdot2\pi)$ and $\nu_e=\nu_i/\sqrt{m_e}$. Verify the entire signed response $P\phi=(e^{-\nu_i t}-e^{-\nu_e t})u$. For unequal speeds and positive strength the peak is at $t_*=\log(\nu_e/\nu_i)/(\nu_e-\nu_i)$. Increasing $d$ moves that peak earlier without reducing its height.

For every operator probe all $4n$ columns of the production field solve and central and damped RHS. Independently construct the matrices in coordinates $x=\sqrt{w/F_M}f$, where $w$ is velocity quadrature weight, $b=ZJ_0\sqrt{wF_M}$ and $H=I+bb^T/P$. With $a=1/(2\pi q)$ and signed velocities $V$, the central generator is $-a(D\otimes V)H$. Report the difference of the two exponential trajectories, which follows from the matrices, at 65 times from zero to $2t_*$ at $q=1$, using the equal-speed limit for equal masses and one ion cell transit for zero strength. These are sampled peaks over a common window at fixed strength. A maximum at the endpoint can still be growing. Report the potential norm, signed species projections at peak potential as real and imaginary pairs, constant leakage, and the gain and initial logarithmic derivative of $\|x\|_N^2+\|\sqrt P\phi\|_N^2$.

**CB7. Driven kinetic response.** Add kinetic electrons without gradients to the K7 constant-curvature model, with $R/L_{Ti}=8$, $k_\perp=0.25$, unit temperatures and densities. Set $a=0.1\sqrt{m_e}/(2\pi)$ to hold the fundamental electron transit frequency fixed as the mass changes. Test the constant mode, the extra null mode where present, and the non-null derivative eigenvectors of greatest norm-weighted overlap with the fundamental and highest non-Nyquist harmonic. Require a majority of Fourier power in the upper band for the grid-scale modes and outside it for the fundamental. On refinement check convergence of the fundamental effective wavenumber to $2\pi a$.

For $Du=i\kappa u$ report both `kpar_effective` ($a\kappa$) and `kpar_physical` ($2\pi a j$) for the target harmonic $j$. The constant has $j=0$, the fundamental $j=1$, the edge $j=\lfloor(n_s-1)/2\rfloor$ and the extra even-grid null mode $j=n_s/2$. Linked eigenvectors can mix harmonics. The physical comparison uses the target of the overlap test, even when the numerical derivative vanishes.

Launch the fastest growing unit-potential eigenfunction at the effective wavenumber on the cell grid extending to four thermal speeds. Use `--nvpar` and `--nmu` to refine the parallel and perpendicular velocity grids at fixed `--ns` (defaults 32 and 64). Require the complete undamped RHS to equal $-i\omega f$ and the potential to equal $u$ within the $10^{-10}$ tolerance for discrete identities. For the physical cell reference and each isolated Maxwellian root require less than 1% relative error in measured growth, signed frequency and complex electron charge per unit potential separately.

| JSON reference | Parallel wavenumber | Velocity quadrature | Check |
|---|---|---|---|
| `discrete` | Effective | Cell grid | Field and RHS identities |
| `gaussian_effective` | Effective | Gaussian | Diagnostic only |
| `physical` | Physical | Cell grid | Spatial dispersion at fixed velocity resolution |
| `gaussian_physical` | Physical | Gaussian | Diagnostic only |
| `continuum_effective` | Effective | Maxwellian integral | Velocity error against the continuum |
| `continuum_physical` | Physical | Maxwellian integral | Combined error against the continuum |

Both Gaussian references integrate both signs of $v_\parallel$ at 48 nodes in each squared velocity and check the selected root against the independent [wave response](wave_theory.py). The cell and Gaussian grids each have their own discrete dispersion relation. A finite quadrature can have weak growing roots that move with velocity resolution. Agreement on a single grid does not establish a continuum instability.

For each finite velocity quadrature write $F(w)=1-\sum_i a_i/(w-p_i)$ with real resonances $p_i$. All roots satisfy $|w|\leq\max_i|p_i|+\sum_i|a_i|$. Search the upper half-plane in descending strips. On a disk of radius $r<\mathrm{Im}\,c$ about $c$, the remainder after the linear Taylor term is bounded by $E=\frac{r^2}{\mathrm{Im}\,c-r}\sum_i\frac{|a_i|}{|c-p_i|^2}$. If $|F(c)|>r|F'(c)|+E$ the disk has no zero. If $r|F'(c)|>|F(c)|+E$ it contains one zero by Rouché's theorem. Subdivide inconclusive boxes. The search reports the fastest root and lists other roots at least half as fast under `competitors`. Exhausting 100,000 boxes or reaching a box half-width below $10^{-12}$ of the search bound without resolving a cluster fails the cell-grid check. An unresolved Gaussian search is reported under `unresolved` and does not affect the verdict.

The two continuum references integrate the parallel Maxwellian analytically using both poles of the drift denominator. Count zeros in $-12<\Re\omega<12$, $0.04<\Im\omega<6$ using the argument principle. Integrate $v_\perp^2$ on 48 unit panels with 12 and 24 Gauss points and sample the contour at spacing 0.04 and 0.02 respectively. Bisect contour segments until each complex logarithmic increment has magnitude below $\pi/4$, failing after 12 bisections. Check the count after refining velocity and contour separately. With zero roots in the box require the measured growth below 0.04. Multiple roots fail the isolated-branch check. Refine the contour first moment by solving the dispersion equation and require agreement within $10^{-8}$ between quadratures. An ambiguous count or an unresolved root fails the corresponding check and records the reason under `unresolved`. The finite-grid comparisons remain available. The contour cannot rule out growing modes outside this box.

Spatial and combined errors count toward the CLI exit status. The collocated closures can pass the discrete identities and fail these checks on the edge and null modes. With damping report the initial projected rate, departure from the launch profile and fractional free-energy rate contributed by damping. These slopes do not establish an asymptotic eigenvalue.

**CB8. Zonal transfer.** Give the two parents in the [N3 triad](../docs/validation/coupling.md) profiles $(1,1)$, $(1,u)$ and $(u,u)$. The bracket and field solve act on each cell separately and use neither the parallel derivative nor the damping. The closure enters only through $u$. The bracket predicts the product of those profiles times the independent N3 convolution. Check every distribution coefficient, its conjugate and the complex zonal potential derivative. The square of the SBP null vector can vary along the line. On odd grids the product of the two highest harmonics is a resolved harmonic. This checks instantaneous transfer, without inferring nonlinear saturation.

**CB9. Connection length and shear.** Prescribe $k_\perp^2=k_0^2(1+\hat s^2\theta^2)$ at cell centres on one periodic turn. Check the complete two-velocity field, central and damping matrices at $q=1$ and $q=4$, including spatially varying gyroaverages. Report the errors of the local response $u/P(\theta)$ to a unit ion charge carrier and of $qA(q)=A(1)$ at fixed metric. Both follow from the matrices. This separates connection length from the metric. It does not model twist-and-shift across a toroidal chain or assert a monotonic dependence of banding on shear.

### Adding an operator

Supply the production closure and its independent norm and derivative in `Chain`. Register the unit-strength difference order, electromagnetic wave power matrix and electrostatic weak damping matrix in `VOLUME_FORMS`. The electrostatic callback receives the difference rows, local energy Hessians and signed velocities. It returns the loss before multiplication by $adN^{-1}$. The optional `nyquist_rates` supplies a further closed-form charge check when the even carrier decays independently by species. A new damping form on an existing closure does not require changing the cases or their thresholds. Keep the references independent of production coefficients.

### Diagnostics

Pass a profile with cells in connected order on the last axis to `Chain.diagnostics`. For distributions supply free-energy coordinates on the leading axes. Use fields separately. CB2 to CB5 include both slab fields. CB1 and CB6 to CB9 are electrostatic. None has magnetic compression. The diagnostics are undefined on a zero profile.

- `chi6` is the periodic squared third-difference norm divided by 64 times the squared Euclidean norm. It is $\sin^6(\theta/2)$ for a harmonic.
- `chi6_sbp` uses the SBP norm and the largest generalized eigenvalue of the third-difference form. Open chains omit differences crossing physical ends.
- `null` is the SBP energy fraction projected onto the nonconstant periodic kernel. Even a sampled smooth wave can have a small initial projection, so keep its initial value.
- `high` is the unweighted Fourier power fraction at $|\theta|\geq3\pi/4$. It captures near-Nyquist content on both parities. It cannot alone identify an instability. Open chains omit all periodic projections.

## Electromagnetic mode convergence

The [STEP pilot](../workflows/comparisons/step_pilot.py) fits a single complex rate to the instantaneous finite-$k_y$ RHS in the discrete free-energy inner product. It reports the relative residual in that norm, the mass-weighted physical distribution, the mixed variable and each active field. Each channel uses its own RHS norm. For mixed and lifted residuals $x,y$ and their corresponding RHS values $u,v$, clamp negative squared energy to zero only within $8\epsilon\sum |w|(|xy|+|uy|+|xv|+\epsilon |uv|)$ to account for rounding in the subtractions and inner product. Larger negative values fail the finite-residual check. A channel with zero RHS and zero residual contributes zero. The window phase rate is the principal phase of the potential overlap divided by the elapsed time.

Pass `--mode-tolerance` to require all residuals and both absolute rate differences in paper units to fall below the tolerance. The hybrid branch requires predominantly even potential and odd parallel vector potential. The microtearing branch requires the opposite parity. A failed window resets the streak. The default is five consecutive passes. Without a tolerance the pilot records all requested windows. The optional `--check-turns` evaluates the final state padded with zeros on a wider chain and reports its residuals separately. With a tolerance the pilot exits nonzero if the streak is incomplete or any requested wider-chain residual misses the tolerance. The pilot defaults to linked SBP. Select `--parallel-closure native` for the native comparison.
