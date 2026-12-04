# A dissipative collision correction for S1, S2 and C1

The investigation replaces the bare test-particle stencil for the audited equal-temperature cases. The native Xu output restoration acts on the self-collision contribution with its original weights. [Executable experiment](scripts/collision_entropy.py) · [Local work measurements](results/collision-entropy.csv)

## Why the native stencil admits positive work

At a fixed parallel cell write $x=v_\parallel$, $r=\sqrt{2B\mu}$, $s=\sqrt{x^2+r^2}$, $F=\exp(-s^2)/\pi^{3/2}$ and $W=\mathrm{diag}(\mathtt{intvp}\,B\,\mathtt{intmu})$. Species density and temperature prefactors are constant here. The work metric on the perturbation $f$ is $H=WF^{-1}$, with $F$ used as a diagonal matrix when appropriate.

For pitch scattering the continuum flux differentiates along $(r,-x)/s$. This derivative annihilates $F$. Inside the native grid, the $x$-face flux instead combines a two-point normal difference with a transverse centered difference averaged over the two neighboring columns. At face coordinate $(x,r)$ their values on the sampled Maxwellian, divided by its face value, are

$$
\delta_x F/F=-2e^{-\Delta x^2/4}\sinh(x\Delta x)/\Delta x,\qquad
\overline{\delta_r F}/F=-e^{-\Delta x^2/4-\Delta r^2}
 \cosh(x\Delta x)\sinh(2r\Delta r)/\Delta r .
$$

Thus $r\delta_x F-x\overline{\delta_r F}$ generally differs from zero. The radial diffusion and friction terms have a related imbalance. In the equal-temperature continuum the native pair coefficients obey $F_v=2s D_{vv}$, since $m_a/m_b=(v_{th,a}/v_{th,b})^2$. The centered face average used for friction does not satisfy the exponential difference identity for diffusion. Even in one direction, $-\delta_x F/(2\bar F)=\tanh(x\Delta x)/\Delta x$, whereas friction uses $x$. These errors enter the interior flux before boundary closure or restoration.

There is a direct sign consequence for a density-conserving cutoff. Write $C^\dagger$ for the adjoint in $H$. Mass conservation gives $C^\dagger F=0$, so $\langle F,CF\rangle_H=0$. If $CF\ne0$, the Hermitian part maps $F$ to $CF/2\ne0$. A negative semidefinite Hermitian matrix must annihilate every vector of zero quadratic form. Equivalently $F+\epsilon CF$ has positive work for sufficiently small positive $\epsilon$. A Maxwellian residual can therefore establish a sign defect even when an ordinary launch decays.

On the S2 grid, after dropping two cells on each velocity boundary, $\|CF\|_H/(\nu\|F\|_H)$ on the retained cells is 0.007752 for pitch alone and 0.007404 for the complete bare operator. They are identical under both cutoff choices. The complete bare S1 residual falls from 0.001507 to 0.000845 under refinement. The open-cutoff sign failures are verified directly by the witnesses below.

## Discretize the entropy flux

Set $h=f/F$, and let $e_t=(r,-x)/s$ and $e_s=(x,r)/s$. Combining diffusion with its equilibrium friction gives the continuum weak form

$$
\langle f,C_0 f\rangle_H
=-\int 2\pi r F\left(D_{\theta\theta}|e_t\cdot\nabla h|^2+
D_{vv}|e_s\cdot\nabla h|^2\right)\,dx\,dr .
$$

Pitch alone uses the first square. The integration assumes zero boundary work or a dissipative cutoff. Use the existing species-pair coefficients with the rates of the benchmark ion. Within each rectangle between adjacent grid nodes take the two edge differences meeting at each of its four corners, oriented along increasing $x,r$. Call the resulting gradient $G_k h$. At the rectangle midpoint $c$ put one row in $A$ for each corner and retained direction $d$,

$$
A_{ckd}=\sqrt{2\pi r_c\Delta x\Delta r F_c D_{d,c}/4}\;e_{d,c}^{T}G_k .
$$

All four contributions to the square carry the same positive weight. Averaging the squared corner gradients retains sensitivity to a checkerboard perturbation whose averaged gradient would vanish. The edge differences of $s^2$ give exactly $(2x_c,2r_c)$ at every corner, so its pitch derivative vanishes in interior rectangles. On a closed grid the rows span only interior rectangles, giving a natural zero-flux closure and $A1=0$. At an open cutoff extend to one layer of exterior nodes with prescribed $h=0$ at the two parallel-speed ends and the outer perpendicular-speed end. At the axis the missing rectangle has midpoint $r=0$ and zero weight. The open closure allows density loss. Taking the transpose of these very same rows supplies the divergence,

$$
C_0 f=-W^{-1} A^*A h,\qquad
\operatorname{Re}\langle f,C_0f\rangle_H=-\|Ah\|^2 .
$$

This proves the sign for complex perturbations across the full discrete velocity space. The closed-grid operator annihilates $F$ and conserves discrete density. Higher isotropic functions of speed have finite pitch discretization error, quantified below.

## Preserve the native restoration

For C1 write $u=xF$ and use the velocity inner product defined by $H$. Native momentum restoration gives $C=(I-P_u)C_0$, where $P_u$ is the orthogonal projection onto $u$. This subtracts the momentum moment of the self-collision output along $u$. The previous flux projection restored along $-C_0u$, which approaches $\nu_D(v)u$ for continuum pitch scattering. Because $\nu_D$ varies with speed, the previous construction changed the continuum model.

Momentum conservation gives $C^\dagger u=0$. In the continuum $Cu=-(I-P_u)(\nu_D u)\ne0$, so $u$ has zero work and the Hermitian part maps it to $Cu/2$. Consequently $u+\epsilon Cu$ has positive work for sufficiently small positive $\epsilon$. Requiring nonpositive work from the assembled Xu operator for every input would reject the target model itself.

## Local checks

With restoration disabled on the open S2 grid, the native even pitch witness changes from $+0.005650\nu$ to $-0.005572\nu$ under the bare stencil replacement. With native momentum restoration enabled, the corresponding C1 odd witness changes from $+0.046687\nu$ to $+0.045829\nu$ (base grid, ion–ion, $\epsilon=0.1$). The latter is instantaneous work and does not establish a growing mode. The reported null residuals apply the adjoint to each conserved moment, since the assembled operator can be nonsymmetric.

* **Slowing down.** Integrate the continuum self-collision drift $-2\nu x[\mathrm{erf}(s)-2s e^{-s^2}/\sqrt{\pi}]/s^3$ over the actual S1 beam. The initial corrected parallel-momentum loss is 1.00145 times this value at $288\times72$ and 1.00082 at $384\times96$.
* **Pitch scattering.** For $h=x^2-r^2/2$, the Lorentz angular eigenvalue is $-6D_{\theta\theta}/s^2$. The ratio of discrete work to the quadrature of the analytic work is 0.99755 at $64\times32$ and 0.99939 at $128\times64$ with closed cutoffs. The spurious pitch work on the isotropic $h=s^4$ falls from $-5.07\times10^{-4}\nu$ to $-1.27\times10^{-4}\nu$ under the same refinement.

The local measurements cover instantaneous velocity-space work. The time-dependent C1 check follows below. Finite-gyroradius field work, unequal-temperature backgrounds, and independently toggled radial diffusion or friction remain outside the audit. In particular the equal-temperature identity used above fails for an unequal-temperature bath in the target Maxwellian metric.

## Time-dependent validation against XCD

Use the circular C1 ion–ion pitch-scattering deck with native Xu momentum restoration, $q=1.4$, $k_x=0.01$ and $\epsilon\in\{0.1,0.2\}$. Compare the potential normalized to its launch value with Xiao, Catto and Dorland’s collisional decay curve at $t/\tau_{ii}=\nu t$. Equation (26) predicts the post-GAM decay and a finite residual. The existing benchmark measures the time when the GAM-smoothed signal stays below the theoretical one-e-fold level, with decay-time tolerances of 15% at $\epsilon=0.1$ and 25% at $\epsilon=0.2$. Also report the mean potential near the end against the theory over the same window. [XCD (2007), Eq. (26)](https://doi.org/10.1063/1.2718519)

Run the repaired bare stencil at $\nu=0.001$ and $0.002$ on $(N_s,N_{v_\parallel},N_\mu)=(64,96,16)$ and repeat $0.002$ at $(96,144,24)$. Use production orbit and damping for all four base-grid cases. The fine-grid repeat and the separate investigation orbit and damping comparisons use $\epsilon=0.1$. At the base-grid $\epsilon=0.1$, $\nu=0.002$ point, repeat both configurations with the native bare collision stencil. All cases retain the same native Xu restoration.

Monitor the potential and kinetic perturbation norm through $\nu t=1.8$. At the base-grid $\epsilon=0.1$, $\nu=0.002$ point, also launch a Maxwellian envelope modulated by reproducible complex Gaussian noise in velocity and along the field line (seed 201). Extend the smooth and broadband launches with the production orbit and repaired stencil to $\nu t=6$ to look for late regrowth and measure the residual. Each run uses the same $\Delta t=0.01$ and records the potential every 0.5 simulation units and the velocity-space norm every 10. The broadband potential uses its unnormalized complex amplitude for growth diagnostics.

### Measured decay times

At $\epsilon=0.1$ the XCD prediction is $\nu t_d=0.26324$. The measured one-e-fold times are:

| Grid and collision frequency | Repaired stencil, production orbit and damping | Repaired stencil, investigation orbit and damping |
|---|---:|---:|
| Base, 0.001 | 0.243 (−7.7%) | 0.151 (−42.6%) |
| Base, 0.002 | 0.263 (−0.1%) | 0.170 (−35.4%) |
| Fine, 0.002 | 0.262 (−0.5%) | 0.155 (−41.1%) |

At $\epsilon=0.2$ the XCD prediction is $\nu t_d=0.51501$. On the base grid with the repaired stencil and production orbit and damping, the measured times are 0.4435 (−13.9%) at $\nu=0.001$ and 0.4760 (−7.6%) at $\nu=0.002$. All four base-grid decay times pass their specified tolerances. The two $\epsilon=0.2$ runs end at $\nu t=1.8$. The longer stability tests below cover $\epsilon=0.1$.

With the native collision stencil on the base grid at 0.002, the production orbit and damping give 0.271 and the investigation combination gives 0.171. The large shift in this observable tracks the combined orbit and damping change. These controls do not apportion it between the two transport changes.

### Late-time stability check

The short interval alone misses a turnaround in the kinetic norm. On the base grid with the production orbit, the smooth launch reaches its minimum at $\nu t=2.04$ and the broadband launch at $2.28$. By $\nu t=6$ the norms have risen 5.5% and 4.3% from those minima. The smooth-launch mean potential over $5\leq\nu t\leq6$ is 0.00401, compared with XCD's 0.00508. These are separate observables from the one-e-fold time.

For a matched long-time control, run the identical broadband perturbation on the base grid with both bare stencils to $\nu t=16$. The kinetic diagnostic is the norm of the evolved distribution at the positive radial Fourier mode, with weights proportional to $w_{v_\parallel} w_\mu/(|\mathrm{ffun}|F)$. For the field, track the modulus of the unnormalized flux-surface average. The two diagnostics sample different parts of the state.

Both broadband runs reach a minimum at $\nu t=2.28$. At $\nu t=16$ the repaired norm is 10.8% above its minimum and 4.98% of its first sample. The native norm is 12.8% above its minimum and 5.10% of its first sample. For the repair, the fitted logarithmic norm slope per unit $\nu t$ decreases from +0.0122 on [4, 6] to +0.00390 on [14, 16]. The fitted potential-amplitude slope is negative in every sampled late window. The two stencils exhibit comparable slow kinetic regrowth. A growing eigenmode and a transient approaching a residual cannot be distinguished from these traces alone. For the smooth launch the mean potential on [5, 6] is 0.00402 on the fine grid, still about 21% below the XCD prediction.

[Decay measurements](results/xcd-c1-decay.csv) · [Smooth and broadband late windows](results/xcd-c1-late.csv) · [Matched broadband control](results/xcd-c1-stability.csv) · [Figure](results/xcd-c1-stability.png) · [Time traces, launch driver and analysis](/system/user/publicwork/volkmann/pr43-shaped-runs-ymj6g8oo/xcd-native-restoration)

Reproduce the local velocity-space audit from the repository root with the project JAX Python and SciPy installed.

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 PYTHONPATH=. \
  /system/apps/userenv/volkmann/jax_env/bin/python investigations/issue-201/scripts/collision_entropy.py
```

## Next validation runs

The shaped Z3 study used an independent prediction, a base-deck scan, and a matched pair that exposed the defect, followed by refinement. For collisions the independent predictions are the bare flux work, the beam momentum-loss identity and the XCD decay time. The existing rerun already covers all three PR 43 collision families. Both native and repaired Gyaradax passed the scored benchmarks, so another suite-wide pass would say little about the source of the artificial work. [Shaped study at `02b1ace`](https://github.com/gerkone/gyaradax/blob/02b1acef05bad303a8c906a1f59f7bd2cb929450/investigations/issue-201/shaped-zonal.md) · [PR 43 collision deck and scoring definitions](https://github.com/gerkone/gyaradax/blob/5daeeb684da2bb5f67433d201067f379e9903796/notebooks/validation/collisions.ipynb) · [Completed rerun](pr43-validation.md)

### PR 43 reference measurements to retain

| Family | Deck and observable | Acceptance from the PR |
|---|---|---|
| S1, slowing beam | Ion test particles, initial speed 3, width 0.2, frequency 0.01, through time 600. Base and fine velocity grids are 288 × 72 and 384 × 96 at cutoff 4.5. | Initial drag within 1% of the narrow-beam ODE and momentum loss within 2% of the distribution-integrated identity at each scored snapshot. The GKW reference includes the electron background and requires its own drag coefficient. |
| S2, uniform relaxation | Pitch alone, full test particle and full test particle with Xu restoration. Grid 64 × 32, cutoff 4, frequency 0.05, through time 400. | Relative density drift below 1e-4 for each variant, pitch energy drift below 1e-3, Xu momentum and energy drift below 1e-8, and test-particle distance to the Maxwellian below 0.01. Report the conserving operator's distance to the shifted Maxwellian as a diagnostic. |
| C1, collisional zonal decay | Circular, ion–ion pitch plus Xu momentum restoration, q = 1.4, radial wavenumber 0.01. Cross both inverse aspect ratios (0.1, 0.2) with both frequencies (0.001, 0.002). | Apply the PR's GAM-smoothed one-e-fold estimator through νt = 1.2. XCD tolerances are 15% at 0.1 and 25% at 0.2. Compare the same four points with archived CGYRO. Keep the full-operator and extra-background rows as model sensitivities. |

### Proposed GPU queue

Use the investigation stencil with native Xu weights. First bring the [archived packed-stencil adapter](/system/user/publicwork/volkmann/pr43-stencil-rerun.nzu4eJNh/suite/corrected.py) and the [time-trace driver](/system/user/publicwork/volkmann/pr43-shaped-runs-ymj6g8oo/xcd-native-restoration/run.py) into a reproducible investigation entry point. The current trace driver writes beside itself and selects its operator through imports. Give each run an explicit stencil, output directory and transport configuration. Use the same launch array, fp64, timestep, cutoff and production orbit and damping within each stencil pair. Allocate a fresh private directory under shared publicwork and bind each worker by the UUID of its assigned GPU. The following are proposed runs.

| GPU | First jobs | Decisive measurement |
|---|---|---|
| 1 | S2 open-cutoff, bare pitch. On 64 × 32 construct the even native positive-work witness from the polynomial subspace in the audit. Save the normalized vector and feed it to both stencils. Repeat on 128 × 64 with that grid's native witness. Use a short collision-only evolution and repeat at half timestep. | Through the actual packed `collision_term`, measure Re⟨f,Cf⟩/(ν‖f‖²) at launch. On the base grid expect +0.005650 native and −0.005572 repaired. The slope of log ‖f‖ over the first step, divided by ν, must approach the corresponding RHS value as the step shrinks. Compare in absolute units since the refined signal is smaller. |
| 2 | S2 closed-cutoff bare operator. Apply each packed stencil to the sampled Maxwellian and to the pitch quadrupole on 64 × 32 and 128 × 64. Use both pitch and full test-particle operators for the Maxwellian. Then evolve the PR S2 perturbation on the fine grid with each of the three variants and both stencils. | Check the repaired Maxwellian residual and density moment against fp64 accumulation error. For pitch, compare quadrupole work with the independent Lorentz integral and measure the spurious work on the isotropic quartic under refinement. Apply the PR relaxation thresholds to the standard open-cutoff evolution, retaining the closed cutoff for the exact-null test. |
| 4 | C1 broadband, production transport, ε = 0.1, ν = 0.002, seed 201. Replay the native/repaired base pair through νt = 16 with component-work diagnostics and checkpoints. Repeat the late interval from each checkpoint at half timestep. | Reproduce the archived field and kinetic histories first. On the same stored state evaluate the bare collision, Xu restoration, streaming/drifts, numerical damping and field response. Sum the contributions to the derivative of the chosen quadratic diagnostic and compare with its measured change. Retain the complex potential and separate kinetic and field contributions. |

Before interpreting a trajectory, compare the packed GPU collision action with the sparse flux action on identical inputs, including a complex grid-scale probe on the first, central and last parallel planes. For bare collisions compare the work with −‖A(f/F)‖². For Xu restoration compare the output increment and its moments with the native restoration applied to the repaired **self** contribution. Include an ion-plus-electron-background probe to expose accidental restoration of the total output. Evaluate identities relative to the sizes of their constituent terms and record the residuals. The closed-grid density identity and the bare-work sign have different boundary assumptions. The assembled Xu operator has only the moment requirements derived above.

Use the archived C1 windows [4,6], [12,14] and [14,16] in νt for the late slopes. If the budget closes and a positive slope persists on halving the timestep, run both stencils on the fine grid (96 × 144 × 24) and reassess the same windows. For a cross-grid broadband comparison, restrict a common resolved perturbation to the two grids and rerun its base pair as well. Drawing noise of a different shape with seed 201 changes the initial spectrum. If the rate persists under both controls, extract a candidate mode from successive late checkpoints and measure its residual under the full linear RHS before attributing exponential growth. The existing long traces show a declining positive kinetic slope while the field amplitude falls.

If the objective is to use the collision correction **together with** the investigation transport, queue two additional smooth C1 runs at ε = 0.1, ν = 0.002 on the base grid. With the repaired stencil fixed, cross investigation orbit with production damping and production orbit with investigation damping. Check each hybrid RHS at launch against the intended component sum. Together with the two recorded endpoints (0.263 and 0.170 in νt), these runs separate the orbit effect, damping effect and their interaction in the XCD decay time. Record a collisionless control with the same transport for any hybrid that shifts the post-GAM level before collisional decay begins.

For each pair archive the launch or checkpoint, geometry and grid, flags, actual timestep, source revisions, GPU UUID and unrounded traces. Put the per-case scores and a reproduction command next to the existing results when the jobs finish. Preserve separate verdicts for the local sign defect, the PR physics observables and the cause of the C1 late-time behavior.

## Parallel-on midplane pitch experiment

**Cross-solver comparison withdrawn.** The GKW input used by Gyaradax specifies one open cell. The CGYRO input specifies eight poloidal points on a closed line. The runs also use independently initialized distributions. These differences prevent a matched three-solver trajectory comparison. [GKW and Gyaradax input](configs/midplane_pitch/input.dat) · [CGYRO input](configs/midplane_pitch/input.cgyro)

The earlier entropy-form collision stencil is negative semidefinite in the kinetic norm. The field solve changes the energy gradient to $h=f+(Z/T)F_M J_0\phi[f]$. Applying the stencil to $f$ therefore leaves a cross term in the work. On the 16 × 8 velocity grid, its largest instantaneous amplitude growth rate in the full energy is +2.20004e-5. The previously reported negative collision work was for a single eigenvector.

The revised one-cell electrostatic investigation applies the packed collision stencil to $h$ at each RK stage. The resulting work is the negative squared pitch flux. This choice of collision variable also appears in CGYRO's implicit collision step. For streaming, we use a piecewise-constant kinetic upwind flux at both open faces, prescribing zero incoming $h$ at each velocity. This gives a parallel RHS of $-|u_\parallel|h/\Delta s$ and a nonpositive boundary power for arbitrary complex data. The magnetic drift contributes zero real work. The boundary closure is specific to this one-cell experiment. [Investigation operator](scripts/midplane_operator.py) · [CGYRO collision step](/system/user/publicwork/galletti/gkcodes/cgyro/gacode-cpu/cgyro/src/cgyro_step_collision.F90)

The matrix audit constructs the full generator from its action on all 128 basis states. It compares the largest generalized eigenvalue of the Hermitian work form to the largest real part of the generator spectrum. Rates use GKW time units.

| Contribution | Previous maximum work / (2W) | Revised maximum work / (2W) |
|---|---:|---:|
| Collisions | +2.20004e-5 | +4.05e-13 (roundoff) |
| Parallel | +3.57483e-4 | −1.98944e-5 |
| Complete generator | +3.32774e-4 | −6.02934e-5 |

The largest eigenmode growth rate moves from +8.97776e-5 to −6.95271e-4. The revised CGYRO deck sets both SCALE_STREAM and SCALE_TRAP to 1. Its stock run reached 400 GKW time units. CGYRO has eight coupled poloidal points on a closed line, while GKW and the Gyaradax experiment have one open cell. Each trajectory characterizes its own boundary-value problem. Files named midplane-pitch-parallel-* contain the revised runs. The earlier midplane-pitch-cgyro.csv is the archived streaming-off control. [Spectrum and work audit](scripts/midplane_pitch_spectrum.py) · [RK launch](scripts/midplane_pitch_launch.py) · [CGYRO deck](configs/midplane_pitch/input.cgyro) · [Revised Gyaradax trace](results/midplane-pitch-parallel-corrected.csv) · [CGYRO trace](results/midplane-pitch-parallel-cgyro.csv) · [Raw CGYRO run](/system/user/publicwork/volkmann/midplane-parallel-cgyro.NTuPDua0)

## Production electrostatic Lorentz operator

Pure electrostatic test-particle pitch scattering now evaluates the collision term at every RK stage using the local nonadiabatic distribution. The solver selects this model when pitch scattering is enabled and energy diffusion, friction, moment restoration and both electromagnetic fields are disabled. It accepts multiple kinetic and background species, both velocity-cutoff conditions, and the solver's existing parallel boundary conditions.

In species thermal-speed coordinates let $x=v_\parallel$, $r=\sqrt{2B\mu}$, $v^2=x^2+r^2$, $F=\mathrm{diag}(F_M)$ and $V=\mathrm{diag}(B w_x w_\mu)$. With gyro-orbit diffusion enabled, the generator at each species, spatial point and mode is

$$
h=f+(Z/T)F_M J_0\phi,\qquad
C_k h=-V^{-1}A^\ast A F^{-1}h-\Gamma_k h,\qquad
\Gamma_k=\frac{D(v)}{2}(1+x^2/v^2)
  \left(\frac{m\,v_{\rm th,rat}}{ZB}\right)^2 k_{\perp,\rm loc}^2 .
$$

Here $D(v)=v_{\rm th,rat}\sum_b D_{\theta\theta}^{a/b}(v)$ includes the target's time conversion and each bath's thermal speed. The square multiplying $D(1+x^2/v^2)/2$ is the squared Bessel argument per unit $r^2$. The term is exactly zero at $k_x=k_y=0$. Each rectangle contributes the four edge-pair gradients to $A$ used in the stencil experiment. Assembly packs their weighted Gram matrix into the nine velocity shifts. The collision power per unit positive species and spatial weight is $-\|AF^{-1}h\|^2-h^\ast VF^{-1}\Gamma_k h$. [Gyroaveraged operator derivation, Abel et al., Appendix B](https://arxiv.org/abs/0808.1300)

### Results

The finite-gyroradius control enables gyro-orbit diffusion and uses the stock parallel closure on the 128-state deck. The largest generalized collision work rate is $-0.04070763$ per GKW time unit, against $+0.0000220004$ for the stencil-only repair. The full generator has spectral abscissa $-0.07079309$. At the deck timestep of 0.002, the largest one-step RK4 energy ratio over all initial data is 0.999836980. The Gaussian launch completed 200,000 steps to time 400, with energy decreasing at all 800 output intervals. This control is overdamped for the reference deck, whose CGYRO input sets `COLLISION_KPERP=0`. [Finite-gyroradius control](results/midplane-pitch-gyro-diffusion.csv)

With gyro-orbit diffusion enabled and the same velocity cutoff and parallel geometry, the fastest full-generator growth rates on the $16\times8$, $32\times16$ and $48\times24$ grids were $-0.0707931$, $-0.0729564$ and $-0.0789132$. The sign persisted. The variation in magnitude is still appreciable. On the $32\times16$ grid, forcing the original timestep of 0.002 gives a worst-case RK4 energy ratio of 7.88915. The production linear timestep estimate caps it at 0.0009145923, for which the worst-case ratio is 0.999926768. The spectrum audit accepts `--velocity-grid 32 16` to reproduce this comparison.

The default pitch-only calculation now omits gyro-orbit diffusion. Changing only that term on the same initial Gyaradax state moves the normalized final potential $|\phi(400)|/|\phi(0.5)|$ from $5.78\times10^{-13}$ to 2.152. The pitch-only full generator still has a growing eigenmode ($+8.91\times10^{-5}$) with the stock parallel closure. The collision contribution alone does nonpositive work to roundoff. Replacing the one-cell parallel closure by zero-inflow upwind gives 1.6245 for the amplitude ratio and a largest growth rate of $-6.95\times10^{-4}$. CGYRO uses eight periodic parallel points, and the codes have independent noise launches. The gyro-diffusion control changes the specified collision model. A quantitative damping rate for a common parallel domain and common initial state remains unverified. [Default trace](results/midplane-pitch-production.csv) · [Boundary control](results/midplane-pitch-parallel-corrected.csv) · [CGYRO](results/midplane-pitch-parallel-cgyro.csv)

A collision-only check exposes a second source of excessive damping. With closed velocity boundaries and gyro-orbit diffusion off, the continuum Lorentz operator annihilates every isotropic $h/F_M=g(v^2)$. We subtract the discrete Maxwellian-weighted mean from each probe. The $v^2$ probe gives work consistent with zero. The $v^4$ probe gives normalized instantaneous work $-0.81028$ on $16\times8$ and $-0.20333$ on $32\times16$, in inverse GKW time units. The velocity matrix has only two numerical null directions on both grids (threshold $10^{-12}$ of its spectral radius). Refinement reduces the error by a factor of four. A negative work bound alone therefore accepts substantial numerical damping of a physical invariant on the benchmark grid. On the refined grid the pitch-only full generator with the stock boundary has largest real eigenvalue $-1.58\times10^{-4}$, so even the sign of its leading mode changes with resolution. [Matrix audit](scripts/midplane_pitch_spectrum.py)

The manufactured distribution $h=F_M(1+x)E(v^2)$ uses $E(z)=[1-((z-2.5)/2)^2]_+^5$. Its continuum angular RHS is $-2D(v)F_M E(v^2)x/v^2$. The global relative error in the $V/F_M$ norm is 3.515, 1.131, 0.3056, 0.07809 and 0.01964 on grids from $32\times16$ through $512\times256$ with each dimension doubled. The last two observed orders are 1.97 and 1.99. Exact dissipation holds even on coarse grids where the pointwise operator is poorly resolved. [Velocity convergence](results/lorentz-velocity-convergence.png)

The multi-species test uses eight parallel cells, nine perpendicular modes, varying field strength, unequal species temperatures and both velocity-cutoff conditions. A four-device CPU velocity split agreed with the single-device RHS to relative error $9.7\times10^{-17}$. On an H200, ordinary CUDA, fused FP64 and fused double-single agreed with JAX to $6.4\times10^{-15}$ in the RHS and $2.6\times10^{-16}$ after four RK4 steps. The CUDA comparison used a temporary build of the checkout's sources with JAX 0.10.2. The pre-existing local binary lacks the field-moment symbol required by this checkout.

From the repository root, the main checks are reproducible with the following commands.

```bash
PYTHONPATH=. JAX_PLATFORMS=cpu python -m pytest -q tests/unit/test_collisions.py
PYTHONPATH=. JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python investigations/issue-201/scripts/midplane_pitch_spectrum.py
PYTHONPATH=. JAX_PLATFORMS=cpu python investigations/issue-201/scripts/midplane_pitch_launch.py --stencil production
PYTHONPATH=. JAX_PLATFORMS=cpu python investigations/issue-201/scripts/midplane_pitch_launch.py --stencil gyro-diffusion
PYTHONPATH=. python -m pytest -q tests/unit/test_cuda_fused_linear.py -k lorentz
```
