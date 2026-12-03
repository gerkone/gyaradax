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
