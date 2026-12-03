# A dissipative collision correction for S1, S2 and C1

The bare test-particle stencil and the self-collision restoration need separate changes. Difference the Maxwellian-normalized perturbation in the bare flux, then subtract from the self-collision flux its orthogonal projection onto the fluxes of the conserved moments. Each step has a discrete work identity. The construction below applies to the equal-temperature backgrounds of the audit and has been exercised as a velocity-local reference operator. The physical requirements follow the model collision-operator treatment of Abel et al. The corner discretization and measurements below are specific to this investigation. [Abel et al.](https://arxiv.org/abs/0808.1300) · [Executable experiment](scripts/collision_entropy.py) · [All measurements](results/collision-entropy.csv)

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

## Derive restoration from the self-collision operator

For the requested self-collision moments let $M$ have columns $x$ and/or $s^2$. Conservation for every input means $M^*W C=0$. On a closed grid the constant already has zero flux. Of the fluxes orthogonal to the columns of $A M$, the one closest to $Ah$ in the dissipation norm is $(I-UU^*)Ah$, with $U$ an orthonormal basis for the range of $AM$. Use only independent nonzero flux columns. For the audited choices the selected columns have full rank. This gives

$$
C_{\rm self}f=-W^{-1}A^*(I-UU^*)Ah,\qquad
M^*W C_{\rm self}=0,\qquad
\operatorname{Re}\langle f,C_{\rm self}f\rangle_H=-\|(I-UU^*)Ah\|^2 .
$$

The correction restores the moments with shapes proportional to $W^{-1}A^*AM$. These include the speed dependence of the actual scattering operator. In particular $C_{\rm self}(FM)=0$. Under the audited self-only restoration rule, an equal-temperature ion–electron background contributes its own unprojected negative square. It can relax ion flow. With open cutoffs only the selected self moments are protected. A closed grid is needed for simultaneous density conservation and an exact Maxwellian equilibrium.

The native restoration removes the moment of the output along a prescribed Maxwellian polynomial. Even when that output projection is orthogonal in $H$, its product with the bare operator need not be self-adjoint or dissipative. A control on the base C1 odd space gives maximum work **+0.04610** after applying the native output restoration to the new dissipative bare flux. The corresponding even conserving S2 control gives **+0.03668**. This isolates an independent failure of the restoration.

## Witness and consistency checks

For each case use the audit's ten Maxwellian-weighted velocity polynomials of a given parity at parallel cell zero. Diagonalize the native Hermitian part in that space and evaluate both operators on the *same* unit extremizer. The table uses open cutoffs and rates $\operatorname{Re}\langle f,Cf\rangle_H/(\nu\langle f,f\rangle_H)$. For C1 use the base grid, $\epsilon=0.1$, and odd parity. That parity carries no electrostatic charge.

| Case and parity | Native witness | Corrected, same state |
|---|---:|---:|
| S2 pitch, even | +0.005650 | −0.005572 |
| S2 test particle, even | +0.00004069 | −0.00004135 |
| S2 conserving, even | +0.035435 | −0.023040 |
| S2 conserving, odd | +0.019087 | −0.015449 |
| S1 base, even | +0.000001560 | −0.000001566 |
| C1 pitch with ion–ion restoration | +0.046687 | −0.020368 |
| C1 full with ion–ion restoration | +0.018120 | −0.015010 |
| C1 full with electron background as well | +0.006355 | −0.025737 |

Repeat the subspace maximization after correction and check the whole-grid moment functionals via the adjoint identity. The CSV gives both cutoff choices, grid sizes, both C1 geometries, self-only and combined backgrounds, and one-sided restoration controls. For closed conserving S2, the maximum normalized residual over density, momentum and energy is $2.7\times10^{-15}$ or smaller. Independent physical-rate checks give the following.

* **Slowing down.** Integrate the continuum self-collision drift $-2\nu x[\mathrm{erf}(s)-2s e^{-s^2}/\sqrt{\pi}]/s^3$ over the actual S1 beam. The initial corrected parallel-momentum loss is 1.00145 times this value at $288\times72$ and 1.00082 at $384\times96$.
* **Pitch scattering.** For $h=x^2-r^2/2$, the Lorentz angular eigenvalue is $-6D_{\theta\theta}/s^2$. The ratio of discrete work to the quadrature of the analytic work is 0.99755 at $64\times32$ and 0.99939 at $128\times64$ with closed cutoffs. The spurious pitch work on the isotropic $h=s^4$ falls from $-5.07\times10^{-4}\nu$ to $-1.27\times10^{-4}\nu$ under the same refinement.

The measurements cover instantaneous velocity-space work. Time-dependent C1 zonal decay, finite-gyroradius field work, unequal-temperature backgrounds, and independently toggled radial diffusion or friction require separate treatment before adopting the candidate in the solver. In particular the equal-temperature identity used above fails for an unequal-temperature bath in the target Maxwellian metric.

Reproduce from the repository root with the project JAX Python and SciPy installed.

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 PYTHONPATH=. \
  /system/apps/userenv/volkmann/jax_env/bin/python investigations/issue-201/scripts/collision_entropy.py
```
