# Entropy-flux collision stencil: derivations

This note derives a replacement for the native GKW-style differential collision stencil (the `collision_differential_numu` port in `gyaradax/operators/collisions.py`). The replacement is a prototype. The production solver still uses the native stencil. Measurements are in [results.md](results.md). This work is separate from the issue-201 damping and orbit corrections.

## 1. Status

"Proven" means an algebraic statement about the discrete operator under the listed assumptions. "Tested" means checked numerically by the audit or the unit tests in this directory. "Open" means neither.

| # | Statement | Assumptions | Status |
|---|---|---|---|
| 1 | Native interior fluxes do not annihilate the sampled Maxwellian | uniform grid, finite $\Delta x,\Delta r$ | proven (face formulas, Section 3); residual measured |
| 2 | A density-conserving operator with $CF\neq0$ has a Hermitian part that is not negative semidefinite | closed cutoff, $C^\dagger F=0$ | proven (Section 3) |
| 3 | The native bare stencil admits positive work | S1, S2 grids, open and closed cutoff | tested in a 10-dimensional polynomial subspace per parity |
| 4 | $\operatorname{Re}\langle f,C_0f\rangle_H=-\lVert Aq\rVert^2$ for every complex $f$ | equal temperatures, open or closed cutoff | proven (Section 4); tested |
| 5 | Closed-grid $C_0$ annihilates $F$ and conserves discrete density | closed cutoff | proven; tested |
| 6 | Pitch rows annihilate $q=1$ and $q=s^2$ exactly | interior rectangles | proven |
| 7 | Pitch rows do not annihilate $q=s^4$; the spurious work is $O(\Delta^2)$ | uniform grid | proven (closed form, Section 4.5); measured |
| 8 | Native Xu restoration on the self-collision output removes its momentum and energy moments exactly | parity-symmetric $x$ grid | proven; tested (null residuals near $10^{-14}$) |
| 9 | The restored operator cannot be nonpositive for every input | self-collisions only, $C_{\rm X}m_1\neq0$ | proven (Section 5); positive subspace witness measured |
| 10 | Collision work is nonpositive in the field-coupled free energy | fields respond to $f$ | open; fails for $C_0$ applied to $f$ (Section 6) |
| 11 | Unequal-temperature baths, separate radial diffusion or friction toggles | | open (Section 7) |
| 12 | Cause of the slow late kinetic regrowth in C1 | | open (Section 7) |

## 2. Notation and work metric

All quantities are local to one species, one parallel grid point and one Fourier mode. Velocities are in units of the species thermal speed.

At a parallel grid point with field strength $B$ write $x=v_\parallel$ and $r=\sqrt{2B\mu}$ for the velocity coordinates, and $s=\sqrt{x^2+r^2}$ for the speed. The grid nodes are $(x_i,r_j)$ with $i=0,\dots,N_x-1$ and $j=0,\dots,N_r-1$. The prototype assumes uniform spacings $\Delta x$ and $\Delta r$ with $r_0=\Delta r/2$, which holds for the grids audited here.

The sampled Maxwellian is $F=e^{-s^2}/\pi^{3/2}$. Where it multiplies a vector, $F$ is the diagonal matrix of its nodal values. $W=\operatorname{diag}(\mathtt{intvp}\,B\,\mathtt{intmu})$ holds the velocity quadrature weights. Species density and temperature prefactors are constant at fixed position and are dropped.

The work metric is $H=WF^{-1}$, with inner product $\langle f,g\rangle_H=f^*Hg$ on complex perturbations $f,g$. The instantaneous work of a linear operator $C$ on $f$ is $\operatorname{Re}\langle f,Cf\rangle_H$. Its adjoint is $C^\dagger=H^{-1}C^*H$ and its Hermitian part is $S=(C+C^\dagger)/2$, so $\operatorname{Re}\langle f,Cf\rangle_H=\langle f,Sf\rangle_H$. The operator is dissipative in this metric when $S$ is negative semidefinite.

The entropy variable is $q=F^{-1}f$. Then $\langle f,g\rangle_H=q^*Wg$, and the density moment of $g$ is $\mathbf 1^*Wg=\langle F,g\rangle_H$, where $\mathbf 1$ is the vector of ones.

$\nu$ is the collision frequency. $D_{\theta\theta}(s)$ and $D_{vv}(s)$ are the pitch and speed diffusion coefficients of the existing species-pair formulas (`_D_thth`, `_D_vv`), and $\eta(s)$ is the friction coefficient. The two unit vectors in the $(x,r)$ plane are $e_\theta=(r,-x)/s$ and $e_s=(x,r)/s$. $C_{\rm n}$ denotes the native bare operator, $C_0$ the entropy-flux bare operator and $C_{\rm X}$ an operator with Xu restoration.

## 3. Why the native stencil admits positive work

### 3.1 Maxwellian residual of the interior fluxes

The continuum pitch flux differentiates along $e_\theta$, and $e_\theta\cdot\nabla F=0$. In the native stencil an $x$-face flux combines a two-point normal difference with a transverse centred difference averaged over the two neighbouring columns. On the sampled Maxwellian at face coordinate $(x,r)$, divided by $F(x,r)$, these are

$$\frac{\delta_xF}{F}=-\frac{2e^{-\Delta x^2/4}\sinh(x\Delta x)}{\Delta x},\qquad \frac{\overline{\delta_rF}}{F}=-\frac{e^{-\Delta x^2/4-\Delta r^2}\cosh(x\Delta x)\sinh(2r\Delta r)}{\Delta r}.$$

The discrete pitch flux on $F$ is proportional to $r\,\delta_xF-x\,\overline{\delta_rF}$. Both terms tend to $-2xrF$ as $\Delta x,\Delta r\to0$, so the combination vanishes in the continuum, but it is nonzero at finite spacing.

The speed diffusion and friction terms have a related imbalance. Zero flux on $F$ in the continuum requires $\eta=2sD_{vv}$, which holds for equal temperatures because $m_a/m_b=(v_{{\rm th},a}/v_{{\rm th},b})^2$. The native friction term multiplies a centred face average $\bar F$, which does not satisfy the exponential difference identity of the diffusion term. In one direction, $-\delta_xF/(2\bar F)=\tanh(x\Delta x)/\Delta x$, while friction uses $x$. These errors are in the interior flux, before any cutoff closure or restoration.

### 3.2 Sign consequence on a density-conserving grid

Assume $C$ conserves density for every input, so $\langle F,Cg\rangle_H=0$ for all $g$, which is $C^\dagger F=0$. Then $\langle F,CF\rangle_H=0$ and $SF=CF/2$. If $S$ were negative semidefinite, write $-S=B^\dagger B$; a zero quadratic form $\langle F,SF\rangle_H=0$ gives $BF=0$ and hence $SF=0$. So $CF\neq0$ implies that $S$ is not negative semidefinite.

Explicitly, for a real $\lambda>0$,

$$\operatorname{Re}\langle F+\lambda CF,\;C(F+\lambda CF)\rangle_H=\lambda\lVert CF\rVert_H^2+O(\lambda^2),$$

because $\langle F,C^2F\rangle_H=\langle C^\dagger F,CF\rangle_H=0$. The perturbation $F+\lambda CF$ has positive work for small $\lambda$. A Maxwellian residual therefore proves a sign defect even when every ordinary launch decays. The open cutoff loses density, so this argument does not apply there; the open-cutoff defect is shown directly by the measured witnesses in [results.md](results.md#2-local-velocity-space-checks).

## 4. The entropy-flux stencil

### 4.1 Continuum form

Combine diffusion with its equilibrium friction ($\eta=2sD_{vv}$) into a flux of $q$. With the tensor $\mathsf D=D_{\theta\theta}e_\theta e_\theta^T+D_{vv}e_se_s^T$ the bare operator is $C_0f=\nabla\cdot(F\mathsf D\nabla q)$ in the measure $2\pi r\,dx\,dr$. Integration by parts, with zero boundary flux or a dissipative cutoff, gives

$$\langle f,C_0f\rangle_H=-\int 2\pi rF\left(D_{\theta\theta}\lvert e_\theta\cdot\nabla q\rvert^2+D_{vv}\lvert e_s\cdot\nabla q\rvert^2\right)dx\,dr.$$

Pitch scattering alone keeps only the first square.

### 4.2 Construction of $A$

Discretize the right-hand side as a sum of squares. Let $c$ index the rectangles with corners at adjacent nodes, with midpoint $(x_c,r_c)$ and $s_c=\sqrt{x_c^2+r_c^2}$. Label the four corners by $k=(\alpha,\beta)\in\{0,1\}^2$, at node $(i+\alpha,j+\beta)$. The corner gradient $G_kq$ is the pair of edge differences leaving that corner, each oriented along increasing $x$ or $r$:

$$G_kq=\left(\frac{q_{i+1,j+\beta}-q_{i,j+\beta}}{\Delta x},\;\frac{q_{i+\alpha,j+1}-q_{i+\alpha,j}}{\Delta r}\right).$$

For each rectangle, corner and retained direction $d\in\{\theta,s\}$, $A$ has one row

$$A_{ckd}=\sqrt{\frac{2\pi r_c\,\Delta x\,\Delta r\,F_c\,D_{d}(s_c)}{4}}\;e_{d}(x_c,r_c)^TG_k,$$

where $F_c=e^{-s_c^2}/\pi^{3/2}$. All four corners carry the same positive weight. Averaging squared corner gradients, instead of squaring an averaged gradient, keeps a checkerboard perturbation visible to the operator. The operator is

$$C_0f=-W^{-1}A^*Aq,\qquad q=F^{-1}f.$$

This is `flux_rows` in [prototype/collision_entropy.py](prototype/collision_entropy.py). With several bath species $b$, each contributes its own rows $A_b$ with its rate and thermal-speed ratio, and $C_0=-W^{-1}\sum_bA_b^*A_bF^{-1}$. Each row touches only the nodes of one rectangle, so $W^{-1}A^*AF^{-1}$ couples each node to its eight neighbours and fits the solver's nine velocity shifts. [prototype/collision_packed.py](prototype/collision_packed.py) packs it so the production `collision_term` applies it unchanged.

### 4.3 The work identity

Since $F$ is real and diagonal, $f^*F^{-1}=q^*$, and

$$\langle f,C_0f\rangle_H=f^*WF^{-1}\left(-W^{-1}A^*Aq\right)=-q^*A^*Aq=-\lVert Aq\rVert^2.$$

The quadratic form is real, $HC_0=-F^{-1}A^*AF^{-1}$ is Hermitian, and $C_0$ is self-adjoint and negative semidefinite in $H$ for complex perturbations on the full discrete velocity space. Only positivity of the row weights is used, so the identity holds for either cutoff closure and does not depend on how accurately $A$ approximates the continuum.

### 4.4 Cutoff closures, axis and density

Closed cutoff: rows exist only for rectangles inside the grid. This is a natural zero-flux closure. Every row is a difference, so $A\mathbf 1=0$. Hence $C_0F=-W^{-1}A^*A\mathbf 1=0$, and $\mathbf 1^*WC_0f=-(A\mathbf 1)^*Aq=0$, so the discrete density is conserved for every input.

Open cutoff: one layer of rectangles is added beyond the two $x$ ends and the outer $r$ end, with prescribed $q=0$ at the exterior nodes. Then $A\mathbf 1\neq0$ in the boundary layer, density can be lost, and $F$ is not a null vector. The identity of Section 4.3 still holds.

Axis: with $r_0=\Delta r/2$, the rectangle below the first row would have midpoint $r_c=0$ and weight zero, so omitting it changes nothing.

### 4.5 What the pitch rows annihilate

For $q=s^2$ the edge differences are exact: $(x_{i+1}^2-x_i^2)/\Delta x=2x_c$ and $(r_{j+1}^2-r_j^2)/\Delta r=2r_c$, the same at every corner. So $G_ks^2=(2x_c,2r_c)$ and $e_\theta^TG_ks^2=0$. Together with $A\mathbf 1=0$, the closed-grid pitch operator annihilates $q\in\operatorname{span}\{1,s^2\}$ exactly, matching the continuum on these two functions.

The continuum Lorentz operator annihilates every isotropic $q=g(s^2)$. The discrete one does not. For $q=s^4$ the same edge-difference algebra gives, at corner $(\alpha,\beta)$,

$$e_\theta^TG_ks^4=\frac{4x_cr_c}{s_c}\left[(1-2\alpha)\,x_c\Delta x-(1-2\beta)\,r_c\Delta r\right].$$

The cross term cancels in the sum over the four corners, so the closed-grid pitch work on $q=s^4$ is

$$\langle f,C_0f\rangle_H=-\sum_c 2\pi r_c\,\Delta x\,\Delta r\,F_c\,D_{\theta\theta}(s_c)\,\frac{16x_c^2r_c^2}{s_c^2}\left(x_c^2\Delta x^2+r_c^2\Delta r^2\right),$$

which is strictly negative and $O(\Delta^2)$. This closed form agrees with $-\lVert As^4\rVert^2$ from `flux_rows` to $2\times10^{-15}$ relative on the 64 x 32 S2 grid. The operator therefore damps a physical invariant at finite resolution, at a rate that falls by four per grid doubling. Measurements are in [results.md](results.md#2-local-velocity-space-checks) and Section 7.

## 5. Native Xu restoration

### 5.1 Projection form

The native restoration acts on the self-collision output only (GKW `selfcollcon`). With $m_1=xF$ and $m_2=(s^2-\bar E)F$, where $\bar E=\sum Ws^2F/\sum WF$, the native weights (`_precompute_conservation`) give

$$C_{\rm X}f=(I-P)\,C_0^{\rm self}f+\sum_{b\neq{\rm self}}C_0^{b}f,\qquad Pg=\frac{m_1\langle m_1,g\rangle_H}{\langle m_1,m_1\rangle_H}+\frac{m_2\langle s^2F,g\rangle_H}{\langle m_2,m_2\rangle_H}.$$

Here $\langle m_1,g\rangle_H=\sum Wxg$ is the momentum moment and $\langle s^2F,g\rangle_H=\sum Ws^2g$ the energy moment. On an $x$ grid symmetric about zero, $m_1$ and $m_2$ are $H$-orthogonal by parity. Since $\langle m_2,g\rangle_H=\langle s^2F,g\rangle_H-\bar E\,\mathbf 1^*Wg$, $P$ is the $H$-orthogonal projection onto $\operatorname{span}\{m_1,m_2\}$ whenever its input has zero density moment, as the closed-grid self output does. On the open grid the energy term is an oblique correction. The momentum term is used alone when only momentum restoration is enabled (C1).

### 5.2 What is preserved

The momentum and energy moments of $(I-P)C_0^{\rm self}f$ vanish exactly for every $f$. The density moment is unchanged, because $\mathbf 1^*Wm_1=\mathbf 1^*Wm_2=0$. The restoration uses the native weights unchanged, so it restores the same moments with the same Maxwellian-polynomial shapes as in production; only the bare operator it acts on differs. Bath terms are not restored, so with an electron background the total ion momentum is not conserved, as in the native operator.

### 5.3 The restored operator cannot be dissipative for every input

Take self-collisions only, with momentum restoration. Momentum conservation for every input gives $C_{\rm X}^\dagger m_1=0$, hence $\langle m_1,C_{\rm X}m_1\rangle_H=0$. By the argument of Section 3.2,

$$\operatorname{Re}\langle m_1+\lambda C_{\rm X}m_1,\;C_{\rm X}(m_1+\lambda C_{\rm X}m_1)\rangle_H=\lambda\lVert C_{\rm X}m_1\rVert_H^2+O(\lambda^2)>0$$

for small $\lambda>0$ whenever $C_{\rm X}m_1\neq0$. In the continuum, pitch scattering gives $C_0m_1=-\nu_D(s)m_1$ with a speed-dependent deflection rate $\nu_D$, so $C_{\rm X}m_1=-(I-P)(\nu_Dm_1)\neq0$. The target model itself therefore admits positive instantaneous work for some inputs. Requiring nonpositive work from the assembled Xu operator would reject it. The repair claims the negative-square identity for the bare operator only.

An earlier variant restored along $-C_0m_1$ instead of $m_1$. Since $-C_0m_1\to\nu_D(s)m_1$, that shape differs from $m_1$ and changes the continuum model. It is not used.

## 6. Coupling to fields

When the potential responds to $f$, the electrostatic free energy is not $\tfrac12\lVert f\rVert_H^2$. Its gradient is the nonadiabatic distribution

$$h=f+\frac{Z}{T}FJ_0\phi[f],$$

with charge number $Z$, temperature $T$, gyroaverage $J_0$ (a function of $r$ at fixed wavenumber) and potential $\phi[f]$ from the field solve. The collision contribution to the free-energy rate pairs $C_0f$ with $h$:

$$\operatorname{Re}\langle h,C_0f\rangle_H=-\lVert Aq\rVert^2-\frac{Z}{T}\operatorname{Re}\left[(J_0\phi)^*A^*Aq\right].$$

The second term has no sign. It vanishes when $J_0\phi$ is constant over the velocity grid and the cutoff is closed, since then $A(J_0\phi)=0$. It is carried by the $r$ dependence of $J_0$ and by open-cutoff rows. The negative-square proof therefore covers collisions in the kinetic norm only. The archived follow-on measured a positive maximum rate from this cross term ([results.md](results.md#6-withdrawn-follow-on-and-two-findings)).

Two constructions remove the cross term. Neither has been validated in this prototype, and both change what the collision operator acts on, so either needs its own model check against GKW.

1. Apply the stencil to $h$: $C_hf=-W^{-1}A^*AF^{-1}h$. Then $\operatorname{Re}\langle h,C_hf\rangle_H=-\lVert AF^{-1}h\rVert^2$. CGYRO's implicit collision step also acts on $h$. This needs only the potential already computed at each stage.
2. Write the free energy as $\tfrac12\langle f,Kf\rangle_H$ with $h=Kf$, assuming $K$ is $H$-self-adjoint and positive definite. Then $C_K=K^{-1}C_0$ gives $\operatorname{Re}\langle Kf,K^{-1}C_0f\rangle_H=\operatorname{Re}\langle f,C_0f\rangle_H=-\lVert Aq\rVert^2$. This needs an extra field solve per application.

## 7. Open gaps

- **Unequal-temperature baths.** The identity $\eta=2sD_{vv}$ and the flux form in the target metric $F^{-1}$ assume equal temperatures. A bath at a different temperature relaxes toward its own Maxwellian, so $C_0F=0$ is the wrong target. `packed_coefficients` raises an error for these decks. A dissipative form for this case is not derived.
- **Separate radial diffusion and friction.** The flux form couples speed diffusion and friction into one square. The native switches can enable either alone; the prototype requires both or neither. A friction-only or diffusion-only operator is not covered.
- **Field-coupled work.** Section 6. The cross term is measured on one archived 16 x 8 deck; the two constructions that remove it are untested.
- **Isotropic invariant at finite resolution.** Section 4.5. The closed pitch operator annihilates only $1$ and $s^2$ among isotropic functions. The archived matrix audit found exactly two numerical null directions on 16 x 8 and 32 x 16. The spurious damping is second order but large on coarse velocity grids. Whether it matters for benchmark observables is not measured.
- **C1 late regrowth.** Both the native and the repaired stencil show a slow rise of the kinetic norm after $\nu t\approx2.3$ while the potential amplitude keeps falling ([results.md](results.md#5-late-time-regrowth)). The traces do not distinguish a growing eigenmode from a transient approaching a residual, and the responsible term (bare collisions, restoration, streaming and drifts, numerical damping or field response) is not identified.
- **Unaudited grids.** The prototype assumes uniform $x$ and $r$ spacing with $r_0=\Delta r/2$ and the adiabatic-electron equal-temperature ion decks of PR 43.
