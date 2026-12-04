# Issue 201: derivations

This document collects the discrete free-energy framework behind the issue 201 corrections, the derivations of the parallel damping correction, the orbit correction and the zonal stationary-moment constraint, and the assumptions under which each holds. Measurements are in [results.md](results.md). The corrections exist only in the investigation prototypes ([prototype/](prototype/)), drivers ([scripts/](scripts/)) and tests ([tests/](tests/)). The production solver still uses the native operators.

Status words used below:

- **proven**: the algebra is complete under the stated assumptions.
- **proven and tested**: in addition, a test or driver assertion checks the identity to roundoff on the stated configuration.
- **tested only**: numerical evidence, no derivation.
- **open**: neither.

## 1. Scope and status

| Result | Statement | Assumptions | Status | Prototype |
|---|---|---|---|---|
| Free-energy identity | $\dot W=\mathrm{Re}\langle h,\dot g\rangle_{\bar M}$ for any RHS, with $h=f+F_Z\psi$ | any geometry; kinetic species, adiabatic electrons through the field operator; $\phi$ and $A_\parallel$ (with $B_\parallel$: derived only); symmetric $v_\parallel$ grid, Ampère skin quadrature equal to the $g$-to-$f$ quadrature; any boundary (the identity is pointwise in $s$); linear field equations; continuous time | proven and tested for $\phi,A_\parallel$; proven, not tested, with $B_\parallel$ | checkpoint budget in [scripts/centered_square_3559.py](scripts/centered_square_3559.py) |
| Damping cross-term mechanism | native damping work $=\mathrm{Re}\langle f,\mathcal D f\rangle_{\bar M}+\mathrm{Re}(\phi^*\rho\mathcal D f)$; the second term drives the 3559 fast mode | split: same as above; drive: deck 3559 (circular, kinetic electrons, $\phi+A_\parallel$, open three-turn chain, linear); harmonic estimate: frozen centered coefficients | split proven; drive of 3559 tested only | [scripts/centered_square_3559.py](scripts/centered_square_3559.py) |
| $K^{-1}D_0$ dissipation identity | $\mathrm{Re}\langle Kf,K^{-1}D_0f\rangle_{\bar M}=-\lVert\Delta f\rVert_\Xi^2$ for every $f$ | geometry-general in form; $K$ must be the actual $f\to h$ map, self-adjoint and positive in $M$; $\Delta$ over triples inside the chain or wrapped through the connection; applied on every row (with native end rows: only for zero end amplitudes); $\phi$ and $A_\parallel$; linear; continuous time | proven and tested (3559, local $\phi$-only $K$) | [prototype/damping.py](prototype/damping.py) |
| $L/(L+S)$ special case | for a local $\phi$-only field solve, $K^{-1}$ multiplies the charge moment of any update by $\tau=L/(L+S)$ in each cell; on a constant periodic grid $D_0$ is the native centered fourth difference | local quasineutrality (no flux-surface average, no $B_\parallel$ coupling); constant coefficients and periodic line for the second statement | proven and tested (periodic E1 slab replay) | `inverse_weight` in [prototype/damping.py](prototype/damping.py) |
| Closed-line orbit skew correction | $\mathrm{Re}\,h^*\bar M(\mathcal O-S_M)h=0$ for every $h$ | periodic or phase-connected single linear chain; $\phi$ ($A_\parallel$ enters through $f$), no $B_\parallel$ term in $\mathcal O$; any field inverse inside the adjoint; centered fourth-order stencils, zero exterior in $v_\parallel$; continuous time | proven and tested | [prototype/orbit.py](prototype/orbit.py) |
| Open-line characteristic identity | $\mathrm{Re}\,h^*\bar M\mathcal Lh=-\tfrac12\sum_b z_b^*\lvert\Lambda_b\rvert z_b$ | one open nonzonal linear chain ($n_{k_x}=n_{k_y}=1$, at least five cells); local field solve with $\phi$, $A_\parallel$, $B_\parallel$; separable streaming $U=\bar U(s)V$; uniform cell-centered grid; zero incoming characteristic data; zero flux at the $v_\parallel$ cutoff; continuous time | proven and tested | [prototype/open_orbit.py](prototype/open_orbit.py) |
| Circular zonal moment | one stationary column per nonzero radial harmonic; the constrained transport and the constrained curvature damping annihilate it and conserve its dual moment; the damping keeps the maximal loss | $k_y=0$; electrostatic; adiabatic electrons with flux-surface average; circular surface (Miller, unit elongation, zero triangularity); periodic line; linear; continuous time; collisionless baseline | null identities and maximality proven; moment conservation and residual tested | [prototype/zonal_moment.py](prototype/zonal_moment.py), [scripts/zonal_reference.py](scripts/zonal_reference.py) |
| Shaped zonal moment | the same construction with the radial excursion $C_rv_\parallel/B$ from axisymmetry | as above, on up-down symmetric single-well Miller surfaces (tested: elongation 1 to 3, zero triangularity) | construction derived; tested on five elongations and by orbit integration | [prototype/zonal_moment.py](prototype/zonal_moment.py), [tests/test_shaped_zonal_moment.py](tests/test_shaped_zonal_moment.py) |

## 2. Discrete system and free energy

### 2.1 Notation

Each symbol below has one meaning in this document. The sources use some of these letters for other objects; the last bullet lists the renamings.

- Species index $\sigma$ (dropped where clear), with charge $Z$, temperature $T$, density $n$. Parallel coordinate $s$ on a uniform cell-centered grid with spacing $\Delta s$ and cells $j=0,\dots,N_s-1$. Velocity coordinates $v_\parallel$ and $\mu$.
- $g$: the evolved mixed distribution. $f$: the physical gyrocenter distribution. $h$: the energy conjugate of $g$.
- $F_M$: Maxwellian. $F_Z=(Z/T)F_M$. $J_0$: gyroaverage of $\phi$; $J_B$: the $B_\parallel$ gyroaverage factor (`bpar_chi_factor`). $\psi=J_0\phi+J_BB_\parallel$. $u=F_ZJ_0$: the charge response to a unit potential.
- $M$: the diagonal positive kinetic quadrature in each cell. In the prototypes $M=n_\sigma T_\sigma\,w_{v_\parallel}w_\mu/(\lvert b_s\rvert F_M)$, where $b_s=$ `ffun` $=\mathbf b\cdot\nabla s$ and $w_{v_\parallel},w_\mu$ are the velocity weights. $N$: the diagonal spatial quadrature ($\Delta s$ on closed lines; summation-by-parts weights on open lines, §5.3). $\bar M=NM$. $\langle a,b\rangle_X=a^*Xb$ and $\lVert a\rVert_X^2=\langle a,a\rangle_X$.
- $\rho$: the gyroaveraged charge row of the field solve (`phi_weight`). It is the $M$-moment of $u$ up to a positive factor per cell, which we absorb into $L$, so $\rho x=u^*Mx$. $L>0$: the polarization diagonal ($-$`phi_diag`). $S=\rho u$. $\tau=L/(L+S)$ and $r=1/\tau=1+S/L$.
- $A_\parallel=c_A^*g$ (Ampère in $g$ form) and $f=g+w_AA_\parallel$ ($w_A=$ `g2f_factor` $\propto v_\parallel J_0F_M$). On the symmetric $v_\parallel$ grid $\rho w_A=0$.
- $K$: the map $f\mapsto h$. $\mathcal A=I+w_Ac_A^*$: the map $g\mapsto f$. $H=K\mathcal A$: the map $g\mapsto h$.
- $U$: the signed streaming coefficient (`upar` $=-b_s v_{\rm th}v_\parallel$), in the RHS convention $\dot g=U\partial_sh+\cdots$. $u_{\rm trap}$: the mirror coefficient (`utrap`). $c_E$: the signed Term VII coefficient (`term7_fac` $=UF_Z$).
- $\Delta$: undivided second difference over three-cell intervals. $\kappa=\texttt{disp\_par}\,\lvert\texttt{dum2\_par}\rvert/(12\Delta s)$. $\Xi=M\kappa$ sampled at the interval center. $D_0=-M^{-1}\Delta^*\Xi\Delta$.
- $D_s$, $D_v$: centered fourth-order first differences in $s$ and $v_\parallel$. $D_N$: the summation-by-parts derivative of §5.3.
- Renamings relative to the sources: the sources write $B$ for $\Delta$, $J$ for $\Xi$ (and also $J$ for $\bar M$), $t$ for $\tau$, $T$ for the orbit operator $\mathcal O$, $L$ for the open-line orbit operator $\mathcal L$, $S_b$ for the characteristic map $\chi_b$, $T_b$ for the face energy matrix $\mathcal E_b$, $C$ for the scaling $\Sigma$, $F$ for $F_Z$, $b$ for both $w_A$ and the zonal column $\eta$, and $G$ for $\mathcal G$. $B$ below is only the magnetic field strength.

### 2.2 Field solve

The field equations are those of the solver ([MATH.md §2 at 02b1ace](https://github.com/gerkone/gyaradax/blob/02b1ace/investigations/issue-201/MATH.md)). Quasineutrality on a nonzonal harmonic with kinetic electrons is local in $s$: $L\phi=\rho f$. On the zonal harmonic with adiabatic electrons the electron response involves $\phi-\langle\phi\rangle_{\rm FS}$, which couples all cells of the surface. Ampère's law in $f$ form is $k_\perp^2A_\parallel=\beta\sum_\sigma Zn v_R\int J_0v_\parallel f$; the solver evaluates it in $g$ form with a skin term whose quadrature equals that of $w_A$, so both forms agree exactly. With $B_\parallel$, quasineutrality and the $B_\parallel$ equation are solved as a $2\times2$ system in each cell.

On the nonzonal harmonic with $\phi$ only, $Kf=f+u\rho f/L$, so $K=I+(r-1)P$ with $P=e\rho$ and $e=u/S$. $P$ is the $M$-orthogonal projection onto $u$ in each cell. With $B_\parallel$, $K=I+F_ZJ_0q^*+F_ZJ_Br^*$, where $q^*,r^*$ are the rows after the coupled solve. In all cases $H=K\mathcal A$, and $\bar MH$ is self-adjoint and positive. [prototype/open_orbit.py](prototype/open_orbit.py) checks this per cell (`_energy_factors`): in the coordinates $M^{1/2}g$ the charge and current responses have eigenvalues $1+S/L$ and $k_\perp^2/\texttt{apar\_diag}$, and all other eigenvalues equal one.

### 2.3 The free-energy identity

Define, per binormal harmonic,

$$
W=\tfrac12\lVert f\rVert_{\bar M}^2+\tfrac12\mathrm{Re}(\phi^*\rho f)+\tfrac12\mathrm{Re}(A_\parallel^*j_f),\qquad j_f=2\sum_\sigma Zn v_R\int J_0v_\parallel f=\frac{2k_\perp^2}{\beta}A_\parallel ,
$$

with spatial sums implied. Each term is nonnegative ($\rho f=L\phi$). Equivalently $W=\tfrac12g^*\bar MHg$. For any $\dot g$,

$$
\dot W=\mathrm{Re}\langle h,\dot g\rangle_{\bar M},\qquad h=f+F_Z\psi .
$$

Proof sketch ([MATH.md §10](https://github.com/gerkone/gyaradax/blob/02b1ace/investigations/issue-201/MATH.md)): $\dot W=\mathrm{Re}\langle f,\dot f\rangle_{\bar M}+L\,\mathrm{Re}(\phi^*\dot\phi)+(2k_\perp^2/\beta)\mathrm{Re}(A_\parallel^*\dot A_\parallel)$. Substitute $\dot f=\dot g+w_A\dot A_\parallel$. The two $\dot A_\parallel$ terms cancel because $\langle f,w_A\rangle_{\bar M}$ is the negative conjugate of the current moment in the same normalization. Quasineutrality gives $L\dot\phi=\rho\dot f=\rho\dot g$ by parity. Hence $\dot W=\mathrm{Re}\langle f,\dot g\rangle_{\bar M}+\mathrm{Re}\langle u\phi,\dot g\rangle_{\bar M}$. With $B_\parallel$, $W$ gains the $B_\parallel$ energy, $h$ gains $F_ZJ_BB_\parallel$, and the same algebra applies; this extension is derived but not checked numerically.

For an eigenmode $g=e^{\lambda t}g_0$, $\dot W=2\mathrm{Re}(\lambda)W$, so the per-term contributions $\mathrm{Re}\langle h,\mathcal T_ig\rangle_{\bar M}/(2W)$ of the RHS terms $\mathcal T_i$ sum to $\mathrm{Re}\lambda$. This sum closes to $10^{-11}$ on eigenvectors, and the checkpoint budget in [scripts/centered_square_3559.py](scripts/centered_square_3559.py) asserts it against independently differentiated kinetic, polarization and magnetic energies.

### 2.4 Work of a dissipation

For a term $\dot g=\mathcal Df$,

$$
\mathrm{Re}\langle h,\mathcal Df\rangle_{\bar M}=\mathrm{Re}\langle f,\mathcal Df\rangle_{\bar M}+\mathrm{Re}(\phi^*\rho_{\mathcal D}),\qquad \rho_{\mathcal D}=\rho\mathcal Df .
$$

The first term is the intended damping. It is nonpositive when $\mathcal D$ is self-adjoint and negative semidefinite in $\bar M$. The second is the work of the charge that the dissipation creates and has no sign. The current moment of $\mathcal Df$ does not enter, since its effects on $A_\parallel$ and on $f$ cancel inside $W$. With $B_\parallel$ there is an additional term $\mathrm{Re}(B_\parallel^*m_{\mathcal D})$, where $m_{\mathcal D}$ is the moment of $\mathcal Df$ that sources $B_\parallel$ (the perpendicular-pressure moment with the $B_\parallel$ gyroaverage). That term is derived, not tested, and no prototype removes it.

## 3. Why native parallel damping drives issue 201

**Species rate mismatch.** Freeze the centered coefficients. The native fourth difference contributes $-\nu_\sigma f_\sigma$ on a parallel harmonic of wavenumber $k$, with $\nu_\sigma=16a_\sigma\sin^4(k\Delta s/2)/(12\Delta s)$ and $a_\sigma=\texttt{disp\_par}\,\lvert\texttt{dum2\_par}_\sigma\rvert$. The coefficient carries the species thermal speed: on deck 3559 the electron damping speed is 57.49 times the ion speed. If ion and electron gyroaveraged charges start at $+c$ and $-c$, the damping creates charge at rate $(\nu_e-\nu_i)c$, and quasineutrality turns it into $\dot\phi_{\mathcal D}=(\nu_e-\nu_i)c/L$. At the alternating grid mode the centered first derivative vanishes while the fourth difference is maximal, so streaming does not cancel this charge.

**Weak polarization amplification.** $L$ scales as $k_\perp^2\rho_{\rm th}^2$. On low-$k_y$ chains at finite $\theta_0$ it is smallest near the $k_\perp$ minimum. At fixed $k$, $\nu_\sigma=\kappa_\sigma k^4\Delta s^3+O(\Delta s^5)$ with species-dependent $\kappa_\sigma$, so even a smooth, charge-neutral state incurs a potential truncation error proportional to $\Delta s^3/L$. The charge error converges at fixed polarization, but its field effect is not uniform as $L\to0$. This is a necessary condition on any artificial damping that is meant to be uniformly accurate; it does not predict an eigenvalue. $A_\parallel$ enables the mode without driving it: below a threshold $\beta$ the electrons cancel the charge by streaming, and above it the skin term dominates $k_\perp^2$ at the minimum. Projections that remove only the current moment leave the mode unchanged.

**Harmonic estimate in the weak-polarization limit.** In the uniform E1 slab ([e1-weak-polarization.md at 02b1ace](https://github.com/gerkone/gyaradax/blob/02b1ace/investigations/issue-201/e1-weak-polarization.md)) take $x=k_\perp^2\to0$ at fixed $\beta$ and grid, so $L=O(x)$ while the Alfvén frequency stays finite. With $\bar\nu=\sum_\sigma W_\sigma\nu_\sigma/S$ and $W_\sigma=e^{-b_\sigma}I_0(b_\sigma)$, the charge sink entering the potential equation is $\sum_\sigma\nu_\sigma p_\sigma$ (native), $\tau\sum_\sigma\nu_\sigma p_\sigma+(1-\tau)\bar\nu\ell$ (retention of $\tau$ on the neutral-to-charge block only) and $\tau\sum_\sigma\nu_\sigma p_\sigma$ (the whole charge output scaled by $\tau$, i.e. $K^{-1}$). Here $p_\sigma$ is the species charge per unit $x$ and $\ell=L/x$. The artificial sink on the charge is $O(x)$, but quasineutrality divides it by $L=O(x)$. The limiting damping is therefore finite in the first two cases (about $-\nu_e/2$ and exactly $-\bar\nu/2$) and zero in the third. [scripts/e1_slab_pole.py](scripts/e1_slab_pole.py) solves these pole equations.

**Measured drive.** On the 3559 fast eigenmode at 32 points per turn the damping contributes $-0.345$ through kinetic work and $+2.639$ through electric work, out of a total growth of $+2.607$ in GKW units. Adjoint sensitivities localize the response to the four weakest-polarization cells. The same charge drives a mode on a closed loop with no ends and no gradients, so open ends are not the cause. Numbers and controls: [results.md](results.md).

**CGYRO's projection as the contrast.** CGYRO (since eb8884c1) applies $-\texttt{UP\_THETA}\lvert\omega_{\rm stream}\rvert(I-P_n-P_j)$ to the upwind filter (`uderiv`) of $\lvert\xi\rvert vf/F_M$, where $P_n$ and $P_j$ project out the $J_0$ density and $J_0v_\parallel$ current per species at every $\theta$. Then $\rho_{\mathcal D}=0$ and the dissipation does no field work by construction. The CGYRO paper argues for this form by accuracy at low $k_\perp\rho_s$ and finite $\beta$, not by energy. The gyaradax analogues that remove the dissipation charge at every point (F1, F2, §9) suppressed issue 201 but overdamped kinetic nonlinear decks, because 30 to 70% of the direct damping of resolved physical modes returns as electron field work. The correction of §4 keeps the field work but makes the total work a negative square.

## 4. Damping correction

### 4.1 Construction

For cells $j$ and a velocity vector $f_j$, $(\Delta f)_j=f_{j-1}-2f_j+f_{j+1}$ is evaluated on every three-cell interval lying inside the chain (internal triples), or on every interval with the end values continued through the phase connection on a cyclic chain. $\Xi_j=M_j\kappa_j$ is sampled at the interval center. The raw kinetic damping is

$$
d=D_0f=-M^{-1}\Delta^*\Xi\Delta f,
$$

and the update added to $\dot g$ is $K^{-1}d$. With $q_j=\Xi_j(\Delta f)_j$ the raw update in each cell is $M_jd_j=-q_{j-1}+2q_j-q_{j+1}$. With internal triples, $q$ vanishes at the two outermost cells, so $M_0d_0=-q_1$ and $M_1d_1=2q_1-q_2$ (reflected at the right end). These four rows annihilate a locally affine $f$.

### 4.2 The dissipation identity

$K$ is self-adjoint in $M$ and $h=Kf$. For every $f$,

$$
\mathrm{Re}\langle Kf,K^{-1}D_0f\rangle_M=\mathrm{Re}\langle f,D_0f\rangle_M=-\lVert\Delta f\rVert_\Xi^2 .
$$

On a uniform grid $N=\Delta s\,I$, so $\bar M$ and $M$ differ by a common factor. The first equality uses $K^*M=MK$; the second is summation by parts of $\Delta^*\Xi\Delta$, exact for internal or wrapped triples. By §2.4 the kinetic and electric parts of this work can each have either sign; only their sum is fixed. $A_\parallel$ needs no separate treatment, since $h=Kf$ with $f$ the physical distribution and the current moment does not enter $\dot W$.

The same operator follows from a variational argument ([skew-orbit.md, "Deriving a single dissipation form", at 02b1ace](https://github.com/gerkone/gyaradax/blob/02b1ace/investigations/issue-201/skew-orbit.md)). Take the energy $W=\tfrac12g^*\mathcal Gg$ with $\mathcal G=\bar MK\mathcal A=\mathcal A^*\bar MK$, a curvature penalty $\lVert\Delta f\rVert_\Xi^2$ and a set of protected stationary states (none on a nonzonal harmonic, §6 on the zonal one). The artificial term that is self-adjoint in the free energy and whose loss is the given penalty is $-\mathcal G^{-1}\mathcal A^*\Delta^*\Xi\Delta\mathcal A$. Since $\mathcal G^{-1}\mathcal A^*=K^{-1}\bar M^{-1}$, its action is $\dot g=K^{-1}d$ with $d$ the raw kinetic damping of $f$. The last operation is always the inverse of the free-energy weight; there is no projection after it.

A second reading: $K^{-1}d$ is the unique update $\mathcal D$ with $\mathcal D+u\dot\phi_{\mathcal D}=d$, i.e. whose $h$-update equals the raw damping. Quasineutrality alone ($L\dot\phi_{\mathcal D}=\rho\mathcal D$) selects neither this factor nor a boundary flux. The identity of §4.2 is what fixes it.

### 4.3 The $L/(L+S)$ special case

With the local $\phi$-only solve, $K=I+(r-1)P$ and $K^{-1}=I-(1-\tau)P$. Then

$$
K^{-1}d=d-u\frac{\rho d}{L+S},\qquad \rho K^{-1}d=\tau\,\rho d,\qquad \dot\phi_{\mathcal D}=\frac{\rho d}{L+S}.
$$

So $K^{-1}$ multiplies the **entire** charge moment of the update by $\tau=L/(L+S)$ in each cell. This holds for any local solve, including variable geometry along $s$, with the actual $L$ and $S$ of each cell. On a constant-coefficient periodic grid, in addition, $D_0=\kappa(-1,4,-6,4,-1)$ coincides with the native centered fourth difference. Only there is the correction "the native stencil with its charge output scaled by $\tau$". The periodic E1 slab replay confirms this equivalence: the charge-row operator and the square give field traces that agree to $2.5\times10^{-13}$ of peak amplitude.

When the field solve is not local (zonal adiabatic electrons, or $B_\parallel$ coupling), $K^{-1}$ is not a per-cell scalar on the charge. The identity of §4.2 still holds with the actual $K$.

### 4.4 Relation to the earlier charge corrections

All three earlier corrections act on a native stencil $\mathcal D$ and differ in which block of $\mathcal D$ the factor touches.

| Form | Operator | Work property |
|---|---|---|
| minimum-norm neutral correction | $\mathcal D-P\mathcal D(I-P)$ | neutral inputs create no charge; for frozen periodic coefficients the work is $-\lVert Y+X/2\rVert^2-(r-\tfrac14)\lVert X\rVert^2\le0$ with $X=\Gamma_k^{1/2}Pf$, $Y=\Gamma_k^{1/2}(I-P)f$ for the damping multiplier $\Gamma_k\ge0$ of a parallel harmonic; variable geometry and ends outside the proof |
| $1/r$ retention | $\mathcal D-(1-\tau)P\mathcal D(I-P)$ | for frozen self-adjoint $\mathcal D\preceq0$, $K\mathcal D_{1/r}=\mathcal D+(r-1)P\mathcal DP\preceq0$; the assembled 3559 operator admits positive work ($+0.22966$ in units of $2W$) on a state that vanishes on the four end cells |
| entire charge row on the native stencil | $\mathcal D-(1-\tau)P\mathcal D=K^{-1}\mathcal D$ | work $=\mathrm{Re}\langle f,\mathcal Df\rangle_M$, sign-definite only if $\mathcal D$ is self-adjoint and nonpositive in $M$; the native stencil is not in variable geometry ($+2.1\times10^{-4}$ on a zero-end witness) |
| current correction | $K^{-1}D_0$ | $-\lVert\Delta f\rVert_\Xi^2$ for every state (§4.2) |

The minimum-norm form removes the charge that $\mathcal D$ creates from neutral inputs ($-e\rho\mathcal D(I-P)f$ is the smallest correction with that charge). The $1/r$ retention keeps the fraction $\tau$ of that block. Neither touches the charge-to-charge block, which the E1 limit of §3 shows to be responsible for the residual damping floor. $K^{-1}D_0$ scales the whole charge output and replaces the native stencil by a negative square, which removes both defects.

### 4.5 What is general, what the prototypes implement, and the boundary gap

**(a) Generality of the form.** The operator $K^{-1}D_0$ and its identity use only three ingredients: the full geometric quadrature $M$, the actual field operator $K$ (the map $f\to h$ of the solver), and the curvature $\Delta$ along the actual chain. None of these assumes circular geometry, constant coefficients or a periodic line. The form is therefore geometry-general. What is **not** established in general is listed in §8: validation of $K^{-1}$ with a nonlocal or $B_\parallel$-coupled $K$ on nonzonal harmonics, shaped nonzonal geometry, and an end closure.

**(b) What the prototypes implement.** All prototypes compute $D_0$ with `scalar_square` and the local $K^{-1}$ with `inverse_weight` ([prototype/damping.py](prototype/damping.py)), using the actual $L$ and $S$ of each cell, not a uniform-grid factor. The zonal driver uses its own nonlocal inverse.

| Driver | Rows with $K^{-1}D_0$ | Triples | $K$ | End rows |
|---|---|---|---|---|
| [scripts/centered_square_3559.py](scripts/centered_square_3559.py) (restart `centered-square`, `open-flux`; budgets) | centered (stencil class 2) | internal | local, $\phi$ only | native damping |
| [scripts/waltz_orbit.py](scripts/waltz_orbit.py) | centered | internal | local, $\phi$ only | native damping |
| [scripts/strong_drive_kbm.py](scripts/strong_drive_kbm.py) | centered | internal | Poisson row **before** $B_\parallel$ elimination on a deck with $B_\parallel$ on | native damping |
| [scripts/benchmark_3559.py](scripts/benchmark_3559.py), cyclic | all | wrapped with phase $z$ | local, $\phi$ only | none (closed) |
| [scripts/benchmark_3559.py](scripts/benchmark_3559.py), `--closure open` | all | internal | local, $\phi$ only | square rows (whole chain) |
| [scripts/zonal_reference.py](scripts/zonal_reference.py) | all | periodic | nonlocal adiabatic solve (`potential_from_h`) | none (closed) |

Two consequences follow from the code. In the strong-drive driver $K$ is not the $f\to h$ map of that deck, so §4.2 does not apply there as stated. The open-chain drivers use two different damping end closures: native end rows in the centered-row drivers, and the whole-chain square in `benchmark_3559.py --closure open`.

**(c) The boundary gap.** Write the work of the raw update on an interval cut from a longer chain as

$$
\mathrm{Re}\langle f,d\rangle_M=-\sum_{j=1}^{N_s-2}\lVert(\Delta f)_j\rVert_{\Xi_j}^2+\mathcal P_{\rm left}+\mathcal P_{\rm right},\qquad \mathcal P_{\rm left}=\mathrm{Re}\left[f_0^*(q_0-q_{-1})-(f_1-f_0)^*q_0\right],
$$

with $\mathcal P_{\rm right}$ obtained by reflection. The internal-triple closure sets $q_{-1}=q_0=q_{N_s-1}=q_{N_s}=0$, so both artificial face powers vanish on every state. With native end rows the identity holds only for states that vanish on the four end cells: then $Kf$ also vanishes there (local $K$) and the work equals the whole-square work. For nonzero end amplitudes the bound fails. On deck 3559 the maximal work in the species-response subspace with free ends is $+37.45$ in units of $2W$, of which the native end rows contribute $+36.09$. The whole-chain square gives $-6.908$ on the same witness. The whole-chain square in turn changes the open three-turn slow branch from growing to damped (§8, item 7). An end closure is therefore still needed: the energy argument shows which closures dissipate, but not which one represents the physical exterior. With native end rows, the inflow rows act on a constant trace $f_b$ as $-af_b/\Delta s$ and $+af_b/(12\Delta s)$ ($a=\texttt{disp\_par}\,\lvert\texttt{dum2\_par}\rvert$), while the square gives zero. Two operators with the same interior symbol thus differ by $O(1/\Delta s)$ at the ends, a difference that interior Fourier arguments cannot see.

## 5. Orbit correction

The dissipation-free native scheme is not conservative: separately discretized streaming (centered in $s$ with coefficient $b_s(s)$) and mirror trapping (centered in $v_\parallel$) do not cancel in the discrete free energy, and undriven dissipation-free test grids have many weakly growing grid-scale electron modes ([MATH.md §10](https://github.com/gerkone/gyaradax/blob/02b1ace/investigations/issue-201/MATH.md)). The orbit correction makes streaming, trapping and the parallel field force energy-balanced as one operator.

### 5.1 Continuum motivation

Let $\mathcal V=U\partial_s+u_{\rm trap}\partial_{v_\parallel}$ at fixed $\mu$. The orbit conserves particle energy, so $\mathcal VF_M=0$, and $\partial_{v_\parallel}\psi=0$. Hence the unsplit physical orbit is

$$
\mathcal Vf+UF_Z\partial_s\psi=\mathcal Vh-(\mathcal VF_Z)\psi-F_Zu_{\rm trap}\partial_{v_\parallel}\psi=\mathcal Vh .
$$

If $m$ is the continuous kinetic weight underlying $M$, phase-volume conservation gives $\partial_s(mU)+\partial_{v_\parallel}(mu_{\rm trap})=0$, so integrating $m\mathcal V\lvert h\rvert^2/2$ leaves only the signed spatial face flux (with zero flux through the velocity cutoff). Streaming or trapping alone can have nonzero volume work; only their combination is balanced. The discrete correction therefore acts on the combined orbit operator, with the field inverse inside it.

### 5.2 Closed and phase-connected lines

Write quasineutrality as $P_\phi\phi=Q_\phi f$ on the active harmonics, so $\phi[h]=(P_\phi+Q_\phi u)^{-1}Q_\phi h$ and $f[h]=h-u\phi[h]$. For 3559 this solve is local; on the zonal harmonic $P_\phi$ contains the flux-surface average of the adiabatic electron response and the inverse couples all cells. With the signed native coefficients define

$$
\mathcal Oh=UD_sf[h]+c_ED_s(J_0\phi[h])+u_{\rm trap}D_vf[h],
$$

with $D_s$ wrapping periodically (zonal) or with the phase $z=\exp(-2\pi i\,n_tq)$ over $n_t$ turns (3559 cyclic), and $D_v$ using zero exterior values. The correction subtracts the $\bar M$-symmetric part:

$$
S_M=\tfrac12\left(\mathcal O+\bar M^{-1}\mathcal O^*\bar M\right),\qquad \dot g=A(g)-S_Mh(g),
$$

where $A$ is the native RHS. Then $\mathrm{Re}\,h^*\bar M(\mathcal O-S_M)h=0$ for every $h$. Magnetic drift is not part of $\mathcal O$. The adjoint is taken numerically by `weighted_adjoint` (transpose of the complex-linear map in the diagonal metric), with the full field inverse differentiated ([prototype/orbit.py](prototype/orbit.py)). [tests/test_cyclic_3559.py](tests/test_cyclic_3559.py) checks that the removed work equals the measured work of the production streaming, Term VII and trapping stencils plus the cyclic end rows. The prototype $\mathcal O$ has no $B_\parallel$ term, so the closed-line correction covers $\phi$ (and $A_\parallel$ through $f$) only.

### 5.3 Open lines

Let $\mathcal L$ map $h$ to an update of $g$. With $W=\tfrac12g^*\bar MHg$ the orbit work is $\mathrm{Re}\,h^*\bar M\mathcal Lh$. On a closed line the correction prescribes $\bar M\mathcal L+\mathcal L^*\bar M=0$. On an open line, let $\chi_b h$ extract the characteristic amplitudes $z_b$ at face $b$ and $\Lambda_b$ be their signed speeds. The open-line prescription is

$$
\bar M\mathcal L+\mathcal L^*\bar M=-\sum_b\chi_b^*\lvert\Lambda_b\rvert\chi_b. \tag{1}
$$

Given the skew part of a reference $\mathcal L_0$, the unique operator satisfying (1) is

$$
\mathcal L=\mathcal L_0-\tfrac12(\mathcal L_0+\bar M^{-1}\mathcal L_0^*\bar M)-\tfrac12\bar M^{-1}\sum_b\chi_b^*\lvert\Lambda_b\rvert\chi_b. \tag{2}
$$

Equation (1) leaves the reversible part free. Skewing a one-sided stencil can satisfy (2) and still be inconsistent on outgoing waves, so the reversible part is fixed by a summation-by-parts derivative.

**Field solve and face characteristics.** The local solves give $h=Hg$ with $H=(I+F_ZJ_0q^*+F_ZJ_Br^*)(I+w_Ac_A^*)$, following the actual order of the solve and including the current response. Let $\mathcal E=M^{1/2}HM^{-1/2}$ (Hermitian positive; it equals the identity off the span of a few field columns and moment rows, which the prototype checks per cell). The prototype requires $U=\bar U(s)V$ with $\bar U=\max\lvert U\rvert>0$ per cell and $V$ a constant real signed diagonal. Set $\Sigma=(\bar UM)^{1/2}$ and $x=\Sigma h$. With the linear face trace $t_b=(3/2,-1/2)$ from the two nearest cells, $x_b=t_bx$ and $\mathcal E_b=t_b\mathcal E$ (checked positive definite). Freezing coefficients at the face,

$$
n_b\,\mathcal E_b^{1/2}V\mathcal E_b^{1/2}=Y_b\Lambda_bY_b^*,\qquad \chi_b=Y_b^*\mathcal E_b^{-1/2},\qquad z_b=\chi_bx_b,
$$

with $n_b=-1$ on the left and $+1$ on the right, so $\chi_b^*\Lambda_b\chi_b=n_bV$. Because the RHS carries $+U\partial_sh$, a **positive** $\lambda$ is incoming. Homogeneous incoming data means $(z_b)_{\lambda>0}=0$. These amplitudes mix velocity bins through the field response; a projector based on the sign of each particle velocity acts on different amplitudes.

**Summation-by-parts derivative.** With $N=\Delta s\,\mathrm{diag}(25/24,23/24,1,\dots,1,23/24,25/24)$,

$$
D_N=N^{-1}\Big[Q+\tfrac12\sum_bn_bt_b^*t_b\Big],
$$

where the skew matrix $Q$ has upper diagonals $8/12$ and $-1/12$ and outermost first-neighbor links $10/12$. Then $D_N1=0$, $D_Ns=1$ and $ND_N+D_N^*N=\sum_bn_bt_b^*t_b$. The interior is fourth order and the face rows first order.

**Remainder.** The undamped continuum orbit is $U\partial_sh-U(\partial_sF_Z)\psi+u_{\rm trap}\partial_{v_\parallel}f$. The principal part is split symmetrically, $M^{-1}\Sigma V\partial_s(\Sigma h)=U\partial_sh+\tfrac12M^{-1}\partial_s(MU)h$; the extra real diagonal multiplier drops out of the skew part. The other terms form

$$
Rh=-U(D_NF_Z)\psi[h]+u_{\rm trap}D_vf[h],\qquad R_{\rm skew}=\tfrac12(R-\bar M^{-1}R^*\bar M),
$$

with the local inverse $f[h]=(I+F_ZJ_0q^*+F_ZJ_Br^*)^{-1}h$ inside the adjoint and $D_v$ with zero exterior samples.

**Operator.** With $P_b=\chi_b^*(\Lambda_b)_+\chi_b$,

$$
\mathcal Lh=M^{-1}\Sigma\Big[VD_N(\Sigma h)-N^{-1}\sum_bt_b^*P_bt_b\Sigma h\Big]+R_{\rm skew}h. \tag{3}
$$

**Work identity.** $R_{\rm skew}$ has zero real work. Since $V$ commutes with $D_N$ and $N$, $\mathrm{Re}\,x^*NVD_Nx=\sum_bn_bx_b^*Vx_b/2$, and the face penalty contributes $-\sum_bx_b^*P_bx_b$. Hence

$$
\mathrm{Re}\,h^*\bar M\mathcal Lh=\sum_bz_b^*\big[\Lambda_b/2-(\Lambda_b)_+\big]z_b=-\tfrac12\sum_bz_b^*\lvert\Lambda_b\rvert z_b .
$$

The negative-speed summands are the physical outgoing energy flux. The positive-speed summands are the cost of weakly enforcing zero incoming data on a trace that violates it. On a cyclic connection the face terms cancel and (1) reduces to the closed identity, although the open-line split form uses a different interior stencil in varying geometry. The code is [prototype/open_orbit.py](prototype/open_orbit.py): `_sbp_derivative` is $D_N$, `_incoming_penalty` is $P_b$, `face_losses` returns the two flux terms. [tests/test_open_orbit.py](tests/test_open_orbit.py) checks the identity against an independent generalized eigenproblem on a two-speed slab, on an electromagnetic chain with and without $B_\parallel$, and checks that the replacement removes exactly the native streaming, Term VII, Term X and trapping. A manufactured outgoing profile converges at first order in the strong residual and at second order in the outgoing power.

### 5.4 What "removes all net orbit work" means

On a closed line the corrected orbit does zero net work. That includes any component that represents physical flux through the finite $v_\parallel$ cutoff, which the closed correction removes. On an open line the orbit loses exactly the outgoing characteristic flux on admissible traces and, in addition, the weak incoming penalty on general discrete states. An interior state with zero face traces has zero orbit work. The orbit alone admits no growing eigenmode, and adding magnetic drift of the form $-i\omega_dh$ with real diagonal $\omega_d$ preserves the bound. A cut through a longer chain that receives waves from outside needs incoming data from the exterior, which zero incoming data does not supply.

### 5.5 Assumptions

Both forms assume a single linear chain, continuous time and zero flux at the $v_\parallel$ cutoff. The closed form has been used with a local (3559) and a nonlocal (zonal) field inverse, without $B_\parallel$. The open form requires one open nonzonal harmonic with a local field solve ($\phi$, $A_\parallel$, $B_\parallel$), separable streaming and a uniform cell-centered grid. Linked $k_x$ chains of a nonlinear box are not covered (§8).

## 6. Zonal stationary moment

The collisionless zonal residual is carried by stationary solutions of the orbit dynamics. A discretization that leaks the corresponding moment loses the residual even when its work identities hold. The constraint is applied to both transport and damping on $k_y=0$. Here $g=f$, so $\mathcal G=\bar MK$ with the nonlocal adiabatic $K$.

### 6.1 Stationary column

Let $\mathcal L_o=-b_sv_\parallel\partial_s+\mu BG_m\partial_{v_\parallel}$ be the orbit derivative, with $G_m=$ `gfun`. On the Miller grid $G_m=b_sB'/B$, so $\varepsilon=v_\parallel^2+2\mu B$ is constant along the orbit and $\mathcal L_o(v_\parallel/B)=(v_\parallel^2+\mu B)G_m/B$. Axisymmetry (toroidal canonical momentum) gives a radial excursion $C_rv_\parallel/B$ with a surface constant $C_r$, from $BD^x=C_rG_m$ with the solver's radial drift coefficient $D^x$. The prototype fits $C_r$ and checks this relation over the whole surface. For each $(\varepsilon,\mu)$ set $\delta=k_rC_rv_\parallel/B$. The stationary column in energy-conjugate coordinates is

$$
\eta=F_M\,e^{i\delta}\,\frac{\oint J_0\,e^{-i\delta}\,dt}{\oint dt},\qquad dt=\frac{\lvert ds\rvert}{\lvert b_sv_\parallel\rvert}\propto\frac{B\,\lvert ds\rvert}{\lvert v_\parallel\rvert},
$$

with $J_0=J_0(k_r\sqrt{2\mu g^{xx}/B})$ including the shaped radial metric, and the proportionality using $b_sB=$ const on the Miller grid. Passing orbits keep the sign of $v_\parallel$. A trapped orbit samples both signs between its mirror points, so the average uses $\cos\delta$. The prototype interpolates the even surface profiles in $-\cos(2\pi s)$, finds turning points from $B=\varepsilon/(2\mu)$, and treats $\mu=0$, resting particles and the separatrix separately ([prototype/zonal_moment.py](prototype/zonal_moment.py)). [tests/test_shaped_zonal_moment.py](tests/test_shaped_zonal_moment.py) integrates streaming, mirror force and radial drift through a full orbit for passing and trapped particles in both directions and compares. The circular case is the same code with unit elongation.

The stationary distribution is $\eta_f=K^{-1}\eta$ (the field solve pulls the column back), one per nonzero radial harmonic. Its conserved moment is $\eta^*\bar Mf=\eta_f^*\mathcal Gf$.

### 6.2 Projections

Let $\mathcal C=I-\eta_f(\eta_f^*\mathcal G\eta_f)^{-1}\eta_f^*\mathcal G$, the $\mathcal G$-orthogonal complement projection. Let $\Pi$ be the $\Xi$-orthogonal projection onto $\Delta\eta_f$. The zonal generator is

$$
\dot f=\mathcal C\,(A_{\rm phys}-S_MK)\,\mathcal Cf-K^{-1}M^{-1}\Delta^*\Xi(I-\Pi)\Delta f,
$$

where $A_{\rm phys}$ is the undamped native generator including magnetic drift and $S_M$ is the closed-line correction of §5.2 with the nonlocal inverse.

- Transport: $\mathcal C\eta_f=0$ and $\eta_f^*\mathcal G\mathcal C=0$, so the two-sided projection keeps the stationary state stationary and conserves its moment.
- Damping: $q_c(f)=\min_a\lVert\Delta(f-\eta_fa)\rVert_\Xi^2=\lVert(I-\Pi)\Delta f\rVert_\Xi^2$. Any positive Hermitian form dominated by $\lVert\Delta f\rVert_\Xi^2$ and vanishing on $\eta_f$ satisfies $q(f)=q(f-\eta_fa)\le\lVert\Delta(f-\eta_fa)\rVert_\Xi^2$ for every $a$, so $q\le q_c$: this form keeps the most loss allowed. Requiring self-adjointness in the free energy, the unique update is the displayed damping term. It annihilates $\eta_f$, has zero dual moment, and its work is $-q_c(f)$.

The earlier trial projected the damping on both sides as well ($\mathcal C\mathcal D\mathcal C$). That chooses a different $a$ from the curvature minimizer and in general removes more loss (§9). In [scripts/zonal_reference.py](scripts/zonal_reference.py) `complement` is $\mathcal C$, `constrained_transport` the first term and `constrained_square` the second; the driver asserts on a velocity- and position-dependent probe that each update has zero dual moment and annihilates $\eta_f$.

### 6.3 Assumptions

Electrostatic; adiabatic electrons with flux-surface average; $k_y=0$; periodic line; linear; continuous time. The surface must be up-down symmetric with one monotone magnetic well per half turn, a cell-centered grid over one turn, $b_sB$ constant and $BD^x\propto G_m$ (all asserted in `miller_well`). Tested: circular ($q=1.3$, $\epsilon=0.05$) and the five Z3 elongations 1 to 3 at zero triangularity ($q=1.4$, $\epsilon=0.1$). The constraint concerns the collisionless baseline; physical collisions can relax the flow.

## 7. Combined generator

The three pieces act on different variables and are added to the RHS for $\dot g$:

- the damping acts on the physical $f$ and enters as $K^{-1}D_0f$ (or its constrained form on $k_y=0$);
- the orbit correction acts on $h$: on closed lines $-S_Mh$ is added to the native RHS, which keeps the native orbit stencils and removes only their symmetric part; on open lines the native streaming, Term VII, Term X and trapping are removed (`without_native_orbit`) and $\mathcal Lh$ is added;
- the zonal constraint projects the transport on both sides in $\mathcal G$ and replaces the damping by the constrained square.

Everything else stays native: magnetic drift (Terms II and VIII, which act as $-i\omega_dh$ and do no work), the gradient drive (Term V, the physical source with its own balance), any perpendicular hyperdissipation (zero on these decks) and the native velocity-space dissipation `disp_vp` (nonzero on the strong-drive deck). The decks are collisionless and linear; no driver adds the nonlinear term.

| Configuration | $\dot g$ |
|---|---|
| 3559 cyclic ([scripts/benchmark_3559.py](scripts/benchmark_3559.py) `--skew-orbit`) | native undamped RHS with cyclic end rows $+\,K^{-1}D_0f$ (wrapped triples) $-\,S_Mh$, plus the CGYRO drift substitution $-i(\omega_d^{\rm CGYRO}-\omega_d)h$ and radial upwind on $g$ used only to match the CGYRO benchmark |
| 3559 open ([scripts/benchmark_3559.py](scripts/benchmark_3559.py) `--closure open --skew-orbit`) | native RHS without orbit and damping $+\,K^{-1}D_0f$ (internal triples, all rows) $+\,\mathcal Lh$, plus the same matching terms |
| 3559 restart, Waltz, strong drive (model `open-flux`) | native RHS without orbit; centered rows: undamped $+\,K^{-1}D_0f$; end rows: native damping; $+\,\mathcal Lh$ |
| zonal ([scripts/zonal_reference.py](scripts/zonal_reference.py) `--skew-orbit --orbit-control curvature`) | $\mathcal C(A_{\rm phys}-S_MK)\mathcal Cf-K^{-1}M^{-1}\Delta^*\Xi(I-\Pi)\Delta f$ |

Three caveats on composing the bounds. First, each identity holds in continuous time; RK4 stability is not part of the argument. Second, the radial upwind on $g$ in the CGYRO-matched driver is outside the free-energy argument. Third, `OpenOrbit` uses $\bar M=NM$ with summation-by-parts weights on the four outer cells, while `scalar_square` uses $M$ with unit spatial weights. The open-line orbit identity and the damping identity therefore refer to free energies that differ on the four outer cells. No source combines them into one bound, and with native damping end rows the damping bound already requires zero end amplitudes.

## 8. Open derivation gaps

1. **General geometry and field operators for $K^{-1}$.** The identity is proven for any $M$-self-adjoint $K$, but nonzonal tests use only the local $\phi$-only $K$ on circular geometry (3559, Waltz) and the E1 slab. The nonlocal adiabatic $K$ is exercised only on the zonal harmonic. A $B_\parallel$-coupled $K$ is not implemented: the strong-drive driver uses the Poisson row before $B_\parallel$ elimination. Shaped nonzonal geometry has only an earlier periodic Alfvén-wave check ([em-shaped-and-compressive.md at 02b1ace](https://github.com/gerkone/gyaradax/blob/02b1ace/investigations/issue-201/em-shaped-and-compressive.md)).
2. **Damping end closure.** With native end rows the dissipation bound fails for nonzero end amplitudes. The internal-triple closure restores it but changes the open-chain slow branch. Which closure represents the physical exterior is not derived.
3. **Linked $k_x$ chains in nonlinear boxes.** Both orbit forms assume one linear chain. Internal links between radial Fourier modes, the outgoing power at the radial cutoff and the nonlinear term are not covered. The damping identity on linked chains is also untested.
4. **$B_\parallel$ moment of the damping.** $\mathrm{Re}(B_\parallel^*m_{\mathcal D})$ is derived but neither tested nor removed.
5. **Zonal moment on other surfaces.** Non-symmetric surfaces, multiple wells, finite triangularity, electromagnetic zonal dynamics and kinetic electrons are outside the construction. The stationary subspace for general shaped electromagnetic geometry is open.
6. **Fully discrete stability.** All bounds are for the semi-discrete generator in continuous time. Stability of explicit RK4 with these operators, including the stiff face penalty, is not proven.
7. **The slow eigenvalue.** Energy arguments bound work but do not determine an eigenvalue. The finite displacement $\lambda_1-\lambda_0=w_0^*(\mathcal L_1-\mathcal L_0)v_1/(w_0^*v_1)$ pairs the original left eigenvector with the final right eigenvector, which a work budget on one state does not measure. On 3559 the open three-turn slow mode changes sign with the damping end closure, and longer open chains leave the limiting rate, including its sign, unresolved. Exterior return through the cut is the relevant missing ingredient.
8. **Collisions.** The same principle requires the bare velocity-space collision operator to be dissipative. A dissipative bare stencil is prototyped separately on branch `investigate/issue-201-collision-stencil` (`investigations/collision-stencil/`). Its pairing with the field-coupled free energy and the native moment restoration remain open there. The decks of this document are collisionless.

## 9. Superseded approaches

| Approach | What it did | Why superseded | Archive |
|---|---|---|---|
| Finer grid, stronger or weaker `disp_par`, `idisp` 1 | parameter changes | removed the fast mode on 3559 at 4x to 9x cost but not on the production-type Waltz deck; weaker damping made it worse | [handover §4](https://github.com/gerkone/gyaradax/blob/02b1ace/investigations/issue-201/handover-2026-11-27.md) |
| Input-side projections (`disp_par_conserve` 1 to 3, $k_y$-gated June fix) | project density and/or current of the stencil input | current-only had no effect; density forms left a wrong slow mode and leaked charge near open ends; the $k_y$ cut changed results | [handover §4](https://github.com/gerkone/gyaradax/blob/02b1ace/investigations/issue-201/handover-2026-11-27.md) |
| CGYRO-form per-species projections (modes 4, 5) | input $J_0$ density, or output density and current per species | moved the physical mode by $O(1)$ on short chains; freed an odd-even mode on an electrostatic TEM deck | [handover §4](https://github.com/gerkone/gyaradax/blob/02b1ace/investigations/issue-201/handover-2026-11-27.md) |
| Damping on $g$ or on $h$; $(I-P)\mathcal D(I-P)$; projection with the $B_\parallel$ moment | other dissipated variables or projections | worse growth, unaffordable spectral radius, or physical growth lowered by 3x or 40% | [handover §4](https://github.com/gerkone/gyaradax/blob/02b1ace/investigations/issue-201/handover-2026-11-27.md) |
| F1, F2 (neutral projection everywhere) | remove the dissipation charge at every point | nonlinear kinetic fluxes shifted by $-72\%$ to $+21\%$; rejected by the maintainer | [patch](https://github.com/gerkone/gyaradax/blob/3d10586/investigations/issue-201/patch/disp_par_neutral.patch) |
| Skin-gated neutral dissipation | F2 only where $K_{\rm skin}/k_\perp^2>\alpha_c$ | result-changing threshold; replaced by the field-derived factor $\tau$ | [patch](https://github.com/gerkone/gyaradax/blob/3d10586/investigations/issue-201/patch/disp_par_neutral.patch) |
| Minimum-norm neutral-to-charge correction | $\mathcal D-P\mathcal D(I-P)$ on centered rows | proof only for frozen periodic coefficients; leaves the charge-to-charge floor (§3) | [driver](https://github.com/gerkone/gyaradax/blob/3d10586/scripts/issue201_charge_filter.py) |
| $1/r$ retention | $\mathcal D-(1-\tau)P\mathcal D(I-P)$ | positive assembled work with zero end amplitudes | [driver](https://github.com/gerkone/gyaradax/blob/3d10586/scripts/issue201_charge_filter.py) |
| Entire charge row on the native stencil | $K^{-1}\mathcal D$ with native $\mathcal D$ | native stencil not self-adjoint in variable geometry; positive work with zero ends | [continuation](https://github.com/gerkone/gyaradax/blob/3d10586/investigations/issue-201/scripts/charge_row_branches.py) |
| Whole-chain double square | $K^{-1}(D_0+R_\tau D_0R_\tau)$, $R_\tau=\sqrt{r-1}\,P$ | the derivation of §4.2 gives the single square $K^{-1}D_0$; the extra charge-curvature square is not required by it | [docs/issue-201.md](https://github.com/gerkone/gyaradax/blob/02b1ace/docs/issue-201.md) |
| Characteristic parallel damping; empirical sixth difference | alternative damping stencils | reversed slow growth; the sixth difference admitted positive work | [docs/issue-201.md](https://github.com/gerkone/gyaradax/blob/02b1ace/docs/issue-201.md) |
| Particle-sign zero-inflow streaming ends | penalize incoming particle velocities at the nearest cell | acts on the wrong amplitudes after the field solve; end residual grows as $1/\Delta s$ | [script](https://github.com/gerkone/gyaradax/blob/3d10586/investigations/issue-201/scripts/characteristic_ends.py) |
| Coupled incoming condition for streaming and parallel field only | characteristic ends without trapping or skew remainder | superseded by the full open orbit (§5.3, b4c3dad) | [script](https://github.com/gerkone/gyaradax/blob/3d10586/investigations/issue-201/scripts/coupled_branches.py) |
| Interior-only skew subtraction on open chains | $S_M$ on the centered block only | no face balance; replaced by the open-line identity | [skew-orbit.md](https://github.com/gerkone/gyaradax/blob/02b1ace/investigations/issue-201/skew-orbit.md) (Open-chain replay) |
| Two-sided zonal projection of damping | $\mathcal C\mathcal D\mathcal C$ (`orbit_control` `full`, `damping`) | removes more loss than the curvature minimizer of §6.2 | [zonal driver](https://github.com/gerkone/gyaradax/blob/3d10586/investigations/issue-201/scripts/zonal_reference.py) |
| Circular-only zonal orbit moment | stationary column for circular surfaces | generalized to single-well Miller surfaces ([prototype/zonal_moment.py](prototype/zonal_moment.py)) | [script](https://github.com/gerkone/gyaradax/blob/6f810be/investigations/issue-201/scripts/zonal_orbit_moment.py) |
