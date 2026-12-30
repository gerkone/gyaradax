# Numerics and GKW notes

`gyaradax` discretises the local δf gyrokinetic equation the way GKW does
([Peeters et al. 2009](https://doi.org/10.1016/j.cpc.2009.07.001) and the GKW manual,
chapters "Practise" and "Implementation"). This page summarises the equations as they are solved, the numerical choices, and where `gyx` departs from GKW. Code references point to the functions that implement each piece.

## Normalisation and coordinates

Lengths are normalised to $R_\mathrm{ref}$, velocities to $v_{\mathrm{th,ref}} = \sqrt{2T_\mathrm{ref}/m_\mathrm{ref}}$, time to $R_\mathrm{ref}/v_{\mathrm{th,ref}}$, and the fields carry the usual powers of $\rho_* = \rho_\mathrm{ref}/R_\mathrm{ref}$
($\phi \sim \rho_* T_\mathrm{ref}/e$, $A_\parallel \sim \rho_*^2 B_\mathrm{ref} R_\mathrm{ref}$,
$B_{1\parallel} \sim \rho_* B_\mathrm{ref}$). Species have mass $m_R$, charge $Z$, temperature $T_R$, density $n_R$ relative to the reference, and thermal-velocity ratio $v_R = \sqrt{T_R/m_R}$ (`mas`, `signz`, `tmp`, `de`, `vthrat`).

The flux tube uses field-aligned coordinates $(\psi, \zeta, s)$: $s$ along the field line, $\psi$ radial, $\zeta$ binormal. The perpendicular directions are Fourier modes $(k_x, k_y)$, the parallel one a finite-difference grid. The geometry enters through the metric, $B(s)$ and the drift tensors $\mathcal{D}, \mathcal{E}, \mathcal{F}, \mathcal{G}, \mathcal{H}$, computed analytically for s-α, circular ([Lapillonne et al. 2009](https://doi.org/10.1063/1.3096710)) and Miller ([Miller et al. 1998](https://doi.org/10.1063/1.872666)) surfaces, or read from a GKW `geom.dat` ({mod}`gyaradax.geometry`).

## The equation

Each species evolves $g$, which equals the perturbed distribution $f$ in electrostatic runs and the mixed variable $\hat g = \hat f + \tfrac{2Z}{T_R} v_R v_\parallel \langle\hat A_\parallel\rangle F_M$ with $A_\parallel$ (GKW `g2f_correct`, {func}`~gyaradax.operators.fields.g_to_f`). Evolving $g$ removes $\partial A_\parallel/\partial t$ from the equation, so it stays explicit. With GKW's term numbering,

$$
\frac{\partial \hat g}{\partial t} = \mathrm{I} + \mathrm{II} + \mathrm{III} + \mathrm{IV}
+ \mathrm{V} + \mathrm{VII} + \mathrm{VIII} + \mathrm{X} + \mathrm{XI} + D(\hat f) + C(\hat f),
$$

| Term | Physics | Normalised form (local limit) |
|---|---|---|
| I | parallel streaming | $-v_R v_\parallel \mathcal{F}\,\partial_s \hat f$ |
| II | magnetic drift | $-\tfrac{i}{Z}\big[T_R E_D \mathcal{D}^\alpha + T_R v_\parallel^2\beta'\mathcal{E}^{\psi\alpha} + 2 m_R v_R v_\parallel \Omega \mathcal{H}^\alpha\big] k_\alpha \hat f$ |
| III | ExB nonlinearity | $\mathcal{E}^{\psi\zeta}\big(\partial_\zeta\chi\,\partial_\psi g - \partial_\zeta g\,\partial_\psi\chi\big)$ |
| IV | mirror force | $v_R\,\mu B\,\mathcal{G}\,\partial_{v_\parallel}\hat f$ |
| V | gradient drive | $i k_\alpha \hat\chi\,\mathcal{E}^{\alpha\psi}\big[\tfrac{1}{L_n} + E_T \tfrac{1}{L_T} + \tfrac{2 v_\parallel}{v_R}\tfrac{R B_t}{B} u'\big] F_M$ |
| VII | parallel field drive | $-\tfrac{Z}{T_R} v_R v_\parallel \mathcal{F}\,\partial_s \langle\hat\phi\rangle F_M$ |
| VIII | drift field drive | $-i\big[E_D\mathcal{D}^\alpha + \beta' v_\parallel^2 \mathcal{E}^{\psi\alpha} + \tfrac{2 m_R v_R}{T_R} v_\parallel\Omega\mathcal{H}^\alpha\big] k_\alpha \langle\hat\phi\rangle F_M$ |
| X | $B_\parallel$ mirror | $-2 v_R v_\parallel \mu F_M \mathcal{F}\,\partial_s \langle\hat B_{1\parallel}\rangle$ |
| XI | $B_\parallel$ drift | $-\tfrac{i}{Z} F_M\, 2 T_R \mu\big(E_D\mathcal{D}^\beta + v_\parallel^2\beta'\mathcal{E}^{\psi\beta}\big)k_\beta \langle\hat B_{1\parallel}\rangle$ |

with $E_D = v_\parallel^2 + \mu B$, $E_T = v_\parallel^2 + 2\mu B - 3/2$, $\langle\cdot\rangle = J_0(k_\perp\rho)$ the gyro-average and the generalised potential

$$
\hat\chi = \langle\hat\phi\rangle + \frac{2\mu T_R}{Z}\langle\hat B_{1\parallel}\rangle - 2 v_R v_\parallel \langle\hat A_\parallel\rangle .
$$

The linear terms act on the physical $\hat f$ (GKW converts $g \to f$ before the linear operator), the nonlinearity on $g$. Term VI (neoclassical) is not included. Term VIII and Term VII use $\langle\phi\rangle$ only, not $\chi$, as in GKW. $\Omega$ is the Coriolis rotation `vcor`. Centrifugal terms are not implemented. $D$ is the numerical dissipation and $C$ the collision operator.

The pressure-gradient drift uses GKW's antisymmetric $\mathcal{E}$ tensor. Its radial component vanishes because $\mathcal{E}^{\psi\psi}=0$. The geometry stores `efun` as $-\mathcal{E}^{\psi\zeta}$, so the binormal correction uses `-efun`. The velocity factor is $v_\parallel^2$ for `drift_gradp_type=full_drift` and $E_D$ for `curv_only` (GKW `linear_terms.f90`, lines 4186-4197).

## Phase-space grid

| Coordinate | Grid | Integration weight |
|---|---|---|
| $v_\parallel$ | `nvpar` cell centres, uniform on $[-v_\mathrm{max}, v_\mathrm{max}]$ | $\Delta v_\parallel$ |
| $\mu$ | `nmu` points, uniform in $v_\perp$ on $(0, v_\mathrm{max})$, $\mu = v_\perp^2/2$ | $2\pi v_\perp \Delta v_\perp$ |
| $s$ | `ns` cell centres over $2\,$`nperiod`$-1$ poloidal turns | $\Delta s$ |
| $k_x$ | `nkx` modes centred on 0, spacing from the shear | spectral |
| $k_y$ | `nky` modes $0 \le k_y \le k_{y,\max}$ (half spectrum) | Parseval factor 2 for $k_y \neq 0$ |

Arrays are dense: `(nvpar, nmu, ns, nkx, nky)` for adiabatic electrons and `(nsp, nvpar, nmu, ns, nkx, nky)` with kinetic electrons. All static coefficients
(Bessel functions, Maxwellians, drifts, stencil tables, field-solve weights) are
built once in {func}`~gyaradax.operators.precompute.linear_precompute`.

## Parallel derivatives and boundary conditions

Terms I and VII use fourth-order finite differences along $s$
(GKW `differential_scheme`, {mod}`gyaradax.operators.stencils`). Streaming carries
a fourth-derivative upwind dissipation scaled by $|v|$ and $\Delta s^3$, so that the coefficient `disp_par` of order one damps grid-scale oscillations:

$$
v\,\partial_s g \;\to\; v_i\,\frac{g_{i-2} - 8g_{i-1} + 8g_{i+1} - g_{i+2}}{12\Delta s}
\;-\; D\,|v_i|\,\frac{-g_{i-2} + 4g_{i-1} - 6g_i + 4g_{i+1} - g_{i+2}}{12\Delta s}.
$$

Term VII has no dissipation. Near the open ends of a connected field line the stencils change to the lower-order forms of GKW's open boundary condition. Which form applies depends on the sign of the advection velocity, so the solution flows off the grid without reflections. Each grid point has a stencil class
(`pos_par_grid_class`, $-2 \dots 2$) for its distance to an open end.

A mode leaving the end of the $s$ domain, which spans $2\,$`nperiod`$-1$ poloidal turns, continues as $(k_x + \Delta k_x, k_y)$ with $\Delta k_x \propto \hat s\, k_y$
(GKW `connect_parallel`). The kx spacing is chosen so that this shift is a whole
number of grid cells: $(2\,$`nperiod`$-1)\,$`ikxspace`$\, i_y$ cells for the $i_y$-th ky. The connected modes form chains ({mod}`gyaradax.geometry.topology`), and the parallel stencil follows a chain across the ends of the $s$ grid. The zonal mode $k_y = 0$ is periodic in $s$. A chain that leaves the kx grid has an open end.

```{figure} ../_static/figs/diagrams/connectivity.png
:width: 95%

One connected chain at fixed $k_y$. Each block is the $s$ grid of one $k_x$ mode;
the parallel stencil runs across the blocks, and the numbers mark the stencil
classes at the two open ends.
```

### SBP volume terms

The default is curvature damping. JAX and CUDA also support [characteristic upwinding](sbp-upwind.md). Changing `sbp_damping` leaves the derivative and physical face penalties fixed. The constrained origin uses its own projected damping.

`sbp_disp` sets the strength of both forms, 0.1 by default: $\lambda=$ `sbp_disp`$/12$ for curvature and $\epsilon=$ `sbp_disp` for upwinding. The two operators respond differently to the same number, and neither matches `disp_par` of the native stencil.

Both damping forms use the same SBP moment calculation. Let $f$ be the physical
distribution, $J$ the gyroaverage of the even fields $e$, $F$ the signed
Maxwellian multiplier, $h=f+FJe$, and $W=NM$ the block norm times the
kinetic metric. With $L=u_{trap}D_v$ and $G=-u_\parallel D_s F$, write
$Z=(G-LF)J$. Here $LF$ applies the zero-exterior velocity stencil to the
Maxwellian samples. The even fields of $h$ are $e=URh$, where $R$ is the
local Woodbury solve and $U=I+\ell b^T$ restores the adiabatic zonal average.
On other modes $U=I$.

The skew part of the remainder $L+ZUR$ applied to $h$ is

$$
\tfrac12\left[(L-W^{-1}L^T W)h + Ze - W^{-1}R^T U^T Z^T W h\right].
$$

Setup folds the first term into a five-point stencil on $f$ and a local
field contribution. The stencil shares its velocity samples with velocity
dissipation. The transpose exchanges $\ell$ and $b$. For each species,
magnetic moment, spatial cell and Fourier mode the stage uses

$$
q=\sum_v w_v f_v,\qquad t=\sum_v W_v(G_v-(LF)_v)f_v.
$$

The first moment uses the same quadrature mask as the field solve.
The second supplies $Z^TWh$ after adding the precomputed response to $Je$
and contracting over species and magnetic moment. Only the velocity-independent
parts of the even field rows and the inverse rows are stored.

For $E_v=\exp(-v^2)$ write $F_{iv}=E_v F_i^0$, $M_{iv}=m_i w_v/E_v$ and $H_i=N_i m_i$, where $w_v$ is the unmasked parallel quadrature.
With $u_\parallel=u_i v$, the weight of $f_{iv}$ in $t$ is

$$
T_{iv}=-H_i w_v\left[u_i v (D_s F^0)_i+
u_{\mathrm{trap},i} F_i^0 (D_v E)_v/E_v\right].
$$

Setup uses the discrete zero-exterior derivative of the sampled Maxwellian, including at the velocity endpoints.
The Maxwellian profile is common to all Fourier modes and each trace row touches only one face.
Two tables, for open and linked rows, therefore cover every mode.
On mirrored nodes with symmetric quadrature, $T$ is odd while the masked field weights are even.
For each positive velocity the JAX field moment uses $f_v+f_{-v}$ and the adjoint uses $f_v-f_{-v}$.
A zero node contributes once to the even sum.
Asymmetric grids use the full weights.
JAX reduces real and imaginary parts separately. During a CUDA RK update the kernel expands odd weights by reflection, uses zero adjoint weight at a central node and accumulates the outgoing contractions in increasing velocity order. This changes FP64 rounding.

### SBP curvature damping

For RMS damping the factor $w_v\exp(v^2)$ in $M$ cancels between the
weighted curvature and the inverse metric. Consequently the same spatial
operator acts on $f$ for raw damping and on $q$ for its field correction.
For `idisp=1` the correction uses an additional integral with
$|v|w_v$. The two-cell halo follows the reciprocal links. At an open end,
zero the missing difference rows before applying the transpose. The
endpoint still receives work from its adjacent interior row.

Write $c_i$ for the remaining row weight, set to zero on missing rows, and $d_k=f_{i+k}-f_i$ along the linked chain.
For the unscaled second difference $\Delta$, the direct stencil is

$$
(-\Delta^T C\Delta f)_i =
-c_{i-1}d_{-2}+2(c_{i-1}+c_i)d_{-1}
+2(c_i+c_{i+1})d_1-c_{i+1}d_2 .
$$

The distribution stencil combines these differences with streaming. Let $A_{iv}=a_i\sqrt{w_v/E_v}$ be the streaming amplitude, $V$ the signed normalized streaming velocity and $Q$ the block derivative numerator before interface terms. Setup forms $S_{ij}=a_iQ_{ij}a_j/H_i$ and its row sum $b_i$. Let $D=-H^{-1}\Delta^T C\Delta$, $d_v=1$ for RMS damping or $|v|$ for absolute-speed damping, and $\lambda=\mathrm{sbp\_disp}/12$. The block streaming and raw linked damping terms are

$$
V b_i f_{iv} + \sum_{j\ne i}(V S_{ij}+\lambda d_v D_{ij})(f_{jv}-f_{iv})
+ V E_v \sum_j S_{ij} F^0_j \psi_j,\qquad \psi=Je.
$$

The row sum restores the streaming diagonal when the amplitude varies. The damping part annihilates constants and retains the negative weighted curvature form. Interior rows share four off-centre distribution samples and a boundary closure row can add one more. The field sum has no parallel velocity axis. At a connected interface the link correction acts on the eight nearby values of $A(f+F\psi)$. At a physical end the characteristic penalty acts on its one-sided trace. The projected damping applies $D$ to the even moment before the field solve.

RK4 forms the velocity contractions of each updated stage and carries them across steps inside the scan. Normalization refreshes them from the rescaled distribution. Each solve starts from its supplied distribution, so checkpoints need no additional data. With $A_\parallel$ the carry holds the contractions of the evolved $g$ and its Ampère current, which the stage divides by the existing Ampère diagonal. Since $f=g+KA_\parallel$ with the signed skin factor $K$ and $A_\parallel$ constant in velocity, every SBP contraction obeys $M(f)=M(g)+M(K)A_\parallel$. Setup stores $M(K)$ for the charge, adjoint and speed contractions with the same quadrature, pairing and linked or open adjoint weights. The odd adjoint correction is generally nonzero even where the even charge correction cancels. The streaming and damping stencils act on $f$, the bracket on $g$. On JAX, XLA chooses fusion boundaries. On CUDA, the volume kernel updates each RK state and accumulates its contractions in one sweep.
The constrained Fourier-origin velocity flux uses a skew pentadiagonal primitive on each active interval. Storing its two upper diagonals suffices because the lower diagonals are their negative transposes. Links crossing the interval boundaries have zero coefficients. Applying the four shifted products therefore gives the same flux up to floating-point summation order, with linear storage and work in the number of parallel velocities.

### Projected curvature with explicit weights

For operator studies use `prepare_solver(geometry, params, curvature_weight=weight)` with SBP curvature on JAX or CUDA. The weight is real, finite and nonnegative: a scalar, a parallel profile of shape `(ns,)` or an array of shape `(ns, nkx, nky)`. In nonlinear runs the weights at $k_y=0$ must be equal for opposite $k_x$. Each entry is the complete weight of a second-difference row for all species and velocities. Neither `sbp_disp` nor `idisp` scales it. Omitting the keyword selects the configured operator.

On regular modes let $x=M^{1/2}g$ and let $z=Sx$ satisfy $W=z^*Nz/2$ for the coupled field energy. The factor $S$ includes the adiabatic zonal surface response. Let $P$ project orthogonally onto the field response directions in these coordinates, $Q=I-P$ and $R=-N^{-1}\Delta^* C\Delta$, where $C$ contains the supplied weights. The dissipative rate is

$$
\dot g_d=M^{-1/2}S^{-1}(PRP+QRQ)z,\qquad
\dot W_d=-\|C^{1/2}\Delta Pz\|^2-\|C^{1/2}\Delta Qz\|^2.
$$

The discrete first velocity moment of the Maxwellian must vanish for the current direction to be orthogonal to charge and pressure. In this direction the energy eigenvalue is $k_\perp^2/\mathtt{apar\_diag}$ by the discrete Ampère equation. Evaluating this ratio directly avoids subtracting nearly equal terms at long wavelengths. Setup checks the identity to an absolute tolerance of $2\times10^{-13}$.

When all Fourier modes share the same row weights, CUDA folds the mass-scaled stencil into the streaming coefficients for open and linked rows. For $D=M^{-1/2} R M^{1/2}$, each off-centre tap gains $D_{ij}$ and the centre gains $\sum_j D_{ij}$ because the sweep multiplies off-centre taps by differences. This row sum can be nonzero when the kinetic mass varies along the field line. Weights that vary with Fourier mode require separate taps in the same sweep.

CUDA applies the stencil to physical $f$ and subtracts the stencil of the separable skin contribution $K A_\parallel$ to obtain the rate on $g$. The RK update retains the current before gyroaveraging alongside the charge for each species and magnetic moment. JAX uses those two moments to compute the projected correction on the GPU. The electrostatic case needs only the charge.

Streaming, trapping and collisions still act on physical $f$. The [constrained origin](sbp-origin.md#projected-curvature-on-cut-cells) uses the weight at its Fourier index and the energy variable on a shared velocity box. The weight is a Python argument outside the serialized configuration. Supply it again when rebuilding the solver for a continuation.

### SBP linked interfaces

The `sbp_4_2_linked` derivative uses the same diagonal norm $N=\Delta s\,W$ on every Fourier plane. Each reciprocal periodic or twist-and-shift link joins the four nearest cells on each side in increasing field-line order. The common weights from the face inward are $(433,285,451,367)/384$. All other cells have unit weight. The interior stencil is centred FD4.

On a link write $ND=Q_4+C$, where $Q_4$ is the dimensionless centred stencil continued through the link. Only the eight-by-eight part of $C$ at the join can be nonzero. We choose $C^T=-C$, so the link contributes no boundary work. The stencil still reaches two cells beyond this window through the unmodified entries of $Q_4$. True open ends use the one-sided closure and the characteristic penalty below.

Let $x=-3.5,-2.5,\ldots,3.5$ in cell units. Since $Q_4$ differentiates cubics exactly, degree-two consistency requires $Cp=(W-I)p'$ for $p=1,x,x^2$. Minimize the weighted cubic error $\|W^{-1/2}(Cx^3-(W-I)3x^2)\|_2$, then minimize $\|W^{-1/2}CW^{-1/2}\|_F$ among the minimizers.

The construction uses a complete QR factorization $W^{1/2}P=U R$ of $P=[1,x,x^2,x^3]$. In this basis the first three columns of $U^T W^{-1/2} C W^{-1/2} U$ are fixed by consistency. Skew symmetry determines the top four entries of the fourth column. Its entries below the diagonal match the corresponding entries of $U^T W^{-1/2}(W-I)P' R_{1:4,1:4}^{-1}$, minimizing the cubic error. All other free entries vanish. The solver constructs the rows once during setup and reflects them for the opposite orientation.

The residual $D x^3-3x^2$ at unit spacing is $(-75,-45,15,105)/221$ from either side of the join inward. The linked rows remain second order. For a periodic block of 128 cells the dimensionless spectral radius is 1.40994. The coupled RK4 timestep estimator uses the complete stage operator.

### SBP open faces

The cell-centred SBP grid ends half a grid spacing inside each physical face.
For analytic geometry, the SBP closure evaluates $B$, $F$, and the perpendicular
metric at the face coordinates $s=\pm(n_{\rm period}-1/2)$. The circular
geometry model keeps the poloidal winding when evaluating the shear term there.
The face geometry enters the same gyroaverage, polarization, and magnetic
field response as a stage solve. To see the sign of the boundary
work, let $E$ be the resulting positive-definite field-energy matrix, $D$ the
diagonal outward signed velocity, and $x_f$ the SBP trace of the scaled energy
variable. With $A=E^{1/2}DE^{1/2}$ the incoming penalty is
$\Sigma=E^{-1/2}A_+E^{-1/2}$. Since $2A_+-A=|A|$, the net contribution is

$$
x_f^*(D/2-\Sigma)x_f =
-\tfrac12\big\||A|^{1/2}E^{-1/2}x_f\big\|_2^2\le0 .
$$

For each species and face, stack the $\mu$ profiles of both factors of $E-I$ at every parallel velocity into a matrix $M$. First scale each nonzero coupling vector to unit maximum amplitude within its species so that the rank is independent of the factor units. The right singular vectors of the scaled matrix give the coupled $\mu$ basis. The numerical rank counts singular values above $\epsilon_{64}\max(\operatorname{shape}(M))\sigma_{\max}$. The basis expands automatically for nonseparable profiles. Let $B$ lift these bases independently at each parallel velocity. The metric equals the identity on the orthogonal complement, and $D$ preserves both spaces because it is constant over $\mu$. The split on the complement is therefore $D_+$. With $\Sigma_r$ the characteristic split in the coupled coordinates, the full penalty is exactly $D_+ + B(\Sigma_r-B^T D_+ B)B^T$ up to roundoff. Only the bases and reduced corrections are stored. In the reduced metric eigensolve, a negative eigenvalue below $-\epsilon_{64}\|E_r\|_2$ is an error. A nonpositive eigenvalue within rounding error uses $\epsilon_{64}\|E_r\|_2$ for the square root and its inverse.

When the parallel velocity nodes are antisymmetric and their weights mirror, the reduced energy commutes with the velocity reflection $J$ and $JD_rJ=-D_r$. Setup checks this reflection on every face, separately from reciprocity, and rejects a paired grid whose face energy is not reflected. The correction $C=\Sigma_r-(D_r)_+=\tfrac12(E_r^{-1/2}|E_r^{1/2}D_rE_r^{1/2}|E_r^{-1/2}-|D_r|)$ is independent of the normal and satisfies $JCJ=C$. In the normalized even and odd basis of mirrored pairs $E_r$ is block diagonal and $D_r$ couples the two blocks through the diagonal $S$ of signed speeds at the upper nodes. With $R_e^2=E_e$, $R_o^2=E_o$ and $R_eSR_o=U\Lambda W^T$, the blocks are $C_e=\tfrac12(R_e^{-1}U\Lambda U^TR_e^{-1}-|S|)$ and $C_o=\tfrac12(R_o^{-1}W\Lambda W^TR_o^{-1}-|S|)$. The zero-speed centre node of an odd grid has a zero row and column in $\Sigma_r$, so the blocks use the principal submatrix without it. Positivity and the rounding floor are evaluated on the full reduced energy including that node. For mirrored traces $x_+,x_-$ the stage applies $e=C_e(x_++x_-)/2$, $o=C_o(x_+-x_-)/2$ and returns $e+o$ at the upper and $e-o$ at the mirrored node. Two blocks of size $N_ar\lfloor N_v/2\rfloor$ replace one of size $N_arN_v$, which halves the stored correction and its matrix-vector work at even $N_v$. No singular values are discarded. Grids whose weights do not mirror, including asymmetric rules with a vanishing first moment, keep the general split.

### SBP open faces with sampled geometry

The open-face characteristic split needs the same field response as a stage solve,
evaluated half a grid spacing beyond the last cell centre. A signed extrapolation
of positive-definite cell response matrices can have a negative eigenvalue.
For cell-sampled geometry the solver instead reconstructs the inputs to the field
solve. Write the perpendicular wave number as

$$
k_\perp^2 = a(k_x + u k_y)^2 + d k_y^2,\qquad
a=g^{xx},\quad u=g^{xy}/a,\quad d=g^{yy}-g^{xy}u .
$$

A positive-definite metric has $a,d>0$. From each boundary inward, let $T$ be the one-sided trace with weights $(15,-10,3)/8$. Set $a_f=\exp(T\log a)$, $d_f=\exp(T\log d)$ and $u_f=Tu$. Reassemble the face metric as $(g_f^{yy},g_f^{xy},g_f^{xx})=(d_f+a_fu_f^2,a_fu_f,a_f)$. Its determinant is $a_fd_f>0$. Apply the same log reconstruction to $B$ and $|F|$, retaining the fixed orientation of $F$. The trace reproduces quadratic polynomials. For smooth, resolved inputs the face geometry therefore has error $O(\Delta s^3)$, up to input rounding.

## Velocity derivatives

The mirror term IV uses the fourth-order central difference in $v_\parallel$ with zero values outside the grid, and a fourth-derivative dissipation with coefficient `disp_vp` (`idisp` selects GKW's velocity scaling). Perpendicular hyper-dissipation is spectral, `disp_x` $(k_x/k_{x,\max})^4$ + `disp_y` $(k_y/k_{y,\max})^4$ (second order for negative coefficients).

`disp_par_conserve` (off by default, not in GKW) is a conservative variant of the parallel dissipation in the style of CGYRO
([Candy et al. 2016](https://doi.org/10.1016/j.jcp.2016.07.039)): it removes from
the dissipated distribution the components that source the field equations, which suppresses a low-$k_y$ numerical instability of electromagnetic runs reported for GKW (GKW issue 201).

## Nonlinear term

Term III is pseudospectral, as in GKW `non_linear_terms.F90`. The derivatives $ik_x\hat\chi$, $ik_y\hat\chi$, $ik_x\hat g$, $ik_y\hat g$ are transformed to a zero-padded real-space grid of `mrad` x `mphi` points (3/2 rule), multiplied and transformed back, and only the retained modes are kept. The FFT lengths, the packing of two derivatives into one transform and the FP32 option are described in {doc}`../performance/index`. They change the result only at round-off.

## Field equations

The fields are solved at every RK stage. Apart from the zonal correction, which sums over $s$, each $(s, k_x, k_y)$ point is solved on its own.

- **Quasineutrality.** $\sum_s Z_s n_s \int J_0 \hat f_s\,\mathrm{d}^3v = -\sum_s \tfrac{Z_s^2 n_s}{T_s}(\Gamma_0(b_s) - 1)\,\hat\phi$ (+ adiabatic electrons), with $\Gamma_0(b) = I_0(b)e^{-b}$. Adiabatic electrons respond to $\phi - \langle\phi\rangle_\mathrm{FS}$, which adds a flux-surface-average correction to the zonal mode (GKW `poisson_zf`). With kinetic electrons all species enter the sums and the denominator of the $(k_x, k_y) = (0, 0)$ mode is set to one, as in GKW ({mod}`gyaradax.operators.poisson`).
- **Ampère's law** for $A_\parallel$: the parallel current of $g$ divided by $k_\perp^2 + \beta\sum_s \tfrac{Z_s^2 n_s}{m_s}\Gamma_\mathrm{num}$, where, as in GKW `ampere_dia`, $\Gamma_\mathrm{num}$ is the discrete velocity moment $\sum 2B J_0^2 v_\parallel^2 F_M$ on the actual grid rather than the analytic $\Gamma_0$. It then cancels the discrete g-to-f correction exactly
  ({mod}`gyaradax.operators.ampere`).
- **$B_\parallel$** (perpendicular Ampère) is coupled to quasineutrality through $\Gamma_0 - \Gamma_1$. The 2x2 system is solved in closed form at every point, with $\hat J_1 = 2J_1(x)/x$ for the gyro-average.

The solver computes $J_0(x)$ and $2J_1(x)/x$ on the device during setup and reuses the tables in Runge–Kutta stages and flux diagnostics. Both functions are even and equal one at the origin. For kinetic electrons the field solve evaluates $\Gamma_0(b)-1$ by series at small $b$, and sums the equilibrium charge separately from the finite-wavelength correction to $\Gamma_0-\Gamma_1$. This retains the polarization and pressure coupling as $k_\perp$ tends to zero. The singular Fourier origin has a separate [constraint](sbp-origin.md).

For $|x|<2$, the implementation uses the first 13 terms of the even power series. For $2\leq |x|<26$, it evaluates degree-26 Taylor polynomials centred at 4, 8, 12, 16, 20 and 24. For either order $n=0,1$, the normalized function $F_n=n!(2/x)^n J_n$ satisfies $x F_n''+(2n+1)F_n'+xF_n=0$. This gives the local coefficients from the value and slope at the centre. The tabulated $J_0$ and $J_1$ at each centre were evaluated at 256-bit precision and rounded to binary64.

For $|x|\geq26$, the first 23 terms of [Hankel’s expansion](https://dlmf.nist.gov/10.17#i) give the oscillatory tail. The fixed phase rotation is applied to $\sin |x|$ and $\cos |x|$ after argument reduction. This preserves the phase at large representable arguments. JAX differentiates the same polynomials and trigonometric expressions. The tests cover the interval boundaries, roots, the high-shear field tables and high-precision reference values through $|x|=10^{12}$.

```{figure} ../_static/figs/numerics/bessel_gyroaverages.png
:width: 100%

The high-shear adiabatic grid reaches $|x|=60.224$. The right panel shows error relative to each function’s oscillation envelope, so the scale stays meaningful at its zeros.
```

## Collisions

The native and SBP parallel closures share one velocity-space Fokker–Planck operator at nonzero wave number. The native closure also uses it at the Fourier origin. SBP either freezes that mode or applies the separate [constrained origin operator](sbp-origin.md#dissipation-and-collisions). The shared operator uses the species-pair coefficients of GKW. {func}`~gyaradax.operators.collisions.precompute_collisions` assembles a nine-point velocity stencil before time integration.

Write $z=v_\parallel$, $r=v_\perp$, $E=z^2+r^2$ and $F_M=\exp(-E)$ in the target species' thermal units. The angular derivative $r\partial_z-z\partial_r$ annihilates $F_M$. We therefore interpolate $h=f/F_M$ bilinearly on each rectangle between four velocity nodes. At its centre $(x,y)$, let $G$ approximate $y\partial_z-x\partial_r$ and $Q$ be the mixed difference. For node signs $i,j=\pm1$ their coefficients are

$$
G_{ij}=\tfrac12(iy/\Delta z-jx/\Delta r),\qquad Q_{ij}=ij.
$$

Freeze the direction and diffusion weight at the centre. Averaging the squared angular derivative over the rectangle adds the variance of the two linear terms to the squared centre derivative. Each normalized coordinate has variance $1/12$. With $M=\operatorname{diag}(r)$ after cancelling common quadrature factors, this gives

$$
C_\theta f=-M^{-1}(G^T W G+Q^T W V Q)h,\qquad
W=\frac{yD_{\theta\theta}(\sqrt{x^2+y^2})}{x^2+y^2}e^{-x^2-y^2},\qquad
V=\frac{(y/\Delta z)^2+(x/\Delta r)^2}{12}.
$$

Setup folds the Maxwellian ratio into each input coefficient using $\exp(E_{ij}-x^2-y^2)$. The application uses the same nine neighbours and no velocity reduction. For nonnegative diffusion, $\operatorname{Re}(h^* M C_\theta f)\leq 0$ before optional moment corrections.

With closed boundaries and positive interior weights, $Qh=0$ implies $h_{ij}=a_i+b_j$. Then $Gh=0$ requires the first differences of $a$ and $b$ to be proportional to those of $z^2$ and $r^2$ with the same coefficient. On a nondegenerate grid this leaves exactly $F_M$ and $E F_M$ as independent stationary states. The left null vectors in the velocity quadrature are $1$ and $E$, so particle number and energy are conserved. With zero exterior data the outer stencil samples the truncation and these identities need not hold.

Other isotropic distributions, including a Maxwellian at a different temperature, can evolve at finite resolution. Bare velocity polynomials have rapidly varying $h$ in the tails. The [angular relaxation tests](../validation/closed-form.md) check both these polynomials and perturbations with a Maxwellian envelope.

For radial diffusion and drag together, define $L(u)=u\coth u$ with $L(0)=1$. The Cartesian flux uses the fitted face difference
$[(L(u)+u)f_+-(L(u)-u)f_-]/\Delta x$, where $u=(T_a/T_b)x\Delta x$ for the face coordinate $x$ in target thermal units. This vanishes for the background-temperature Maxwellian ratio $f_+/f_-=\exp(-2u)$. The transverse component averages adjacent face differences before radial projection.

The pair frequency scales linearly with the background density. Labels with identical mass, charge, temperature and thermal speed describe one Maxwellian for the Coulomb logarithm. Their density-weighted self-collision moments contribute to a common restoring term. Optional momentum and energy conservation follow GKW's `cons_type = 'Xu'` on the self-collision part. Frequencies come from `coll_freq` or from Coulomb logarithms at the reference values `rref`, `nref`, `tref`.

The four velocity-space weights for the conserving correction are shared across species. A prepared kinetic solver with momentum or energy restoration stores one Boolean per pair of species ($N_s^2$ bytes per device) to combine their reduced moments. The three-species split-ion test uses nine bytes for this lookup.

## Time integration

Explicit fourth-order Runge-Kutta (GKW `rk4`, {func}`~gyaradax.solver.rk4.gkstep_single`), with each stage a full field solve and RHS evaluation, and the steps of a block fused into one `jax.lax.scan`.

- **Linear timestep.** At setup we bound the RK4 modal stability cap of the field-coupled linear stage in each independent $k_y$ block, including $k_y=0$. An unfiltered Gaussian power bound on the spectral radius gives a cap from the RK4 left half-disk and sets the trial scale $\tau$ near the imaginary-axis crossing. An independent Gaussian vector bounds the filtered polynomial $p(\tau L)=(\tau L)R(\tau L)$. Each bound uses 256 powers, with total failure probability at most $10^{-16}$ across both bounds and all blocks. Mapping the measured filter level to the outermost left-half-plane exit of $|R(z)| \le 1$ yields a lower bound on the first RK4 crossing without converging eigenvectors or depending on cluster spacing. Stationary modes and physically growing modes impose no absolute-stability restriction; use timestep refinement to resolve the frequency, damping and transport accuracy of driven modes.
- Both fixed and adaptive runs cap the input step at the cached modal cap times `fac_dtim_est` (default 0.95). Rebuild the coefficients when the linear operator changes. Autodiff treats timestep selection as discrete control and differentiates the dynamics at the selected step.
- **Adaptive step.** Nonlinear runs with `adaptive_dt` measure the fastest mode from the four stages of each step and place it next to the RK4 stability boundary ([method](#measured-rk4-step)). `dt` and `fac_dtim_est` times the linear cap stay upper bounds on the step.
- **Linear runs** renormalise every `naverage` steps. The growth rate of each $k_y$ is $\gamma = \ln(A_\mathrm{end}/A_\mathrm{start})/\Delta t_\mathrm{window}$ with the amplitude $A(k_y)^2 = \Delta s \sum_s\sum_{k_x\in\mathrm{chain}} |\phi|^2$ over the chain through $k_x = 0$ (GKW `diagnos_growth_freq`). The linear operator is also available to an eigenvalue solver
  ({func}`~gyaradax.solver.eigenvalue.eigensolve`, GKW `eiv_integration`), which
  finds subdominant and damped modes.

### Measured RK4 step

A step takes $u$ to $v$ through the stage states $Y_1=u,Y_2,Y_3,Y_4$. The method uses three differences of these states and needs no further evaluation of the right-hand side:

$$D_1=\tfrac13(Y_3-Y_2),\qquad D_2=Y_4-2Y_3+u,\qquad V=v-Y_4.$$

**Mode rate.** For a linear operator $L$, $D_2=3hLD_1$. At fixed species and $\mu$, streaming, the mirror force, drifts and the bracket together act as a skew operator $S$, not on $g$ but on the free-energy variable $H(g)=g+(ZF_M/T)\chi(g)$. Streaming and the mirror force conserve the particle energy, and drifts and the bracket act at fixed velocity, so $S$ is skew under every weight that depends on $F_M$ alone. Hence

$$|z|=\frac{\|D_2\|}{3\,\|H(D_1)\|}\le h\,\|S\|,\qquad \mathrm{Re}\,z=\frac{\langle H(D_1),D_2\rangle}{3\,\|H(D_1)\|^2}.$$

The fields of $D_1$ are $\tfrac13$ of the difference of the fields solved at $Y_3$ and $Y_2$, so no further field solve is needed. For a single mode the values are exact. For several undamped modes $|z|^2$ is an average of $(h\omega)^2$ with weights $(h\omega)^4|u_\omega|^2$, which favours the fastest excited modes. The rate contains streaming, drifts, collisions, dissipation, field coupling and the bracket together, with no model of how they combine.

**Norms.** The sums run over $v_\parallel$ and the perpendicular and parallel grid for each species and $\mu$, with the free-energy weight divided by $F_M$. This weight counts a distribution proportional to $F_M$ equally at every velocity, so the fast modes at the velocity endpoints stay visible. A sum at fixed $v_\parallel$ is not closed under the mirror force, and a norm of $D_1$ in place of $H(D_1)$ is not closed under the fields; both overestimate the rate. The same ratio formed with the global free energy covers waves of the fields that span all velocities. The load of a block is $|z|/r(\arg z)$, where $r$ is the distance to the boundary of $|R(z)|\le1$ along the ray of $z$. Positive $\mathrm{Re}\,z$ counts as zero, so physical growth does not reduce the step. A block with $\|D_2\|$ below 64 rounding units has no measurable rate and does not limit the step.

**Next step.** The largest load is placed at $\sqrt{7/8}\approx0.935$ of the boundary. On the imaginary axis this is $h\omega=\sqrt7$. The feedback between the step and the amplitude of the fastest mode is stable for targets $(h\omega)^2$ between 6.875 and 8. The proposal is scaled by $(\omega_L+\Omega_\mathrm{old})/(\omega_L+\Omega_\mathrm{new})$ to follow changes of the drift within the step, and grows by at most 5% per step. Here $\omega_L=\sqrt8/h_L$ comes from the linear cap $h_L$, and $\Omega=K_x\|u_x\|_\infty+K_y\|u_y\|_\infty$ bounds the frequency of the bracket with frozen fields, with $K_x,K_y$ the largest retained wavenumbers and $(u_x,u_y)$ the drift of the gyroaveraged $\chi$ on the padded grid. The first step of a run has no measurement and uses $h=\sqrt7/(\omega_L+\Omega)$, which assumes that the two frequencies add. The proposal is part of the restart state.

**Retries.** $D_1$, $D_2$ and their fields are known after the third stage, so the decision precedes the fourth one. A step is repeated from its incoming state with a smaller $h$ if a stage state is not finite or if $|R(z)|\,|R(i\sqrt7)|>1$ for some block, that is, if one step at the target could not undo the amplification. An accepted step may overwrite its incoming state with the result. If only the fourth slope overflows, there is no incoming state left and the step fails without a retry. After such a step or eight failed trials the run is marked as diverged and keeps its last accepted time and step. Other members of a batch continue.

**Differentiation.** The retry loop carries one distribution and its moments. Only the proposed timestep changes on rejection. Each rejection multiplies the proposal by a factor determined by the measured load or by $1/2$. The measurement has zero tangent, so the derivative of the accepted step size with respect to the incoming proposal is the ratio of those two step sizes. JAX linearizes the final trial from the incoming state at the recorded timestep. Reverse mode recomputes its stages from that state. It saves no stage history for rejected trials.

**Damping by the time step.** The change of the free energy $W$ over a step is the power of the semidiscrete equations at the stages plus the work of the integrator,

$$\Delta W=\tfrac12\left(|V|^2-\tfrac13|D_2|^2-2\langle D_1,D_2\rangle\right),$$

with the inner product of $W$, including the field energy. The identity assumes the same quadratic form at every stage and at the end of the step. At the [constrained Fourier origin](sbp-origin.md), the rate and damping sums use the ordinary SBP mass, while the origin operator uses cut-cell weights. For a nonzero constrained origin the reported damping has not been verified against the physical free-energy balance.

`dt_history.npz` stores `damping` $=-\Delta W/h$ and `drive`, the power of the background gradients at the start of the step. Both need extra passes over the distribution and are evaluated in the last step of each block only. The other steps store NaN. The telemetry records their ratio in that step as `time_step_damping`. The value is reported and does not limit the step. It is negative where strongly damped modes dominate, because the stages then overestimate the physical dissipation.

**Limits.** A mode that is not excited is not seen. If rounding or forcing excites a mode beyond the boundary, its growth can bring it into the measurement and reduce the step. The feedback does not guarantee stability for an arbitrary state. At the boundary RK4 damps modes somewhat below the largest frequency by up to a factor of two per step. The bound on $|z|$ inherits the truncation error of the discrete mirror force, which is skew only in the limit of a fine velocity grid. In synthetic states with kinetic electrons the measured rate exceeds the largest frequency by up to 60% with 16 points in $v_\parallel$, 20% with 32 and 5% with 48 (16 points along the field line). A block with a steep, strongly populated tail is also driven by changes of the fields through its own gradients, which gave 24% in one state. An overestimate shortens the step and does not affect stability.

## Diagnostics

Fluxes, spectra and growth rates are computed from the physical $f$ (GKW `get_f_from_g`). The particle, heat and momentum fluxes per species are the velocity moments of $f$ against the ExB velocity of $\phi$, with the Parseval factor 2 for $k_y > 0$. The magnetic flux sums the enabled $A_\parallel$ flutter and $B_\parallel$ compression terms and is written separately to `fluxes_em.npz`. The spectra are $\sum_{s,k_x}|\phi|^2$ and $\sum_{s,k_y} P_{k_y}|\phi|^2$ with the same Parseval factor $P_{k_y}$, field-line averaged.

## Differences from GKW

Implemented as in GKW: the terms above, electrostatic and electromagnetic
($A_\parallel$, $B_\parallel$) fields, adiabatic and kinetic electrons, the
collision frequencies, the Coriolis drift and the $u'$ drive, s-α, circular, Miller and `geom.dat` geometry, the initial conditions (`finit`) and the GKW input format.

Choices that differ:

| | GKW | `gyx` |
|---|---|---|
| time integration | explicit RK4, implicit and semi-implicit schemes, RK-Chebyshev | explicit RK4 only |
| data layout | sparse matrix of the linear operator, MPI decomposition over species, $s$ and velocity space | dense arrays, operator applied as stencils, sharding over species, $v_\parallel$, $\mu$ |
| nonlinear FFTs | FP64, four inverse transforms | FP32 by default, two packed complex inverse transforms on JAX and CUDA |
| linear normalisation | one global factor by default | every connected kx chain of every $k_y$ separately |
| parallel dissipation | plain upwind | linked SBP with curvature damping (default) or characteristic upwinding. The native stencil uses plain upwind with optional conservative projection (`disp_par_conserve`) |
| collision discretization | face differences | Maxwellian-weighted pitch scattering and fitted radial fluxes |
| linear timestep | coefficient-based estimate | RK4 crossing of field-coupled eigenmodes, including collisions |
| nonlinear timestep | separate gradient maxima for electrostatic and parallel magnetic advection | mode rate measured from the RK4 stages, placed next to the stability boundary |
| EM fluxes | separate files for $A_\parallel$ and $B_\parallel$ | one summed triple per species |
| geometry default of `compute_geometry` | s-α | circular (`compute_geometry_from_input` keeps GKW's s-α) |

Velocities use each species' thermal speed and distributions use its local density. The equilibrium Maxwellian is $F_M=\exp[-v_\parallel^2-2\mu B]/\pi^{3/2}$. Each physical field moment carries its species density once. A kinetic D–T mixture with one reference electron density therefore uses `de = [f, 1-f, 1]` in D, T, electron order.

Not implemented: neoclassical corrections (Term VI), centrifugal effects and ExB shear, energetic-particle species, global profiles, Krook sources, the Arakawa form of the parallel terms, and Fourier, MXH and CHEASE geometries. In the collision operator: `zeff` rescaling, `lorentz`, `freq_input`, `cons_type = 'Lin'` and `selfcollcon = .false.` (refused on import).

```{toctree}
:hidden:

sbp-origin
sbp-upwind
```
