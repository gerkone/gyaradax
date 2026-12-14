# Characteristic upwinding for SBP streaming

Use `sbp_damping: upwind` with `parallel_closure: sbp_4_2_linked` or `sbp_4_2` on JAX or CUDA. At a fixed closure, both damping forms share the open-face SAT, [links](index.md#sbp-linked-interfaces) and skew orbit remainder. The default SBP volume operator is `curvature`. The two forms have different spectral responses.

## Scalar pair

Write the transport equation with the sign used by the RHS, $u_t=cD u$.
Let $N=\Delta s\,\mathrm{diag}(w)$ be the block norm and let $D$ include
the skew links, so $ND+D^*N=F$ contains only physical faces.
For each complete four-cell window along a linked chain take

$$
(Lu)_i=-u_{i-1}+3u_i-3u_{i+1}+u_{i+2},\qquad
R=N^{-1} L^*L/64,\qquad D_\pm=D\mp\epsilon R .
$$

Follow the reciprocal twist-and-shift links at fixed $k_y$, with unit
transfer phase. Drop rows crossing an open end. Since $NR=R^*N\succeq0$,

$$
ND_++D_-^*N=F,\qquad N(D_+-D_-)=-2\epsilon NR\preceq0.
$$

With $c^\pm=(c\pm |c|)/2$, the split
$c^+D_+ + c^-D_-=cD-\epsilon|c|R$ has the correct sign in both
directions. This uses the [dual-pair SBP principle](https://doi.org/10.1016/j.jcp.2017.01.042)
with our existing cell-centred norm. Both operators have the same support.
The bias is in the weights. A second upwind term would count the loss twice.

In a uniform interior the amplitude rate due to this term is

$$
-\epsilon |c|\,\sin^6(k\Delta s/2)/\Delta s.
$$

The factor 64 fixes the Nyquist amplitude e-folding time to one crossing
of a cell at unit strength. The scalar native fourth-difference rate is
$-(4/3)d |U|_{\rm diss}\sin^4(k\Delta s/2)/\Delta s$.
Even for identical speeds, matching the rates at Nyquist gives
$\epsilon=4d/3$ and leaves different rates at every intermediate frequency.
In GKW, $d=1$ cancels the downwind outer coefficient for a scalar stencil
with $|U|_{\rm diss}=|c|$. The common `idisp=2` speed and field coupling
invalidate a universal interpretation of that value.

For fixed smooth data the interior perturbation is $O(\Delta s^5)$.
At truncated ends $L$ gives $O(\Delta s^3)$, while the incomplete transpose
sum can cost one inverse spacing, giving $O(\Delta s^2)$ pointwise.
Neither result lowers the corresponding SBP stencil order. These estimates
assume smooth continuation through links, including the coefficients.
Fourier modes need not diagonalize a finite SBP block.

On a closed chain, $F=0$. A stationary scalar mode at $\epsilon>0$ and
$c\ne0$ must have $Lu=0$ by taking the real part of its energy product.
A periodic sequence with vanishing third differences is constant. Thus
each closed chain has exactly one stationary scalar mode. This argument
does not extend to zero characteristic speeds, open chains, the full
driven system or general dispersion errors.

## Coupled characteristics

Let $M$ be the positive kinetic mass before the parallel norm, $h=Hg$ the
stage energy variable and $W=\tfrac12\operatorname{Re}(g^*NMh)$.
The identity uses $H^*NM=NMH$. The stage first applies Ampère's response
to obtain $f$ from $g$, then adds the electrostatic and compressive field
responses to $f$ to obtain $h$. In particular the mixed variable must not
receive the field conversion twice. Fourier multiplicities commute with
the links and can be included in this identity.

Write the signed streaming coefficient $aV$ with positive scale $a$
and fixed diagonal velocities $V$. Put $A=(Ma)^{1/2}$ and $x=Ah$.
The principal term is $M^{-1}AVDx$. On the active planes use the local
field map $H_i$ to define

$$
C_i=M_i^{1/2} H_i M_i^{-1/2},\qquad
T_i=C_i^{1/2}VC_i^{1/2},\qquad
B_i=C_i^{-1/2}|T_i|C_i^{-1/2}.
$$

The validated $C_i$ is symmetric positive definite. Absolute value here
acts on the eigenvalues of the symmetric matrix. On adiabatic zonal lines
$C_i$ uses the local response with the flux-surface average held fixed.
The global stage $h$ still contains that average. The local matrix supplies
a positive weight on those lines, without claiming to diagonalize their
nonlocal field solve.

For row $i$ average the central cells $\bar B_i=(B_i+B_{i+1})/2$.
The added rate and its exact semidiscrete power are

$$
\dot g_{\rm up}=-\frac{\epsilon}{64}(NM)^{-1}A L^*\bar B Lx,\qquad
\dot W_{\rm up}=\operatorname{Re}(h^*NM\dot g_{\rm up})
=-\frac{\epsilon}{64}\sum_i (Lx)_i^*\bar B_i (Lx)_i\le0 .
$$

For frozen local coefficients, $y=C^{-1/2}x$ satisfies
$\dot y=aT Dy-\epsilon a|T|Ry$ in the principal part. Each eigenvector
therefore sees the scalar pair at its own speed $a\lambda(T)$.
With varying coefficients the power identity still holds by the exact
transpose and positivity of each average. The face loss adds independently.
The kernel requires $\bar B_i^{1/2}(Lx)_i=0$ on every row. Constancy
of the unscaled distribution alone need not suffice in varying geometry.

The origin retains its separate [constrained damping](sbp-origin.md) or stays frozen.

## Implementation and limits

At each spatial cell, $C_i-I$ is a low-rank symmetric update whose
magnetic-moment profiles depend only on the gyroaverage factors and not
on $v_\parallel$. The code builds one orthonormal per-species $\mu$ basis
$Q$ of rank $r=1$ (electrostatic and $A_\parallel$) or $r=\min(m_\mu,2)$
(compressive $B_\parallel$) with $(s,k_x,k_y)$ last, as in the state.
For the characteristic correction $B_i-|V|$, writing
$|T_i|=T_i(T_i^2)^{-1/2}T_i$ and expanding $z^{-1/2}=\sum_{p=1}^K
\omega_p/(z+\sigma_p^2)$ with Zolotarev rational poles on the global
nonzero spectral interval of $T_i^2$ eliminates $C_i^{1/2}$:

$$
B_i-|V|=\sum_{p=1}^K \omega_p V\left[(VC_iV+\sigma_p^2 C_i^{-1})^{-1}-(V^2+\sigma_p^2 I)^{-1}\right]V .
$$

Because $C_i-I$ has rank at most three and separates into common
$v_\parallel$ envelopes times per-cell $\mu$ modes, Woodbury reduces each
pole to a scalar division (electrostatic), a $2\times 2$ solve ($A_\parallel$
or $B_\parallel$) or a $3\times 3$ solve (compressive), using even/odd
velocity symmetry on paired grids and the full-velocity form on unpaired
grids. The $v_\parallel$ pole contractions use tiny cell-independent
matrices, avoiding per-cell eigensolves at setup and multi-gigabyte
correction matrices in memory. To average $(B_i+B_{i+1})/2$ without
shifting the full state, JAX shifts the compact basis $Q$ forward,
projects each third difference once against $Q$ and its shifted partner,
applies the Zolotarev core to both incident differences as four real
columns, and shifts only the reduced output back before lifting. The CFL
search slices the spatial factors along the trailing $k_y$ axis.

The CUDA projection kernel forms each complete third difference in shared memory and projects it onto the two incident bases. The pole kernel applies the reduced solves, shifts the second result to its window and zeros incomplete windows. Paired grids share one real matrix between the two parities after changing the sign of the odd field component. On unpaired grids the real block system $\left(\begin{smallmatrix}A&X\\-X&A\end{smallmatrix}\right)$ is equivalent to the complex system with matrix $A-iX$. Both paths require at most a three-dimensional solve per pole.

The CUDA volume kernel folds the diagonal $|V|$ contribution into seven spatial taps on the physical distribution. The field contribution uses the same masked differences on the velocity-independent Maxwellian profile times the gyroaveraged field. The sweep combines the two reduced corrections for each velocity and applies the four transpose taps. It alternates two shared buffers to overlap the next velocity load with the current update. The upwind stage omits the projected curvature solve.

The JAX spatial update uses $Q=ND$ directly. First apply the ordinary block
rows, including the open closures. For each reciprocal link, gather the
four cells on either side once and apply the $8\times8$ difference between
the linked and open matrices. The two outer taps on each side cancel in
this difference. Physical open ends keep their original rows and SATs.

This split lets XLA fuse the block derivative into the spatial update.
Only the corrections at connected faces need separate storage. Curvature
damping shares the local streaming taps. The split changes the order of
floating-point operations while preserving the SBP identity and power
balance in exact arithmetic.

To apply $L^*$, first zero the flux on incomplete windows. If $S$ shifts
one cell forward with zero exterior values, then $S^*$ shifts backward
along the reciprocal links. With $P$ the complete-window mask,
$L=P(S-I)(S^*-2I+S)$. The transpose therefore gathers
$(S^*-2I+S)(S^*-I)P$. With $y$ the masked flux, its four taps give
$y_{i-2}-y_{i+1}+3(y_i-y_{i-1})$. Gathering them directly avoids storing
an intermediate first difference. Missing neighbours contribute zero.

Set $\epsilon=$ `disp_par` explicitly for comparisons. It must be finite
and nonnegative. At zero the volume contribution vanishes. The open-face
work remains. For nonnormal driven systems the instantaneous power on an
old eigenvector cannot bound the change in the eigenvalue. Check residuals,
frequency, mode identity and the RK4 limit for each parameter choice.
A free-energy sign alone provides no turbulent closure calibration.
