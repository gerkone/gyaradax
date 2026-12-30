# Characteristic upwinding for SBP streaming

Use `sbp_damping: upwind` with `parallel_closure: sbp_4_2_linked` on JAX or CUDA. Both damping forms share the open-face SAT, [links](index.md#sbp-linked-interfaces) and skew orbit remainder. The default SBP volume operator is `curvature`. The two forms have different spectral responses.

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

Set $\epsilon=$ `sbp_disp` explicitly for comparisons. It must be finite
and nonnegative. At zero the volume contribution vanishes. The open-face
work remains. For nonnormal driven systems the instantaneous power on an
old eigenvector cannot bound the change in the eigenvalue. Check residuals,
frequency, mode identity and the RK4 limit for each parameter choice.
A free-energy sign alone provides no turbulent closure calibration.

## Two analytic slab checks

Run `python -m verification run CB2 CB3 CB4 recurrence` from the checkout.
The tests in `tests/regression/test_sbp_slab.py` exercise the `sbp_4_2_linked` closure and the nonlinear
RK4 path. These benchmarks solve the **discrete-velocity** equations exactly
in continuous space, with two parallel velocities and four magnetic moments.
They isolate parallel discretization error. The velocity quadrature is
deliberately too small for a Maxwellian Landau damping calculation.

### Coupled waves and initial damping

Use a periodic unit interval in $s$, $B=1$, unit streaming geometry,
no gradients, trapping, drifts or collisions, $\beta=0.01$, $\phi$ and
$A_\parallel$. The two species have unit density and temperature, opposite
unit charges, masses $(1,0.04)$ and parallel speeds $\tau u_a$ with
$\tau=\pm 1$ and $u_a=1/\sqrt{m_a}$. For $k_x=K=0.3$, $k_y=0$ set

$$
g_{a\tau\mu}=Z_a F_\mu J_a(\mu)(e_a+\tau o_a)\,p(s,t),\qquad
F_\mu=\exp(-1-2\mu)/\pi^{3/2},\qquad J_a=J_0(K\sqrt{2m_a\mu}).
$$

Write $w_a=\sum_{\tau,\mu}\Delta v\,w_\mu F_\mu J_a^2$ using the
code's velocity integration weights. Let $U=\mathrm{diag}(u)$ and

$$
P=\sum_a[1-\Gamma_0(m_aK^2/2)],\qquad
b=\frac{\beta U w}{K^2+2\beta w^T U^2\mathbf 1},\qquad
\Gamma_0(x)=e^{-x} I_0(x).
$$

The Poisson and mixed-variable Ampère equations give the amplitudes
$\phi=w^T e/P$ and $A_\parallel=b^T o$. Thus the even and odd parts of
$h$ have coefficients $Ee$ and $Oo$, where
$E=I+\mathbf 1 w^T/P$ and $O=I-2u b^T$. For $p(s,t)=p_0(s-ct)$,
streaming gives $ce=UOo$ and $co=UEe$. For $Q=UOUE$ this yields

$$
c^2=\frac{\operatorname{tr} Q \pm
\sqrt{(\operatorname{tr}Q)^2-4\det Q}}{2}.
$$

Both signs of both speeds are tested. The absolute speeds are
1.35914217 and 9.29540435. The driver uses independent SciPy special
functions and this quadratic, without the solver's characteristic factors.
CB2 to CB4 probe the JAX field and RHS maps on every spatial basis vector,
check invariance of each velocity direction, the signed interior symbol and
the energy balance, and compare the added penalty with the independent
construction of $N^{-1}L^*L/64$. Here $N$ denotes the SBP norm, and $n$ the cell count.

For a sampled harmonic $p_j=\exp(2\pi i m j/n)$, $p^*Np=1$ and
$\|Lp\|^2=64 n\sin^6(\pi m/n)$. Even with the boundary rows, the initial
fractional energy loss per transit is exactly

$$
-\frac{\dot W(0)}{|c|W(0)}=2\epsilon n\sin^6(\pi m/n).
$$

At $n=18$, $m=1$ and $\epsilon=0.1$ this gives $9.87015\times10^{-5}$.
The generator mixes harmonics at the block seam.
Exponentiating the measured spatial generator over one transit gives
a fractional loss of 0.000104865.
The difference illustrates the limitations of extrapolating an initial rate.

### Nonlinear return of a neutral perturbation

Now set both masses to one, $K=1$, with the same quadrature and field
equations. Use the positive fast wave above as a real sinusoidal pump,
with $c=1.58274463$. It has no self-bracket because it is independent of
$y$. Add the **same** perturbation in both species at $v=-1$ and the
first magnetic moment, initially at $k_x=0$ and the first positive $k_y$.
The perturbation has zero charge and current at every wavenumber. Both
species see the same gyroaveraged potential and have the same streaming
velocity, so their equality persists. The pump remains self-consistent.
There is no imposed forcing or reversal of the equations.

With the sign convention of the test, the neutral Fourier amplitude $a$
at fixed $k_y$ obeys

$$
(\partial_t+v\partial_s)a=i k_y\chi_0\sin[x+2\pi(s-ct)]a,\qquad
a(0)=1,
$$

where $\chi_0$ is the cosine amplitude of $J_0(\phi-2vA_\parallel)$ at
that velocity. Integrating along the streaming characteristic gives

$$
a=\exp\{i z(t)\sin[x+2\pi(s-(c+v)t/2)]\},\qquad
z(t)=\frac{k_y\chi_0}{\pi(c-v)}\sin[\pi(c-v)t].
$$

The Jacobi–Anger expansion gives the complex coefficients
$a_m=J_m(z)\exp[2\pi i m(s-(c+v)t/2)]$. Each radial sideband $m$ also
has parallel harmonic $m$, with neutral energy fraction $J_m(z)^2$.
Choose $k_y\chi_0=\pi(c-v)j$, where $j=2.4048255577\ldots$ is the
first positive zero of $J_0$. At $T/2=1/[2(c-v)]$ the initial carrier
vanishes. At $T=1/(c-v)=0.38718501\ldots$ the initial complex state
returns exactly. This is a recurrence of the neutral perturbation only.
The pump continues to propagate. The exact solution assumes untruncated
radial harmonics and continuous $s,t$.

### A prediction for artificial loss

On the neutral component the characteristic speed is $v$. Insert the
exact undamped trajectory into the penalty power and expand the stencil
symbol at fixed harmonic. The time average of
$\sum_m m^6 J_m(z)^2=z^2/2+15z^4/8+5z^6/16$ follows by differentiating
$\sum_m J_m(z)^2 e^{im\theta}=J_0(2z\sin(\theta/2))$ six times at zero.
This gives a leading estimate of the neutral energy loss over the cycle

$$
\frac{\Delta W_{\rm loss}}{W_{\rm neutral}(0)}
\simeq \frac{2\epsilon |v|\pi^6 T}{n^5}
\left(\frac{j^2}{4}+\frac{45 j^4}{64}+\frac{25 j^6}{256}\right).
$$

This is a consistency prediction evaluated on the analytic orbit. Errors
in the wave, the SBP interface, radial truncation and time integration
can all modify the measured loss. The coefficient uses no fitted data.

SBP 4–2, $\epsilon=0.1$, $|m|\le10$, 256 RK4 steps per cycle.
The error is the SBP-weighted relative norm of the complex neutral state
at return, including all retained radial modes. Loss is a fraction.

| $n$ | Predicted loss | Measured loss | Return error |
|---:|---:|---:|---:|
| 18 | 1.728e-3 | 1.761e-3 | 4.792e-2 |
| 36 | 5.399e-5 | 5.392e-5 | 3.237e-3 |
| 72 | 1.687e-6 | 1.677e-6 | 1.739e-4 |

At 18 cells with zero strength the loss was $2.97\times10^{-10}$
and the return error was 0.0518. Conservation alone would miss this error.
Repeating the 0.1 scan with 512 steps and 13 radial
sidebands per direction changed the loss by less than $8\times10^{-9}$
in absolute terms. To repeat the control use
`python -m verification run recurrence --options damping=upwind strength=0.1 --grid substeps=256 --set sidebands=13`.

This special pair plasma tests reversible transfer and spurious loss
under a known shear. It does not calibrate a turbulent sink, model
electron–ion phase mixing or test open-field-line losses.
