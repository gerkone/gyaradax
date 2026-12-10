# Linearized Landau collisions at the gyrotropic Fourier origin

The prototype evolves perturbations $h_a=\delta f_a/F_a$ about zero-flow Maxwellians at a common temperature. Choose units with $k_BT=1$, physical velocities shared by all species, and $F_a=n_a(m_a/2\pi)^{3/2}\exp(-m_av^2/2)$. The symmetric pair factors $\Gamma_{ab}$ include the dimensional Coulomb prefactor. The benchmark sets all pair factors and both densities to unity. Unequal background temperatures require a different linearization.

## Weak operator and stage application

For a single spatial cell, the collision contribution to a stage is $M\dot h=-Kh$, with $M$ the diagonal nodal Maxwellian quadrature. The continuum stiffness is

$$
g^TKh=\frac12\sum_{a,b}\Gamma_{ab}\iint F_a F_b'
\,d_{ab}(g)^T U(w) d_{ab}(h)\,d^3v\,d^3v',
\qquad d_{ab}(h)=\frac{\nabla h_a}{m_a}-\frac{\nabla' h_b'}{m_b},
\quad w=v-v'.
$$

The code replaces each integral by positive corner weights. A parallel and a radial one-sided face difference at the same node define one L-shaped stencil. For a complete stencil their two face midpoints specify one ring $(z,r)$ where $G(m_av^2/2)/m_a=(z,r)$ exactly. Each ring weight uses $2\pi r F_a(z,r)\,\Delta z\,\Delta r$ times one quarter of the originating cell's cut fraction. Incomplete stencils are omitted. The phase-space mass on the left uses cell centres. This is a finite-box quadrature approximation, including at the magnetic axis.

For angular integration, rotate the radial components of the two gradients into their physical directions before taking their difference. Use midpoint angles on $[0,\pi]$ with reflection symmetry. Coincident rings can occur even for different species, and their gradients can differ. The prototype integrates a bounded tensor

$$
U_\epsilon(w)=\frac{|w|^2 I-ww^T}{\max(|w|,\epsilon)^3},
\qquad \epsilon=\tfrac12\min(\Delta z_a,\Delta r_a,\Delta z_b,\Delta r_b).
$$

It equals the Landau tensor outside one half-cell width and satisfies $U_\epsilon(w)w=0$ everywhere. Its short-distance bias is included in the refinement study. For each species density the gradient vanishes, for common parallel momentum the gradient difference vanishes, and for common energy the difference equals $w$. Thus each quadrature term annihilates all three types of invariant. Every term is positive semidefinite. The spectrum test additionally checks for accidental null modes. This construction uses the conservation principle of [Hirvijoki and Adams](https://arxiv.org/abs/1611.07881).

Assembly sums the local gradient products separately and uses weighted mean gradients on each ring for the cross block. This exactly factors the corner-pair sum because the tensor depends only on the two rings and their relative angle. Each unordered pair is assembled once with both reciprocal blocks. Self pairs carry the factor $1/2$.

At each RK stage the solver would gather the origin distribution across species and add $-Kh$ to the weak RHS before the electric-field constraint and mass division. For $D$ active velocity degrees of freedom summed over species, the prototype stores $8D^2$ bytes per spatial cell. Four applications to real and imaginary parts cost approximately $16D^2$ real floating-point operations per cell. At $32\times12$ with two species and 19 distinct cells this gives 85.5 MiB and 179 million operations per step. Assembly temporaries and the validation eigensolve use additional memory. The JSON records one-cell CPU assembly and warm matrix application timings. GPU step time, parity compression, and coupled RK stability require solver integration.

## Independent observables

For unit densities and pair coupling, let $s^2=m_e^{-1}+m_i^{-1}$. A unit electron drift is $h_e=m_ev_\parallel$, and a unit electron temperature perturbation is $h_e=m_ev^2/2-3/2$. Integrating the relative Maxwellian gives the initial electron momentum and energy **losses**

$$
D=\frac23\sqrt{\frac2\pi}\frac1s,\qquad H=\frac{3D}{m_e+m_i}.
$$

In the first integral the angular mean of $U_{zz}$ is $2/(3|w|)$. In the second, the conditional covariance of the electron velocity at fixed $w$ is $I/(m_e+m_i)$, and its conditional mean is parallel to $w$. The validation measures each loss and the corresponding ion gain independently.

For self collisions set $S=m(v_\parallel^2-v_\perp^2/2)$. The initial anisotropy moment loss is $S^T K_{aa} S=12/(5\sqrt{\pi m})$. Indeed $d(S)=\operatorname{diag}(-1,-1,2)w$ in Cartesian coordinates with parallel axis last. Its projected squared length averages to $6|w|^2/5$ over directions; the self pair contributes half the integral. The fractional decay rate divides this loss by $\int F S^2=3$.

The steady electric-field problem uses the signed unit drive $(v_{\parallel e},-v_{\parallel i})$. Solve in mass-scaled coordinates orthogonal to the two density modes, common momentum and common energy. The current is the signed relative flux $J$ in this convention. For $m_e=1$, the dimensionless conductivity is $\sigma_\parallel m_e/(ne^2\tau_e)=J(2/3)\sqrt{2/\pi}$. The reciprocal thermal-force coefficient is the conductive electron heat flux divided by $J$, using heat weight $(m_ev^2/2-5/2)v_\parallel$. At $Z=1$ the standard light-electron reference values are approximately 1.96 and 0.71. They are limiting transport coefficients, while the initial exchange formulas above retain both finite masses. [Braginskii, Transport Processes in a Plasma](https://static.ias.edu/pitp/2016/sites/pitp/files/braginskii_1965-1.pdf)

## Reproduction

From the repository root, run

```sh
OPENBLAS_NUM_THREADS=6 python research/sbp-origin/validation/landau_rates.py --grid 32 12
```

The [recorded runs](../validation/results/landau-rates.jsonl) include grid refinement, doubled angular resolution, equal masses with coincident rings, and a curved cut-domain example. All runs use six one-dimensional thermal standard deviations as the velocity bound. The cut test uses analytic clipped cell fractions at the radial midpoint. The API accepts supplied SBP fractions for runs on solver geometry. The script checks the full mass-scaled spectrum, reciprocal exchange, and the steady residual. Absolute moment and transport errors are reported so the velocity resolution can be judged against the intended observable.

At $m_e/m_i=0.000272$ with 32 angular points, the initial moment columns below give measured loss divided by the analytic loss. The transport columns use the dimensionless conventions above.

| Velocity grid | Drag | Energy exchange | Isotropization | Conductivity | Thermal force |
|---|---:|---:|---:|---:|---:|
| 32 × 12 | 0.94795 | 0.92206 | 0.96271 | 1.9336 | 0.6301 |
| 48 × 24 | 0.98806 | 0.97730 | 0.99083 | 1.9545 | 0.6797 |
| 64 × 32 | 0.99329 | 0.98657 | 0.99487 | 1.9631 | 0.6894 |
| Theory | 1 | 1 | 1 | ≈1.96 | ≈0.71 |

Doubling the angle count on the middle grid changes either transport coefficient by less than $2\times10^{-6}$ in absolute value. The thermal force is the least well resolved of these five observables.

## Axis rings and refined background quadrature

Refining only the kernel quadrature (sub-cell points in both dual cells, the averaged tensor projected off the nominal ring separation at each angle) leaves the $32\times12$ drag at 0.940. The kernel quadrature is not the dominant error. Projection keeps symmetry, the four null modes and the sign to roundoff.

The dominant error is the axis. Dropping incomplete stencils removes the dual region $0<r<\Delta r/2$. With `AXIS` the prototype adds one ring per parallel face at $r=0$ with zero radial gradient, which is exact by symmetry, and dual area $\pi(\Delta r/2)^2\Delta v$. Its bracket still reproduces $G(v^2/2)$ exactly, so the structure is unchanged. One of these rings sits at the velocity origin, where the Landau kernel against a slower species is nearly singular, so axis rings require the sub-cell background quadrature. With one point per cell the drag overshoots to 1.25.

Axis rings with refined quadrature, $m_e/m_i=0.000272$ ([results](../validation/results/landau-axis-sub.jsonl)):

| Grid, sub-points per axis | Drag | Energy exchange | Isotropization | Conductivity | Thermal force |
|---|---:|---:|---:|---:|---:|
| 32 × 12, old (no axis, 1) | 0.948 | 0.922 | 0.963 | 1.934 | 0.630 |
| 16 × 6, 3 | 1.011 | 0.915 | 1.080 | 1.636 | 0.489 |
| 32 × 12, 2 | 0.993 | 0.978 | 1.021 | 1.852 | 0.630 |
| 32 × 12, 3 | 0.996 | 0.978 | 1.022 | 1.850 | 0.629 |
| 48 × 24, 2 | 0.994 | 0.992 | 1.006 | 1.934 | 0.679 |
| Theory | 1 | 1 | 1 | ≈1.96 | ≈0.71 |

The initial exchange rates, whose perturbations are low-order polynomials, become accurate at $32\times12$. The steady transport coefficients do not: the Spitzer response is set by fast electrons and is limited by the grid's resolution of $h$, not by quadrature. The old $32\times12$ conductivity was closer to theory through cancellation of the axis deficit. Prototype assembly at three sub-points per axis costs 52 s per spatial cell; refining only pairs near the singular separation is the obvious reduction.
