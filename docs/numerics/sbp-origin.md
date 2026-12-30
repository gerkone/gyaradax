# Constrained origin for linked SBP

**Status.** The electrostatic origin supports adiabatic and kinetic electrons with `sbp_origin: constrained`, the default for SBP closures. `frozen` leaves the origin unevolved. Origin collisions use the full linearized multispecies Landau operator. The electromagnetic origin supports kinetic electrons with optional parallel magnetic compression. The orbit and field identities were checked to roundoff on dense models and on the benchmark grid (see [Verification](#verification)).

The origin is decoupled from every other mode. No linear row at $k \ne 0$ reads it, and the $E\times B$ bracket has zero coefficient for every triad that touches it. The design therefore changes the origin's own distribution, moments and fields, and nothing else.

For the configured damping forms JAX and CUDA evaluate the same constrained rate on the origin plane. The explicit curvature weights described below are available through JAX preparation only. The fused CUDA volume kernel uses this rate in each Runge–Kutta stage and accumulates moments of the updated distribution. Rebuild the CUDA library when switching to this interface.

## Adiabatic electrons

The periodic origin evolves $x=f/F_M$ with the orbit, numerical dissipation and collisions acting on $h=x+(Z/T)\phi$. The physical current uses $-\mathtt{upar}$ because the stage stores the coefficient on the right-hand side of the streaming equation. The Boltzmann field uses the cut weights $\theta$ in the ion charge and subtracts its flux-surface average. Initialization and restart project out the total charge. The orbit preserves this constraint because $1^T S=0$, and the dissipation annihilates the cell charge directions. The field requires no multiplier solve and admits even and odd parallel grid sizes. Linear eigenmode normalization skips this plane to preserve its physical energy.

## Kinetic electrons

The periodic electrostatic origin requires odd `ns`. Each stage computes the current rate from the species orbits, damping and collisions on $x=f/F_M$. For current rate $r$, the orbit force uses $e_i=(r_i-c)/\sigma_i$, where $c=\sum_i(r_i/\sigma_i)/\sum_i(1/\sigma_i)$. Output fields integrate $S\phi=e$ on the periodic chain and subtract the flux-surface average of $\phi$. Parallel damping projects out the cell charge direction across species. Initialization, restart and each completed RK4 step project the distribution onto zero charge in each cell and uniform parallel current in the cut-cell energy metric.

## Electromagnetic

With kinetic electrons and `nlapar: true`, the origin field solve returns $A_\parallel=0$, so $g=f$ on this plane. The local inductive multiplier supplies the parallel force, and the reported electrostatic potential on this plane is zero. Each stage evaluates the orbit and collisions on $h=Hx$, computes the total unconstrained current rate $R_i$ including damping, and subtracts the force proportional to $R_i/\sigma_i$ in each cell. Initialization, restart and each completed RK4 step project onto zero cell charge and zero cell current in the $\mathsf M H$ metric. Either parity of `ns` is supported.

With `nlbpar: true`, the field solve reports the pressure-balance value below. Without magnetic compression $H=I$. With compression its inverse is a local rank-one update, $H^{-1}y=y+\lambda_i\zeta\sum\mathsf M\zeta y$. Velocity parity leaves the current direction unchanged under this update.

## Why the ordinary stage cannot evolve the origin

At $k_\perp = 0$ the polarization vanishes. With kinetic electrons, quasineutrality becomes the constraint $\rho(s) = 0$ at every $s$, and $E_\parallel$ is the multiplier that maintains it. The current stage instead uses the regularized fields of GKW (Poisson diagonal set to one, an extra constant in the adiabatic surface average), which have no consistent inverse in the SBP energy metric. The output mask avoids that, at the cost of removing collisions at the origin.

A field-coupled origin also needs the orbit to conserve charge cell by cell. The present SBP orbit does not. It streams the scaled variable with amplitude $A = \sqrt{M\,a}$, with $M \propto 1/(|F| F_M)$ and $a \propto |F|$, so $A \propto F_M^{-1/2}$. Between two cells at fixed velocity node the amplitude ratio is $\exp(\mu (B_j - B_i))$, which depends on $\mu$. A distribution with zero charge and zero current can therefore deposit charge in a neighbouring cell. On the benchmark circular geometry the local continuity residual of the production orbit is 1.1 to 1.6 percent of the charge-rate scale on a smooth state.

## Phase-space structure at the origin

Take one species and one magnetic moment $\mu$. With $F = \mathtt{ffun} = \mathbf b \cdot \nabla s$ and $J = 1/|F|$, the phase-space measure is $J\,ds\,dv_\parallel\,d\mu$ up to constants, because $B$ cancels between $d^3x \propto ds/(BF)$ and $d^3v \propto B\,dv_\parallel\,d\mu$. The characteristics are $\dot s = v_R v_\parallel F$ and $\dot v_\parallel = -v_R \mu F\,\partial_s B$. In the normalisation with $F_M \propto \exp(-v_\parallel^2 - 2\mu B)$, the flow is divergence free, $\partial_s(J\dot s) + \partial_v(J\dot v_\parallel) = 0$, and $F_M$ is constant along it.

Write $f = F_M \hat h$. Without fields the origin equation is

$$
J F_M\,\partial_t \hat h = v_R\left(-v_\parallel F_M\,\partial_s \hat h + \mu\,\partial_s B\,F_M\,\partial_{v_\parallel} \hat h\right),
$$

an advection of $\hat h$ by a divergence-free flux. It conserves the free energy $\tfrac12\int J F_M \hat h^2$ and the charge content $\int J F_M \hat h\,dv_\parallel$ per unit $s$, with local continuity $\partial_t q + \partial_s \Gamma = 0$, $\Gamma = \int v_\parallel F_M \hat h\,dv_\parallel$.

## Mixed-flux orbit

On the grid let $N_i$ be the SBP norm, $S = N D$ the skew matrix of the periodic origin chain (the self-link closes both ends), $w_k$ the $v_\parallel$ weight and $\theta_{ik}$ the cut-cell weight defined below. Per cell define

$$
m_{ik} = N_i J_i w_k \theta_{ik} F_{M,ik}, \qquad a_{ik} = w_k \theta_{ik} v_k F_{M,ik}.
$$

$m$ is the energy weight and $a$ the current weight. On a symmetric $v_\parallel$ box, $\sum_k a_{ik} = 0$. Let $C_i$ be a skew velocity matrix with row sums $a_i$, built from the velocity primitive (next section). For every pair of cells joined by $S$ set

$$
X^{ij} = \operatorname{diag}\!\left(\tfrac{a_i + a_j}{2}\right) + \tfrac12 (C_i - C_j), \qquad K^{ij} = -S_{ij} X^{ij}, \qquad K^{ii} = 0,
$$

and evolve $m\,\partial_t \hat h = v_R K \hat h$.

$X^{ij}$ has row sums $a_i$ and column sums $a_j$, and $X^{ji} = (X^{ij})^T$. These three properties alone give the following, for any velocity stencil:

- **Energy.** $K^{ji} = -S_{ji} X^{ji} = S_{ij} (X^{ij})^T = -(K^{ij})^T$, so $K$ is skew and $\tfrac12 \hat h^T m \hat h$ is conserved.
- **Local continuity.** Summing $K^{ij}$ over the output velocity gives $-S_{ij} a_j$, so $N_i\,\partial_t q_i = -(S\Gamma)_i$ with $\Gamma_j = v_R \sum_k a_{jk}\hat h_{jk}$. Charge moves between cells only through the current of the source cell.
- **Maxwellian.** Row sums of $K$ are $-a_i \sum_j S_{ij} = 0$, so $\hat h = $ const is stationary.
- **Electric force.** A potential enters through $\hat h \to \hat h + (Z/T)\phi$. Since $\phi$ is constant in velocity, $K(\phi \otimes 1) = -a \odot (S\phi)$. This is the exact adjoint of the continuity operator, and a constant $\phi$ exerts no force.

In uniform geometry $C_i = C_j$ and the orbit reduces to the production SBP streaming. On the benchmark grid at $\epsilon = 10^{-6}$ the two agree to $5\times10^{-8}$.

## Velocity primitive and the mirror force

Let $H_{ik} = \sum_{l \le k} a_{il}$ be the primitive on the face to the right of node $k$, with $H = 0$ on both closed faces of the box. The second-order skew matrix is $C_{k,k+1} = H_k$. The fourth-order one uses $b_k = -(H_k + H_{k+1})/12$ for $k \le n-3$, $C_{k,k+2} = b_k$ and $C_{k,k+1} = H_k - b_k - b_{k-1}$, with missing $b$ set to zero. Both have row sums $H_k - H_{k-1} = a_k$.

Expanding $X^{ij}$ shows that the edge term $\tfrac12(C_i - C_j)$ produces the mirror force with coefficient $\partial_s H$, and that its zeroth-order part cancels the one from the split streaming term. For the infinite velocity line, $H = -\tfrac12 F_M$ up to quadrature and $\partial_s H = \mu\,\partial_s B\,F_M$, the exact mirror coefficient.

A closed box changes $H$ by a constant offset per cell, namely the primitive of the part of the line below the box. Only the difference of offsets between neighbouring cells enters $C_i - C_j$.

## Energy-surface velocity box

A fixed cutoff $|v_\parallel| \le V$ is not invariant under the orbit, since a particle at $V$ where $B$ is high has $|v_\parallel| > V$ where $B$ is low. For a fixed box the offset is $\tfrac12\exp(-V^2 - 2\mu B_i)$, which varies with $s$ and multiplies the mirror force by $1 - \exp(v_\parallel^2 - V^2)$. At $V = 3$ that is 6 percent weaker at $v_\parallel = 2.5$ and 31 percent weaker at $v_\parallel = 2.8$.

For each $\mu$ the orbit conserves $v_\parallel^2 + 2\mu B$, so the box

$$
v_\parallel^2 \le V^2 - 2\mu\,(B(s) - B_\mathrm{min})
$$

is invariant, and zero flux through its edge is the continuum behaviour. Its offset $\tfrac12\exp(-V^2 - 2\mu B_\mathrm{min})$ is the same in every cell and cancels in $C_i - C_j$, so the interior mirror rows are those of the unbounded line.

On the fixed $v_\parallel$ grid the edge falls between nodes. The cut weight $\theta_{ie}$ of the outermost active node is chosen so that the discrete lower tail, $\sum$ over nodes below the box plus $(1-\theta_{ie})\,a_{ie}$, equals the tail of the cell with $B_\mathrm{min}$. That makes the offsets equal exactly. When $\theta_{ie} < 1/2$ the node is merged into its inner neighbour, whose weight becomes $1 + \theta_{ie}\,a_{ie}/a_{i,e+1}$; the tail and the offset are unchanged. If the cut reaches the innermost pair, it retains its fractional weight because no distinct inner pair can receive its current. On the benchmark grid the merged weights lie in $[1/2, 3/2)$. Uniform $B$ returns the original grid. Merging every cut node instead dropped 912 nodes on the benchmark grid at $\epsilon = 10^{-6}$.

Neighbouring cells can have different active sets. In $X^{ij}$, built for the cell with the smaller set as output, a row for a node outside that set has zero sum. It is moved onto the outermost active node on the same side, which keeps both margins. The transposed block follows from $X^{ji} = (X^{ij})^T$.

## Electrostatic constraint

Stack blocks $b = (\text{species}, \mu)$ with weight $c_b = n\,w_\mu$ and write $\mathsf M = c\,T\,m$, $\mathsf K = c\,T\,v_R K$. The charge content per cell is $Q x = \sum_b c_b Z \sum_k m \hat h$ and the total current is $A x = \sum_b c_b Z v_R \sum_k a \hat h$. The orbit gives $Q\,\partial_t x = -S A x$, in which $\phi$ does not appear because $\sum_k a = 0$.

Keeping $\rho = 0$ therefore requires the hidden constraint $S A x = 0$, and $\phi$ follows from $\partial_t(S A x) = 0$. With the current rate $R x = A \mathsf M^{-1} \mathsf K x$ and the cell conductivity $\sigma = \sum_b c_b (Z^2/T) v_R^2 \sum_k a^2/m > 0$,

$$
(S^T \sigma S)\,\phi = S^T R x .
$$

These are least-squares normal equations, so a solution always exists. Only $S\phi$ enters the force, so components of $\phi$ in $\ker S$ carry no force. The multiplier work is $-\Gamma^T S \phi = \phi^T S \Gamma = 0$ on the constraint set, so the constrained orbit conserves energy exactly.

**ns must be odd.** The periodic SBP derivative has $\ker S = \{1\}$ for odd $n_s$ and $\ker S = \{1, c\}$ for even $n_s$, with $c$ close to the alternating vector. On even grids $S A x = 0$ allows a current $\alpha 1 + \beta c$, and no $E_\parallel$ can change $\beta$. The force changes the current at rate $\sigma S\phi$, and $S\phi \perp \ker S$. A rate along $c$ would need $\sigma^{-1}c \perp c$, which is impossible since $\sigma > 0$. On the benchmark grid this checkerboard current grew to 13 percent of the ion current from a smooth start. Adding a second multiplier along $c$ is exact but applies a force that is not the gradient of any potential (median 1 percent of the gradient field, up to 59 percent). Projecting it out each step adds damping of order $\Delta t$. The design requires odd $n_s$ for electrostatic runs with kinetic electrons and the constrained origin.

## Electromagnetic constraint

At $k_\perp = 0$ Ampère's law forces zero parallel current in every cell, $A x = 0$. The inductive field is unrestricted, so the multiplier is the local field $e = R x / \sigma$ and needs no gradient structure. Charge stays zero because $Q\,\partial_t x = -S A x = 0$. Even $n_s$ is allowed.

$B_\parallel$ follows from local perpendicular pressure balance. The stage coefficient in $h$ is $\zeta_b=2\mu_b\hat J_1(0)=2\mu_b$ on active nodes, since $2J_1(x)/x$ tends to one. The pressure source in the field solve carries $\beta/2$ and a local velocity integral. Since $\mathsf M$ includes the spatial measure $w_i=\mathrm{norm}_i/(B_i |F_i|)$, set $\lambda_i=\beta/(2w_i)$ and $s_i=\sum \zeta^2 \mathsf M$ over cell $i$. Then

$$
B_{\parallel i} = -\kappa_i \sum \zeta\,\mathsf M\,x, \qquad \kappa_i = \frac{\lambda_i}{1 + \lambda_i s_i}, \qquad \hat h \to \hat h + \zeta B_\parallel .
$$

Write $x \mapsto \hat h = H x$. The energy $\tfrac12 x^T \mathsf M H x$ uses the symmetric metric $\mathsf M H = \mathsf M - \kappa (\mathsf M\zeta)(\mathsf M\zeta)^T$ per cell. It is positive definite because $\kappa_i s_i = \lambda_i s_i/(1 + \lambda_i s_i) < 1$. The multiplier does no work because $\Gamma(\hat h) = \Gamma(x) = 0$.

The code evolves the mixed variable $g$, whose map to $f$ has a zero eigenvalue at the origin. The constrained origin evolves $f$ with $\Gamma(f) = 0$ there.

## Dissipation and collisions

For dissipative terms with a free-energy sign, write $\mathsf M\,\partial_t x = -D x$ with $D$ symmetric positive semidefinite, so it removes energy at rate $x^T D x$. Its charge rate is zero when $D$ annihilates $u_i$, the vector equal to $Z/T$ on every node of cell $i$.

- **Parallel curvature damping.** The current form $D_0 = \Phi^T \delta^T G \delta \Phi$, with $\delta$ the periodic second difference along $s$ acting on $f = \Phi x$, creates local charge. It is wrapped as $P^T D_0 P$ with $P = I - U (U^T \mathsf M U)^{-1} U^T \mathsf M$, which is local to each cell. $P x = x$ whenever $Q x = 0$, so on the constraint set the damping equals $D_0$ exactly.
- **$v_\parallel$ fourth-difference dissipation.** $L^T K L$ on $x$ per cell, with $L$ the second difference over interior active nodes only, so $L 1 = 0$ and each species keeps its density in every cell. This acts on $f/F_M$, where the current operator acts on $f$.

With $B_\parallel$ the numerical dissipation enters as $-H^{-T} P^T D P$, with $P$ built from $H^{-1} u_i$ in the metric $\mathsf M H$. It conserves charge exactly, preserves the raw quadratic dissipation on the constraint set, and gives $\partial_t(\tfrac12 x^T \mathsf M H x) = -x^T P^T D P x$.

All dissipative current rates enter $R x$, so the multiplier keeps the constraint set invariant.

### Projected curvature on cut cells

When [preparing projected curvature](index.md#projected-curvature-with-explicit-weights-on-jax), use the supplied row weight $c_i$ at the origin. Take the unscaled periodic second difference $L$ of the orbit variable $h$. This is $x+u\phi$ for adiabatic electrons, $x$ for kinetic electrostatics and $Hx$ with magnetic compression. The projection below removes $u\phi$ for any potential. The velocity dissipation and collision operators are unchanged.

For each velocity node let $t_i=\min(\theta_{i-1},\theta_i,\theta_{i+1})$. This is the largest common quadrature fraction bounded by the three cut weights, including merged cells. Let $D_i$ be the diagonal cell mass $\mathsf M_i/N_i$ with $\theta_i$ replaced by $t_i$. A missing node deletes its entire row, including its transpose contributions. Every retained row uses three samples at the same velocity. No velocity extrapolation is needed.

For $B_\parallel$ use the inverse pressure response of this common quadrature. Otherwise take $\lambda_i=0$. Define

$$
W_i=D_i+N_i\lambda_i(D_i\zeta)(D_i\zeta)^T,\qquad
R_i=W_i-\frac{(W_i u)(W_i u)^T}{u^T W_i u},\qquad
\mathsf M\dot x_d=-L^T\operatorname{diag}_i(c_i R_i)Lh .
$$

The rank-one subtraction removes charge from each row. Projecting after differencing avoids spatial variation of cell averages when the active velocity set changes. The common box contains the innermost active nodes, so $u^T W_i u>0$. Each $R_i$ is positive semidefinite by Cauchy-Schwarz, with $R_i u=0$. Thus the charge rate vanishes in every cell. Apply the current multiplier to the total rate as above. It does no work on admissible states, so $\dot W_d=-\sum_i c_i(Lh)_i^*R_i(Lh)_i\le0$.

Every profile $h_{ik}=a_k+u_k b_i$ on active nodes has zero parallel work. This includes the stationary $h(\mu)$ family. A general function of particle energy can vary with $s$ at fixed velocity and need not be annihilated. On a uniform box $W_i H_i=\mathsf M_i/N_i$, giving ordinary scalar curvature on cell-neutral states. For smooth profiles and bounded weights each retained difference is $O(\Delta s^2)$, hence the summed work is $O(\Delta s^3)$ at fixed velocity resolution. This is a work estimate. Truncating rows at changing velocity cuts can reduce pointwise accuracy. Rows on active intervals shorter than three cells contribute no parallel damping.

### Collisions on the energy box

The velocity box closes the total normal collision flux. Write $f_a=F_a(1+h_a)$ with $F_a$ a Maxwellian of density $n_a$ and temperature $T_a$. Use physical velocities $v=c_a(\hat v_\parallel,\sqrt{2\mu B}\,\mathbf e_r)$, where $c_a=\sqrt{2T_a/m_a}$. The pair bracket is $d_{ab}(g)=\nabla g_a/m_a-\nabla' g_b'/m_b$. In the conservative Landau form it acts on the test function and on $\ln f$, with weight $f_a f_b'$. [Hirvijoki and Adams (2017)](https://doi.org/10.1063/1.4979122)

With fixed backgrounds we omit the zeroth-order equilibration $C(F_a,F_b)$. Varying $\ln f$ gives $d_{ab}(h)$. Varying the weight gives the second term below. In a parallel cell of spatial measure $w_i$, the physical Maxwellian mass $M_0$ and positive-sign stiffness $K$ obey $M_0\dot h=-Kh$ for collisions alone.

The Landau operator matches evolved species to collision backgrounds by mass, charge, temperature and density. Additional backgrounds have fixed Maxwellians with zero perturbation. Fixed-only backgrounds act on each target independently. A list that includes evolved backgrounds must include all evolved species for reciprocal pair collisions.

$$
g^TKh=\frac{w_i}{2}\sum_{ab}\gamma_{ab}\iint F_aF_b'\,d_{ab}(g)^TU(w)
\left[d_{ab}(h)+(h_a+h_b')(v'/T_b-v/T_a)\right]\,d^3v\,d^3v',\qquad w=v-v'.
$$

#### Velocity integration

The Coulomb tensor is $U(w)=(|w|^2 I-ww^T)/|w|^3$. Its singularity at equal physical velocities is integrable. The two species have the same normalized grid, so the one with larger thermal speed has wider cells in physical velocity. Use two Gauss–Legendre points per direction inside those cells and the midpoint on the other grid. This staggers the samples, including for self collisions. The factor of one half for a self pair already includes both orientations of the bracket. For distinct species with equal thermal speeds average both assignments. Use the same quadrature for both directions of momentum and energy exchange.

For a sample $(z,r)$ around a cell centre $(z_0,r_0)$ the two-dimensional Gauss weight is the supplied cut-cell mass times
$(r/r_0)\exp[(z_0^2+r_0^2-z^2-r^2)/c_a^2]/4$.
In each direction interpolate the two face differences linearly to the sample. With local coordinate $\xi=2(x-x_0)/\Delta x$, the derivative is $[(1-\xi)D_-+(1+\xi)D_+]/2$. Integrate this derivative from the centre along each coordinate to reconstruct the perturbation in the unequal-temperature term. Reflection makes the inner radial difference zero at the axis. When only one face is available, sample that face with half the original midpoint weight in that direction. Omit cells missing both faces in a direction. The derivative of the kinetic energy then gives the sample velocity exactly, including at the boundary.

For $d=|w|$, let $b=(z-z')^2+(r-r')^2$, $f=b+4rr'$ and $m=1-b/f$. The gyroangle averages of $1/d$ and $1/d^3$ are $2K(m)/(\pi\sqrt f)$ and $2E(m)/(\pi b\sqrt f)$, respectively, with complete elliptic integrals in the parameter convention. Obtain the projected tensor by angular moments, expanding near the axis to avoid subtractive cancellation. Pairs coincident to floating-point precision, possible at collapsed boundaries, are omitted. No grid-scale speed cutoff enters the denominator. Since $U(w)w=0$, the extra force is $(1/T_b-1/T_a)U(w)v'$. Contract with the slower velocity to reduce cancellation.

The test functions $1$ in each species, $m_a v_\parallel$ and $m_a v^2/2$ have brackets zero, zero and $w$, respectively. They are exact left null vectors at all temperatures. At common temperature the extra force vanishes angle by angle, $K$ is symmetric positive semidefinite and all these modes are also right null vectors. At unequal temperatures $K$ is nonsymmetric and a common drift generally has a nonzero rate. Translating both Maxwellians translates their background equilibration, whose derivative is present even when the background source itself is omitted. Free-energy decay is then not guaranteed.

#### Assembly and application

For a self pair the two derivatives supply $(m_a c_a)^{-2}$, the Coulomb tensor supplies $c_a^{-1}$ and the normalized weights supply $n_a^2$. Assemble one dimensionless self matrix per spatial cell and multiply it by $w_i\gamma_{aa} n_a^2/(m_a^2 c_a^3)$ for each kinetic species. For the cross terms a tile accumulates only the rows touched by its derivative and value stencils. Accumulate local drift moments before applying the sparse stencils. This keeps assembly quadratic in the velocity node count for fixed species count.

Parallel velocity reflection $J$ commutes with the collision matrix, even at unequal temperatures. Average $K$ with $JKJ$ to enforce this symmetry to roundoff. In mirrored order the row blocks are $[A,B]$ and $[B,A]$. Apply $A+B$ to $(h_-+Jh_+)/2$ and $A-B$ to $(h_--Jh_+)/2$. Add and subtract the two products to recover the nodal rate. On odd grids the central node appears in both halves. Its odd coefficient vanishes and its even column gets half weight.

Store two real FP64 matrices of width $n_{\rm species}\lceil n_{v_\parallel}/2\rceil n_\mu$ per spatial cell. When field strength, spatial measure, particle weights and cut fractions match under field-line reversal at the grid symmetry tolerance (relative $2\times10^{-13}$, zero absolute), each reflected pair shares both matrices. This allows for rounding of the geometry while requiring identical active cells. The real and imaginary parts of the distribution are separate columns. For the reported electrostatic potential only the odd sector contributes to the current. Precompute $K^T R^T d$ for the current dual $d$, so the collision contribution is one negative dot product per cell.

#### Normalization and the test-particle limit

The physical velocity quadrature $M_0$ includes $n_a$ and the kinetic cut fraction. The stage uses a unit-density Maxwellian and energy quadrature $\mathsf M=R M_0$ with $R_a=T_a$. It subtracts $RKh$ before imposing the current constraint and dividing by $\mathsf M$. With magnetic compression $h=Hx$, the collision contribution to the stage free-energy rate is $-\mathrm{Re}(h^* RKh)$. At common temperature the two metrics are proportional for arbitrary species densities.

Let $\Gamma^{a/b}=Z_a^2Z_b^2\nu L_{ab}n_b/T_a^2$ denote the directional GKW coefficient, absorbing the reference logarithm into $\nu$ for a frequency override. The convolution of $U$ tends to $n_b(I-\mathbf e_v\mathbf e_v^T)/|v|$ at high speed. Two target derivatives contribute $1/(m_a c_a)^2$ and the kernel contributes $1/c_a$. Matching $\gamma_{ab}n_b/(m_a^2c_a^3)$ to $\sqrt{T_a/m_a}\,\Gamma^{a/b}/2$ gives $\gamma_{ab}=\sqrt{2}\,\Gamma^{a/b}T_a^2/n_b=\sqrt{2}\,Z_a^2Z_b^2\nu L_{ab}$. The reverse direction follows with the same coupling. Both electron-ion logarithms use the electron temperature. Physical velocity normalization here uses $T_a,m_a$ even if a streaming coefficient is overridden.

More explicitly, set $u=|v|/c_a$, $x=u c_a/c_b$ and $E=\mathrm{erf}(x)$. The Maxwellian convolution is the Hessian of $\int |v-v'|F_b'\,d^3v'$. Its transverse and longitudinal eigenvalues, in target units after extracting the stage speed $\sqrt{T_a/m_a}$, are GKW's $D_{\theta\theta}=\Gamma^{a/b}[(2-x^{-2})E+E'/x]/(4u)$ and $D_{vv}=\Gamma^{a/b}[E/x^2-E'/x]/(2u)$. With $h_b=0$, the flux in $h_a$ contains $\nabla_u h_a+2(T_a/T_b-1)\mathbf u h_a$. Writing it in $\delta f_a$ restores the Maxwellian gradient and gives $F_v=2u(T_a/T_b)D_{vv}$. A fixed adiabatic electron background uses this same pair sum with $h_e=0$ on the uncut normalized ion grid scaled to $c_e$. The unperturbed ion state $h_i=0$ stays fixed. A density perturbation of colder ions can gain energy from the electron bath.

For the initial drag of a Maxwellian with small mean velocity $V$ against a stationary Maxwellian, integration by parts gives a force density $-2\gamma_{ab}n_an_b(1/m_a+1/m_b)\langle w/|w|^3\rangle$. The relative velocity is Gaussian with mean $V$ and component variance $\sigma^2=T_a/m_a+T_b/m_b$. Its linear moment is $\sqrt{2/\pi}\,V/(3\sigma^3)$, from the enclosed Gaussian probability at small radius. Dividing by $n_a m_a V$ gives the fractional momentum loss $2\sqrt{2/\pi}\,\gamma_{ab}n_b(1/m_a+1/m_b)/(3m_a\sigma^3)$.

The origin always applies the full linearization when collisions are enabled. The five GKW switches for pitch angle, energy scattering, friction and conservation corrections select terms only at nonzero wave number.

## Time integration

Each RK4 stage applies the constrained generator. After each step the state is projected onto the constraint set orthogonally in the energy metric, $x \leftarrow x - Y^{-1} G^T (G Y^{-1} G^T)^{+} G x$, with $Y=\mathsf M H$ on active nodes and $G = [Q; SA]$ (electrostatic) or $[Q; A]$ (electromagnetic). The projection cannot increase energy and only removes roundoff drift. Initial data must be projected the same way.

## Verification

Scripts and results are local tooling and are not part of the repository. Each value is the largest normalized residual over the cases listed.

| Property | Dense models | Benchmark grid |
|---|---:|---:|
| Orbit skew, continuity, Maxwellian, force adjoint | $\le 2\times10^{-15}$ | $\le 2\times10^{-15}$ |
| Interior mirror equal to the unbounded line (energy box) | $\le 4\times10^{-15}$ | $\le 8\times10^{-15}$ |
| Constraint set invariant | $\le 4\times10^{-14}$ | $\le 2\times10^{-14}$ |
| Constrained generator energy-skew, or rate $= -x^T D x$ | $\le 2\times10^{-14}$ | $\le 9\times10^{-17}$ |
| Dissipation charge rate | $\le 1.1\times10^{-15}$ | not run |
| RK4 plus projection: constraint drift, energy increase | $\le 3\times10^{-15}$, 0 | not run |

Dense models: one species with $\mu$ from 0.6 to 6, or ions and electrons ($v_R$ ratio 5) with three $\mu$; $n_s$ 16 and 17; $B_\parallel$ off and on with $\kappa s$ up to 0.75. Benchmark grid: `configs/kinetic/nonlinear/benchmark.yaml` geometry (circular, $q$ 3.16, $\hat s$ 3.82, $\epsilon$ 0.19), $32 \times 12$ velocity grid, mass ratio 0.000272, $n_s$ 19 (electrostatic) and 18 (electromagnetic), fourth-order velocity stencil, about 14,600 unknowns.

For $m_e/m_i=0.000272$, unit densities, $T_i=1$ and collision-frequency override 0.002, the table gives the initial fractional electron momentum losses on uniform-field grids.

| $T_e/T_i$ | $12\times6$ | $24\times12$ | $40\times20$ | Continuum |
|---|---:|---:|---:|---:|
| 1 | 0.079886 | 0.080307 | 0.080386 | 0.080362674 |
| 2 | 0.029470 | 0.029625 | 0.029654 | 0.029653179 |

In the nine-cell $12\times4$ cut-grid tests, relative left-null residuals for density, momentum and energy are below $3\times10^{-16}$ for both temperatures and for a three-species mixture. Relative momentum and energy exchange imbalances through the isolated stage stay below $5\times10^{-14}$. At equal temperature the active stiffness has exactly four null modes for two species. With a fixed electron background at $T_e/T_i=1.72$, the ion drift loss differs from the analytical Maxwellian convolution by at most 0.68% at $12\times4$ and 0.22% at $24\times12$ using the same ion integration.

For a unit-temperature mixture with unit densities, perturb the first species by $h_1=v^2/c_1^2-3/2$. The initial heat gain of species two is $2\gamma_{12}\sqrt{2/\pi}/[(m_1+m_2)\sqrt{1/m_1+1/m_2}]$. Conditioning on relative velocity leaves a transverse variance of $1/(m_1+m_2)$ in each of two directions. The mean inverse relative speed supplies the remaining factor. On the $40\times20$ uniform-field test grid the errors were 0.034% for masses $(1,1.5)$ and 0.017% for $(1,0.000272)$. The drag and heat checks use the same staggered operator as the constrained stage. Run them with `python -m pytest tests/unit/test_landau_operator.py -k landau`.

For two kinetic species at $32\times12$ velocity nodes and 19 spatial cells, the FP64 matrices occupy 42.75 MiB, or 22.5 MiB with field-line reflection. Full nodal storage would take 85.5 MiB. The representation retains all species blocks and uses no rank truncation.

## Open items

1. Validate collisional relaxation on production grids, including the first magnetic-moment row.
2. Run long nonlinear electromagnetic comparisons against master on production grids.
