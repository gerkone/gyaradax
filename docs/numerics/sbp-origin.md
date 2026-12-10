# Constrained origin for the SBP closures

**Status.** The electrostatic origin supports adiabatic and kinetic electrons with `sbp_origin: constrained`. The default is `frozen`. Origin collisions support pitch scattering alone or all three collision terms, with either self moment correction. The electromagnetic origin supports kinetic electrons with optional parallel magnetic compression. The orbit and field identities were checked to roundoff on dense models and on the benchmark grid (see [Verification](#verification)). The collision energy rate is nonpositive for pairs with unit equilibrium ratio, including pitch-only pairs at any temperature.

The origin is decoupled from every other mode. No linear row at $k \ne 0$ reads it, and the $E\times B$ bracket has zero coefficient for every triad that touches it. The design therefore changes the origin's own distribution, moments and fields, and nothing else.

The JAX and CUDA backends evaluate the same constrained rate on the origin plane. The fused CUDA volume kernel uses this rate in each Runge–Kutta stage and accumulates moments of the updated distribution. Rebuild the CUDA library when switching to this interface.

## Adiabatic electrons

The periodic origin evolves $x=f/F_M$ with the orbit, numerical dissipation and collisions acting on $h=x+(Z/T)\phi$. The physical current uses $-\mathtt{upar}$ because the stage stores the coefficient on the right-hand side of the streaming equation. The Boltzmann field uses the cut weights $\theta$ in the ion charge and subtracts its flux-surface average. Initialization and restart project out the total charge. The orbit preserves this constraint because $1^T S=0$, and the dissipation annihilates the cell charge directions. The field requires no multiplier solve and admits even and odd parallel grid sizes. Linear eigenmode normalization skips this plane to preserve its physical energy.

## Kinetic electrons

The periodic electrostatic origin requires odd `ns`. Each stage computes the current rate from the species orbits, damping and collisions on $x=f/F_M$. For current rate $r$, the orbit force uses $e_i=(r_i-c)/\sigma_i$, where $c=\sum_i(r_i/\sigma_i)/\sum_i(1/\sigma_i)$. Output fields integrate $S\phi=e$ on the periodic chain and subtract the flux-surface average of $\phi$. Parallel damping projects out the cell charge direction across species. Initialization, restart and each completed RK4 step project the distribution onto zero charge in each cell and uniform parallel current in the cut-cell energy metric.

## Electromagnetic

With kinetic electrons and `nlapar: true`, the origin field solve returns $A_\parallel=0$, so $g=f$ on this plane. The local inductive multiplier supplies the parallel force, and the reported electrostatic potential on this plane is zero. Each stage evaluates the orbit and collisions on $h=Hx$, computes the total unconstrained current rate $R_i$ including damping, and subtracts the force proportional to $R_i/\sigma_i$ in each cell. Initialization, restart and each completed RK4 step project onto zero cell charge and zero cell current in the $\mathsf M H$ metric. Either parity of `ns` is supported.

With `nlbpar: true`, the field solve reports the pressure-balance value below. Without magnetic compression $H=I$. With compression its inverse is a local rank-one update, $H^{-1}y=y+\lambda_i\zeta\sum\mathsf M\zeta y$. Velocity parity leaves the current direction unchanged under this update.

## Why the default origin is frozen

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

$B_\parallel$ follows from local perpendicular pressure balance. The stage coefficient in $h$ is $\zeta_b=2\mu_b\hat J_1(0)=\mu_b$ on active nodes, using the perpendicular Ampère operator's zero-mode value of one half. The pressure source in the field solve carries $\beta/2$ and a local velocity integral. Since $\mathsf M$ includes the spatial measure $w_i=\mathrm{norm}_i/(B_i |F_i|)$, set $\lambda_i=\beta/(2w_i)$ and $s_i=\sum \zeta^2 \mathsf M$ over cell $i$. Then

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

### Collisions on the energy box

The energy face is invariant under streaming and the mirror force. Collisions use a separate boundary condition of zero total normal velocity flux. In the $(v_\parallel,r)$ plane with $r=\sqrt{2\mu B}$, the domain at each $s_i$ has $r\ge0$, the existing upper $r$ cutoff, and $v_\parallel^2+(1-B_\mathrm{min}/B_i)r^2\le V^2$. The pitch and energy diffusion tensors contribute to the same normal flux, including the mixed derivatives. Closing the rectangular GKW stencil restores density conservation on the full grid, but its symmetric part in the origin metric has positive eigenvalues even for self-collisions. For the uncorrected ion self stencil on the $32\times12$ benchmark grid, the normalized density residual is $1.5\times10^{-16}$, the target Maxwellian residual is $5.2\times10^{-4}$, and the maximum positive energy-rate eigenvalue is $1.3\times10^{-5}$ relative to the spectral radius of the symmetric part. The Xu correction increases that last ratio to $5.8\times10^{-4}$.

The collision operator uses a corner form whose weights are the orbit mass. For self-collisions or an equal-temperature pair with all three GKW pieces enabled, diffusion and friction combine in $F_M\nabla_v x$, with the GKW pitch and radial coefficients $D_{\theta\theta}$ and $D_{vv}$ as eigenvalues of the diffusion tensor $T = D_{\theta\theta}\,\hat t\hat t^T + D_{vv}\,\hat n\hat n^T$, where $\hat n$ and $\hat t$ are the radial and tangential directions about the velocity origin. Each active node $j$ has four quadrants $(\sigma_v,\sigma_r)\in\{\pm1\}^2$. In each quadrant the corner gradient is

$$
g_{j\sigma} = \left(\sigma_v\frac{x_{j+\sigma_v\hat v}-x_j}{\Delta v_\parallel},\ \sigma_r\frac{x_{j+\sigma_r\hat r}-x_j}{\Delta r}\right),
$$

and a component is zero when that neighbour is not an active node: across the axis, across the box face, at a merged node, or beyond the $\mu$ cutoff. The stiffness is

$$
y^T D x = \sum_j \frac{\mathsf M_j}{4} \sum_{\sigma} g_{j\sigma}(y)^T\, T_j\, g_{j\sigma}(x),
$$

with $\mathsf M_j$ the orbit mass of node $j$ (it contains $F_M$, the cut weight and the merge) and $T_j$ evaluated at the node. Each term is a positive weight times a quadratic form in $T_j \succeq 0$, so $D$ is symmetric positive semidefinite. Corner gradients vanish on constants, so $D1=0$ separately for each species and parallel cell, which gives local density conservation and stationary Maxwellian density perturbations. Missing neighbours contribute no flux, which is the zero normal flux condition on the box face and regularity at the axis. The operator is a 9-point stencil per node like GKW's, with symmetric mixed terms, and it needs no geometric quadrature or extrapolation.

A Galerkin weak form with bilinear functions in $(v_\parallel, r)$, integrated over the clipped panels, has the same exact properties but was rejected. Its first-row hat function integrates to $9/8$ of the GKW midpoint mass $r_0\,\Delta r$, so the collision rate in that row is $12.5\%$ too large at every resolution. No partition of unity can match the midpoint mass in that row while matching it in the interior. The corner form avoids this because its weights are the mass.

For the optional self-collision moment correction, use $D_\mathrm{self}\leftarrow P_m^T D_\mathrm{self}P_m$, where $P_m$ is the orthogonal projector in the cut-cell Maxwellian mass metric off $v_\parallel$ and the mass-centred $v_\parallel^2+2\mu B$. This retains the sign, annihilates both moments, and leaves the constant mode unchanged. The pair operators retain the momentum and energy exchange of the fixed-background GKW test-particle model. This projected form is not GKW's Xu correction, which the $k \ne 0$ modes keep. The difference is acceptable because the origin is decoupled from them.

Pitch-angle scattering alone conserves energy exactly, because the continuous operator annihilates every function of speed. The corner form annihilates only constants, and on the S2 relaxation test it lost 2.6 % of the energy. With pitch scattering alone, every pair is therefore projected off the mass-centred energy with the same $P_m$. This keeps the sign and density conservation and makes the energy rate zero to roundoff. It is part of the pitch-only operator, not an option.

With $B_\parallel$ the collisions act on $h = Hx = x + \zeta B_\parallel$, as the gyrokinetic collision operator does: $\mathsf M\,\partial_t x = -D H x$. Because $\mathsf M H$ is symmetric, the energy rate is $\partial_t(\tfrac12 x^T \mathsf M H x) = -(Hx)^T D (Hx)$. The rate is nonpositive when every pair has unit equilibrium ratio. Particle conservation makes the species constants left null vectors of $D$, so $U^T D = 0$ and the charge rate vanishes without a projection. This also holds for unequal-temperature pairs. The $-H^{-T} P^T D P$ form of the numerical dissipation is not used for collisions. It matches neither $C(f)$ nor $C(h)$, and $H^{-T}$ adds a term proportional to $\mathsf M\zeta$ that is nonlocal in velocity.

### Unequal-temperature pairs

In target thermal units, the GKW coefficients satisfy $F_v/(2|v|D_{vv})=T_a/T_b$. Thus the pair equilibrium is $F_{ab}\propto\exp[-(T_a/T_b)(v_\parallel^2+2\mu B)]$. Applying the same corner form to $f/F_{ab}$, with weights $\mathsf M_j F_{ab}/F_M$, gives the origin dissipation matrix $D_{ab}\operatorname{diag}(F_M/F_{ab})$, where $D_{ab}$ is the symmetric stiffness with equilibrium weight $F_{ab}$. The pair conserves particles, so the constant remains a left null vector. For unequal temperatures the right action on the constant is generally nonzero. A positive semidefinite symmetric part would require that a vector with zero quadratic form also belong to its kernel. The fixed-background pair therefore permits positive free-energy rates in the target Maxwellian metric. This also occurs on the actual constraint set. With the earlier weak-form operator at $T_e/T_i=1.72$ and collision-frequency override $0.1$, the combined self and pair operator with the self moment correction has an electrostatic state with constraint residual below $9\times10^{-15}$ and $\dot E/E=+2.27\times10^{-4}$, made of a locally charge-balanced Maxwellian perturbation plus a small even-in-$v_\parallel$ correction. The argument does not depend on the discretization. The symmetric part of the corner operator is block diagonal over cells and species, so its largest positive eigenvalue bounds the free-energy growth rate: $1.8\times10^{-4}$ for ions and $1.1\times10^{-2}$ for electrons in code units. The collision operator alone does not grow. With $W = \operatorname{diag}(F_M/F_{ab})$, $\mathsf M^{-1} D_{ab} W$ is similar to the symmetric positive semidefinite $W^{1/2}\mathsf M^{-1/2} D_{ab}\mathsf M^{-1/2} W^{1/2}$. Its spectrum is therefore real and nonnegative, and it dissipates the energy of $f/F_{ab}$ in the metric $\mathsf M W^{-1}$. Only the sign of the energy that the orbit conserves, built on $F_M$, is lost.

### Collision spike verification

Benchmark grid, $32\times12$, merge below $1/2$, collision-frequency override $0.1$. Per cell and species, the corner self, pair and combined operators conserve density, are symmetric and positive semidefinite, and leave their equilibrium stationary to $2\times10^{-15}$ relative. The projected self operator conserves both corrected moments to $3\times10^{-16}$. With benchmark temperatures the pair loses symmetry and target stationarity, as derived above.

Both SBP closures were run with the full equal-temperature operator on the benchmark geometry, $n_s=19$ electrostatic and $n_s=18$ electromagnetic, including $\max_i(\kappa_i s_i)=0.75$ with $B_\parallel$, and collisions acting on $h$. Benchmark temperatures with self-collisions were run in electrostatic and in electromagnetic `sbp_4_2` with $B_\parallel$. In all eight cases the collision current rate enters the multiplier, the constraint set is invariant to $8\times10^{-17}$, the collision charge rate is below $4\times10^{-15}$, and the free-energy rate equals $-(Hx)^T D(Hx)$ to $1.1\times10^{-15}$. 200 projected RK4 steps at $2.25$ divided by the sum of the orbit norm bound and a power-iteration estimate of the collision norm gave no energy increase. Step sizes were $9.5\times10^{-4}$ to $1.5\times10^{-3}$ in code units, about 0.8 of the RK4 limit for the estimate. RK4 is not strongly stable for every semibounded operator, so the absence of energy growth is observed, not guaranteed.

The corner operator is about as stiff as the closed rectangular GKW stencil. The largest spectral radius over cells of $\mathsf M^{-1}D$ is $6.0$ against $6.1$ for ion self-collisions and $160$ against $162$ for electron self-collisions at benchmark temperatures. Since GKW's operator already acts on every $k \ne 0$ mode, the origin adds no new step-size limit. With $B_\parallel$ the collision norm is unchanged, about $1380$ for the equal-temperature electron pair.

Accuracy was tested against the exact self operator applied to $P_l(\xi)\,v^l e^{-v^2/4}$, $l=0,1,2$, in the weighted norm of the mass. Away from the axis ($0.3\le r<1.8$, $|v_\parallel|<1.8$) the corner form, the weak form and the GKW stencil are all second order. On the $\epsilon=0.19$ test grids the corner error for $l=0$ falls from $8.4\%$ at $32\times12$ to $0.14\%$ at $256\times96$, within a factor of 2 of GKW. Near the axis ($r<0.3$) it falls from $13\%$ to $3.7\%$, $1.2\%$ and $0.44\%$, against $8.0\%$, $2.0\%$, $0.51\%$ and $0.13\%$ for GKW and a non-decreasing first-row bias for the weak form. On the benchmark cut box the corner errors are $4$ to $8\%$ in the interior and $3$ to $13\%$ near the axis, where the weak form is $3$ to $7\%$ because its fixed bias partly cancels the coarse-grid error. The box edge was not compared, because the test functions do not satisfy the zero-flux condition there. These tests use the uncorrected ion self operator.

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

Dense models: one species with $\mu$ from 0.6 to 6, or ions and electrons ($v_R$ ratio 5) with three $\mu$; both closures; $n_s$ 16 and 17; $B_\parallel$ off and on with $\kappa s$ up to 0.75. Benchmark grid: `configs/kinetic/nonlinear/benchmark.yaml` geometry (circular, $q$ 3.16, $\hat s$ 3.82, $\epsilon$ 0.19), $32 \times 12$ velocity grid, mass ratio 0.000272, $n_s$ 19 (electrostatic) and 18 (electromagnetic), fourth-order velocity stencil, about 14,600 unknowns.

## Open items

1. Validate collisional relaxation on production grids, including the first magnetic-moment row.
2. Run long nonlinear electromagnetic comparisons against master on production grids.
