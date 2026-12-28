# Staggered SBP for closed and linked gyrokinetic field lines

[Reference](operator.py) owns the field response, streaming, losses, collisions, nonlinear bracket, constrained origin and RK4 advance for every topology. The reference is for small FP64 verification problems. It stores only nonnegative parallel velocities. Dense matrices remain only in small checks, the open sampling adapter, the parallel velocity derivative and the interpolation of geometry and rotation within one turn. Production configurations, CUDA, sharding, adaptive stepping and checkpoints are outside its scope.

The field solve, drift and gradient coefficients, perpendicular bracket and pitch scattering share production code. Circular and Miller work checks constrain the energy balance and symmetry. At zero gradients they cannot verify the driven response or determine the magnitude of a conservative drift. Use the independent [parallel surveys](../parallel/README.md), characteristic solutions and convolution tests for those coefficients and couplings within their stated geometries.

## Run from the checkout

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
python -m verification.staggered --out "$out" --ns 12 identities
python -m verification.staggered --out "$out" --ns 17 --mass 0.04 --collisions identities
python -m verification.staggered --out "$out" --ns 16 --ns 32 slab CB7
python -m verification.staggered --out "$out" --ns 16 CB1 CB6 CB8 CB9
python -m verification.staggered --out "$out" P1 P2 P3 P4 P4-slow
```

[The driver](__main__.py) writes one JSON file per case and exits nonzero after recording any failed checks. Repeat `--ns` in increasing order within each parity. The finer result includes `refinement.checks` for CB4 transit and spectral leakage, CB5 smooth packet error and CB7 fundamental wavenumber when those cases are requested. Failed comparisons also set the exit status. Registered orbit and wave cases run once with their own grid settings. Only their reports include `refine`. Only time integrations report `steps`. The P3 outflow and interior flux and the P4 outflow and opposite-wave checks have outstanding failures. Without the closure T1 also exceeds its leakage limit on the registered 128 velocity points and passes with 256. Keep them visible when reporting verification results.

* `identities` checks the projected state and rate, work, reciprocity, topology and the moments of the bracket interpolation and its adjoint for circular and Miller geometry with five field choices. The defaults use 3 by 3 perpendicular indices, 10 by 6 velocity nodes, shear 0.4, beta 0.01, mass ratio 0.0002724486, closure strength 1 and zero gradients. Use `--shear 0` for closed paths only. The optional `--vcor` sets rotation. The `--collisions` check uses the full pair operator at frequency 0.03. Write different settings to separate output directories.
* `slab` covers CB2 to CB5. CB1 requires an even grid. The alternating profile has no null mode here, so CB1 compares its potential and energy gains with the exact finite velocity generator at the cutoff, advanced by the same RK4 polynomial, to $10^{-10}$. CB6, CB7 and CB9 support `--mass`. CB6 and CB9 also use `--k`. CB7 measures the conservative and total rates separately. Use `--nvpar` and `--nmu` for its velocity resolution (defaults 32 and 64). The Maxwellian integral determines continuum accuracy. Gaussian roots are diagnostic. CB8 compares the coupled nonlinear transfer against the pointwise product. It also checks constant parallel profiles against the local slab bracket with periodic zonals and open nonzonal modes, in electrostatics and with both magnetic fields. The nonlinear slab recurrence is available as `--ns 36 recurrence`. Each half period uses 128 RK4 steps multiplied by `--steps`.
* The [registered cases](../cases.py) supply their own grids. Use `--refine 2` to double spatial resolution and substeps or `--steps 2` for timestep refinement only. They run without numerical loss unless `--closure` is set. Names prefixed with `wave-` use the [wave plan](../../workflows/waves.py) and report diagnostics.

For a geometry `g`, parameters `p` and initial centre and face arrays, use the public interface below. `quadrature` replaces the midpoint weights in magnetic moment by [the corrected rule](#perpendicular-velocity-quadrature), and `Reference` rejects any other weights. Set the production dissipation coefficients to zero. The explicit arguments select the strength of [the closure](#closure-of-unresolved-scales) and the zero-mode constraint. Zero removes the closure completely.

```python
from verification.staggered import Reference, quadrature

op = Reference(quadrature(g), p, closure=0.0, constrain_origin=True)
state = op.project((even, odd))
rate = op.rhs(state)
state, _ = op.advance(state, dt, count)
```

`op.shapes` gives the pair of array shapes. Both arrays hold the $\lceil n_v/2\rceil$ nonnegative parallel velocities in increasing order. `split` and `unfold` in [grid](grid.py) convert from and to signed arrays. The last three axes are the parallel coordinate, radial index and binormal index. A turn stores $n_s$ centres and $n_s+1$ faces. `op.parts` returns the individual rates and work terms before the final constraint projection. For a linear calculation, `value, residuals = op.mode_estimate(state, iy)` fits a nonzonal mode at binormal index `iy` in native time units. The complex rate is $\langle x,Lx\rangle_W/\langle x,x\rangle_W$. The relative residuals use the norm of the corresponding time derivative as denominator. The energy and physical distribution norms include both grids with their own mass and quadrature, including half weights for duplicate linked faces. The stored distribution and individual field residuals use Euclidean norms. A small residual identifies an approximate eigenpair and does not establish that it is the fastest growing mode.

The rate depends only on the present state. The optional measurement function in `advance` records observations before each step.

## Variables and norm

Let $a$ index species with positive density $n_a$, temperature $T_a$, signed charge $Z_a$, speed ratio $v_{Ra}$ and $u_a=Z_a/T_a$. Write $v$ for parallel velocity in species thermal units, $\mu$ for magnetic moment, $F$ for the signed field-line coefficient, and $M=\pi^{-3/2}\exp(-v^2-2\mu B)$ for the unit-density Maxwellian. At each $k_x,k_y$ split the evolved variable into its even and odd parts under $v\mapsto-v$. A valid split requires reflected nodes and weights, with vanishing odd component at zero. Store $e$ at $s_i$ and $o$ at $s_i+h/2$. Only the periodic checkerboard interface packs the pair as $x(v,i)=e(v,i)+o(v,i+1/2)$. It expands this array before evaluating the operator. The two projections are $(I\pm R)/2$. Both parts are stored at $v\ge0$ only, and the velocity weight $w_v$ of a nonzero node is doubled, so every sum below counts both signs. The odd part at a node $v=0$ is kept at zero. The equations hold separately for each parity, except that drifts and gradients with rotation contain terms odd in $v$ that couple the parts. Only the pitch scattering stencil temporarily rebuilds the signed array.

For each parity grid $r=C,F$ use diagonal kinetic mass $L_r=n_a T_a w_v w_\mu/(|F_r|M_r)$ and normalized mass $m_r=L_r M_r^2$. The full weight also includes spatial norm $N_r$ and the real-spectrum Parseval multiplicity $p_y$. On uniform periodic grids $N_r=h I$. Below, sums include species and velocity weights as indicated. Write $h_e=e+uM_C\chi_e$, $h_o=o+uM_F\chi_o$ for the energy variables. In particular $h_o$ is the physical odd distribution.

$$
W=\frac12\operatorname{Re}\sum_{k_x,k_y} p_y\left[e^\dagger N_C L_C h_e+o^\dagger N_F L_F h_o\right].
$$

For a fixed field response $H:x\mapsto(h_e,h_o)$, differentiating this form requires $(NL)H=H^\dagger(NL)$. Positive definiteness on the active subspace is an additional condition. Skewness alone would only preserve an indefinite form.

## Perpendicular velocity quadrature

Integrals over magnetic moment have the form $\int_0^\infty 2rG(r^2)\,dr$ in perpendicular speed $r$. The integrand has a nonzero slope at the axis, so midpoints $r_i=(i+1/2)\delta$ with weights $2r_i\delta$ leave the error $\delta^2G(0)/12-7\delta^4G'(0)/480+O(\delta^6)$. In a driven plasma the first term acts as a spurious density gradient proportional to the temperature gradient of each species. Its charge competes with a polarization of order $k_\perp^2$, so the relative field error grows at long wavelength.

Changing the first two weights cancels both terms. In units of $\delta^2$ the added weights satisfy $d_0+d_1=-1/12$ and $d_0/4+9d_1/4=7/480$, hence $d_0=-97/960$ and $d_1=17/960$. The midpoint weights of the first two cells are multiplied by $863/960$ and $2897/2880$. All weights stay positive, the remaining error is of sixth order, and the factors are the same at every magnetic field strength. A grid with one magnetic moment has no quadrature and keeps its weight. The rule requires uniform midpoints in perpendicular speed and at least two of them.

All moments, the kinetic mass, the Ampère skin term, end loss and closure use the corrected weights. Magnetic moment is a parameter in streaming, mirror force, drifts and the bracket, so their identities hold for any positive weights. Collisions couple magnetic moments. Their weak form samples local densities with the cell volumes and keeps the midpoint weights. Only the mass that converts the weak form to a rate changes. This preserves the collisional invariants, the Maxwellian and the sign of the work. The local collision rate in the first cell rises by $960/863$, about 11%. This can lower the timestep limit when collisions in that cell set it.

The rule does not correct an unresolved gyroaverage, the cutoff $v_{max}$ or the sampling of parallel resonances. The independent predictions solve the two conditions above separately and do not import the weights of the operator.

## Field response

At a centre set $J=J_0(k_\perp\rho)$, $b_\mu=2\mu\widehat J_1$, $\widehat J_1=2J_1(z)/z$, and $\chi_e=J\phi+b_\mu B_\parallel/u$. Form the deposited charge $q=\sum n_a Z_a B w_v w_\mu J e$ and pressure $p=\sum n_a T_a B w_v w_\mu b_\mu e$. Here $B$ without subscript is the equilibrium field. For kinetic species write $b_a=(k_\perp m_a v_{Ra}/Z_aB)^2/2$, $\Gamma_j=I_j(b_a)\exp(-b_a)$ and

$$
P=\sum_a n_a Z_a^2(1-\Gamma_0)/T_a,\qquad
C=\sum_a n_a Z_a(\Gamma_0-\Gamma_1)/B,\qquad
D=\beta\sum_a n_a T_a(\Gamma_0-\Gamma_1)/B^2.
$$

For compression the stage uses

$$
\begin{pmatrix}P&-C\\-C&-2(1+D)/\beta\end{pmatrix}
\binom{\phi}{B_\parallel}=\binom{q}{p}.
$$

With compression disabled use only $P\phi=q$. Multiplication by $L_C$ converts the two lifts into the transpose of the deposited rows times $1/(B|F|)$. The symmetric inverse therefore gives reciprocity. The negative pressure term requires a separate positivity check. Equivalently, test the small response on the span of the mass-whitened charge and pressure vectors. The orthogonal complement is the identity. For adiabatic electrons the Boltzmann term adds $(n_e/T_e)(\phi-\mathbf1_{k_y=0}\langle\phi\rangle)$ to the scalar left side. The surface average is the orthogonal constant projection in $N_C/(B|F|)$. The reference rebuilds those average weights for the periodic norm.

On faces take $d=v_R v J$, $\chi_o=-2d A_\parallel$. The mixed variable gives the solve

$$
\left(k_\perp^2+2\beta\sum n_a Z_a^2 B w_vw_\mu d^2 M_F/T_a\right)A_\parallel
=\beta\sum n_a Z_a B w_vw_\mu d\,o.
$$

The rank-one subtraction in $h_o$ has a whitened nontrivial eigenvalue equal to $k_\perp^2$ divided by this diagonal. This uses exactly the deposited quadrature for the skin term. The singular Fourier origin is handled separately. Field reciprocity assumes positive resolved quadrature weights, identical masks for deposition and response, and the same equilibrium samples within each sector.

## Gradient, divergence and dispersion

On a uniform periodic chain use signed DFT frequencies $-\pi\le\theta<\pi$ and let $h$ denote the cell length. The centre to right-face gradient and face to centre divergence have symbols

$$
hG=i\theta e^{i\theta/2},\qquad hD=i\theta e^{-i\theta/2},\qquad D=-G^\dagger .
$$

At the even-grid Nyquist index $hG=-\pi$ and $hD=+\pi$. Both are real. Constants are the only kernel on both odd and even chains. The exact product $DG=-\theta^2/h^2$ follows on every Fourier mode. For a uniform linear problem the phase change $o\mapsto e^{-i\theta/2}o$ reduces streaming to the signed velocity equations with physical $k_\parallel=F\theta/h$. A pair of characteristics of speeds $\pm c$ therefore has frequencies $\pm c\theta/h$. The real half-step used for observing periodic samples has unit symbol at Nyquist. At Nyquist sampled data alone cannot distinguish the two signs of propagation.

A fourth-order staggered stencil has $hG=i\kappa_0 e^{i\theta/2}$ with $\kappa_0=2\sin(\theta/2)(1+\sin^2(\theta/2)/6)$. Its Nyquist ratio is $7/(3\pi)$ and its group velocity vanishes there. Every finite reflection-antisymmetric staggered stencil has $\kappa=2\sum_\ell d_\ell\sin((\ell+1/2)\theta)$, so $\kappa'(\pi)=0$ and a packet at the cutoff never leaves an open line. The same holds for compact schemes with a nonsingular denominator. The open pair therefore adds a nonlocal part [described below](#open-sbp-pair). Variable coefficients, velocity quadrature, the closure and time stepping still change the physical dispersion.

## Staggered transport on reciprocal chains

[Chain](chain.py) follows both directions of the supplied twist-and-shift links and rejects nonreciprocal maps. It assembles one chain of $N$ centres per path. Closed paths have $N$ faces, including the wrap, and use the exact staggered Fourier derivative above. Open paths have $N+1$ faces. A join has one odd state. Array copies on either side carry half its weight and the adjoint return averages their contributions. The transport operator gathers the unique faces and scatters the result to both copies. Internal joins have no absorbing term. Physical endpoints each carry a separate odd state.

Chains with the same length, topology and binormal multiplicity form one group and are advanced by one vectorized call. The constrained origin is a group of its own. A group shares the masses, currents, mirror coefficients and stencils. Only mode indices and end responses are stored per chain, so the compiled program grows with the number of groups and not with the number of chains.

Mirror interpolation uses local stencils on open chains and Fourier multipliers on closed chains. The gradient uses Fourier transforms on both, as a multiplier on closed chains and as a padded convolution on open chains. The nonlinear bracket uses local cubic interpolation, with the SBP endpoint corrections on open chains. The return maps apply the corresponding transposes. For each velocity column the chain maps need $O(N)$ storage, and $O(N\log N)$ work.

Sample the face geometry with local cubic interpolation within a turn. Interpolate the logarithm of the positive diagonal and Schur complement of the perpendicular metric. At the two supplied equilibrium endpoints average the field and the streaming factor. For the metric use $S(k_y,k_x)=(k_y,k_x+\Delta k_x)$ with the shear jump taken from the links. Set $M_R=(M_R^{raw}+S^T M_L^{raw} S)/2$ and $M_L=S^{-T}M_R S^{-1}$. This reconciles small quadrature differences at a shared magnetic surface. The construction assumes a common linear shear jump across turns and equivalent equilibrium traces. The kinetic mass and streaming current must agree at identified faces. Face gyroaverages must also agree when the vector potential or collisions use them.

### Open SBP pair

In cell units let $H_C,H_F$ denote the two diagonal spatial norms. The local part $Q_0$ uses the staggered interior gradient with taps $(1,-27,27,-1)/24$ from left to right. At the outer ends take the quadratic centre trace $(15,-10,3)/8$ and its reflection, and use the actual odd endpoints. Write these traces as $T_C,T_F$, and $B=\mathrm{diag}(-1,1)$. The closure rows in [Chain](chain.py) differentiate through degree two in both directions. The identity

$$
Q=H_F G,\qquad H_C D=T_C^T B T_F-Q^T
$$

holds over the complete unfolded chain for $Q=Q_0$. Let $R_C,R_F$ be the third differences on complete windows of centres and faces. They annihilate quadratics, so

$$
Q=Q_0+R_F^TKR_C
$$

keeps the identity, the traces, the norms and exactness through degree two for every matrix $K$. The characteristic end work is unchanged as well. Choose the interior of $K$ as the Toeplitz matrix $K_{ij}=w(j-i+1/2)$ with odd weights

$$
w(d)=\frac1\pi\int_0^\pi\frac{\kappa_*-\kappa_0}{(2s)^6}\sin(d\theta)\,d\theta,\qquad
\kappa_*=\theta-\tfrac{3}{20}s^5(1-s^2)^9,\quad s=\sin(\theta/2).
$$

The paired differences multiply by $(2s)^6$ up to the common phase, so the interior symbol is $\kappa_*$. The blend cancels the fifth-order mismatch at $\theta=0$, which makes the integrand vanish there and the weights decay. Its exponent is the smallest that keeps the group velocity within $10^{-3}$ of one over the whole band. At Nyquist $\kappa_*=\pi$ with unit group velocity from below.

The truncated Toeplitz matrix alone still reflects short waves at the ends. Add the end terms

$$
K\leftarrow K-\tfrac1{128}L^T\mathrm{diag}\left(\tfrac1{j+2}+\tfrac1{N-j-2}\right)+0.037\,(e_0e_0^T-e_{-1}e_{-1}^T),
$$

with the first difference $L$. They raise the local band edge towards both outlets and are part of the conservative operator. The two coefficients are numerical choices without a derivation. The factor 0.037 minimizes the mean energy left after two transits over all states, averaged over chains of 18 to 135 cells. For a scalar wave of unit speed the largest fraction of energy that any state keeps after two transits is below 0.01 for 10 to 144 cells. It rises to 0.24 with half the first factor, 0.12 with half the second and 0.16 with the second at 0.06. Doubling the first factor changes little. There is no proof of this bound for arbitrary length. Smooth reflection is unchanged and still converges with resolution.

The spectral radius is close to $\pi$ in cell units on long chains, as on closed chains, and up to 3.4 on chains of ten cells. The streaming limit of the time step is therefore the one of the closed chains for all but very short lines.

Write $z=h/M$, $a_F=-m_F\,\mathtt{upar}_F$ and $\Delta s$ for the physical cell length. Before boundary terms the weak rates $R_i=\Delta s H_i L_i M_i\dot x_i$ are

$$
R_F=-a_F Q z_C+L_{FC}z_C,\qquad R_C=Q^T a_F z_F-L_{FC}^T z_F.
$$

For the mirror map use the reflected velocity derivative plus the velocity diagonal, projected on the right to annihilate $\exp(-v^2/2)$. Apply it to $\sqrt{m_C}z_C$, multiply by the mirror coefficient, interpolate to faces and multiply by $\Delta s H_F\sqrt{m_F}$. The return uses the full transpose, including interpolation. These terms have zero real combined work. The projected derivative assumes an increasing uniform velocity grid with reflection-paired nodes and weights.

For each physical end take $E=T_C z_C$, $O=T_F z_F$ at that end and $\sigma$ equal to minus the outward sign. The [energy factors](energy.py) use the local parity restrictions of the actual field response. Let $C_e,C_o$ be the even and odd field metrics, $V$ the streaming speeds at $v\ge0$, $J$ the square root of the kinetic weight and $A=C_e^{1/2}VC_o^{1/2}$. Then $B_eB_e^T=JC_e^{-1/2}(AA^T)^{1/2}C_e^{-1/2}J$, and exchanging the parities gives $B_oB_o^T$. Add

$$
\tfrac12 T_C^T(\sigma a_F O-B_e B_e^T E),\qquad
\tfrac12 T_F^T(-\sigma a_F^T E-B_o B_o^T O).
$$

The work is $-(\|B_e^T E\|^2+\|B_o^T O\|^2)/2$. The sign assumes a positive active field metric and homogeneous incoming characteristics. It gives no guarantee of exact absorption or of zero reflection.

The two losses use positive Zolotarev poles $\omega_p,\sigma_p$ on an interval that contains the nonzero squared streaming spectrum of every chain in the group,

$$
B_eB_e^T=JV\sum_p\omega_p\left(V^TC_eV+\sigma_p^2C_o^{-1}\right)^{-1}V^TJ .
$$

Each shifted inverse is diagonal plus a Woodbury correction of rank at most three, so an end stores no velocity matrix. The streaming factors on both sides annihilate zero-speed nodes. The shifted matrices are positive definite and the weights positive, so each loss is nonnegative independently of the pole accuracy. The cross terms cancel exactly and the reported work uses the same applied forms.

## Closure of unresolved scales

Streaming, mirror force, drifts and the bracket do no net work. They move free energy to finer scales until it reaches the grid limit, where the conservative scheme returns it as recurrence or lets it accumulate. The only physical volume sink is the collision operator. The [closure](closure.py) removes this energy where it arrives and at the rate at which the conservative terms deliver it. It is one operator for all species, field models and line topologies. The argument `closure` is its only strength $c$. One is the default of the harmonic tests, zero removes it.

**Feeding rates.** For a perturbation with local wavenumbers $k_s$ and $k=(k_x,k_y)$ the conservative terms act as the frequency $\Omega(v,r)=\alpha v k_s+k\cdot W(v,r)$, with $\alpha=v_RF$, $r=\sqrt{2\mu}$ and the perpendicular velocity $W$ of each phase-space node. $W$ is the sum of the drift and the flow of the gyroaveraged potential $\chi$. Neighbouring nodes in $d=v,r$ wind apart at $|\Delta_d\Omega|$. This covers phase mixing by streaming and drifts and nonlinear perpendicular phase mixing. The gradients of the flow move $k$ itself. The mirror force shifts structure in velocity without refining it at fixed $k_s$, and is assigned no rate.

**Form.** All terms act on $z=h/M$, the variable on which collisions act:

$$
LM\,\dot x_{\rm loss}=-\sum_{d=v,r}T_d^\top K_dT_dz-LM^2\nu f z,\qquad
\dot W_{\rm loss}=-\sum_d\|K_d^{1/2}T_dz\|^2-\|(\nu f)^{1/2}z\|^2\le0 .
$$

The work is a sum of squares for every nonnegative rate that varies with species, velocity, position and perpendicular mode, and for every field model including the surface average of adiabatic electrons. The two copies of a shared face carry half weights, so assembly averages their rates. At fixed species, velocity and position the bracket satisfies $\operatorname{Re}\sum_k z_k^*\{z,\chi\}_k=0$, so a diagonal loss of $z$ draws on the energy that the bracket redistributes at the same samples.

**Rows.** With $\omega=LM$ the quadrature weight, $R$ the eighth difference centred on every stored node and $C=\binom{16}{8}$ set $T_d=(\omega/C)^{1/2}R\,\Pi_dM^{1/2}$. States are mirrored at zero speed, with the parity of the grid in $v$ and evenly in $r$, and vanish beyond the box. $\Pi_d$ is the $\omega$-orthogonal projection that removes $M^{1/2}$ times $1,v^2$ on centres and $v$ on faces for $d=v$, and $1,r^2$ for $d=r$. Each velocity term therefore conserves density, parallel momentum and energy at every position and mode, leaves a Maxwellian unchanged and, for $d=v$, leaves every deposited field moment unchanged. The factor $M^{1/2}$ gives rows of uniform weight. Differences of $z$ weighted by the mass at the ends of the row do not have this property. Their loss vanishes when eight cells span the Maxwellian.

**Winding rates.** The mean of $(2\sin(\theta/2))^{16}/C$ over all phases is one. If the phase winds uniformly at rate $\gamma$ and $2K=c\gamma$, the energy left after one recurrence is exactly $e^{-2\pi c}$ and on arrival at Nyquist $e^{-\pi c}$, independent of the order, the grid, $k_s$ and the species. Hence

$$
K_v=\frac c2\left[\sqrt S\,|\partial_s|\,\sqrt S+\sqrt{k^\top Q_vk}\right],\quad
K_r=\frac c2\sqrt{k^\top Q_rk},\quad
Q_d=\big\langle\Delta_dW\,\Delta_dW^\top\big\rangle,\quad S=|\alpha|\Delta v .
$$

The average covers the perpendicular plane, both signs of $v$ and the two steps next to a node. The mean flow is zero, so the covariance is the drift part plus $d_s^2\sum_qp_y(q)|\Delta_d\chi_q|^2q^\perp q^{\perp\top}$ with $q^\perp=(q_y,-q_x)$ and the bracket coefficient $d_s$. The even potential is sampled on centres and the flutter potential on faces. Each grid adds the mean of the two neighbours from the other grid. On closed paths $|\partial_s|$ has multiplier $|\theta|/h$. On open paths an even extension about the two end faces uses the multiplier $2|\sin(\theta/2)|/h$ and half the transposed extension on return, which is positive and annihilates constants.

**Strain rates.** The gradients of the same velocity move the perpendicular wavenumbers at $|\partial_x(k\cdot W)|$ and $|\partial_y(k\cdot W)|$. The bracket is dealiased, so energy accumulates at the cutoffs instead of returning. Use the local radial number $K_x(s)=k_x+(g_{xy}/g_{xx})k_y$ with $X=\max|k_x|$ and $Y=\max|k_y|$. The label $k_x$ jumps at a link and $K_x$ does not. The rate has the form of $2K_d$ with $9\pi\kappa^8$ in place of the symbol of the rows,

$$
2\nu f=c\left[\frac{9\pi}{X}\min(1,|K_x|/X)^8\sqrt{k^\top G_xk}+\frac{9\pi}{Y}(|k_y|/Y)^8\sqrt{k^\top G_yk}\right],\qquad
G_i=d_s^2\sum_qp_y(q)\,q_i^2|\chi_q|^2\,q^\perp q^{\perp\top},
$$

with $q_x$ evaluated as $K_x$ of the mode $q$. The band $9\pi\kappa^8$ integrates to $\pi$, so a wave that moves from zero to one cutoff at the given rate, constant or not, arrives with the energy fraction $e^{-\pi c}$. The directions are separate because a zonal flow changes only $K_x$. It feeds nothing at the cutoff in $k_y$ and causes no loss there. This loss is proportional to the fluctuation amplitude and absent in linear runs. It acts on zonal modes in the same way as on all others. A loss of $z$ damps a potential faster than the distribution by $1+G/P$, with $G$ the sum of $n_aZ_a^2\Gamma_0/T_a$ and $P$ the polarization. At small $k_\perp\rho$ this ratio grows as $k_\perp^{-2}$, which reduces the eighth power to a sixth power for the potential.

**No loss along the line.** The staggered derivative has no stationary mode at the grid scale, so no term is needed to suppress one. Energy at high $k_s$ winds in $v$ at a rate proportional to $k_s$. This is not a guaranteed drain. Collective waves with smooth velocity structure and particles near $v=0$ are not covered, and the bracket can feed high $k_s$ directly. Whether energy accumulates there has to be measured in a turbulent run.

**Limits.** The rates estimate the possible transfer from root mean square values and not the signed transfer, so a single collinear wave has no bracket and still a strain rate. The exact attenuation holds for uniform winding on a uniform grid. The eighth order, the cutoff shape $\kappa^8$, the addition of rates in magnitude and the averages between the grids are modelling choices. Refining of ring structure by the variation of the mirror force with $\mu$ is not included. Results have to be insensitive to halving and doubling $c$. With physical collisions that resolve the velocity grid the velocity terms act on nothing. The largest decay rate of the velocity terms is about five times $K$. The RK4 step has to resolve it together with $\nu f(1+G/P)$.

## Singular origin

For the origin derivation let $x=f/M$ in both sectors. Define the charge and face-current rows $Q=m_C u$ and $J=a_F u$ with species and velocity sums implied. The response to pressure is $H_e=I-\zeta\lambda(1+\lambda\zeta^\top m_C\zeta)^{-1}\zeta^\top m_C$, $\zeta=2\mu$, $\lambda=\beta B|F|/2$. With compression off use $H_e=I$. For kinetic electrons project out charge along $H_e^{-1}u$ divided by $QH_e^{-1}u$. Set $b=m_F^{-1}J^\top$ and $\sigma=Jb$. For current $r=Jx_o$ subtract $b(r-c)/\sigma$, where $c=\sum(r/\sigma)/\sum(1/\sigma)$ in electrostatics and $c=0$ in electromagnetics. Apply the same current correction to the unconstrained rate.

In electrostatics $D Jx_o=0$ requires constant current. The multiplier $(r-c)/\sigma$ has zero mean, hence lies in the range of $G$ at every periodic resolution. Its power against constant current vanishes. Recover $\phi$ by dividing each nonconstant Fourier coefficient by the symbol of $G$ and fixing the surface mean. The reference projects the state and rate without reporting this potential. In electromagnetics the inductive multiplier has no mean constraint and acts against zero current. Adiabatic electrons instead require only total neutrality and the Boltzmann surface subtraction.

## Coupled terms and limits

Even magnetic drifts act on their own grid. The odd Coriolis coupling uses cubic interpolation and the mass adjoint. Gradients and flow shear provide physical work. A pitch-only collision model uses the existing scattering operator with its rate divided by the weight factors above. Full collisions use [the Landau pair form](landau.py) on each grid separately. This form requires a closed set of evolved species and full diffusion and drag. It stores even and odd velocity blocks at adaptive knots in $(k_\perp/B)^2$ for each field strength, so storage does not grow with the number of perpendicular modes on a fixed wavenumber range. Each interval is bisected until the midpoint defect in every species block is at most 0.5% of the geometric mean of the corresponding diagonal Frobenius norms, which is a sampled error estimate. Linear interpolation has nonnegative weights that sum to one. It therefore preserves nonnegative work at equal temperatures and every null vector common to the knots. The knot at zero keeps the collisional invariants exact there. It compiles [the angular integral](rings.cpp) with g++ in a temporary directory on first use. For the equal-temperature identities require nonnegative sampled collision loss. At every parallel and perpendicular node on both grids, require the symmetric part of the local stiffness to satisfy $\lambda_{\min}\geq -N\epsilon\lVert S\rVert_2$ for matrix width $N$ and FP64 machine epsilon $\epsilon$. The report gives the lowest relative eigenvalue on each grid. A separate regression integrates both gyrophases directly at finite perpendicular wavenumber. For unequal temperatures the regression checks energy exchange at zero perpendicular wavenumber. With unit densities, ion temperature and ion mass, let $\sigma^2=1+T_e/m_e$. The pair rate is proportional to the product of the densities at fixed Coulomb logarithm, so its derivative with respect to either fractional density equals the rate itself. The conditional variance of either perpendicular velocity component at fixed relative velocity is $T_e/(m_e\sigma^2)$. Contracting the two transverse components with the Landau tensor and averaging the inverse relative speed gives ion energy loss $2\sqrt{2/\pi}\,\gamma_{ie}(1-T_e)/(m_e\sigma^3)$ and opposite electron loss. The check uses $T_e=1.5$, $m_e=0.04$ and a 1% rate tolerance. At equal temperatures the separate [C5](../../docs/validation/relaxation.md) check uses opposite thermal perturbations.

## Nonlinear transfer

Use the [perpendicular bracket](../../gyaradax/backends/jax/spectral.py) with the production Fourier padding. For $r=C,F$ let $w_r=N_r/h$ include half weights for the two copies of a linked face. Write $d_r$ for the local bracket coefficient and $s_r=\sqrt[3]{L_r d_r/(u_a M_r)}$ for its signed mass scaling. Multiply each argument by $s_r$ and multiply the weak output by $s_r/(L_r w_r)$. At a point with common weight the three factors cancel to $d_r/(u_a M_r)$. The second argument is the field lift $h_r-x_r=u_a M_r\chi_r$. Species, parallel velocity and magnetic moment are parameters of the bracket, so its velocity columns are evaluated in blocks. A potential depends on parallel velocity only through a factor, so its gradients are computed once per species and magnetic moment. The number of blocks keeps the estimated real gradients of all products in one block below 2 GiB. A single column is the smallest block.

Write $B_r(X,Y)$ for the weak perpendicular product on grid $r$ with unit coefficient. Let $(E,O)$ be the scaled state, $(U,V)$ the scaled field lift, and $P$ the centre-to-face map. Before the output scaling the two rates are

$$
R_C=B_C(E,U)+P^\top B_F(O,V),\qquad R_F=B_F(O,PU)+B_F(PE,V).
$$

The even-even term is pointwise in the interior. Only the even leg of a mixed interaction crosses grids. The transpose sums contributions from both copies of a shared face. In electrostatics $V=0$. On a closed line $P$ uses the symmetric cubic half-step with periodic indices. On an open chain start with cubic interpolation $J$ across all linked turns. Correct its first and last four rows so $P$ and $w_C^{-1}P^\top w_F$ both reproduce constants and linear functions. In cell units let $X,Y$ contain those two polynomials on centres and faces. At each end the defect $D=w_C X-J^\top w_F Y$ has support on five centres and satisfies $X^\top D=0$ there. With $U_e$ the first four rows of $Y$ in local coordinates and $W_e$ their face weights, the correction is $U_e(U_e^\top W_e U_e)^{-1}D^\top$. Use the reflected correction on the right.

At either end each Fourier mode is open or linked. When all three modes of a triad have the same weight, multiply the pointwise product by that weight. Otherwise label the two legs of the same type $X,Y$ and the remaining leg $Z$. On the four affected planes use the symmetric weak form

$$
G(X,Y,Z)=\sum_i w_{Z,i}X_iY_iZ_i+\left(\frac14\sum_i Z_i\right)\sum_j(w_{X,j}-w_{Z,j})X_jY_j .
$$

The grouping is independent of which leg is the output. For $Z=1$ the form reduces to the $w_X$ inner product. The two sets of four endpoint weights have equal sums on each grid, so any two constant inputs return the correct weak weight on the third leg. Applying this same form in all permutations preserves the cancellation of nonlinear work against the energy variables. Cross-group corrections can still change smooth profiles near physical ends. The pointwise product uses the sampled parallel grid, so frequencies beyond its cutoff can alias. On an even periodic grid the symmetric half-step annihilates the alternating centre profile at faces. CB8 tests the sampled even-even product and constant slab rates on both grids.

## Sampling and diagnostics

[The sampling adapter](evolution.py) converts centre-sampled input to the two parity grids. On a closed path it shifts the odd part by a real orthogonal spectral half-step. On an open path it uses the minimum-second-difference right inverse of cubic face-to-centre sampling. The adapter reverses the observation map for scoring. The registered packet scorer retains its collocated flux diagnostics and thresholds. The separate `staggered_budget` uses both parity norms, characteristic end loss and all entries of $Q$ across the interior cuts. CB5 seeds the staggered arrays directly and advances the same electromagnetic system as P4.

## Fully discrete energy

In any fixed closed linear lossless sector let $K$ denote the positive free-energy matrix and $A$ the generator. Form $B=K^{1/2}AK^{-1/2}$. If $B^*=-B$, $B$ has an orthogonal modal basis. For one imaginary eigenvalue $i\omega$, the RK4 factor satisfies

$$
|R(i y)|^2=1-y^6(8-y^2)/576,\quad y=\omega\Delta t.
$$

For an isolated undamped characteristic this gives $\Delta t\,\pi|c|/h\le 2\sqrt2$ on even grids. Under the closed-sector RK bound the energy of every state is nonincreasing. This bound applies to the closed lossless sector. A nonpositive work rate alone gives no such RK guarantee for a nonnormal operator.
