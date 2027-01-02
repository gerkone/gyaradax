# Staggered nodal formulation

## Variables and norm

Let $a$ index species with positive density $n_a$, temperature $T_a$, signed charge $Z_a$, speed ratio $v_{Ra}$ and $u_a=Z_a/T_a$. Write $v$ for parallel velocity in species thermal units, $\mu$ for magnetic moment, $F$ for the signed field-line coefficient, and $M=\pi^{-3/2}\exp(-v^2-2\mu B)$ for the unit-density Maxwellian. At each $k_x,k_y$ split the evolved variable into its even and odd parts under $v\mapsto-v$. A valid split requires reflected nodes and weights, with vanishing odd component at zero. Store $e$ at $s_i$ and $o$ at $s_i+h/2$, with both parities at physical ends. Only the periodic checkerboard interface packs the pair as $x(v,i)=e(v,i)+o(v,i+1/2)$. It expands this array before evaluating the operator. The two projections are $(I\pm R)/2$. Both parts are stored at $v\ge0$ only, and the velocity weight $w_v$ of a nonzero node is doubled, so every sum below counts both signs. The odd part at a node $v=0$ is kept at zero. The equations hold separately for each parity, except that drifts and gradients with rotation contain terms odd in $v$ that couple the parts. Only the pitch scattering stencil temporarily rebuilds the signed array.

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

With compression disabled use only $P\phi=q$. Multiplication by $L_C$ converts the two lifts into the transpose of the deposited rows times $1/(B|F|)$. The symmetric inverse therefore gives reciprocity. With compression enabled the negative pressure term requires a separate positivity check at each present centre at nonzero perpendicular wavenumber. The orthogonal complement of the mass-whitened charge and pressure span has unit response. Write the whitened map as $I+UV^\dagger$, take the thin QR factorization $U=QR$ and require the smallest eigenvalue of $I+RV^\dagger Q$ to be strictly positive. This matrix has at most two rows. A failed check identifies the spatial indices and eigenvalue. The test uses the actual velocity weights and needs no damping or open ends. For adiabatic electrons the Boltzmann term adds $(n_e/T_e)(\phi-\mathbf1_{k_y=0}\langle\phi\rangle)$ to the scalar left side. The surface average is the orthogonal constant projection in $N_C/(B|F|)$. The reference rebuilds those average weights for the periodic norm.

For $k_y=0$ and $k_x\ne0$, let $\eta=n_e/T_e$, $\ell_i=P_i+\eta$ and $w_i$ be the normalized surface weights. Solving $\ell_i\phi_i=q_i+\eta\langle\phi\rangle$ gives

$$
\eta\langle\phi\rangle=\frac{\sum_i w_i(\eta/\ell_i) q_i}{\sum_i w_i P_i/\ell_i}.
$$

Both the local diagonal and the surface correction use the configured electron density, which defaults to $Z_i n_i$. Setup sums the nonnegative polarization fractions directly and includes the denominator in the correction weights. This avoids cancellation at small radial wavenumber and preserves the solution under common density scaling. Only the exact Fourier origin uses the zero surface mean gauge $\phi_i=(q_i-\langle q\rangle)/\eta$. The constrained solver enforces charge neutrality separately.

On faces take $d=v_R v J$, $\chi_o=-2d A_\parallel$. The mixed variable gives the solve

$$
\left(k_\perp^2+2\beta\sum n_a Z_a^2 B w_vw_\mu d^2 M_F/T_a\right)A_\parallel
=\beta\sum n_a Z_a B w_vw_\mu d\,o.
$$

The rank-one subtraction in $h_o$ has a whitened nontrivial eigenvalue equal to $k_\perp^2$ divided by this diagonal. This uses exactly the deposited quadrature for the skin term. Setup checks this ratio at every active face. The singular Fourier origin is handled separately. Field reciprocity assumes positive resolved quadrature weights, identical masks for deposition and response, and the same equilibrium samples within each sector.

## Gradient, divergence and dispersion

On a uniform periodic chain use signed DFT frequencies $-\pi\le\theta<\pi$ and let $h$ denote the cell length. The centre to right-face gradient and face to centre divergence have symbols

$$
hG=i\theta e^{i\theta/2},\qquad hD=i\theta e^{-i\theta/2},\qquad D=-G^\dagger .
$$

At the even-grid Nyquist index $hG=-\pi$ and $hD=+\pi$. Both are real. Constants are the only kernel on both odd and even chains. The exact product $DG=-\theta^2/h^2$ follows on every Fourier mode. For a uniform linear problem the phase change $o\mapsto e^{-i\theta/2}o$ reduces streaming to the signed velocity equations with physical $k_\parallel=F\theta/h$. A pair of characteristics of speeds $\pm c$ therefore has frequencies $\pm c\theta/h$. The real half-step used for observing periodic samples has unit symbol at Nyquist. At Nyquist sampled data alone cannot distinguish the two signs of propagation.

A fourth-order staggered stencil has $hG=i\kappa_0 e^{i\theta/2}$ with $\kappa_0=2\sin(\theta/2)(1+\sin^2(\theta/2)/6)$. Its Nyquist ratio is $7/(3\pi)$ and its group velocity vanishes there. Every finite reflection-antisymmetric staggered stencil has $\kappa=2\sum_\ell d_\ell\sin((\ell+1/2)\theta)$, so $\kappa'(\pi)=0$ and a packet at the cutoff never leaves an open line. The same holds for compact schemes with a nonsingular denominator. The open pair therefore adds a nonlocal part [described below](#open-sbp-pair). Variable coefficients, velocity quadrature, the closure and time stepping still change the physical dispersion.

## Staggered transport on reciprocal chains

[Connectivity](../../gyaradax/geometry/topology.py) follows both directions of the supplied twist-and-shift links and rejects nonreciprocal maps. [Transport](operators/transport.py) assembles one chain of $N$ cells per path. Closed paths have $N$ faces, including the wrap, and use the exact staggered Fourier derivative above. Open paths have $N+2$ even nodes and $N+1$ faces. A join has one odd state. Array copies on either side carry half its weight and the adjoint return averages their contributions. The transport operator gathers the unique faces and scatters the result to both copies. Internal joins have no absorbing term. The even endpoint coefficients use the same equilibrium samples as the odd endpoints.

Chains with the same length, topology and binormal multiplicity form one group and are advanced by one vectorized call. The constrained origin is a group of its own. A group shares the masses, currents, mirror coefficients and stencils. Only mode indices and end responses are stored per chain, so the compiled program grows with the number of groups and not with the number of chains.

Mirror interpolation uses a Fourier half-step on closed chains. Rotation and the nonlinear bracket use the symmetric cubic half-step with periodic indices there. All three use the same local cubic with SBP moment corrections on open chains. A stencil crosses turn joins in chain order. The gradient uses Fourier transforms on both, as a multiplier on closed chains and as a padded convolution on open chains. For each velocity column the chain maps need $O(N)$ storage, and $O(N\log N)$ work.

Sample the face geometry with local cubic interpolation within a turn. Interpolate the logarithm of the positive diagonal and Schur complement of the perpendicular metric. At the two supplied equilibrium endpoints average the field and the streaming factor. For the metric use $S(k_y,k_x)=(k_y,k_x+\Delta k_x)$ with the shear jump taken from the links. Set $M_R=(M_R^{raw}+S^T M_L^{raw} S)/2$ and $M_L=S^{-T}M_R S^{-1}$. This reconciles small quadrature differences at a shared magnetic surface. The construction assumes a common linear shear jump across turns and equivalent equilibrium traces. The kinetic mass and streaming current must agree at identified faces. Face gyroaverages must also agree when the vector potential or collisions use them.

### Interpolation between parity grids

On a closed chain the mirror multiplier is $\exp(i\theta/2)$ on conjugate pairs. For $N$ even the unpaired alternating mode changes sign under centre reflection $j\mapsto N-1-j$ and retains its sign under right-face reflection $j\mapsto N-2-j\bmod N$. Thus $R_F P=P R_C$ forces $P(\pi)=0$. This also follows by averaging the two signed half-step phases at the cutoff. The mirror return uses the conjugate multiplier. The gradient reverses reflection parity and keeps $hG(\pi)=-\pi$. The sampling map retains unit gain for inversion. Each map still takes one forward and one inverse transform.

For an even number of signed velocities in a reflection-symmetric periodic well, the weak even-to-odd transport block reverses spatial parity. Per positive speed, the symmetric centre space has one more dimension than the antisymmetric face space for both odd and even $N$. Thus there is at least one stationary direction per positive speed, species and magnetic moment in this block. The adjoint block has the same nullity. The symmetric-well regression checks saturation of this bound on small grids. The dimension argument alone does not establish accuracy of the discrete stationary states.

On an open chain start with cubic interpolation $J$ across all linked turns. Correct its first and last four rows so $P$ and $w_C^{-1}P^\top w_F$ both reproduce constants and linear functions. In cell units let $X,Y$ contain those two polynomials on centres and faces. At each end the defect $D=w_C X-J^\top w_F Y$ has support on the endpoint and five midpoints and satisfies $X^\top D=0$ there. With $U_e$ the first four rows of $Y$ in local coordinates and $W_e$ their face weights, the correction is $U_e(U_e^\top W_e U_e)^{-1}D^\top$. Use the reflected correction on the right.

In fact, for $P=J+E$ the two requirements are $EX=0$ and $E^\top w_F Y=D$. The first follows from $D^\top X=0$ and the second from the two by two Gram inverse. The strong return $w_C^{-1}P^\top w_F$ therefore reproduces both moments. The adjoint relation alone guarantees work cancellation even for an inconsistent return. Smooth data have second-order local interpolation error at open ends and fourth-order error in the cubic interior. On a closed line the corresponding moment is the constant.

For a face stored twice, sum the two half-weighted loads before transposition. Divide by the centre norm only for a strong return. The bracket returns a weak load. Open-line velocity damping samples the uncorrected cubic through the physical endpoints for its reflected extension, with its own transpose.

### Open SBP pair

In cell units let $H_C,H_F$ denote the two diagonal spatial norms. The local part $Q_0$ uses the staggered interior gradient with taps $(1,-27,27,-1)/24$ from left to right. Use the endpoint layout of [O’Reilly et al. (2017)](https://pangea.stanford.edu/~edunham/publications/OReilly_etal_SG-acoustic_JCP17.pdf). The even coordinates are $(0,1/2,3/2,\ldots,N-1/2,N)$ and the odd coordinates are $(0,1,\ldots,N)$. Both traces select the two endpoint entries. Write these traces as $T_C,T_F$, and $B=\mathrm{diag}(-1,1)$. The closure rows in [Chain](core/chain.py) differentiate through degree two in both directions. The identity

$$
Q=H_F G,\qquad H_C D=T_C^T B T_F-Q^T
$$

holds over the complete unfolded chain for $Q=Q_0$. The first four weights are $(136,785,1010,949)/960$ on the even grid and $(397,1449,999,1187)/1152$ on the odd grid. Reflect these at the other end and use unit interior weights. Redistributing the first four midpoint weights $(433,285,451,367)/384$ onto the endpoint and the first three midpoints, with unit weight at the fourth midpoint, preserves moments through degree three. All weights are positive.

For the local correction let $X,Y$ contain the samples of $(1,s,s^2)$ on the even and odd grids. Require $Q_0 X=H_F Y'$ and $Q_0^T Y=T_C^T B T_F Y-H_C X'$. On the first six rows and columns the two moment constraints leave $(6-3)^2$ free entries. Specify the leading three by three block and solve the two remaining Vandermonde systems. Add the negative reflected correction at the other end. This also applies when the two supports overlap.

Let $R_C,R_F$ be the third differences on complete windows of midpoints and faces. The even differences exclude the two extra endpoints. They annihilate quadratics, so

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

with the first difference $L$. They raise the local band edge towards both outlets and are part of the conservative operator. The factors $1/128$ and $0.037$ are empirical and fixed during the boundary comparison.

For the nine free entries in $Q_0$ use one numerical design across chain lengths. Let $A_N$ be the undamped unit-speed semidiscrete generator including the characteristic ends, $H=\mathrm{diag}(H_C,H_F)$ and $S_N=H^{1/2}A_N H^{-1/2}$. Minimize the mean of $\|\exp(2N S_N)\|_F^2$ over $N=8,9,12,16,24,32,48,64,96,128$. This measures the sum of retained energies of an orthonormal basis after two crossings. The squared largest singular value gives the worst retained fraction. Neither objective bounds reflection at every frequency.

Constrain the leading smooth error using a left-going cubic $(s^3,-s^3)/6$ on 32 cells. Form its weak derivative defect against $(3s^2,-3s^2)/6$, retaining the first six entries of each parity. For this defect $r$ require $\|H^{1/2}(HA_N)^{-1}r\|_2\le 0.2957791300657215$. Also bound the weighted derivative error $\|H^{-1/2}r\|_2$ before the characteristic penalty by $0.6299137397397382$, using the first six odd and six even rows. The limits come from the extrapolated reference at `8d2f9912`, which has only five midpoints in the corresponding even support for the second bound. The constrained numerical minimum is local. The coefficients in [the gradient](core/chain.py) are independent of species, geometry, damping and runtime grid size. Quadratic exactness and the SBP identity hold for every choice of the free block.

The [open characteristic regression](../../tests/regression/test_staggered.py) sends a packet at 65% of Nyquist in both directions. It integrates flux at the launch end from one to three crossings independently of centre interpolation. It also checks the largest retained fraction after two crossings. The spectral radius and packet reflection require separate checks under refinement. There is no uniform reflection or timestep guarantee.

Write $z=h/M$, $a_F=-m_F\,\mathtt{upar}_F$ and $\Delta s$ for the physical cell length. Before boundary terms the weak rates $R_i=\Delta s H_i L_i M_i\dot x_i$ are

$$
R_F=-a_F Q z_C+L_{FC}z_C,\qquad R_C=Q^T a_F z_F-L_{FC}^T z_F.
$$

For the mirror map use the reflected velocity derivative plus the velocity diagonal, projected on the right to annihilate $\exp(-v^2/2)$. Apply it to $\sqrt{m_C}z_C$, multiply by the mirror coefficient, interpolate to faces and multiply by $\Delta s H_F\sqrt{m_F}$. The return uses the full transpose, including interpolation. These terms have zero real combined work. The projected derivative assumes an increasing uniform velocity grid with reflection-paired nodes and weights.

Let $D$ be the projected mirror map from even to odd samples and $W_v$ the diagonal of the summed parallel quadrature weights for each reflection pair, counting a zero node once. In kinetic coordinates $W_v^{1/2}D W_v^{-1/2}$ annihilates $W_v^{1/2}\exp(-v^2/2)$ even when the weights differ between pairs.

In sample coordinates the return contains $W_v^{-1} D^T W_v$. Oscillatory interior weights can shift a smooth odd input to frequencies of order $1/\Delta v$. The mirror stencil therefore requires midpoint weights in the interior. The two outermost weights may use the same positive multiple of $\Delta v$. Keep this ratio fixed under refinement. For smooth odd data vanishing at the reflecting velocity boundaries, the change to the weighted samples there is $O(\Delta v)$ in units of the midpoint weight. Its discrete $L^2$ norm is $O(\Delta v^{3/2})$. The derivative costs one inverse spacing, so the endpoint modification can give only $O(\sqrt{\Delta v})$ convergence in that norm. Use the uniform rule for higher accuracy. The return test uses an odd sine on a fixed interval. The projection of its analytic return onto the sampled Maxwellian has a second-order midpoint quadrature error.

For each physical end take $E=T_C z_C$, $O=T_F z_F$ at that end and $\sigma$ equal to minus the outward sign. The [energy factors](operators/energy.py) use the local parity restrictions of the actual field response. Let $C_e,C_o$ be the even and odd field metrics, $V$ the streaming speeds at $v\ge0$, $J$ the square root of the kinetic weight and $A=C_e^{1/2}VC_o^{1/2}$. Then $B_eB_e^T=JC_e^{-1/2}(AA^T)^{1/2}C_e^{-1/2}J$, and exchanging the parities gives $B_oB_o^T$. Add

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

The [closure](operators/closure.py) reports `velocity`, `spatial` and `perpendicular` losses separately when enabled. Use `--closure` for the dimensionless velocity strength $\alpha$ and `--spatial` for $\epsilon_s$. Outside the fixed identities the staggered driver defaults to zero for both and leaves perpendicular damping off. The parallel harmonic survey defaults to $\alpha=1$ and $\epsilon_s=0$. The example strengths above are trial values. The open packet budget reports integrated numerical loss separately from end outflow.

### Perpendicular hyperviscosity

The [GX prescription, section 4.1](https://www.cambridge.org/core/journals/journal-of-plasma-physics/article/gx-a-gpunative-gyrokinetic-turbulence-code-for-tokamak-and-stellarator-design/2C4BB81955E7E749B95B8B8141E997FA) damps the evolved distribution $x=(e,o)$ with $\dot x=-\nu x$. The [GX kernel](https://bitbucket.org/gyrokinetics/gx/src/3865a53778862e1686f414bf6f416339e24887c9/src/device_funcs.cu#lines-3304) uses Fourier labels and the retained corner of the dealiased grid. In native inverse time units,

$$\nu=\frac{D R}{\sqrt{2}\,a}\left(\frac{k_x^2+k_y^2}{k_{x,\max}^2+k_{y,\max}^2}\right)^2.$$

`GXHyperviscosity` requires `rmaj=R/a` for the [time conversion](../../gyaradax/interop/gx/input.py). The surface coordinate $\epsilon=r/R$ alone does not determine it. The published nonlinear value `strength=0.05` is the starting point. Zero disables the term. In toroidal geometry use $k_x=$ `kxrh` and $k_y=|q|$ `krho` $/(2\pi\epsilon)$ so the linked grid has $\Delta k_x/\Delta k_y=2\pi|\hat s|/\mathrm{ikxspace}$. Common wavenumber factors cancel. For Cartesian labels in the same units set `ky_scale=1`.

At a linked face the two copies have equal half weights. Use their arithmetic mean decay rate on both copies. Each rate is nonnegative, common to all species and velocities, constant along a zonal line and zero at the origin. It therefore commutes with the free-energy metric $K$ on the constrained state space. The reported loss is $-\dot W=\|\sqrt{\nu}x\|_K^2$. The multiplier is precomputed and requires no additional transforms. The work identity and single-mode decay tests do not establish turbulent transport accuracy.

### Velocity recurrence

Write $v_i\ge0$ for the stored speeds, $d$ for the velocity spacing and $m_i$ for the paired normalized mass. At each interior speed define

$$
R_i=(1+a_i,-2,1-a_i),\qquad a_i=
\begin{cases}
d/(2v_i)&\text{centres},\\
0&\text{faces}.
\end{cases}
$$

Use complete triples on centres. On faces with a half-cell at zero include the reflected first row $(-3,1)$. With a node at zero fix the odd value there to zero and remove its column before transposing. Neither sector extends past the last speed. The even rows annihilate $1,v^2$ and odd rows annihilate $v$. Empty sectors have zero loss. Orthogonality to the field lifts makes the loss identical on $h/M$ and $x/M$, including at the origin.

Set $b_i=m_i$ except at zero where $b_0=2m_0$. Reflect the mass evenly at zero. The constant mass factors from species, magnetic moment and position cancel. In kinetic coordinates $y=\sqrt L x$, set

$$
w_i=\frac{4}{(1+a_i)/b_{i-1}+2/b_i+(1-a_i)/b_{i+1}},\quad
T_i=\frac14\sqrt{\frac{w_i}{1-a_i^2}}R_i m^{-1/2},\quad B=T^\dagger T.
$$

The five-point rate is $\dot y=-\nu B y$. The separately evaluated loss is $\nu\|Ty\|^2$ with the spatial and Fourier weights. Weighted Cauchy-Schwarz bounds each squared row by $\sum_j |R_{ij}| |y_j|^2 b_j/m_j$ times $1/[4(1-a_i^2)]$. The column sums of $|R_{ij}|/(1-a_i^2)$ are at most four, or two at the even zero-speed node. Thus $0\preceq B\preceq I$. For constant mass away from the endpoints its symbol is $\sin^4(\theta/2)$. This is peak normalization.

For uniform streaming the numerical velocity rate in kinetic coordinates is

$$
\dot y=-\alpha |k_\parallel| v_R d\, B y .
$$

Here $k_\parallel=F k_s$ and $d=\Delta v$ in thermal units. This gives the same rate for the same resolved harmonic under spatial refinement. A constant parallel profile on a uniform line has no streaming loss. There is no separate numerical drift term. The physical drift stays in the generator. The ideal constant-weight symbol integrates to $3\pi/4$ over one velocity recurrence, giving returning amplitude $\exp(-3\pi\alpha/4)$. Boundaries, quadrature and physical collisions change this estimate. Choose $\alpha$ explicitly and compare against a physical-only control at the same collision settings. No automatic collision correction or grid-dependent coefficient is assumed.

On each parity grid form $b=\sqrt{\alpha |F| v_R d}\,T y$ locally. Apply the Fourier multiplier $\sqrt{|k_s|}$ to each distinct chain and square its norm with the spatial weights. The rate uses the weighted adjoint of the entire map. The [line operator](core/chain.py) uses a periodic transform on closed chains. On open lines it reflects about both physical ends. The face transform has length $2N$. For even nodes, interleave the midpoints with cubically interpolated faces, retaining the physical endpoint values, and use a transform of length $4N$ at half spacing. Restrict to the original samples and transpose the full map on return. This is a positive extension to open lines. It does not derive an open-line recurrence time. The velocity stencil stays five points wide and the additional parallel transforms cost $O(N\log N)$ per velocity column.

### Field-weighted spatial loss

On each nonsingular perpendicular mode let $z=h/M$, $J=\sqrt{m}$ and $L=(1,-2,1)/4$. Use consecutive samples within a parity, wrap closed chains and omit incomplete windows at physical ends. With unequal spacings $a,b$ in cell units use the difference of the right and left slopes divided by $2(a+b)$. This annihilates affine data on the half-cell end windows. Apply the transpose of the actual windows, including links. The weak rate is $-\epsilon_s L^\dagger C Lz$, with loss $\epsilon_s\sum (Lz)^\dagger C (Lz)$. The constrained origin uses its projected response and the velocity closure only. The spatial weight requires nonsingular local field metrics.

At each window centre use both local metrics $K_e,K_o$ in kinetic coordinates. Take the SVD of $K_e^{1/2} V K_o^{1/2}$ with signed streaming speeds $V$. Let $U$ be the left basis on centres and the right basis on faces, with singular speeds $c$. For $\delta$ half the smallest species streaming-speed increment use

$$
f(v)=|v|+\frac{(\delta-|v|)_+^2}{2\delta},\quad D=f(V),\quad A=K^{-1/2}U f(c)U^\dagger K^{-1/2}.
$$

Within each species and speed the complement of the joint field span in magnetic moment sees only $D$. On the reduced space diagonalize $D^{-1/2}AD^{-1/2}$ and keep up to three eigenpairs $(Q,\Lambda)$ per parity with largest $|1/\lambda-1|$. Use

$$
C=JD^{1/2}[I+Q(\Lambda-I)Q^\dagger]D^{1/2}J .
$$

Positive retained values and unit values on the complement give nonnegative loss. The discarded maximum $|1/\lambda-1|$ bounds the relative error in local power. The floor on slow speeds and the rank are modelling choices. The reference precomputes the diagonal and three correction vectors per window. It uses the actual global field lift when evaluating $z$. The uniform spatial symbol contains $\sin^4(\theta/2)/\Delta s$. This term can damp a smooth wave, so refine the spatial grid and check both field response and work.

The nonlinear `recurrence` case has two signed velocities and measures a perpendicular return. For velocity recurrence run `python -m pytest tests/regression/test_staggered.py -k staggered_velocity_return`. This [regression](../../tests/regression/test_staggered.py) probes the assembled fundamental harmonic on eight parallel cells with four magnetic moments, both magnetic fields, equal temperatures, mass ratio 0.04, $k_\perp=0.3$ and $\beta=0.1$. The numerical spatial loss is off. Launch each species separately with zero charge and pressure. Sample the overlap at 33 points within one eighth of a period on either side of the first return and require amplitude below 0.1. In this undriven equal-temperature slab the reverse-streaming propagator is the energy adjoint. The energy norm squared after four species thermal times gives the rephased overlap. Compare it with the same-grid physical-only control.

| Signed velocity points | Landau input | $\alpha$ | Maximum change in rephased overlap |
|---:|---:|---:|---:|
| 32 | 0 | 1.25 | 0.03 |
| 48 | 0 | 1.5 | 0.01 |
| 32 | 0.01 | 0.625 | 0.01 |

These are separate acceptance cases. Strength changes with resolution, so the table cannot establish a convergence order. The reversal tests linear rephasing only.

## Singular origin

For the origin derivation let $x=f/M$ in both sectors. Define the charge and face-current rows $Q=m_C u$ and $J=a_F u$ with species and velocity sums implied. The response to pressure is $H_e=I-\zeta\lambda(1+\lambda\zeta^\top m_C\zeta)^{-1}\zeta^\top m_C$, $\zeta=2\mu$, $\lambda=\beta B|F|/2$. With compression off use $H_e=I$. For kinetic electrons project out charge along $H_e^{-1}u$ divided by $QH_e^{-1}u$. Set $b=m_F^{-1}J^\top$ and $\sigma=Jb$. For current $r=Jx_o$ subtract $b(r-c)/\sigma$, where $c=\sum(r/\sigma)/\sum(1/\sigma)$ in electrostatics and $c=0$ in electromagnetics. Apply the same current correction to the unconstrained rate.

The diagnostic and energy lift share the constrained pressure response $B_\parallel=-\lambda\zeta^\top m_C x/(1+\lambda\zeta^\top m_C\zeta)$. Consequently $B_\parallel+\lambda\zeta^\top m_C H_e x=0$. The ordinary finite-mode solve has a singular matrix at the origin and cannot supply this diagnostic.

In electrostatics $D Jx_o=0$ requires constant current. The multiplier $(r-c)/\sigma$ has zero mean, hence lies in the range of $G$ at every periodic resolution. Its power against constant current vanishes. Recover $\phi$ by dividing each nonconstant Fourier coefficient by the symbol of $G$ and fixing the surface mean. The reference projects the state and rate without reporting this potential. In electromagnetics the inductive multiplier has no mean constraint and acts against zero current. Adiabatic electrons instead require only total neutrality and the Boltzmann surface subtraction.

## Coupled terms and limits

Even magnetic drifts act on their own grid. The odd Coriolis coupling uses cubic interpolation and the mass adjoint. Gradients and flow shear provide physical work. A pitch-only collision model uses the existing scattering operator with its rate divided by the weight factors above. Full collisions use [the Landau pair form](operators/landau.py) on each grid separately. This form requires a closed set of evolved species and full diffusion and drag. It stores even and odd velocity blocks at adaptive knots in $(k_\perp/B)^2$ for each field strength, so storage does not grow with the number of perpendicular modes on a fixed wavenumber range. Each interval is bisected until the midpoint defect in every species block is at most 0.5% of the geometric mean of the corresponding diagonal Frobenius norms, which is a sampled error estimate. Linear interpolation has nonnegative weights that sum to one. It therefore preserves nonnegative work at equal temperatures and every null vector common to the knots. The knot at zero keeps the collisional invariants exact there. It compiles [the angular integral](operators/rings.cpp) with g++ in a temporary directory on first use. For the equal-temperature identities require nonnegative sampled collision loss. At every parallel and perpendicular node on both grids, require the symmetric part of the local stiffness to satisfy $\lambda_{\min}\geq -N\epsilon\lVert S\rVert_2$ for matrix width $N$ and FP64 machine epsilon $\epsilon$. The report gives the lowest relative eigenvalue on each grid. A separate regression integrates both gyrophases directly at finite perpendicular wavenumber. For unequal temperatures the regression checks energy exchange at zero perpendicular wavenumber. With unit densities, ion temperature and ion mass, let $\sigma^2=1+T_e/m_e$. The pair rate is proportional to the product of the densities at fixed Coulomb logarithm, so its derivative with respect to either fractional density equals the rate itself. The conditional variance of either perpendicular velocity component at fixed relative velocity is $T_e/(m_e\sigma^2)$. Contracting the two transverse components with the Landau tensor and averaging the inverse relative speed gives ion energy loss $2\sqrt{2/\pi}\,\gamma_{ie}(1-T_e)/(m_e\sigma^3)$ and opposite electron loss. The check uses $T_e=1.5$, $m_e=0.04$ and a 1% rate tolerance. At equal temperatures the separate [C5](../../docs/validation/relaxation.md) check uses opposite thermal perturbations.

## Nonlinear transfer

The state, field solves, parallel transforms, interpolation, closure and RK4 arithmetic stay in double precision. The bracket converts the scaled inputs before packing the perpendicular gradients and restores complex128 after cropping the output spectra. Only the state inverse transform carries the FFT normalization. The potential inverse and product forward transforms are unnormalized. Each mixed end has its own four-plane averages. Both ends share one batch of transforms. The adjoint sums the two contributions at a joined face before applying the local stencil transpose.

Use the [perpendicular bracket](../../gyaradax/backends/jax/spectral.py) with the production Fourier padding. For $r=C,F$ let $w_r=N_r/h$ include half weights for the two copies of a linked face. Write $d_r$ for the local bracket coefficient and $s_r=\sqrt[3]{L_r d_r/(u_a M_r)}$ for its signed mass scaling. Multiply each argument by $s_r$ and multiply the weak output by $s_r/(L_r w_r)$. At a point with common weight the three factors cancel to $d_r/(u_a M_r)$. The second argument is the field lift $h_r-x_r=u_a M_r\chi_r$. Species, parallel velocity and magnetic moment are parameters of the bracket, so its velocity columns are evaluated in blocks. A potential depends on parallel velocity only through a factor, so its gradients are computed once per species and magnetic moment. The number of blocks keeps the estimated real gradients of all products in one block below 2 GiB. A single column is the smallest block.

Write $B_r(X,Y)$ for the weak perpendicular product on grid $r$ with unit coefficient. Let $(E,O)$ be the scaled state, $(U,V)$ the scaled field lift, and $P$ the centre-to-face map. Before the output scaling the two rates are

$$
R_C=B_C(E,U)+P^\top B_F(O,V),\qquad R_F=B_F(O,PU)+B_F(PE,V).
$$

The even-even term is pointwise in the interior. Only the even leg of a mixed interaction crosses grids. The transpose sums contributions from both copies of a shared face. In electrostatics $V=0$.

At either end each Fourier mode is open or linked. For the even product a linked mode has no endpoint unknown. Average the two adjacent midpoints across the join for that leg and return its weak contribution by the transpose. Its extra slot has zero quadrature weight. When all three modes of a triad have the same weight, multiply the pointwise product by that weight. Otherwise label the two legs of the same type $X,Y$ and the remaining leg $Z$. On the four affected planes use the symmetric weak form

$$
G(X,Y,Z)=\sum_i w_{Z,i}X_iY_iZ_i+\left(\frac14\sum_i Z_i\right)\sum_j(w_{X,j}-w_{Z,j})X_jY_j .
$$

The grouping is independent of which leg is the output. For $Z=1$ the form reduces to the $w_X$ inner product. The two sets of four endpoint weights have equal sums on each grid, so any two constant inputs return the correct weak weight on the third leg. Applying this same form in all permutations preserves the cancellation of nonlinear work against the energy variables. Cross-group corrections can still change smooth profiles near physical ends. The pointwise product uses the sampled parallel grid, so frequencies beyond its cutoff can alias. On an even periodic grid the symmetric half-step annihilates the alternating centre profile at faces. CB8 tests the sampled even-even product and constant slab rates on both grids.

For a mixed even product on a single left end, take two open legs and one linked profile $Z$. With one open input constant, the open endpoint samples the four-plane mean of $Z$. The midpoint average across the join gives $Z(0)+O(h^2)$, followed by samples at $h/2,3h/2,5h/2$. Thus the result is $Z(0)+(9/8)hZ'(0)+O(h^2)$. The local error is first order for a nonzero slope. The transfer check uses $Z(s)=\sin(2\pi s)/(2\pi)$ on a unit turn, with the endpoint rate normalized by the rate for $Z=1$.

The order is sharp for a symmetric correction confined to these four planes with the current weights. In cell units let $t=(0,1/2,3/2,5/2)$ and $w_L=(0,1,1,1)$ for the linked leg. Testing two constant open legs against a linear linked leg gives $w_L^\top t$ if the linked return preserves constants. The same trilinear form gives $w_C^\top t$ if an open return reproduces the linear profile. Their difference $(w_C-w_L)^\top t=-1/24$ rules out both conditions together. This argument concerns a single end with fixed weights and pointwise interior products. It gives no global convergence order for the solution.

## Sampling and diagnostics

[The sampling adapter](initialization.py) accepts a signed distribution at cell centres. For a collocated warm start use `initialize(op, df)`. On a closed path it shifts the odd part by a real orthogonal spectral half-step. On an open path it interpolates the odd part to unique faces along the whole chain. Four centre samples determine the local cubic, including across turn joins. Only the two physical ends require extrapolation, for both parities. The endpoints evolve independently after initialization. Native staggered states already contain the odd faces and require no interpolation.

For the open centre-to-face map $L$ the first two rows on the first four centres are $(35,-35,21,-5)/16$ and $(5,15,-5,1)/16$. The interior row is $(-1,9,9,-1)/16$ and the other end uses the reflected rows. Thus $\|L\|_\infty=6$, $\|L\|_1=15/4$ and $\|L\|_2\le\sqrt{45/2}$ independently of the chain length. This bound is in unweighted coordinates. The alternating input vanishes on the interior faces and has gain six at the outermost faces. Observation uses a separate cubic from faces to centres. Requiring an exact round trip would amplify short waves because the interior observation symbol vanishes at Nyquist.

P2, P3 and P4 supply analytic samples at both centres and faces. The even part uses the centre values and the two physical endpoint values. The odd part uses the face values directly. The [orbit scorer](../orbit_theory.py) checks the first observation against the predicted cubic sampling of the analytic launch. All error metrics, including the first time sample, retain the continuum target. P3 and P4 sample the full two-grid energy budget at every RK4 step and integrate its powers by Simpson quadrature. The centre samples still determine transmission, field errors and the incident waveform. The P3 backward band uses the same fixed frequency interval as the collocated comparison. The `packets` case seeds the staggered arrays directly and advances the same electromagnetic system as P4. Its budget uses both parity norms, characteristic end loss and all entries of $Q$ across the interior cuts.

Let $P_C,P_F$ retain all but the four outer rows at each end of each grid. The slab packets have no mirror force and the masks remove the physical boundary terms. Transposing the centre contribution gives the inward power

$$
\operatorname{Re}\left[z_C^* P_C R_C + z_F^* P_F R_F\right]
= \operatorname{Re}\left[(a_F z_F)^* (Q P_C - P_F Q) z_C\right].
$$

Write $B_C=I-P_C$ and $B_F=I-P_F$. The cut operator factors as

$$
Q P_C - P_F Q = B_F Q P_C - P_F Q B_C .
$$

Only eight rows and eight columns of $Q$ enter. Packet setup applies $Q$ to the outer centre basis vectors and obtains the outer face rows by automatic transposition of $Q$. This includes the nonlocal terms and keeps the measurement independent of the implemented divergence. Each sample contracts the two stored blocks with the lifted state in linear time. The [cut regression](../../tests/regression/test_staggered.py) compares with the dense operator and perturbs the weak rates to check independence.

The first RK4 stage supplies the field lift, weak rates, end powers and numerical rates. Only the final sample needs a separate evaluation. The streaming identity `max_work_defect` measures the largest absolute sum of weak streaming work and outward power over these samples, multiplied by the duration and divided by initial energy.

## Fully discrete energy

In any fixed closed linear lossless sector let $K$ denote the positive free-energy matrix and $A$ the generator. Form $B=K^{1/2}AK^{-1/2}$. If $B^*=-B$, $B$ has an orthogonal modal basis. For one imaginary eigenvalue $i\omega$, the RK4 factor satisfies

$$
|R(i y)|^2=1-y^6(8-y^2)/576,\quad y=\omega\Delta t.
$$

For an isolated undamped characteristic this gives $\Delta t\,\pi|c|/h\le 2\sqrt2$ on even grids. Under the closed-sector RK bound the energy of every state is nonincreasing. This bound applies to the closed lossless sector. A nonpositive work rate alone gives no such RK guarantee for a nonnormal operator.

## Linear time integration

For one finite $k_y$, let $P$ impose the shared faces, velocity parity and active slots, and let $A$ be the time-independent linear generator including the field response, open ends, drive, collisions and enabled losses. The [filtered probe](../../gyaradax/solver/filtered_probe.py) acts on the flattened pair through $PAP$. It estimates a lower bound on the first RK4 stability crossing for modes with nonpositive real part. Its two Gaussian probes use 256 powers each, with one and five generator applications per power respectively. The [production derivation](../../docs/numerics/index.md#time-integration) gives the probabilistic assumptions. The ceiling is the smaller of the limit times the safety factor (default 0.95) and any user bound. It does not bound transient amplification or the error of a growing mode. Arnoldi uses this ceiling throughout to keep its map linear.

For time evolution let $x$ be the projected incoming state, $k_1,\ldots,k_4$ the classical RK4 slopes without the timestep factor, $z=\Delta t A$, and $k_e=A R(z)x$ the slope at the proposed endpoint. Substituting the four stage polynomials gives

$$
d=\frac{\Delta t}{15}(k_1-2k_3-2k_4+3k_e)=\frac{z^5}{120}x,\qquad
\exp(z)x-R(z)x=d+O(\Delta t^6).
$$

This identity requires a constant linear generator. The leading term estimates local error as the timestep tends to zero. It gives no general global error bound. The endpoint slope becomes the next first slope, with the same rescaling as the state at a window boundary. After the initial slope each trial costs four generator applications plus the energy norms of the endpoint and defect. Phase tracking evaluates the initial potential once per window and reuses the potential from the endpoint norm on each accepted step. Rejected trials leave the stored midpoint profile unchanged.

For a single eigenmode with eigenvalue $\lambda$ and nonzero potential, each overlap contributes $\arg R(\lambda\Delta t)$. Acceptance implies $|\lambda\Delta t|\le(120\,\mathrm{rtol})^{1/5}$, below $0.165$ at the default tolerance. This resolves the phase within a step even when the window spans several turns. The stability ceiling alone gives no such guarantee. During a transient the accumulated phase depends on the sequence of profiles, so convergence also requires the independent generator residuals.

Assume $\|x\|_W=\sqrt{2W(x)}$ is a norm on the active space. Define $q=\|d\|_W/(\mathrm{rtol}\,\|x\|_W)$, floored at FP64 machine epsilon. Accept a trial with $q\le1$, positive finite endpoint norm and finite advancing time. The proportional-integral controller multiplies the accepted step by $0.9q^{-0.7/5}q_{\rm prev}^{0.4/5}$, clipped to $[0.2,2]$ and subject to the ceiling. The previous accepted ratio starts at one. A rejected trial leaves this history unchanged and reduces the step by the factor $\max(0.1,0.9q^{-1/5})$. Invalid trials halve the step. The controller stops after eight consecutive rejections. Reduce the tolerance to check temporal convergence independently of the mode convergence criterion.
