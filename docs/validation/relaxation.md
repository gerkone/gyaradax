# Analytic Landau exchange rates

Both species have unit density and temperature, charges $+1,-1$ and masses $1,m_e$. The ion-ion frequency override is one. Preserve the individual Coulomb logarithms. A uniform electrostatic perturbation admits a spatially constant current. The production weak stiffness $K$ gives the symmetric generator $-M^{-1/2}KM^{-1/2}$ acting on $M^{1/2}\delta f/F_M$. In a uniform slab only one velocity block is needed. Reflection in parallel velocity commutes with the collision matrix. Reconstruct the full matrix from the even and odd blocks to measure the initial rates.

* C4 uses opposite flows with zero total momentum.
* C5 uses opposite temperature perturbations proportional to $u^2-3/2$.

The perturbations are linearized. The temperature coefficients describe perturbations around a common background. The independent initial rates are $D\sigma^2$ and $4D/(1+m_e)$ for relative flow and temperature respectively, where $\sigma^2=1+1/m_e$ and $D=(2/3)\sqrt{2/\pi}\,\gamma_{ie}/\sigma$. These follow by contracting the difference of the two Maxwellian perturbation gradients with the relative velocity tensor. For the temperature mode only the center-of-mass velocity perpendicular to the relative velocity contributes.

The independent Galerkin calculation in `landau_reference.py` uses normalized probabilists' Hermites in $\sqrt{2}u_\parallel$ and Laguerre polynomials in $u_\perp^2$. Expand the gradients in Cartesian Hermites. For standard normal relative velocity $W$, integrate the tensor using

$$
 U(W) = \frac{2}{\sqrt{\pi}}\int_0^\infty
 (I-2t^2 WW^T)e^{-t^2|W|^2}\,dt .
$$

Gaussian expectations can be taken analytically before quadrature. Setting $u=\sqrt{2}t/\sqrt{1+2t^2}$ then leaves a polynomial on $[0,1]$ for each matrix element. This integration needs neither a close-ring cutoff nor a velocity box. The checks include four null directions, positivity of the remaining spectrum, analytical rates and invariance of low-degree blocks under order refinement.

Run `python -m pytest tests/unit/test_landau_reference.py tests/regression/test_collision_relaxation.py` to check the reference and the production operator.
