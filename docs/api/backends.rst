Backends
========

The solver calls its field solve, linear RHS and nonlinear bracket through a
:class:`~gyaradax.backends.ops.SolverOps` object. :func:`~gyaradax.backends.create_ops`
returns the pure-JAX implementation or the CUDA one (fused FFI kernels, cuFFT and cuFFTDx).

``gyaradax.backends``
---------------------

.. automodule:: gyaradax.backends

``gyaradax.backends.ops``
-------------------------

.. automodule:: gyaradax.backends.ops

JAX backend
-----------

.. autoclass:: gyaradax.backends._jax.JAXOps
   :members: nonlinear_term_iii, linear_rhs

CUDA backend
------------

.. autoclass:: gyaradax.backends._cuda.CUDAOps
   :members: nonlinear_term_iii, linear_rhs, linear_rhs_from_g, compute_fields

.. autofunction:: gyaradax.backends.cuda.library.is_available

Inspecting a plan
-----------------

Inspect ``solver.plan`` before running a simulation. The plan records
which numerical implementations will run and why a requested optimization
was unavailable. For an individual operator experiment, build
``ops = create_ops(pre, params)`` and call ``ops.plan(df, params, pre)`` with
a distribution or its JAX shape and dtype.

``solver.pre`` is a :class:`~gyaradax.core.state.GKPre` pytree. Read common
arrays through groups such as ``pre.species.bessel`` and ``pre.fields``.
Native parallel transport uses ``pre.native.streaming``. SBP transport uses
``pre.sbp``, with optional origin and upwind data. Unused groups are
``None``. Backend selection and kernel capabilities stay in the plan.

.. automodule:: gyaradax.backends.planning
