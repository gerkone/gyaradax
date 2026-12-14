Running simulations
===================

Use :func:`~gyaradax.solver.prepare.prepare_solver` to bind a geometry and
parameters to a reusable execution plan. The solver holds the coefficients
and operators. Its state holds the distribution and integration history.
Use a new solver when changing the grid, physics or backend.

For experiments that transform individual functions with JAX,
:func:`~gyaradax.solver.prepare.gk_init` builds the distribution and history,
and :func:`~gyaradax.solver.driver.gk_run` accepts those arrays and an optional
precomputed :class:`~gyaradax.core.state.GKPre`. The output driver
``gksimulate(solver, state, n_steps, ...)`` takes a prepared solver and its
state and writes diagnostics in blocks.

Import ``init_f`` from ``gyaradax.solver.initialization`` and ``gk_init`` from
``gyaradax.solver.prepare``. Both are also available on ``gyaradax``.
Use ``gyaradax.load_gkw_dump`` for the pair ``(df, metadata)`` or
``solver.load_gkw(path)`` to start a new growth window at the dump time.

Preparation and initialization
------------------------------

.. automodule:: gyaradax.solver.prepare

.. automodule:: gyaradax.solver.initialization

Simulation drivers
------------------

.. automodule:: gyaradax.solver.driver
