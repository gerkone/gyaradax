"""Execution families independent of the host running pytest."""

import pytest

# Linear stages never evaluate the FFT bracket.
LINEAR_SOLVERS = (
    pytest.param("jax", id="jax"),
    pytest.param("cuda", id="cuda", marks=pytest.mark.cuda),
)

# The JAX bracket supports both FFT layouts. CUDA selects its own layout.
JAX_BRACKETS = (
    pytest.param("jax", False, False, id="jax-r2c-fp64"),
    pytest.param("jax", False, True, id="jax-r2c-mixed"),
    pytest.param("jax", True, False, id="jax-z2z-fp64"),
    pytest.param("jax", True, True, id="jax-z2z-mixed"),
)
CUDA_BRACKETS = (
    pytest.param("cuda", False, False, id="cuda-fp64", marks=pytest.mark.cuda),
    pytest.param("cuda", False, True, id="cuda-mixed", marks=pytest.mark.cuda),
)
NONLINEAR_SOLVERS = JAX_BRACKETS + CUDA_BRACKETS
