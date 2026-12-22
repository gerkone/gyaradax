"""Execution families independent of the host running pytest."""

import pytest

# Linear stages never evaluate the FFT bracket.
LINEAR_SOLVERS = (
    pytest.param("jax", id="jax"),
    pytest.param("cuda", id="cuda", marks=pytest.mark.cuda),
)

JAX_BRACKETS = (
    pytest.param("jax", False, id="jax-fp64"),
    pytest.param("jax", True, id="jax-mixed"),
)
CUDA_BRACKETS = (
    pytest.param("cuda", False, id="cuda-fp64", marks=pytest.mark.cuda),
    pytest.param("cuda", True, id="cuda-mixed", marks=pytest.mark.cuda),
)
NONLINEAR_SOLVERS = JAX_BRACKETS + CUDA_BRACKETS
