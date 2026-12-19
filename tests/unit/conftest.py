"""Shared CUDA planning probes for CPU tests."""

import pytest

from gyaradax.backends.cuda import bracket, library


@pytest.fixture
def fft_strides(monkeypatch):
    """Record column strides while isolating the mock from cached hardware results."""
    strides = []

    def workspace(m, stride, fp64):
        strides.append(stride)
        return 0

    monkeypatch.delenv("GYARADAX_BRACKET_MRAD", raising=False)
    monkeypatch.setattr(library, "fft_workspace", workspace)
    bracket._single_kernel_mrad.cache_clear()
    yield strides
    bracket._single_kernel_mrad.cache_clear()
