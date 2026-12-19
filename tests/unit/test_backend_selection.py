"""Tests for backend selection and optional CUDA imports."""

from __future__ import annotations

import builtins
import importlib
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from gyaradax.backends._jax import JAXOps
from gyaradax.core.params import GKParams


def _fail_cuda_import() -> None:
    raise AssertionError("CUDA backend should not be imported for this path")


def _run_fresh_python_with_cuda_import_blocked(code: str) -> None:
    blocker = """
import builtins
import sys
_original_import = builtins.__import__
def _blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == 'gyaradax.backends._cuda' or name.startswith('gyaradax.backends._cuda'):
        raise ImportError('simulated missing optional CUDA module')
    return _original_import(name, globals, locals, fromlist, level)
builtins.__import__ = _blocked_import
"""
    trailer = """
assert 'gyaradax.backends._cuda' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", blocker + code + trailer], check=True)


def test_import_gyaradax_does_not_require_cuda_module_in_fresh_process() -> None:
    _run_fresh_python_with_cuda_import_blocked(
        """
import gyaradax
assert hasattr(gyaradax, 'load_config')
"""
    )


def test_top_level_load_config_import_does_not_require_cuda_module_in_fresh_process() -> None:
    _run_fresh_python_with_cuda_import_blocked(
        """
from gyaradax import load_config
assert callable(load_config)
"""
    )


def test_jax_backend_selection_does_not_require_cuda_module_in_fresh_process() -> None:
    _run_fresh_python_with_cuda_import_blocked(
        """
from gyaradax.backends import create_ops
from gyaradax.backends._jax import JAXOps
from gyaradax.core.params import GKParams
from types import SimpleNamespace
ops = create_ops(SimpleNamespace(sbp=None, native=None), GKParams(backend='jax'))
assert isinstance(ops, JAXOps)
"""
    )


def test_backends_package_import_does_not_require_cuda_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU/base import should not eagerly import the optional CUDA backend module."""
    monkeypatch.delitem(sys.modules, "gyaradax.backends", raising=False)
    monkeypatch.delitem(sys.modules, "gyaradax.backends._cuda", raising=False)

    original_import = builtins.__import__

    def blocked_import(
        name: str,
        globals: dict[str, Any] | None = None,
        locals: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if name == "gyaradax.backends._cuda" or name.startswith("gyaradax.backends._cuda"):
            raise ImportError("simulated missing optional CUDA module")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    module = importlib.import_module("gyaradax.backends")

    assert hasattr(module, "create_ops")
    assert "gyaradax.backends._cuda" not in sys.modules


def test_jax_backend_selection_does_not_load_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    import gyaradax.backends as backends

    monkeypatch.setattr(backends, "_load_cuda_backend", _fail_cuda_import)

    ops = backends.create_ops(SimpleNamespace(sbp=None, native=None), GKParams(backend="jax"))

    assert isinstance(ops, JAXOps)


def test_auto_without_gpu_does_not_load_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    import gyaradax.backends as backends

    monkeypatch.setattr(backends, "devices", lambda: [SimpleNamespace(platform="cpu")])
    monkeypatch.setattr(backends, "_load_cuda_backend", _fail_cuda_import)

    ops = backends.create_ops(SimpleNamespace(sbp=None, native=None), GKParams(backend="auto"))

    assert isinstance(ops, JAXOps)


def test_auto_with_gpu_and_cuda_import_failure_falls_back_to_jax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gyaradax.backends as backends

    def raise_import_error() -> None:
        raise ImportError("simulated missing optional CUDA module")

    monkeypatch.setattr(backends, "devices", lambda: [SimpleNamespace(platform="gpu")])
    monkeypatch.setattr(backends, "_load_cuda_backend", raise_import_error)

    ops = backends.create_ops(SimpleNamespace(sbp=None, native=None), GKParams(backend="auto"))

    assert isinstance(ops, JAXOps)


def test_forced_cuda_without_gpu_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import gyaradax.backends as backends

    monkeypatch.setattr(backends, "devices", lambda: [SimpleNamespace(platform="cpu")])
    monkeypatch.setattr(backends, "_load_cuda_backend", _fail_cuda_import)

    with pytest.raises(RuntimeError, match="backend='cuda' but no GPU found"):
        backends.create_ops(SimpleNamespace(sbp=None, native=None), GKParams(backend="cuda"))


def test_forced_cuda_with_import_failure_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gyaradax.backends as backends

    def raise_import_error() -> None:
        raise ImportError("simulated missing optional CUDA module")

    monkeypatch.setattr(backends, "devices", lambda: [SimpleNamespace(platform="gpu")])
    monkeypatch.setattr(backends, "_load_cuda_backend", raise_import_error)

    with pytest.raises(RuntimeError, match="backend='cuda' but CUDA backend could not be imported"):
        backends.create_ops(SimpleNamespace(sbp=None, native=None), GKParams(backend="cuda"))


@pytest.mark.parametrize("key", ["link_matrix", "volume_basis"])
@pytest.mark.parametrize("backend", ["cuda", "auto"])
def test_sbp_cuda_selection(monkeypatch, key, backend):
    from gyaradax import backends
    from gyaradax.backends.cuda import library

    monkeypatch.setattr(backends, "devices", lambda: [SimpleNamespace(platform="gpu")])
    monkeypatch.setattr(library, "is_available", lambda: True)
    monkeypatch.setattr(library, "register_ffi", lambda: None)
    from gyaradax.backends._cuda import CUDAOps
    pre = SimpleNamespace(sbp=SimpleNamespace(**{key: object()}), native=None)
    ops = backends.create_ops(pre, GKParams(backend=backend))
    assert isinstance(ops, CUDAOps)
    assert ops.pre is pre


@pytest.mark.parametrize(
    "missing",
    [
        "sbp_faces_ffi",
        "sbp_upwind_project_ffi",
        "sbp_upwind_zolotarev_ffi",
        "gyaradax_sweep_rows",
        "gyaradax_moment_chunks",
    ],
)
def test_incomplete_cuda_library_rejected_before_registration(monkeypatch, missing):
    from gyaradax.backends.cuda import library

    class IncompleteLibrary:
        def __getattr__(self, name):
            if name == missing:
                raise AttributeError(name)
            return object()

    monkeypatch.setattr(library, "_ffi_registered", False)
    monkeypatch.setattr(library.ctypes.cdll, "LoadLibrary", lambda _: IncompleteLibrary())
    monkeypatch.setattr(library.ffi, "pycapsule", lambda _: pytest.fail("partial registration"))
    with pytest.raises(RuntimeError, match=f"Rebuild.*{missing}"):
        library.register_ffi()
    assert not library._ffi_registered
