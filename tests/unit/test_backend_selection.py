"""Tests for backend selection and optional CUDA imports."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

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


def test_backends_package_import_does_not_require_cuda_module():
    _run_fresh_python_with_cuda_import_blocked(
        "from gyaradax.backends import create_ops\nassert callable(create_ops)\n"
    )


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
        "gyaradax_plan_id",
        "gyaradax_plan_info",
        "gyaradax_plan_instantiate",
        "gyaradax_plan_execute",
        "linear_rhs_es_rk_ffi_initialize",
        "sbp_faces_ffi_initialize",
        "sbp_upwind_project_ffi_initialize",
        "sbp_upwind_zolotarev_ffi_initialize",
        "gyaradax_sweep_rows",
        "gyaradax_upwind_in_place",
        "gyaradax_moment_chunks",
        "gyaradax_cufftdx_archs",
        "gyaradax_cufftdx_sizes",
        "gyaradax_column_workspace",
        "bracket_mixed_ffi",
        "bracket_fp64_ffi",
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


def test_stencil_targets_share_execution_and_keep_distinct_initializers(monkeypatch):
    from gyaradax.backends.cuda import library

    lib = SimpleNamespace(
        gyaradax_plan_id=lambda: 1,
        gyaradax_plan_info=lambda: 2,
        gyaradax_plan_instantiate=object(),
        gyaradax_plan_execute=object(),
        sbp_volume_ffi_initialize=object(),
        linear_rhs_fused_ffi_initialize=object(),
        bracket_fp64_ffi=object(),
    )
    types, targets = [], {}

    def register(name, handlers, platform):
        assert platform == "CUDA"
        targets[name] = handlers

    monkeypatch.setattr(library, "_register_plan_type", lambda *args: types.append(args))
    monkeypatch.setattr(library.ffi, "pycapsule", lambda symbol: symbol)
    monkeypatch.setattr(library.ffi, "register_ffi_target", register)
    stencils = ("gyaradax.stencil.sbp_volume", "gyaradax.stencil.linear_rhs_fused")
    library.register_targets(lib, stencils + ("bracket_fp64_ffi",), "candidate_")
    assert types == [(1, 2)]
    for name in stencils:
        assert targets["candidate_" + name] == {
            "instantiate": lib.gyaradax_plan_instantiate,
            "initialize": getattr(lib, name.split(".")[-1] + "_ffi_initialize"),
            "execute": lib.gyaradax_plan_execute,
        }
    assert targets["candidate_bracket_fp64_ffi"] == {"execute": lib.bracket_fp64_ffi}
