"""Suite-wide pytest policy and fixtures for GKW reference cases."""

import pytest

from gyaradax import load_geometry
from gyaradax.core.jax_config import enable_x64
from tests.support.inventory import Inventory
from tests.support.references import (
    KINETIC_CASES,
    LINEAR_CASES,
    NONLINEAR_CASES,
    REPO_ID,
    reference_dir,
)

enable_x64()


def pytest_addoption(parser):
    parser.addoption(
        "--expect-plan",
        metavar="PATH",
        help="Require the exact case IDs saved by --collect-only --inventory",
    )
    parser.addoption(
        "--inventory",
        metavar="PATH",
        help="Write selected case IDs, requirements and outcomes as JSON",
    )
    parser.addoption(
        "--require-complete",
        action="store_true",
        help="Fail if any selected case is missing or skipped",
    )
    parser.addoption(
        "--download-test-data",
        action="store_true",
        help=f"download missing GKW reference cases from {REPO_ID} into $GYARADAX_TEST_DATA",
    )
    parser.addini(
        "download_test_data",
        type="bool",
        default=False,
        help="download missing GKW reference cases, as --download-test-data",
    )


def pytest_configure(config):
    if any(
        config.getoption(name) for name in ("--inventory", "--require-complete", "--expect-plan")
    ):
        config.pluginmanager.register(Inventory(config))


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Resolve prerequisites after selection and before allocating any fixtures."""
    if item.get_closest_marker("cuda"):
        from gyaradax.backends.cuda.library import is_available

        if not is_available():
            pytest.skip("CUDA device or gyaradax CUDA library unavailable")
    if item.get_closest_marker("gpu") or item.get_closest_marker("multi_device"):
        import jax

        if item.get_closest_marker("gpu") and jax.default_backend() != "gpu":
            pytest.skip("GPU required")
        if item.get_closest_marker("multi_device") and jax.device_count() < 2:
            pytest.skip("At least two JAX devices required")


@pytest.fixture(params=LINEAR_CASES)
def lin_dir(request):
    """linear adiabatic-electron reference case."""
    return reference_dir(request, "linear", request.param)


@pytest.fixture(params=NONLINEAR_CASES)
def nonlin_dir(request):
    """nonlinear adiabatic-electron reference case."""
    return reference_dir(request, "nonlinear", request.param)


@pytest.fixture
def lin_geom(lin_dir):
    return load_geometry(lin_dir)


@pytest.fixture
def nonlin_geom(nonlin_dir):
    return load_geometry(nonlin_dir)


def _get_shape(geom):
    return (
        len(geom["intvp"]),
        len(geom["intmu"]),
        len(geom["ints"]),
        len(geom["kxrh"]),
        len(geom["krho"]),
    )


@pytest.fixture
def lin_shape(lin_geom):
    return _get_shape(lin_geom)


@pytest.fixture
def nonlin_shape(nonlin_geom):
    return _get_shape(nonlin_geom)


@pytest.fixture(params=KINETIC_CASES)
def kinetic_dir(request):
    """kinetic-electron reference case."""
    return reference_dir(request, "kinetic", request.param)


@pytest.fixture
def kinetic_geom(kinetic_dir):
    return load_geometry(kinetic_dir)


@pytest.fixture
def kinetic_shape(kinetic_geom):
    return _get_shape(kinetic_geom)
