"""Suite-wide pytest policy and fixtures for GKW reference cases."""

import pytest

from gyaradax.core.jax_config import enable_x64
from tests.support.inventory import Inventory
from tests.support.references import (
    KINETIC_CASES,
    LINEAR_CASES,
    NONLINEAR_CASES,
    REPO_ID,
    reference_dir,
    reference_run,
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


@pytest.fixture(params=KINETIC_CASES)
def kinetic_dir(request):
    """kinetic-electron reference case."""
    return reference_dir(request, "kinetic", request.param)


@pytest.fixture
def lin_run(lin_dir):
    return reference_run(lin_dir)


@pytest.fixture
def nonlin_run(nonlin_dir):
    return reference_run(nonlin_dir)


@pytest.fixture
def kinetic_run(kinetic_dir):
    return reference_run(kinetic_dir)
