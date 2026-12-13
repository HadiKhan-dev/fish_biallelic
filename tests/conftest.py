"""Suite-wide settings. Every test process runs one thread (the runner sets OMP/BLAS/Numba to 1 and spreads tests over
the CPU affinity with pytest-xdist); parallelism comes from many workers, never from threads inside a test.

Numerical policy (`NUMBA_DISABLE_INTEL_SVML=1`, `NUMBA_THREADING_LAYER=omp`) is applied before Numba is imported so
in-process calls match `engine/runtime.py` and load from the host's shared kernel cache (`HR_SUITE_KERNEL_CACHE`).
"""

import os
import sys
from pathlib import Path

# tests/ on sys.path: shared helpers import as `support.<module>` from any test (importlib import mode adds nothing).
_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("NUMBA_DISABLE_INTEL_SVML", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "omp")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
if os.environ.get("HR_SUITE_KERNEL_CACHE"):
    os.environ["NUMBA_CACHE_DIR"] = os.environ["HR_SUITE_KERNEL_CACHE"]

import numpy as np
import pytest

from support import kernel_cache


def pytest_configure(config):
    # Arm sticky core.kernels.enable_caches(cache_dir) early in every test-executing process (xdist
    # workers and -n 0 runs) when HR_SUITE_KERNEL_CACHE is set so lazily imported session fixtures
    # inherit the shared host kernel cache (B-119b).
    is_xdist_controller = bool(getattr(config.option, "numprocesses", None)) and not hasattr(config, "workerinput")
    eager = bool(os.environ.get("HR_SUITE_KERNEL_CACHE")) and not is_xdist_controller
    kernel_cache.activate_in_worker(eager=eager)


@pytest.hookimpl(tryfirst=True)
def pytest_fixture_setup(fixturedef, request):
    kernel_cache.activate_in_worker()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    # Pick up any newly imported `@kernel(cache=True)` dispatchers in this worker (microseconds when unchanged).
    kernel_cache.activate_in_worker()


@pytest.fixture
def rng(request):
    """A generator seeded from the test's node id: fixed across runs and orders, distinct between tests."""
    import zlib

    return np.random.default_rng(zlib.crc32(request.node.nodeid.encode()))
