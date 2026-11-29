"""Suite-wide settings. Every test process runs one thread (the runner sets OMP/BLAS/Numba to 1 and spreads tests over
the CPU affinity with pytest-xdist); parallelism comes from many workers, never from threads inside a test.

Numerical policy (`NUMBA_DISABLE_INTEL_SVML=1`, `NUMBA_THREADING_LAYER=omp`) is applied before Numba is imported so
in-process calls match `engine/runtime.py` and load from the host's shared kernel cache (`HR_SUITE_KERNEL_CACHE`).
"""

import os
import sys
from pathlib import Path

# tests/ on sys.path: shared helpers import as `support.<module>` from any test (importlib import mode adds nothing).
sys.path.insert(0, str(Path(__file__).resolve().parent))

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("NUMBA_DISABLE_INTEL_SVML", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "omp")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
if os.environ.get("HR_SUITE_KERNEL_CACHE"):
    os.environ.setdefault("NUMBA_CACHE_DIR", os.environ["HR_SUITE_KERNEL_CACHE"])

import numpy as np
import pytest

from support import kernel_cache


def pytest_configure(config):
    kernel_cache.activate_in_worker()


def pytest_runtest_setup(item):
    # Pick up any newly imported `@kernel(cache=True)` dispatchers in this worker (microseconds when unchanged).
    kernel_cache.activate_in_worker()


@pytest.fixture
def rng(request):
    """A generator seeded from the test's node id: fixed across runs and orders, distinct between tests."""
    import zlib

    return np.random.default_rng(zlib.crc32(request.node.nodeid.encode()))
