"""Shared small inputs of the discovery method tests (docs/methods/discovery.md)."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

from support import kernel_cache

# The page-local builders module sits beside this file (tests run with --import-mode=importlib). Its name is unique
# to this page: other pages may have builders of their own in the same worker process.
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def _freeze_arrays(value, _seen=None):
    """Mark all NumPy arrays reachable from a session fixture read-only so tests cannot cross-contaminate."""
    if _seen is None:
        _seen = set()
    if id(value) in _seen:
        return value
    _seen.add(id(value))
    if isinstance(value, np.ndarray):
        value.setflags(write=False)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _freeze_arrays(item, _seen)
    elif isinstance(value, dict):
        for item in value.values():
            _freeze_arrays(item, _seen)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            _freeze_arrays(getattr(value, field.name), _seen)
    elif hasattr(value, "__dict__"):
        for item in vars(value).values():
            _freeze_arrays(item, _seen)
    return value


@pytest.fixture(scope="session")
def config():
    from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters

    return DiscoveryParameters()


@pytest.fixture(scope="session")
def known_block():
    """A well-identified block: 24 samples from 3 distinct founders over 30 sites at depth 4 (found exactly)."""
    import _discovery_builders as B

    return _freeze_arrays(B.simulate_block(11, n=24, length=30, k=3, depth=4.0))


@pytest.fixture(scope="session")
def known_result(known_block, config):
    """discover_block of ``known_block`` with the default settings and no outlier mixture."""
    import _discovery_builders as B
    from haplotype_reconstruction.science.discovery.run import discover_block

    kernel_cache.activate_in_worker()
    evidence = B.block_evidence(known_block.likelihoods, known_block.observed, known_block.sample_ids)
    return _freeze_arrays(discover_block(evidence, config, outlier_rate=0.0, bin_reset=B.BIN_RESET))
