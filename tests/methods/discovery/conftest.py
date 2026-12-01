"""Shared small inputs of the discovery method tests (docs/methods/discovery.md)."""

import sys
from pathlib import Path

import pytest

# The page-local builders module sits beside this file (tests run with --import-mode=importlib). Its name is unique
# to this page: other pages may have builders of their own in the same worker process.
sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture(scope="session")
def config():
    from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters

    return DiscoveryParameters()


@pytest.fixture(scope="session")
def known_block():
    """A well-identified block: 24 samples from 3 distinct founders over 30 sites at depth 4 (found exactly)."""
    import _discovery_builders as B

    return B.simulate_block(11, n=24, length=30, k=3, depth=4.0)


@pytest.fixture(scope="session")
def known_result(known_block, config):
    """discover_block of ``known_block`` with the default settings and no outlier mixture."""
    import _discovery_builders as B
    from haplotype_reconstruction.science.discovery.run import discover_block

    evidence = B.block_evidence(known_block.likelihoods, known_block.observed, known_block.sample_ids)
    return discover_block(evidence, config, outlier_rate=0.0, bin_reset=B.BIN_RESET)
