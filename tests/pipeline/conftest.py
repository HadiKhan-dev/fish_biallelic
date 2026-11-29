"""Open completed simulations built by tests/run_suite.py for the pipeline tests."""

import pytest

from support import runs


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "tests/pipeline/" in item.nodeid or item.nodeid.startswith("pipeline/"):
            item.add_marker(pytest.mark.pipeline)


@pytest.fixture(scope="session")
def run_path():
    """`run_path(name)`: the complete run folder of shared design `name` (holding simulation.toml, run/, BUILT.json)."""
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = runs.require(name)
        return cache[name]

    return get


@pytest.fixture(scope="session")
def results(run_path):
    """`results(name)`: the public Results reader of shared design `name`."""
    from haplotype_reconstruction.interface.api import open_results

    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = open_results(run_path(name) / "run")
        return cache[name]

    return get
