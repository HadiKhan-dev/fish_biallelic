"""Shared small evidence inputs, computed once per test process (session scope; fixed seeds)."""

import dataclasses
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest

from support import kernel_cache
from tests.methods.evidence._builders import contaminated_cohort, planted_cohort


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
def contaminated():
    """(reads, prepared): prepare_contig on a 30-library cohort whose library 3 carries 10 % foreign reads, with
    20 kb calibration fold windows so held-out calibration runs on the 0.9 Mb contig."""
    from haplotype_reconstruction.contracts.source import ContigReads
    from haplotype_reconstruction.science.evidence.parameters import EvidenceParameters
    from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters
    from haplotype_reconstruction.science.evidence.run import prepare_contig

    kernel_cache.activate_in_worker()
    positions, counts, _ = contaminated_cohort()
    reads = ContigReads("c1", tuple(f"s{i:02d}" for i in range(counts.shape[0])), positions, counts)
    parameters = replace(EvidenceParameters(), read_model=ReadModelParameters(fold_window_bp=20_000))
    return _freeze_arrays((reads, prepare_contig(reads, parameters)))


@pytest.fixture(scope="session")
def planted():
    """(positions, counts, plants, site decision) of filter_sites on the planted deep cohort (sample QC off)."""
    from haplotype_reconstruction.science.evidence.quality.parameters import (
        SampleQualityParameters,
        SiteQualityParameters,
    )
    from haplotype_reconstruction.science.evidence.quality.site_quality import filter_sites

    kernel_cache.activate_in_worker()
    positions, counts, _, plants = planted_cohort()
    site, _, _ = filter_sites(
        positions, counts, SiteQualityParameters(), SampleQualityParameters(enabled=False), team=1
    )
    _freeze_arrays((positions, counts, plants, site))
    frozen_plants = MappingProxyType(dict(plants))
    return positions, counts, frozen_plants, site

