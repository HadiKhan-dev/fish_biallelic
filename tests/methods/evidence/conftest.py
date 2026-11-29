"""Shared small evidence inputs, computed once per test process (session scope; fixed seeds)."""

from dataclasses import replace

import numpy as np
import pytest

from tests.methods.evidence._builders import contaminated_cohort, planted_cohort


@pytest.fixture(scope="session")
def contaminated():
    """(reads, prepared): prepare_contig on a 30-library cohort whose library 3 carries 10 % foreign reads, with
    20 kb calibration fold windows so held-out calibration runs on the 0.9 Mb contig."""
    from haplotype_reconstruction.contracts.source import ContigReads
    from haplotype_reconstruction.science.evidence.parameters import EvidenceParameters
    from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters
    from haplotype_reconstruction.science.evidence.run import prepare_contig

    positions, counts, _ = contaminated_cohort()
    reads = ContigReads("c1", tuple(f"s{i:02d}" for i in range(counts.shape[0])), positions, counts)
    parameters = replace(EvidenceParameters(), read_model=ReadModelParameters(fold_window_bp=20_000))
    return reads, prepare_contig(reads, parameters)


@pytest.fixture(scope="session")
def planted():
    """(positions, counts, plants, site decision) of filter_sites on the planted deep cohort (sample QC off)."""
    from haplotype_reconstruction.science.evidence.quality.parameters import (
        SampleQualityParameters,
        SiteQualityParameters,
    )
    from haplotype_reconstruction.science.evidence.quality.site_quality import filter_sites

    positions, counts, _, plants = planted_cohort()
    site, _, _ = filter_sites(
        positions, counts, SiteQualityParameters(), SampleQualityParameters(enabled=False), team=1
    )
    return positions, counts, plants, site

