"""Read-support, quality and calibration controls for evidence."""

from __future__ import annotations

from dataclasses import dataclass, field

from .quality.parameters import SampleQualityParameters, SiteQualityParameters
from .read_model.parameters import ReadModelParameters


@dataclass(frozen=True)
class DiscoverySiteRule:
    """Minimum read support for discovery, independent of cohort size.

    Discovery and local selection fit and release alleles at sites with at least
    ``minimum_total_depth`` reads across all analysed samples. Other sites remain
    on the site axis for later filling and inference. This is a read-support floor,
    not a requirement that a fixed fraction of the cohort observes the site.
    """

    minimum_total_depth: int = field(
        default=5,
        metadata={
            "provenance": (
                "Minimum total reads across analysed samples at a discovery site (reads); keeps "
                "sites with insufficient support out of allele fitting."
            ),
        },
    )

    def threshold(self) -> int:
        """The discovery support floor, independent of cohort size."""
        return self.minimum_total_depth


@dataclass(frozen=True)
class EvidenceParameters:
    """Evidence stage: loader policy -> site/sample QC -> read model -> likelihoods -> site information."""

    discovery_sites: DiscoverySiteRule = field(
        default_factory=DiscoverySiteRule,
        metadata={
            "provenance": (
                "Read-support rule for discovery (parameter group); retains low-support sites on "
                "the evidence axis for later inference."
            ),
        },
    )
    site_quality: SiteQualityParameters = field(
        default_factory=SiteQualityParameters,
        metadata={
            "provenance": (
                "Contig-calibrated site-filter controls (parameter group); sets classification, "
                "posterior and identifiability rules."
            ),
        },
    )
    sample_quality: SampleQualityParameters = field(
        default_factory=SampleQualityParameters,
        metadata={
            "provenance": (
                "Per-library founder-exclusion controls (parameter group); separates foreign-like "
                "read evidence from own alleles and local artefacts."
            ),
        },
    )
    read_model: ReadModelParameters = field(
        default_factory=ReadModelParameters,
        metadata={
            "provenance": (
                "Observed-allele-depth read-model controls (parameter group); governs held-out "
                "calibration and likelihood application."
            ),
        },
    )


# Absolute normalized genotype-probability row-sum tolerance (probability).
ROW_SUM_TOLERANCE = 1e-12

# Read-sharing curve and conservative tail constants (science/evidence/read_sharing.py, read_sharing_tail.py).
# Lag bin edges up to 1 kb where paired-end read sharing varies (bp).
FINE_EDGES_BP = (0, 25, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 700, 850, 1000)
# One-sided 95% standard normal quantile for the published upper limit of the omitted octave weight (z-score).
UPPER_Z = 1.6448536269514722
# Sites per tile in the centring-map site sums: parallel work unit and fixed summation order (sites).
READ_SHARING_TILE_SITES = 1 << 12
# Numerical rank tolerance of a bin's two-term weighted least-squares normal equations (dimensionless determinant ratio).
READ_SHARING_RANK_TOLERANCE = 1e-12
# Maximum acceptable condition number of the read-sharing centring map before reporting unresolved (dimensionless).
READ_SHARING_CONDITION_LIMIT = 1e8
# Factor multiplying Var(T) in the read-sharing range stopping rule: unbiased (E T)^2 plus octave variance (dimensionless).
READ_SHARING_RISK_VARIANCE_TERMS = 2.0
# Target number of anchor sites for conservative tail paired-moment estimation (sites).
READ_SHARING_TAIL_ANCHOR_TARGET = 4096
# Physical delete-block width for spatial uncertainty of the omitted-octave tail check (bp).
READ_SHARING_TAIL_BLOCK_BP = 1_000_000
# Nominal one-sided error level split across occupied bins in the first omitted octave (probability).
READ_SHARING_TAIL_ALPHA = 0.05

__all__ = [
    "DiscoverySiteRule",
    "EvidenceParameters",
    "ROW_SUM_TOLERANCE",
    "FINE_EDGES_BP",
    "UPPER_Z",
    "READ_SHARING_TILE_SITES",
    "READ_SHARING_RANK_TOLERANCE",
    "READ_SHARING_CONDITION_LIMIT",
    "READ_SHARING_RISK_VARIANCE_TERMS",
    "READ_SHARING_TAIL_ANCHOR_TARGET",
    "READ_SHARING_TAIL_BLOCK_BP",
    "READ_SHARING_TAIL_ALPHA",
]
