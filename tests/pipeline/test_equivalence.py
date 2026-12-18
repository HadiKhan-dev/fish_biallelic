"""Execution must not change results: the same simulated input run scattered, stopped-and-resumed, on two cores,
contig by contig or continued from a copy of its earlier stages gives the same released products as one wide
`haplotypes run` (AGENTS 2.3; docs/user/workflow.md).

Discrete content is compared exactly, floating content within support.compare's tolerance. One test per variant and
product family, so a failure names what diverged and xdist spreads the comparisons.
"""

import pytest

from haplotype_reconstruction.results.panels import FOUNDER_STAGES
from support.compare import differences

VARIANTS = ("equiv_scatter", "equiv_resume", "equiv_cores2", "equiv_serial", "equiv_copy")
CONTIGS = ("chr1", "chr2", "chr3")
PER_CONTIG = ("evidence_summary", "sites", "release", "founders", "painting", "phase", "recombination")
GENOME_WIDE = (
    "relatedness",
    "painting_calibration",
    "contamination",
    "site_miss",
    "refit_summaries",
    "pedigree",
    "phase_summaries",
)
# Wall-clock and CPU timing keys inside plain-dict calibration records depend on execution speed, never science.
_CALIBRATION_TIMING_KEYS = frozenset({"seconds", "cpu_seconds", "wall_seconds", "elapsed_seconds", "fold_seconds"})


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("product", PER_CONTIG)
def test_per_contig_products_match_one_wide_run(results, variant, product):
    reference, other = results("equiv"), results(variant)
    problems = []
    for contig in CONTIGS:
        left, right = getattr(reference, product)(contig), getattr(other, product)(contig)
        assert left is not None, f"reference run has no {product} for {contig}"
        assert right is not None, f"{variant} has no {product} for {contig}"
        problems += differences(left, right, f"{product}[{contig}]")
    assert not problems, f"{variant} differs from the wide run:\n" + "\n".join(problems)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("product", GENOME_WIDE)
def test_genome_wide_products_match_one_wide_run(results, variant, product):
    left, right = getattr(results("equiv"), product)(), getattr(results(variant), product)()
    assert left is not None and right is not None, f"{product} missing (reference {left is None}, {variant} {right is None})"
    if product in ("refit_summaries", "phase_summaries"):
        assert len(left) == len(CONTIGS) and len(right) == len(CONTIGS), (
            f"{product} incomplete (reference {len(left)}, {variant} {len(right)}, expected {len(CONTIGS)})"
        )
    ignore_keys = _CALIBRATION_TIMING_KEYS if product == "painting_calibration" else ()
    problems = differences(left, right, product, ignore_keys=ignore_keys)
    assert not problems, f"{variant} differs from the wide run:\n" + "\n".join(problems)


@pytest.mark.parametrize("variant", VARIANTS)
def test_founder_stage_panels_match_one_wide_run(results, variant):
    reference, other = results("equiv"), results(variant)
    problems = []
    for contig in CONTIGS:
        for stage in FOUNDER_STAGES:
            left, right = reference.stage_panels(contig, stage), other.stage_panels(contig, stage)
            if stage in ("discovery", "painting", "founder_refit"):
                assert left and right, f"{stage} panels missing on {contig} (ref={len(left)}, {variant}={len(right)})"
            problems += differences(left, right, f"stage_panels[{contig}:{stage}]")
    assert not problems, f"{variant} stage panels differ from the wide run:\n" + "\n".join(problems)

