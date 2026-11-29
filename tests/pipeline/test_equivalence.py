"""Execution must not change results: the same simulated input run scattered, stopped-and-resumed, on two cores or
contig by contig gives the same released products as one wide `haplotypes run` (AGENTS 2.3; docs/user/workflow.md).

Discrete content is compared exactly, floating content within support.compare's tolerance. One test per variant and
product family, so a failure names what diverged and xdist spreads the comparisons.
"""

import pytest

from support.compare import differences

VARIANTS = ("equiv_scatter", "equiv_resume", "equiv_cores2", "equiv_serial")
CONTIGS = ("chr1", "chr2", "chr3")
PER_CONTIG = ("sites", "release", "founders", "painting", "phase", "recombination")
GENOME_WIDE = ("relatedness", "pedigree")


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
    problems = differences(left, right, product)
    assert not problems, f"{variant} differs from the wide run:\n" + "\n".join(problems)

