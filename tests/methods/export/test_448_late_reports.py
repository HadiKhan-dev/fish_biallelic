"""Report the original probabilities, identifier boundaries and fractional bin centres."""

from dataclasses import replace
from pathlib import Path

import pytest

from haplotype_reconstruction.outputs.reports.painting import _diagnostic_summary
from haplotype_reconstruction.outputs.reports.recombination import junction_tables, meiosis_tables
from tests.methods.export._builders import make_recombination

pytestmark = pytest.mark.method_unit("ou18")


def test_read_sharing_summary_retains_real_fields():
    rows = [
        dict(library="all", samples=3, contigs=2, active_samples=3, T=4.1, approximate_conditional_p=.05, winning_length_bp=51),
        dict(library="subset", samples=1, contigs=0, active_samples=0, T=None, approximate_conditional_p=None, winning_length_bp=None),
    ]
    result = _diagnostic_summary(Path("diag.json"), dict(libraries=rows))
    assert result["libraries"] == rows  # unchanged serialized payload


def test_fractional_ranges_and_identifiers():
    product = make_recombination()
    co, spans = product.crossovers.copy(), product.callable_spans.copy()
    co[0, :2] = spans[0, :2] = (100.75, 200.25)
    events, coverage, _ = meiosis_tables(replace(product, crossovers=co, callable_spans=spans))
    for row in (events[0], coverage[0]):
        assert (row["left_bp"], row["right_bp"]) == (100.75, 200.25)  # exact stored half/quarter positions
    locus = replace(product.junctions[0], parents=("a;b:1/2",), children=("child;1", "child;1"))
    rows, members = junction_tables([locus])
    assert rows[0]["parents"] == 1 and rows[0]["children"] == 2
    assert [r["value"] for r in members] == ["a;b:1/2", "child;1", "child;1"]
