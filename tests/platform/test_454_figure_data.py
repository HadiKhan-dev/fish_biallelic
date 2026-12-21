"""Agreement in the manuscript tables distinguishes IDs and counts from measured values."""

from pathlib import Path
import runpy

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "paper" / "tools"
data = runpy.run_path(str(TOOLS / "figure_data.py"))


@pytest.mark.parametrize("field", ["Sample", "contig", "parent1", "label", "Track", "component"])
def test_numeric_looking_ids_are_exact(field):
    assert not data["equal_cell"]("007", "7", field)


def test_numeric_comparisons_follow_column_meaning(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("Sample,Sites,IBD0Evidence\n007,2000000000,0.125\n")
    b.write_text("Sample,Sites,IBD0Evidence\n007,2000000000,0.1250000000001\n")
    assert data["table_equal"](a, b)
    b.write_text("Sample,Sites,IBD0Evidence\n007,2000000001,0.125\n")
    assert not data["table_equal"](a, b)
    b.write_text("Sample,Sites,IBD0Evidence\n7,2000000000,0.125\n")
    assert not data["table_equal"](a, b)
    compare = data["equal_cell"]
    assert compare("0.125", 0.1250000000001, "phased_share")
    assert not compare("0.125", 0.13, "phased_share")
    assert compare("2000000000", 2000000000, "called_genotypes")
    assert not compare("2000000000", 2000000001, "called_genotypes")


def test_evaluation_comparison_preserves_numeric_looking_contigs(tmp_path):
    a, b = tmp_path / "one", tmp_path / "two"
    a.mkdir()
    b.mkdir()
    (a / "chromosomes.csv").write_text("contig,called_fraction\n007,0.50\n")
    (b / "chromosomes.csv").write_text("contig,called_fraction\n007,0.5\n")
    assert data["evaluation_comparison"](a, b)["equal"]
    (b / "chromosomes.csv").write_text("contig,called_fraction\n7,0.50\n")
    assert not data["evaluation_comparison"](a, b)["equal"]
