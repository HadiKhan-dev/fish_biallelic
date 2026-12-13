"""Known-truth floors for the fixed simulated designs."""

import json

import pytest


# Leave room for scientifically small variation around the measured seeds. Large changes to
# release completeness, genotype errors, founder recovery or edge recall should fail these floors.
# 4.40 baselines by design: called fraction, genotype error, founder error (errors + missing), phased share,
# correct edges / true edges, crossover called/exposed, crossover hit rate:
# core      .9784 / .000061 / .00030 / .9868 / 120/120 / .9276 / 1.0000;
# lowdepth  .8368 / .000147 / .01183 / .9287 / 100/120 / .8846 / .9891;
# longread  .9672 / .000026 / .00092 / .9579 / 114/120 / .9466 / .9984;
# structure .9741 / .000030 / .00050 / .9401 /  34/54  / .9677 / .9857.
TRUTH_FLOORS = (
    ("core", 0.92, 0.0010, 0.003, 0.94, 114),
    ("lowdepth", 0.72, 0.0020, 0.020, 0.84, 80),
    ("longread", 0.90, 0.0010, 0.005, 0.90, 104),
    ("structure", 0.90, 0.0010, 0.010, 0.88, 26),
)


def check_truth_summary(
    summary: dict,
    design: str,
    call_floor: float,
    genotype_ceiling: float,
    founder_ceiling: float,
    phase_floor: float,
    edge_floor: int,
) -> None:
    """Assert known-truth evaluation summary floors for one fixed simulated design."""
    totals = summary["totals"]
    assert totals["called_alleles"] / totals["total_alleles"] >= call_floor
    assert totals["genotype_errors"] / totals["called_genotypes"] <= genotype_ceiling
    assert totals["phased_share"] >= phase_floor
    # Switch errors are small counts on these runs (release 4.30: 11 of 27,848 scored phased heterozygotes on lowdepth,
    # 4.0 per 10,000; 4.31: 17 of 28,016; 4.40: 14 of 135,015, 1.0 per 10,000): the ceiling of 10 per 10,000 leaves
    # a clear margin over the Poisson swing of a dozen events (AGENTS section 2.6) and still fails a systematic phase
    # loss.
    assert totals["switch_errors"] / totals["phased_true_heterozygotes"] < 0.0010
    founder = [row for row in summary["founders"] if row["stage"] == "founder_refit"]
    assert len(founder) == len(summary["chromosomes"])
    assert sum(row["truth_to_panel_errors_missing"] for row in founder) / sum(
        row["truth_alleles"] for row in founder
    ) <= founder_ceiling

    pedigree = summary["pedigree"]
    assert pedigree["extra_edges"] == 0
    assert pedigree["correct_edges"] >= edge_floor
    assert pedigree["correct_edges"] + pedigree["missing_edges"] == pedigree["true_edges"]
    if design == "structure":
        assert pedigree["expected_states"]["one_observed_parent"] == 18
        assert pedigree["true_edges"] == 54

    # 4.40 baseline interval hit rates are 98.6–100%, with 88.5–96.8% as many called intervals
    # as true crossovers in observed spans. Both floors reject empty or weak maps.
    chromosomes = summary["chromosomes"]
    called = sum(row["called_crossovers_on_correct_edges"] for row in chromosomes)
    hits = sum(row["reported_intervals_containing_true_crossover"] for row in chromosomes)
    exposed = sum(row["true_crossovers_in_inferred_exposure"] for row in chromosomes)
    assert called / exposed >= 0.75
    assert hits / called >= 0.95


@pytest.mark.parametrize(
    "design,call_floor,genotype_ceiling,founder_ceiling,phase_floor,edge_floor",
    TRUTH_FLOORS,
)
def test_truth_accuracy(run_path, design, call_floor, genotype_ceiling, founder_ceiling, phase_floor, edge_floor):
    path = run_path(design) / "run" / "evaluation" / "summary.json"
    summary = json.loads(path.read_text())
    check_truth_summary(summary, design, call_floor, genotype_ceiling, founder_ceiling, phase_floor, edge_floor)
