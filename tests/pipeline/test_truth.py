"""Known-truth floors for the fixed simulated designs."""

import json

import pytest


# Leave room for scientifically small variation around the measured seeds while failing meaningful regressions in
# release completeness, genotype errors, founder accuracy/completeness, phasing, pedigree recovery or crossovers.
# 4.43 baselines by design: called fraction, genotype error, founder called error / (errors + missing), phased share,
# correct edges / true edges (exact configs / correct parent states), crossover called/exposed, crossover hit rate:
# core      .9766 / .000061 / .000111 (.00302) / .9850 / 120/120 (80/80) / .9238 / 1.0000;
#   (chr4 has a 27.2 cM genuine IBD tract between two founders where conservative gap_refit/refit withholding leaves
#    151 missing alleles with 0 called-allele errors across chr4 and 6/54,000 called founder errors genome-wide)
# lowdepth  .8653 / .000118 / .001778 (.01150) / .9465 / 120/120 (76/76) / .8998 / .9913;
# longread  .9751 / .000006 / .000000 (.00003) / .9515 / 120/120 (78/78) / .9459 / 1.0000;
# structure .9700 / .000010 / .000028 (.00033) / .9415 /  47/54  (33/34) / .9648 / .9948.
TRUTH_FLOORS = (
    # (design, call_floor, genotype_ceiling, founder_called_err_ceiling, founder_err_miss_ceiling, phase_floor, edge_floor)
    ("core", 0.94, 0.0003, 0.0010, 0.005, 0.95, 116),
    ("lowdepth", 0.78, 0.0006, 0.0050, 0.018, 0.88, 104),
    ("longread", 0.94, 0.0002, 0.0010, 0.003, 0.92, 112),
    ("structure", 0.94, 0.0002, 0.0010, 0.003, 0.90, 36),
)


def check_truth_summary(
    summary: dict,
    design: str,
    call_floor: float,
    genotype_ceiling: float,
    founder_called_ceiling: float,
    founder_ceiling: float,
    phase_floor: float,
    edge_floor: int,
) -> None:
    """Assert known-truth evaluation summary floors for one fixed simulated design."""
    totals = summary["totals"]
    assert totals["called_alleles"] / totals["total_alleles"] >= call_floor
    assert totals["genotype_errors"] / totals["called_genotypes"] <= genotype_ceiling
    assert totals["phased_share"] >= phase_floor
    # Switch errors are small counts on these runs (4.43: 0 on core/longread, 1/109,777 on structure, 18/143,533 = 1.25
    # per 10,000 on lowdepth): a ceiling of 5 per 10,000 leaves a ~4x margin over Poisson swing while catching real
    # phasing regressions.
    assert totals["switch_errors"] / totals["phased_true_heterozygotes"] < 0.0005
    founder = [row for row in summary["founders"] if row["stage"] == "founder_refit"]
    assert len(founder) == len(summary["chromosomes"])
    truth_alleles = sum(row["truth_alleles"] for row in founder)
    assert sum(row["called_allele_errors"] for row in founder) / truth_alleles <= founder_called_ceiling
    assert sum(row["truth_to_panel_errors_missing"] for row in founder) / truth_alleles <= founder_ceiling

    pedigree = summary["pedigree"]
    assert pedigree["extra_edges"] == 0
    assert pedigree["correct_edges"] >= edge_floor
    assert pedigree["correct_edges"] + pedigree["missing_edges"] == pedigree["true_edges"]
    if design == "structure":
        assert pedigree["expected_states"]["one_observed_parent"] == 18
        assert pedigree["true_edges"] == 54
        assert pedigree["correct_parent_states"] >= 28
        assert pedigree["exact_configurations"] >= 26

    # 4.43 baseline interval hit rates are 99.1–100%, with 90.0–96.5% as many called intervals
    # as true crossovers in observed spans. Both floors reject empty or weak maps.
    chromosomes = summary["chromosomes"]
    called = sum(row["called_crossovers_on_correct_edges"] for row in chromosomes)
    hits = sum(row["reported_intervals_containing_true_crossover"] for row in chromosomes)
    exposed = sum(row["true_crossovers_in_inferred_exposure"] for row in chromosomes)
    assert called / exposed >= 0.80
    assert hits / called >= 0.96


@pytest.mark.parametrize(
    "design,call_floor,genotype_ceiling,founder_called_ceiling,founder_ceiling,phase_floor,edge_floor",
    TRUTH_FLOORS,
)
def test_truth_accuracy(
    run_path,
    design,
    call_floor,
    genotype_ceiling,
    founder_called_ceiling,
    founder_ceiling,
    phase_floor,
    edge_floor,
):
    path = run_path(design) / "run" / "evaluation" / "summary.json"
    summary = json.loads(path.read_text())
    check_truth_summary(
        summary,
        design,
        call_floor,
        genotype_ceiling,
        founder_called_ceiling,
        founder_ceiling,
        phase_floor,
        edge_floor,
    )
