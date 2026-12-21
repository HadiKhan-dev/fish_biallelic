"""Known-truth floors for the fixed simulated designs."""

import json

import pytest


# Leave room for scientifically small variation around the measured seeds while failing meaningful regressions in
# release completeness, genotype errors, founder accuracy/completeness, phasing, pedigree recovery or crossovers.
# 4.45 baselines by design (seeds refreshed 404/401/402/405 -> 604/501/502/905 after A34-P02 replaced the per-bp
# draw_sites RNG stream with exact piecewise-constant run sampling; 4.44.0 scored the old draws identically and 4.45
# recovers 46/46 exact K across the 7 non-sparse release-benchmark arms + 122/122 across probed seeds).
# Structure's edge_floor scales from 36/54 (66.7%) to 28/40 (70.0%) for seed 905's 40-edge pedigree.
# The historical columns give called fraction, genotype error,
# founder called error / (errors + missing), phased share, correct edges / true edges (exact configs / correct parent
# states), crossover called/exposed, crossover hit rate:
# core      (s604) .9800 / .000062 / .000000 (.00000) / .9924 / 120/120 (79/79) / .9353 / 1.0000;
# lowdepth  (s501) .8066 / .000227 / .001111 (.00753) / .9863 / 112/120 (71/72) / .8630 / 1.0000;
# longread  (s502) .9778 / .000096 / .000056 (.00019) / .9947 / 120/120 (79/79) / .8985 / 1.0000;
# structure (s905) .9682 / .000050 / .000250 (.00039) / .9845 /  35/40  (29/30) / .8439 / 1.0000.
TRUTH_FLOORS = (
    # (design, call_floor, genotype_ceiling, founder_called_err_ceiling, founder_err_miss_ceiling, phase_floor, edge_floor)
    ("core", 0.94, 0.0003, 0.0010, 0.003, 0.95, 116),
    ("lowdepth", 0.78, 0.0006, 0.0050, 0.018, 0.88, 104),
    ("longread", 0.94, 0.0002, 0.0010, 0.003, 0.92, 112),
    ("structure", 0.94, 0.0002, 0.0010, 0.003, 0.90, 28),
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
    # 4.55 can retain a correct named parent while withholding the count. Previously structure
    # needed 28 resolved counts. Across all four fixtures require a useful answer for at least
    # two thirds of samples and no errors in any issued statement. The three answer kinds
    # are disjoint. Only exact configurations and joint sets resolve the count.
    samples = sum(pedigree["expected_states"].values())
    answered = samples - pedigree["unresolved"]
    resolved = pedigree["exact_configurations"] + pedigree["correct_set_answers"]
    assert 3 * answered >= 2 * samples
    assert resolved + pedigree["correct_partial_answers"] == answered
    assert pedigree["correct_parent_states"] == resolved
    if design == "structure":
        assert pedigree["expected_states"]["one_observed_parent"] == 12
        assert pedigree["true_edges"] == 40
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
