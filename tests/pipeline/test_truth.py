"""Known-truth floors for the fixed simulated designs."""

import json

import pytest


# Leave room for scientifically small variation around the measured seeds. Large changes to
# release completeness, genotype errors, founder recovery or edge recall should fail these floors.
# Baselines by design: called fraction, genotype error, founder error, phased share, correct edges.
# core .972/.0015/.00013/.791/116; lowdepth .887/.0063/.0148/.162/32;
# longread .961/.0016/.0010/.352/96; structure .947/.0013/.0064/.519/21.
@pytest.mark.parametrize(
    "design,call_floor,genotype_ceiling,founder_ceiling,phase_floor,edge_floor",
    [
        ("core", 0.95, 0.003, 0.003, 0.73, 110),
        ("lowdepth", 0.85, 0.010, 0.025, 0.12, 25),
        ("longread", 0.93, 0.004, 0.006, 0.29, 85),
        ("structure", 0.92, 0.004, 0.012, 0.45, 16),
    ],
)
def test_truth_accuracy(run_path, design, call_floor, genotype_ceiling, founder_ceiling, phase_floor, edge_floor):
    path = run_path(design) / "run" / "evaluation" / "summary.json"
    summary = json.loads(path.read_text())
    totals = summary["totals"]
    assert totals["called_alleles"] / totals["total_alleles"] >= call_floor
    assert totals["genotype_errors"] / totals["called_genotypes"] <= genotype_ceiling
    assert totals["phased_share"] >= phase_floor
    # Switch errors are small counts on these runs (release 4.30: 11 of 27,848 scored phased heterozygotes on lowdepth,
    # 4.0 per 10,000; 4.31: 17 of 28,016, all short and on one contig): the ceiling of 10 per 10,000 leaves a clear
    # margin over the Poisson swing of a dozen events (AGENTS section 2.6) and still fails a systematic phase loss.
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
        assert pedigree["missing_edges"] > 0

    # Baseline interval hit rates are 98–100%, with 73–91% as many called intervals
    # as true crossovers in observed spans. Both floors reject empty or weak maps.
    chromosomes = summary["chromosomes"]
    called = sum(row["called_crossovers_on_correct_edges"] for row in chromosomes)
    hits = sum(row["reported_intervals_containing_true_crossover"] for row in chromosomes)
    exposed = sum(row["true_crossovers_in_inferred_exposure"] for row in chromosomes)
    assert called / exposed >= 0.60
    assert hits / called >= 0.93
