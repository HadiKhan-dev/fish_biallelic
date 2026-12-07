"""Known-truth floors for the fixed simulated designs."""

import json

import pytest


# Leave room for scientifically small variation around the measured seeds. Large changes to
# release completeness, genotype errors, founder recovery or edge recall should fail these floors.
# Baselines by design: called fraction, genotype error, founder error (errors + missing), phased share, correct edges.
# core .744/.00009/.0011/.962/116; lowdepth .076/.00033/.0113/.593/32;
# longread .639/.00007/.0010/.877/94; structure .643/.00006/.0108/.725/24.
# 4.36: the founder refit publishes its one-carrier calls unknown (docs/methods/release.md): on the structure run
# 552 such calls (0.18 % locally wrong) move from errors-or-called to missing, founder error .0112 -> .0126 (replayed
# on the shared run); the ceiling keeps its former relative margin (about 11 %). The other designs moved by at most
# .0009 (lowdepth .0113 -> .0121) and keep theirs.
# 4.36: the unexplained copy's mass is estimated per contig (D-proc); on the structure design's long blocks (about
# 19 cM) the estimate is 0.098-0.137 and the painting withholds correct calls (known limit, CHANGELOG 4.36): called
# .646 -> .543 (genotype errors 15 -> 14, edges 23 -> 26); the floor keeps its 4-point margin below the new value.
# 4.36: with the contamination screen and the founder refit reading the label posterior, 123 more founder alleles
# of the structure run's chr2 are published unknown (errors 87 -> 88; missing 112 -> 235): founder error .0127 -> .0158;
# the ceiling keeps its relative margin (about 11 %).
# The called fraction is that of genotypes released at the 0.1 % error budget (docs/methods/release.md). On these sparse
# designs (1,500 sites per 25-30 Mb) the genotype posterior is capped by the departure rate where reads say little, so
# the budget withholds many genotypes (at 1x, all but 7.6 %), while those released are 5 to 30 times more accurate than
# before it. The floors sit about 4 points (at 1x: 1.6 points) below the measured share: a release count of
# hundreds of thousands of genotypes moves by far less between seeds, and a lost stage moves it by far more.
@pytest.mark.parametrize(
    "design,call_floor,genotype_ceiling,founder_ceiling,phase_floor,edge_floor",
    [
        ("core", 0.70, 0.003, 0.003, 0.73, 110),
        ("lowdepth", 0.06, 0.010, 0.025, 0.12, 25),
        ("longread", 0.60, 0.004, 0.006, 0.29, 85),
        ("structure", 0.50, 0.004, 0.018, 0.45, 16),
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
