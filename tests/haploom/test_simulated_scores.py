"""Score predictions on the same real draw, directly and through the published package."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from haploom.experiment import Experiment
from haploom.genetic_map import load_map
from haploom.simulation import Observations
from haploom.simulator import VerifiedSimulation, simulate_to_directory
from haploom.validation import score_observations
from haploom.variants import read_variants


def _options(root, injection=0):
    table = root / "family.tsv"
    table.write_text("sample\tparent1\tparent2\tobserved\tsex\tgeneration\n"
                     "H\t\t\t1\nR\t\t\t1\nA\t\t\t1\n")
    copies = np.array([0, 1, 0, 0, 1, 1], np.int8)
    np.savez(root / "x.npz", positions=10 * np.arange(1, 10), alleles=np.repeat(copies[:, None], 9, axis=1))
    # At indices 2 and 3 the heterozygote retains only ALT and R has
    # neither primary copy. R is still a complete diploid elsewhere,
    # even with no reads. The caller misses every intact heterozygote.
    return dict(
        seed=174, pedigree=table, source=dict(kind="file", file=root), sample_libraries={"R": [dict(depth=0)]},
        structure=dict(enabled=True, variants=[
            dict(contig="x", kind="deletion", start=30, end=50, carriers=[0, 2, 3]),
        ]),
        reads=dict(error_rate=0, injected_outlier_rate=injection),
        artefacts=dict(enabled=True, hard_sites=1, hard_miss=1, hom_alt_miss_factor=0, miss=0,
                       stretch_cover=0, systematic_sites=0, balance_dispersion=0),
    )


def _direct(options):
    return Experiment(options, contigs=("x",), replicate=4).draw("x")


@pytest.fixture(scope="module")
def paired(tmp_path_factory):
    root = tmp_path_factory.mktemp("scores")
    options = _options(root)
    obs, direct = _direct(options)
    settings = dict(input=dict(kind="simulation", contigs=["x"]), simulation=options)
    package = simulate_to_directory(settings, root / "published", replicate=4, cpus=1)
    (block,) = read_variants(package / "observations.bcf", genetic_map=load_map(None, fallback_cm_per_mb=0))
    return obs, direct, block, VerifiedSimulation(package)


def _perfect(pair):
    n, sites = pair.shape[:2]
    return dict(calls=pair.copy(), genotype_weights=np.eye(3)[pair.sum(axis=2)], phased=np.ones((n, sites), bool),
                breaks=np.zeros((n, max(0, sites - 1)), bool))


def _loss(score, expected):
    # Tolerance is well below a single uncertain heterozygote's Brier loss.
    assert score.genotype_brier_sum == pytest.approx(expected, rel=1e-9, abs=1e-10)


def test_direct_and_reopened_phase_sets_with_missing_and_overconfident_calls(paired):
    obs, truth, block, reopened = paired
    p = _perfect(truth.alleles)
    p["calls"][0, [0, 1, 6, 8]] = [1, 0]
    p["breaks"][0, 2] = True  # Inside the deletion. The first set is wholly reversed.
    p["phased"][0, 7] = False
    p["calls"][0, 5] = [-1, 1]
    p["genotype_weights"][0, 5] = [1, 2, 1]
    p["calls"][1, 0] = [1, 1]
    p["genotype_weights"][1, 0] = [0, 0, 1]
    # These four predictions on deleted cells cannot contribute a loss.
    p["calls"][:2, 2:4] = [1, 1]
    p["genotype_weights"][:2, 2:4] = [0, 0, 1]
    native = score_observations(obs, truth, **p)
    frozen = score_observations(block, reopened, **p)
    first, second = asdict(native), asdict(frozen)
    for report in (first, second):
        # The withheld posterior costs 3/8 and the certain wrong call 2.
        loss = report["score"].pop("genotype_brier_sum")
        assert loss == pytest.approx(2 + 3 / 8, rel=1e-9, abs=1e-10)
    assert first == second
    assert (native.samples, native.markers, native.total_cells, native.excluded_non_diploid) == (3, 9, 27, 4)
    assert native.missed_cells == native.scored_missed_cells == 7
    assert not obs.ad[1].any()
    s = native.score
    assert (s.genotypes, s.called_genotypes, s.missing_genotypes, s.genotype_errors) == (23, 22, 1, 1)
    assert (s.truth_hets, s.correct_hets, s.phased_hets, s.scored_sets, s.phase_site_errors) == (7, 6, 5, 2, 1)
    # Only 0-1 are directly covered. Across withheld marker 5, orientation changes once.
    assert (s.truth_pairs, s.covered_pairs, s.pair_switches, s.comparisons, s.switches) == (6, 1, 0, 3, 1)


def test_projection_permuted_samples_and_no_scorable_diploids(paired):
    obs, direct, _, reopened = paired
    for rows, sites, excluded in [([2, 0], [1, 3, 5, 7], 1), ([1], [2, 3], 2), ([], [1, 2], 0), ([2], [], 0)]:
        clipped = Observations("x", tuple(obs.samples[i] for i in rows), obs.positions_bp[sites],
                               obs.ad[rows][:, sites])
        predictions = _perfect(direct.alleles[rows][:, sites])
        report = score_observations(clipped, reopened, **predictions)
        assert report.excluded_non_diploid == excluded
        if report.total_cells == excluded:
            assert report.score is None
        else:
            assert report.score.genotypes == 7 and not report.score.genotype_errors
            assert report.score.truth_hets == report.scored_missed_cells == 3
            _loss(report.score, 0)
        with pytest.raises(ValueError):
            score_observations(clipped, direct, **predictions)


def test_injection_target_changes_genotypes_without_rewriting_biological_truth(tmp_path):
    obs, truth = _direct(_options(tmp_path, injection=0.45))
    replacement = truth.reads.injected
    predictions = _perfect(replacement)
    biological = score_observations(obs, truth, **predictions)
    injected = score_observations(obs, truth, target="injected", **predictions)
    assert biological.target == "biological" and injected.target == "injected"
    both = truth.present.all(axis=2)
    changed = (truth.alleles.sum(axis=2) != replacement.sum(axis=2)) & both
    assert changed.any() and injected.injected_cells == truth.reads.replaced.sum()
    assert injected.scored_injected_cells == truth.reads.replaced[both].sum()
    assert biological.score.genotype_errors == changed.sum()
    _loss(biological.score, 2 * changed.sum())
    assert not injected.score.genotype_errors and not injected.score.switches
    _loss(injected.score, 0)


def test_no_replacement_and_a_whole_set_copy_swap_preserve_complete_diploid_scores(tmp_path):
    settings = _options(tmp_path)
    settings.pop("structure")
    obs, truth = _direct(settings)
    predictions = _perfect(truth.alleles)
    predictions["calls"] = predictions["calls"][:, :, ::-1]
    report = score_observations(obs, truth, target="injected", **predictions)
    assert report.total_cells == report.score.genotypes == 27
    assert report.injected_cells == report.excluded_non_diploid == 0
    assert report.score.covered_pairs == report.score.comparisons == 8
    assert report.score.switches == report.score.phase_site_errors == 0
    _loss(report.score, 0)


def test_mismatched_payloads_or_prediction_axes_do_not_score(paired):
    obs, direct, block, reopened = paired
    p = _perfect(direct.alleles)
    changed = obs.ad.copy()
    changed[1, 0, 0] += 1
    for truth in (direct, reopened):
        for other in (replace(obs, samples=obs.samples[::-1]), replace(obs, ad=changed),
                      replace(obs, positions_bp=obs.positions_bp + 1), replace(obs, ad=obs.ad[:, :-1]),
                      replace(block, ref=block.alt, alt=block.ref)):
            with pytest.raises(ValueError):
                score_observations(other, truth, **p)
    with pytest.raises(ValueError, match="axes"):
        score_observations(obs, direct, **(p | dict(calls=p["calls"][:-1])))
    with pytest.raises(ValueError, match="target"):
        score_observations(obs, direct, target="reads", **p)


def test_no_read_cells_still_bind_to_the_declared_ref_alt_order(paired):
    _, _, block, package = paired
    row = np.flatnonzero(~block.ad.any(axis=(1, 2)))[0]
    empty = replace(block, samples=(block.samples[row],), ad=block.ad[[row]])
    with VerifiedSimulation(package.root) as source:
        assert len(source.truth_for(empty)["samples"]) == 1
        with pytest.raises(ValueError, match="REF/ALT"):
            source.truth_for(replace(empty, ref=empty.alt, alt=empty.ref))
        np.testing.assert_array_equal(source.truth_for(block)["positions_bp"], block.positions_bp)
