"""FP18: gauge-sample anchor partitions and orientation-certainty set ends. The anchor ranking (panel-allele
resemblance to homologue 0 of the most probable pair, pair labels first/last within their score, label index
otherwise, label order without informative sites) is a strict total order; set ends at the first later heterozygous bin
losing orientation certainty; NaN does not stop a set; the set statistic does not read the run's outlier rate."""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.contracts.phase import PhaseRates
from haplotype_reconstruction.science.phase.release import anchor_mask, bin_orientation, release_sample
from haplotype_reconstruction.science.phase.release_kernels import _QUANTILE_HALF_BAND
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp18")


def _ranking_from_mask(mask):
    """Labels in rank order from a complete pairwise mask over labels 0..S-1."""
    wins = mask.sum(axis=1)
    return list(np.argsort(-wins, kind="stable")), wins


def _posterior_on(S, x, y, mass=0.6):
    P = np.full((S, S), (1 - mass) / (S * S - 1))
    P[x, y] = mass
    return P


def test_hand_example_ranks_by_resemblance_with_pair_labels_first_and_last():
    """Most probable pair (1, 2); sites where a_1 != a_2: label 0 resembles a_1 everywhere (ties x = 1, after it),
    label 3 leans to a_2; ranking 1, 0, 3, 2: label 1 on homologue 0 before label 0, against label order."""
    S = 4
    alleles = np.array([[0, 0, 1], [0, 0, 1], [1, 1, 0], [1, 0, 0]], dtype=np.int8)
    labels = np.arange(S)
    mask = anchor_mask(_posterior_on(S, 1, 2), labels, labels, alleles)
    order, _ = _ranking_from_mask(mask)
    assert order == [1, 0, 3, 2]
    assert mask[1, 0] and not mask[0, 1]


@pytest.mark.parametrize("seed", [101, 102, 103, 104])
def test_the_ranking_is_a_strict_total_order_and_keeps_the_most_probable_pair_in_label_order(seed):
    rng = np.random.default_rng(seed)
    S, k = 6, 5
    alleles = rng.integers(-1, 2, size=(S, k)).astype(np.int8)
    P = rng.dirichlet(np.ones(S * S)).reshape(S, S)
    labels = np.arange(S)
    mask = anchor_mask(P, labels, labels, alleles)
    assert not mask.diagonal().any()
    off = ~np.eye(S, dtype=bool)
    assert np.all(mask[off] ^ mask.T[off])  # exactly one order of every pair of distinct labels
    _, wins = _ranking_from_mask(mask)
    assert sorted(wins.tolist()) == list(range(S))  # transitive: a total order
    x, y = divmod(int(np.argmax(np.triu(P, 1))), S)
    assert x < y and mask[x, y]


def test_without_informative_sites_the_mask_is_label_order():
    S = 4
    alleles = np.array([[0, 1, -1], [0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.int8)  # a_0 == a_1 where known
    labels0 = np.array([0, 3, 2, 1])
    labels1 = np.array([1, 2, 3, 0, 2])
    mask = anchor_mask(_posterior_on(S, 0, 1), labels0, labels1, alleles)
    np.testing.assert_array_equal(mask, labels0[:, None] < labels1[None, :])


def test_a_label_with_the_same_alleles_never_splits_a_pair_label_across_homologues():
    """Labels 3 and 4 carry a_x and a_y at every informative site: x stays first among the a_x scorers and y last
    among the a_y scorers, whatever their indices."""
    S = 5
    alleles = np.array([[0, 1], [1, 0], [1, 1], [1, 0], [0, 1]], dtype=np.int8)
    x, y = 1, 4  # a_1 = (1, 0) and a_4 = (0, 1) differ at both sites
    labels = np.arange(S)
    mask = anchor_mask(_posterior_on(S, x, y), labels, labels, alleles)
    assert mask[1, 3]  # 3 scores as x: x first
    assert mask[0, 4]  # 0 scores as y: y last
    assert mask[x, y]
    order, _ = _ranking_from_mask(mask)
    assert order == [1, 3, 2, 0, 4]


def test_mass_ordered_like_label_order_selects_the_same_mass_as_label_order():
    """Where no posterior mass sits on pairs the ranking orders against label order, the anchor keeps the same mass
    as 'homologue 0 carries the smaller label'."""
    S = 4
    alleles = np.array([[0, 0, 1], [0, 0, 1], [1, 1, 0], [1, 0, 0]], dtype=np.int8)  # ranking 1, 0, 3, 2
    labels = np.arange(S)
    P = np.zeros((S, S))
    P[1, 2], P[2, 1], P[0, 3], P[3, 0], P[1, 3] = 0.4, 0.2, 0.15, 0.15, 0.1  # pairs (1,2), (0,3), (1,3) agree
    mask = anchor_mask(P, labels, labels, alleles)
    np.testing.assert_allclose(P[mask].sum(), P[labels[:, None] < labels[None, :]].sum(), rtol=0, atol=1e-10)


def _reference_orientation(ordered, site_bin, tau_g, B):
    """Independent reference C^1-smooth cumulative-weight quantile median matching D10-19."""
    out = np.full(B, np.nan)
    het = ordered[1] + ordered[2]
    certainty = np.maximum(ordered[1], ordered[2]) / np.where(het > 0, het, 1)
    tau_lo = max(0.5, 1.0 - 10.0 * (1.0 - tau_g))
    span = tau_g - tau_lo
    for b in range(B):
        sites = (site_bin == b) & (het > tau_lo)
        if not sites.any():
            continue
        h = het[sites]
        if span > 0.0:
            u = np.clip((h - tau_lo) / span, 0.0, 1.0)
            w = np.where(h >= tau_g, 1.0, u * u * (3.0 - 2.0 * u))
        else:
            w = np.ones_like(h)
        vals = certainty[sites]
        pos = w > 0.0
        if not np.any(pos):
            continue
        vals_p, w_p = vals[pos], w[pos]
        uniq, inv = np.unique(vals_p, return_inverse=True)
        w_grp = np.bincount(inv, weights=w_p)
        tot = float(w_grp.sum())
        half = 0.5 * tot
        eta = min(float(_QUANTILE_HALF_BAND), half)
        cum = np.r_[0.0, np.cumsum(w_grp)]
        uu = np.clip((cum - (half - eta)) / (2.0 * eta), 0.0, 1.0)
        ss = uu * uu * (3.0 - 2.0 * uu)
        med = float(np.sum(np.diff(ss) * uniq))
        out[b] = tot * med + (1.0 - tot) * 1.0 if tot < 1.0 else med
    return out


@pytest.mark.parametrize("seed", [105, 106, 107])
def test_bin_orientation_is_the_median_over_confident_heterozygous_sites(seed):
    rng = np.random.default_rng(seed)
    m, B = 60, 8
    site_bin = np.sort(rng.integers(0, B - 1, m))  # bin B - 1 has no site
    ordered = rng.dirichlet(np.full(4, 0.5), size=m).T.copy()
    ordered[:, rng.random(m) < 0.5] = np.array([[0.001], [0.7], [0.298], [0.001]])
    got = bin_orientation(ordered, site_bin, 0.9, B)
    np.testing.assert_allclose(got, _reference_orientation(ordered, site_bin, 0.9, B), rtol=0, atol=1e-10)
    # Exact chromosome-mirror invariance across reversed site/bin order.
    got_rev = bin_orientation(ordered[:, ::-1].copy(), (B - 1) - site_bin[::-1].copy(), 0.9, B)
    # Allow for floating-point reduction order below the scale of a call.
    np.testing.assert_allclose(got_rev, got[::-1], rtol=1e-9, atol=1e-10)
    assert np.isnan(got[B - 1])


# ------------------------------------------------------------------------------------------- gauge sample release
S, B, SITES = 4, 6, 2


def _gauge_release(pairs, alleles, gl=None, break_bins=(), E=None, *, label_switch=0.05, epsilon=0.005):
    """Release of one gauge sample (no parents, no children) whose MAP labels are ``pairs``."""
    E = fb.pair_emissions(pairs, S)[None] if E is None else E
    rates = PhaseRates(np.full(B - 1, label_switch), np.full(B - 1, 0.01), np.full(B - 1, 1e-3), np.full(B - 1, 0.3))
    model = fb.label_model(E, [[-1, -1]], rates)
    model.X[0, 0] = [p[0] for p in pairs]
    model.X[0, 1] = [p[1] for p in pairs]
    site_bin = np.repeat(np.arange(B), SITES)
    gl = fb.het_gl(B * SITES) if gl is None else gl
    # The fixture's own release levels (genotype 0.9, phase 0.99): these tests check how sets are anchored and ended,
    # and their weak heterozygous reads reach 0.99, not the default budget.
    config = PhaseParameters(genotype_posterior=0.9, phase_posterior=0.99)
    context = fb.release_context(site_bin, alleles, gl, config=config, break_bins=break_bins, epsilon=epsilon)
    return release_sample(model, 0, context), site_bin


def _alleles(by_label):
    """int8 [S, B * SITES] from per-label allele lists over the bins."""
    return np.repeat(np.asarray(by_label, dtype=np.int8), SITES, axis=1)


def test_a_double_label_change_loses_orientation_and_ends_the_set_there():
    """(0, 1) for bins 0-2, then (2, 3): the pairing across the change is a coin flip, so orientation certainty
    drops to 1/2 at bin 3 (heterozygous: labels 2 and 3 carry different alleles) and a new set starts there, anchored
    with homologue 0 carrying label 2 (ranked first: it matches a_2)."""
    pairs = [(0, 1)] * 3 + [(2, 3)] * 3
    alleles = _alleles([[0] * B, [1] * B, [0] * B, [1] * B])
    released, _ = _gauge_release(pairs, alleles)
    assert released.set_breaks == (3,)
    assert released.calls.tolist() == [[0, 1]] * (B * SITES)
    assert not released.undetermined.any()


def test_nan_orientation_does_not_end_a_set():
    """At bin 3 labels 2 and 3 carry the same allele (sites homozygous, no witness: NaN): no stop there; the first
    tested heterozygous bin after the change (4) ends the set."""
    pairs = [(0, 1)] * 3 + [(2, 3)] * 3
    alleles = _alleles([[0] * B, [1] * B, [0] * B, [1, 1, 1, 0, 1, 1]])
    gl = fb.het_gl(B * SITES)
    gl[6:8] = [1.0, 1e-4, 1e-8]  # bin 3: homozygous REF reads
    released, _ = _gauge_release(pairs, alleles, gl=gl)
    assert released.set_breaks == (4,)
    assert released.calls[6:8].tolist() == [[0, 0], [0, 0]]


def test_one_set_when_the_labels_never_lose_their_frame():
    pairs = [(0, 1)] * B
    alleles = _alleles([[0] * B, [1] * B, [0] * B, [1] * B])
    # With a constant unordered pair, simultaneous label changes can still swap the frame.
    released, _ = _gauge_release(pairs, alleles, label_switch=0.005)
    assert released.set_breaks == ()
    assert released.calls.tolist() == [[0, 1]] * (B * SITES)  # homologue 0 carries label 0 (allele 0)


def test_a_partition_without_a_confident_heterozygous_anchor_releases_no_phase():
    """Equal sustained emission support for (2, 3) and (2, 2) leaves no confident label anchor after the cut."""
    pairs = [(0, 1)] * 3 + [(2, 3)] * 3
    E = fb.pair_emissions(pairs, S)[None]
    E[0, 2, 2, 3:] = 0.0
    alleles = _alleles([[0] * B, [1] * B, [0] * B, [1] * B])
    gl = fb.het_gl(B * SITES)
    gl[3 * SITES :] = [1e-7, 1.0, 1e-7]  # Genotype remains confident even under the homozygous label pair.
    released, site_bin = _gauge_release(pairs, alleles, gl=gl, break_bins=(3,), E=E)
    assert 3 in released.set_breaks
    after = site_bin >= 3
    het = (released.calls[:, 0] >= 0) & (released.calls[:, 0] != released.calls[:, 1])
    assert het[after].any()
    assert released.undetermined[after & het].all()
    assert not released.undetermined[~after].any()


@pytest.mark.parametrize("epsilon", [0.005, 0.0087, 1e-6])
def test_the_set_statistic_does_not_read_the_runs_outlier_rate(epsilon):
    """Labels 1 and 2 tie throughout (equal emissions with label 0) and carry the same allele except at bin 3, where
    label 2 carries label 0's allele, so the pair (0, 2) cannot produce the heterozygous reads there. Which of the two
    labels the sample carries says nothing about its frame: with no departure in the set statistic the reads select
    (0, 1) at bin 3, the bin's sites are witnesses with certain orientation, and the set continues at every outlier
    rate (a departure of 0.005 in the statistic would let (0, 2) produce the heterozygote in either order, certainty
    about 3/4, and end the set at bin 3)."""
    pairs = [(0, 1)] * B
    E = fb.pair_emissions(pairs, S)[None]
    E[0, 0, 2, :] = E[0, 2, 0, :] = 0.0
    alleles = _alleles([[0] * B, [1] * B, [1, 1, 1, 0, 1, 1], [0] * B])
    released, site_bin = _gauge_release(pairs, alleles, E=E, label_switch=0.005, epsilon=epsilon)
    assert released.set_breaks == ()
    assert released.undetermined[site_bin != 3].sum() == 0


def test_posterior_anchors_do_not_require_a_heterozygote_in_the_decoded_path():
    pairs = [(0, 1)] * B
    E = fb.pair_emissions(pairs, S)[None]
    alleles = _alleles([[0] * B, [1] * B, [0] * B, [1] * B])
    ordinary, _ = _gauge_release(pairs, alleles, E=E)
    same_posterior, _ = _gauge_release([(0, 0)] * B, alleles, E=E)
    assert np.any(~ordinary.undetermined)
    np.testing.assert_array_equal(same_posterior.calls, ordinary.calls)
    np.testing.assert_array_equal(same_posterior.undetermined, ordinary.undetermined)
    assert same_posterior.set_breaks == ordinary.set_breaks
