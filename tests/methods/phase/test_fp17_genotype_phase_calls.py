"""FP17: genotype and per-site phase calls. The genotype comes from the unanchored posterior, the lower genotype winning
an exact maximum tie, with an inclusive call threshold; called heterozygotes are phased from the ordered posterior at
its own inclusive threshold; a strict P10 advantage reverses the allele order, otherwise P01 order is kept (even for an
unphased heterozygote); uncalled sites stay missing and frame uncertainty is explicit."""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.science.phase import release_kernels as rk

pytestmark = pytest.mark.method_unit("fp17")

TAU_G, TAU_P = 0.9, 0.99


def _calls(genotype, ordered=None, tau_g=TAU_G, tau_p=TAU_P):
    genotype = np.asarray(genotype, dtype=np.float64).T.copy()
    ordered = genotype.copy() if ordered is None else np.asarray(ordered, dtype=np.float64).T.copy()
    m = genotype.shape[1]
    calls = np.full((m, 2), -1, dtype=np.int8)
    undetermined = np.zeros(m, dtype=bool)
    scores = np.zeros((2, m), dtype=np.float32)
    rk.site_calls(genotype, ordered, tau_g, tau_p, calls, undetermined, scores)
    return calls, undetermined, scores


def test_homozygous_and_phased_heterozygous_calls():
    calls, und, scores = _calls(
        [
            [0.95, 0.02, 0.02, 0.01],  # REF/REF
            [0.01, 0.02, 0.02, 0.95],  # ALT/ALT
            [0.002, 0.995, 0.002, 0.001],  # 0|1
            [0.002, 0.002, 0.995, 0.001],  # 1|0
        ]
    )
    assert calls.tolist() == [[0, 0], [1, 1], [0, 1], [1, 0]]
    assert und.tolist() == [False] * 4
    np.testing.assert_allclose(scores[0], [0.95, 0.95, 0.997, 0.997], rtol=1e-6)  # float32 storage
    np.testing.assert_allclose(scores[1], [0.02, 0.02, 0.995, 0.995], rtol=1e-6)


@pytest.mark.parametrize(
    "posterior, expected",
    [
        ([0.45, 0.05, 0.05, 0.45], [-1, -1]),  # 00 and 11 tie below the threshold: uncalled either way
        ([0.5, 0.25, 0.25, 0.0], [-1, -1]),  # 0 and 1 tie at 0.5 < tau
    ],
)
def test_uncalled_sites_stay_missing(posterior, expected):
    calls, und, _ = _calls([posterior])
    assert calls[0].tolist() == expected and not und[0]


@pytest.mark.parametrize(
    "posterior, genotype",
    [
        ([0.5, 0.25, 0.25, 0.0], 0),  # P(0) = P(het) = 0.5 exactly: the lower genotype wins
        ([0.0, 0.25, 0.25, 0.5], 1),  # P(het) = P(2) = 0.5: heterozygote (lower) wins
        ([0.5, 0.0, 0.0, 0.5], 0),  # P(0) = P(2)
    ],
)
def test_lower_genotype_wins_an_exact_maximum_tie(posterior, genotype):
    """With the call threshold at 0.5 the tied maximum is called, and it is the lower genotype (dyadic values: exact)."""
    calls, _, _ = _calls([posterior], tau_g=0.5)
    if genotype == 1:
        assert sorted(calls[0].tolist()) == [0, 1]
    else:
        assert calls[0].tolist() == [genotype // 2 * 1] * 2


def test_call_and_phase_thresholds_are_inclusive():
    """Posteriors exactly at the thresholds (dyadic values, exact in float64) are called and phased."""
    calls, und, _ = _calls([[0.0, 0.75, 0.0, 0.25], [0.25, 0.0, 0.0, 0.75]], tau_g=0.75, tau_p=0.75)
    assert calls.tolist() == [[0, 1], [1, 1]]
    assert und.tolist() == [False, False]
    calls, und, _ = _calls([[0.0, 0.75, 0.0, 0.25]], tau_g=0.75 + 2**-40, tau_p=0.75)
    assert calls.tolist() == [[-1, -1]]  # just above the call threshold: uncalled


def test_unphased_heterozygote_keeps_p01_order_and_marks_the_frame_undetermined():
    calls, und, scores = _calls([[0.0, 0.6, 0.38, 0.02], [0.0, 0.3, 0.68, 0.02], [0.0, 0.49, 0.49, 0.02]])
    assert calls.tolist() == [[0, 1], [1, 0], [0, 1]]  # strict P10 advantage reverses; a tie keeps 0|1
    assert und.tolist() == [True, True, True]  # heterozygous P 0.98 >= 0.9 but max(P01, P10) < 0.99


def test_genotype_from_the_unanchored_and_phase_from_the_ordered_posterior():
    """The gauge does not change unordered genotypes: the call uses the unanchored posterior even when the anchored
    (ordered) posterior of a partition without an anchor is all zero."""
    calls, und, _ = _calls([[0.0, 0.5, 0.49, 0.01]], ordered=[[0.0, 0.0, 0.0, 0.0]])
    assert calls[0].tolist() == [0, 1] and und[0]
    calls, und, _ = _calls([[0.0, 0.5, 0.49, 0.01]], ordered=[[0.0, 0.001, 0.995, 0.004]])
    assert calls[0].tolist() == [1, 0] and not und[0]


@pytest.mark.parametrize("seed", [91, 92, 93])
def test_calls_agree_with_a_vectorised_reference(seed):
    rng = np.random.default_rng(seed)
    genotype = rng.dirichlet(np.full(4, 0.3), size=400)
    ordered = rng.dirichlet(np.full(4, 0.3), size=400)
    calls, und, _ = _calls(genotype, ordered)
    unordered = np.stack((genotype[:, 0], genotype[:, 1] + genotype[:, 2], genotype[:, 3]), axis=1)
    g = np.argmax(unordered, axis=1)  # first maximum: the lower genotype on ties
    called = unordered.max(axis=1) >= TAU_G
    order = (ordered[:, 2] > ordered[:, 1]).astype(int)
    expected = np.full((400, 2), -1)
    expected[called & (g != 1)] = np.repeat(g[called & (g != 1)] // 2, 2).reshape(-1, 2)
    het = called & (g == 1)
    expected[het, 0], expected[het, 1] = order[het], 1 - order[het]
    np.testing.assert_array_equal(calls, expected)
    np.testing.assert_array_equal(und, het & (np.maximum(ordered[:, 1], ordered[:, 2]) < TAU_P))
