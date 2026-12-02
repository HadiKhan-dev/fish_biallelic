"""ps08: the source-gap excursion mixture.

Excursion strength at a boundary is k = theta_b (1 - min(1, n / N)), n the smaller of the two adjacent bins' observed
informative selected markers (GL spread above INFORMATIVE_GL_SPREAD) of the candidate, N =
``source_gap_support_sites``; a nonpositive N disables it. The bridged values are mixed with a uniform share of the
pre-bridge mass along that axis, T' = (1 - k) T + k U (the forward chains read it; checked against a dense reference in
test_ps10_forward and here directly)."""

import numpy as np
import pytest

from haplotype_reconstruction.science.pedigree import projection, read_score, resident
from tests.methods.pedigree_ps import _builders as B

pytestmark = pytest.mark.method_unit("ps08")


def _component_with_counts():
    """Candidate 0 has 0, 1, 3, 2 informative markers in its four bins; a flat (uninformative) observed marker and
    unobserved informative-looking markers count nothing."""
    n, bins, per_bin = 3, 4, 4
    markers = bins * per_bin
    rng = np.random.default_rng(3)
    gl = B.genotype_likelihoods(rng, n, markers)
    observed = np.ones((n, markers), bool)
    observed[0] = False
    for b, count in enumerate((0, 1, 3, 2)):
        observed[0, b * per_bin: b * per_bin + count] = True
    observed[0, 0] = True  # observed, but flat: not informative
    gl[0, 0] = 1.0 / 3
    comp = B.component(3, n=n, states=3, bins=bins, per_bin=per_bin, gl=gl, observed=observed)
    return comp, np.array([0, 1, 3, 2])


@pytest.mark.parametrize("support", [1, 2, 3, 5])
def test_strength_follows_the_smaller_adjacent_count(support):
    comp, counts = _component_with_counts()
    p = projection.project(comp, source_gap_support_sites=support, bridge_tolerance=2e-13,
                           bridge_max_iterations=128, reverse=False, failure_rate=0.0, failure_length=0.0025)
    adjacent = np.minimum(counts[:-1], counts[1:])
    expected = comp.selector_switch_probability * (1 - np.minimum(1.0, adjacent / support))
    # a product of two doubles: equal to rounding
    np.testing.assert_allclose(p.excursion[0], expected, rtol=1e-9, atol=0)
    assert np.all(p.excursion >= 0) and np.all(p.excursion <= comp.selector_switch_probability[None] + 1e-10)


@pytest.mark.parametrize("support", [0, -1])
def test_nonpositive_support_disables_the_excursion(support):
    comp, _ = _component_with_counts()
    p = projection.project(comp, source_gap_support_sites=support, bridge_tolerance=2e-13,
                           bridge_max_iterations=128, reverse=False, failure_rate=0.0, failure_length=0.0025)
    assert not np.any(p.excursion)  # exactly zero by construction


def test_excursion_mixes_a_uniform_share_into_the_chain():
    """M1 scores with the excursion equal the dense reference with T' = (1 - k) T + k U, and differ from the scores
    without it only where k > 0 (a candidate with gaps)."""
    comp, _ = _component_with_counts()
    claim = lambda: None  # noqa: E731
    pairs = np.array([[1, 0], [2, 0], [2, 1]])
    scores = {}
    for support in (0, 3):
        state = resident.resident(comp, B.parameters(source_gap_support_sites=support))
        p, t = state.projection, state.terms
        zero = read_score.component_m0(p, t, np.ones(3, bool), claim)
        scores[support] = read_score.component_m1(p, t, pairs, zero, 0, None, claim)
        reference = np.array([B.forward_reference(p, comp, c, q, -1, 1)[0] for c, q in pairs])
        counts = np.array([B.forward_reference(p, comp, c, q, -1, 1)[1] for c, q in pairs])
        m0 = np.array([B.forward_reference(p, comp, c, -1, -1, 0) for c, _ in pairs])
        # the per-marker scale cancels in M1 - M0 of the same child; 1e-8 nats is far above rounding
        np.testing.assert_allclose(scores[support] - zero[pairs[:, 0]], reference - m0[:, 0], rtol=0, atol=1e-8)
        assert np.all(counts == m0[:, 1])
    # candidate 0 has gaps (k > 0 at support 3), so its rows move; candidate 1 is informative in every bin (k = 0)
    assert abs(scores[3][0] - scores[0][0]) > 1e-6
    np.testing.assert_allclose(scores[3][2], scores[0][2], rtol=0, atol=1e-10)
