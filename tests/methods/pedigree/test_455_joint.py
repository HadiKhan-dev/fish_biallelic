"""The calibrated disjunction can add evidence for a second parent without adding a named edge."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.pedigree.budget import parameters, scan, second_set
from tests.support.pedigree import identical_evidence

pytestmark = pytest.mark.method_unit("pd18")


def test_joint_score_conditions_on_anchor_without_changing_the_graph():
    # Two candidates carry the complementary allele. Their individual identities are unresolved.
    genotypes = np.array([[0, 1], [6, 7], [0, 6], [1, 7], [0, 2], [2, 3], [2, 4], [8, 9]], dtype=np.int16)
    n, bins = len(genotypes), 96
    raw = np.repeat(genotypes[:, None], bins, axis=1)
    ends = np.array([48, bins], dtype=np.int64)
    pairs, dyads = scan.scan(identical_evidence(raw), raw, ends)[:2]
    kind = np.array([1, 1, 0, 0, 3, -1, -1, -1], dtype=np.int32)
    edges = np.full((n, 2), -1, dtype=np.int32)
    edges[2:4] = [0, 1]
    edges[4, 0] = 0
    original = edges.copy()
    links = np.zeros((n, n))
    links[2:4, :2] = 1.0
    links[4, 0] = 1.0
    probs = (kind == parameters.KIND_PAIR).astype(float)
    x = np.zeros((n, parameters.X_WIDTH))
    scores = np.zeros((n, 4))
    risks = np.ones_like(scores)
    depth = np.zeros(n)
    # Give a transparent two-leaf model log odds of 4 through 9 across one ancestry interval.
    col = second_set.JOINT_NAMES.index("anchor_depth")
    model = np.array([[[col, 0.0, 1.0, 2.0, 1.0], [-1, 4.0, 0.0, 0.0, 0.0], [-1, 9.0, 0.0, 0.0, 0.0]]])
    grid = np.linspace(-18, 6, 2401)
    knots = np.column_stack((grid, np.minimum(1.0, 0.0005 * np.exp2(-grid))))

    def predict(position, named_risk, forests=model[None]):
        depth[0] = position
        risks[4, parameters.KIND_PARTIAL] = named_risk
        members, joint = second_set.release(
            x, pairs, dyads, bins, raw, ends, identical_evidence(raw), kind, edges, knots, scores, risks,
            0.0, forests, (0.0, 0.0, 0.0, depth), (links, probs),
        )
        assert_array_equal(edges, original)
        assert not np.any(members[kind != parameters.KIND_PARTIAL])
        return np.flatnonzero(members[4]), joint[4]

    assert not len(predict(0.0, 0.0001)[0])
    mid, risk = predict(0.5, 0.0001)
    assert_array_equal(mid, [5, 6])
    # At the midpoint both leaves get half the mass. Tolerance allows interpolation roundoff.
    assert_allclose(risk, 0.0005 / (0.001 * math.exp(6.5)), rtol=1e-8, atol=1e-10)
    high, risk = predict(1.0, 0.0008)
    assert_array_equal(high, [5, 6])
    assert_allclose(risk, 0.0008, rtol=1e-8, atol=1e-10)
    # With a weak and a strong forest, averaging odds or logits would give a different release.
    replicas = np.repeat(model[None], 2, axis=0)
    replicas[:, 0, 1:, 1] = np.array([4.0, 16.0])[:, None]
    issued, risk = predict(0.5, 0.0001, replicas)
    p = np.mean(1.0 / (1.0 + np.exp(-np.array([4.0, 16.0]))))
    assert not len(issued)
    assert_allclose(risk, 0.0005 * (1.0 - p) / (0.001 * p), rtol=1e-8, atol=1e-10)
    # No positive set proposal is possible if the surrounding graph supplies zero pair mass.
    probs.fill(0.0)
    assert not len(predict(1.0, 0.0001)[0])
