"""PD07 (accretion): the junction-density order probability (a weighted contrast over material units with common
callability, missingness variance, the weighted sum in a normal approximation, neutral below the minimum weight;
LOBO removes the unit's four moment contributions; it orders the graph and reports, and decides no row)."""

import math

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.science.pedigree import orientation, selection
from haplotype_reconstruction.science.pedigree.numerical_parameters import (
    ORDER_MINIMUM_UNIT_WEIGHT,
    ORDER_VARIANCE_OFFSET,
)

pytestmark = pytest.mark.method_unit("pd07")


def reference(junctions, callable_bins, total_bins, weights):
    """The documented contrast for every pair (child, parent < child), written with vectorised NumPy."""
    h, n = junctions.shape
    out = np.full((n, n), 0.5)
    fraction = np.minimum(1.0, callable_bins / (2.0 * total_bins[:, None]))
    for c in range(n):
        for p in range(c):
            fc, fp = fraction[:, c], fraction[:, p]
            common = np.maximum(0.0, fc + fp - 1.0)
            use = (weights > 0) & (total_bins > 0) & (common > 0)
            w = (weights * common)[use]
            dc, dp = junctions[use, c] / fc[use], junctions[use, p] / fp[use]
            delta = dc - dp
            count = w.sum()
            if count <= ORDER_MINIMUM_UNIT_WEIGHT:
                continue
            mean_sum = np.sum(w * delta)
            variance = max(0.0, np.sum(w * delta**2) - mean_sum**2 / count) * count / (count - 1.0)
            variance += np.sum(w * ((1 - fc[use]) * dc / fc[use] + (1 - fp[use]) * dp / fp[use]))
            variance += ORDER_VARIANCE_OFFSET
            out[c, p] = 0.5 * (1 + math.erf(mean_sum / math.sqrt(2 * variance)))  # the weighted SUM, not the mean
            out[p, c] = 1 - out[c, p]
    return out


def _data(rng, h=9, n=5):
    junctions = rng.poisson(3.0, size=(h, n)).astype(float)
    total = np.full(h, 100.0)
    callable_bins = rng.uniform(110.0, 200.0, size=(h, n))
    return junctions, callable_bins, total


def _fit(junctions, callable_bins, total, weights):
    failure = np.full(len(total), 0.1)
    dyads = np.array([(c, p) for c in range(junctions.shape[1]) for p in range(junctions.shape[1]) if c != p])
    ev = orientation.junction_evidence(junctions, callable_bins, total, failure, dyads, np.zeros((len(total), len(dyads))))
    return ev, orientation.fit(ev, weights)


@pytest.mark.parametrize("seed", range(4))
def test_order_probability_matches_the_documented_contrast(seed):
    rng = np.random.default_rng(700 + seed)
    junctions, callable_bins, total = _data(rng)
    weights = rng.multinomial(len(total), np.ones(len(total)) / len(total)).astype(float)
    _, fitted = _fit(junctions, callable_bins, total, weights)
    # an erf of sums of ~10 order-one terms: 1e-12
    np.testing.assert_allclose(fitted.order_probability, reference(junctions, callable_bins, total, weights), rtol=0,
                               atol=1e-10)
    np.testing.assert_allclose(fitted.order_probability + fitted.order_probability.T, 1.0, rtol=0, atol=1e-10)


def test_insufficient_common_weight_is_neutral():
    """Two fully callable units give a common weight of 2, not more than the minimum of 2: every pair stays 1/2."""
    rng = np.random.default_rng(71)
    junctions = rng.poisson(5.0, size=(2, 4)).astype(float)
    _, fitted = _fit(junctions, np.full((2, 4), 200.0), np.full(2, 100.0), np.ones(2))
    assert np.all(fitted.order_probability == 0.5)
    # no common callability (each sample callable on under half of the haplotype bins) is neutral as well
    _, fitted = _fit(np.ones((6, 4)), np.full((6, 4), 90.0), np.full(6, 100.0), np.ones(6))
    assert np.all(fitted.order_probability == 0.5)


def test_more_junctions_in_the_child_point_parent_first():
    """A child carries its parents' junctions plus its own meioses': a consistently higher junction density gives the
    pair's earlier-born sample (lower density) as the likelier parent."""
    h = 12
    junctions = np.zeros((h, 3))
    junctions[:, 0] = 1.0
    junctions[:, 1] = 4.0
    _, fitted = _fit(junctions, np.full((h, 3), 200.0), np.full(h, 100.0), np.ones(h))
    assert fitted.order_probability[1, 0] > 0.99  # [child, parent]: 0 before 1


@pytest.mark.parametrize("omitted", [0, 4, 8])
def test_leave_one_unit_out_removes_the_unit_moments(family_parameters, omitted):
    rng = np.random.default_rng(72)
    scores = builders.pedigree_scores(parameters=family_parameters)
    h, n = scores.junctions.shape
    scores = builders.with_unit_values(scores, junctions=rng.poisson(3.0, size=(h, n)),
                                       callable_bins=rng.uniform(110.0, 200.0, size=(h, n)))
    inputs = builders.fit_inputs(scores, family_parameters)
    weights = np.ones(h)
    weights[omitted] = 0.0
    short = orientation.fit_omitting(inputs.junctions, inputs.omission_totals, omitted)
    # four moment totals minus one unit against a direct refit: 1e-12
    np.testing.assert_allclose(short.order_probability, orientation.fit(inputs.junctions, weights).order_probability,
                               rtol=0, atol=1e-10)


def test_order_probability_decides_no_row(family_decision, family_parameters):
    """The local and joint choices of a fit do not move when the junction counts (hence the order probabilities and
    role probabilities) change; the role probability is the product of the row's order probabilities."""
    inputs = family_decision.inputs
    from dataclasses import replace

    h, n = inputs.junctions.junctions.shape
    flipped = np.tile(np.arange(n, 0, -1, dtype=float) * 3, (h, 1))
    other = replace(inputs, junctions=replace(inputs.junctions, junctions=flipped))
    weights = np.ones(h)
    a, oa, _ = selection.fit(weights, inputs, family_parameters)
    b, ob, _ = selection.fit(weights, other, family_parameters)
    assert not np.allclose(oa.order_probability, ob.order_probability)
    np.testing.assert_array_equal(a.local_row, b.local_row)
    np.testing.assert_array_equal(a.graph_row, b.graph_row)
    rows = inputs.alternatives.rows
    for child, row in enumerate(b.graph_row.tolist()):
        if row < 0:
            continue
        parents = [p for p in rows[row, 1:] if p >= 0]
        expected = float(np.prod(ob.order_probability[child, parents])) if parents else 1.0
        np.testing.assert_allclose(b.role_probability[child], expected, rtol=1e-9)
