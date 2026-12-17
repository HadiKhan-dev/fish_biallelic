"""Merged-family sums on the batched two-source agglomeration path."""

import numpy as np
import pytest

from haplotype_reconstruction.science.relatedness import ancestry, parameters, partition, search

pytestmark = pytest.mark.method_unit("rl21")


def _family_problem(*, batch):
    n, sites = 14, 24
    # A set of concordant homozygotes provides many positive latent merge offers.
    gl = np.broadcast_to([1., 0.001, 0.001], (n, sites, 3)).copy()
    states = np.broadcast_to([1., 0., 0.], (n, sites, 3)).copy()
    observed = np.ones((n, sites), bool)
    params = parameters.FamilyParameters(source_populations=2, pair_batch=batch)
    child = ancestry.LazyAncestryChild(gl, states, observed, params.source_state_error, params.term_floor)
    shares = np.array(params.source_shares)
    mix = ancestry.class_shares(shares, ancestry.class_types(shares))
    freq = np.repeat([[0.35], [0.65]], sites, axis=1)
    prior = np.einsum("ks,smg->kmg", mix, ancestry.configuration_laws(freq))
    log_prior = np.log(np.maximum(prior, params.term_floor))
    return partition._Partition(
        child, np.log(ancestry.state_laws(freq)[1]), np.repeat(log_prior[:1], n, axis=0),
        params, class_prior=log_prior,
    )


def test_merged_family_read_once_across_pair_and_site_batches(monkeypatch):
    monkeypatch.setattr(parameters, "ANCESTRY_CHUNK_BYTES", 8192)
    part = _family_problem(batch=2)
    part.new_family([0])
    f = part.new_family([1, 2, 3, 4, 5, 6])
    for i in range(7, part.N):
        part.new_family([i])
    others = part.live()[part.live() != f]
    low, high = np.minimum(f, others), np.maximum(f, others)
    visits = np.zeros(part.N, dtype=np.int64)
    original = part.C.fill_family_sums

    def counted(offsets, members, lo, hi, out):
        np.add.at(visits, members, hi - lo)
        return original(offsets, members, lo, hi, out)

    monkeypatch.setattr(part.C, "fill_family_sums", counted)
    baseline = part.class_pair_entries(low, high)
    assert np.any(np.isfinite(baseline))
    assert np.all(visits[part.members[f]] >= len(others) // 2 * part.M)
    visits.fill(0)
    got = part.class_pair_entries(low, high, merged=f)
    np.testing.assert_array_equal(visits[part.members[f]], np.full(len(part.members[f]), part.M))
    assert visits.sum() <= 2 * part.N * part.M
    # Multisite reductions can differ by rounding. Every retained offer must agree.
    np.testing.assert_array_equal(np.isfinite(got), np.isfinite(baseline))
    np.testing.assert_allclose(got, baseline, rtol=1e-9, atol=1e-9)


def test_class_agglomeration_same_families_when_merged_row_spans_many_batches():
    small, whole = _family_problem(batch=2), _family_problem(batch=128)
    for part in (small, whole):
        search._agglomerate_classes(part)
    assert len(whole.live()) < whole.N
    np.testing.assert_array_equal(small.of, whole.of)
    np.testing.assert_array_equal(small.slots, whole.slots)
    # Tolerance covers reduction order across batch boundaries.
    np.testing.assert_allclose(small.ll, whole.ll, rtol=1e-9, atol=1e-9)
