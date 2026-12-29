"""Independent tests for sequence versus ordinary count evidence."""
from math import log

import numpy as np
import pytest

from haploom import chromosome, path_data, path_profile, path_search, path_shadow
from haploom.local import LocalResult


def _pair(extra, carriers, *, gap=.002, reverse=False):
    # The two represented owners are 00 and 11. An emitted 01 is their
    # recombinant, whereas 21 needs an extra left-block allele.
    paths = np.column_stack((np.zeros(2, int), np.ones(2, int), *extra))
    markers = np.repeat(np.eye(3, dtype=np.int8), 3, axis=1)
    h = np.hstack([markers[row] for row in paths])
    counts = [6, 6] + [carriers]*len(extra)
    dosage = 2*np.repeat(h, counts, axis=0)
    if reverse:
        paths = paths[::-1, ::-1].copy()
        dosage = dosage[:, ::-1]
        markers = markers[:, ::-1]
    likelihood = np.where(dosage[:, :, None] == np.arange(3), 0., -6.)
    seen = np.ones_like(dosage, bool)
    gaps = np.zeros(17)
    gaps[8] = gap
    data = path_data.prepare_data(likelihood, np.broadcast_to([.25, .5, .25], likelihood.shape),
                                  seen, 1+np.arange(18), depth=8*seen, gaps=gaps, outlier=.001)
    blocks = []
    for i in (0, 9):
        labels = np.broadcast_to(np.arange(3)[:, None], markers.shape)
        panel = chromosome._Selected(markers, markers.astype(float), np.ones_like(markers, float),
                                     labels, np.zeros(9))
        blocks.append(LocalResult(i, i+9, i+np.arange(9), None, panel))
    grid = path_search.prepare(data, blocks, np.r_[0., gaps.cumsum()], .005, map)
    low = paths[:, -2:] if reverse else paths[:, :2]
    return grid, blocks, data, gaps, path_search.fit(grid, paths), path_search.fit(grid, low.copy())


def _shadow(*inputs):
    return path_shadow.compare(*inputs, path_profile._owners(*inputs))


def _close(actual, expected):
    # Regrouped likelihoods and variational updates can differ by roundoff.
    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-8)


@pytest.mark.parametrize("carriers", [4, 16])
def test_transmitted_reciprocals_do_not_pay_for_two_independent_founders(carriers):
    inputs = _pair(((0, 1), (1, 0)), carriers)
    evidence = _shadow(*inputs)
    assert evidence.total > 1. and evidence.sequence < -1.
    assert evidence.ambiguous and evidence.conflict
    assert evidence.reused_slots == 2 and evidence.changed_slots == evidence.changed_sites == 0
    # Each extra independent path would choose two symbols among three.
    code = 4*log(3.) - log(3*4) + log(4*5/(2*3))
    _close(evidence.code, code)
    _close(evidence.margin, -code)
    _close(evidence.sequence_delta, 0.)
    _close(evidence.total_delta, inputs[-2].log_likelihood - inputs[-1].log_likelihood)


def test_new_private_sequence_compares_to_the_actual_lower_donors():
    inputs = _pair(((2, 1),), 2)
    grid, _, _, _, high, _ = inputs
    evidence = _shadow(*inputs)
    assert evidence.total > 1. and evidence.sequence > 1. and not evidence.conflict
    assert evidence.changed_sites == 9 and evidence.changed_slots == 1 and not evidence.reused_slots
    # The nearest donor can keep 11 throughout. Recompute that actual
    # spelling with the original grid instead of a projected transfer.
    expected = high.paths.copy()
    expected[0, -1] = 1
    other = path_search.fit(grid, expected, high.frequency)
    _close(evidence.sequence_delta, high.log_likelihood - other.log_likelihood)
    _close(evidence.sequence + evidence.code, high.score - other.score)
    reflected = _shadow(*_pair(((2, 1),), 2, reverse=True))
    _close(reflected.margin, evidence.margin)
    _close(reflected.sequence_delta, evidence.sequence_delta)
    _close(reflected.total_delta, evidence.total_delta)


def test_one_unbroken_plateau_cannot_hide_a_required_switch():
    result = _shadow(*_pair(((0, 1),), 6, gap=0.))
    assert result.changed_slots == 1 and result.changed_sites == 9
    assert result.sequence > 1. and result.margin > 1.


def test_single_carrier_omission_can_change_count_support():
    result = _shadow(*_pair(((2, 1),), 1))
    assert result.margin > 1.
    lo, hi = result.omission_range
    assert lo < 0 < hi and result.ambiguous
    independent = [min(result.total - a, result.sequence - b)
                   for a, b in zip(result.total_delta, result.sequence_delta, strict=True)]
    _close([lo, hi], [min([result.margin, *independent]), max([result.margin, *independent])])


@pytest.mark.parametrize("extra, expected", [((0, 1), 3), ((0, 2), 4)])
@pytest.mark.parametrize("reverse", [False, True])
def test_intermediate_private_founder_survives_an_unsupported_addition(extra, expected, reverse):
    # The first additional path has private left sequence. The next
    # either copies the two original donors or has a private right end.
    g, b, d, gaps, high, low = _pair(((2, 1), extra), 6)
    middle = path_search.fit(g, high.paths[:, :3].copy())
    renamed = path_search.fit(g, middle.paths[:, ::-1].copy())
    endpoints = (high, low) if reverse else (low, high)
    history = []
    winner, _ = path_profile.compare(g, b, d, gaps, *endpoints, history, [renamed, middle])
    target = middle if expected == 3 else high
    assert path_search._signature(winner.paths) == path_search._signature(target.paths)
    assert [e["count"] for e in history] == [3, 4]
    assert history[0]["count_margin"] > 1.
    assert history[1]["accepted"] == (expected == 4)
