"""Independent tests for sequence versus ordinary count evidence."""
from scipy.special import logit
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
    counts = [6, 6] + list(np.broadcast_to(carriers, len(extra)))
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
        panel = chromosome._Selected(markers, logit(markers.astype(float)), logit(np.ones_like(markers, float)),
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
    other = path_search.fit(grid, expected)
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
    winner = path_profile.compare(g, b, d, gaps, endpoints, history, [renamed, middle])
    target = middle if expected == 3 else high
    assert path_search._signature(winner.paths) == path_search._signature(target.paths)
    assert [e["count"] for e in history] == [3, 4]
    assert history[0]["count_margin"] > 1.
    assert history[1]["accepted"] == (expected == 4)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("private", [0, 1, 2])
def test_frequent_shared_word_cannot_hide_a_distinct_private_founder(reverse, private):
    # Two founders 00 and 11 produce a frequent shared 01. The word
    # 21 has its own left allele. All arrangements are fitted to the
    # same observations. Nothing about their order gives them support.
    g, b, d, gaps, four, two = _pair(((0, 1), (2, 1)), [8, private], reverse=reverse)
    words = four.paths[:, ::-1] if reverse else four.paths
    shared = path_search.fit(g, words[:, [0, 1, 2]])
    other = path_search.fit(g, words[:, [0, 1, 3]])
    assert path_search._roster_score(g, shared) > path_search._roster_score(g, other) + 1.
    assert path_search._separation(g, b, d, gaps, shared, two)[0] < -1.
    if private:
        assert path_search._separation(g, b, d, gaps, other, two)[0] > 1.
    for rivals in ([shared, other], [other, shared, shared]):
        selected = path_profile.compare(g, b, d, gaps, [two, four], [], rivals)
        expected = other if private else two
        assert path_search._signature(selected.paths) == path_search._signature(expected.paths)

    # The private test must also survive when these same words reach
    # the outermost count directly through separate linkage proposals.
    for group in ([two, shared, other], [other, shared, two, shared]):
        selected = path_profile.compare(g, b, d, gaps, group, [], [])
        assert path_search._signature(selected.paths) == path_search._signature(expected.paths)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("repeat", [False, True])
@pytest.mark.parametrize("settled", [False, True])
def test_rejected_recombinant_never_masks_a_private_founder_at_release(reverse, repeat, settled):
    from haploom import path_identity, path_transmission

    g, blocks, data, gaps, four, two = _pair(((0, 1), (2, 1)), [4, 1], reverse=reverse)
    columns = four.paths[:, ::-1] if reverse else four.paths
    shared = path_search.fit(g, columns[:, [0, 1, 2]])
    distinct = path_search.fit(g, columns[:, [0, 1, 3]])
    # The common recombinant has a better raw fit, but a private
    # allele on the other proposal establishes the third owner.
    assert shared.score - distinct.score > 1.
    assert path_search._separation(g, blocks, data, gaps, shared, two)[0] < -1.
    history = []
    rivals = [shared] if repeat else []
    if settled:
        rivals.append(shared)
    nominees = [distinct] if settled else [two, shared, distinct]
    chosen = path_profile.compare(g, blocks, data, gaps, nominees, history, rivals)
    owner = path_search._ownership(g, blocks, data, gaps, chosen, history, rivals)
    fitted = path_transmission.resolve(g, blocks, data, gaps, owner, history, rivals)
    assert path_search._signature(fitted.paths) == path_search._signature(distinct.paths)
    assert any(e["operation"] == "owner suggestions" for e in history)
    axis = np.concatenate([b.indices for b in blocks])

    def project(panel):
        return chromosome._content(blocks, g, panel.paths)[0], np.zeros(len(axis), bool)

    link = path_identity.identity(g, fitted, rivals, axis, released=project(fitted), project=project)
    assert not link.conflict.any()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("private", [0, 2])
def test_late_comparison_profiles_the_same_origin_options(reverse, private):
    # A recurrent 01 is available as a transmission at either count.
    # The larger count must explain a distinct private allele on 21.
    g, b, d, gaps, four, two = _pair(((0, 1), (2, 1)), [8, private], reverse=reverse)
    words = four.paths[:, ::-1] if reverse else four.paths
    inherited = path_search.fit(g, words[:, [0, 1, 2]])
    three = path_search.fit(g, words[:, [0, 1, 3]])
    offers = [inherited, four, three]
    prices = []
    for p in (three, two):
        fixed = path_search._ownership(g, b, d, gaps, p, [], list(offers))
        prices.append(fixed.score + path_search._shared_labels(g, p.paths)[0])
    history = []
    winner = path_search._ownership(g, b, d, gaps, three, history, list(offers), lower=two)
    event, = [q for q in history if q["operation"] == "origin comparison"]
    _close(event["profiles"], prices)
    _close(event["gain"], prices[1] - prices[0])
    assert abs(event["gain"]) > 1.
    assert len(winner.frequency) == (3 if private else 2)


def _paired_phases(linked, other, gap, *, mask=False, witness=False):
    # Two common homozygotes and four carriers in which the other
    # two words always occur together. Both phases give the same AD.
    words = np.asarray(linked, dtype=int)
    k = words.max()+1
    markers = np.repeat(np.eye(k, dtype=np.int8), 3, axis=1)
    width = markers.shape[1]
    pairs = np.array([(0, 0)]*6 + [(1, 1)]*6 + [(2, 3)]*4 + [(2, 2), (3, 3)]*witness)

    def dosage(phase):
        return markers[phase[pairs]].sum(1).reshape(len(pairs), -1)

    d = dosage(words)
    np.testing.assert_array_equal(d[:16], dosage(np.asarray(other))[:16])
    depth = np.full_like(d, 12, dtype=np.int64)
    if mask:
        depth[12:, np.tile((markers[2]+markers[3]) > 0, 2)] = 0
    alt = (depth*d//2)[..., None]
    p = np.array([.01, .5, .99])
    gl = alt*np.log(p)+(depth[..., None]-alt)*np.log1p(-p)
    gl -= gl.max(axis=2, keepdims=True)
    axis = np.repeat([0., gap], width)
    gaps = np.diff(axis)
    data = path_data.prepare_data(gl, np.broadcast_to([.25, .5, .25], gl.shape), depth > 0,
                                  np.arange(2*width)+1, depth=depth, gaps=gaps, outlier=.001)
    labels = np.broadcast_to(np.arange(k)[:, None], markers.shape)
    panel = chromosome._Selected(markers, logit(markers.astype(float)), logit(np.ones_like(markers, float)),
                                 labels, np.zeros(width))
    blocks = [LocalResult(i, i+width, i+np.arange(width), None, panel) for i in (0, width)]
    grid = path_search.prepare(data, blocks, axis, .005, map)
    fits = [path_search.fit(grid, np.asarray(w).T.copy()) for w in (words[:2], words, other)]
    return (grid, blocks, data, gaps), fits


@pytest.mark.parametrize("case", ["paired", "masked", "witness"])
def test_tied_phases_preserve_only_supported_words_and_links(case):
    from haploom import path_identity, path_transmission

    common = [(0, 0), (1, 1)]
    args, (low, a, b) = _paired_phases(common+[(2, 2), (3, 3)], common+[(2, 3), (3, 2)], .005,
                                       mask=case == "masked", witness=case == "witness")
    grid = args[0]
    support = path_search._private_support(*args, a)
    assert support["opposed_rows"] == ([2, 3] if case == "masked" else [])
    assert path_search.diagnostics(a, [support])["count_ambiguous"] == (case == "masked")
    for offered in ([a], [a, b], [b, a, b]):
        history, rivals = [], []
        selected = path_profile.compare(*args, [low, *offered], history, rivals)
        owner = path_search._ownership(*args, selected, history, rivals)
        final = path_transmission.resolve(*args, owner, history, rivals)
        assert len(final.frequency) == (2 if case == "masked" else 4)
        if case == "witness":
            assert path_search._signature(final.paths) == path_search._signature(a.paths)
        link = path_identity.identity(grid, final, rivals, np.arange(24))
        flags = sorted((final.paths[0, row], site) for row, site in link.flags)
        assert flags == ([(2, 12), (3, 12)] if case == "paired" else [])


@pytest.mark.parametrize("gap,tied", [(1.e-10, True), (.005, False)])
def test_only_best_phases_of_one_membership_can_establish_private_sequence(gap, tied):
    common = [(0, 0), (1, 1)]
    args, (low, a, b) = _paired_phases(common+[(2, 2), (0, 1)], common+[(2, 1), (0, 2)], gap)
    # A has a shared recombinant. Only B has two private words.
    # The small positive interval makes their whole scores indistinguishable.
    # At ordinary distance A wins, so its unsupported word cannot be
    # replaced by a lower-scoring phasing of the same local copies.
    delta = path_search._roster_score(args[0], a)-path_search._roster_score(args[0], b)
    assert abs(delta) < 1.e-8 if tied else delta > .01
    assert path_search._separation(*args, a, low)[0] < -1.
    assert path_search._separation(*args, b, low)[0] > 1.
    expected = b if tied else low
    for offers in ([a, b], [b, a, b]):
        winner = path_profile.compare(*args, [low, *offers], [], [])
        assert path_search._signature(winner.paths) == path_search._signature(expected.paths)
