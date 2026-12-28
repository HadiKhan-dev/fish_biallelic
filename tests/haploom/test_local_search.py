"""Independent checks on finite alternatives and the bounded dictionary search."""

import math
from itertools import combinations, permutations, product

import numpy as np
from scipy.optimize import minimize_scalar

from haploom.dosages import cohort
from haploom.local import LocalBlock, _frontier, _pilot_selection, discover
from haploom.local_blocks import prepare_block
from haploom.local_release import release
from haploom.local_search import (
    LocalCandidate,
    PanelSearch,
    _CohortPrior,
    _Search,
    component_odds,
    prior_odds,
    search_panel,
    sequence_prior,
)


def _check(observed, expected):
    # Log mass reductions differ in order. This exceeds accumulated roundoff
    # while resolving margins far smaller than any of the fitted contrasts.
    np.testing.assert_allclose(observed, expected, rtol=1.e-9, atol=1.e-9)


def _mass(panel, context, *, base=None):
    """Explicitly draw every ordered source, target and mutation count."""
    k, length = panel.shape
    if base is None:
        base = np.exp(context.log_mass(panel)) if context is not None else np.full(k, 2. ** -length)
    mass = math.prod(base)
    if k > 1:
        switched = 0.
        for donor, target in permutations(range(k), 2):
            d = np.count_nonzero(panel[donor] != panel[target])
            switched += math.prod(np.delete(base, target)) / (length+1) / math.comb(length, d)
        mass = .5 * (mass + switched / (k*(k-1)))
    return math.log(math.factorial(k) * mass)


class _BiasedRows:
    def log_mass(self, panel):
        return np.sum(np.log(np.where(panel, .2, .8)), axis=-1)

    def flip_log_mass(self, panel):
        return self.log_mass(panel)[:, None] + (1. - 2. * panel) * math.log(.25)


def test_row_and_flip_prior_against_all_ordered_copy_events():
    rows = np.array([[0, 0, 1, 1], [0, 0, 1, 0], [1, 1, 0, 1], [0, 1, 0, 1]], np.uint8)
    for k in (1, 2, 4):
        for context in (None, _BiasedRows()):
            panel = rows[:k]
            truth = _mass(panel, context)
            _check(sequence_prior(panel, context), truth)
            _check(sequence_prior(panel[::-1], context), truth)
            odds = prior_odds(panel, context)
            for i, j in np.ndindex(panel.shape):
                changed = panel.copy()
                changed[i, j] ^= 1
                expected = (_mass(changed, context) - truth) * (1. - 2. * panel[i, j])
                _check(odds[i, j], expected)


def test_component_flip_uses_only_the_independent_outside_template():
    # A different partition at each marker. A dictionary ranking
    # preference alone cannot establish the orientation of a group.
    panel = np.array([[0, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 1], [0, 0, 0, 1]])
    groups = np.array([[2, 0, 0, 1], [2, 1, 1, 1], [1, 2, 1, 1], [1, 3, 1, 1]])
    members = groups.T[:, None] == np.arange(4)[None, :, None]
    # Nested, empty and singleton proposals share the same template law.
    members = np.concatenate((members, members[:, :2].any(axis=1, keepdims=True)), axis=1)
    for context in (None, _BiasedRows()):
        contrast = component_odds(panel, members, context)
        assert contrast.shape == (4, 5)
        for site, proposal in np.ndindex(contrast.shape):
            changed = panel.copy()
            changed[members[site, proposal], site] ^= 1
            expected = 0. if context is None else (
                context.log_mass(panel).sum() - context.log_mass(changed).sum())
            _check(contrast[site, proposal], expected)


def _blind(dose, recode):
    width = dose.shape[1]
    flips = recode & (np.arange(width) % 3 == 0)
    block = _block(np.where(flips, 2 - dose, dose)[::(-1 if recode else 1)])
    fit = discover(block.log_gl, block.background, block.observed, block.gaps,
                   np.ones(width, bool), np.ones(width), outlier=.001,
                   depth=np.full_like(dose, 14), bp=1 + np.arange(width), swapped=flips)
    return fit.blocks[0].selected, flips


def test_loss_survives_a_closer_irrelevant_donor_and_respects_a_counterwitness():
    a = np.zeros(16, np.int8)
    b = 1-a
    for length, extra in ((4, True), (10, False), (10, True)):
        r = a.copy()
        tract = slice(3, 3+length)
        r[tract] = 1
        z = r.copy()
        z[-1] ^= 1
        ordinary = [2*a, 2*b, a+b] + ([2*z] if extra else [])
        erased = (a+b).copy()
        erased[tract] = 2*b[tract]
        np.testing.assert_array_equal(erased, r+b)
        for witness in (False, True):
            observed = np.vstack((np.repeat(ordinary, 14, axis=0),
                                  np.tile(erased, (10, 1)), np.tile(a+r, (4*witness, 1))))
            fit, flips = _blind(observed, recode=extra)
            chosen = fit.search.candidates[0]
            i = np.flatnonzero(np.all((chosen.panel ^ flips) == r, axis=1)).item()
            assert np.all(chosen.loss_ambiguous[i, tract] == (not witness))
            expected = (r ^ flips)[tract] if witness else np.full(length, -1)
            np.testing.assert_array_equal(fit.calls[i, tract], expected)


def test_many_irrelevant_rows_cannot_dilute_one_viable_loss_explanation():
    a = np.zeros(24, np.int8)
    b = 1-a
    r = a.copy()
    r[2:6] = 1
    near = np.tile(r, (11, 1))
    near[np.arange(11), np.arange(11)+8] ^= 1
    panel = np.vstack((a, b, near, r))
    # Force exactly the offered panel to isolate the warning from the
    # separate problem of discovering eleven one-marker differences.
    calls = np.vstack((np.repeat(2*panel[:-1], 12, axis=0), np.tile(r+b, (10, 1))))
    search = _Search(_block(calls), .5/len(calls), len(panel), None)
    search.evaluate(panel, "supplied")
    winner = release(search.block, search.finish("fixture"), search.mass).search.candidates[0]
    index = np.all(winner.panel == r, axis=1)
    assert index.sum() == 1
    assert winner.loss_ambiguous[index, 2:6].all()
    assert not winner.loss_ambiguous[~index].any()


def test_disconnected_pairs_need_joint_addition_without_phase_invention():
    a = np.zeros(16, np.int8)
    b = a.copy()
    b[:8] = 1
    c = np.ones_like(a)
    c[:8:2] = 0
    for anchors in (0, 6):
        dose = np.repeat([a+b, 2*c, 2*a], [30, 15, anchors], axis=0)
        for recode in (False, True):
            result, flips = _blind(dose, recode)
            winner = result.search.candidates[0]
            rows = winner.panel ^ flips
            # Without AA anchors any complementary split of the first
            # eight AB sites is equivalent. C alone cannot resolve it.
            assert len(rows) == 3
            known = np.all(rows == c, axis=1)
            assert known.sum() == 1
            np.testing.assert_array_equal(rows[~known].sum(axis=0), a+b)
            np.testing.assert_array_equal(result.calls[known][0], c ^ flips)
            if anchors:
                assert set(map(tuple, rows)) == set(map(tuple, (a, b, c)))
                np.testing.assert_array_equal(result.calls, winner.panel)
            else:
                assert (result.calls[~known, :8] == -1).all()


def _block(dosage):
    gl = np.where(np.arange(3) == dosage[..., None], .998, .001)
    bg = np.broadcast_to([.25, .5, .25], gl.shape)
    return LocalBlock(np.log(gl), bg, np.ones(dosage.shape, bool), np.zeros(dosage.shape[1]-1))


def test_inspection_preserves_proposal_moments_and_leaves_loss_to_release(monkeypatch):
    from haploom.local_copy import copying

    panel = np.array([[0, 0, 1], [1, 1, 0]], np.int8)
    block = _block(np.array([[0, 0, 2], [1, 1, 1], [2, 2, 0]]*13))
    search = _Search(block, .02, 2, None)
    proposal = search.evaluate(panel, "supplied")
    moments = search.inspect(proposal)
    full = copying(block, proposal.panel, proposal.frequency, .02, details=True)
    for field in ("copies", "carrier", "log_odds", "sample_log_likelihood"):
        _check(getattr(moments, field), getattr(full, field))
    for field in ("draws", "known", "unexplained", "loss", "unknown_probability"):
        assert getattr(moments, field) is None
    # Only release needs another detailed fit after the proposal.
    def extra_inspection(*args, **kwargs):
        raise AssertionError("standalone search repeated finalist inspection")

    monkeypatch.setattr(search, "inspect", extra_inspection)
    result = search.finish("supplied")
    released = release(block, result, .02)
    assert result.candidates[0].loss_ambiguous is None
    assert released.search.candidates[0].loss_ambiguous is not None


def test_first_step_stays_with_its_model_and_matches_direct_fit():
    from haploom.local_copy import fit_frequency

    panel = np.array([[0, 0], [1, 1]], np.int8)
    for count in (3, 8):
        block = _block(np.array([[0, 0]]*3 + [[2, 2]]*count + [[1, 1]]*5))
        search = _Search(block, .005, 2, None)
        search.evaluate(panel, "seed")
        first = search.finish("fixture")
        second = search_panel(block, max_founders=2, mass=.11, discovery=(panel,))
        for result, mass in ((first, .005), (second, .11)):
            winner = result.candidates[0]
            ref = fit_frequency(block, panel, mass)
            _check(winner.frequency, ref.frequency)
            _check(winner.log_likelihood, ref.log_likelihood)
            assert winner.converged == ref.converged


def _enumerate(block, panel, absent):
    # On a plateau all samples draw one pair. Enumerate its two labels and
    # every unknown allele. Optimize the single free frequency directly.
    k, length = panel.shape
    lookup = np.exp(block.log_gl)
    # These two-site crosses have background frequencies 1/4, 1/2, 1/4
    # and an excess of REF homozygotes. Enumerate the source individual
    # and preserve half REF in expectation by thinning REF copies.
    g0, g1, g2 = np.moveaxis(lookup, -1, 0)
    ref = (g0+g1)/(g0+2*g1+g2)
    assert (ref.mean(axis=0) > .5).all()
    linked = .25 + .25*ref/ref.mean(axis=0)
    base = np.array([np.mean(np.prod(np.where(row, 1.-linked, linked), axis=1)) for row in panel])
    code = _mass(panel, None, base=base)
    evidence = np.empty((len(lookup), k+1, k+1))
    for i, j in product(range(k+1), repeat=2):
        probability = np.ones(len(lookup))
        for t in range(length):
            a = (0, 1) if i == k else (panel[i, t],)
            b = (0, 1) if j == k else (panel[j, t],)
            probability *= np.mean([lookup[:, t, x+y] for x, y in product(a, b)], axis=0)
        evidence[:, i, j] = probability

    def objective(x):
        f = np.ones(1) if k == 1 else np.array([x, 1-x])
        pi = np.r_[f*(1-absent), absent]
        ll = np.log(evidence @ pi @ pi).sum()
        return ll + .5 * np.log(k*f).sum() - math.log(k*(k+1)) + code

    if k == 1:
        return objective(1.)
    return -minimize_scalar(lambda x: -objective(x), bounds=(0., 1.), method="bounded").fun


def test_blind_optimum_against_every_panel_on_two_sites():
    dosage = np.repeat([[0, 0], [1, 1], [2, 2]], [8, 5, 3], axis=0)
    block = _block(dosage)
    rows = np.array(list(product(range(2), repeat=2)))
    scores = [_enumerate(block, rows[list(indices)], .03)
              for k in (1, 2) for indices in combinations(range(len(rows)), k)]
    search = search_panel(block, max_founders=2, mass=.03)
    # The independent 1-d solver uses a coarser frequency tolerance.
    np.testing.assert_allclose(search.candidates[0].objective, max(scores), rtol=1.e-8, atol=1.e-7)
    np.testing.assert_array_equal(search.candidates[0].panel, [[0, 0], [1, 1]])
    assert search.candidates[0].converged
    assert search.tied == 1


def test_full_fit_of_contrary_starts_despite_disjoint_evidence():
    # 240 X-only samples, 24 Y-only and three witnesses to both.
    # An independent sum of 16 ordered states at the two loci, maximizing
    # over each frequency simplex, puts the gap within 4e-9 nats at the
    # crossing. The uniform-frequency lower bounds differ by >99 nats.
    rows = np.array([[.84, .08, .08], [.05, .90, .05], [.08, .08, .84]])
    gl = np.ones((267, 2, 3))
    gl[:240, 0] = np.repeat(rows, [170, 60, 10], axis=0)
    gl[-3:, 0] = gl[-3:, 1] = rows
    first = np.array([[0, 0], [0, 1], [1, 1]])
    second = np.array([[0, 0], [1, 0], [1, 1]])
    bg = np.broadcast_to([.25, .5, .25], gl.shape)
    for delta, leader in ((-.002, second), (0., None), (.002, first)):
        p = .3792957558165322 + delta
        gl[240:-3, 1] = [1.-p, .5, p]
        block = LocalBlock(np.log(gl), bg, gl.max(axis=2) < 1, np.zeros(1))
        result = search_panel(block, max_founders=3, mass=.005, discovery=(first, second))
        assert all(c.converged for c in result.candidates)
        assert len(result.candidates) == 2
        if leader is None:
            assert result.tied == 2
        else:
            assert result.tied == 1
            np.testing.assert_array_equal(result.candidates[0].panel, leader)
        # Either candidate could also have arisen internally. Even if
        # another panel wins, both offered alternatives must survive.
        found = search_panel(block, max_founders=3, mass=.005, starts=(second, first))
        scores = {c.panel.tobytes(): c.objective for c in found.candidates}
        for c in result.candidates:
            _check(scores[c.panel.tobytes()], c.objective)


def test_equal_phase_explanations_retained_and_duplicate_collapsed():
    block = _block(np.ones((18, 4), dtype=int))
    a = np.array([[0, 0, 0, 0], [1, 1, 1, 1]])
    b = np.array([[0, 1, 0, 1], [1, 0, 1, 0]])
    result = search_panel(block, max_founders=2, mass=.01, starts=(a, b, a[[1, 0, 1]]))
    assert result.tied == 2
    assert {tuple(map(tuple, c.panel)) for c in result.candidates[:2]} == {
        tuple(map(tuple, a)), tuple(map(tuple, b))}
    _check(result.candidates[1].objective, result.by_count[2])
    assert any("tied" in cause for cause, _ in result.omitted)


def test_disputed_carrier_loss_and_a_heterozygous_witness():
    first = np.zeros(16, dtype=int)
    second = np.ones(16, dtype=int)
    rare = first.copy()
    rare[6:10] = 1
    panel = np.stack((first, second, rare))
    pairs = np.array([[0, 0], [1, 1], [0, 1], [2, 1]])
    sample = np.repeat(panel[pairs].sum(axis=1), [10, 10, 8, 8], axis=0)
    for witness in (False, True):
        evidence = np.vstack((sample, rare+first)) if witness else sample
        block = _block(evidence)
        fit = search_panel(block, max_founders=3, mass=.01, starts=(panel,))
        best = release(block, fit, .01).search.candidates[0]
        assert len(best.panel) == 3
        index = np.flatnonzero(np.all(best.panel == rare, axis=1)).item()
        assert bool(np.all(best.loss_ambiguous[index, 6:10])) is (not witness)

    # Withhold one contrasting observation column from every sample.
    # It cannot produce a local loss warning of its own.
    unavailable = _block(sample)
    unavailable.observed[:, 8] = False
    fit = search_panel(unavailable, max_founders=3, mass=.01, starts=(panel,))
    assert not release(unavailable, fit, .01).search.candidates[0].loss_ambiguous[:, 8].any()


def test_private_allele_proposed_on_both_possible_homologues():
    # Carriers have one private ALT on an otherwise familiar 0+1 pair.
    # The local dosage data admit both phases. Which row it is attached
    # to should not be decided by naming the first subtraction partner.
    a = np.zeros(12, dtype=int)
    b = np.ones(12, dtype=int)
    b[5] = 0
    carrier = a + b
    carrier[5] = 1
    block = _block(np.repeat([2*a, 2*b, a+b, carrier], [9, 9, 10, 8], axis=0))
    fit = search_panel(block, max_founders=3, mass=.01)
    leading = [set(map(tuple, x.panel)) for x in fit.candidates[:fit.tied]]
    for original in (a, b):
        private = original.copy()
        private[5] = 1
        assert {tuple(a), tuple(b), tuple(private)} in leading


def test_blind_panel_from_shared_copies_without_a_homozygous_anchor():
    # All observed individuals inherited two different rows. The data
    # reveal four distinct pairs, without revealing their row labels.
    # Exclude the two all-heterozygous columns from comparisons because
    # complementing those columns preserves every observed dosage.
    panel = np.array(list(product(range(2), repeat=4))[1:-1], np.int8).T
    pairs = np.array([[0, 2], [0, 3], [1, 2], [1, 3]])
    dosage = np.repeat(panel[pairs].sum(axis=1), [11, 12, 13, 14], axis=0)
    informative = np.any(dosage != 1, axis=0)
    block, axis = prepare_block(_block(dosage))
    result = search_panel(block, max_founders=6, mass=.01)
    recovered = axis.alleles(result.candidates[0].panel)
    assert len(recovered) == 4
    assert set(map(tuple, recovered[:, informative])) == set(map(tuple, panel[:, informative]))
    possible = (recovered[:, None] + recovered).reshape(-1, panel.shape[1])
    assert set(map(tuple, dosage)) <= set(map(tuple, possible))


def test_repeated_mosaic_can_earn_an_effective_row_but_one_switch_does_not():
    rows = np.array([[0] * 32, [1] * 32], dtype=np.int8)
    changed = np.r_[rows[0, :16], rows[1, 16:]]
    ordinary = np.repeat(2*rows, 12, axis=0)
    for count, expected in ((1, rows), (14, np.vstack((rows, changed)))):
        carriers = changed + rows[np.arange(count) % 2]
        block = _block(np.vstack((ordinary, carriers)))
        block.gaps[15] = .001
        result = search_panel(block, max_founders=3, mass=.01, starts=(rows,))
        winner = result.candidates[0].panel
        assert set(map(tuple, winner)) == set(map(tuple, expected))


def test_reciprocal_dosage_exchange_keeps_the_compatible_edits():
    # The closest two rows disagree at the first six sites. On a
    # conflicting site the partner already has the desired allele.
    for overlap, reverse in product((0, 1, 2), (False, True)):
        a = np.zeros(36, np.int8)
        b, c = a.copy(), a.copy()
        b[:6] = 1
        c[:overlap] = c[12:30] = 1
        target = c.copy()
        target[:6] = 1
        if reverse:
            a, b, c, target = (1 - x[::-1] for x in (a, b, c, target))
        obs = np.repeat([2*a, 2*c, 2*target, a+target, a+c, c+target], 10, axis=0)
        gl = np.log(np.where(obs[..., None] == np.arange(3), .998, .001))
        block = LocalBlock(gl, np.broadcast_to([.25, .5, .25], gl.shape),
                           np.ones_like(obs, bool), np.zeros(35))
        search = _Search(block, .01, 12, None)
        search.evaluate(np.array([a, b, c]), "seed")
        search.exchanges()
        winner = search.finish("exchange").candidates[0]
        assert set(map(tuple, winner.panel)) == set(map(tuple, [a, c, target]))


def test_complementary_mosaics_can_exchange_tracts_and_merge():
    zero = np.zeros(16, np.int8)
    one = 1 - zero
    mosaic = np.r_[zero[:8], one[8:]]
    initial = np.stack((zero, mosaic, 1-mosaic))
    block = _block(np.repeat([zero, one, 2*one], 8, axis=0))
    block.gaps[7] = .03
    # Force the reciprocal-tracks incumbent without assuming that any
    # particular search trajectory must get trapped there.
    search = _Search(block, .01, 4, None)
    old = search.evaluate(initial, "supplied")
    search.exchanges()
    best = search.finish("fixture").candidates[0]
    assert best.objective > old.objective
    np.testing.assert_array_equal(best.panel, [zero, one])
    full = search_panel(block, max_founders=4, mass=.01, starts=(initial,))
    _check(full.candidates[0].objective, best.objective)


def test_one_private_site_can_require_splitting_an_existing_row():
    first = np.zeros(16, np.int8)
    second = 1 - first
    second[5] = 0
    carrier = second.copy()
    carrier[5] = 1
    dosage = np.repeat([2*first, 2*second, first+second, carrier], [11, 11, 8, 7], axis=0)
    block = _block(dosage)
    search = _Search(block, .01, 4, None)
    old = search.evaluate(np.stack((first, second)), "supplied")
    search.exchanges()
    result = search.finish("fixture")
    assert result.candidates[0].objective > old.objective
    assert len(result.candidates[0].panel) == 3
    assert result.tied == 2
    for c in result.candidates[:result.tied]:
        assert np.any((c.panel[:, None] + c.panel == carrier).all(axis=2))


def test_joint_allele_repair_and_missing_cells_in_original_axes():
    panel = np.array([[0, 1, 1, 0, 0, 0], [1, 0, 0, 1, 1, 0]])
    pairs = np.array([[0, 0], [1, 1], [0, 1]])
    dosage = np.repeat(panel[pairs].sum(axis=1), [9, 7, 6], axis=0)
    block = _block(dosage)
    block.observed[1::4, 3] = False
    damaged = panel.copy()
    damaged[1, [1, 4]] ^= 1
    orientations = (np.zeros(6, bool), np.array([False, True, True, False, False, True]))
    for reflected, flip in enumerate(orientations):
        order = slice(None, None, -1 if reflected else 1)
        gl = np.where(flip[None, :, None], block.log_gl[..., ::-1], block.log_gl)
        data = LocalBlock(gl[order, order], block.background, block.observed[order, order], block.gaps)
        projected, presentation = prepare_block(data)
        initial = (damaged ^ flip)[:, order][:, presentation.site_index] ^ presentation.flipped
        fit = search_panel(projected, max_founders=4, mass=.01, starts=(initial,))
        actual = presentation.alleles(fit.candidates[0].panel)[:, order] ^ flip
        assert set(map(tuple, actual)) == set(map(tuple, panel))
        assert fit.evaluations == len(fit.candidates)
        assert fit.stop


def test_cohort_prior_is_invariant_under_recoding_and_matches_uniform_when_balanced():
    rng = np.random.default_rng(7)
    n, length = 12, 10
    p_true = np.linspace(0.05, 0.92, length)
    # Recipient-excluded background varying slightly across samples.
    p_samp = np.clip(p_true[None, :] + rng.uniform(-0.02, 0.02, (n, length)), 0.01, 0.99)
    bg = np.stack(((1.0 - p_samp) ** 2, 2.0 * p_samp * (1.0 - p_samp), p_samp**2), axis=-1)
    obs = np.ones((n, length), bool)
    gl = np.zeros((n, length, 3))
    block = LocalBlock(gl, bg, obs, np.zeros(length - 1))
    prior = _CohortPrior(block)

    panel = rng.integers(0, 2, size=(3, length), dtype=np.int8)
    base = sequence_prior(panel, prior)
    odds = prior_odds(panel, prior)
    for i, j in np.ndindex(panel.shape):
        changed = panel.copy()
        changed[i, j] ^= 1
        _check(odds[i, j], (sequence_prior(changed, prior) - base) * (1.0 - 2.0 * panel[i, j]))

    # 4-way invariance: REF/ALT flip, sample perm, founder perm, chromosome mirror.
    flip = rng.integers(0, 2, size=length, dtype=bool)
    sperm = rng.permutation(n)
    rperm = rng.permutation(len(panel))
    bg_t = np.where(flip[None, :, None], bg[..., ::-1], bg)[sperm, ::-1]
    prior_t = _CohortPrior(LocalBlock(gl[sperm, ::-1], bg_t, obs[sperm, ::-1], np.zeros(length - 1)))
    panel_t = (panel ^ flip)[rperm, ::-1]
    _check(sequence_prior(panel_t, prior_t), base)
    odds_t = prior_odds(panel_t, prior_t)
    expected_odds_t = np.where(flip[::-1][None, :], -odds[rperm, ::-1], odds[rperm, ::-1])
    _check(odds_t, expected_odds_t)

    # Symmetric [.25, .5, .25] background reduces identically to uniform context=None.
    sym = _CohortPrior(_block(np.zeros((4, length), dtype=int)))
    _check(sequence_prior(panel, sym), sequence_prior(panel, None))
    _check(prior_odds(panel, sym), prior_odds(panel, None))


def test_phase_changes_compete_on_evidence_even_for_the_least_common_pair():
    from haploom.local import _mixed, starting_copy_mass

    # Equal-distance words. The final pair is less frequent than every
    # common pair. Single bridge crosses distinguish the two phases.
    for k in (24, 30):
        truth = np.array([[(x & i).bit_count() % 2 for x in range(32)] for i in range(k)], np.int8)
        common = np.arange(k-2)
        parents = np.vstack((np.repeat(common.reshape(-1, 2), 6, axis=0),
                             np.column_stack((common, common)), [[k-2, k-1]]*3, [[k-2, 0], [k-1, 2]]))
        dose = truth[parents].sum(axis=1)
        alt = np.array([.01, .5, .99])
        log_gl = 4 * (dose[..., None]*np.log(alt) + (2-dose[..., None])*np.log1p(-alt))
        seen = np.ones_like(dose, bool)
        _, bg = cohort(log_gl, seen, leave_one_out=True)
        block = _mixed(LocalBlock(log_gl, bg, seen, np.zeros(31)), .001)
        start = truth.copy()
        start[-2:, 28:] = truth[[-1, -2], 28:]
        search = _Search(block, starting_copy_mass(len(dose)), 2*len(dose), None)
        recovered = search.refine(search.evaluate(start, "supplied"))
        np.testing.assert_array_equal(recovered.panel, np.unique(truth, axis=0))


def test_repeated_columns_retain_each_sites_emission_and_soft_birth():
    from haploom.local_search import _birth_cells, _soft_birth_em

    rng = np.random.default_rng(442)
    n, k, width = 23, 5, 97
    # Repeated columns have different coverage, genotype and seed.
    patterns = rng.integers(2, size=(11, k), dtype=np.int8)
    indices = rng.integers(len(patterns), size=width)
    table = np.zeros((n, width, 16))
    table[:, :, 8] = rng.random((n, width)) < .65
    table[2, :, 8] = 0.  # Keep an empty sample in its original position.
    table[:, :, :3] = -rng.exponential(size=(n, width, 3))
    table[::4, ::3, 0] = -np.inf
    table[:, :, 9:12] = np.exp(table[:, :, :3])
    args = rng.dirichlet(np.ones(k)), -rng.uniform(30., 110., n), rng.random(width), rng.normal(size=width)
    # The same kernel with one entry per marker gives each original
    # addition in site order. Roundoff is well below a single read.
    cells = _birth_cells(table)
    row, site = np.nonzero(table[..., 8])
    np.testing.assert_array_equal(cells[0], np.bincount(row, minlength=n).cumsum())
    np.testing.assert_array_equal(cells[1], site)
    a, h, b = np.maximum(np.log(np.finfo(float).tiny), table[row, site, :3]).T
    reference = np.column_stack((table[row, site, 9:12], h-a, b-h, b-a))
    np.testing.assert_allclose(cells[2], reference, rtol=1.e-9, atol=1.e-10)
    direct = _soft_birth_em(cells, patterns[indices], np.arange(width), *args)
    grouped = _soft_birth_em(cells, patterns, indices, *args)
    np.testing.assert_array_equal(direct[0], grouped[0])
    np.testing.assert_allclose(direct[1], grouped[1], rtol=1e-9, atol=1e-8)


def test_binary_row_order_and_residuals_computed_only_in_growth(monkeypatch):
    from haploom import local_search as ls

    rng = np.random.default_rng(640)
    for width in (1, 19, 800):
        panel = rng.integers(2, size=(30, width), dtype=np.int16)
        panel[::2] = panel[1::2]
        # Non-contiguous input and duplicate rows retain binary lexical order.
        np.testing.assert_array_equal(ls._canonical(panel[::-1, ::-1], width),
                                      np.unique(panel[:, ::-1], axis=0))
    panel = np.array([[0,0,0],[0,1,1],[1,0,1],[1,1,0]], np.int8)
    dose = np.vstack((np.repeat(2*panel, 6, axis=0), [1,1,1]))
    search = _Search(_block(dose), .01, 6, None)
    leader = search.evaluate(panel, "supplied")
    search.births(leader)
    calls = []
    original = ls._proposals

    def record(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(ls, "_proposals", record)
    search.neighbors()
    assert not calls and search.omitted["tied residual partners"] == 2
    search.births(search.evaluate(panel[:-1], "death"))
    assert len(calls) == 1


def test_profiled_replacement_allows_the_displaced_row_to_remain():
    # Only one earlier low-scoring proposal contains the missing word.
    # It must re-enter at the winner's fitted frequencies, with both
    # possible founder counts evaluated by the ordinary path likelihood.
    a = np.zeros(12, np.int8)
    b = np.ones_like(a)
    c = np.tile(np.array([0, 1], np.int8), 6)
    for retain in (False, True):
        dose = 2*np.repeat(np.stack((a, b, c)), [30, 4*retain, 8], axis=0)
        block = _block(dose)
        search = _Search(block, .005, 4, None)
        search.evaluate(np.stack((a, b)), "seed")
        search.evaluate(c[None], "seed")
        fit = search.finish("fixture")
        options = {"row replacement", "row addition"}
        assert {x.origin for x in fit.candidates} >= options
        assert fit.candidates[0].origin == ("row addition" if retain else "row replacement")
        np.testing.assert_array_equal(fit.candidates[0].panel, np.unique(dose//2, axis=0))
        for k in (2, 3):
            _check(fit.by_count[k], max(v.objective for v in fit.candidates if len(v.panel) == k))


def test_constant_pair_screen_matches_direct_likelihood_across_both_batch_axes():
    from haploom.local_copy import copying
    from haploom.local_search import _replacement

    rng = np.random.default_rng(617)
    words = np.array(list(product(range(2), repeat=5)), np.int8)
    panel = words[[1, 7, 13]]
    block = _block(rng.integers(0, 3, (13, 5)))
    pool = {row.tobytes() for row in words}
    for mass in (0., .11):
        first = _Search(block, mass, 5, None).evaluate(panel, "seed")
        scores = []
        for i in range(len(panel)):
            for row in words:
                if np.all(np.any(row != panel, axis=1)):
                    candidate = panel.copy()
                    candidate[i] = row
                    value = copying(block, candidate, first.frequency, mass).log_likelihood
                    scores.append((value, i, row.tobytes()))
        scores.sort(reverse=True)
        assert scores[0][0] - scores[1][0] > .0001
        i, row = _replacement(block.copying[0], first, mass, pool)
        assert (i, row.tobytes()) == scores[0][1:]


def test_partner_omissions_count_only_untried_top_ties():
    # Tied inferior partners cannot seed a birth. Four equal leaders can.
    for panel, repeats, expected in (([[0, 0], [0, 1], [1, 0]], [2, 6, 6], 0),
                                     ([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]], 6, 2)):
        h = np.array(panel, np.int8)
        dosage = np.repeat(2*h, repeats, axis=0)
        if len(h) == 4:
            dosage = np.vstack((dosage, [1, 1, 1]))
        search = _Search(_block(dosage), .01, 6, None)
        search.births(search.evaluate(h, "supplied"))
        assert search.omitted.get("tied residual partners", 0) == expected


def test_pair_flow_and_swaps_follow_the_same_differing_sites():
    from haploom.local_search import _pair_flow, _swap_gains

    rng = np.random.default_rng(1529)
    n, width, k = 14, 13, 5
    panel = rng.integers(2, size=(k, width), dtype=np.int8)
    panel[:, 2:5] = 0
    panel[1] = panel[0]
    copies = rng.dirichlet(np.full(k+1, .5), (n, width))*2
    prob = copies[..., :-1]/2
    carrier = prob*(2-prob)
    odds = rng.normal(size=(n, width, k))
    table = rng.normal(size=(n, width, 3))
    pairs = np.column_stack(np.triu_indices(k, 1))
    swap, cut = _swap_gains(panel, copies, carrier, odds, table, pairs)
    flow = _pair_flow(copies)
    delta = np.diff(copies, axis=1)
    # The reference sums the orientations separately, including the
    # terminal cut with zero gain. Allow roundoff in the reductions.
    tol = dict(rtol=1.e-8, atol=1.e-9)
    for j, (u, v) in enumerate(pairs):
        a, b = delta[..., u], delta[..., v]
        both = np.maximum(-a, 0)*np.maximum(b, 0) + np.maximum(a, 0)*np.maximum(-b, 0)
        np.testing.assert_allclose(flow[:, u, v], both.sum(0), **tol)
        sign = panel[u]-panel[v]
        weight = 1-np.minimum(carrier[..., u], carrier[..., v])
        change = sign * weight * (odds[..., v]-odds[..., u])
        np.testing.assert_allclose(swap[j], change.sum(0), **tol)
        rest = [i for i in range(k) if i != u and i != v]
        m = copies[..., rest].sum(-1)
        alt = (copies[..., rest]*panel[rest].T).sum(-1)
        p = (alt+.5*np.maximum(0., 1-m))/np.maximum(1., m)
        x, y = np.diff(table, axis=2).transpose(2, 0, 1)
        support = copies[..., [u, v, k]].sum(-1)
        evidence = weight * support * sign * ((1-p)*x+p*y)
        baseline = np.abs(evidence.sum(1))
        for t in range(width):
            contrast = evidence[:, :t+1].sum(1)-evidence[:, t+1:].sum(1)
            value = (np.abs(contrast)-baseline).sum() if sign[t] else 0.
            np.testing.assert_allclose(cut[j, t], value, **tol)


def test_within_block_phase_rewire_unswaps_trapped_pair_with_four_way_invariance():
    rng = np.random.default_rng(19)
    length = 48
    a = np.zeros(length, np.int8)
    b = (np.arange(length) % 2).astype(np.int8)
    c = ((np.arange(length) // 2) % 2).astype(np.int8)
    truth = np.stack((a, b, c))
    # Build a trapped panel where rows 0 and 1 have an internal phase switch at cut=24.
    cut = 24
    trapped = truth.copy()
    trapped[0, cut:], trapped[1, cut:] = truth[1, cut:].copy(), truth[0, cut:].copy()

    # Dominated by (A,B) heterozygotes plus (A,C), (B,C), (A,A), (B,B) anchors.
    pairs = np.array([[0, 1], [0, 2], [1, 2], [0, 0], [1, 1], [2, 2]])
    dosage = np.repeat(truth[pairs].sum(axis=1), [36, 12, 12, 6, 6, 8], axis=0)
    for gap in (0.0, 0.0005):
        gaps = np.full(length - 1, gap)
        base_blk = _block(dosage)
        base_blk = LocalBlock(base_blk.log_gl, base_blk.background, base_blk.observed, gaps)

        # Verify refine() escapes the trapped switch cleanly under all 4 transformations.
        flip = rng.integers(0, 2, size=length, dtype=bool)
        sperm = rng.permutation(len(dosage))
        rperm = rng.permutation(len(trapped))
        for reflected in (False, True):
            sl = slice(None, None, -1 if reflected else 1)
            f_use = flip if reflected else np.zeros(length, bool)
            sp = sperm if reflected else np.arange(len(dosage))
            rp = rperm if reflected else np.arange(len(trapped))
            gl = np.where(f_use[None, :, None], base_blk.log_gl[..., ::-1], base_blk.log_gl)[sp, sl]
            bg = np.where(f_use[None, :, None], base_blk.background[..., ::-1], base_blk.background)[sp, sl]
            blk = LocalBlock(gl, bg, base_blk.observed[sp, sl], gaps[sl])
            proj, axis = prepare_block(blk)
            init = (trapped[rp] ^ f_use)[:, sl][:, axis.site_index] ^ axis.flipped
            search = _Search(proj, 0.005, 6, None)
            start = search.evaluate(init, "trapped")
            refined = search.refine(start)
            assert refined.objective > start.objective + 10.0
            actual = axis.alleles(refined.panel)[:, sl] ^ f_use
            assert set(map(tuple, actual)) == set(map(tuple, truth))


def test_split_and_soft_births_recover_coalescent_and_low_depth_founders():
    rng = np.random.default_rng(42)
    length = 64
    f0 = rng.integers(0, 2, size=length, dtype=np.int8)
    f1 = rng.integers(0, 2, size=length, dtype=np.int8)
    f2 = f0.copy()
    f2[[5, 14, 29, 44, 58]] ^= 1  # Coalescent sibling differing at only 5/64 sites.
    f3 = rng.integers(0, 2, size=length, dtype=np.int8)
    truth = np.stack((f0, f1, f2, f3))

    # Heterozygote-heavy cohort with noisy 2x-like sequencing GLs and ~15% missing cells.
    n = 160
    pair_idx = rng.integers(0, 4, size=(n, 2))
    true_g = truth[pair_idx[:, 0]] + truth[pair_idx[:, 1]]
    depth = rng.poisson(2.5, size=(n, length))
    obs = depth > 0
    eps = 0.01
    p_alt = np.where(true_g == 0, eps, np.where(true_g == 2, 1.0 - eps, 0.5))
    alt_reads = rng.binomial(depth, p_alt)
    ref_reads = depth - alt_reads
    probs = np.array([eps, 0.5, 1.0 - eps])
    log_gl = (
        alt_reads[..., None] * np.log(probs)[None, None, :]
        + ref_reads[..., None] * np.log(1.0 - probs)[None, None, :]
    )
    log_gl[~obs] = 0.0
    # Supply only the observed likelihoods and their recipient-excluded law.
    _, bg = cohort(log_gl, obs, leave_one_out=True)
    blk = LocalBlock(log_gl, bg, obs, np.full(length - 1, 0.0002))
    proj, axis = prepare_block(blk)
    res = search_panel(proj, max_founders=12, mass=0.003)
    recovered = axis.alleles(res.candidates[0].panel)
    assert len(recovered) == 4
    assert set(map(tuple, recovered)) == set(map(tuple, truth))


def test_symmetric_growth_keeps_count_support_without_scoring_every_split_at_every_count():
    # Eight equal subfamilies each carry a split at the last position.
    # Every split is real. Refitting all ties on every step would produce
    # 8+7+...+1 distinct residual panels even before other proposal types.
    k = 8
    roots = np.pad(np.repeat(np.eye(k, dtype=np.int8), 4, axis=1), ((0, 0), (0, 1)))
    private = roots.copy()
    private[:, -1] = 1
    truth = np.vstack((roots, private))
    dose = np.repeat(2 * truth, np.repeat([16, 8], k), axis=0)
    gl = np.where(np.arange(3) == dose[..., None], 0., -10.)
    seen = np.ones_like(dose, bool)
    _, bg = cohort(gl, seen, leave_one_out=True)
    block = LocalBlock(gl, bg, seen, np.zeros(gl.shape[1] - 1))
    # Deliberately supply a partial, competing frontier to isolate growth.
    search = _Search(block, .01, 2*k, None)
    search.grow(tuple(roots[:i] for i in range(1, k + 1)))
    raised = [x for x in search.visited.values() if x.origin == "residual" and len(x.panel) > k]
    assert search.omitted["tied split births"] >= k - 2
    assert len(raised) < k * (k + 1) // 2
    winner = max(search.visited.values(), key=lambda x: x.objective)
    assert set(map(tuple, winner.panel)) == set(map(tuple, truth))


def test_frontier_and_run_wide_pilot_selection():
    # Compact frontier retains tied leaders, near-tied leaders (<= 10 nats) and best per K.
    def cand(rows, obj):
        arr = np.asarray(rows, np.int8)
        k = len(arr)
        return LocalCandidate(arr, np.full(k, 1.0 / k), obj, 0.0, 0.0, 0.0, obj, True, "test")

    c_best_a = cand([[0, 0], [1, 1]], -100.0)
    c_best_b = cand([[0, 1], [1, 0]], -100.0)
    c_near = cand([[0, 0], [1, 0]], -105.0)
    c_bad_k2 = cand([[0, 0], [0, 1]], -130.0)
    c_k3 = cand([[0, 0], [1, 1], [0, 1]], -120.0)
    c_k1 = cand([[0, 0]], -200.0)
    c_k1_worse = cand([[1, 1]], -220.0)
    search = PanelSearch(
        (c_best_a, c_best_b, c_near, c_k3, c_bad_k2, c_k1, c_k1_worse),
        np.array([-np.inf, -200.0, -100.0, -120.0]),
        2,
        (),
        7,
        "test",
    )
    front = _frontier(search)
    assert len(front) == 5
    keys = {p.tobytes() for p in front}
    assert c_best_a.panel.tobytes() in keys
    assert c_best_b.panel.tobytes() in keys
    assert c_near.panel.tobytes() in keys
    assert c_k3.panel.tobytes() in keys
    assert c_k1.panel.tobytes() in keys
    assert c_bad_k2.panel.tobytes() not in keys
    assert c_k1_worse.panel.tobytes() not in keys

    # All blocks remain eligible in small runs. The physical sample
    # of a larger run does not depend on chromosome processing order.
    for n, expected in ((20, 40), (400, 256), (16_000, 320), (30_000, 512)):
        mids = dict.fromkeys(("c1", "c2"), range(1, n+1))
        selected = _pilot_selection(mids)
        assert sum(map(len, selected.values())) == expected
        assert selected == _pilot_selection(dict(reversed(mids.items())))


def test_supplied_panels_do_not_cancel_unprofiled_nominations():
    # This 1× cross visits alternatives during discovery, training and
    # selection. A training start can enter the full fit without screening.
    rng = np.random.default_rng(16)
    h = rng.integers(0, 2, (3, 14), dtype=np.int8)
    dose = h[rng.integers(3, size=(24, 2))].sum(axis=1)
    depth = rng.poisson(1., dose.shape)
    p = np.array([.01, .5, .99])
    alt = rng.binomial(depth, p[dose])
    gl = alt[..., None]*np.log(p) + (depth-alt)[..., None]*np.log1p(-p)
    _, bg = cohort(gl, depth > 0, leave_one_out=True)
    fit = discover(gl, bg, depth > 0, np.full(13, .0001), np.ones(14, bool), np.ones(14),
                   outlier=.001, depth=depth, bp=np.arange(1, 15), swapped=np.zeros(14, bool))
    assert dict(fit.blocks[0].selected.search.omitted)["nomination only"] == 1


def test_training_panel_needs_full_data_refinement_and_one_common_score():
    block = _block(np.repeat([[0, 0], [1, 1], [2, 2]], [8, 5, 3], axis=0))
    incumbent = np.array([[0, 0]])
    start = np.array([[0, 0], [1, 0]])
    optimum = np.array([[0, 0], [1, 1]])
    for seed in (start, start[::-1]):
        result = search_panel(block, max_founders=2, mass=.03,
                              discovery=(incumbent,), starts=(seed,))
        assert result.tied == 1
        np.testing.assert_array_equal(result.candidates[0].panel, optimum)
        # Neither supplied panel has the winning alleles. The training
        # nomination and the incumbent also get the ordinary full fit.
        by_panel = {tuple(map(tuple, c.panel)): c for c in result.candidates}
        for h in (incumbent, start, optimum):
            actual = by_panel[tuple(map(tuple, h))].objective
            # Independent scalar frequency optimizer as in the oracle above.
            np.testing.assert_allclose(actual, _enumerate(block, h, .03), rtol=1.e-8, atol=1.e-7)


def test_tied_training_leaders_compete_symmetrically_and_obey_admission():
    from dataclasses import replace

    import pytest

    from haploom.local import LargerPanel
    from haploom.local_release import release

    block = _block(np.ones((18, 4), dtype=int))
    a = np.array([[0, 0, 0, 0], [1, 1, 1, 1]])
    b = np.array([[0, 1, 0, 1], [1, 0, 1, 0]])
    c = np.array([[0, 0, 1, 1], [1, 1, 0, 0]])
    for starts in ((b, c), (c[::-1], b[::-1], a)):
        fit = search_panel(block, max_founders=2, mass=.01, discovery=(a,), starts=starts)
        tied = {tuple(map(tuple, leader.panel)) for leader in fit.candidates[:fit.tied]}
        assert len(tied) == fit.tied
        assert {tuple(map(tuple, panel)) for panel in (a, b, c)} <= tied
        assert np.all(release(block, fit, .01).calls == -1)
    with pytest.raises(LargerPanel) as need:
        search_panel(replace(block, row_room=1), max_founders=2, mass=.01,
                     discovery=(a[:1],), starts=(b, c))
    assert need.value.args == (2,)


def test_real_selection_reuses_one_blind_training_fit_and_handles_unsplittable_depth(monkeypatch):
    from dataclasses import replace

    from haploom import local
    from haploom.local_release import release

    dosage = np.repeat([[0, 0], [1, 1], [2, 2]], [12, 8, 8], axis=0)
    block = _block(dosage)
    # Simulate a discovery frontier missing the true count. No supplied
    # discovery panel can give a two-row solution by re-profiling alone.
    first = release(block, search_panel(block, max_founders=1, mass=.03), .03)
    data = local.Projected(block, np.arange(1, dosage.size+1).reshape(dosage.shape),
                           np.array([3, 8]), np.zeros(2, bool))
    original = local._release
    calls = []

    def observe(cohort, *args, **kwargs):
        fit = original(cohort, *args, **kwargs)
        calls.append((cohort, kwargs, fit))
        return fit

    monkeypatch.setattr(local, "_release", observe)
    selected, terms = local._select(data, first, 0., .03)
    assert len(terms) == 1 and len(calls) == 2
    train, options, training = calls[0]
    assert "discovery" not in options and "starts" not in options
    expected, _, _ = local._split(data)
    _check(train.log_gl, expected.log_gl)
    _check(train.background, expected.background)
    full, options, _ = calls[1]
    assert full is block and options["discovery"] is first.search
    assert len(options["starts"]) == training.tied
    for seed, leader in zip(options["starts"], training.search.candidates[:training.tied], strict=True):
        np.testing.assert_array_equal(seed, leader.panel)
    np.testing.assert_array_equal(np.unique(selected.calls, axis=0), [[0, 0], [1, 1]])
    calls.clear()
    # One repeated coverage profile cannot supply an independent fold.
    alone, terms = local._select(replace(data, depth=np.ones_like(data.depth)), first, 0., .03)
    assert not terms and len(calls) == 1 and not calls[0][1]["starts"]
    assert len(alone.calls) == 1
