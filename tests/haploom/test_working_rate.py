"""Early working rate. Independent Mendelian and hidden-state oracles."""

import itertools
import json
from dataclasses import asdict

import numpy as np
import pytest
from scipy.integrate import quad

from haploom import working_rate as rate
from haploom.family_model import FamilyModel, one_source
from haploom.genetic_map import load_map

# Well below a change in the profile or map and above summation-order drift.
TOL = dict(rtol=2.e-8, atol=1.e-9)


def _direct(prior, gl, pair, unresolved):
    """Omit two direct sibling terms, then sum actual copy draws explicitly."""
    states = tuple(itertools.product(range(2), repeat=2))
    result = np.zeros(4)
    inferred = np.zeros((3, 3))
    children = np.zeros_like(inferred)
    for u, v in itertools.product(range(3), repeat=2):
        first, second = (0, int(u > 0)) if u < 2 else (1, 1), (0, int(v > 0)) if v < 2 else (1, 1)
        predictive = 1.
        for k in range(len(gl)):
            if k not in pair:
                predictive *= np.mean([gl[k, first[x]+second[y]] for x, y in states])
        weight = predictive*prior[u, v]
        inferred[min(u, v), max(u, v)] += weight
        children[min(u, v), max(u, v)] = predictive
        for state, (a, b) in enumerate(states):
            for x, y in states:
                i = first[x]+second[y]
                j = first[x ^ a]+second[y ^ b]
                result[state] += weight*.25*gl[pair[0], i]*gl[pair[1], j]
    inferred /= inferred.sum()
    children /= children.sum()
    agreement = sum(inferred[u, v]*children[u, v] for u, v in ((0, 1), (1, 1), (1, 2)))
    likelihood = result**(1.-unresolved+unresolved*agreement)
    return likelihood/likelihood.mean()


def _enumerated(emissions, delta, r, error, bad):
    """Sum the eight-state law in ordinary probabilities, no moment recursion."""
    stationary = np.array([1.-bad, bad])
    joint = np.outer(np.full(4, .25), stationary)
    for site, e in enumerate(emissions):
        flip = -np.expm1(-4.e-8*r*delta[site])/2.
        one = np.array([[1.-flip, flip], [flip, 1.-flip]])
        persistence = np.exp(-delta[site]/200_000.)
        tract = persistence*np.eye(2) + (1.-persistence)*stationary
        joint = np.kron(one, one) @ joint @ tract
        joint[:, 0] *= error + (1.-error)*e
    return np.log(joint.sum())


@pytest.mark.parametrize("latent", [False, True])
@pytest.mark.parametrize("unresolved", [0., .83])
def test_full_posterior_cancellation_and_persistent_artefact(latent, unresolved):
    rng = np.random.default_rng(531)
    ll = np.log(rng.uniform(.005, 1., (4, 5, 3)))
    ll[1, 2] = 0.
    delta = np.array([0., 17000., 1e6, 4300., 700000.])
    unit = np.array([0, 0, 1, 1, 1])
    prior = rng.random((5, 3, 3))
    if latent:
        prior += prior.transpose(0, 2, 1).copy()
    prior /= prior.sum(axis=(1, 2), keepdims=True)
    ll.flags.writeable = False
    coeff, posterior = rate._contrasts(ll, np.arange(4), 0, np.log(prior))
    rates = np.array([0., 3., 18.])
    nuisance = np.array([[.001, 0.], [.07, .93]])
    observed, support = rate._pair_scores(coeff, posterior, delta, unit, rates, nuisance, 0, 6, 2, unresolved)
    assert support[0] > 0
    np.testing.assert_allclose(support[1:].sum(), support[0], **TOL)
    if latent:
        # Exchangeable slots can inform sharing without resolving a slot.
        np.testing.assert_allclose(support[1:], [0., 0., support[0]], **TOL)
    oracle = np.zeros_like(observed[0])
    for pair in itertools.combinations(range(4), 2):
        e = np.array([_direct(prior[i], np.exp(ll[:, i]), pair, unresolved) for i in range(5)])
        for k, (eps, fraction) in enumerate(nuisance):
            for j, r in enumerate(rates):
                oracle[k, j] += _enumerated(e, delta, r, eps, fraction)
    np.testing.assert_allclose(observed.sum(axis=0), oracle, **TOL)
    reverse = rate._pair_scores(coeff[:, ::-1].copy(), posterior[::-1].copy(), np.r_[0., delta[:0:-1]],
                                1-unit[::-1], rates, nuisance, 0, 6, 2, unresolved)[0]
    np.testing.assert_allclose(reverse[::-1], observed, **TOL)


@pytest.mark.parametrize("size", [2, 3, 4, 63, 64, 65, 66, 97, 101, 256, 565])
def test_sampled_sibling_graph_covers_the_prefix_without_duplicate_pairs(size):
    def edges(n):
        return [tuple(sorted(rate._siblings.py_func(rank, n))) for rank in range(rate._pairs(n))]

    pairs = edges(size)
    assert len(pairs) == len(set(pairs)) and all(0 <= i < j < size for i, j in pairs)
    assert len(pairs) == size*min(size-1, 64)//2
    if size <= 65:
        assert set(pairs) == set(itertools.combinations(range(size), 2))
    else:
        assert pairs[:rate._pairs(size-1)] == edges(size-1)
        degree = np.bincount(np.ravel(pairs))
        assert degree.min() == 32 and degree.max() <= 73
        assert degree[:65].max()-degree[:65].min() <= 1


def test_extra_weak_children_preserve_every_measured_edge_above_the_sampling_limit():
    rng = np.random.default_rng(55164)
    ll = rng.normal(size=(169, 70, 3))
    ll -= ll.max(axis=2, keepdims=True)
    ll[80:] *= 1.e-10
    rows = np.arange(len(ll))
    a = rate._members(rows[:80], ll, None)
    b = rate._members(rows, ll, None)
    np.testing.assert_array_equal(a, b[:80])
    # The previous circular wrap removed the strongest end-to-end edges.
    for rank in range(rate._pairs(len(a))):
        assert rate._siblings.py_func(rank, len(a)) == rate._siblings.py_func(rank, len(b))


def test_rate_partner_choice_survives_sample_and_allele_order_with_duplicates():
    rng = np.random.default_rng(80651)
    n, m = 71, 24
    ll = rng.normal(size=(n, m, 3))
    ll -= ll.max(axis=2, keepdims=True)
    ll[2:8] = ll[0]
    labels = np.arange(n)
    forward = rate._members(labels, ll, None)
    order = rng.permutation(n)
    flip = rng.random(m) < .5
    swap = ll[order].copy()
    swap[:, flip] = swap[:, flip, ::-1]
    changed = order[rate._members(labels, swap, flip)]
    # These are reordered copies, not recomputed probabilities.
    np.testing.assert_array_equal(ll[changed], ll[forward])
    reverse = rate._members(labels, ll[:, ::-1], None)
    np.testing.assert_array_equal(ll[reverse], ll[forward])


def _fixture(count=3, *, one_visible=False, rates=5.):
    """Fixed public hypotheses. Independent gamete parity at the supplied rates."""
    rng = np.random.default_rng(82)
    m = 240
    bp = np.arange(m)*250_000 + 1
    n = 6*count
    family = np.repeat(np.arange(count), 6)
    slots = np.arange(n).reshape(-1, 6)[:, :2].copy()
    family[slots.ravel()] = -1
    dosage = np.empty((n, m), dtype=int)
    genotype = dosage.reshape(count, 6, m)
    # Exactly one heterozygote in each ordered parent pair. Alternate
    # which slot it is. Losing the order must change the inferred chain.
    genotype[:, 0] = np.arange(m) % 2
    genotype[:, 1] = 1-genotype[:, 0]
    if one_visible:
        genotype[:, 0] = 1
        genotype[:, 1] = 0
    mean = np.broadcast_to(rates, (count, 2))[:, None, :, None]*250_000/1.e8
    counts = rng.poisson(mean, (count, 4, 2, m))
    counts[:, :, :, 0] = rng.integers(2, size=(count, 4, 2))
    copies = np.cumsum(counts, axis=-1)%2
    genotype[:, 2:] = (copies*genotype[:, None, :2]).sum(axis=2)
    ll = np.where(dosage[:, :, None] == np.arange(3), 0., -35.)
    return bp, ll, family, slots


def _fit(bp, ll, family, slots, *, names=("free",), lengths=None, genetic=None, **kwargs):
    p = np.full(len(bp), .5)
    model = FamilyModel(one_source(ll, p))
    for f in range(len(slots)):
        model.set_family(f, np.flatnonzero(family == f))

    def law(f, lo, hi):
        return model.slot_law(len(ll)+f, slots[f], lo, hi)

    if genetic is None:
        genetic = load_map(None, fallback_cm_per_mb=2.)
    return rate.estimate_rate(bp, lengths or (len(bp),), ll, family, slots, names, genetic,
                              slot_law=law, rate_estimate="adopt", **kwargs)


def test_mixed_contigs_preserve_knots_and_plateaus(tmp_path):
    bp, ll, family, slots = _fixture()
    source = tmp_path/"curve"
    source.write_text("chromosome position_bp map_cm\nM 10 0\nM 20 0\nM 30 15\n")
    configured = load_map(source, fallback_cm_per_mb=2.)
    # A completely discordant mapped chromosome must not enter the fit.
    discordant = ll[:, np.random.default_rng(903).permutation(len(bp))]
    x = _fit(np.tile(bp, 2), np.concatenate([discordant, ll], axis=1), family, slots,
             names=("M", "absent"), lengths=(len(bp), len(bp)), genetic=configured)
    single = _fit(bp, ll, family, slots)
    np.testing.assert_allclose(x.estimate_cm_per_mb, single.estimate_cm_per_mb, **TOL)
    np.testing.assert_allclose(x.per_chromosome_cm_per_mb[1], single.estimate_cm_per_mb, **TOL)
    np.testing.assert_allclose(x.weight, single.weight, **TOL)
    assert x.map_free_contigs == ("absent",)
    assert x.per_chromosome_cm_per_mb[0] is None
    assert 2 < x.effective_families <= 3.01
    assert 2.5 < x.estimate_cm_per_mb < 10
    assert 0 < x.weight <= 1 and x.decision == "adopted"
    r = x.working_rate_cm_per_mb
    assert 2 < r < x.estimate_cm_per_mb
    at = np.array([1, 10, 20, 30, 55])
    working = x.working_map(configured)
    np.testing.assert_allclose(working.project("M", at).intervals_morgans*1.e8,
                               [9*r, 0., 15.e6, 25*r], **TOL)
    np.testing.assert_allclose(working.project("absent", at).intervals_morgans*1.e8,
                               np.diff(at)*r, **TOL)
    json.dumps(asdict(x), allow_nan=False)


def test_rate_is_invariant_to_tile_size_sample_order_and_allele_coding(monkeypatch):
    bp, ll, family, slots = _fixture()
    a = _fit(bp, ll, family, slots)
    order = np.random.default_rng(401).permutation(len(ll))
    ll[:, ::3] = ll[:, ::3, ::-1]
    monkeypatch.setattr(rate, "_GRAIN", 100_000)
    tasks = []

    def dispatch(fn, jobs, *, scratch):
        assert scratch > 0
        for job in jobs:
            tasks.append(True)
            yield fn(job)

    b = _fit(bp, ll[order], family[order], np.argsort(order)[slots[:, ::-1]], map_jobs=dispatch)
    assert len(tasks) > 6
    np.testing.assert_allclose(a.estimate_cm_per_mb, b.estimate_cm_per_mb, **TOL)
    np.testing.assert_allclose(a.interval_cm_per_mb, b.interval_cm_per_mb, **TOL)
    np.testing.assert_allclose(a.working_rate_cm_per_mb, b.working_rate_cm_per_mb, **TOL)
    assert a.gate_passed == b.gate_passed and a.decision == b.decision


def test_common_rate_scope_is_visible_when_a_parent_cannot_inform_linkage():
    # The inbred parent's rate is absent from the data law. Its unseen
    # gametes could just as well have been generated at another rate.
    bp, raw, family, slots = _fixture(8, one_visible=True, rates=[8., 2.])
    fit = _fit(bp, raw, family, slots)
    slots[::2] = slots[::2, ::-1]
    swapped = _fit(bp, raw, family, slots)
    assert fit.estimate_cm_per_mb > 5. and fit.decision == "adopted"
    assert "conditional profile interval" in fit.gate_reason
    assert "population mean is unidentified" in fit.warning
    assert "100.0% stronger slot, 0.0% weaker slot" in fit.warning
    assert swapped.warning == fit.warning
    np.testing.assert_allclose(swapped.working_rate_cm_per_mb, fit.working_rate_cm_per_mb, **TOL)
    # Nearby design: both parental signs have equal independent support.
    balanced = _fit(*_fixture(8, rates=[8., 2.]))
    assert "50.0% stronger slot, 50.0% weaker slot" in balanced.warning


def test_joint_only_contrast_cannot_be_allocated_to_either_slot():
    # Two heterozygous parents and two heterozygous siblings. The
    # observable sign is the product AB. Neither marginal sign is seen.
    raw = np.tile([-1500., 0., -1500.], (4, 3, 1))
    fit = _fit(np.array([1, 1_000_001, 2_000_001]), raw,
               np.array([0, 0, -1, -1]), np.array([[2, 3]]))
    assert "100.0% shared or unresolved" in fit.warning
    # A single family's joint sign can inform a conditional rate even
    # though neither parent's individual rate is identified.
    assert fit.decision == "adopted" and 0. < fit.working_rate_cm_per_mb < 2.


def test_opposite_pair_does_not_enable_an_unrelated_family_update():
    # One informative family, then a second pair with a vanishing
    # contrast against linkage. Its tiny evidence must not be a switch.
    bp = np.arange(48)*200000 + 1
    raw = np.zeros((10, len(bp), 3))
    raw[[0,6]] = [-80.,0.,-80.]
    raw[[1,7]] = [0.,-80.,-80.]
    raw[[2,3]] = [0.,-25.,-75.]
    raw[[4,5]] = [-25.,0.,-25.]
    raw[8,:2] = [0.,-25.,-75.]
    raw[9,0] = [0.,-25.,-75.]
    group = np.array([-1,-1,0,0,0,0,-1,-1,1,1])
    slots = np.array([[0,1],[6,7]])
    rates = []
    for e in (0., 1.e-7, 1.e-6):
        raw[9,1] = [-e,0.,-e]
        result = _fit(bp, raw, group, slots, genetic=load_map(None, fallback_cm_per_mb=5.))
        assert result.families[-1].status == "no supported linkage"
        rates.append(result.working_rate_cm_per_mb)
    assert max(rates) < 4.9
    # A millionth of a nat can shift the rate slightly, never by 0.67.
    assert np.ptp(rates) < 1.e-5


def test_disagreement_remains_visible_outside_the_local_mode():
    rates = np.repeat([1.25, 10.], 5)[:, None]
    fit = _fit(*_fixture(10, rates=rates))
    other = [row.estimate_cm_per_mb for row in fit.families if row.status == "inconsistent"]
    linked = sum(row.estimate_cm_per_mb is not None for row in fit.families)
    assert 0 < len(other) < linked
    assert f"{linked-len(other)} of {linked} linked families" in fit.warning
    assert f"{len(other)} favor alternatives" in fit.warning
    assert f"{min(other):.3g}–{max(other):.3g} cM/Mb" in fit.warning
    assert "conditional profile interval" in fit.gate_reason
    assert fit.decision == "adopted"
    assert 0. < fit.weight <= 1.
    assert 2. < fit.working_rate_cm_per_mb < 10.


def test_information_only_revisits_active_groups_without_renumbering(monkeypatch):
    bp, ll, family, slots = _fixture(5)
    inactive = np.isin(family, [0, 2])
    ll[inactive] = 0.
    reference = _fit(bp, ll, np.where(inactive, -1, family), slots)
    visits = []
    tables = rate._tables

    def record(raw, groups, regions, grid, slot_law, map_jobs, unresolved, unit=None):
        if unit is not None:
            visits.append(list(groups))
        return tables(raw, groups, regions, grid, slot_law, map_jobs, unresolved, unit)

    monkeypatch.setattr(rate, "_tables", record)
    fitted = _fit(bp, ll, family, slots)
    assert visits == [[1, 3, 4]]
    assert [row.family for row in fitted.families] == list(range(5))
    assert [row.status for row in fitted.families if row.family in (0, 2)] == ["no supported linkage"]*2
    assert fitted.decision == reference.decision
    np.testing.assert_allclose(fitted.interval_cm_per_mb, reference.interval_cm_per_mb, **TOL)
    np.testing.assert_allclose(fitted.working_rate_cm_per_mb, reference.working_rate_cm_per_mb, **TOL)


def test_neutral_children_do_not_displace_real_pairs_across_the_sampling_bound():
    bp, ll, family, slots = _fixture(1)
    take = np.r_[0:4]
    bp, ll, family = bp[:48], ll[take, :48], family[take]
    fitted = _fit(bp, ll, family, slots)
    for scale in (0., 1.e-10):
        # Extra children have the same family assignment. At zero there
        # are only two observed siblings. Infinitesimal evidence from a
        # large family must leave this particular pair in the graph.
        extra = np.repeat(ll[2:3]*scale, 90, axis=0)
        data = np.concatenate((ll, extra))
        result = _fit(bp, data, np.r_[family, np.zeros(len(extra), int)], slots)
        assert result.families[0].members == 92
        assert result.families[0].pairs == (1 if not scale else 92*32)
        # Weak evidence may shift the rate by much less than .001 cM/Mb.
        np.testing.assert_allclose(result.working_rate_cm_per_mb, fitted.working_rate_cm_per_mb,
                                   rtol=2.e-5, atol=1.e-5)


def test_sampled_opportunity_bounds_every_edge_and_weak_groups_do_not_make_full_span():
    rng = np.random.default_rng(81158)
    for n in (4, 100, 565):
        h = rng.uniform(size=rate._pairs(n))
        mass, degree = rate._participation(h, n)
        assert 1 <= degree <= rate._PARTNERS+1.e-8
        assert 2.*h.sum() <= mass*degree + 1.e-8
        size, d = rate._participation(np.ones(len(h)), n)
        np.testing.assert_allclose([size, d], [n, min(n-1, 64)], **TOL)

    # Three hundred weak families span the same single gap. Their weak
    # evidence can corroborate linkage without certifying full coverage.
    h = np.full(rate._pairs(10), .0001)
    size, d = rate._participation(h, 10)
    np.testing.assert_allclose(300.*2*h.sum()/d/max(2., 300.*size), .09, **TOL)


def test_uninformative_homozygous_families_do_not_dilute_map_length():
    bp, ll, family, slots = _fixture(5)
    flat = np.isin(family, [0, 2])
    ll[flat] = ll[slots[[0, 2]].ravel()] = [0., -100., -500.]
    only = _fit(bp, ll, np.where(flat, -1, family), slots)
    included = _fit(bp, ll, family, slots)
    assert len(included.families) == 5
    np.testing.assert_allclose(included.interval_cm_per_mb, only.interval_cm_per_mb, **TOL)
    np.testing.assert_allclose(included.working_rate_cm_per_mb, only.working_rate_cm_per_mb, **TOL)


def test_no_information_has_no_interval_and_never_adopts():
    bp, ll, family, slots = _fixture()
    for raw in (np.zeros_like(ll), ll[:, :1]):
        result = _fit(bp[:raw.shape[1]], raw, family, slots)
        assert result.decision == "kept" and not result.gate_passed
        assert result.estimate_cm_per_mb is None
        assert result.interval_cm_per_mb == (None, None)
        assert result.working_rate_cm_per_mb == 2.  # exact copy of supplied value
        assert all(x.status == "no supported linkage" for x in result.families)
        json.dumps(asdict(result), allow_nan=False)


def test_shared_assay_is_integrated_once_over_all_families():
    rng = np.random.default_rng(2047)
    table = rng.uniform(-4., 4., (3, len(rate._NUISANCE), len(rate._RATES)))
    alternatives = rng.uniform(-2., 2., table.shape[:2])
    # Explicit enumeration in probability space, including the null.
    weights = np.exp(rate._LOG_PRIOR)
    likelihood = np.prod(np.exp(table)+np.exp(alternatives[:, :, None]), axis=0)
    baseline = np.prod(1.+np.exp(alternatives), axis=0)
    expected = np.log((weights@likelihood)/(weights@baseline))
    np.testing.assert_allclose(rate._profile(table, alternatives), expected, **TOL)


def test_raw_rate_is_independent_of_transfer_prior_on_a_fixed_axis():
    bp, ll, group, slots = _fixture()
    fits = [_fit(bp, ll, group, slots, genetic=load_map(None, fallback_cm_per_mb=s))
            for s in (0., 2., 7.)]
    for value, new in zip((0., 2., 7.), fits, strict=True):
        np.testing.assert_allclose(new.estimate_cm_per_mb, fits[0].estimate_cm_per_mb, **TOL)
        np.testing.assert_allclose(new.interval_cm_per_mb, fits[0].interval_cm_per_mb, **TOL)
        assert (new.decision == "adopted") == (value > 0)
    assert fits[0].working_rate_cm_per_mb == 0.  # unchanged supplied value


def test_short_group_with_uncertain_parents_has_bounded_interval_and_stable_material():
    # A weakly assigned role cannot repeatedly count as independent
    # corroboration. Equal samples across differently batched calls
    # exercise the actual coefficient and joint support accumulators.
    bp, ll, group, slots = _fixture(6, rates=.4)
    bp = 1+(bp-1)//80
    ll[:, -1] = 0.
    slots[:, 1] = -1
    original = _fit(bp, ll, group, slots)
    bp[-1] += 900_000_000
    moved = _fit(bp, ll, group, slots)
    assert original.estimate_cm_per_mb is not None
    assert original.interval_cm_per_mb[0] <= original.estimate_cm_per_mb <= original.interval_cm_per_mb[1]
    np.testing.assert_allclose(moved.estimate_cm_per_mb, original.estimate_cm_per_mb, **TOL)
    np.testing.assert_allclose(moved.interval_cm_per_mb, original.interval_cm_per_mb, **TOL)
    np.testing.assert_allclose(moved.weight, original.weight, **TOL)
    np.testing.assert_allclose(moved.working_rate_cm_per_mb, original.working_rate_cm_per_mb, **TOL)
    assert all(np.isfinite(f.weight) for f in moved.families)


def test_one_child_per_family_does_not_extend_the_map():
    bp, ll, group, slots = _fixture(8, rates=.3)
    bp = 1+(bp-1)//50
    control = _fit(bp, ll, group, slots)
    tail = ll[:, :2].copy()
    tail.reshape(8, 6, 2, 3)[:, 3:] = 0.
    data = np.concatenate((ll, tail), axis=1)
    # The two parents and one child in every family have data. There
    # is no pair to bracket the extra length on either arrangement.
    extended = _fit(np.r_[bp, bp[-1]+np.array([1, 80_000_001])], data, group, slots)
    extra = _fit(np.r_[bp, 1, 80_000_001], data, group, slots, lengths=(len(bp), 2), names=("x", "y"))
    assert extra.per_chromosome_cm_per_mb[1] is None
    assert control.weight > 0.
    for fit in (extended, extra):
        np.testing.assert_allclose(fit.estimate_cm_per_mb, control.estimate_cm_per_mb, **TOL)
        np.testing.assert_allclose(fit.interval_cm_per_mb, control.interval_cm_per_mb, **TOL)
        np.testing.assert_allclose(fit.weight, control.weight, **TOL)
        np.testing.assert_allclose(fit.working_rate_cm_per_mb, control.working_rate_cm_per_mb, **TOL)


def _fixed_exposure(raw, dosage, gaps):
    """Force parent dosages to test only the available linkage geometry."""
    prior = np.full((raw.shape[1], 3, 3), -np.inf)
    prior[np.arange(len(prior)), *np.asarray(dosage).T] = 0.
    ends = np.r_[0, np.cumsum(list(map(len, gaps)))]
    regions = [(i, ends[i], ends[i+1], np.asarray(d, float)) for i, d in enumerate(gaps)]
    return rate._exposure(raw, {0: np.arange(len(raw))}, regions, lambda f, i, j: prior[i:j], None)[:2]


def test_pair_coverage_preserves_gaps_only_between_shared_endpoints():
    gaps = [[0., 19., 21., 959., 50.]]
    raw = np.zeros((4, 5, 3))
    raw[:2, [0, 2], 1:] = -80.
    raw[2:, 3:, 1:] = -80.
    parents = [(1,0)]*5
    # Of six possible pairs only one brackets either short interval.
    steps, _ = _fixed_exposure(raw, parents, gaps)
    np.testing.assert_allclose(steps*6, gaps[0][:3]+[0.,50.], **TOL)
    raw[:2, 3, 1:] = -80.
    steps, _ = _fixed_exposure(raw, parents, gaps)
    np.testing.assert_allclose(steps*6, gaps[0], **TOL)


@pytest.mark.parametrize("signal", [0., 1.e-9, .6, 1.])
def test_marker_exposure_requires_the_same_parental_sign_at_both_ends(signal):
    # Only two of the four children have data on the right. Give one
    # child a prescribed imbalance. The sole pair with both endpoints
    # supplies the span. Its evidence is never amplified.
    raw = np.zeros((4, 2, 3))
    raw[:,0,1:] = -80.
    raw[0,1,1:] = -80.
    raw[1,1,1:] = np.log(max(1.e-30,(1.-signal)/(1.+signal)))
    gaps = [[0., 80.e6]]
    steps, material = _fixed_exposure(raw, [(1,0),(1,0)], gaps)
    np.testing.assert_allclose(steps[1]/80.e6, signal, **TOL)
    np.testing.assert_allclose(material/80.e6, signal, **TOL)
    steps, material = _fixed_exposure(raw, [(1,0),(0,1)], gaps)
    np.testing.assert_allclose(steps, 0., **TOL)
    np.testing.assert_allclose(material, 0., **TOL)


def test_profile_inversion_retains_zero_and_separated_optima():
    # Two isolated hypotheses can both be plausible. The outer envelope
    # must cover both even if the local curvature at one is very large.
    score = np.full_like(rate._RATES, -20.)
    score[0], score[17] = 7., 8.
    lo, hi = rate._interval(rate._RATES, score, 8., 1.96)
    np.testing.assert_allclose(lo, 0., **TOL)
    assert hi > rate._RATES[17]


def test_full_profile_can_adjust_a_rate_despite_a_wide_interval():
    score = -.035*(rate._RATES-5.)**2
    interval, passed, _, _, _, weight, decision, _, working, _ = rate._decision(
        5., (1., 17.), 2., "adopt", True, rate._RATES, score)
    assert not passed and interval[0] < 2. < interval[1]
    assert 0 < weight < 1 and decision == "adopted"
    assert 2. < working < 5.
    # Same mode and interval endpoints. Observing a second broad region
    # of lower rates should pull the working value down.
    changed = np.maximum(score, -.1-.35*(rate._RATES-1.)**2)
    other = rate._decision(5., (1., 17.), 2., "adopt", True, rate._RATES, changed)
    assert other[-2] < working


@pytest.mark.parametrize("mode, baseline, uncovered", [
    ("veto", 2., True), ("ignore", 2., True), ("adopt", 2., False), ("adopt", 0., True)])
def test_diagnostic_only_paths(mode, baseline, uncovered):
    result = rate._decision(5., (4.5, 5.5), baseline, mode, uncovered, rate._RATES, -rate._RATES)
    assert result[6] == "kept"
    assert result[-2] == baseline  # unchanged supplied value


@pytest.mark.parametrize("baseline", [1.e-8, 2., 5., 1.e307])
def test_flat_evidence_preserves_the_start_without_a_log_round_trip(baseline):
    score = np.full_like(rate._RATES, -1700.)
    weight, working = rate._adjustment(rate._RATES, score, baseline)
    np.testing.assert_allclose(weight, .5, **TOL)
    assert working == baseline  # equal opposite terms give an exact zero shift


@pytest.mark.parametrize("baseline", [2., 5.])
@pytest.mark.parametrize("target, sharpness", [(0., .06), (2.4, .13), (6.9, 6.), (4.956, 500.)])
def test_continuous_profile_transfer_against_adaptive_integration(baseline, target, sharpness):
    # The CDF of the continuous component is symmetric in log rate.
    # Compare two independent adaptive integrals with the production quadrature.
    grid = np.unique(np.r_[rate._RATES, target])
    profile = -sharpness*(grid-target)**2
    def mass(z):
        return np.exp(np.interp(baseline*2.**z, grid, profile) - .5*z*z)
    points = np.log2(grid[1:]/baseline)
    smooth = quad(mass, -10., 10., points=points, limit=120)[0]
    first = quad(lambda z: z*mass(z), -10., 10., points=points, limit=120)[0]
    total = smooth+np.sqrt(2.*np.pi)*mass(0.)
    actual = rate._adjustment(grid, profile+1200., baseline)
    # The adaptive integral splits on all slope changes. The production
    # rule also resolves both sides of the especially narrow fourth case.
    np.testing.assert_allclose(actual, [smooth/total, baseline*2.**(first/total)], **TOL)


@pytest.mark.parametrize("baseline", [.001, .01])
def test_supported_rate_can_outweigh_an_extreme_start(baseline):
    # A factor of 512 (nine prior standard deviations) stops short of
    # this well-supported mode. Integrate in scaled log coordinates.
    grid = np.unique(np.r_[rate._RATES, 6.9])
    score = -4.*(grid-6.9)**2
    points = np.log2(grid[1:]/baseline)
    scale = max(score[1:]-.5*points**2)
    def density(z):
        return np.exp(np.interp(baseline*2.**z, grid, score) - .5*z*z - scale)
    integral = quad(density, -32., 32., points=points, limit=160)[0]
    first = quad(lambda z: z*density(z), -32., 32., points=points, limit=160)[0]
    total = np.sqrt(2.*np.pi)*density(0.)+integral
    expected = baseline*2.**(first/total)
    assert expected > 5.
    np.testing.assert_allclose(rate._adjustment(grid, score, baseline), [integral/total, expected], **TOL)


def test_transfer_counts_no_gap_between_contigs_and_replicates_across_meioses():
    raw = np.zeros((6, 4, 3))
    raw[:,:,1:] = -80.
    steps, span = _fixed_exposure(raw, [(1,0)]*4, [[0., 1.e6], [0., 2.e6]])
    np.testing.assert_allclose(steps, [0., 1.e6, 0., 2.e6], **TOL)
    np.testing.assert_allclose(span, 3.e6, **TOL)


def test_zero_rate_does_not_forget_a_temporarily_negligible_state():
    # The first stretch overwhelmingly favors one sign, the second
    # favors its opposite for longer. The other parent's sign is free.
    # At zero rate each sign is fixed. Compare the exact log mixture.
    m = 500
    raw = np.full((2, m, 3), -2000.)
    raw[:, :, 0] = 0.
    raw[1, 210:, :2] = [-2000., 0.]
    prior = np.full((m, 3, 3), -np.inf)
    prior[:, 1, 0] = 0.
    coeff, weight = rate._contrasts(raw, np.arange(2), 0, prior)
    result = rate._pair_scores(coeff, weight, np.full(m, 1500.), np.zeros(m, int),
                               np.array([0., 2.]), np.array([[.001, 0.]]), 0, 1, 2, 0.)[0]
    high, low = np.log(1.999), np.log(.001)
    expected = np.logaddexp(210*high+290*low, 210*low+290*high)-np.log(2.)
    np.testing.assert_allclose(result[0, 0, 0], expected, **TOL)
    assert np.isfinite(result).all() and result[0, 0, 1] > expected


def test_independent_parent_contrasts_supply_no_linkage():
    # One marker informs only parent A's sharing. The next informs only
    # B's, so no inheritance sign was observed at two separate positions.
    dosage = np.array([[0, 0], [0, 0], [1, 0], [0, 1]])
    ll = np.where(dosage[:, :, None] == np.arange(3), 0., -2000.)
    result = _fit(np.array([1, 1_500_001]), ll, np.array([0, 0, -1, -1]), np.array([[2, 3]]))
    assert result.estimate_cm_per_mb is None
    assert not result.gate_passed


def test_marginal_information_subtracts_unresolved_nuisance():
    # For component scores (+2,-2) and conditional information 6, the
    # log-mixture has observed information 6 - Var(score) = 2.
    score = np.array([[1., -1.], [1., -1.]])
    info = rate._information(score, np.full_like(score, 3.), np.array([.5, .5]))
    np.testing.assert_allclose(info, 2., **TOL)


def test_continuous_peak_matches_known_log_rate_shape():
    target = 4.731
    profile = np.full(len(rate._RATES), -20.)
    profile[1:] = 10. - 2.*np.log(rate._RATES[1:]/target)**2
    r, height = rate._maximum(profile)
    np.testing.assert_allclose([r, height], [target, 10.], **TOL)


def test_large_family_preserves_off_grid_signal_under_disagreement_floor():
    # Once the alternate explanation dominates both neighboring cells,
    # the mixture looks flat there. Its input still locates the vertex.
    target = 4.82
    profile = np.zeros_like(rate._RATES)
    profile[1:] = 900. - 2000.*np.log(rate._RATES[1:]/target)**2
    alternative = np.full((1, len(rate._NUISANCE)), 890.)
    table = np.broadcast_to(profile, (*alternative.shape, len(profile)))
    r, _ = rate._maximum(rate._profile(table, alternative), table=table, alternative=alternative)
    np.testing.assert_allclose(r, target, **TOL)


def test_clean_endpoint_has_same_weight_in_score_and_information():
    # Every assay would require a 1%+ tract rate if the nominally clean
    # component were dropped. All non-clean settings score identically.
    table = np.zeros((1, len(rate._NUISANCE), 3))
    table[0, :-1, :] = -8.
    table[0, -1, :] = [-.01, 0., .01]
    oracle = np.log(.9 + .1*np.exp(-8.))
    profile = rate._marginal(table)
    probability = rate._assay(table[:, :, 1], np.full((1, len(rate._NUISANCE)), -np.inf))
    np.testing.assert_allclose(profile[0, 1], oracle, **TOL)
    np.testing.assert_allclose(probability[-1], .9/np.exp(oracle), **TOL)


def test_intervening_neutral_site_preserves_linkage_or_no_linkage():
    bp = np.array([1, 23_000, 5_000_001])
    for direction in (0, 1):
        # Complementary signs are unidentifiable across the gap. With
        # the same sign on both sides the profile favors no recombination.
        dosage = np.array([[0, 0, 0], [0, 0, 0], [1, 0, direction], [0, 0, 1-direction]])
        ll = np.where(dosage[:, :, None] == np.arange(3), 0., -1800.)
        ll[:2, 1] = 0.
        fit = _fit(bp, ll, np.array([0, 0, -1, -1]), np.array([[2, 3]]))
        if direction:
            np.testing.assert_allclose(fit.estimate_cm_per_mb, 0., **TOL)
        else:
            assert fit.estimate_cm_per_mb is None
            assert fit.families[0].estimate_cm_per_mb is None
            assert fit.per_chromosome_cm_per_mb == (None,)
            assert fit.decision == "kept"
        if direction:
            assert 0. < fit.working_rate_cm_per_mb < 2.


@pytest.mark.parametrize("depth", [1080, 1120])
def test_siblings_can_rescue_an_unlikely_parental_dosage(depth):
    # The first parent's heterozygous dosage is essentially ruled out
    # by its own reads. Two offspring require ALT, the others require REF.
    from haploom.emissions import emissions

    counts = np.array([[[depth, 0]], [[1500, 0]], [[400, 0]], [[400, 0]],
                       [[200, 200]], [[200, 200]]], dtype=np.int32)
    raw = emissions(counts, independent=True)[0]
    model = FamilyModel(one_source(raw, [.25]))
    model.set_family(0, [2, 3, 4, 5])
    prior = model.slot_law(6, (0, 1), 0, 1)
    _, posterior = rate._contrasts(raw, np.arange(2, 6), 0, prior)
    # Ordered parent pair (1, 0) versus all nine reconstructed weights.
    scores = prior[0].ravel() + posterior[0, [0,1,2,1,3,4,2,4,5]]
    assert np.exp(scores[3]-np.logaddexp.reduce(scores)) > .999


@pytest.mark.parametrize("parent", [[12,0], [20,20]])
@pytest.mark.parametrize("reads", [13, 14, 20])
def test_weak_pair_power_preserves_small_positive_likelihoods(parent, reads):
    from haploom.emissions import emissions

    # Fourteen of each allele puts the smallest sign probability below
    # roundoff next to the largest, before taking the small power.
    ad = np.repeat(np.array([[reads,reads], [reads,reads], parent, [60,0]], np.int32)[:,None], 2, axis=1)
    raw = emissions(ad, independent=True)[0]
    model = FamilyModel(one_source(raw, np.full(2, .5)))
    model.set_family(0, [0,1])
    prior = model.slot_law(4, (2,3), 0, 2)
    coeff, post = rate._contrasts(raw, np.arange(2), 0, prior)
    delta = np.array([0., 10_000.])
    unresolved = np.exp(-.001)*1.001
    rates = np.array([0., 5.])
    table, support = rate._pair_scores(coeff, post, delta, np.zeros(2, int), rates,
                                       np.array([[1.e-6, 0.]]), 0, 1, 2, unresolved)
    exact = [_direct(np.exp(prior[s]), np.exp(raw[:2,s]), (0,1), unresolved) for s in range(2)]
    np.testing.assert_allclose(support[0], np.var(exact, axis=1).sum(), **TOL)
    expected = [_enumerated(exact, delta, r, 1.e-6, 0.) for r in rates]
    np.testing.assert_allclose(table[0,0], expected, **TOL)
