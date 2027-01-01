"""Read overlap is a property of measurement, separate from pedigree and genotype."""

from dataclasses import replace
from math import exp
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import hypergeom

from haploom import library_overlap as overlap, local
from haploom.dosages import cohort
from haploom.evidence import _MarkerBasis
from haploom.local_copy import copying, fit_frequency
from haploom.local_release import release
from haploom.observation_law import pilot_scores
from tests.haploom.test_local_release import _block, _tied


def _close(actual, expected):
    # Allows different reduction orders and the fitted frequency tolerance.
    np.testing.assert_allclose(actual, expected, rtol=2.e-8, atol=2.e-9)


def _axis(weights, groups):
    n = len(weights)
    return overlap.LibraryEvidence(np.arange(n), np.asarray(groups), np.asarray(weights, float), 2048, 1, 0, 0.)


@pytest.mark.parametrize("d,e,a", [(1, 1, 1), (2, 2, 2), (3, 5, 5), (11, 16, 17), (72, 88, 20)])
def test_agreement_is_normalized_under_independent_sampling_at_fixed_depth(d, e, a):
    p = hypergeom(d+e, a, d)
    left, right = p.support()
    k = np.arange(left, right+1)
    values = np.array([overlap._agreement(int(x), d, e, a, 5.) for x in k])
    _close(p.pmf(k) @ np.exp(values), 1.)
    # This table's maximum possible gain is log(3/2), even for one
    # exactly balanced pair. A zero discrepancy is finite evidence.
    if d == e == a == 2:
        assert 1. < exp(values[1]) < 1.5


def test_probe_collision_does_not_collapse_a_chromosome_or_lose_missing_masks():
    size = 2503
    markers = overlap.anchors(size)
    skipped = np.setdiff1d(np.arange(size), markers)
    ad = np.ones((5, size, 2), np.int32)
    ad[1, skipped[0]] = (0, 2)
    ad[2, skipped[-1]] = (-1, 2)
    ad[3, skipped[-1]] = (0, 2)
    rows, _ = overlap.representatives(len(ad), (ad[:, :1000], ad[:, 1000:]))
    np.testing.assert_array_equal(rows, [0, 1, 2, 3, 0])


def test_priced_pairs_keep_distinct_depth_peers_after_their_ad_separates():
    # Rows 0 and 1 match at the same depths as many distinct profiles.
    # A split of the other strong cluster leaves one repeated class.
    data = np.zeros((9, 110, 2), np.int32)
    data[:6, :, 0] = 5
    for j in range(2, 6):
        data[j, j] = [4, 1]
    data[6:] = [2, 3]
    data[6, -1] = [-1, 2]
    source, identical = overlap.representatives(9, np.array_split(data, 7, axis=1))
    np.testing.assert_array_equal(source, [0, 1, 2, 3, 4, 5, 6, 7, 7])
    np.testing.assert_array_equal(identical, [0, 0, 2, 3, 4, 5, 6, 7, 7])


def test_no_common_reads_independent_technical_draws_and_mixed_sharing():
    rng = np.random.default_rng(348471)
    l = 2048
    bp = np.arange(l)*500
    d = rng.poisson(5., (5, l))
    p = np.linspace(.1, .9, l)
    def sample(depth):
        a = rng.binomial(depth, p)
        return np.stack((a, depth-a), axis=2).astype(np.int32)
    x = sample(d)
    fresh = sample(d)
    # Force the same total depth at every site, with independent allele noise.
    independent = overlap.measure(np.concatenate([x, fresh]), bp)
    _close(independent.weight, 1.)
    assert independent.supported_pairs == 0
    # Same chromosome with missing and linked markers. No sample names.
    y = sample(rng.poisson(5., d.shape))
    rho = np.array([.5, .75, .9, .99, 0.])[:, None, None]
    z = rng.binomial(x, rho)+rng.binomial(y, 1.-rho)
    joint = np.concatenate([x, z]).astype(np.int32)
    joint[:, ::23] = -1
    curve = SimpleNamespace(upper_bp=np.array([600]), weights=np.full((10, 1), .12))
    result = overlap.measure(joint, bp, curve)
    np.testing.assert_array_equal(result.component[:5] == result.component[5:], [True]*4+[False])
    # Finite sample uncertainty on the collision moments, on the mass scale.
    np.testing.assert_allclose(result.weight[:5]+result.weight[5:], 2./(1.+rho.ravel()), rtol=.05, atol=.02)
    other = overlap.measure(joint[::-1, ::-1, ::-1], bp, curve)
    _close(result.weight[::-1], other.weight)


def test_nonnegative_precision_nested_unequal_overlap_and_bridge():
    c = np.array([[8., 4., 1.], [4., 7., 3.], [1., 3., 6.]])
    i, j = np.tril_indices(len(c), -1)
    edges = np.column_stack((i, j, c[i, j], np.full(len(i), np.inf)))
    w, _, _, _, _ = overlap._balance(c.diagonal().copy(), edges, np.zeros(3))
    _close(w, np.linalg.solve(c, c.diagonal()))
    # Shared halves. Removing the central individual leaves two
    # independent flanks, with no invented correlation between them.
    edges = np.array([[1., 0., 5., np.inf], [2., 1., 5., np.inf]])
    w, _, _, _, _ = overlap._balance(np.full(3, 10.), edges, np.zeros(3))
    _close(w, [1., 0., 1.])
    w, _, _, _, _ = overlap._balance(np.array([1., 4.]), np.array([[1., 0., 1., np.inf]]), np.zeros(2))
    _close(w, [0., 1.])


def test_background_and_marker_law_omit_the_measurement_group():
    rng = np.random.default_rng(77121)
    law = rng.normal(size=(8, 9, 3))
    seen = rng.random(law.shape[:2]) > .25
    p = _axis([.6, .8, .55, .62, 1., 1., 1., .5], [1, 0, 1, 0, 4, 5, 6, 1])
    full, omit = cohort(law, seen, p.weight, leave_one_out=True, components=p.component)
    basis = _MarkerBasis(law, law, None, rng.normal(size=seen.shape), np.ones(len(law)), .08, p)
    gl, _ = basis.apply(full, omit)
    for i in range(len(law)):
        take = p.component != p.component[i]
        fit, _ = cohort(law[take], seen[take], p.weight[take])
        _close(omit[i], fit)
        # Independent adaptive quadrature of the conditional mixture
        # after deleting every source of the recipient's evidence.
        votes = basis.comparisons(full)[2, take]
        def f(t):
            a = np.sin(t)**2
            return np.prod(((1.-a) + a*np.exp(-votes))**p.weight[take]) * (2./np.pi)
        num = quad(lambda t: np.sin(t)**2*f(t), 0., np.pi/2)[0]
        den = (1.-basis.incidence)/basis.incidence+quad(f, 0., np.pi/2)[0]
        clean = np.exp(law[i, 2])
        # A uniform read nuisance has mass exp(-scale).
        expected = (1.-num/den)*clean + num/den*np.exp(-basis.scale[i, 2])
        actual = np.exp(gl[i, 2])
        _close(actual/actual.sum(), expected/expected.sum())


def test_connected_reads_never_cross_a_validation_fold():
    depth = np.arange(36).reshape(9, 4)+1
    depth[2] = depth[0, ::-1]
    p = _axis([.7, .7, .8, .8, 1., 1., 1., 1., 1.], [0, 0, 2, 2, 4, 5, 6, 7, 8])
    obs = depth > 0
    train, held = local._holdout(depth, obs, p)
    assert not set(p.component[train]) & set(p.component[held])
    assert sum(i in held for i in range(4)) in (0, 4)
    assert local._holdout(depth[:4], obs[:4], p.subset(slice(4))) is None


def test_power_is_outside_the_hmm_and_inside_every_pooled_tally():
    raw = _block([[0, 1, 2, 1], [2, 2, 1, 0], [1, 0, 1, 2]], gaps=np.array([0., .008, .007]))
    panel = np.array([[0, 0, 1, 1], [0, 1, 0, 0], [1, 1, 1, 0]], np.int8)
    frequency = [.2, .5, .3]
    weights = np.array([.6, .7, 1.])
    block = replace(raw, precision=_axis(weights, [0, 0, 2]))
    def one(b):
        return copying(b, panel, frequency, .04, details=True, bit_log_odds=2.*panel-1.,
                       calibration=True, separation=True)
    parts = [one(local._libraries(raw, [i])) for i in range(3)]
    reference = one(raw)
    observed = one(block)
    _close(observed.log_likelihood, weights @ reference.sample_log_likelihood)
    for name in ("copies", "carrier", "unknown_probability", "soft_known", "soft_unexplained"):
        _close(getattr(observed, name), getattr(reference, name))
    for name in ("draws", "row_log_likelihood", "row_loss"):
        _close(getattr(observed, name), sum(w*getattr(part, name) for w, part in zip(weights, parts)))
    result = fit_frequency(block, panel, .04)
    posterior = copying(block, panel, result.frequency, .04)
    fitted = posterior.draws+.5
    # This is the solver's declared absolute fixed-point residual (1e-7),
    # not a comparison of two calculations at a common frequency.
    assert result.converged
    np.testing.assert_allclose(result.frequency, fitted/fitted.sum(), rtol=1.e-8, atol=1.e-7)
    args = raw.log_gl, raw.background, raw.observed, reference.soft_known, reference.soft_unexplained
    check = pilot_scores(*args, weights=weights)
    single = [pilot_scores(*(x[i:i+1] for x in args)) for i in range(3)]
    for name in ("profile", "slope"):
        _close(getattr(check, name), sum(w*getattr(part, name) for w, part in zip(weights, single)))


def test_one_readout_cannot_supply_a_second_effective_witness():
    block = _block([[0, 0], [0, 0]])
    panel = _tied([[0, 0]])
    dependent = replace(block, precision=_axis([.55, .55], [0, 0]))
    folded = release(dependent, panel, 0.)
    _close(folded.supporters, 1.1)
    _close(folded.copies, 2.2)
    np.testing.assert_array_equal(folded.calls, [[-1, -1]])
    np.testing.assert_array_equal(release(block, panel, 0.).calls, [[0, 0]])

def test_overlap_price_uses_only_each_incident_depth_envelope():
    # The first row risks half of its evidence and the second risks all.
    # The third, unrelated library cannot increase the cost of that pair.
    d = np.array([20., 10., 500.])
    potential = np.array([10., 10., 5000.])
    score = np.log(25.)
    edges = np.array([[1., 0., 10., score]])
    w, group, n, _, _ = overlap._balance(d, edges, potential)
    assert n == 1 and group[0] == group[1] != group[2]
    c = 10.*(1.-1./(4.*overlap._LOSS_BUDGET*25.))
    matrix = np.diag(d)
    matrix[0, 1] = matrix[1, 0] = c
    _close(w, np.linalg.solve(matrix, d))


def test_uneven_repetition_keeps_observations_but_cannot_create_founders(tmp_path):
    from haploom import local_stage, quality, quality_store, records
    from haploom.local_blocks import partition
    from haploom.resources import NodeBudget, _workload
    from haploom.variants import VariantBlock

    rng = np.random.default_rng(32839)
    n, length = 20, 44
    positions = np.arange(1, length+1)*110
    panel = rng.integers(0, 2, size=(3, length))
    dosage = panel[rng.integers(0, 3, size=(n, 2))].sum(1)
    total = rng.poisson(4., (n, length))
    alt = rng.binomial(total, .02+.48*dosage)
    ad = np.stack([total-alt, alt], axis=2).astype(np.int32)
    ad[7, 3] = [-1, 1]
    node = NodeBudget.application(2, "1GiB")

    def run(label, rows):
        source = tmp_path/label
        samples = tuple(f"column{x}" for x in range(len(rows)))
        data = VariantBlock("x", samples, positions, "A"*length, "C"*length, ad[rows],
                            None, np.diff(positions)*1.e-8, np.diff(positions))
        with records.observation_writer(source, label) as writer:
            writer.append(data)
            writer.finish()
        options = quality.switches(dict(site_filter="off", read_calibration=False))
        path = tmp_path/(label+".assessment")
        with records.observation_reader(source, label) as reader:
            with _workload(node, 2, node.capacity, 30) as client:
                fit = quality.analyze(reader, client, options, None)
            quality_store.write_assessment(path, label, fit)
            q = quality_store.read_assessment(path, label)
            assert q.samples == samples
            np.testing.assert_array_equal(q.precision.source, rows)
            np.testing.assert_array_equal(q.tile(reader, 0, length).ad, ad[rows])
            _close(q.precision.allocation.sum(), n)
            # Raw sample counts include all repeated identifiers.
            measured = np.all(ad[rows] >= 0, axis=2) & (total[rows] > 0)
            np.testing.assert_array_equal(q.input_totals[1], measured.sum(0))
            spans = partition(q.intervals_morgans, q.discovery, q.information)
            def load(i):
                return local_stage._projection(q, reader, q.intervals_morgans, *spans[i], map, None)
            return q, local._contig(spans, load, .002, None, map)

    q0, base = run("original", np.arange(n))
    ids = np.r_[np.arange(n), 4, 4, 7, 9, 17]
    q1, copied = run("repeated", ids)
    np.testing.assert_array_equal(q0.discovery, q1.discovery)
    _close(q0.depth, q1.depth)
    _close(q0.information, q1.information)
    _close(q0.frequencies, q1.frequencies)
    _close(base.mass, copied.mass)
    assert len(base.blocks) == len(copied.blocks) > 0
    for original, duplicate in zip(base.blocks, copied.blocks, strict=True):
        np.testing.assert_array_equal(original.indices, duplicate.indices)
        for name in ("initial", "selected"):
            a, b = getattr(original, name), getattr(duplicate, name)
            np.testing.assert_array_equal(a.calls, b.calls)
            np.testing.assert_array_equal(a.unknown_slots[ids], b.unknown_slots)
            _close(a.alt_probability, b.alt_probability)
            _close(a.search.candidates[0].objective, b.search.candidates[0].objective)

def test_fixed_unequal_depth_and_error_cannot_supply_evidence_via_a_mean_shift():
    # The only tables with both alleles available have support size two.
    # Nearly independent expected counts at error .001 and .02 used to
    # supply 13 nats and remove 99.7% of the first measurement.
    x, y = np.repeat([[0, 0], [0, 1], [0, 2], [1, 0]], [1965, 80, 1, 2], axis=0).T
    ad = np.array([[1-x, x], [2-y, y]], np.int32).transpose(0, 2, 1)
    bp = np.arange(2048)+1
    for raw in (ad, ad[::-1], ad[:, :, ::-1]):
        result = overlap.measure(raw, bp)
        assert result.supported_pairs == 0
        _close(result.weight, 1.)


@pytest.mark.parametrize("d,e,a", [(2, 6, 3), (5, 2, 2), (9, 12, 8), (34, 75, 95), (998, 1000, 998)])
def test_conditional_evidence_cannot_gain_on_independent_unequal_allele_odds(d,e,a):
    from scipy.special import logsumexp, softmax

    law = hypergeom(d+e, a, d)
    lo, hi = law.support()
    x = np.arange(lo, hi+1)
    base = law.logpmf(x)
    for odds in (.125, 2., 1.e7):
        terms = np.array([overlap._agreement(int(v), d, e, a, odds) for v in x])
        _close(terms, [overlap._agreement(d-int(v), d, e, d+e-a, odds) for v in x])
        _close(terms, [overlap._agreement(a-int(v), e, d, a, odds) for v in x])
        _close(softmax(base+terms) @ x, law.mean())
        for shift in (-12., -2., -.1, 0., .1, 2., 12.):
            # All conditional nulls are exponential tilts of the central law.
            # Independent log-gamma sums lose a few decimals at high depth.
            normal = logsumexp(base+shift*x)
            assert logsumexp(base+shift*x+terms) <= normal+1.e-8


def test_prediction_drops_entire_sign_group_including_own_exact_alias():
    from haploom.emissions import ReadFit, ReadLaw
    from haploom.evidence import Assessment

    def prediction(counts, axis):
        n = len(counts)
        law = ReadLaw("shared", np.full(n, .02), np.full(n, .2), 0., np.full(n, .5))
        fit = ReadFit((law,), np.ones(1), np.array([.5]), {})
        # Exercise the public predictor on its actual fields, including the
        # separate empirical dosage prior and shared direction evidence.
        obj = SimpleNamespace(clean=np.ones(n), fit=fit, precision=axis)
        return np.exp(Assessment.predict(obj, np.array(counts, np.int32)[:, None]))[:, 0]

    one = prediction([[3,1]], None)
    copies = overlap.expand(_axis([1.], [0]), np.array([0, 0]))
    _close(prediction([[3,1], [3,1]], copies), one[[0, 0]])
    _close(one[0, 1], .0544/(.0544+.98**3*.02+.98*.02**3))
    others = [[3,1], [2,5], [7,3]]
    reference = prediction(others, None)
    expanded = overlap.expand(_axis([1., 1., 1.], [0,1,2]), np.array([0,1,2,0]))
    _close(prediction(others+others[:1], expanded), reference[[0,1,2,0]])
    weighted = _axis([.6, .7, 1.], [0, 0, 2])
    first = prediction(others, weighted)
    second = prediction([[3,1], [20,1], [7,3]], weighted)
    _close(first[0], second[0])
    assert abs(first[2, 1]-second[2, 1]) > 1.e-4
