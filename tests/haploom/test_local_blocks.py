"""Discovery coordinates, exact search-domain checks and reversible presentation."""

from itertools import combinations, pairwise

import numpy as np
import pytest

from haploom.local import LocalBlock
from haploom.local_blocks import MAX_SITES, _cuts, partition, prepare_block, project

# More than enough for changes of reduction order and well below any effect
# on distances, dose predictions, or the cost of one additional block.
_TOL = dict(rtol=1e-8, atol=1e-9)


def test_pilot_selection_is_independent_of_inactive_rows():
    from haploom import local

    n, length = 320, 16_000
    observed = np.broadcast_to((np.arange(n) < n//2)[:, None], (n, length))
    sites = np.ones(length, bool)
    bp = np.arange(1, length+1)
    gaps = np.zeros(length-1)
    information = np.full(length, .5)
    spans = partition(gaps, sites, information)
    positions = [(int(bp[a])+int(bp[b-1]))//2 for a,b in spans]
    expected = local._pilot_selection({"chr2": positions})["chr2"]
    assert len(expected) == len(spans) == 20
    selected = []

    def record(fn, indices):
        selected.extend(indices)
        return map(fn, indices)

    shape = (n, length, 3)
    # Identical observed depth profiles leave no independent test split.
    result = local.pilot(np.broadcast_to(0., shape), np.broadcast_to(1/3, shape),
                         observed, gaps, sites, information, depth=observed,
                         bp=bp, contig="chr2", map_blocks=record)
    assert tuple(selected) == expected
    assert not result.estimated


def _partitions(n, minimum, maximum):
    for count in range((n+maximum-1)//maximum, n//minimum+1):
        for cuts in combinations(range(minimum, n-minimum+1), count-1):
            edges = (0, *cuts, n)
            if all(minimum <= b-a <= maximum for a, b in pairwise(edges)):
                yield edges


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("n", [15, 18])
def test_optimal_cuts_against_exhaustive_partitions(mirror, n):
    """All admissible tiny partitions, including expiration of the old best start."""
    rng = np.random.default_rng(n)
    gaps = rng.choice([0., .02, .4, .7, 3.], n-1)
    info = rng.choice([0., .3, .5, .9], n)
    if mirror:
        gaps += gaps[::-1].copy()
        info += info[::-1].copy()
    minimum, maximum, target = 3, 8, 3.
    cuts = _cuts(np.r_[0., gaps.cumsum()], np.r_[0., info.cumsum()],
                 target, minimum, maximum, mirror)
    candidates = [e for e in _partitions(n, minimum, maximum)
                  if not mirror or tuple(n-v for v in reversed(e)) == e]

    def loss(edges):
        # Independently rationalize the integrated pair cost and normalize
        # its derivative at one pitch. Enumerate the complete candidate set.
        def charge(u):
            return u**2 / ((np.hypot(1., u)+1.)*(1.-1./np.sqrt(2.)))

        def half_gap(index):
            u = gaps[index]/2 if 0 <= index < len(gaps) else 0.
            return u / np.hypot(1., u)

        return sum(1. + charge(np.sum(gaps[a:b-1])+half_gap(a-1)+half_gap(b-1)) +
                   max(0., target-np.sum(info[a:b])) for a, b in pairwise(edges))

    actual = (0, *cuts, n)
    assert actual in candidates
    optimum = min(map(loss, candidates))
    np.testing.assert_allclose(loss(actual), optimum, **_TOL)

    def imbalance(edges):
        return sum((b-a)**2 for a, b in pairwise(edges))

    equivalent = [edges for edges in candidates if abs(loss(edges)-optimum) <= 1.e-8]
    assert imbalance(actual) == min(map(imbalance, equivalent))


def test_informative_uniform_map_targets_one_quarter_centimorgan():
    # Four well-supported spans over one cM. The end markers lie half
    # a spacing inside their boundaries. No resources enter the choice.
    n = 1000
    spans = partition(np.full(n-1, 1.e-5), np.ones(n, bool), np.full(n, .5))
    assert tuple(b-a for a, b in spans) == (250,)*4


@pytest.mark.parametrize("target_cm, expected", [(None, 4), (.1, 10), (.25, 4)])
def test_discovery_and_strict_pilot_use_the_same_block_target(target_cm, expected):
    from haploom import local
    from haploom.scenario import discovery_morgans

    m = 1000
    samples = 3
    gaps = np.full(m-1, 1.e-5)
    active = np.ones(m, bool)
    info = np.full(m, .5)
    seen = np.ones((samples, m), bool)
    gl = np.zeros((samples, m, 3))
    inputs = gl, np.full_like(gl, 1./3), seen, gaps, active, info
    geometry = dict(depth=seen.astype(int), bp=np.arange(1, m+1))
    if target_cm is not None:
        geometry.update(target_cm=target_cm)
    visited = []

    def observe(fn, indices):
        visited.extend(indices)
        return map(fn, indices)

    local.pilot(*inputs, **geometry, map_blocks=observe)
    assert sorted(visited) == list(range(expected))
    called = local.discover(*inputs, outlier=.01, **geometry)
    assert [len(x.indices) for x in called.blocks] == [m//expected]*expected
    # The actual map length uses only the interior gaps.
    np.testing.assert_allclose([x.span_cm for x in called.blocks], .001*(m//expected-1),
                               rtol=1e-8, atol=1e-10)
    # Uninformative gaps and a plateau must respect the same site bounds.
    for distance in (.1, 0.):
        length = 1616
        blocks = partition(np.full(length-1, distance), np.ones(length, bool),
                           np.ones(length), target_morgans=discovery_morgans(target_cm or .25))
        assert all(4 <= b-a <= 800 for a, b in blocks)
        assert sum(b-a for a, b in blocks) == length


def test_marker_density_alone_does_not_split_a_supported_span():
    # One pitch with complete dosage support. Doubling marker density
    # while keeping the map and total information fixed used to create
    # an extra boundary inside a well-supported chromosome segment.
    for n in (400, 800):
        gaps = np.full(n-1, .0025/(n-1))
        spans = partition(gaps, np.ones(n, bool), np.full(n, 120./n))
        assert spans == ((0, n),)


@pytest.mark.parametrize("pitch", [.001, .0025])
def test_information_can_decide_the_same_cuts_for_different_pitches(pitch):
    # The public pitch is a distance target. In this low-information
    # stretch each block needs about 500 markers for a supported fit.
    n = 5000
    spans = partition(np.full(n-1, 5e-5), np.ones(n, bool), np.full(n, .05),
                      target_morgans=pitch)
    assert [b-a for a, b in spans] == [500]*10


def test_one_morgan_sparse_cross_accumulates_information_before_splitting():
    # With 0.4 nats per site a 64-site interval supplies 25.6 nats. The
    # all-pairs quadratic charge previously produced 80 blocks of width 20
    # and a sharp loss of held-out dosage accuracy on the sparse cross.
    n = 1600
    spans = partition(np.full(n-1, 1./(n-1)), np.ones(n, bool), np.full(n, .4))
    assert [b-a for a, b in spans] == [64]*25


def test_deserts_and_information_tradeoff():
    # Each island alone can meet the information target in the dense case.
    gaps = np.diff(np.repeat([0., .0075, .015], 32))
    all_sites = np.ones(96, bool)
    assert partition(gaps, all_sites, np.ones(96)) == ((0, 32), (32, 64), (64, 96))
    assert partition(gaps, all_sites, np.zeros(96)) == ((0, 96),)
    # A tiny island between deserts joins across the shorter gap. An isolated
    # two-marker block would match very few distinct founder configurations.
    gaps = np.diff(np.repeat([0., .06, .157], [32, 2, 32]))
    assert partition(gaps, all_sites[:66], np.ones(66)) == ((0, 34), (34, 66))
    assert partition(gaps[::-1], all_sites[:66], np.ones(66)) == ((0, 32), (32, 66))


def test_real_site_support_handles_fixed_genotypes_and_missing_depth_across_tiles():
    from haploom.evidence import discovery_support, site_support

    # Fixed heterozygotes and monomorphs pass depth but give no evidence
    # of segregation. A missing component cannot turn into a homozygote.
    ad = np.zeros((6, 9, 2), np.int32)
    ad[:, 0] = [10, 0]
    ad[:, 1] = [5, 5]
    ad[:, 2] = [0, 10]
    ad[:3, 4] = [10, 0]
    ad[3:, 4] = [0, 10]
    ad[:, 5] = [-1, 3]
    ad[:, 6] = [1, 1]
    ad[:, 7] = [1, 0]
    clean = np.array([1., 1., 1., 1., 1., 0.])
    gaps = np.array([0., 0., .001, .002, .002, .001, 0., 0.])
    for width in (3, 9):
        parts = [site_support(ad[:, j:j+width], None, clean, clean.sum()) for j in range(0, 9, width)]
        depth = np.concatenate([p[0] for p in parts])
        score = np.concatenate([p[1] for p in parts])
        use, info = discovery_support(depth, score)
        assert np.flatnonzero(use).tolist() == [0, 1, 2, 4, 6, 7]
        np.testing.assert_allclose(np.delete(info, 4), 0., **_TOL)
        assert info[4] > .6
        spans = partition(gaps, use, info)
        assert spans == ((0, 9),)
        _, projected = project(gaps, use, *spans[0])
        np.testing.assert_allclose(projected, [0., 0., .003, .003, 0.], **_TOL)


@pytest.mark.parametrize(("length", "widths"), [(805, (268, 269, 268)), (1200, (600, 600))])
def test_balanced_plateau(length, widths):
    spans = partition(np.zeros(length-1), np.ones(length, bool), np.full(length, .3))
    assert tuple(b-a for a, b in spans) == widths
    assert max(widths) <= MAX_SITES


def test_nearest_block_and_unassignable_midpoint():
    gaps = np.diff(np.r_[np.zeros(30), .002, .01, .018, np.full(30, .02)])
    use = np.ones(63, bool)
    use[30:33] = False
    info = np.ones(63)
    assert partition(gaps, use, info) == ((0, 31), (31, 32), (32, 63))
    assert partition(gaps, ~np.ones(63, bool), info) == ((0, 63),)
    assert partition(np.empty(0), use[:0], info[:0]) == ()
    a, d = project(gaps, use, 31, 32)
    assert not len(a) and not len(d)


def test_tied_plateau_split_survives_a_reduction_across_uncovered_sites():
    # A 5+6 or 6+5 split has the same setup, information, span and width
    # charges. The shorter interval has four off-mask intermediate sites.
    gaps = np.array([.01, .01, 0., 0., 0., 0., 0., .004, .00001, .00003, .001, .0002, .00076, .004])
    use = np.ones(len(gaps)+1, bool)
    use[9:13] = False
    info = np.linspace(.2, .9, len(use))
    # Isolate the width tie on this deliberately tiny fixture. Normal
    # evidence requirements now correctly retain one block here.
    assert partition(gaps, use, info) == ((0, len(use)),)
    spans = partition(gaps, use, info, min_information_nats=0.)
    assert sorted(use[a:b].sum() for a, b in spans) == [5, 6]
    reverse = partition(gaps[::-1], use[::-1], info[::-1], min_information_nats=0.)
    assert spans == tuple((len(use)-b, len(use)-a) for a, b in reversed(reverse))


@pytest.mark.parametrize("size", [1, 63, 1000, 3093])
def test_every_retained_site_once_under_reflection_and_storage_cuts(size):
    rng = np.random.default_rng(213)
    gaps = rng.choice([0., .00001, .0002, .003, .02], size-1)
    use = rng.uniform(size=size) > .35
    info = rng.uniform(size=size)
    spans = partition(gaps, use, info)
    reflected = partition(gaps[::-1], use[::-1], info[::-1])
    assert spans == tuple((size-b, size-a) for a, b in reversed(reflected))
    assert spans[0][0] == 0 and spans[-1][1] == size
    assert all(a < b and use[a:b].sum() <= MAX_SITES for a, b in spans)
    assert all(b == c for (_, b), (c, _) in pairwise(spans))
    # A neutral stretch may cross a storage cut. Its distances accumulate
    # exactly once between the two informative observations.
    for width in (7, 51):
        positions = np.r_[0., gaps.cumsum()]
        stored = np.concatenate(np.array_split(positions, np.arange(width, size, width)))
        assert partition(np.diff(stored), use, info) == spans
        for a, b in spans:
            at, delta = project(gaps, use, a, b)
            assert np.array_equal(at, np.arange(a, b)[use[a:b]])
            np.testing.assert_allclose(delta, np.diff(stored[at]), **_TOL)


def _block():
    # A perfectly balanced column, a fixed heterozygote, a monomorph,
    # a cell with no coverage and an inactive sample. The arbitrary GL
    # underneath a missing observation must not determine the coding.
    observed = np.ones((5, 5), bool)
    observed[4] = False
    observed[2, 3] = False
    gl = np.array([[[0., -5., -8.], [-5., 0., -5.], [0., -3., -7.],
                    [-4., -2., 0.], [-6., 0., -1.]]]*5)
    gl[2:4, 0] = gl[0, 0, ::-1]
    gl[3, 3] = [0., -2., -6.]
    gl[~observed] = [-3., -5., 0.]
    bg = np.broadcast_to([.2, .3, .5], gl.shape).copy()
    bg[:, 1] = [.1, .8, .1]
    return LocalBlock(gl, bg, observed, np.array([.001, 0., .003, .002]))


def test_prepare_and_restore_projected_axes():
    raw = _block()
    prepared, p = prepare_block(raw, swapped=np.array([1, 0, 0, 1, 1], bool))
    assert p.samples(p.active).tolist() == [True, True, True, True, False]
    assert p.sites(p.unoriented).tolist() == [False, True, False, False, False]
    assert p.sites(p.balanced).tolist() == [True, True, False, False, False]
    np.testing.assert_allclose(prepared.log_gl[~prepared.observed], 0., **_TOL)
    assert np.array_equal(p.samples(p.sites(prepared.observed)), raw.observed)
    np.testing.assert_allclose(p.samples(p.alleles(prepared.background[:, :, 2] +
                                                 .5*prepared.background[:, :, 1])),
                               raw.background[:, :, 2] + .5*raw.background[:, :, 1], **_TOL)
    missing = np.full((2, 5), -1, np.int8)
    assert np.array_equal(p.alleles(missing), missing)
    assert np.array_equal(raw.log_gl[~raw.observed],
                          _block().log_gl[~raw.observed])  # Untouched input.


def test_allele_exchange_reversal_and_permutation_preserve_canonical_evidence():
    raw = _block()
    perm = np.array([3, 1, 4, 2, 0])
    flip = np.array([1, 0, 1, 1, 0], bool)
    swapped = np.array([0, 1, 0, 0, 1], bool)

    def recode(cube):
        return np.where(flip[None, :, None], cube[:, :, ::-1], cube)[perm, ::-1]

    twin = LocalBlock(recode(raw.log_gl), recode(raw.background),
                      raw.observed[perm, ::-1], raw.gaps[::-1])
    a, pa = prepare_block(raw, swapped=swapped)
    b, pb = prepare_block(twin, swapped=(swapped ^ flip)[::-1])
    np.testing.assert_allclose(a.log_gl, b.log_gl, **_TOL)
    np.testing.assert_allclose(a.background, b.background, **_TOL)
    np.testing.assert_allclose(a.gaps, b.gaps, **_TOL)
    assert np.array_equal(a.observed, b.observed)
    assert np.array_equal(pa.active, pb.active)
    calls = np.array([[1, -1, 1, 0, 1], [0, -1, 0, 0, 1]], np.int8)
    expected = pa.alleles(calls)
    exchanged = pb.alleles(calls)[:, ::-1]
    assert np.array_equal(exchanged, np.where(flip & (expected >= 0), 1-expected, expected))


def test_equal_map_and_site_totals_preserve_direction_of_joint_evidence():
    gl = np.empty((3, 4, 3))
    gl[:] = [0., -4., -8.]
    gl[[0, 0, 1, 2], np.arange(4)] = [-8., -4., 0.]
    bg = np.full_like(gl, 1/3)
    seen = np.ones(gl.shape[:2], bool)
    gaps = np.zeros(3)
    a, _ = prepare_block(LocalBlock(gl, bg, seen, gaps))
    b, _ = prepare_block(LocalBlock(gl[::-1, ::-1], bg, seen, gaps))
    np.testing.assert_allclose(a.log_gl, b.log_gl, **_TOL)


def test_sample_order_cannot_break_balanced_ties_or_hide_finite_log_odds():
    raw = _block()
    raw.log_gl[:, 4] = [-1200., 0., -1220.]
    twin = LocalBlock(raw.log_gl[::-1], raw.background[::-1], raw.observed[::-1], raw.gaps)
    a, pa = prepare_block(raw)
    b, pb = prepare_block(twin)
    np.testing.assert_allclose(a.log_gl, b.log_gl, **_TOL)
    assert np.array_equal(pa.balanced, pb.balanced)
    assert pa.sites(pa.unoriented).tolist() == [False, True, False, False, False]


@pytest.mark.parametrize("prefix", [1, 7, 41, None])
@pytest.mark.parametrize("reverse", [False, True])
def test_order_matches_full_rows_with_late_and_persistent_ties(prefix, reverse):
    n, width = 7, 41
    gl = np.broadcast_to([0., -3., -5.], (n, width, 3)).copy()
    bg = np.full_like(gl, 1/3)
    seen = np.ones((n, width), bool)
    gaps = np.linspace(.001, .002, width-1)
    if prefix is not None:
        gl[:, prefix-1, 2] -= [1, 5, 3, 2, 0, 4, 6]
    # Ordered rows compared in full, with an exact tie retaining input
    # order. Here the only differing keys are integer-valued by design.
    expected = sorted(range(n), key=lambda i: tuple(gl[i].ravel()))
    step = -1 if reverse else 1
    _, p = prepare_block(LocalBlock(gl[:, ::step], bg, seen, gaps[::step]))
    assert p.sample_index.tolist() == expected
    assert p.site_index.tolist() == np.arange(width)[::step].tolist()
