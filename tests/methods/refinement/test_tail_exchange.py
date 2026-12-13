"""Tail exchange: the boundary identity against dense transfer matrices, the read-pair site terms and the
acceptance rule (docs/methods/founder_refinement.md#tail-exchange)."""

import itertools
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.assembly.parameters import AssemblyParameters
from haplotype_reconstruction.science.assembly.tail_exchange import (
    IMPOSSIBLE,
    candidate_price,
    choose_exchange,
    exchange_tails,
    ordered_code,
    tail_gains,
)
from haplotype_reconstruction.science.painting.read_pairs import ORDERED_CODES, ordered_pair_terms

# Continuous comparisons: both sides sum a few thousand products in float64, in different orders (the kernel rescales
# per site and joins two messages; the reference multiplies dense transfer matrices). 1e-9 relative with 1e-9 absolute
# is far above that rounding and far below any gain the move acts on (the acceptance quantum is about 2e-3 nats).
RTOL = 1e-9
ATOL = 1e-9


def _problem(seed, founders=3, blocks=4, block_sites=3, samples=5, classes=3, scale=1.0, cost=(0.5, 3.0)):
    rng = np.random.default_rng(seed)
    sites = blocks * block_sites
    alleles = rng.integers(0, 2, (founders, sites)).astype(np.int16)
    alleles[0, 2] = -2      # an uncalled allele of prepared row 0
    alleles[1, 2] = -2      # the same prepared row copied by a second founder: one latent allele
    alleles[2, 7] = -3
    offsets = np.arange(0, sites + 1, block_sites, dtype=np.int64)
    active = rng.random((samples, sites)) < 0.8
    active[3] = False                                   # a sample without evidence
    costs = rng.uniform(*cost, (samples, sites)).astype(np.float32)
    costs[2, 5] = np.inf                                # a site no founder switch may enter
    terms = rng.normal(0.0, scale, (samples, sites, ORDERED_CODES, classes))
    raw = rng.random((samples, sites, classes, classes)) + 0.05
    edges = np.log(raw / raw.sum(axis=3, keepdims=True))
    law = rng.random((samples, classes)) + 0.1
    initial = np.log(law / law.sum(axis=1, keepdims=True))
    bypass = np.zeros(samples, dtype=bool)
    bypass[4] = True                                    # one class: only terms[..., 0] is read
    site_laws = rng.dirichlet(np.ones(classes), (samples, sites))
    return alleles, offsets, active, costs, terms, edges, initial, site_laws, bypass


def _likelihood(alleles, active, costs, terms, edges, initial, single, weight, laws=None):
    """One sample's log likelihood by dense matrices over (founder 1, founder 2, class), rescaled per site: an
    independent evaluation (None without an active site)."""
    founders = len(alleles)
    classes = 1 if single else terms.shape[2]
    states = list(itertools.product(range(founders), range(founders), range(classes)))
    vector, log_scale = None, 0.0
    for site in np.flatnonzero(active):
        factor = np.array([
            np.exp(weight * float(terms[site, ordered_code(int(alleles[x, site]), int(alleles[y, site])), c]))
            for x, y, c in states
        ])
        if vector is None:
            vector = np.array([np.exp(initial[c]) if classes > 1 else 1.0 for _, _, c in states]) * factor
        else:
            t = np.exp(-float(costs[site])) if np.isfinite(costs[site]) else 0.0
            move = (1.0 - t) * np.eye(founders) + t * np.ones((founders, founders))
            step = np.ones((1, 1))
            if classes > 1:
                # with ``laws``: no read memory, the class drawn afresh from the site's law
                step = np.exp(edges[site]) if laws is None else np.tile(laws[site], (classes, 1))
            transfer = np.einsum("ax,by,cz->abcxyz", move, move, step).reshape(len(states), len(states))
            vector = (vector @ transfer) * factor
        top = vector.max()
        log_scale += np.log(top)
        vector = vector / top
    return None if vector is None else float(log_scale + np.log(vector.sum()))


def _check(problem, weight, memoryless=False):
    alleles, offsets, active, costs, terms, edges, initial, site_laws, bypass = problem
    gains = tail_gains(alleles, offsets, active, costs, terms, edges, initial, site_laws, bypass, weight, memoryless)
    founders, blocks = len(alleles), len(offsets) - 1
    pairs = list(itertools.combinations(range(founders), 2))
    assert gains.shape == (len(active), blocks, len(pairs))
    assert_array_equal(gains[:, 0], 0.0)                # cut 0 is the whole-row exchange: not a candidate
    for sample in range(len(active)):
        laws = site_laws[sample] if memoryless else None
        current = _likelihood(alleles, active[sample], costs[sample], terms[sample], edges[sample],
                              initial[sample], bypass[sample], weight, laws)
        if current is None:
            assert_array_equal(gains[sample], 0.0)      # no evidence, no gain
            continue
        for cut in range(1, blocks):
            edge = offsets[cut]
            both = active[sample, :edge].any() and active[sample, edge:].any()
            for index, (a, b) in enumerate(pairs):
                swapped = alleles.copy()
                swapped[[a, b], edge:] = alleles[[b, a], edge:]
                other = _likelihood(swapped, active[sample], costs[sample], terms[sample], edges[sample],
                                    initial[sample], bypass[sample], weight, laws)
                expected = other - current if both else 0.0
                assert_allclose(gains[sample, cut, index], expected, rtol=RTOL, atol=ATOL)
    return gains


def test_tail_gains_equal_the_dense_likelihood_ratio_of_every_exchange():
    for seed in (1, 2):
        _check(_problem(seed), 0.25)
        _check(_problem(seed), 0.25, memoryless=True)


def test_a_chain_without_read_memory_has_no_read_memory_gain():
    # Class operators that already redraw the class from the site's law (a library without read sharing): the score
    # with and without read memory is the same chain, so no candidate has a read-memory gain and none can be committed.
    alleles, offsets, active, costs, terms, edges, initial, site_laws, bypass = _problem(6)
    edges = np.log(np.repeat(site_laws[:, :, None, :], site_laws.shape[2], axis=2))
    carried = tail_gains(alleles, offsets, active, costs, terms, edges, initial, site_laws, bypass, 0.25, False)
    redrawn = tail_gains(alleles, offsets, active, costs, terms, edges, initial, site_laws, bypass, 0.25, True)
    assert np.abs(carried).max() > 0.01                     # the score itself still moves
    assert_allclose(carried, redrawn, rtol=RTOL, atol=ATOL)
    memory = (carried - redrawn).sum(axis=0)
    assert choose_exchange(carried.sum(axis=0), carried.max(axis=0), 0.002, memory, (carried - redrawn).max(axis=0)) is None


def test_strongly_negative_sample_gains_keep_their_precision():
    # Terms forty times larger and founder switches at 40 to 80 nats: single samples lose or gain tens to hundreds of
    # nats on a candidate. The candidate's
    # mass is summed directly, so such a sample enters the cohort sum and the leave-one-out test exactly (a ratio
    # formed as 1 + difference / total would lose these digits and could flip either test).
    for seed in (4, 5):
        gains = _check(_problem(seed, scale=40.0, cost=(40.0, 80.0)), 1.0)
        assert gains.min() < -30.0          # ratios below 1e-13: beyond what 1 + difference / total can resolve
        assert gains.min() > IMPOSSIBLE / 2


def test_identical_tails_give_no_gain():
    alleles, offsets, active, costs, terms, edges, initial, site_laws, bypass = _problem(3)
    alleles[1, offsets[2]:] = alleles[0, offsets[2]:]   # rows 0 and 1 agree from block 2 on
    gains = tail_gains(alleles, offsets, active, costs, terms, edges, initial, site_laws, bypass, 0.25, False)
    # exchanging equal tails is the same panel; tolerance above float ULP/FMA/SIMD drift, well below acceptance quantum
    assert_allclose(gains[:, 2:, 0], 0.0, rtol=RTOL, atol=1e-10)


def test_site_terms_average_to_the_unfloored_mixture_and_compose_the_class_operators():
    rng = np.random.default_rng(7)
    samples, sites, classes = 3, 6, 3
    active = np.ones((samples, sites), dtype=bool)
    active[0, 2] = active[0, 3] = False                 # sample 0 skips two sites
    bypass = np.array([False, False, True])
    raw = rng.random((sites, samples, classes, classes)) + 0.05
    operators = raw / raw.sum(axis=3, keepdims=True)
    laws = np.empty((sites, samples, classes))
    laws[0] = rng.dirichlet(np.ones(classes), samples)
    for site in range(1, sites):                        # the class law travels: law[l - 1] @ T[l] = law[l]
        laws[site] = np.einsum("sc,scd->sd", laws[site - 1], operators[site])
    likelihoods = rng.random((samples, sites, 4, classes)) + 0.1
    gl = rng.dirichlet(np.ones(3), (samples, sites)).astype(np.float32)
    loo = (rng.dirichlet(np.ones(3), (samples, sites))[..., [0, 2]]).astype(np.float32)
    epsilon, misread = 0.01, 0.0
    terms = np.zeros((samples, sites, ORDERED_CODES, classes))
    edges = np.zeros((samples, sites, classes, classes))
    initial = np.zeros((samples, classes))
    site_laws = np.zeros((samples, sites, classes))
    ordered_pair_terms(active, bypass, operators, laws, likelihoods, gl, loo, epsilon, misread, terms, edges, initial,
                       site_laws)
    g = gl.astype(np.float64)
    q = loo.astype(np.float64)
    cohort = q[..., 0] * g[..., 0] + (1 - q[..., 0] - q[..., 1]) * g[..., 1] + q[..., 1] * g[..., 2]
    # the pair law of each code: called alleles 0 / 1, an uncalled allele one half each, code 9 one shared latent allele
    weights = np.zeros((ORDERED_CODES, 3))
    for code in range(9):
        first = (0.5, 0.5) if code // 3 == 2 else ((1.0, 0.0) if code // 3 == 0 else (0.0, 1.0))
        second = (0.5, 0.5) if code % 3 == 2 else ((1.0, 0.0) if code % 3 == 0 else (0.0, 1.0))
        for a in (0, 1):
            for b in (0, 1):
                weights[code, a + b] += first[a] * second[b]
    weights[9] = (0.5, 0.0, 0.5)
    mixture = ((1 - epsilon) * np.einsum("kd,sld->slk", weights, g) + epsilon * cohort[..., None]) / cohort[..., None]
    # the frequencies are stored in float32; the terms themselves are float64 sums of a few products
    for sample in (0, 1):
        mean = np.einsum("lc,lkc->lk", laws[:, sample], np.exp(terms[sample].astype(np.float64)))
        assert_allclose(mean[active[sample]], mixture[sample][active[sample]], rtol=1e-9)
    assert_allclose(np.exp(terms[2, :, :, 0].astype(np.float64)), mixture[2], rtol=1e-9)   # bypassed: the plain term
    assert_array_equal(terms[0, 2:4], 0.0)              # inactive sites stay unset
    # Tolerance above float ULP/FMA/SIMD drift, well below class-law probability scale.
    assert_allclose(np.exp(initial[:2]), laws[0, :2], rtol=RTOL, atol=1e-10)
    assert_array_equal(site_laws[1], laws[:, 1])        # the chain's class law at each active site, unchanged
    assert_array_equal(site_laws[0, 2:4], 0.0)          # inactive sites stay unset
    assert_array_equal(site_laws[2], 0.0)               # a bypassed sample has one class and no law to carry
    # sample 0 at site 4: the product of the operators over the skipped sites 2, 3 and into 4
    assert_allclose(np.exp(edges[0, 4].astype(np.float64)), operators[2, 0] @ operators[3, 0] @ operators[4, 0], rtol=1e-9)
    assert_allclose(np.exp(edges[1, 4].astype(np.float64)), operators[4, 1], rtol=1e-9)


def test_acceptance_needs_the_quantum_and_a_positive_gain_without_the_strongest_sample():
    total = np.array([[9.0, 9.0], [5.0, 0.001], [4.0, 7.0], [7.0, 3.0]])
    strongest = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 2.0], [2.0, 1.0]])
    quantum = 0.002
    # cut 0 never; (1, 1) is below the quantum; (2, 0) is carried by one sample; of the equal gains 7.0 at (2, 1)
    # and (3, 0) the lower cut wins
    assert choose_exchange(total, strongest, quantum) == (2, 1, 7.0, 5.0)
    assert choose_exchange(np.zeros((3, 1)), np.zeros((3, 1)), quantum) is None
    # the memory gain must pass the same rule: at (2, 1) read memory contributes nothing, at (3, 0) one sample
    # carries it; (1, 0) passes both
    memory = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 0.0], [4.0, 0.0]])
    memory_strongest = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [4.5, 0.0]])
    assert choose_exchange(total, strongest, quantum, memory, memory_strongest) == (1, 0, 5.0, 4.0)
    # the memory gain must also pay for the choice among the candidates: log(20) = 3.0 nats is not paid by 3.0
    # Tolerance above float ULP/FMA/SIMD drift between math.log and np.log, well below decision scale.
    assert_allclose(candidate_price(20), np.log(20.0), rtol=RTOL, atol=1e-10)
    assert candidate_price(0) == 0.0  # exact: log(1) == 0.0
    assert choose_exchange(total, strongest, quantum, memory, memory_strongest, np.log(19.0)) == (1, 0, 5.0, 4.0)
    assert choose_exchange(total, strongest, quantum, memory, memory_strongest, candidate_price(21)) is None
    rows = np.arange(12).reshape(3, 4)
    exchanged = exchange_tails(rows, 2, 0, 2)
    assert_array_equal(exchanged, [[0, 1, 10, 11], [4, 5, 6, 7], [8, 9, 2, 3]])
    assert_array_equal(rows, np.arange(12).reshape(3, 4))                                  # the input is not changed


def test_each_class_and_configuration_enters_its_own_term():
    # One site, class likelihoods that single out one ordered configuration per class: class 0 the reads of
    # homologue 1 carrying ALT with homologue 2 REF (configuration 10), class 1 the reverse (01).
    classes = 2
    active = np.ones((1, 1), dtype=bool)
    operators = np.eye(classes)[None, None]
    laws = np.array([[[0.5, 0.5]]])
    likelihoods = np.full((1, 1, 4, classes), 1e-6)
    likelihoods[0, 0, 2, 0] = 1.0                       # configuration 10 under class 0
    likelihoods[0, 0, 1, 1] = 1.0                       # configuration 01 under class 1
    gl = np.array([[[0.2, 0.6, 0.2]]])
    loo = np.array([[[0.25, 0.25]]], dtype=np.float32)
    terms = np.zeros((1, 1, ORDERED_CODES, classes))
    edges = np.zeros((1, 1, classes, classes))
    initial = np.zeros((1, classes))
    ordered_pair_terms(active, np.zeros(1, dtype=bool), operators, laws, likelihoods, gl, loo, 0.0, 0.0, terms, edges,
                       initial, np.zeros((1, 1, classes)))
    first_alt, first_ref = 3 * 1 + 0, 3 * 0 + 1         # codes of the ordered pairs (1, 0) and (0, 1)
    assert terms[0, 0, first_alt, 0] > terms[0, 0, first_alt, 1] + 10.0
    assert terms[0, 0, first_ref, 1] > terms[0, 0, first_ref, 0] + 10.0
    # exchanging the homologues exchanges the two classes' terms; tolerance above float ULP/FMA/SIMD drift
    assert_allclose(terms[0, 0, first_alt, 0], terms[0, 0, first_ref, 1], rtol=RTOL, atol=1e-10)


def test_two_tail_commits_inside_a_family_compose_and_round_trip(tmp_path, monkeypatch):
    from haplotype_reconstruction.contracts.assembly import ReleaseFamily
    from haplotype_reconstruction.stages.assembly import exchange, tail_exchange
    from haplotype_reconstruction.stages.assembly.final import publish_exchanged, run_exchange
    from haplotype_reconstruction.stages.assembly.records import FINAL, Reader, decode_product, encode_product
    from haplotype_reconstruction.store.container import CheckpointFile
    from haplotype_reconstruction.store.protocol import publish, resume
    from tests.methods.refinement._builders import make_component

    # Unique prepared IDs in every block and a deliberately permuted entry order exercise canonical ordering.
    entry = np.repeat([[1], [2], [0]], 5, axis=1).astype(np.int32)
    problem = make_component(44, blocks=5, samples=3, start_rows=entry)
    first = replace(problem.component, stop=4, rows=entry[:, :4])
    last = replace(problem.component, start=4, rows=entry[:, 4:])
    family = ReleaseFamily.from_mapping(dict(
        start=0, stop=4, reason="equal_F", panels=(first.rows, np.array([[1, 2, 1, 1], [2, 1, 2, 2], [0, 0, 0, 0]]))
    ))
    monkeypatch.setattr(exchange, "has_candidates", lambda *_: False)
    read = SimpleNamespace(
        classes=3,
        samples=3,
        summary={},
        sample_bytes=lambda *_: 1024,
        term_bytes=lambda _: 256,
        batch=lambda _, span, __: (None, None, None, None, np.zeros(span.stop - span.start, dtype=bool)),
        release_working=lambda: None,
    )
    monkeypatch.setattr(tail_exchange, "open_read_terms", lambda _: read)
    winners = iter(((1, 0), (2, 2), None))  # Overlapping moves on (row 0, row 1), then (row 1, row 2).

    def gains(_alleles, offsets, active, _costs, _terms, _edges, _initial, _laws, _bypass, _weight, memoryless):
        result = np.zeros((len(active), len(offsets) - 1, 3))
        if not memoryless and (winner := next(winners)) is not None:
            cut, pair = winner
            result[:, cut, pair] = 8.0  # Read memory alone supplies a clear margin for every sample.
        return result

    monkeypatch.setattr(tail_exchange, "tail_gains", gains)
    session = SimpleNamespace(
        parameters=AssemblyParameters(read_classes=3),
        tail=SimpleNamespace(weight=1.0),
        ties=SimpleNamespace(reverse=False, census=None),
        storage=None,
        inputs=SimpleNamespace(
            genetic_map=problem.genetic_map,
            evidence=SimpleNamespace(scoring=problem.evidence, corrected=False),
            search_alleles_reversed=False,
        ),
        parent=SimpleNamespace(scope="synthetic"),
        records=None,
    )
    result = run_exchange(session, problem.panels, 3, None, (first, last), (family,))
    product = publish_exchanged(session, problem.panels, (), result)
    assert product.release_alternatives[0] is family
    report = product.exchange["report"]["tail_exchange"]["components"][0]
    assert [(move["block"], move["rows"]) for move in report["commitments"]] == [(1, [0, 1]), (2, [1, 2])]
    assert report["canonical_order"] == [2, 0, 1]
    assert product.components[1] is last
    origin, uncommitted = product.exchange["tail_origin"]
    assert origin.dtype == np.int32
    assert uncommitted is None
    brute = [
        [np.flatnonzero(first.rows[:, block] == row_id).item() for block, row_id in enumerate(row)]
        for row in product.components[0].rows
    ]
    assert_array_equal(origin, brute)

    file = CheckpointFile(tmp_path / "synthetic.ckpt", kind="contig")
    publish(file, FINAL, "synthetic", encode_product(product))
    stored = resume(file, FINAL, "synthetic")
    reader = Reader(FINAL, "synthetic", "assembly", prepared=problem.panels)
    for decoded in (decode_product(stored.payload, prepared=problem.panels), reader.decode(stored.payload)):
        assert isinstance(decoded.exchange["tail_origin"], tuple)
        restored, uncommitted = decoded.exchange["tail_origin"]
        assert restored.dtype == np.int32
        assert_array_equal(restored, origin)
        assert uncommitted is None
        assert_array_equal(decoded.components[0].rows, product.components[0].rows)
        for panel, recorded in zip(family["panels"], decoded.release_alternatives[0]["panels"], strict=True):
            assert_array_equal(recorded, panel)
        assert exchange.exchange_rows(decoded.exchange) == []


def test_tail_offers_every_interior_boundary_and_reports_the_best_remaining_cut():
    from haplotype_reconstruction.stages.assembly.tail_exchange import _eligible, _remaining

    assert_array_equal(_eligible(4), [False, True, True, True])
    pairs = np.array([[0, 1]])
    total = np.array([[0.0], [0.001], [-1.0], [6.0], [2.0]])
    strongest = np.array([[0.0], [0.0005], [0.0], [1.0], [5.0]])
    linked, linked_top = total.copy(), strongest.copy()
    none = np.zeros_like(total)
    found = _remaining(total, strongest, none, none, pairs, 0.002, 0.0)
    assert (found["block"], found["reason"]) == (3, "read memory does not support it")
    total[3] = -3.0
    assert _remaining(total, strongest, linked, linked_top, pairs, 0.002, 0.0)["reason"] == (
        "not positive without its strongest sample"
    )
    total[4] = -2.0
    assert _remaining(total, strongest, linked, linked_top, pairs, 0.002, 0.0)["reason"] == (
        "cohort gain not above the quantum"
    )
    assert _remaining(none, none, none, none, pairs, 0.002, 0.0) is None
    total[3] = 6.0  # Passes the score rule again, but the memory gain of 6.0 is below the price of 7.0.
    assert _remaining(total, strongest, linked, linked_top, pairs, 0.002, 7.0)["reason"] == (
        "read memory does not support it"
    )


def test_context_identities_ignore_the_class_count_and_the_final_identity_binds_the_move():
    from haplotype_reconstruction.core.errors import InvariantError
    from haplotype_reconstruction.stages.assembly.records import assembly_identity

    upstream = dict(panels="p", evidence="e", payload="y", map="m")
    three, five = AssemblyParameters(read_classes=3), AssemblyParameters(read_classes=5)
    context = lambda parameters: assembly_identity(parameters, upstream, role="context", levels=1)
    final = lambda parameters, **more: assembly_identity(parameters, dict(upstream, **more), role="final", levels=None)
    assert context(three) == context(five)
    assert final(three) != final(five)
    assert final(three, tail_exchange="a") != final(three, tail_exchange="b") != final(three)
    try:
        assembly_identity(three, dict(upstream, tail_exchange="a"), role="context", levels=1)
    except InvariantError:
        pass
    else:
        raise AssertionError("a context identity accepted a tail-exchange input")
