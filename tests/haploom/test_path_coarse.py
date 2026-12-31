"""Check the coarse nominations against direct diploid likelihoods."""
from scipy.special import logit
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from haploom import path_coarse as coarse, path_search as ps


def _grid(raw, rows, reset, spans, mass=.04):
    offsets = np.r_[0, np.cumsum((rows+1)**2)]
    return ps.Grid(np.logaddexp(raw[:,:,0], raw[:,:,1]), offsets, rows,
                   np.asarray(reset, float), np.asarray(spans), np.arange(len(rows)), mass, raw)


def _direct(g, paths, f, a, z, stable):
    p = np.r_[(1.-g.mass)*f, g.mass]
    x = np.broadcast_to(np.outer(p,p), (len(g.pair),len(p),len(p))).copy()
    for t, row in enumerate(paths):
        if t:
            r = g.reset[t-1]
            if stable and a < t < z:
                x *= (1.-r)**2
            else:
                transition = (1.-r)*np.eye(len(p)) + r*p
                x = transition.T @ x @ transition
        names = np.r_[row, g.rows[t]]
        idx = g.offsets[t] + names[:,None]*(g.rows[t]+1) + names
        u, v = np.moveaxis(np.exp(g.transfer[:,idx]), -1, 0)
        x = x*u + (x*v).swapaxes(1,2)
    return x.sum((1,2))


def test_coarse_ordered_pairs_and_contribution_of_redraws():
    rng = np.random.default_rng(958)
    rows = np.array([2,3,2,4,2])
    terms = rng.normal(0.,.6,(5,int(((rows+1)**2).sum()),2))
    terms[-1] = -np.log(2.)  # no observations
    paths = np.array([[0,0,1],[0,0,1],[0,0,0],[2,2,3],[0,1,0]])
    incoming = np.array([[2,1,2],[1,0,1],[2,3,2]])
    for r in (0., .23, 1.):
        g = _grid(terms, rows, [.03,r,r,.35], [[0,1],[1,2],[2,3],[3,4],[4,5]])
        p = ps.fit(g,paths)
        m = g.messages(p,flanks=True)
        _, words, _, gain = next(coarse._changes(g,p,m,[(1,incoming)]))
        assert words.shape == (3,3)
        z = _direct(g,paths,p.frequency,1,4,False)
        stay = _direct(g,paths,p.frequency,1,4,True)
        for i, j in product(range(3),range(words.shape[1])):
            edited = paths.copy()
            edited[1:4,i] = words[:,j]
            alt = _direct(g,edited,p.frequency,1,4,True)
            # The direct enumeration uses different summation orders
            # and ordinary probabilities at intentionally modest scale.
            expected = np.log((z-stay+alt)/z).sum()
            np.testing.assert_allclose(gain[i,j], expected, rtol=1e-9, atol=1e-9)


def _lost(signal, width=2):
    original = np.array([[0,1],[0,0],[0,0],[0,1]])
    actual = original.copy()
    actual[1:3,0] = 1
    people = np.array(list(product(range(2), repeat=2))*2)
    rows = np.array([2,width,width,2])
    items = []
    for t, n in enumerate(rows):
        bit = np.minimum(np.arange(n+1),1)
        dosage = bit[:,None] + bit
        obs = actual[t, people].sum(1)
        strength = 7. if t in (0,3) else signal
        gl = np.where(dosage == obs[:,None,None], 0., -strength)
        gl[:,-1] = gl[:,:,-1] = -.5*strength
        items.append(gl.reshape(len(people), -1))
    raw = np.repeat(np.hstack(items)[...,None], 2, axis=2)-np.log(2.)
    g = _grid(raw, rows, [.001,.05,.001], [[0,1],[1,3],[3,4]], 0.)
    return g, ps.fit(g, original), actual


def test_restore_omitted_archived_word_even_if_both_single_changes_lose():
    g, p, actual = _lost(.5)
    m = g.messages(p,flanks=True,swaps=True)
    prior = ps._path_prior(g,p.paths)
    for t in (1,2):
        q = p.paths.copy()
        q[t,0] = 1
        assert ps._fixed_gain(g,p,q,prior,m) < -.1
    # The earlier solution is absent from every current child path.
    words = np.array([[1,0,1],[0,1,1]])
    history, rivals = [], []
    proposals = coarse.moves(g,p,m,history,[(1,words)])
    selected = ps._challenge(g,p,proposals,history,rivals,{ps._signature(p.paths)},m)
    np.testing.assert_array_equal(selected.paths,actual)
    assert history[-1]["accepted"] and history[-1]["fixed_gain"] > 5.
    assert history[-1]["proposed_gain"] < history[-1]["fixed_gain"]-.05
    assert selected.score > p.score
    np.testing.assert_array_equal(rivals[0].paths,p.paths)
    # A false nomination cannot replace the improved fit. Fresh
    # outside messages on these same paths remain valid on rejection.
    anchored = g.messages(selected,flanks=True,swaps=True)
    rejection = [("coarse", p.paths, {"start":1,"stop":3,"rows":(0,)})]
    seen = {ps._signature(selected.paths)}
    unchanged = ps._challenge(g,selected,rejection,history,rivals,seen,anchored)
    assert unchanged is selected and not history[-1]["accepted"]
    np.testing.assert_array_equal(unchanged.paths,actual)
    assert not list(coarse.moves(g,unchanged,anchored,[],[(1,words)]))
    # Read-only and non-contiguous labels must take the same kernel.
    reverse = replace(p,paths=p.paths[:,::-1],frequency=p.frequency[::-1])
    trials = coarse.moves(g,reverse,g.messages(reverse,flanks=True),[],[(1,words[:,::-1])])
    _, moved, _ = next(trials)
    np.testing.assert_array_equal(moved[:,::-1],actual)


def test_aliases_and_absent_evidence_do_not_create_an_arbitrary_winner():
    g, p, _ = _lost(0.)
    assert not list(coarse.moves(g,p,g.messages(p,flanks=True),[],[(1,np.ones((2,1),int))]))
    for count in (2,3):
        g, p, _ = _lost(.5, width=count+1)
        archive = [(1,np.tile(np.arange(1, count+1),(2,1)))]
        history = []
        picks = list(coarse.moves(g,p,g.messages(p,flanks=True),history,archive))
        if count == 2:
            assert len(picks) == 2
        else:
            assert not picks and history[-1]["omitted"] == count
            assert set(history[-1]["affected"]) == {(0,1),(0,3)}


@pytest.mark.parametrize("flank", [None, 0, 1])
def test_complete_child_tie_needs_two_cuts_after_a_parent_join(flank):
    from haploom import chromosome, path_data
    from haploom.local import LocalResult

    # Three four-block joins. The AB libraries bridge all blocks without
    # identifying the central phase. Each homozygote sees just one half
    # of the center. Both outer flanks identify the first group, making
    # a single suffix swap strongly wrong even when both phases tie.
    words = np.repeat(np.eye(2, dtype=np.int8), 2, axis=1)
    names = np.repeat(np.arange(2), 8)
    dosage = np.tile(2*words[names, None], (1, 12, 1))
    other = dosage.copy()
    dosage[:, 6:8] = -1
    other[:, 4:6] = -1
    outer = np.r_[0:4, 8:12]
    other[:, outer] = -1 if flank is None else 2*words[names ^ flank, None]
    x = np.vstack((dosage, other, np.ones((5, 12, 4), np.int8))).reshape(-1, 48)
    seen = x >= 0
    gl = np.where((x[..., None] == np.arange(3)) | ~seen[..., None], 0., -7.)
    axis = np.repeat(.001*np.arange(12), 4)
    data = path_data.prepare_data(gl, np.broadcast_to([.25, .5, .25], gl.shape), seen,
                                  1+np.arange(48), depth=12*seen, outlier=.001, gaps=np.diff(axis))
    selected = chromosome._Selected(words, logit(words.astype(float)), logit(np.ones_like(words, float)),
                                    np.broadcast_to(np.arange(2)[:, None], words.shape), np.zeros(4))
    blocks = [LocalResult(i, i+4, i+np.arange(4), None, selected) for i in range(0, 48, 4)]
    result = chromosome._assemble(data, blocks, tuple(range(12)), axis, .005, map, 0)
    assert len(result.frequency) == 2
    if flank is None:
        assert result.breaks == (24, 32)
        assert result.identity_flags == ((0, 24), (0, 32), (1, 24), (1, 32))
        # Both fitted orders use the same symmetric evidence up to roundoff.
        np.testing.assert_allclose(result.history[-1]["margin"], 0., rtol=1.e-9, atol=1.e-9)
    else:
        assert not result.breaks and not result.identity_flags
        expected = np.tile(words, (1, 12))
        expected[:, 24:32] = np.tile(words[np.arange(2) ^ flank], (1, 2))
        np.testing.assert_array_equal(result.calls[np.argsort(result.paths[:, 0])], expected)


def test_attach_beyond_a_shared_edge_and_scope_an_unaffordable_family():
    # A shared end alone cannot order rows 0 and 1. Their distinct
    # prefixes and suffixes each supply a different complete placement.
    base = np.array([[0, 0, 2], [0, 1, 2], [0, 1, 2], [0, 0, 2]])
    other = base.copy()
    other[2] = [1, 0, 2]
    paths = np.vstack((np.arange(3), base, np.arange(3)))
    offers = list(coarse._continuations(paths, [(1, (base, other))], []))
    assert len(offers) == 2
    assert {tuple(p[:, 0]) for _, p, _ in offers} == {(0, 0, 0, 1, 0, 0), (0, 0, 1, 0, 0, 0)}

    # A stalled full component can exceed the fan-in of a normal join.
    # No arbitrary subset of its ties decides anything about row 2.
    n = coarse._FAN_IN+1
    families = [(j*len(base), (base, other)) for j in range(n)]
    history = []
    assert not list(coarse._continuations(np.tile(base, (n, 1)), families, history))
    assert len(history) == n
    assert all({i for i, _ in e["affected"]} == {0, 1} for e in history)


@pytest.mark.parametrize("flank", [None, 0, 1])
@pytest.mark.parametrize("reverse", [False, True])
def test_a_reused_child_role_cannot_hide_a_tied_interior_connection(flank, reverse):
    from haploom import chromosome, path_data
    from haploom.local import LocalResult

    # A and B have private tags in each half of the central child.
    # Only the unphased AB group spans the halves without a witness.
    # C and D reuse a single, unrelated child role throughout it.
    tags = np.repeat(np.eye(4, dtype=np.int8), 2, axis=1)
    rows = np.repeat(np.arange(4), 8)
    first = np.tile(2*tags[rows, None], (1, 12, 1))
    first[:, 4:8] = 2*tags[np.minimum(rows, 2), None]
    first[rows < 2, 6:8] = -1
    second = np.full((16, 12, 8), -1, dtype=np.int8)
    second[:, 6:8] = 2*tags[rows[:16], None]
    if flank is not None:
        second[:, np.r_[0:4, 8:12]] = 2*tags[rows[:16] ^ flank, None]
    bridge = np.tile(tags[0]+tags[1], (5, 12, 1))
    dosage = np.vstack((first, second, bridge))
    if reverse:
        dosage = dosage[:, ::-1]
    dosage = dosage.reshape(-1, 96)
    seen = dosage >= 0
    gl = np.where((dosage[..., None] == np.arange(3)) | ~seen[..., None], 0., -7.)
    axis = np.repeat(.001*np.arange(12), 8)
    data = path_data.prepare_data(gl, np.broadcast_to([.25, .5, .25], gl.shape), seen,
                                  1+np.arange(96), depth=12*seen, outlier=.001, gaps=np.diff(axis))
    blocks = []
    for i in range(12):
        words = tags[:3] if 4 <= i < 8 else tags
        selected = chromosome._Selected(words, logit(words.astype(float)), logit(np.ones_like(words, float)),
                                       np.broadcast_to(np.arange(len(words))[:, None], words.shape), np.zeros(8))
        blocks.append(LocalResult(8*i, 8*i+8, 8*i+np.arange(8), None, selected))
    result = chromosome._assemble(data, blocks, tuple(range(12)), axis, .005, map, 0)
    levels = [e for e in result.history if e["operation"] == "assembly level"]
    assert [[b["count"] for b in e["batches"]] for e in levels] == [[4, 3, 4], [4]]
    order = np.argsort(result.paths[:, 0])
    a, b, c, d = order
    paths = result.paths[order, ::-1 if reverse else 1]
    np.testing.assert_array_equal(paths[:, 0], np.arange(4))
    np.testing.assert_array_equal(paths[:, -1], np.arange(4))
    np.testing.assert_array_equal(paths[2:, 4:8], np.full((2, 4), 2))
    assert not result.breaks
    if flank is None:
        cuts = (32, 48) if reverse else (48, 64)
        assert set(result.identity_flags) == {(i, cut) for i in (a, b) for cut in cuts}
        # Exact AB symmetry, allowing harmless likelihood reduction drift.
        np.testing.assert_allclose(result.history[-1]["margin"], 0., atol=1.e-9, rtol=1.e-9)
    else:
        assert not result.identity_flags
        expected = np.tile(np.arange(2)[:, None], (1, 12))
        expected[:, 6:8] ^= flank
        np.testing.assert_array_equal(paths[:2], expected)


@pytest.mark.parametrize("use", [[0, 1], [0, 1, 0], [2, 1, 2, 0]])
def test_distinct_roles_transfer_once_including_unused_and_repeated_roles(use):
    base = np.tile(np.arange(3), (4, 1))
    other = base.copy()
    other[2:, :2] = base[2:, 1::-1]
    outer = np.arange(len(use))
    paths = np.vstack((outer, base[:, use], outer))
    history = []
    proposals = list(coarse._continuations(paths, [(1, (base, other))], history))
    assert not history and len(proposals) == 2
    for (_, candidate, details), flipped in zip(proposals, (other, other[::-1]), strict=True):
        np.testing.assert_array_equal(candidate[1:-1], flipped[:, use])
        np.testing.assert_array_equal(candidate[[0, -1]], paths[[0, -1]])
        assert details["rows"] == tuple(i for i, label in enumerate(use) if label < 2)


def test_projected_transmissions_and_pending_uses_across_two_parent_levels():
    from haploom import path_hierarchy as hierarchy

    def panel(paths, **values):
        width = paths.shape[1]
        return ps.Panel(paths, np.full(width, 1./width), 0., np.zeros(1), True, 1, **values)

    base = np.tile(np.arange(3), (3, 1))
    winner = panel(base, tied_origins=((0, 0., (0, 3)),), untested=((1, 1),))
    source = panel(np.column_stack((base, [0, 1, 1])))
    family, pending = hierarchy._family(winner, [source], [], {})
    # The local search omitted a cut. Both supported projections
    # reached this parent, which can now resolve it on new evidence.
    assert ps.diagnostics(winner, [])["untested_row_cuts"] == 1
    assert len(family) == 3 and not pending
    np.testing.assert_array_equal(family[1], source.paths[:, 1:])
    np.testing.assert_array_equal(family[2], base)

    # Multiple tied transmission classes can exceed the total number
    # of projections of one extra copy. Both retain the last word.
    other = panel(np.column_stack((base, [1, 0, 0])))
    repeated = panel(base, tied_origins=((0, 0., (0, 1, 3)), (1, 0., (0, 1, 3))))
    detail = {}
    family, pending = hierarchy._family(repeated, [source, other], [], detail)
    assert len(family) == 1 and detail["unprojected_origins"] == 6
    assert pending == tuple((row, cut) for row in (0, 1) for cut in range(4))

    # Two different exterior paths use the same disputed interior word.
    outer = np.arange(4)[None, :]
    flank = hierarchy.Child(0, 1, outer, np.full(4, .25))
    center = hierarchy.Child(1, 2, base, winner.frequency, family, pending)
    parent = panel(np.vstack((outer, base[:, [0, 1, 1, 2]], outer)))
    spans = [flank, center, replace(flank, lo=2, hi=3)]
    family, pending = hierarchy._family(parent, [], spans, {})
    assert pending == tuple((row, cut) for row in (0, 1, 2) for cut in range(1, 5))
    merged = hierarchy.Child(0, 3, parent.paths, parent.frequency, family, pending)
    upper = panel(parent.paths[:, [0, 2, 3]])
    _, pending = hierarchy._family(upper, [], [merged], {})
    assert pending == tuple((row, cut) for row in (0, 1) for cut in range(1, 5))
