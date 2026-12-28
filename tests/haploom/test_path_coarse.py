"""Check the coarse nominations against direct diploid likelihoods."""
from dataclasses import replace
from itertools import product

import numpy as np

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
