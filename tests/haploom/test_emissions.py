"""Independent binomial and beta-binomial counts on the public dosage axis."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import betabinom, binom

from haploom.emissions import ReadFit, ReadLaw, cell_log_likelihood, emissions, fit_reads


def _exact(ad, e, q, rho):
    d = ad.sum(axis=-1)
    a = ad[..., 1]
    hom = binom.logpmf(a, d, e)
    alt = binom.logpmf(a, d, 1-e)
    if rho:
        k = (1-rho)/rho
        het = betabinom(d, q*k, (1-q)*k)
    else:
        het = binom(d, q)
    folded = np.logaddexp(het.logpmf(a), het.logpmf(d-a))-np.log(2.)
    result = np.stack((hom, folded, alt), axis=-1)
    return result-result.max(axis=2, keepdims=True)


@pytest.mark.parametrize("q,rho", [(.5,0.),(.34,0.),(.5,.16),(.3,.05)])
def test_count_law_retains_high_depth_tails_and_exact_relabeling(q, rho):
    ad = np.array([[[2,7],[2,0],[0,0],[50,50],[54,946],[0,8000],[1920,1730]]], np.int32)
    ll = cell_log_likelihood(ad,error=.014,balance=q,dispersion=rho)
    # Allow less than a millionth of a nat in the independent special functions.
    assert_allclose(ll, _exact(ad,.014,q,rho), rtol=1e-9,atol=1e-7)
    assert np.isfinite(ll).all() and ll[0,5,0] < -20_000
    swapped = ad.copy()
    swapped[:,::2] = swapped[:,::2,::-1]
    moved = cell_log_likelihood(swapped,error=.014,balance=q,dispersion=rho)
    moved[:,::2] = moved[:,::2,::-1]
    assert_allclose(ll,moved,rtol=1e-9,atol=1e-8)
    # Maxima are exactly zero by construction.
    assert_array_equal(ll.max(axis=-1),np.zeros((1,7)))


def test_neutral_missing_components_and_zero_are_diagnosed_separately():
    raw = np.array([[[-1,-1],[-1,7],[3,-1],[0,-1],[0,0],[0,1],[3,0]]],np.int32)
    ad = raw.copy()
    ad.setflags(write=False)
    fit = fit_reads(ad,np.arange(1,8),read_calibration=False)
    ll, valid = emissions(ad,fit)
    assert_array_equal(ad,raw)
    assert_array_equal(valid,[[0,0,0,0,0,1,1]])
    assert not ll[~valid].any()  # Neutral by construction.
    assert [fit.diagnostics[k] for k in ("missing","partial","zero","observed")] == [1,3,1,2]
    assert fit.diagnostics["status"] == "fixed"
    # Literal 2% observation law. Tolerance far below one log-odds unit.
    assert_allclose(ll[valid][0], np.log([.02/.98,.5/.98,1.]),atol=1e-9,rtol=1e-9)
    assert_allclose(ll, emissions(ad)[0],atol=1e-9,rtol=1e-9)


def test_total_depth_wider_than_each_channel():
    k = np.iinfo(np.int32).max
    ad = np.array([[[k,k],[k,0],[0,k]]],np.int32)
    ll, mask = emissions(ad)
    assert mask.all() and np.isfinite(ll).all()
    # At equal depth d, either homozygote has odds (4e(1-e))^d.
    assert_allclose(ll[0,0], [k*np.log(4*.02*.98),0.,k*np.log(4*.02*.98)],rtol=1e-9,atol=1e-7)
    bb = cell_log_likelihood(ad,dispersion=.05)
    assert np.isfinite(bb).all() and np.all(bb[0,0,[0,2]] < -1e9)


def test_latent_sign_uses_only_the_other_observations():
    # With a known heterozygous peer, four REF reads favour q=.3 by 7^4:3^4.
    # The focal 3 ALT reads must not orient themselves. Homozygote likelihoods
    # are unaffected. Use a nondegenerate peer prior for the exact integral.
    ad = np.array([[[0,3],[0,3],[0,3]],[[4,0],[0,4],[4,-1]]],np.int32)
    law = ReadLaw("test",np.full(2,.02),np.full(2,.3),0.,np.array([.85,.9]))
    fit = ReadFit((law,),np.ones(1),np.ones(1),{})
    gl, _ = emissions(ad,fit)
    a = .05*(.02**4+.98**4)+.9*.7**4
    b = .05*(.02**4+.98**4)+.9*.3**4
    w = np.array([a/(a+b),b/(a+b),.5])
    odds = (w*.3**3+(1-w)*.7**3)/.98**3
    # Agreement to much less than a single read's log likelihood ratio.
    assert_allclose(gl[0,:,1]-gl[0,:,2],np.log(odds),rtol=1e-9,atol=1e-9)
    alone,_ = emissions(ad,fit,independent=True)
    assert_allclose(alone[0,:,1]-alone[0,:,2],np.log(odds[-1]),rtol=1e-9,atol=1e-9)


@pytest.mark.parametrize("fair,rho", [(True,0.),(False,0.),(False,.13)])
def test_held_scores_match_explicit_dosage_and_sign_marginalization(fair,rho):
    from scipy.special import logsumexp

    from haploom.emissions import _held_scores, _indexer

    # Repeats and reversals within and across libraries. Include a single
    # read, an entirely neutral marker and both sides of the lookup limit.
    ad = np.array([[[1,3],[3,1],[3,1],[2,30],[31,2],[0,1],[0,0]],
                   [[3,1],[3,1],[0,4],[16,16],[5,28],[-1,4],[7,-1]],
                   [[1,3],[1,3],[1,3],[30,2],[507,90],[5,2],[-1,-1]]],np.int32)
    e,h = np.array([.01,.05,.025]),np.array([.8,.2,.7])
    b = np.full(3,.5) if fair else np.array([.31,.4,.43])
    odds = np.array([0., np.log(19.), np.log(.6), np.log(70.)])
    code = np.array([1, 2, -2, 3, -3, -4, 4])
    law = ReadLaw("test",e,b,rho,h,odds)
    actual = _held_scores(_indexer()(ad),law,code)

    # Integrate over each dosage under either fixed sign. Use normalized
    # probabilities, then subtract the shared binomial coefficient.
    r,a = np.where((ad>=0).all(axis=-1)[:, :, None],ad,0).transpose(2,0,1)
    d = r+a
    homo = [binom.logpmf(a,d,x[:,None])+np.log((1-h[:,None])/2) for x in (e,1-e)]
    signs = []
    for q in (b[:,None],1-b[:,None]):
        if rho:
            k = (1-rho)/rho
            het = betabinom.logpmf(a,d,k*q,k*(1-q))
        else:
            het = binom.logpmf(a,d,q)
        signs.append(logsumexp([*homo,het+np.log(h[:,None])],axis=0))
    likelihood = np.stack(signs)
    coefficient = (binom.logpmf(a,d,.5)+d*np.log(2.)).sum(axis=0)
    folded = (logsumexp(likelihood,axis=0)-np.log(2.)).sum(axis=0)
    prior = np.array([.5,.95,.05,.375,.625,1/71,70/71])
    log_sign = np.log(np.stack((prior,1-prior)))
    independent = logsumexp(likelihood+log_sign[:,None],axis=0).sum(axis=0)
    shared = np.zeros(ad.shape[1])
    for i in range(len(ad)):
        peers = log_sign + likelihood[:,np.arange(len(ad))!=i].sum(axis=1)
        shared += logsumexp(peers+likelihood[:,i],axis=0)-logsumexp(peers,axis=0)
    # Log-gamma implementations may differ below a millionth of a nat.
    assert_allclose(actual,np.stack((folded,independent,shared))-coefficient,rtol=1e-9,atol=1e-7)


def test_peer_advantage_does_not_select_the_imbalance_magnitude():
    from haploom.emissions import _combine

    models = (ReadLaw("a",None,None,0.,None), ReadLaw("b",None,None,0.,None))
    totals = np.array([[-20.,-25.,-25.],[-22.,-13.,-10.]])
    fit = _combine(models, totals[:,:,None], {})
    # Compare separate two-point normalizations, far below one count of evidence.
    assert_allclose(fit.weights, np.array([1.,np.exp(-2)])/(1+np.exp(-2)), rtol=1e-9, atol=1e-10)
    assert_allclose(fit.shared_sign,[.5,1/(1+np.exp(-3))],rtol=1e-9,atol=1e-10)


def test_direction_uses_other_windows_and_tracks_physical_bases_across_tiles():
    from haploom.emissions import fit_read_tiles

    rng = np.random.default_rng(870)
    bp = np.arange(1,4097)
    ref, alt = np.full(len(bp),"A"), np.full(len(bp),"C")
    target = (bp>512) & (bp<=1024)
    # One reversed held window. With the other windows unchanged it cannot
    # orient itself. Training and unordered counts are exactly the same.
    p = rng.choice([.02,.28,.98], size=(4,len(bp)), p=[.25,.5,.25])
    a = rng.binomial(12,p)
    ad = np.stack((12-a,a),axis=2).astype(np.int32)
    fit = fit_reads(ad,bp,alleles=(ref,alt),fold_bp=512)
    moved = ad.copy()
    moved[:,target] = moved[:,target,::-1]
    swapped = fit_reads(moved,bp,alleles=(ref,alt),fold_bp=512)
    assert fit.diagnostics["status"] == "fitted"
    assert fit.models[fit.weights.argmax()].direction[6] > 1.
    code = fit.coding(ref,alt,bp)
    assert_array_equal(code[target], 7)
    assert_array_equal(fit.coding(alt,ref,bp),-code)
    assert_array_equal(fit.coding(ref,alt),1)
    for m, s in zip(fit.models,swapped.models,strict=True):
        # A different accumulation order in the deleted moment is immaterial.
        assert_allclose(m.direction[6:12],s.direction[6:12],rtol=1e-8,atol=1e-8)
    flip = bp%3 == 0
    ra, aa = ref.copy(), alt.copy()
    ra[flip], aa[flip] = alt[flip], ref[flip]
    moved = ad.copy()
    moved[:,flip] = moved[:,flip,::-1]

    def blocks():
        for i in range(0,len(bp),119):
            yield moved[:,i:i+119], bp[i:i+119]

    other = fit_read_tiles(blocks,4,span=(1,len(bp)),alleles=(ra,aa),fold_bp=512)
    for independent in (False,True):
        original,_ = emissions(ad,fit,coding=code,independent=independent)
        relabelled,_ = emissions(moved,other,coding=other.coding(ra,aa,bp),independent=independent)
        relabelled[:,flip] = relabelled[:,flip,::-1]
        assert_allclose(original,relabelled,rtol=1e-8,atol=1e-8)
        assert_array_equal(original.argmax(axis=2),relabelled.argmax(axis=2))


def _direct_orientation(ad, law, group, nodes=256):
    """One physical pair, already aligned. Delete raw cells before projecting."""
    i, j = np.nonzero((ad.min(axis=2)>=0) & (ad.sum(axis=2)>=3))
    r, a = ad[i,j].astype(float).T
    d = r+a
    q, rho = law.balance[i], law.dispersion
    e = law.error[i]*(1-law.error[i])
    # E[p(1-p)], E[p(1-p)(1-2p)] and E[p²(1-p)²] by beta integration.
    pair = q*(1-q)*(1-rho)
    third = pair*(1-2*q)*(1-rho)/(1+rho)
    fourth = pair*(q+(1-q)*rho)*(1-q+q*rho)/((1+rho)*(1+2*rho))
    b, m, c = pair-e, third-e*(1-2*q), fourth-2*pair*e+e**2
    v = r*a/(d*(d-1))
    v2 = v*(r-1)*(a-1)/np.where(d>=4,(d-2)*(d-3),np.inf)
    x = b*b*m*(r-a)*(v/(d-2)-e/d)
    y = b*m*m*(v-e)
    z = (d>=4)*(c*(v-e)-b*(v2-2*e*v+e**2))
    t = np.cos(np.pi*(np.arange(nodes)+.5)/nodes)
    p = np.full(int(group.max())+2,.5)
    for row in range(len(p)):
        keep = group[j]!=row-1
        C = c[keep & (d>=4)].sum()
        J = (b*b*m*(r-a)/d)[keep].sum()
        K = (b*m*m)[keep].sum()
        X, Y = (C*x-J*z)[keep], (C*y-K*z)[keep]
        if Y.sum()<=0:
            continue
        # Sum the projected observations themselves, including unequal
        # stretch exposures and the full covariance of the signed residual.
        def by_window(values):
            return np.bincount(group[j][keep],weights=values)

        f = by_window((b*m)[keep]**2)
        f /= f.sum()
        u, v0 = by_window(X)-f*X.sum(), by_window(Y)-f*Y.sum()
        xx, yy, xy = u@u+(f@f)*(X@X), v0@v0+(f@f)*(Y@Y), u@v0+(f@f)*(X@Y)
        loss = (X.sum()-t*Y.sum())**2/(xx-2*t*xy+t*t*yy)
        w = np.exp(-.5*(loss-loss.min()))
        p[row] = w@((1+t)/2)/w.sum()
    return p


def test_orientation_projects_error_after_deleting_the_scored_stretch():
    from dataclasses import replace
    from haploom.emissions import _direction, _moments

    # Only the first stretch contains complete fourth-order information.
    # The third library is balanced and still informs the nuisance estimate.
    ad = np.array([[[7,2],[8,3],[9,2],[2,1],[2,1],[3,0],[2,1],[-1,8]],
                   [[5,3],[2,4],[1,4],[1,2],[0,3],[1,2],[0,2],[2,1]],
                   [[4,4],[3,2],[5,5],[1,2],[1,2],[1,1],[3,0],[0,3]]],np.int32)
    group = np.array([0,0,0,1,1,1,2,2])
    shape = np.array([2.,3.,4.])
    law = ReadLaw("beta",np.array([.025,.04,.015]),shape/8,1/9,np.full(3,.4))
    p = _direct_orientation(ad,law,group)
    assert np.ptp(p) > .01
    # Zero fourth-order support leaves the symmetric prior in this stretch.
    assert_allclose(p[1],.5,rtol=1e-9,atol=1e-9)
    code = np.array([1,-1,1,-1,1,-1,1,-1])
    stats = np.zeros((13,3,6))
    _moments(np.where(code[None,:,None]>0,ad,ad[:,:,::-1]),law,code,group,stats)
    fit = ReadFit((replace(law,direction=_direction(stats)),),np.ones(1),np.zeros(1),
                  dict(origin_bp=1,fold_bp=10,held_starts=[11,31,71]))
    labels = fit.coding(np.full(4,"A"),np.full(4,"C"),np.array([1,11,31,71]))
    assert_array_equal(labels, [1,7,13,19])
    # The saved first markers need not lie at the bin boundaries. Only
    # restoration and fitting may traverse them, even for sparse gathers.
    class Starts(list):
        scanned = 0

        def __iter__(self):
            self.scanned += 1
            return super().__iter__()

    starts = Starts([15,39,72])
    restored = replace(fit, diagnostics={**fit.diagnostics, "held_starts": starts})
    for sites, expected in (([71,35,20,8,75], [19,13,7,1,19]), ([10,11,21,31,51], [1,7,1,13,1])):
        assert_array_equal(restored.coding(["C"]*5, ["A"]*5, sites), -np.array(expected))
    assert starts.scanned == 1
    gl,_ = emissions(np.tile([2,0],(3,4,1)),fit,independent=True,coding=labels)
    # Two REF reads under Beta(shape, 8-shape). The direct reductions
    # differ from the pooled subtraction by much less than a read of evidence.
    alpha = shape[:,None]
    het = (p*(8-alpha)*(9-alpha)+(1-p)*alpha*(alpha+1))/72
    assert_allclose(np.exp(gl[:,:,1]-gl[:,:,0]),het/(1-law.error[:,None])**2,
                    rtol=1e-8,atol=1e-8)


def test_sparse_workspace_counts_distinct_supported_folded_pairs_per_library():
    from haploom.emissions import sparse_workspace

    big = np.iinfo(np.int32).max
    ad = np.array([[[31,1],[32,1],[1,32],[31,2],[-1,42],[big,big]],
                   [[16,16],[1,32],[32,1],[0,0],[44,-1],[big,1]]],np.int32)
    passing = np.ones(ad.shape[1],bool)
    assert sparse_workspace(ad[:0],passing) == sparse_workspace(ad[:,:0],passing[:0]) == 0
    assert sparse_workspace(ad,~passing) == 0
    assert sparse_workspace(ad,passing) == sparse_workspace(ad[:,:,::-1],passing) == 5*256
    passing[3] = passing[5] = False
    assert sparse_workspace(ad,passing) == 2*256


def test_model_average_is_taken_before_centering():
    models = tuple(ReadLaw("candidate",np.array([e]),np.array([.5]),0.,np.array([.5])) for e in (.005,.1))
    gl,_ = emissions(np.array([[[4,1]]],np.int32),ReadFit(models,np.array([.2,.8]),np.zeros(2),{}))
    p = .2*binom.pmf(1,5,[.005,.5,.995]) + .8*binom.pmf(1,5,[.1,.5,.9])
    # Centering the candidates separately changes the implied odds.
    assert_allclose(gl[0,0],np.log(p/p.max()),rtol=1e-9,atol=1e-9)


@pytest.mark.parametrize("sites", [0,1,24])
def test_empty_folds_and_depth_one_cannot_identify_a_read_law(sites):
    ad = np.zeros((4,sites,2),np.int32)
    ad[1:,:,0] = 1
    fit = fit_reads(ad,np.arange(1,sites+1))
    assert fit.diagnostics["status"] == "fixed"
    assert fit.diagnostics["reason"]
    if sites == 24:
        assert fit.diagnostics["train"] == fit.diagnostics["held"] == 36
        assert fit.diagnostics["max_training_depth"] == 1
    else:
        assert "max_training_depth" not in fit.diagnostics
    ll, seen = emissions(ad,fit)
    assert ll.shape == (4,sites,3) and int(seen.sum()) == 3*sites
    if sites:
        assert not ll[0].any()


@pytest.mark.parametrize("fail_all", [False, True])
def test_first_success_initializes_only_supported_later_models(monkeypatch, fail_all):
    from haploom import emissions as source

    # Four training pairs in each of two informative libraries. At depth
    # six, freely imbalanced beta models have too few folded moments.
    ad = np.full((3,96,2), -1, np.int32)
    a = np.resize([0,0,0,0,0,1,1,2,2,3,3,3], (2,96))
    ad[:2] = np.stack((6-a,a),axis=2)
    bp = np.arange(1,97)
    starts, batches = [], []
    candidate = source._candidate

    def fit(hist, start, *spec, **kwargs):
        # Reproduce numerical failures without depending on a particular
        # fit becoming ill-conditioned on this platform.
        starts.append(start.name)
        if fail_all or spec == (False,False,True):
            raise RuntimeError("did not converge")
        if spec == (True,False,False):
            raise FloatingPointError("nonfinite objective")
        return candidate(hist, start, *spec, **kwargs)

    def ordered(fn, specifications, additional_bytes, parts):
        batches.append((tuple(specifications),additional_bytes))
        return [fn(spec) for spec in reversed(specifications)][::-1]

    monkeypatch.setattr(source,"_candidate",fit)
    result = source.fit_read_tiles(lambda: [(ad,bp)],3,map_fits=ordered)
    d = result.diagnostics
    assert d["max_training_depth"] == 6
    assert d["failures"]["shared_beta"] == d["failures"]["sample_beta"] == "insufficient folded moments"
    assert d["failures"]["shared_binomial_fair"] == "did not converge"
    if fail_all:
        assert starts == ["initial"]*6 and [len(work) for work,_ in batches] == [1]*6
        assert d["status"] == "fixed" and d["reason"] == "no converged finite candidates"
    else:
        assert starts == ["initial"]*2 + ["sample_binomial_fair"]*4
        expected = ((False,False,False), (True,False,False), (False,True,True), (True,True,True))
        # Finish the two remaining binomial fits before passing their
        # available parameters to the corresponding dispersed fits.
        assert [len(work) for work,_ in batches] == [1, 1, 2, 2]
        assert batches[-2][0] + batches[-1][0] == expected
        assert all(space == (2 << 20) + 96*8 + 4096*3 for _, space in batches)
        assert d["failures"]["sample_binomial"] == "nonfinite objective"
        assert d["models"][0] == "sample_binomial_fair"
        assert list(d["iterations"]) == d["models"]


def test_profiled_error_effects_and_site_reflection_are_reproducible():
    # Two library types assigned to alternating rows. Neither labels nor
    # generating parameters are supplied to the fitter.
    rng = np.random.default_rng(3452)
    n,l = 6,2400
    bp = 1 + 10000*np.arange(l)
    gt = rng.choice(3,size=(n,l),p=[.3,.4,.3])
    e = np.tile([.004,.07],n//2)[:,None]
    prob = np.where(gt==1,.5,np.where(gt==0,e,1-e))
    d = rng.poisson(15,size=gt.shape)
    a = rng.binomial(d,prob)
    ad = np.stack((d-a,a),axis=-1).astype(np.int32)
    fit = fit_reads(ad,bp)
    assert fit.diagnostics["status"] == "fitted"
    assert fit.diagnostics["train"] + fit.diagnostics["held"] == np.sum(d>0)
    assert sum(fit.diagnostics["exposure"]) == fit.diagnostics["held"]
    # Poisson exposure is around 10,000 homozygous reads per fit row.
    assert np.max(np.abs(fit.error-e[:,0])) < .025
    moved = ad[::-1].copy()
    moved[:,1::3] = moved[:,1::3,::-1]
    changed = fit_reads(moved,bp)
    first, seen = emissions(ad,fit)
    second, mask = emissions(moved,changed)
    second[:,1::3] = second[:,1::3,::-1]
    assert_array_equal(seen,mask[::-1])
    # Numerical optimizers can converge in a different final step.
    # Differences should be negligible on the log scale.
    assert_allclose(first,second[::-1],rtol=2e-6,atol=2e-5)
    assert_array_equal(first.argmax(axis=2),second[::-1].argmax(axis=2))


@pytest.mark.parametrize("ad", [np.array([[[0,-2]]]),np.array([[[0,2**31]]]),np.zeros((2,3,2)),np.ones((2,3))])
def test_invalid_input_never_enters_an_emission(ad):
    with pytest.raises(ValueError):
        emissions(ad)


def test_fold_ownership_survives_tiles_gaps_high_depth_and_identical_profiles():
    from haploom.emissions import fit_read_tiles

    rng = np.random.default_rng(9408)
    bp = 1 + np.arange(981)*10_000
    bp[300:] += 1_000_000_000
    p = rng.choice([.015,.42,.985],(4,len(bp)))
    ad = np.stack((rng.poisson(10*(1-p)),rng.poisson(10*p)),axis=-1).astype(np.int32)
    ad[1,:,0][::5] = -1
    ad[2,::250,1] = 70
    ad[3] = ad[2]  # exact tie, including the high tail
    dense = fit_reads(ad,bp)
    passes = []
    waves = []

    def batches():
        passes.append(1)
        for i in range(0,len(bp),37):
            yield ad[:,i:i+37],bp[i:i+37]

    def reverse(fn, specifications, additional_bytes, parts):
        # Complete the independent fits in the opposite order and collect
        # in specification order, as required of the managed scheduler.
        waves.append(len(specifications))
        return [fn(spec) for spec in reversed(specifications)][::-1]

    split = fit_read_tiles(batches,4,span=(bp[0],bp[-1]),map_fits=reverse)
    # The common fit precedes the remaining three binomial fits.
    # All four dispersions can then start from their matching fits.
    assert waves == [1, 3, 4]
    assert len(passes) == 2
    assert dense.diagnostics["status"] == split.diagnostics["status"] == "fitted"
    for field in ("zero","observed","partial","train","held","exposure","held_starts","models",
                  "max_training_depth","failures","iterations"):
        assert dense.diagnostics[field] == split.diagnostics[field]
    assert dense.diagnostics["max_training_depth"] >= 70
    # A rescheduled fit must retain each candidate's predictive score.
    assert_allclose(dense.diagnostics["scores"],split.diagnostics["scores"],rtol=1e-9,atol=1e-7)
    # Identical training histograms and equivalent held reductions.
    assert_allclose(dense.weights,split.weights,atol=1e-8,rtol=1e-8)
    assert_allclose(split.error[2],split.error[3],atol=1e-8,rtol=1e-8)
    a,valid = emissions(ad,dense)
    b = np.concatenate([emissions(part,split)[0] for part,_ in batches()],axis=1)
    assert_allclose(a,b,atol=1e-7,rtol=1e-8)
    assert_array_equal(a.argmax(axis=2),b.argmax(axis=2))
    assert np.array_equal(valid[2],valid[3])


def test_complete_zero_and_failed_calibration_regions_do_not_change_the_held_axis():
    from haploom.emissions import fit_read_tiles

    bp = np.arange(1, 25)
    ad = np.zeros((2,24,2),np.int32)
    ad[:, :6, 1] = 8
    fit = fit_read_tiles(lambda: [(ad,bp)],2)
    assert fit.diagnostics["status"] == "fixed"
    assert fit.diagnostics["held"] == 0 and fit.diagnostics["train"] == 12
    assert "max_training_depth" not in fit.diagnostics
    # Only held cells now have complete positive depth. A partial pair
    # with an arbitrarily large count cannot create training support.
    ad[:, :6, 0] = -1
    ad[:, 6:12, 1] = 12
    fit = fit_read_tiles(lambda: [(ad,bp)],2)
    assert fit.diagnostics["held"] == 12 and fit.diagnostics["train"] == 0
    assert "max_training_depth" not in fit.diagnostics
    with pytest.raises(ValueError,match="order"):
        fit_read_tiles(lambda: [(ad,bp),(ad,bp)],2,span=(1,24))


def test_absent_rows_are_neutral_during_training_and_application():
    rng = np.random.default_rng(7093)
    n,l = 8,2400
    bp = np.arange(l)*7000+1
    prob = rng.choice([.004,.5,.996], (n,l))
    counts = np.stack((rng.poisson(8*(1-prob)),rng.poisson(8*prob)),axis=2).astype(np.int32)
    more = np.concatenate((counts,np.full((24,l,2),-1,np.int32)))
    before = fit_reads(counts,bp)
    after = fit_reads(more,bp)
    a,_ = emissions(counts,before)
    b,valid = emissions(more,after)
    assert set(after.diagnostics["untrained"]) == set(range(n,n+24))
    # Other samples must not accumulate pseudo-observations for the missing rows.
    assert_allclose(a,b[:n],atol=1e-6,rtol=1e-7)
    assert not valid[n:].any() and not b[n:].any()
