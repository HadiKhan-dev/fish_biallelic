"""LS01: the diploid copying model and the block log likelihood (docs/methods/selection.md#ls01).

Spec: each homologue copies a founder row or the unknown state (Bernoulli(1/2) alleles), prior pi = ((1 - u) f, u),
redraw probability r = 1 - exp(-g x Morgans) per interval, emissions are the genotype likelihoods of the pair's
dosage, unobserved cells emit 1 (missing evidence is neutral); ordered recurrence products with a direct-division
fallback for subnormal normalisers; the copying likelihood is distinct from the regularised selection objective;
cost O(N L S^2) per sample-site pass (no exponential blow-up in K).
"""

import numpy as np
import pytest

import selection_ls_builders as B
from haplotype_reconstruction.science.selection.fit import fit_fixed
from haplotype_reconstruction.science.selection.objective import regularizer
from haplotype_reconstruction.science.selection.parameters import PathSearchParameters
from haplotype_reconstruction.science.shared.copying_model import COUNTS, PathWorkspace, log_likelihood

pytestmark = pytest.mark.method_unit("ls01")

# Likelihood comparisons: the reference and the kernel add the same terms in different orders; rtol=1e-9 / atol=1e-10
# is above float ULP/FMA/SIMD drift of ~100 log terms and well below any meaningful nats difference.
RTOL = 1e-9
ATOL = 1e-10


def _block(seed, k, n=10, length=9, depth=3.0):
    rng = np.random.default_rng(seed)
    data = B.simulate_block(rng, n=n, length=length, k=k, depth=depth)
    data["observed"][0, :] = False  # a sample with no depth
    data["gl"][0, :] = 1.0 / 3.0
    data["intervals"] = B.intervals(rng, length)
    data["frequencies"] = rng.dirichlet(np.ones(k) * 2.0)
    return data


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_log_likelihood_matches_reference(seed, k):
    d = _block(seed, k)
    prepared = B.prepared(d["gl"], d["observed"], d["intervals"], rate=3.0, unknown_mass=0.01)
    rates = B.redraw_probabilities(d["intervals"], 3.0)
    expected = B.loglik(d["founders"], d["frequencies"], d["gl"], d["observed"], rates, 0.01).sum()
    got = log_likelihood(d["founders"], d["frequencies"], prepared)
    np.testing.assert_allclose(got, expected, rtol=RTOL, atol=ATOL)
    # The fit workspace's forward pass gives the same total.
    state = PathWorkspace(k, prepared).state(d["founders"], d["frequencies"], COUNTS)
    np.testing.assert_allclose(state["log_likelihood"], expected, rtol=RTOL, atol=ATOL)


def test_missing_evidence_is_neutral():
    d = _block(7, 3)
    panel, f = d["founders"], d["frequencies"]
    base = log_likelihood(panel, f, B.prepared(d["gl"], d["observed"], d["intervals"]))
    # Arbitrary values in unobserved cells change nothing.
    noisy = d["gl"].copy()
    rng = np.random.default_rng(0)
    noisy[~d["observed"]] = rng.uniform(0.0, 1.0, size=(np.count_nonzero(~d["observed"]), 3))
    other = log_likelihood(panel, f, B.prepared(noisy, d["observed"], d["intervals"]))
    np.testing.assert_allclose(other, base, rtol=RTOL, atol=ATOL)
    # A sample without any observed site contributes log 1 = 0: removing it leaves the total unchanged.
    rest = log_likelihood(panel, f, B.prepared(d["gl"][1:], d["observed"][1:], d["intervals"]))
    np.testing.assert_allclose(rest, base, rtol=RTOL, atol=ATOL)
    # A block with no observation at all has log likelihood 0.
    empty = np.zeros_like(d["observed"])
    zero = log_likelihood(panel, f, B.prepared(np.full_like(d["gl"], 1 / 3), empty, d["intervals"]))
    assert abs(zero) <= 1e-10  # exact 0 up to rounding of normalised transitions


@pytest.mark.parametrize("k", [2, 8, 30])
def test_independent_sites_limit_r_equals_one(k):
    """A redraw at every interval (r = 1) makes sites independent: log L = sum_n sum_l log sum_ab pi_a pi_b e(a, b).
    K = 30 also checks the declared polynomial cost (S^2 states per site)."""
    rng = np.random.default_rng(k)
    n, length = 6, 7
    d = B.simulate_block(rng, n=n, length=length, k=k, depth=2.0)
    f = rng.dirichlet(np.ones(k))
    huge = np.full(length - 1, 1e6)  # 1 - exp(-3e6) is exactly 1 in float64
    prepared = B.prepared(d["gl"], d["observed"], huge)
    np.testing.assert_array_equal(prepared.rates, 1.0)  # exact by construction of -expm1(-3e6)
    pi = B.state_prior(f, 0.01)
    e = B.emissions(d["founders"], d["gl"], d["observed"])
    expected = np.log(np.einsum("a,b,nlab->nl", pi, pi, e)).sum()
    np.testing.assert_allclose(log_likelihood(d["founders"], f, prepared), expected, rtol=RTOL, atol=ATOL)


def test_no_redraw_limit_r_equals_zero():
    """Without redraws (zero-length intervals) each homologue keeps its state: log L_n = log sum_ab pi_a pi_b prod_l e."""
    rng = np.random.default_rng(11)
    k, n, length = 3, 8, 6
    d = B.simulate_block(rng, n=n, length=length, k=k, depth=2.0)
    f = rng.dirichlet(np.ones(k))
    prepared = B.prepared(d["gl"], d["observed"], np.zeros(length - 1))
    pi = B.state_prior(f, 0.01)
    e = B.emissions(d["founders"], d["gl"], d["observed"])
    expected = np.log(np.einsum("a,b,nab->n", pi, pi, e.prod(axis=1))).sum()
    np.testing.assert_allclose(log_likelihood(d["founders"], f, prepared), expected, rtol=RTOL, atol=ATOL)


def test_symmetries_founders_samples_alleles():
    d = _block(5, 3, n=12)
    panel, f = d["founders"], d["frequencies"]
    base = log_likelihood(panel, f, B.prepared(d["gl"], d["observed"], d["intervals"]))
    # Founder relabelling: rows and frequencies permuted together.
    order = np.array([2, 0, 1])
    relabelled = log_likelihood(panel[order], f[order], B.prepared(d["gl"], d["observed"], d["intervals"]))
    np.testing.assert_allclose(relabelled, base, rtol=RTOL, atol=ATOL)
    # Sample relabelling.
    perm = np.random.default_rng(3).permutation(len(d["gl"]))
    shuffled = log_likelihood(panel, f, B.prepared(d["gl"][perm], d["observed"][perm], d["intervals"]))
    np.testing.assert_allclose(shuffled, base, rtol=RTOL, atol=ATOL)
    # REF/ALT exchange: complemented panel and reversed genotype axis (the unknown copy is symmetric).
    swapped = log_likelihood(1 - panel, f, B.prepared(d["gl"][..., ::-1], d["observed"], d["intervals"]))
    np.testing.assert_allclose(swapped, base, rtol=RTOL, atol=ATOL)


def test_subnormal_normaliser_uses_direct_division():
    """Scaling one observed cell's likelihoods by c = 1e-310 (a subnormal normaliser, whose reciprocal overflows)
    shifts the log likelihood by log c and leaves every posterior statistic unchanged, for that sample and for the
    regular samples sharing its lane block."""
    d = _block(9, 3, n=12)
    panel, f = d["founders"], d["frequencies"]
    sample, site = 3, int(np.flatnonzero(d["observed"][3])[0])
    scaled = d["gl"].copy()
    scaled[sample, site] *= 1e-310
    assert 0 < scaled[sample, site].max() < np.finfo(np.float64).tiny
    base = PathWorkspace(3, B.prepared(d["gl"], d["observed"], d["intervals"])).state(panel, f)
    tiny = PathWorkspace(3, B.prepared(scaled, d["observed"], d["intervals"])).state(panel, f)
    np.testing.assert_allclose(tiny["log_likelihood"], base["log_likelihood"] + np.log(1e-310), rtol=RTOL, atol=ATOL)
    # Posterior statistics are scale-free; subnormal arithmetic keeps ~1e-13 relative precision, so 1e-9 absolute
    # on O(1)-O(10) counts and gains is far above that and far below any meaningful change.
    for name in ("initial_copy_counts", "redraw_destination_counts", "flip_gains", "occupancy", "conditional_flip_gains"):
        assert np.isfinite(tiny[name]).all(), name
        np.testing.assert_allclose(tiny[name], base[name], rtol=1e-9, atol=1e-9, err_msg=name)


def test_copying_likelihood_is_distinct_from_the_objective():
    """A fit reports the copying log likelihood of its (panel, frequencies) and, separately, the regularised objective
    (log likelihood + regularizer)."""
    d = _block(13, 2, n=16, length=10, depth=4.0)
    prepared = B.prepared(d["gl"], d["observed"], d["intervals"])
    fit = fit_fixed(d["founders"], None, prepared, PathSearchParameters())
    np.testing.assert_allclose(fit.log_likelihood, log_likelihood(fit.panel, fit.frequencies, prepared), rtol=RTOL, atol=ATOL)
    penalty = regularizer(fit.panel, fit.frequencies)
    assert penalty < -1.0  # a K = 2 dictionary code on 10 sites costs several nats
    np.testing.assert_allclose(fit.objective, fit.log_likelihood + penalty, rtol=RTOL, atol=ATOL)
