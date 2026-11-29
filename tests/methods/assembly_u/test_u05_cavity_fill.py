"""u05: leave-bin-out cavity fills (candidate fills of unknown founder alleles).

Spec (docs/methods/assembly.md#u05 and the cavity module): pair-state weights come from complete, informative sites
outside the focal bin (prefix plus suffix of the bin statistics); every unresolved allele of the focal site is
enumerated with Bernoulli(q) priors and samples mix their pair weights before multiplying; a founder that is not
observably separated from every other founder outside the bin cannot be filled, so a single-bin multi-founder block
has no fills.
"""

import itertools

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.alleles import site_posterior
from haplotype_reconstruction.science.assembly.completion.cavity_fill import (
    cavity_fill,
    diploid_genotype_distributions,
    site_log_emissions,
)
from haplotype_reconstruction.science.assembly.completion.observation import unordered_pairs
from haplotype_reconstruction.science.assembly.completion.parameters import CavityFillParameters
from haplotype_reconstruction.science.shared.emissions import CENTRED_FLOOR
from tests.methods.assembly_u._builders import genotype_scoring

pytestmark = pytest.mark.method_unit("u05")

RULE = CavityFillParameters()  # 50-site bins


def block(rng, *, sites=100, founders=3, n=30, unknown=((2, 10),), strength=0.97, identical_outside=None):
    truth = rng.integers(0, 2, size=(founders, sites)).astype(np.int8)
    for f in range(founders):  # founders differ at several sites of every bin
        truth[f, f::founders] = 1 - truth[(f + 1) % founders, f::founders]
    if identical_outside is not None:
        a, b, focal = identical_outside
        outside = np.ones(sites, bool)
        outside[focal * RULE.snps_per_bin:(focal + 1) * RULE.snps_per_bin] = False
        truth[b, outside] = truth[a, outside]
    called = np.ones_like(truth, dtype=bool)
    for f, s in unknown:
        called[f, s] = False
    pairs = unordered_pairs(founders)
    states = np.arange(n) % len(pairs)
    dosage = truth[pairs[states, 0]] + truth[pairs[states, 1]]
    evidence = genotype_scoring(dosage, strength=strength).astype(np.float64)
    q = np.where(called, truth, 0.5).astype(np.float64)
    return q, called, evidence, np.ones((n, sites), bool), truth


def test_pair_genotype_distributions_closed_form(rng):
    q = rng.random((4, 6))
    d = diploid_genotype_distributions(q)
    np.testing.assert_allclose(d.sum(axis=-1), 1.0, rtol=0, atol=1e-10)
    a, b = 1, 3
    np.testing.assert_allclose(d[a, b, :, 1], q[a] * (1 - q[b]) + (1 - q[a]) * q[b], rtol=1e-9, atol=0)
    np.testing.assert_allclose(d[a, b], d[b, a], rtol=1e-9, atol=1e-10)
    # a founder paired with itself copies one shared allele: no heterozygote
    assert np.all(d[a, a, :, 1] == 0.0)
    np.testing.assert_allclose(d[a, a, :, 2], q[a], rtol=0, atol=0)  # by construction: diagonal copies q[a]


def test_site_emissions_are_zero_without_evidence_and_floored(rng):
    q = rng.random((3, 5))
    evidence = np.ones((2, 5, 3))
    evidence[1, :, :] = [1e-9, 1e-9, 2.9]  # strongly homozygous ALT, incompatible with dosage 0
    e = site_log_emissions(evidence, diploid_genotype_distributions(q))
    # a sample without evidence scores log(sum_g P(g)) = 0 (up to the rounding of the three genotype masses' sum)
    np.testing.assert_allclose(e[0], 0.0, rtol=0, atol=1e-10)
    assert np.all(e[1] >= CENTRED_FLOOR)
    certain = np.zeros((3, 5))
    e0 = site_log_emissions(evidence, diploid_genotype_distributions(certain))
    np.testing.assert_allclose(e0[1], CENTRED_FLOOR, rtol=0, atol=0)  # by construction: clamped to CENTRED_FLOOR


def reference_posterior(q, called, evidence, observed, site, snps_per_bin):
    """The documented cavity posterior of every unresolved allele at ``site``, written directly (small K)."""
    founders, sites = q.shape
    pairs = unordered_pairs(founders)
    informative = observed & (np.ptp(evidence, axis=2) > 1e-12)
    complete = called.all(axis=0)
    focal_bin = site // snps_per_bin
    outside = np.ones(sites, bool)
    outside[focal_bin * snps_per_bin:(focal_bin + 1) * snps_per_bin] = False
    use = informative & (complete & outside)[None, :]
    dosage = (q[pairs[:, 0]] + q[pairs[:, 1]]).round().astype(int)  # complete sites only are read
    dosage = np.where(complete[None, :], dosage, 0)
    chosen = np.take_along_axis(evidence[:, None, :, :], dosage[None, :, :, None], axis=3)[..., 0]
    log_e = np.maximum(np.log(chosen), CENTRED_FLOOR) * use[:, None, :]
    scores = log_e.sum(axis=2)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    unresolved = np.flatnonzero(~called[:, site])
    log_joint = []
    for assignment in itertools.product((0, 1), repeat=len(unresolved)):
        alleles = np.round(q[:, site]).astype(int)
        alleles[unresolved] = assignment
        d = alleles[pairs[:, 0]] + alleles[pairs[:, 1]]
        d = np.where(pairs[:, 0] == pairs[:, 1], 2 * alleles[pairs[:, 0]], d)
        sample = (weights * evidence[:, site, :][:, d]).sum(axis=1)
        log_joint.append(np.log(sample[informative[:, site]]).sum() + len(unresolved) * np.log(0.5))
    log_joint = np.array(log_joint)
    p = np.exp(log_joint - log_joint.max())
    p /= p.sum()
    codes = np.array(list(itertools.product((0, 1), repeat=len(unresolved))))
    return {int(f): float(p[codes[:, t] == 1].sum()) for t, f in enumerate(unresolved)}


@pytest.mark.parametrize("unknown", [((2, 10),), ((0, 60), (2, 60)), ((0, 70), (1, 70), (3, 70))])
def test_posterior_matches_a_direct_enumeration(rng, unknown):
    q, called, evidence, observed, _ = block(rng, founders=4, n=24, unknown=unknown, strength=0.6)
    evidence = evidence * rng.uniform(0.7, 1.3, size=evidence.shape)  # uneven, weak evidence
    fill = cavity_fill(q, called, evidence, observed, RULE, site_posterior.settings())
    site = unknown[0][1]
    expected = reference_posterior(q, called, evidence, observed, site, RULE.snps_per_bin)
    for founder, value in expected.items():
        # 1e-9 absolute: the same sums in a different order, far below any decision margin
        np.testing.assert_allclose(fill.posterior_alt[founder, site], value, rtol=0, atol=1e-9)
    # called cells publish their own call
    assert np.array_equal(fill.posterior_alt[called], q[called])


def test_strong_outside_evidence_fills_the_true_allele(rng):
    q, called, evidence, observed, truth = block(rng)
    fill = cavity_fill(q, called, evidence, observed, RULE, site_posterior.settings())
    assert fill.filled.tolist() == (~called).tolist()
    assert fill.posterior_alt[2, 10] > 0.99 if truth[2, 10] == 1 else fill.posterior_alt[2, 10] < 0.01


def test_single_bin_multi_founder_block_has_no_fills(rng):
    q, called, evidence, observed, _ = block(rng, sites=40)
    fill = cavity_fill(q, called, evidence, observed, RULE, site_posterior.settings())
    assert not fill.filled.any()


def test_founder_exchangeable_outside_the_bin_is_not_filled(rng):
    # founders 1 and 2 differ only inside bin 0, where founder 2's allele is unknown
    q, called, evidence, observed, _ = block(rng, identical_outside=(1, 2, 0))
    fill = cavity_fill(q, called, evidence, observed, RULE, site_posterior.settings())
    assert not fill.filled.any()
    # the same founder is fillable in a bin where it is separable from every other founder outside
    q, called, evidence, observed, _ = block(rng, identical_outside=(1, 2, 1))
    fill = cavity_fill(q, called, evidence, observed, RULE, site_posterior.settings())
    assert fill.filled[2, 10]


def test_focal_bin_evidence_does_not_enter_the_pair_weights(rng):
    q, called, evidence, observed, _ = block(rng, strength=0.7)
    settings = site_posterior.settings()
    base = cavity_fill(q, called, evidence, observed, RULE, settings)
    changed = evidence.copy()
    others = [s for s in range(RULE.snps_per_bin) if s != 10]
    changed[:, others] = changed[:, others][:, :, ::-1]  # rewrite the rest of the focal bin
    moved = cavity_fill(q, called, changed, observed, RULE, settings)
    # site 10's posterior reads only its own evidence and outside-bin weights: unchanged by construction
    assert moved.posterior_alt[2, 10] == base.posterior_alt[2, 10]


def test_carrier_support_threshold_withholds_a_confident_fill(rng):
    q, called, evidence, observed, _ = block(rng)
    from dataclasses import replace

    strict = replace(RULE, minimum_supporters=1000)
    fill = cavity_fill(q, called, evidence, observed, strict, site_posterior.settings())
    assert not fill.filled.any()
    assert abs(fill.posterior_alt[2, 10] - 0.5) > 0.49  # still confident: support gates release only
