"""RC03: the surrogate bin size and the binned surrogate emissions."""

import math

import numpy as np
import pytest

from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("rc03")


def reference_binned(panels, evidence, bin_size):
    """Per block (S, R(R+1)/2, bins) sums over each bin's kept sites with informative evidence of the robust term of
    the pair's code: hard dosage when every row is called at the block's kept sites, else the predictive pair code
    (one latent allele only for a row paired with itself). Bins restart at every block."""
    table = B.emission_table(evidence)
    kept_all, _ = B.objective_sites(panels)
    info = B.informative(evidence, kept_all)
    out, offset = [], 0
    for panel in panels:
        inference = np.asarray(panel.inference, np.int64)
        kept = np.asarray(panel.kept)
        full = bool(np.all(inference[:, kept] >= 0))
        R, L = inference.shape
        bins = math.ceil(L / bin_size)
        block = np.zeros((len(evidence), R * (R + 1) // 2, bins))
        coded = np.where(inference >= 0, inference, -2 - np.arange(R)[:, None])
        for r2 in range(R):
            for r1 in range(r2 + 1):
                codes = B.pair_code(coded[r1], coded[r2]) if not full else inference[r1] + inference[r2]
                for site in range(L):
                    use = info[:, offset + site]
                    block[use, r2 * (r2 + 1) // 2 + r1, site // bin_size] += table[use, offset + site, codes[site]]
        out.append(block)
        offset += L
    return out


@pytest.mark.parametrize(
    "min_sites, max_bins, expected",
    [(1, 100, 1), (3, 100, 3), (1, 5, 6), (2, 7, 5), (8, 7, 8)],  # L_c = 30 sites: ceil(30 / max_bins) vs the floor
)
def test_bin_size_is_the_larger_of_the_floor_and_the_length_over_max_bins(min_sites, max_bins, expected):
    syn = B.make_component(31, founders=2, blocks=3, sites=10, samples=2)
    ws = B.workspace(syn, min_sites_per_bin=min_sites, max_bins=max_bins)
    assert ws.bin_size == expected == max(min_sites, math.ceil(30 / max_bins))


@pytest.mark.parametrize("uncalled", [0.0, 0.3])
@pytest.mark.parametrize("bin_size", [1, 3])
def test_binned_emissions_sum_the_robust_pair_terms_per_bin(uncalled, bin_size):
    syn = B.make_component(32, founders=3, blocks=3, sites=7, samples=5, uncalled=uncalled, extra_rows=1, missing=0.2)
    ws = B.workspace(syn, min_sites_per_bin=bin_size, max_bins=1000)
    expected = reference_binned(syn.panels, syn.evidence, bin_size)
    assert len(ws.emissions) == len(expected)
    for actual, wanted in zip(ws.emissions, expected):
        assert actual.shape == wanted.shape  # bins restart in every block: ceil(7 / bin) bins each
        # A few terms built from float32 likelihoods can differ by about 6e-8 nats.
        np.testing.assert_allclose(actual, wanted, rtol=0, atol=2e-7)


def test_level_bin_floor_uses_chromosome_resolution_at_levels_one_and_two():
    from haplotype_reconstruction.science.assembly.refinement.parameters import RefinementParameters
    from haplotype_reconstruction.science.assembly.refinement.run import bin_floor

    syn = B.make_component(33, founders=2, blocks=5, sites=40, samples=2)  # 200 chromosome sites
    config = RefinementParameters(proposal_max_bins=8, proposal_min_sites_per_bin=10)
    assert bin_floor(1, syn.panels, config) == bin_floor(2, syn.panels, config) == 25  # ceil(200 / 8)
    assert bin_floor(3, syn.panels, config) == 10
    config = RefinementParameters(proposal_max_bins=100, proposal_min_sites_per_bin=10)
    assert bin_floor(1, syn.panels, config) == 10  # the floor wins when the chromosome is short
