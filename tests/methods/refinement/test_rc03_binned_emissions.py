"""RC03: Morgan surrogate block sub-binning and the binned surrogate emissions."""

import numpy as np
import pytest

from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("rc03")


def reference_binned(panels, evidence, site_bins, bin_counts):
    """Per block (S, R(R+1)/2, m_b) sums over each sub-bin's kept sites with informative evidence of the robust term
    of the pair's code: hard dosage when every row is called at the block's kept sites, else the predictive pair code
    (one latent allele only for a row paired with itself). Bins restart at every block."""
    table = B.emission_table(evidence)
    kept_all, _ = B.objective_sites(panels)
    info = B.informative(evidence, kept_all)
    out, offset = [], 0
    for panel, sb, m_b in zip(panels, site_bins, bin_counts, strict=True):
        inference = np.asarray(panel.inference, np.int64)
        kept = np.asarray(panel.kept)
        full = bool(np.all(inference[:, kept] >= 0))
        R, L = inference.shape
        block = np.zeros((len(evidence), R * (R + 1) // 2, int(m_b)))
        coded = np.where(inference >= 0, inference, -2 - np.arange(R)[:, None])
        for r2 in range(R):
            for r1 in range(r2 + 1):
                codes = B.pair_code(coded[r1], coded[r2]) if not full else inference[r1] + inference[r2]
                for site in range(L):
                    use = info[:, offset + site]
                    block[use, r2 * (r2 + 1) // 2 + r1, int(sb[site])] += table[use, offset + site, codes[site]]
        out.append(block)
        offset += L
    return out


@pytest.mark.parametrize(
    "threshold, max_bins, expected_m",
    [
        # Each block has 10 sites spaced 20 kb at 1 cM/Mb -> span = 9 * 0.0002 = 0.0018 M (0.18 cM).
        (0.0025, 4, 1),
        (0.0018, 4, 1),  # exact threshold boundary snaps to m_b = 1
        (0.0010, 4, 3),
        (0.0006, 4, 3),
        (0.0002, 4, 3),  # largest odd centred grid within the cap
        (0.0002, 2, 1),  # a pair of outer bins needs room for a central bin
    ],
)
def test_surrogate_bin_counts_follow_morgan_span_and_cap(threshold, max_bins, expected_m):
    syn = B.make_component(31, founders=2, blocks=3, sites=10, samples=2)
    ws = B.workspace(syn, surrogate_one_bin_morgans=threshold, surrogate_max_bins_per_block=max_bins)
    np.testing.assert_array_equal(ws.bin_counts, [expected_m, expected_m, expected_m])
    assert [e.shape[2] for e in ws.emissions] == [expected_m, expected_m, expected_m]


@pytest.mark.parametrize("uncalled", [0.0, 0.3])
@pytest.mark.parametrize("threshold", [0.0025, 0.0004])
def test_binned_emissions_sum_the_robust_pair_terms_per_bin(uncalled, threshold):
    syn = B.make_component(32, founders=3, blocks=3, sites=7, samples=5, uncalled=uncalled, extra_rows=1, missing=0.2)
    ws = B.workspace(syn, surrogate_one_bin_morgans=threshold, surrogate_max_bins_per_block=4)
    expected = reference_binned(syn.panels, syn.evidence, ws.site_bins, ws.bin_counts)
    assert len(ws.emissions) == len(expected)
    for actual, wanted in zip(ws.emissions, expected):
        assert actual.shape == wanted.shape
        # A few terms built from float32 likelihoods can differ by about 6e-8 nats.
        np.testing.assert_allclose(actual, wanted, rtol=0, atol=2e-7)


def test_level_bin_floor_is_level_and_site_count_independent():
    from haplotype_reconstruction.science.assembly.refinement.parameters import RefinementParameters
    from haplotype_reconstruction.science.assembly.refinement.run import bin_floor

    syn = B.make_component(33, founders=2, blocks=5, sites=40, samples=2)
    config = RefinementParameters()
    assert config.surrogate_one_bin_morgans == 0.0025
    assert config.surrogate_max_bins_per_block == 4
    assert bin_floor(1, syn.panels, config) == bin_floor(2, syn.panels, config) == bin_floor(3, syn.panels, config) == 1
