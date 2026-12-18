"""The tiled A step hands the emissions it built to the switching part (fixed-K fits, 4.50).

In the chunked emission modes the tiled pass builds every sample's per-bin state emissions to test the
non-switching certificate. While they fit ``_ASSIGN_KEEP_BYTES`` it keeps them, and a sample that fails the
certificate goes to the switch-aware Viterbi on its kept column instead of rebuilding them. The reference here is the
unit-chunk emission mode, in which every sample takes the unchanged per-sample route (its own emission fill, its own
certificate): the two tabulations describe the same emissions, so the A step must agree.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.discovery import panel
from haplotype_reconstruction.science.discovery.fixed_k import assign as fk_assign
from haplotype_reconstruction.science.discovery.fixed_k import fit as fk_fit
from haplotype_reconstruction.science.discovery.parameters import FixedKModelParameters
from tests.methods.discovery import _discovery_builders as B

# Per-sample costs are sums of per-site log probabilities added in another order by the two tabulations: 1e-9
# relative lies far above that rounding and far below the tie quantum.
TOL = dict(rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("k,kept", [(4, True), (20, False)])
@pytest.mark.parametrize("threads", [1, 3])
def test_tiled_a_step_with_kept_emissions_equals_the_per_sample_route(k, kept, threads):
    n, length = 40, 480
    sim = B.simulate_block(45401 + k, n=n, length=length, k=k, depth=3.0)
    obs = sim.observed.copy()
    obs[0, :] = False  # an uninformative sample
    # A panel whose rows trade places half way: most samples have to switch rows, so they fail the certificate.
    h_test = panel.unique_rows(sim.founders.astype(np.int64)).copy()
    half = length // 2
    h_test[:, half:] = np.roll(h_test[:, half:], 1, axis=0)
    if k >= 2:
        h_test[1, : half // 2] = h_test[0, : half // 2]  # a stretch of identical rows: tied states
    iv = np.full(length - 1, 1e-4, dtype=np.float64)

    def workspace(chunk_sites):
        model = FixedKModelParameters(max_bin_morgans=0.0004, pattern_chunk_sites=chunk_sites)
        return fk_fit.prepare_workspace(
            sim.likelihoods, obs, model, bin_reset=B.BIN_RESET, intervals=iv, threads=threads
        )

    unit, tiled = workspace(1), workspace(6)
    assert fk_assign._emission_mode(unit) in (0, 1) and fk_assign._emission_mode(tiled) in (2, 3)
    assert unit.n_bins == tiled.n_bins
    n_states = len(h_test) * (len(h_test) + 1) // 2 + len(h_test) + 1
    assert (8 * tiled.n_bins * n_states * fk_assign._ASSIGN_TILE <= fk_assign._ASSIGN_KEEP_BYTES) == kept

    a_ref, c_ref, u_ref, m_ref, r_ref = fk_assign.assign(unit, h_test, with_ties=True, with_bins=True)
    tiled.fit_schedule_counts["cert_hits"] = 0
    tiled.fit_schedule_counts["cert_total"] = 0
    a_got, c_got, u_got, m_got, r_got = fk_assign.assign(tiled, h_test, with_ties=True, with_bins=True)
    switching = tiled.fit_schedule_counts["cert_total"] - tiled.fit_schedule_counts["cert_hits"]
    assert switching >= n // 4  # the switching part ran for many samples
    assert np.diff(r_got.seg_offsets).max() > 1  # and some of them change state inside the block

    assert_array_equal(a_got, a_ref)
    assert_allclose(u_got, u_ref, **TOL)  # mean unknown copies per sample
    assert_array_equal(m_got, m_ref)  # tied state sets
    assert_allclose(c_got, c_ref, **TOL)
    for name in ("seg_offsets", "seg_bstart", "seg_bstop", "seg_a", "seg_b", "seg_cat", "tie_offsets", "tie_states"):
        assert_array_equal(getattr(r_got, name), getattr(r_ref, name), err_msg=name)
