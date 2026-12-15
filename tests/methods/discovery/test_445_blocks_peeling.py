"""M-B03 (Release 4.45.0): O(N) mirror-symmetric local genetic-map peeling in ``partition_blocks``.

Covers (W0-P2 Section 4): Morgan peeling stays active on contigs longer than ``max_total_span``
(A11-01: the 4.44 chromosome-wide ``tot_all <= max_total_span`` gate disabled it), no coldspot/hotspot
block-budget starvation (A11-01/A11-12), sparse regions closing at ``min_information_nats``, the
sparse low-depth information floor, exact agreement of the O(log N) end peel with a brute-force
site-by-site scan, and exact chromosome mirror symmetry and cap invariants throughout.
"""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.science.discovery.blocks import partition_blocks
from haplotype_reconstruction.science.discovery.parameters import BlockPartitionParameters

pytestmark = pytest.mark.method_unit("di01")

_PARAMS = BlockPartitionParameters()
_MAX_TOTAL_SPAN = _PARAMS.max_total_site_factor * _PARAMS.max_sites


def _piecewise_morgans(counts, spans):
    """float64[L]: cumulative Morgans with uniform per-site steps of ``span / count`` in each region."""
    steps = np.concatenate([np.full(n, s / n) for n, s in zip(counts, spans, strict=True)])
    return np.concatenate([[0.0], np.cumsum(steps[1:])])


def _partition(morgans, info):
    """(spans int64[B, 2], block cM float64[B], block sites int64[B]) with mirror symmetry and caps checked."""
    length = len(morgans)
    positions = np.arange(length, dtype=np.int64) * 100
    disc = np.ones(length, dtype=bool)
    spans = partition_blocks(positions, morgans, info, disc)
    reverse = partition_blocks(positions[-1] - positions[::-1], morgans[-1] - morgans[::-1], info[::-1], disc)
    np.testing.assert_array_equal(spans, length - reverse[::-1, ::-1])
    assert spans[0, 0] == 0 and spans[-1, 1] == length and np.all(spans[1:, 0] == spans[:-1, 1])
    sites = spans[:, 1] - spans[:, 0]
    assert np.all(sites <= _PARAMS.max_sites) and np.all(sites - 1 <= _MAX_TOTAL_SPAN)
    cm = np.array([100.0 * (morgans[b - 1] - morgans[a]) for a, b in spans])
    return spans, cm, sites


def test_a11_01_morgan_peeling_active_above_max_total_span_arm_centromere_arm():
    # 20,000 sites >> max_total_span = 3,200: 25 cM arm + 0.5 cM centromere + 25 cM arm, 0.6 nats per site.
    morgans = _piecewise_morgans([5000, 10000, 5000], [0.25, 0.005, 0.25])
    spans, cm, sites = _partition(morgans, np.full(20000, 0.6))
    arm = (spans[:, 1] <= 5000) | (spans[:, 0] >= 15000)
    centromere = (spans[:, 0] >= 5000) & (spans[:, 1] <= 15000)
    assert cm[arm].max() <= 0.26
    assert 0.24 <= np.median(cm[arm]) <= 0.25 + 1e-9
    # The coldspot collapses into a few balanced cap-sized blocks, not ~100 equal-information crumbs.
    assert centromere.sum() <= 15
    assert sites[centromere].min() >= 700


@pytest.mark.parametrize(
    ("cold", "hot", "cold_morgans", "hot_morgans", "info"),
    [(15000, 5000, 0.01, 0.49, 0.5), (2250, 750, 0.005, 0.095, 0.8)],
)
def test_a11_01_asymmetric_coldspot_hotspot_no_budget_starvation(cold, hot, cold_morgans, hot_morgans, info):
    # Above and below max_total_span: the coldspot end must not starve the hotspot end of blocks.
    morgans = _piecewise_morgans([cold, hot], [cold_morgans, hot_morgans])
    spans, cm, sites = _partition(morgans, np.full(cold + hot, info))
    coldspot = spans[:, 1] <= cold
    hotspot = spans[:, 0] >= cold
    assert np.median(sites[coldspot]) >= 750
    # The 4.44 global budget inflated these hotspot blocks to 1.64-2.35 cM.
    assert cm[hotspot].max() <= 0.55


def test_a11_01_tenfold_snp_density_variation():
    # 10k dense sites over 5 cM, then 2k sparse sites over 45 cM; 0.8 nats per site (25 nats = 32 sites).
    morgans = _piecewise_morgans([10000, 2000], [0.05, 0.45])
    spans, cm, _ = _partition(morgans, np.full(12000, 0.8))
    sparse = spans[:, 0] >= 10000
    # Sparse blocks close at ~25 nats (~0.70 cM), not at the 4.44 3.24 cM.
    assert cm[sparse].max() <= 0.80


def _bruteforce_end_peel(morgans, info, params, eps_m, eps_i):
    """Site-by-site 4.44-style scan of the first block peeled from index 0 of a desert-free segment."""
    n = len(morgans)
    max_k = max(1, min(params.max_sites, n, _MAX_TOTAL_SPAN + 1))
    min_k = min(params.min_sites, max_k)
    j = min_k - 1
    cum_info = float(np.sum(info[: j + 1]))
    while j + 1 < max_k:
        next_span = float(morgans[j + 1] - morgans[0])
        cur_span = float(morgans[j] - morgans[0])
        if cum_info >= params.min_information_nats - eps_i and (
            next_span > params.target_morgans + eps_m or cur_span >= params.target_morgans - eps_m
        ):
            return j + 1
        j += 1
        cum_info += float(info[j])
    return max_k


def test_a11_12_local_peel_matches_bruteforce_and_preserves_sparse_lowdepth_info_floor():
    # Sparse low depth (1,500 sites over 100 cM, 0.25 nats per site): blocks close on information, ~100 sites.
    spans, _, sites = _partition(_piecewise_morgans([1500], [1.0]), np.full(1500, 0.25))
    assert 14 <= len(spans) <= 16
    assert 95 <= np.median(sites) <= 105

    # Random desert-free maps (gaps < soft desert, flat runs included): the outer blocks at both ends are the
    # O(log N) searchsorted peels, which must equal the brute-force scan exactly.
    rng = np.random.default_rng(445)
    for _ in range(40):
        length = int(rng.integers(1500, 4000))
        steps = rng.uniform(0.0, 2e-4, size=length - 1) * (rng.random(length - 1) > 0.1)
        morgans = np.concatenate([[0.0], np.cumsum(steps)])
        info = rng.uniform(0.05, 1.5, size=length)
        spans, _, _ = _partition(morgans, info)
        reverse_morgans = morgans[-1] - morgans[::-1]
        eps_m = 1e-11 * max(1.0, float(morgans[-1]))
        eps_i = 1e-12 * max(1.0, 0.5 * (float(np.cumsum(info)[-1]) + float(np.cumsum(info[::-1])[-1])))
        assert spans[0, 1] == _bruteforce_end_peel(morgans, info, _PARAMS, eps_m, eps_i)
        assert length - spans[-1, 0] == _bruteforce_end_peel(reverse_morgans, info[::-1], _PARAMS, eps_m, eps_i)
