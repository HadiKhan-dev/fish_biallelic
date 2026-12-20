"""Boundary-continuity unit tests for v4.52.0 Wave 1A (Core & Simulation) discontinuity smoothing.

Covers all 7 Tier-1 items owned by W1A-CoreSim:
  - D01-01: core/ties.py continuous quanta (tie_quantum, BlockQuanta.for_scale, quantum, TiePolicy.quantum)
  - D01-02: core/ties.py leader-anchored balls eliminating non-local 4q -> 0 width collapse
  - D01-04: core/ties.py fixed-budget deterministic truncate() eliminating end==cap+1 & start==0 cliffs
  - D02-13: results/read_sharing.py smooth ridge-regularized scale eliminating scale==0 (-inf -> O(1/delta)) cliff
  - D02-16: simulation/design.py & interface/settings/load.py IEEE-754 safe observed_fraction floor
  - D02-17: simulation/pedigree.py fixed-length tie-breaker draws preventing RNG desynchronisation
  - D02-21: simulation/reads.py IEEE-754 safe dropout width & isolated dropout RNG stream
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.interface.settings.load import load_settings
from haplotype_reconstruction.results import read_sharing as results_read_sharing
from haplotype_reconstruction.simulation.design import (
    ReadModel,
    SimulationConfig,
    SimulationDesign,
    SourceSpec,
    _observed_count,
    observed_indices,
)
from haplotype_reconstruction.simulation.pedigree import materialise_founders
from haplotype_reconstruction.simulation.reads import (
    _apply_dropout,
    _dropout_width,
    _fragment_sample,
    _long_read_sample,
    _site_sample,
    read_inputs,
    read_rows,
)


# ---------------------------------------------------------------------------
# D01-01: Continuous tie quanta (zero 2x dyadic jumps)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["nll", "sample"])
def test_d01_01_shared_tie_quantum_continuous_across_dyadic_thresholds(kind: str) -> None:
    assert not hasattr(ties, "_power_of_two_ceiling")
    floor, factor = ties.QUANTUM_KINDS[kind]
    assert factor > 0.0
    for mult in (1.0, 2.0, 4.0, 16.0):
        threshold = (mult * floor) / factor
        for eps in (1e-9, 1e-6):
            q_lo = ties.tie_quantum(threshold * (1.0 - eps), kind)
            q_at = ties.tie_quantum(threshold, kind)
            q_hi = ties.tie_quantum(threshold * (1.0 + eps), kind)
            # Continuous across dyadic thresholds: relative change bounded by ~2*eps, never a 2x jump.
            assert abs(q_hi - q_lo) <= 3.0 * eps * q_at
            assert q_lo <= q_at <= q_hi
            assert_allclose(q_hi, max(floor, factor * threshold * (1.0 + eps)), rtol=1e-9, atol=1e-10)
            bq_hi = ties.BlockQuanta.for_scale(threshold * (1.0 + eps))
            assert getattr(bq_hi, kind) == q_hi  # exact same tie_quantum call by construction
            pol = ties.policy(kind)
            assert pol.quantum(threshold * (1.0 + eps)) == q_hi
    for bad in (math.inf, -math.inf, math.nan):
        with pytest.raises(ValueError):
            ties.tie_quantum(bad, kind)
        with pytest.raises(ValueError):
            ties.BlockQuanta.for_scale(bad)


@pytest.mark.parametrize("kind", ["refine_F", "join_ll", "join_ll_wide", "join_proxy", "beam", "paint"])
def test_d01_01_assembly_quantum_continuous_across_dyadic_thresholds(kind: str) -> None:
    floor, factor = ties.ASSEMBLY_QUANTA[kind]
    assert factor > 0.0
    for mult in (1.0, 2.0, 8.0):
        threshold = (mult * floor) / factor
        eps = 1e-7
        q_lo = ties.quantum(kind, threshold * (1.0 - eps))
        q_at = ties.quantum(kind, threshold)
        q_hi = ties.quantum(kind, threshold * (1.0 + eps))
        assert abs(q_hi - q_lo) <= 3.0 * eps * q_at
        assert_allclose(q_hi, max(floor, factor * threshold * (1.0 + eps)), rtol=1e-9, atol=1e-10)
        pol = ties.policy(kind)
        assert pol.quantum(threshold * (1.0 + eps)) == q_hi
    for bad in (math.inf, -math.inf, math.nan):
        assert ties.quantum(kind, bad) == floor  # non-finite scale returns kind floor by construction


# ---------------------------------------------------------------------------
# D01-02: Leader-anchored tie classes (no non-local 4q -> 0 width collapse)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_d01_02_nonlocal_tail_perturbation_cannot_flip_winner_or_secondary(descending: bool, reverse: bool) -> None:
    q = 0.25
    eps = 1e-6 * q
    # Construct the exact D01-02 trigger: worst tail candidate crosses 4*q while top two sit at 0 and 0.2*q.
    sign = -1.0 if descending else 1.0
    base = [0.0, 0.2 * q, 0.9 * q, 1.8 * q, 2.7 * q, 3.6 * q]
    vals_lo = [sign * v for v in (*base, 4.0 * q - eps)]
    vals_hi = [sign * v for v in (*base, 4.0 * q + eps)]
    secondary = [1, 0, 2, 2, 2, 2, 2]
    content = ["b", "a", "c", "d", "e", "f", "g"]

    tc_lo = ties.tie_classes(vals_lo, q, content=content, secondary=secondary, descending=descending, reverse=reverse)
    tc_hi = ties.tie_classes(vals_hi, q, content=content, secondary=secondary, descending=descending, reverse=reverse)

    # Leader-anchored balls cap every class span <= q, so wide_classes is 0 and tail perturbation never moves class 0.
    assert not tc_lo.wide and tc_lo.wide_classes == 0
    assert not tc_hi.wide and tc_hi.wide_classes == 0
    assert np.all(tc_lo.spans <= q) and np.all(tc_hi.spans <= q)
    assert tc_lo.winner == tc_hi.winner == 1  # secondary preference (0 < 1) preserved on both sides of 4q
    assert tc_lo.members(0).tolist() == tc_hi.members(0).tolist()
    assert tc_lo.order.tolist() == tc_hi.order.tolist()

    # Same invariance through class_sort, class_winner, and TiePolicy.classes.
    items_lo = list(enumerate(vals_lo))
    items_hi = list(enumerate(vals_hi))
    w_lo = ties.class_winner(
        items_lo,
        value=lambda it: it[1],
        quantum=q,
        secondary=lambda it: secondary[it[0]],
        content=lambda it: content[it[0]],
        descending=descending,
        reverse=reverse,
    )
    w_hi = ties.class_winner(
        items_hi,
        value=lambda it: it[1],
        quantum=q,
        secondary=lambda it: secondary[it[0]],
        content=lambda it: content[it[0]],
        descending=descending,
        reverse=reverse,
    )
    assert w_lo[0] == w_hi[0] == 1
    pol = ties.fixed_policy("test.d01_02", q, reverse=reverse)
    p_lo = pol.classes(vals_lo, content=content, secondary=secondary, descending=descending)
    p_hi = pol.classes(vals_hi, content=content, secondary=secondary, descending=descending)
    assert p_lo.winner == p_hi.winner == 1 and p_lo.wide_classes == p_hi.wide_classes == 0


def test_d01_02_every_leader_anchored_class_span_bounded_by_quantum() -> None:
    assert ties.WIDE_CLASS_QUANTA == 4.0  # backward-compatible export preserved
    rng = np.random.default_rng(45202)
    q = 0.1
    for _ in range(25):
        vals = rng.uniform(-5.0, 5.0, size=60)
        tc = ties.tie_classes(vals, q)
        assert tc.wide_classes == 0 and not tc.wide
        assert np.all(np.isfinite(tc.spans)) and np.all(tc.spans <= q)


# ---------------------------------------------------------------------------
# D01-04: Fixed-budget truncate() (no end==cap+1 collapse or start==0 blowup)
# ---------------------------------------------------------------------------


def test_d01_04_truncate_eliminates_cap_collapse_and_start_zero_explosion() -> None:
    q = 0.5
    limit = 3

    # Cliff 1: cut_class growing from end == 2*limit (6) to end == 2*limit + 1 (7) must NOT drop cut_class to start=1.
    vals_cap = [0.0, 2.0, 2.05, 2.1, 2.15, 2.2]  # class 0: [0], class 1: [1..5] (end=6)
    vals_over = [*vals_cap, 2.25]  # class 0: [0], class 1: [1..6] (end=7 > 2*limit)
    tc_cap = ties.tie_classes(vals_cap, q, content=[f"k{i}" for i in range(len(vals_cap))])
    tc_over = ties.tie_classes(vals_over, q, content=[f"k{i}" for i in range(len(vals_over))])
    kept_cap = ties.truncate(list(range(len(vals_cap))), tc_cap, limit)
    kept_over = ties.truncate(list(range(len(vals_over))), tc_over, limit)
    assert len(kept_cap) == limit and len(kept_over) == limit
    assert kept_cap == tc_cap.order[:limit].tolist()
    assert kept_over == tc_over.order[:limit].tolist()

    # Cliff 2: class 0 merging with cut_class (start: 1 -> 0) across threshold +- eps must NOT jump count from 1 to 10.
    eps = 1e-6
    tail = [1.0 + 0.01 * i for i in range(9)]
    vals_sep = [1.0 - q - eps, *tail]  # 2 classes: start = 1, end = 10
    vals_merged = [1.0 - q + eps, *tail]  # 1 class: start = 0, end = 10
    tc_sep = ties.tie_classes(vals_sep, q)
    tc_merged = ties.tie_classes(vals_merged, q)
    kept_sep = ties.truncate(list(range(10)), tc_sep, limit, cap=6)
    kept_merged = ties.truncate(list(range(10)), tc_merged, limit, cap=6)
    assert len(kept_sep) == limit and len(kept_merged) == limit
    assert ties.truncate(list(range(10)), tc_sep, 0) == []


# ---------------------------------------------------------------------------
# D02-13: Smooth ridge-regularized read-sharing Studentisation
# ---------------------------------------------------------------------------


def test_d02_13_template_maximum_and_loo_smooth_at_zero_dispersion() -> None:
    score = np.array([1.0, 2.0, 0.5], dtype=np.float64)
    base_contrib = np.zeros((8, 3), dtype=np.float64)
    # Template 1 has healthy dispersion (scale == 1.0); template 0 has zero dispersion (identical jackknife curves).
    base_contrib[:, 1] = np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.float64) / math.sqrt(8.0)
    base_contrib[:, 2] = np.array([1, 1, -1, -1, 1, 1, -1, -1], dtype=np.float64) / math.sqrt(8.0)

    t0, w0, u0, s0 = results_read_sharing._template_maximum(score, base_contrib)
    assert t0 is not None and math.isfinite(t0) and w0 == 1
    assert_allclose(t0, 2.0, rtol=1e-9, atol=1e-10)
    assert np.all(u0) and np.all(s0 > 0.0)

    # Perturbing template 0 near zero dispersion decays O(delta / floor^2) smoothly to 0 instead of cliffing to 6.4e5.
    for delta in (1e-15, 1e-13, 1e-12):
        pert = base_contrib.copy()
        pert[0, 0] = delta
        pert[1, 0] = -delta
        td, wd, _, _ = results_read_sharing._template_maximum(score, pert)
        assert td is not None and math.isfinite(td)
        assert wd == w0 == 1
        assert_allclose(td, t0, rtol=1e-9, atol=1e-10)

    # Short-lag rounding noise (tiny score[0] = 1e-12, scale[0] = 0 vs 1e-12) must NEVER hijack healthy template 1.
    noise_score = np.array([1e-12, 2.0, 0.5], dtype=np.float64)
    for delta in (0.0, 1e-12, 1e-9):
        pert = base_contrib.copy()
        pert[0, 0] = delta
        pert[1, 0] = -delta
        tn, wn, _, _ = results_read_sharing._template_maximum(noise_score, pert)
        assert wn == 1
        assert_allclose(tn, 2.0, rtol=1e-9, atol=1e-10)

    # Leave-one-out matches _template_maximum at both zero and tiny dispersion.
    part_num = np.array([0.2, 0.5, 0.1], dtype=np.float64)
    part_del = np.zeros_like(base_contrib)
    part_del[:, 1] = 0.25 * base_contrib[:, 1]
    loo_got = results_read_sharing._leave_one_out_maximum(score, base_contrib, part_num, part_del)
    loo_ref = results_read_sharing._template_maximum(score - part_num, base_contrib - part_del)[0]
    assert loo_got is not None and loo_ref is not None and math.isfinite(loo_got)
    assert_allclose(loo_got, loo_ref, rtol=1e-9, atol=1e-10)


def test_d02_13_normal_data_agreement_scale_invariance_and_single_sample_guard() -> None:
    rng = np.random.default_rng(45213)
    contrib = rng.normal(0.0, 1.0, size=(30, 10))
    score = rng.normal(2.0, 1.5, size=10)
    raw_scale = np.sqrt(np.einsum("ij,ij->j", contrib, contrib))
    raw_t = float(np.max(score / raw_scale))

    t_norm, w_norm, _, _ = results_read_sharing._template_maximum(score, contrib)
    # Normal T ~ O(1): ridge distortion is O((1e-6 * T)^2) << 1e-9.
    assert_allclose(t_norm, raw_t, rtol=1e-9, atol=1e-10)

    # Scale invariance across 10 orders of magnitude (large/small pair counts).
    for mult in (1e-4, 1e6):
        t_scaled, w_scaled, _, _ = results_read_sharing._template_maximum(score * mult, contrib * mult)
        assert w_scaled == w_norm
        assert_allclose(t_scaled, t_norm, rtol=1e-9, atol=1e-10)

    # M5: zero-dispersion grid (grid_scale == 0.0) returns None (never fabricates T = 6.4e5, p = 1e-4 or T = 0, p = 1);
    # tiny dispersion perturbations decay linearly O(eps / floor^2) smoothly to 0 as eps -> 0.
    grid = np.array([100.0, 500.0, 2000.0], dtype=np.float64)
    active = np.ones(6, dtype=bool)
    c0 = np.zeros((6, 3), dtype=np.float64)
    p_zero_pos = {"c1": results_read_sharing.SharingProjection(grid, np.array([1.0, 0.5, 0.2]), c0, active)}
    p_all_zero = {"c1": results_read_sharing.SharingProjection(grid, np.zeros(3), c0, active)}
    r_zero_pos = results_read_sharing.pooled_sharing_scan(p_zero_pos, tuple(f"s{i}" for i in range(6)), 421)
    r_all_zero = results_read_sharing.pooled_sharing_scan(p_all_zero, tuple(f"s{i}" for i in range(6)), 421)
    for r_none in (r_zero_pos, r_all_zero):
        assert r_none["T"] is None
        assert r_none["approximate_conditional_p"] is None
        assert r_none["winning_length_bp"] is None
    ts_eps = []
    for eps in (1e-15, 1e-14, 1e-13):
        c_eps = c0.copy()
        c_eps[0, 0] = eps
        c_eps[1, 0] = -eps
        p_eps = {"c1": results_read_sharing.SharingProjection(grid, np.array([1.0, 0.5, 0.2]), c_eps, active)}
        r_eps = results_read_sharing.pooled_sharing_scan(p_eps, tuple(f"s{i}" for i in range(6)), 421)
        assert r_eps["T"] is not None and math.isfinite(r_eps["T"])
        ts_eps.append(float(r_eps["T"]))
    assert 0.0 < ts_eps[0] < 1e-2
    assert_allclose(ts_eps[1] / ts_eps[0], 10.0, rtol=1e-6, atol=1e-10)
    assert_allclose(ts_eps[2] / ts_eps[1], 10.0, rtol=1e-6, atol=1e-10)
    assert results_read_sharing._leave_one_out_maximum(np.array([1.0, 0.5]), np.zeros((4, 2)), np.zeros(2), np.zeros((4, 2))) is None

    # Single active sample (n == 1) has zero jackknife degrees of freedom and returns None from project().
    sharing_one = SimpleNamespace(
        edges=np.array([0, 100, 200], dtype=np.int64),
        pairs=np.array([10.0, 10.0], dtype=np.float64),
        excess=np.array([0.1, 0.2], dtype=np.float64),
        jackknife=SimpleNamespace(
            bins=np.array([0, 1], dtype=np.int64),
            active=np.array([True, False, False], dtype=np.bool_),
            centered=np.zeros((3, 2), dtype=np.float64),
        ),
    )
    assert results_read_sharing.project(sharing_one, parameters=None) is None


# ---------------------------------------------------------------------------
# D02-16: observed_fraction IEEE-754 floor parity (design.py & load.py)
# ---------------------------------------------------------------------------


def test_d02_16_observed_fraction_avoids_ieee754_truncation_cliff(tmp_path) -> None:
    # Exact decimal hazards where int(n * frac) erroneously truncated downward.
    assert _observed_count(100, 0.29) == 29
    assert _observed_count(100, 0.58) == 58
    assert _observed_count(100, 0.0) == 0
    assert _observed_count(100, 1.0) == 100
    assert _observed_count(47, 3.0 / 47.0) == 3

    cohorts_100 = np.ones(100, dtype=np.int64)
    # Continuous across IEEE-754 ulp perturbations around 0.29: count stays 29 (same selected subset for same seed).
    idx_lo = observed_indices(cohorts_100, SimulationDesign(observed_fraction=0.29 - 1e-15), seed=45216)
    idx_at = observed_indices(cohorts_100, SimulationDesign(observed_fraction=0.29), seed=45216)
    idx_hi = observed_indices(cohorts_100, SimulationDesign(observed_fraction=0.29 + 1e-15), seed=45216)
    assert len(idx_lo) == len(idx_at) == len(idx_hi) == 29
    assert_array_equal(idx_lo, idx_at)
    assert_array_equal(idx_at, idx_hi)

    # Parity between SimulationConfig.__post_init__, observed_indices, and interface/settings/load.py at 47 * (3/47).
    frac_three = 3.0 / 47.0
    assert int(47 * frac_three) == 2  # confirms the raw IEEE-754 truncation hazard (47 * (3/47) == 2.9999999999999996)
    cfg = SimulationConfig(
        contigs=("c1",),
        cohorts=(47,),
        source=SourceSpec(file=tmp_path),
        design=SimulationDesign(observed_fraction=frac_three),
    )
    assert cfg.design.observed_fraction == frac_three
    assert len(observed_indices(np.ones(47, dtype=np.int64), cfg.design, seed=7)) == 3

    loaded = load_settings(
        options={
            "input": {"kind": "simulation", "contigs": ["c1"]},
            "simulation": {
                "cohorts": [47],
                "observed_fraction": frac_three,
                "source": {"kind": "file", "file": str(tmp_path)},
            },
        }
    )
    assert loaded.simulation.observed_fraction == frac_three

    # Strictly below 3 (2.9 / 47 -> 2) is still rejected consistently in both design.py and load.py.
    with pytest.raises(SettingsError):
        SimulationConfig(
            contigs=("c1",),
            cohorts=(47,),
            source=SourceSpec(file=tmp_path),
            design=SimulationDesign(observed_fraction=2.9 / 47.0),
        )
    with pytest.raises(SettingsError):
        load_settings(
            options={
                "input": {"kind": "simulation", "contigs": ["c1"]},
                "simulation": {
                    "cohorts": [47],
                    "observed_fraction": 2.9 / 47.0,
                    "source": {"kind": "file", "file": str(tmp_path)},
                },
            }
        )


# ---------------------------------------------------------------------------
# D02-17: materialise_founders fixed-length tie-breaker draws
# ---------------------------------------------------------------------------


def test_d02_17_materialise_founders_crossing_tie_never_shifts_rng_stream() -> None:
    rng_tmpl = np.random.default_rng(45217)
    n_haps, n_sites = 4, 200
    probs = np.empty((n_haps, n_sites, 2), dtype=np.float64)
    # High-confidence deterministic sites everywhere, plus several exact (0.5, 0.5) ties.
    high_alt = rng_tmpl.random((n_haps, n_sites)) < 0.5
    probs[..., 0] = np.where(high_alt, 0.01, 0.99)
    probs[..., 1] = np.where(high_alt, 0.99, 0.01)
    tied_sites = [(0, 40), (0, 120), (1, 15), (2, 77), (3, 180)]
    for h, s in tied_sites:
        probs[h, s] = [0.5, 0.5]

    eps = 1e-12
    p_lo = probs.copy()
    p_eq = probs.copy()
    p_hi = probs.copy()
    p_lo[0, 10] = [0.5 - eps, 0.5 + eps]
    p_eq[0, 10] = [0.5, 0.5]
    p_hi[0, 10] = [0.5 + eps, 0.5 - eps]

    rng_lo, rng_eq, rng_hi = (np.random.default_rng(99) for _ in range(3))
    r_lo = np.asarray(materialise_founders(p_lo, rng_lo))
    r_eq = np.asarray(materialise_founders(p_eq, rng_eq))
    r_hi = np.asarray(materialise_founders(p_hi, rng_hi))

    # Deterministic site (0, 10) tracks majority on either side of 0.5.
    assert r_lo[0, 10] == 1 and r_hi[0, 10] == 0
    # High-confidence sites stay strictly deterministic (no coin-flip corruption!).
    other = np.ones((n_haps, n_sites), dtype=bool)
    other[0, 10] = False
    for h, s in tied_sites:
        other[h, s] = False
    assert_array_equal(r_eq[other], high_alt[other].astype(np.int8))

    # Crossing 0.5-eps <-> 0.5 <-> 0.5+eps at (0, 10) NEVER shifts any other site (including downstream ties) or rng!
    mask_not_10 = np.ones((n_haps, n_sites), dtype=bool)
    mask_not_10[0, 10] = False
    assert_array_equal(r_lo[mask_not_10], r_eq[mask_not_10])
    assert_array_equal(r_hi[mask_not_10], r_eq[mask_not_10])
    assert rng_lo.bit_generator.state == rng_eq.bit_generator.state == rng_hi.bit_generator.state


# ---------------------------------------------------------------------------
# D02-21: Dropout width IEEE-754 safety & isolated dropout RNG stream
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "geometry",
    [
        dict(),
        dict(read_length_bp=120, fragment_mean_bp=260.0, fragment_sd_bp=30.0),
        dict(long_read_mean_bp=700.0, long_read_length_sigma=0.25),
    ],
    ids=["sites", "fragments", "long-reads"],
)
def test_d02_21_dropout_width_avoids_ieee754_truncation_and_isolates_rng(geometry: dict) -> None:
    # Exact decimal IEEE-754 hazard: 100 * 0.29 == 28.999999999999996 -> must be 29, never 28.
    assert _dropout_width(100, 0.29) == 29
    assert _dropout_width(100, 0.58) == 58
    assert _dropout_width(100, 0.0) == 0
    assert _dropout_width(10, 1.0 - 1e-15) == 9  # strictly < sites so 1 - width / sites > 0

    sites = 100
    positions = 1 + 40 * np.arange(sites, dtype=np.int64)
    h0 = np.zeros(sites, dtype=np.int8)
    h1 = np.ones(sites, dtype=np.int8)
    model = ReadModel(dropout_fraction=0.29, **geometry)
    state: dict = {}
    if model.long_read_mean_bp:
        _long_read_sample(
            h0, h1, positions, 5.0, model, 1.0, None, np.random.default_rng(11), None, batch_key=(11, 0), sample_state=state
        )
    elif model.read_length_bp:
        _fragment_sample(
            h0, h1, positions, 5.0, model, 1.0, None, np.random.default_rng(11), batch_key=(11, 0), sample_state=state
        )
    else:
        _site_sample(h0, h1, positions, 5.0, model, 1.0, None, np.random.default_rng(11), sample_state=state, batch_key=(11, 0))
    cut, width = state["dropout_slice"]
    assert width == 29 and 0 <= cut <= sites - 29

    # Direct RNG isolation check: _apply_dropout must NEVER advance the caller's sample rng when width transitions 0 -> 1.
    for dropout_key in ((45221, 3), None):
        rng_w0 = np.random.default_rng(777)
        rng_w1 = np.random.default_rng(777)
        c0 = np.full(sites, 5, dtype=np.int64)
        c1 = np.full(sites, 5, dtype=np.int64)
        _apply_dropout(c0, None, 0, rng_w0, None, None, dropout_key=dropout_key)
        _apply_dropout(c1, None, 1, rng_w1, None, None, dropout_key=dropout_key)
        assert rng_w0.bit_generator.state == rng_w1.bit_generator.state
        assert int(np.count_nonzero(c1 == 0)) == 1 and int(np.count_nonzero(c0 == 0)) == 0


def test_d02_21_zero_dropout_is_bit_identical_and_width_0_to_1_preserves_downstream_stream() -> None:
    sites = 100
    positions = 1 + 40 * np.arange(sites, dtype=np.int64)
    h0 = np.zeros((4, sites), dtype=np.int8)
    h1 = np.ones((4, sites), dtype=np.int8)

    # dropout_fraction=0.0 vs tiny fraction below 1/sites (still width==0) gives identical counts (zero extra draws).
    m_zero = ReadModel(dropout_fraction=0.0, uncalled_base_probability=0.15)
    m_tiny = ReadModel(dropout_fraction=1e-6, uncalled_base_probability=0.15)
    c_zero = read_rows(read_inputs(h0, h1, positions, 6.0, m_zero, np.random.default_rng(33)), 0, 4)
    c_tiny = read_rows(read_inputs(h0, h1, positions, 6.0, m_tiny, np.random.default_rng(33)), 0, 4)
    assert_array_equal(c_zero, c_tiny)

    # Crossing width 0 -> 1 leaves the caller's sample rng completely unshifted for downstream draws:
    rng_a = np.random.default_rng(55)
    rng_b = np.random.default_rng(55)
    c_a = np.full(sites, 4, dtype=np.int64)
    c_b = np.full(sites, 4, dtype=np.int64)
    _apply_dropout(c_a, None, 0, rng_a, None, None, dropout_key=(55, 0))
    _apply_dropout(c_b, None, 1, rng_b, None, None, dropout_key=(55, 0))
    assert rng_a.bit_generator.state == rng_b.bit_generator.state
    dropped = c_b == 0
    assert int(dropped.sum()) == 1
    cut_idx = int(np.flatnonzero(dropped)[0])
    # Subsequent draws on rng_a and rng_b remain synchronized (exact before dropped site, identical on masked draws).
    assert_array_equal(rng_a.binomial(c_a[~dropped], 0.5), rng_b.binomial(c_b[~dropped], 0.5))
    assert cut_idx >= 0 and c_b[cut_idx] == 0


def test_sharing_signs_survive_inactive_members_and_reordering():
    from haplotype_reconstruction.results import read_sharing as rs

    def scan(names, values):
        return rs._finalize_sharing_scan(
            names, 421, used_contigs=["c"], grid=np.array([10.]),
            score=np.array([1.25]), contributions=np.asarray(values, float)[:, None],
            active=np.asarray(values) != 0, leave_one_out={},
        )

    a = scan(("alpha", "beta", "gamma"), [1, 2, -1])
    b = scan(("gamma", "delta", "beta", "alpha"), [-1, 0, 2, 1])
    assert a["approximate_conditional_p"] is not None
    # Same number of discrete null exceedances.
    np.testing.assert_allclose(a["approximate_conditional_p"], b["approximate_conditional_p"], atol=1e-10, rtol=1e-9)
