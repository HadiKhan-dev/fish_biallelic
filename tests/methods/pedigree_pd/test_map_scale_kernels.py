"""B-122 + B-221: direct kernel coverage for science.pedigree.map_scale_kernels and numerical safety
regressions for map_scale / map_scale_frames."""

from __future__ import annotations

import math

import numpy as np
import pytest

from haplotype_reconstruction.science.pedigree import map_scale, map_scale_frames, map_scale_kernels as mk
from haplotype_reconstruction.science.pedigree.map_scale_parameters import MapScaleParameters


def _assert_no_undeclared_overloads(*kernels):
    for fn in kernels:
        declared = set(fn.kernel_declaration.overloads)
        compiled = set(fn.overloads)
        assert compiled.issubset(declared), f"{fn.__name__} compiled undeclared overloads: {compiled - declared}"


def test_switch_candidates_flanked_runs_edges_and_ineligibility():
    # Status codes: 2=NAMED, 3=POOLED, 7=SWITCH_INTERVAL, 1=LOW_POSTERIOR_ABSTENTION.
    N, B, n_classes = 3, 7, 4
    status = np.full((N, 2, B), 2, dtype=np.uint8)
    classes = np.zeros((N, 2, B), dtype=np.int32)
    keys_table = np.broadcast_to(np.arange(n_classes, dtype=np.int32)[None, :], (B, n_classes)).copy()
    eligible = np.array([True, False, True], dtype=np.bool_)

    # Sample 0, track 0: firm class 1 at bin 1, SWITCH run at bins 2..3, firm POOLED class 3 at bin 4.
    status[0, 0, 1] = 2
    classes[0, 0, 1] = 1
    status[0, 0, 2:4] = 7
    classes[0, 0, 2:4] = -1
    status[0, 0, 4] = 3
    classes[0, 0, 4] = 3
    # Sample 0, track 1: SWITCH run at left edge (bin 0) -> no left flank -> stays -1.
    status[0, 1, 0] = 7
    classes[0, 1, 0] = -1
    # Sample 1 (ineligible): SWITCH run flanked by firm bins -> must stay -1.
    status[1, 0, 2] = 7
    classes[1, 0, 1] = 0
    classes[1, 0, 3] = 2
    # Sample 2, track 0: same class on both flanks -> c1 set, c2 stays -1 (distinct check).
    status[2, 0, 2] = 7
    classes[2, 0, 1] = 2
    classes[2, 0, 3] = 2

    c1, c2 = mk.switch_candidates(status, classes, keys_table, np.int64(n_classes), eligible)
    assert c1[0, 0, 2:4].tolist() == [1, 1]
    assert c2[0, 0, 2:4].tolist() == [3, 3]
    assert c1[0, 1, 0] == -1 and c2[0, 1, 0] == -1
    assert c1[1, 0, 2] == -1 and c2[1, 0, 2] == -1
    assert c1[2, 0, 2] == 2 and c2[2, 0, 2] == -1
    _assert_no_undeclared_overloads(mk.switch_candidates)


def test_pair_observations_shared_counts_and_switch_completions():
    # 4 members (0, 1, 2, 3) + 2 sequenced parent slots (4, 5) carrying the 4 parental keys {0, 1, 2, 3}.
    N, B = 6, 4
    keys = np.full((N, 2, B), -1, dtype=np.int32)
    cand1 = np.full((N, 2, B), -1, dtype=np.int32)
    cand2 = np.full((N, 2, B), -1, dtype=np.int32)
    # Slots 4 and 5 supply all 4 distinct parental keys at every bin.
    keys[4, 0, :] = 0
    keys[4, 1, :] = 1
    keys[5, 0, :] = 2
    keys[5, 1, :] = 3
    # Bin 0: member 0=(0,2), member 1=(0,2) -> share 2 (bit 1<<2 = 4).
    keys[0, :, 0] = [0, 2]
    keys[1, :, 0] = [0, 2]
    # Bin 1: member 0=(0,2), member 1=(0,3) -> share 1 (bit 1<<1 = 2).
    keys[0, :, 1] = [0, 2]
    keys[1, :, 1] = [0, 3]
    # Bin 2: member 0=(0,2), member 1=(1,3) -> share 0 (bit 1<<0 = 1).
    keys[0, :, 2] = [0, 2]
    keys[1, :, 2] = [1, 3]
    # Bin 3: member 0=(0,2), member 1 has track 0 missing with switch candidates {0, 1}, track 1=3 -> share {0, 1} -> mask 3.
    keys[0, :, 3] = [0, 2]
    keys[1, 0, 3] = -1
    cand1[1, 0, 3] = 0
    cand2[1, 0, 3] = 1
    keys[1, 1, 3] = 3

    members = np.array([0, 1], dtype=np.int64)
    carriers = np.array([4, 5], dtype=np.int64)
    centers = np.array([100.0, 200.0, 300.0, 400.0], dtype=np.float64)

    pos, obs, lens = mk.pair_observations(keys, cand1, cand2, members, carriers, centers)
    assert lens.tolist() == [4]
    np.testing.assert_array_equal(pos[:4], centers)
    assert obs[:4].tolist() == [4, 2, 1, 3]
    # Also exercise the read-only array overload.
    ro_keys = keys.view()
    ro_keys.flags.writeable = False
    ro_c1 = cand1.view()
    ro_c1.flags.writeable = False
    ro_c2 = cand2.view()
    ro_c2.flags.writeable = False
    ro_centers = centers.view()
    ro_centers.flags.writeable = False
    pos_ro, obs_ro, lens_ro = mk.pair_observations(ro_keys, ro_c1, ro_c2, members, carriers, ro_centers)
    np.testing.assert_array_equal(pos_ro[:4], pos[:4])
    np.testing.assert_array_equal(obs_ro[:4], obs[:4])
    np.testing.assert_array_equal(lens_ro, lens)
    _assert_no_undeclared_overloads(mk.pair_observations)


def test_pair_fullsib_and_alternative_loglik_match_exact_hmm_and_separate_relationships():
    # Sequence 0: long IBD=2 run -> full-sib strongly beats half-sib and parent-offspring.
    # Sequence 1: constant IBD=1 -> parent-offspring beats full-sib & half-sib.
    offsets = np.array([0, 20, 40], dtype=np.int64)
    pos = np.concatenate((np.arange(20, dtype=np.float64) * 500_000.0, np.arange(20, dtype=np.float64) * 500_000.0))
    obs = np.concatenate((np.full(20, 4, dtype=np.int64), np.full(20, 2, dtype=np.int64)))
    r_grid = np.array([1.0, 5.0], dtype=np.float64)
    eps_grid = np.array([0.01, 0.05], dtype=np.float64)

    fs = mk.pair_fullsib_loglik(offsets, pos, obs, r_grid, eps_grid)
    hs, po = mk.pair_alternative_loglik(offsets, pos, obs, r_grid, eps_grid)
    assert fs.shape == (2, 2, 2) and hs.shape == (2, 2, 2) and po.shape == (2, 2)
    # Full-sib strongly prefers IBD=2 run over HS and PO.
    assert fs[0].max() > hs[0].max() + 20.0
    assert fs[0].max() > po[0].max() + 20.0
    # Parent-offspring exact closed form on constant IBD=1: 20 * log(1 - eps).
    np.testing.assert_allclose(po[1], 20.0 * np.log(1.0 - eps_grid), rtol=1e-9, atol=1e-10)
    assert po[1, 0] > fs[1, :, 0].max()
    assert po[1, 0] > hs[1, :, 0].max()
    _assert_no_undeclared_overloads(mk.pair_fullsib_loglik, mk.pair_alternative_loglik)


def test_sib_frames_recovers_unique_2plus2_split_and_breaks_chain_on_ambiguous_gap():
    # 5 members (0..4): for target=0, the OTHER 4 members show all 4 genotypes of {0,1} x {2,3}:
    # m1=(0,2), m2=(0,3), m3=(1,2), m4=(1,3) -> unique 2+2 parental split ({0,1}, {2,3}).
    N, B = 5, 5
    cls = np.full((N, 2, B), -1, dtype=np.int32)
    key = np.full((N, 2, B), -1, dtype=np.int32)
    combos = ((0, 2), (0, 3), (1, 2), (1, 3))
    # Determined at bins 0, 1 (adjacent link) and bin 4 (after undetermined stretch 2..3 with a changed class -> new chain!).
    for b in (0, 1):
        for m_idx, (a, c) in enumerate(combos, start=1):
            cls[m_idx, :, b] = (a, c)
            key[m_idx, :, b] = (a, c)
    # Bin 4: class 1 replaced by class 5 after undetermined bins 2..3 -> strict linking starts a new chain.
    combos_after = ((0, 2), (0, 3), (5, 2), (5, 3))
    for m_idx, (a, c) in enumerate(combos_after, start=1):
        cls[m_idx, :, 4] = (a, c)
        key[m_idx, :, 4] = (a, c)
    # Give target 0 dummy classes so it is not excluded as a carrier for other members (wait: target 0's own frames
    # exclude target 0 when inferring the split!).
    members = np.arange(N, dtype=np.int64)
    slots = np.empty(0, dtype=np.int64)
    centers = np.arange(B, dtype=np.float64) * 1000.0

    fr_t, fr_c, fr_b, fr_lab = mk.sib_frames(cls, key, members, slots, centers)
    t0 = fr_t == 0
    assert fr_b[t0].tolist() == [0, 1, 4]
    # Bins 0 and 1 stay on the same chain; bin 4 starts a new chain after class change across undetermined bins.
    assert fr_c[t0][0] == fr_c[t0][1]
    assert fr_c[t0][2] != fr_c[t0][1]
    # Every bin's parental pair split is {{0,1},{2,3}} at bins 0..1 and {{0,5},{2,3}} at bin 4.
    for row in fr_lab[t0][:2]:
        assert {frozenset(row[:2]), frozenset(row[2:])} == {frozenset({0, 1}), frozenset({2, 3})}
    assert {frozenset(fr_lab[t0][2, :2]), frozenset(fr_lab[t0][2, 2:])} == {frozenset({0, 5}), frozenset({2, 3})}
    _assert_no_undeclared_overloads(mk.sib_frames)


# ---------------------------------------------------------------------------
# B-221: map_scale & map_scale_frames numerical safety regressions
# ---------------------------------------------------------------------------


def test_b221_argmax_refined_returns_nan_on_all_nonfinite():
    grid = np.geomspace(1.0, 10.0, 9)
    for bad in (np.full((9, 2), np.nan), np.full((9, 2), -np.inf)):
        est, ni, at_edge = map_scale_frames.argmax_refined(bad, grid)
        assert math.isnan(est) and ni == 0 and at_edge is True


def test_b221_dispersion_filters_nonfinite_rows_and_never_returns_nan():
    grid = np.geomspace(1.0, 10.0, 9)
    # 4 units, 3 families, 1 nuisance; unit 0 has NaN in family 2, unit 1 has all -inf in family 0.
    cells = np.zeros((4, 3, len(grid), 1), dtype=np.float64)
    profile = -20.0 * (np.log(grid) - np.log(3.0)) ** 2
    cells[:, :, :, 0] = profile[None, None, :]
    cells[0, 2, :, 0] = np.nan
    cells[1, 0, :, 0] = -np.inf
    phi, df = map_scale._dispersion(cells, [0, 1, 2], 0)
    assert math.isfinite(phi) and phi >= 1.0
    assert df == 6  # units 0,1 contribute 1 df each (2 valid rows); units 2,3 contribute 2 df each


def test_b221_consistency_refits_nuisance_after_dropping_outlier():
    """After an outlier family forcing nuisance=1 is dropped, consistency must refit nuisance=0 on the clean families."""
    params = MapScaleParameters(bootstrap_replicates=32)
    grid = params.error_run_grid()
    R = len(grid)
    # 6 units, 4 families, 2 nuisances:
    # Families 0,1,2 peak cleanly at rate=4.0 with nuisance=0 (nuisance=1 is -inf / terrible!).
    # Family 3 is an extreme outlier at rate=15.0 with huge positive offset on nuisance=1 so initially nuisance=1 wins!
    cells = np.zeros((6, 4, R, 2), dtype=np.float64)
    clean_prof = -80.0 * (np.log(grid) - np.log(4.0)) ** 2
    bad_prof = -80.0 * (np.log(grid) - np.log(15.0)) ** 2
    for f in range(3):
        cells[:, f, :, 0] = clean_prof[None, :]
        # Slightly divergent peaks on nuisance=1 so nuisance=1 would inflate dispersion if not refitted!
        cells[:, f, :, 1] = -80.0 * (np.log(grid) - np.log(2.0 + 1.5 * f)) ** 2 - 5.0
    cells[:, 3, :, 0] = bad_prof[None, :] - 100.0
    cells[:, 3, :, 1] = bad_prof[None, :] + 100.0

    kept, dropped, rows, z_crit, consistent, _ = map_scale.consistency(cells, grid, params)
    assert kept == [0, 1, 2]
    assert [f for f, _ in dropped] == [3]
    assert consistent
    assert all(math.isfinite(r[4]) and r[4] == pytest.approx(1.0) for r in rows)


def test_b221_joint_interval_filters_empty_units_and_handles_neg_inf_without_nan():
    params = MapScaleParameters(bootstrap_replicates=48, minimum_interval_units=4)
    grid = params.error_run_grid()
    R = len(grid)
    # 1) All-zero units must be excluded before checking U < minimum_interval_units:
    # 6 units total, but only 3 non-empty (< 4) -> must return None!
    sparse = np.zeros((6, 3, R, 1), dtype=np.float64)
    prof = -50.0 * (np.log(grid) - np.log(4.0)) ** 2
    sparse[:3, :, :, 0] = prof[None, None, :]
    assert map_scale.joint_interval(sparse, grid, params) is None

    # 2) Cells containing -inf at one nuisance (nuisance=0) must NOT produce 0 * (-inf) = NaN in einsum!
    cells = np.zeros((6, 3, R, 2), dtype=np.float64)
    cells[:, :, :, 0] = -np.inf
    cells[:, :, :, 1] = prof[None, None, :]
    interval = map_scale.joint_interval(cells, grid, params)
    assert interval is not None
    assert math.isfinite(interval[0]) and math.isfinite(interval[1])
    np.testing.assert_allclose(interval, (4.0, 4.0), rtol=1e-2, atol=1e-2)

    # 3) All-nonfinite cells -> < half valid draws -> returns None!
    all_bad = np.full((6, 3, R, 1), -np.inf, dtype=np.float64)
    assert map_scale.joint_interval(all_bad, grid, params) is None
