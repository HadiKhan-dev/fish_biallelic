"""Release 4.47.0 regression tests for Wave 2c LINEAR-RAM sweep (upstream/shared, items 1-11).

Covers:
  1. science/discovery/moves.py (AUDIT-04:186)
  2. science/discovery/residual_births.py (AUDIT-04:187)
  3. science/selection/objective.py (AUDIT-04:191)
  4. science/selection/bank.py (AUDIT-04:189)
  5. science/shared/read_loss.py (AUDIT-03:173)
  6. science/shared/reads.py (AUDIT-03:162, 177)
  7. science/shared/cohort.py (AUDIT-03:174)
  8. science/recombination/follow.py (AUDIT-05:160)
  9. science/evidence/quality/site_quality.py (AUDIT-05:155)
 10. science/evidence/read_sharing_tail.py (AUDIT-05:158)
 11. science/observation/estimate.py (AUDIT-05:157)
"""

from __future__ import annotations

from bisect import bisect_left
from hashlib import blake2b
from types import SimpleNamespace
import tracemalloc

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.pedigree import ParentEdges
from haplotype_reconstruction.contracts.phase import PhasedSamples, PhaseDiagnostics
from haplotype_reconstruction.core.ties import BlockQuanta, TieCounter
from haplotype_reconstruction.science.discovery import moves, panel as disc_panel, residual_births
from haplotype_reconstruction.science.discovery.parameters import (
    DiscoveryParameters,
    ResidualBirthParameters,
)
from haplotype_reconstruction.science.evidence import read_sharing_tail as tail_mod
from haplotype_reconstruction.science.evidence.quality import site_quality as sq
from haplotype_reconstruction.science.observation import estimate as obs_est
from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
from haplotype_reconstruction.science.recombination import follow as rec_follow
from haplotype_reconstruction.science.recombination.parameters import RecombinationParameters
from haplotype_reconstruction.science.selection import bank, objective
from haplotype_reconstruction.science.selection.parameters import CandidateBankParameters
from haplotype_reconstruction.science.shared import cohort, read_loss, reads

# Continuous float tolerances: well above ULP/reduction-order drift (AGENTS.md §2.6) and far below decision quanta.
TOL = dict(rtol=1e-9, atol=1e-10)
# Iterative Newton / SLSQP fits stop around 1e-14..1e-15; 1e-9 is wide enough for rounding yet tight scientifically.
ITER_TOL = dict(rtol=1e-9, atol=1e-10)


def _assert_declared_only(*fns) -> None:
    for fn in fns:
        declared = set(fn.kernel_declaration.overloads)
        assert declared, f"{fn.__name__} has no declared overloads"
        compiled = set(fn.overloads)
        assert compiled.issubset(declared), f"{fn.__name__} compiled undeclared overloads: {compiled - declared}"


# ---------------------------------------------------------------------------
# 1. discovery/moves.py: compact 32-byte BLAKE2b digests & _InsertedPanelKey
# ---------------------------------------------------------------------------
def test_item1_moves_compact_keys_and_cross_parent_dedup(monkeypatch):
    rng = np.random.default_rng(44711)
    width = 96
    raw_keys = [rng.integers(0, 2, size=width, dtype=np.int8).tobytes() for _ in range(40)]
    raw_keys_with_dups = raw_keys + raw_keys[:10]
    for rev in (False, True):
        om: list[dict] = []
        got, cut = moves.collect_birth_starts(
            order=[0, 1],
            groups=[(0, 0), (1, 0)],
            seeds_of=lambda idx: raw_keys_with_dups if idx == 0 else raw_keys[5:] + [b"\x01" * width],
            budget=3,
            hard_cap=5,
            omissions=om,
            key_of=lambda x: x,
            reverse=rev,
        )
        assert cut is True
        uniq0 = sorted(set(raw_keys), reverse=rev)
        assert got == [uniq0[:5]]
        by_cause = {o["cause"]: o["count"] for o in om}
        assert by_cause["data_birth_tie_class_at_budget"] == len(uniq0) - 5
        assert by_cause["data_birth_ranked_truncation"] == (0 if (b"\x01" * width) in set(raw_keys) else 1)

    # _InsertedPanelKey matches full (K+1)*L concatenated bytes ordering across 3 parents with collisions.
    k = 6
    base_rows = sorted({rng.integers(0, 2, size=width, dtype=np.int8).tobytes() for _ in range(k + 4)})
    r_a, r_b, r_c, r_d = base_rows[0], base_rows[1], base_rows[2], base_rows[3]
    shared = base_rows[4 : 4 + k - 1]
    p_rows = [
        tuple(sorted([*shared, r_a])),
        tuple(sorted([*shared, r_b])),
        tuple(sorted([*shared, r_c])),
        tuple(sorted([*shared[: k - 2], r_c, r_d])),
    ]
    first_diff: dict[tuple[int, int], int] = {}
    for i in range(len(p_rows)):
        for j in range(i + 1, len(p_rows)):
            t = 0
            while t < k and p_rows[i][t] == p_rows[j][t]:
                t += 1
            first_diff[(i, j)] = first_diff[(j, i)] = t
    samples = []
    for _ in range(80):
        pi = int(rng.integers(0, len(p_rows)))
        row = rng.integers(0, 2, size=width, dtype=np.int8).tobytes()
        ins = bisect_left(p_rows[pi], row)
        full = b"".join(p_rows[pi][:ins] + (row,) + p_rows[pi][ins:])
        dig = blake2b(pi.to_bytes(8, "little") + row, digest_size=32).digest()
        samples.append((full, moves._InsertedPanelKey(p_rows, first_diff, pi, ins, row, dig)))
    for fa, ka in samples[:25]:
        for fb, kb in samples[:25]:
            assert (ka < kb) == (fa < fb)

    # Full data_births with 3 parents that cross-collide on shared U {r_a, r_b} (and duplicate parent in family).
    n_samples = 12
    # Make samples 0, 1 tie as group 0 (highest excess) and samples 2..n_samples-1 tie as group 1 (count_rest).
    costs = np.full(n_samples, 1.0, dtype=np.float64)
    costs[:2] = 10.0
    p_mats = [np.frombuffer(b"".join(pr), dtype=np.int8).reshape(k, width).astype(np.int64) for pr in p_rows[:3]]
    sols = [
        disc_panel.canonical_solution(
            (m, np.zeros((n_samples, 2), dtype=np.int64), costs.copy(), np.zeros(n_samples, dtype=np.int64), 1, 10.0),
            None,
            BlockQuanta.floors(),
        )
        for m in p_mats
    ]
    # Make a dummy workspace where parent is NOT certified fixed-point so fit_families supplies 3 parents.
    ws = SimpleNamespace(
        certifies_fixed_point=lambda _h: False,
        quanta=BlockQuanta.floors(),
        ww_total_cost=np.zeros(n_samples, dtype=np.float64),
        unknown_entry=lambda _k: 0.0,
        reverse=False,
    )
    dos = np.zeros((n_samples, width), dtype=np.int8)
    seed = np.zeros((n_samples, width), dtype=np.int8)
    # Seed 0 injects r_b, seed 1 injects r_a (so parent 0 + r_b == parent 1 + r_a!), remaining seeds unique.
    seed[0] = np.frombuffer(r_b, dtype=np.int8)
    seed[1] = np.frombuffer(r_a, dtype=np.int8)
    for s in range(2, n_samples):
        seed[s] = rng.integers(0, 2, size=width, dtype=np.int8)
    growth = SimpleNamespace(
        oracle_nll=np.zeros(n_samples, dtype=np.float64),
        observed_sites=np.full(n_samples, width, dtype=np.int64),
        active=np.ones(n_samples, dtype=bool),
        dosages=(dos,),
        seed_rows=(seed,),
    )
    # Build brute-force reference union of full (K+1)*width keys across all 3 parents and all samples.
    ref_full_keys: set[bytes] = set()
    ref_group0: dict[bytes, bytes] = {}
    for pi, sol in enumerate(sols):
        pr = p_rows[pi]
        pr_set = set(pr)
        for s in range(n_samples):
            for rk in moves._data_seed_keys(growth, s, sol.haplotypes, None):
                if rk in pr_set:
                    continue
                ins = bisect_left(pr, rk)
                fk = b"".join(pr[:ins] + (rk,) + pr[ins:])
                ref_full_keys.add(fk)
                if s < 2:
                    ref_group0[fk] = fk

    monkeypatch.setattr(moves, "fit_families", lambda _ws, mats, _it: [tuple(sols) if len(mats) == 1 and mats[0].shape[0] == k else (
        disc_panel.canonical_solution(
            (m, np.zeros((n_samples, 2), dtype=np.int64), np.zeros(n_samples), np.zeros(n_samples, dtype=np.int64), 1, 5.0),
            None,
            BlockQuanta.floors(),
        ),
    ) for m in mats])
    monkeypatch.setattr(moves, "canonical_solution", lambda s, _ws: s)
    monkeypatch.setattr(moves, "has_distinct_rows", lambda s: True)
    seen_fitted_keys: list[bytes] = []
    orig_ff = moves.fit_families

    def spy_ff(_ws, mats, _it):
        if mats and mats[0].shape[0] == k + 1:
            seen_fitted_keys.extend(m.astype(np.int8).tobytes() for m in mats)
        return orig_ff(_ws, mats, _it)

    monkeypatch.setattr(moves, "fit_families", spy_ff)
    # Force reverse=False and reverse=True with tiny hard_cap=2 to trigger group-0 tie prefix + count_rest.
    for rev in (False, True):
        ws.reverse = rev
        seen_fitted_keys.clear()
        sp = SimpleNamespace(
            data_birth_tie_budget_factor=1,
            data_birth_attempts=lambda _k: 2,
            data_birth_children=lambda _k: 100,
        )
        out = moves.data_births(ws, sols[0], growth, 1, sp)
        want_admitted = sorted(ref_group0, reverse=rev)[:2]
        assert seen_fitted_keys == want_admitted
        # Total distinct starts = admitted + omitted!
        assert len(seen_fitted_keys) + out.omitted == len(ref_full_keys)


# ---------------------------------------------------------------------------
# 2. discovery/residual_births.py: compact records & bounded consensus cache
# ---------------------------------------------------------------------------
def test_item2_residual_births_compact_and_bounded_cache(monkeypatch):
    rng = np.random.default_rng(44712)
    n, n_sites, k = 18, 24, 2
    haps = np.vstack([np.zeros(n_sites, dtype=np.int64), np.ones(n_sites, dtype=np.int64)])
    gl = rng.uniform(0.05, 0.95, size=(n, n_sites, 3))
    gl /= gl.sum(axis=2, keepdims=True)
    obs = np.ones((n, n_sites), dtype=bool)
    pair_i, pair_j = (np.ascontiguousarray(a, dtype=np.int64) for a in np.triu_indices(k))
    resp = residual_births._diplotype_responsibility(np.log(gl), haps, pair_i, pair_j)
    gl_ro = gl.view()
    gl_ro.flags.writeable = False
    obs_ro = obs.view()
    obs_ro.flags.writeable = False
    h_ro = haps.view()
    h_ro.flags.writeable = False
    r_full = residual_births._residual_records(resp, pair_i, pair_j, k, gl_ro, obs_ro, h_ro, 0.7, 0.1, 1e-6, 1e-6)
    r_comp = residual_births._residual_records_compact(resp, pair_i, pair_j, k, gl_ro, obs_ro, h_ro, 0.7, 0.1, 1e-6, 1e-6)
    for fi, ci in ((0, 0), (1, 1), (4, 3), (5, 4), (7, 6)):
        assert_array_equal(r_comp[ci], r_full[fi])
    assert_allclose(r_comp[2], r_full[2], **TOL)
    assert_allclose(r_comp[5], r_full[6], **TOL)

    # Multi-support-class soft_candidates parity when cache budget forces max_cached=1 vs 32 MiB.
    gl2 = np.full((12, 16, 3), 0.01, dtype=np.float64)
    # 5 samples supporting pattern A, 3 supporting pattern B, 2 supporting pattern C, 2 supporting pattern D.
    gl2[:5, :8, 1] = 0.98
    gl2[:5, 8:, 0] = 0.98
    gl2[5:8, :4, 1] = 0.98
    gl2[5:8, 4:12, 0] = 0.98
    gl2[5:8, 12:, 1] = 0.98
    gl2[8:10, :8, 0] = 0.98
    gl2[8:10, 8:, 1] = 0.98
    gl2[10:, :, 1] = 0.98
    obs2 = np.ones((12, 16), dtype=bool)
    h1 = np.zeros((1, 16), dtype=np.int64)
    cfg = ResidualBirthParameters(
        min_soft_responsibility=0.1,
        min_candidate_known_fraction=0.5,
        min_unique_sample_support=2,
        min_effective_sample_support=1.5,
    )
    for rev in (False, True):
        for lim in (1, 2, None):
            inp_ref = residual_births.ResidualInputs(gl2, obs2, reverse=rev)
            c_ref, om_ref = TieCounter(), []
            out_ref = residual_births.soft_candidates(h1, inp_ref, cfg, counter=c_ref, limit=lim, omissions=om_ref)
            monkeypatch.setattr(residual_births, "_MAX_CONSENSUS_CACHE_BYTES", 1)
            inp_low = residual_births.ResidualInputs(gl2, obs2, reverse=rev)
            c_low, om_low = TieCounter(), []
            out_low = residual_births.soft_candidates(h1, inp_low, cfg, counter=c_low, limit=lim, omissions=om_low)
            monkeypatch.undo()
            assert_allclose(out_low, out_ref, **TOL)
            assert om_low == om_ref
            assert c_low.record().entries == c_ref.record().entries


# ---------------------------------------------------------------------------
# 3. selection/objective.py: compact 32-byte digest keys in ContextFounders
# ---------------------------------------------------------------------------
def test_item3_objective_compact_memo_keys(monkeypatch):
    rng = np.random.default_rng(44713)
    f_count, k, length = 6, 30, 800
    founders = rng.integers(0, 2, size=(f_count, length), dtype=np.int64)
    cf = objective.ContextFounders(founders)
    p1 = rng.integers(0, 2, size=(k, length), dtype=np.int64)
    p2 = p1.copy()
    p2[0, 0] ^= 1
    c1 = cf.claims(p1)
    c1_hit = cf.claims(p1.copy())
    c1_i8 = cf.claims(p1.astype(np.int8))  # type: ignore[arg-type]
    c2 = cf.claims(p2)
    assert_array_equal(c1[0], c1_hit[0])
    assert_array_equal(c1[0], c1_i8[0])
    assert c1[1] == c1_hit[1] == c1_i8[1]
    assert_allclose(c1[2], c1_hit[2], **TOL)
    assert_allclose(c1[2], c1_i8[2], **TOL)
    assert len(cf._descriptions) == 2
    for key in cf._descriptions:
        assert isinstance(key, tuple) and len(key) == 3
        assert key[:2] == (k, length) and isinstance(key[2], bytes) and len(key[2]) == 32
    for rkey in cf._distances:
        assert isinstance(rkey, bytes) and len(rkey) == 32

    # Non-int8 rows stay distinct from int8 rows in _int_array_digest and _distances memo clears when full.
    d_small = objective._int_array_digest(np.array([44, 0], dtype=np.int64))
    d_big = objective._int_array_digest(np.array([300, 0], dtype=np.int64))
    assert d_small != d_big and len(d_big) == 32
    assert c2[1] >= 0
    monkeypatch.setattr(objective, "_DISTANCE_MEMO_ENTRIES", 4)
    cf2 = objective.ContextFounders(founders[:, :12])
    cf2.claims(rng.integers(0, 2, size=(10, 12), dtype=np.int64))
    assert len(cf2._distances) <= 4


# ---------------------------------------------------------------------------
# 4. selection/bank.py: scalar marginal cache & trimmed FixedKSolution entries
# ---------------------------------------------------------------------------
def test_item4_bank_trim_and_scalar_marginal(monkeypatch):
    rng = np.random.default_rng(44714)
    length = 64
    rows = np.unique(rng.integers(0, 2, size=(40, length), dtype=np.int64), axis=0)[:14]
    gl = np.broadcast_to([0.9, 0.08, 0.02], (8, length, 3)).copy()
    obs = np.ones((8, length), dtype=bool)
    src_a = np.ascontiguousarray(rows[:3])
    src_b = np.ascontiguousarray(rows[3:6])
    # Include duplicate source and a wide bank so neighbour round scores many distinct endpoints.
    sources = (src_a, src_b, src_a)

    def make_sol(st, nll):
        key = np.ascontiguousarray(st, dtype=np.int8).tobytes()
        return disc_panel.FixedKSolution(
            haplotypes=np.ascontiguousarray(st, dtype=np.int64),
            assignments=np.zeros((8, 2), dtype=np.int64),
            per_sample_cost=np.full(8, nll / 8.0, dtype=np.float64),
            unknown_slots=np.zeros(8, dtype=np.int64),
            iterations=1,
            nll=float(nll),
            fixed_point=True,
            key=key,
        )

    def fake_fit(_ws, starts, _it, *, with_families, omissions):
        assert with_families and isinstance(omissions, list)
        sols = [make_sol(st, float(st.sum()) * 0.1 + len(st)) for st in starts]
        return sols, [], [(s.key,) for s in sols]

    def fake_score(_ws, sols, _act):
        return [SimpleNamespace(solution=s, log_score=-float(s.k) - (0.0 if s.key == src_b.astype(np.int8).tobytes() else 5.0)) for s in sols]

    monkeypatch.setattr(bank, "complete_proposals", lambda *_a, **_kw: (sources, rows, 0, 0))
    monkeypatch.setattr(bank, "fit_panels", fake_fit)
    monkeypatch.setattr(bank, "score_solutions", fake_score)
    monkeypatch.setattr(bank, "deduplicate", lambda sols, reverse=False: list({s.key: s for s in sols}.values()))
    monkeypatch.setattr(bank, "release_alleles", lambda _l, h, *_a, **_kw: (None, None, np.full(h.shape, -1, dtype=np.int8)))
    monkeypatch.setattr(bank, "solution_tie_mask", lambda s: np.zeros((s.k, length), dtype=bool))
    bcfg = CandidateBankParameters(round_backstop_base=2, start_backstop_base=30, start_backstop_per_founder=0)
    for rev in (False, True):
        sel_ref, st_ref, sum_ref = bank._bank_search(
            gl, obs, src_a, (src_b,), DiscoveryParameters(), bcfg, reverse=rev,
            bin_reset=1e-4, intervals=np.full(length - 1, 0.01), unknown_mass=0.01,
        )
        monkeypatch.setattr(bank, "_FULL_SOLUTION_CACHE_BYTES", 0)
        sel_trim, st_trim, sum_trim = bank._bank_search(
            gl, obs, src_a, (src_b,), DiscoveryParameters(), bcfg, reverse=rev,
            bin_reset=1e-4, intervals=np.full(length - 1, 0.01), unknown_mass=0.01,
        )
        monkeypatch.setattr(bank, "_FULL_SOLUTION_CACHE_BYTES", 64 << 20)
        assert [s.key for s in sel_trim] == [s.key for s in sel_ref]
        assert sum_trim == sum_ref
        assert len(st_trim) == len(st_ref)
        for (ca, la), (cb, lb) in zip(st_trim, st_ref, strict=True):
            assert_array_equal(ca, cb)
            assert_array_equal(la, lb)

    # _TrimmedSolution round-trips binary and dropped panels cleanly.
    sol0 = make_sol(src_a, 1.5)
    tr = bank._trim_solution(sol0, drop_panel=False)
    assert tr._packed is not None and len(tr._packed) == (src_a.size + 7) // 8
    assert tr.key == sol0.key
    assert_array_equal(tr.haplotypes, src_a)
    tr_drop = bank._trim_solution(tr, drop_panel=True)
    assert tr_drop._packed is None and tr_drop._raw_key is None and tr_drop.key == b""


# ---------------------------------------------------------------------------
# 5. shared/read_loss.py: bounded streaming batch reduction in _anchored_shape
# ---------------------------------------------------------------------------
def test_item5_read_loss_anchored_shape_streaming(monkeypatch):
    rng = np.random.default_rng(44715)
    n_rows, n_sites = 15, 200
    depth = rng.integers(0, 6, size=(n_rows, n_sites), dtype=np.int32)
    gaps = rng.integers(1, 500, size=n_sites - 1, dtype=np.int64)
    edges = np.array([1.0, 50.0, 150.0, 300.0, 600.0])
    grid = np.array([25.0, 100.0, 250.0, 500.0])
    rows = list(range(n_rows))

    ref = read_loss._anchored_shape(depth, rows, gaps, edges, grid, 0.1, map)
    batch_sizes: list[int] = []

    def tracking_eager_map(fn, items):
        seq = list(items)
        batch_sizes.append(len(seq))
        return [fn(x) for x in seq]

    monkeypatch.setattr(read_loss, "_SHAPE_SCRATCH_BYTES", 1)
    got = read_loss._anchored_shape(depth, rows, gaps, edges, grid, 0.1, tracking_eager_map)
    assert batch_sizes and max(batch_sizes) == 1 and sum(batch_sizes) == n_rows
    if ref is None:
        assert got is None
    else:
        assert_allclose(got, ref, **ITER_TOL)
        # Row-order permutation invariance (exact integer depth sums).
        perm = rng.permutation(n_rows).tolist()
        got_perm = read_loss._anchored_shape(depth, perm, gaps, edges, grid, 0.1, map)
        assert_allclose(got_perm, ref, **ITER_TOL)


# ---------------------------------------------------------------------------
# 6. shared/reads.py: pre-bucket _fit_offsets & single-depth class streaming
# ---------------------------------------------------------------------------
def test_item6_reads_single_depth_class_stream_and_no_chunks(monkeypatch):
    rng = np.random.default_rng(44716)
    rp = ReadStateParameters(offsets=6)
    law = reads.ReadSurvival(np.array([100.0, 500.0]), np.array([0.008, 0.002]), 0.05, "fitted", carry_bp=500.0)
    gaps = np.array([0.0, 5.0, 25.0, 100.0, 400.0, 1500.0, 25.0, 400.0], dtype=np.float64)

    # Single depth bin with multiple survival bins exceeding max_table_bytes=1 -> _class_stream active!
    cov1 = np.array([2.0, 2.0, 2.0])
    depth1 = rng.integers(0, 6, size=(3, len(gaps)), dtype=np.int64)
    t_e1 = reads.build_tables(gaps, law, cov1, 10, 1, rp)
    t_s1 = reads.build_tables(gaps, law, cov1, 10, 1, rp, cache={}, cache_bytes=100_000, max_table_bytes=1)
    assert t_s1._stream is not None and t_s1._stream[1] == 1
    sub = t_s1._stream[2](0, 1, np.zeros(3, dtype=np.int64))
    assert sub._class_stream is not None and sub._class_stream[1] == 1
    for fn in (
        lambda t: reads.offset_operators_fast(depth1, cov1, 0.05, t),
        lambda t: reads.adaptive_offset_operators(depth1, cov1, 0.05, t, ReadStateParameters(offsets=2)),
    ):
        pe, oe, ce = fn(t_e1)
        ps, os_, cs = fn(t_s1)
        assert_allclose(ps, pe, **TOL)
        assert_allclose(os_, oe, **TOL)
        assert_array_equal(cs, ce)

    # Multi-depth adaptive streaming with varying offset widths across depth bins (tests resize + backfill).
    covm = np.array([0.5, 4.0, 1.5, 6.0, 0.5, 3.0, 2.0])
    depthm = rng.integers(0, 8, size=(len(covm), len(gaps)), dtype=np.int64)
    depthm[3, :] = 12
    depthm[0, :] = 0
    t_em = reads.build_tables(gaps, law, covm, 18, 1, rp)
    t_sm = reads.build_tables(gaps, law, covm, 18, 1, rp, cache={}, cache_bytes=50_000, max_table_bytes=1)
    flatnz_calls = 0
    orig_fnz = np.flatnonzero

    def spy_fnz(a):
        nonlocal flatnz_calls
        flatnz_calls += 1
        return orig_fnz(a)

    pe, oe, ce = reads.adaptive_offset_operators(depthm, covm, 0.08, t_em, ReadStateParameters(offsets=2))
    monkeypatch.setattr(reads.np, "flatnonzero", spy_fnz)
    ps, os_, cs = reads.adaptive_offset_operators(depthm, covm, 0.08, t_sm, ReadStateParameters(offsets=2))
    monkeypatch.undo()
    assert_allclose(ps, pe, **TOL)
    assert_allclose(os_, oe, **TOL)
    assert_array_equal(cs, ce)
    # Only called when cur_width strictly grows (at most tables.offsets - minimum_offsets times, not per depth bin).
    assert flatnz_calls <= rp.offsets


# ---------------------------------------------------------------------------
# 7. shared/cohort.py: _frequencies block sizing by N and T
# ---------------------------------------------------------------------------
def test_item7_cohort_frequency_block_sites(monkeypatch):
    bs = cohort._frequency_block_sites(2500, 76)
    assert 64 <= bs <= 4096
    assert 76 * 24 * bs * 2500 <= int(1.2 * (1 << 30))

    rng = np.random.default_rng(44717)
    n, n_sites = 20, 180
    gl = rng.uniform(0.05, 0.95, size=(n, n_sites, 3))
    gl /= gl.sum(axis=2, keepdims=True)
    obs = rng.random((n, n_sites)) > 0.1
    excl = np.zeros(n, dtype=bool)
    excl[3] = True
    d_ref, d_small = {}, {}
    f_ref, l_ref = cohort.leave_one_out_frequencies(gl, obs, n_sites, excluded=excl, full_cohort=True, diagnostics=d_ref)
    monkeypatch.setattr(cohort, "_frequency_block_sites", lambda _n, _t: 17)
    f_small, l_small = cohort.leave_one_out_frequencies(gl, obs, n_sites, excluded=excl, full_cohort=True, diagnostics=d_small)
    assert_allclose(f_small, f_ref, **TOL)
    assert_allclose(l_small, l_ref, **TOL)
    assert d_small == d_ref


# ---------------------------------------------------------------------------
# 8. recombination/follow.py: edge-chunked expected/exposure accumulation
# ---------------------------------------------------------------------------
def test_item8_recombination_follow_chunked_parity(monkeypatch):
    rng = np.random.default_rng(44718)
    n_edges, n_bins = 9, 12
    positions = np.arange(0, n_bins * 100, 50, dtype=np.int64)
    n_samples = n_edges + 1
    edges = ParentEdges(
        sample_ids=tuple(f"s{i}" for i in range(n_samples)),
        parents=np.zeros(n_edges, dtype=np.int64),
        children=np.arange(1, n_samples, dtype=np.int64),
        slots=np.zeros(n_edges, dtype=np.int64),
        observed_parent_minimum=np.array([0, *([1] * n_edges)], dtype=np.int64),
        observed_parent_maximum=np.full(n_samples, 2, dtype=np.int64),
    )
    bin_edges = np.arange(0, (n_bins + 1) * 100, 100, dtype=np.int64)
    source = rng.choice([-1, 0, 1], size=(n_edges, n_bins), p=[0.2, 0.4, 0.4]).astype(np.int8)
    support = rng.uniform(0.6, 1.0, size=(n_edges, n_bins)).astype(np.float64)
    reset = np.zeros((n_edges, n_bins), dtype=bool)
    reset[:, 0] = True
    reset[2, 6] = True
    n_pos = len(positions)
    diag = PhaseDiagnostics(
        history_steps=(1,),
        settled=(True,),
        objective=((0.0,),),
        junction_candidates=(0,),
        withheld_joins=0,
        tie_breaks=0,
        called_alleles=2 * n_samples * n_pos,
        phased_heterozygotes=0,
        unphased_heterozygotes=0,
        phase_sets=n_samples,
        mirrored_solves=(None,),
        pairings=(None,),
    )
    phase = PhasedSamples(
        contig="chr1",
        sample_ids=edges.sample_ids,
        positions=positions,
        component_ids=np.zeros(n_pos, dtype=np.int32),
        bin_edges=bin_edges,
        bin_edge_offsets=np.array([0, len(bin_edges)], dtype=np.int64),
        bin_centers=(bin_edges[:-1] + 50.0).astype(np.float64),
        calls=np.zeros((n_samples, n_pos, 2), dtype=np.int8),
        coverage=np.zeros((0, 2), dtype=np.int64),
        coverage_offsets=np.zeros(n_samples + 1, dtype=np.int64),
        edges_identity=edges.identity,
        frame_undetermined=np.zeros((n_samples, n_pos), dtype=np.int8),
        phase_breaks=np.zeros(0, dtype=np.int64),
        phase_break_offsets=np.zeros(n_samples + 1, dtype=np.int64),
        chain_source=source,
        chain_support=support,
        chain_reset=reset,
        diagnostics=diag,
    )
    params = RecombinationParameters(bin_bp=150)
    gmaps = (
        ChromosomeGeneticMap("chr1"),
        ChromosomeGeneticMap("chr1", np.array([0.0, 500.0, 1200.0]), np.array([0.0, 0.8, 1.4])),
    )
    for gmap in gmaps:
        ref = rec_follow.map_chromosome(phase, edges, params, gmap)
        calls = 0
        orig = rec_follow._follow_and_posterior_all

        def spy(*args):
            nonlocal calls
            calls += 1
            return orig(*args)

        monkeypatch.setattr(rec_follow, "_POSTERIOR_MATRIX_BUDGET_BYTES", 1)
        monkeypatch.setattr(rec_follow, "_follow_and_posterior_all", spy)
        got = rec_follow.map_chromosome(phase, edges, params, gmap)
        monkeypatch.undo()
        assert calls == n_edges
        assert got.expected_crossovers.shape == (n_edges, 1)
        assert got.exposure.shape == (n_edges, 1)
        assert_allclose(got.expected_crossovers, ref.expected_crossovers.sum(axis=1, keepdims=True), **TOL)
        assert_allclose(got.exposure, ref.exposure.sum(axis=1, keepdims=True), **TOL)
        assert_array_equal(got.crossover_offsets, ref.crossover_offsets)
        assert_allclose(got.crossovers, ref.crossovers, **TOL)
        assert_array_equal(got.reported_intervals, ref.reported_intervals)
        assert_array_equal(got.callable_offsets, ref.callable_offsets)
        assert_allclose(got.callable_spans, ref.callable_spans, **TOL)
        assert_array_equal(got.marker_counts, ref.marker_counts)
        assert_allclose(got.map.expected_crossovers, ref.map.expected_crossovers, **TOL)
        assert_allclose(got.map.exposure_meiosis_bp, ref.map.exposure_meiosis_bp, **TOL)
        assert_allclose(got.map.cumulative_observed_cM, ref.map.cumulative_observed_cM, **TOL)
        assert_allclose(got.summary.expected_crossovers, ref.summary.expected_crossovers, **TOL)
        assert_allclose(got.summary.exposure_meiosis_bp, ref.summary.exposure_meiosis_bp, **TOL)


# ---------------------------------------------------------------------------
# 9. evidence/quality/site_quality.py: merged intervals & exact boxcar runs
# ---------------------------------------------------------------------------
def test_item9_site_quality_peak_core_merged_intervals_and_runs(monkeypatch):
    rng = np.random.default_rng(44719)
    for smooth in (1, 2, 4, 5, 11):
        nb = 250
        start = (smooth - 1) // 2
        uniq = np.sort(rng.choice(nb, size=35, replace=False).astype(np.int64))
        offsets = np.arange(-start - 1, smooth - start + 1, dtype=np.int64)
        ref_keep = np.unique(
            np.concatenate([
                np.arange(0, min(smooth, nb), dtype=np.int64),
                np.arange(max(0, nb - smooth), nb, dtype=np.int64),
                np.clip((uniq[:, None] + offsets[None, :]).ravel(), 0, nb - 1),
            ])
        )
        iv_lo = np.concatenate(([0, max(0, nb - smooth)], np.maximum(0, uniq - (start + 1))))
        iv_hi = np.concatenate(([min(smooth, nb), nb], np.minimum(nb, uniq + (smooth - start + 1))))
        ms, me = sq._merge_half_open_intervals(iv_lo, iv_hi)
        got_keep = sq._expand_intervals(ms, me, int((me - ms).sum()), chunk_bins=17)
        assert_array_equal(got_keep, ref_keep)

    # Compare dense (nb <= max) vs sparse-merged vs run-encoded on tied + asymmetric integer data.
    x = np.concatenate([
        np.full(10, 0.0),
        np.full(50, 20.0),
        np.full(50, 21.0),
        np.full(50, 120.0),
        np.full(50, 121.0),
        np.full(15, 300.0),
        np.full(5, 800.0),
    ])
    for smooth in (1, 4, 5, 9):
        for rev in (False, True):
            monkeypatch.setattr(sq, "_WALK_MAXIMUM_BINS", 10_000)
            c_dense = sq._peak_core(x, smooth=smooth, integer=True, reverse=rev)
            b_dense = sq._bounds(c_dense, 0.5)
            monkeypatch.setattr(sq, "_WALK_MAXIMUM_BINS", 10)
            monkeypatch.setattr(sq, "_PEAK_CORE_SPARSE_MAX_BINS", 10_000)
            c_sparse = sq._peak_core(x, smooth=smooth, integer=True, reverse=rev)
            b_sparse = sq._bounds(c_sparse, 0.5)
            monkeypatch.setattr(sq, "_PEAK_CORE_SPARSE_MAX_BINS", 1)
            c_runs = sq._peak_core(x, smooth=smooth, integer=True, reverse=rev)
            assert "_runs" in c_runs
            b_runs = sq._bounds(c_runs, 0.5)
            for key in ("mode", "sd_left", "sd_right", "peak_density", "core_weight"):
                assert_allclose(c_sparse[key], c_dense[key], **TOL)
                assert_allclose(c_runs[key], c_dense[key], **TOL)
            assert c_sparse["tied_mode"] == c_dense["tied_mode"] == c_runs["tied_mode"]
            assert_allclose(b_sparse, b_dense, **TOL)
            assert_allclose(b_runs, b_dense, **TOL)

    # Large smooth=1024 on 20,000 overlapping bins must stay well under 128 MiB (naive broadcast is ~164 MB).
    monkeypatch.undo()
    x_big = np.concatenate([np.full(200, 0.0), np.arange(20_000, dtype=np.float64), np.full(200, 5_000_000.0)])
    monkeypatch.setattr(sq, "_WALK_MAXIMUM_BINS", 1_000)
    tracemalloc.start()
    try:
        sq._peak_core(x_big, smooth=1024, integer=True)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < (64 << 20)


# ---------------------------------------------------------------------------
# 10. evidence/read_sharing_tail.py: tiled prefix sums & lane cap
# ---------------------------------------------------------------------------
def test_item10_read_sharing_tail_tiled_prefix_parity(monkeypatch):
    rng = np.random.default_rng(44720)
    for n_sites in (63, 64, 65, 128, 193, 257):
        n_rows = 4
        for dtype in (np.int32, np.int64):
            depth = rng.integers(0, 12, size=(n_rows, n_sites), dtype=dtype)
            cuts = np.unique(np.clip(np.array([0, 31, 64, 65, 129, 190, n_sites], dtype=np.int64), 0, n_sites))
            blocks = np.empty(n_sites, dtype=np.int64)
            for j in range(len(cuts) - 1):
                blocks[cuts[j] : cuts[j + 1]] = j
            anchors = np.array([0, 30, min(64, n_sites - 1), n_sites - 1], dtype=np.int64)
            intervals = np.empty((2, 2 * len(anchors), 2), dtype=np.int64)
            for b, (lo, hi) in enumerate(((1, 10), (40, 140))):
                for i, a in enumerate(anchors):
                    intervals[b, i, 0] = max(0, a - hi)
                    intervals[b, i, 1] = max(0, a - lo)
                    intervals[b, len(anchors) + i, 0] = min(n_sites, a + lo)
                    intervals[b, len(anchors) + i, 1] = min(n_sites, a + hi)
            got_rows, got_blk = tail_mod._statistics(depth, anchors, intervals, blocks, cuts)
            # Brute-force reference using full float64 prefix sums.
            ref_rows = np.zeros_like(got_rows)
            ref_blk = np.zeros_like(got_blk)
            for r in range(n_rows):
                df = depth[r].astype(np.float64)
                pref = np.r_[0.0, np.cumsum(df)]
                pref2 = np.r_[0.0, np.cumsum(df * df)]
                for b in range(2):
                    for q in range(2 * len(anchors)):
                        s, e = int(intervals[b, q, 0]), int(intervals[b, q, 1])
                        if e <= s:
                            continue
                        a_idx = int(anchors[q % len(anchors)])
                        a = df[a_idx]
                        sq_v, ex_v = tail_mod._slab_moments(s, e, a, pref, pref2)
                        ref_rows[r, b, 0] += sq_v
                        ref_rows[r, b, 1] += ex_v
                        touched = {int(blocks[a_idx])} | set(blocks[s:e].tolist())
                        for blk in touched:
                            if blk == int(blocks[a_idx]):
                                ref_blk[blk, b, 0] += sq_v
                                ref_blk[blk, b, 1] += ex_v
                            else:
                                bs, be = max(s, int(cuts[blk])), min(e, int(cuts[blk + 1]))
                                sv, ev = tail_mod._slab_moments(bs, be, a, pref, pref2)
                                ref_blk[blk, b, 0] += sv
                                ref_blk[blk, b, 1] += ev
            assert_allclose(got_rows, ref_rows, **TOL)
            assert_allclose(got_blk, ref_blk, **TOL)

    # Lane cap under tight _PREFIX_BUDGET_BYTES.
    seen_lanes: list[int] = []
    orig_pm = tail_mod._paired_moments

    def spy_pm(depth, anchors, intervals, blocks, cuts, pair_count, rows, omitted, bounds):
        seen_lanes.append(omitted.shape[0])
        return orig_pm(depth, anchors, intervals, blocks, cuts, pair_count, rows, omitted, bounds)

    monkeypatch.setattr(tail_mod, "_PREFIX_BUDGET_BYTES", 1)
    monkeypatch.setattr(tail_mod, "_paired_moments", spy_pm)
    d = np.ones((4, 130), dtype=np.int32)
    tail_mod._statistics(d, np.array([10], dtype=np.int64), np.array([[[20, 100], [0, 0]]], dtype=np.int64),
                         np.zeros(130, dtype=np.int64), np.array([0, 130], dtype=np.int64))
    assert seen_lanes == [1]


# ---------------------------------------------------------------------------
# 11. observation/estimate.py: streaming above _UNIT_CACHE_LIMIT & zero-copy
# ---------------------------------------------------------------------------
def test_item11_observation_estimate_streaming_and_view(monkeypatch):
    rng = np.random.default_rng(44721)
    grid = np.array([1e-3, 1e-2, 0.2], dtype=np.float64)
    # Build > _UNIT_CACHE_LIMIT units mixing low-rate and high-rate regimes (plus boundary pairs).
    n_big = obs_est._UNIT_CACHE_LIMIT + 512
    u_good = np.tile(np.array([-0.5, -1.2, -5.0]), (n_big * 3 // 4, 1))
    u_bad = np.tile(np.array([-8.0, -4.0, -0.7]), (n_big - len(u_good), 1))
    units = np.ascontiguousarray(np.vstack([u_good, u_bad]) + rng.normal(0.0, 0.05, size=(n_big, 3)))

    seen_shares_memory: list[bool] = []
    orig_scan = obs_est._scan_pairs

    def spy_scan(frozen, first, second, ll, share):
        assert not frozen.flags.writeable
        seen_shares_memory.append(bool(np.shares_memory(frozen, units)))
        return orig_scan(frozen, first, second, ll, share)

    monkeypatch.setattr(obs_est, "_scan_pairs", spy_scan)
    est = obs_est.two_level_rate(units, n_big * 10, grid, fallback=1e-3)
    assert units.flags.writeable
    assert seen_shares_memory == [True]

    # Compare streaming result directly against vectorized reference Newton solver on (0, 2).
    t = units[:, 2] - units[:, 0]
    a0 = np.where(t > 0.0, np.exp(-np.maximum(t, 0.0)), 1.0)
    df = np.where(t > 0.0, -np.expm1(-np.maximum(t, 0.0)), np.expm1(np.minimum(t, 0.0)))
    m_base = np.where(t > 0.0, units[:, 2], units[:, 0])
    lo, hi = 1e-12, 1.0 - 1e-12
    pi = 0.5
    for _ in range(60):
        q = df / (a0 + pi * df)
        g, h = float(q.sum()), float(-(q * q).sum())
        if g > 0.0:
            lo = pi
        elif g < 0.0:
            hi = pi
        else:
            break
        if hi - lo <= 1e-15:
            pi = 0.5 * (lo + hi)
            break
        cand = pi - g / h if h < 0.0 else 0.5 * (lo + hi)
        if lo < cand < hi:
            if abs(cand - pi) <= 1e-15:
                pi = cand
                break
            pi = cand
        else:
            pi = 0.5 * (lo + hi)
    ref_ll = float((m_base + np.log(a0 + pi * df)).sum())
    assert est.outlier_rate == grid[0] and est.unexplained_rate == grid[2]
    assert_allclose(est.unexplained_share, pi, **ITER_TOL)
    assert_allclose(est.gain, ref_ll - float(units.sum(axis=0).max()), **ITER_TOL)

    # Boundary-pinned cases (d_low <= 0 and d_high >= 0) in streaming branch.
    u_left = np.column_stack([np.full(n_big, -1.0), np.full(n_big, -5.0)])
    u_right = np.column_stack([np.full(n_big, -5.0), np.full(n_big, -1.0)])
    e_left = obs_est.two_level_rate(u_left, n_big, np.array([0.01, 0.2]), fallback=0.01)
    e_right = obs_est.two_level_rate(u_right, n_big, np.array([0.01, 0.2]), fallback=0.01)
    assert e_left.outlier_rate == 0.01 and e_left.gain == 0.0
    assert e_right.outlier_rate == 0.2 and e_right.gain == 0.0

    # Cached branch (n_units <= _UNIT_CACHE_LIMIT) also matches.
    u_small = np.ascontiguousarray(units[:500])
    e_small = obs_est.two_level_rate(u_small, 5000, grid, fallback=1e-3)
    assert e_small.outlier_rate == grid[0] and e_small.gain == 0.0


def test_item_new_and_modified_kernels_declared_only():
    _assert_declared_only(
        residual_births._residual_records_compact,
        reads._offset_operators_chunk,
        tail_mod._tiled_range_sum,
        tail_mod._paired_moments,
        obs_est._scan_pairs,
        rec_follow._follow_and_posterior_all,
    )
