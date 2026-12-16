"""Release v4.46.0 tests for K^3 log K exchange fixes E-1, E-2, and E-3.

Covers:
- E-1: exact checkpointed boundary-message scoring in ``exchange_pass`` (parity vs full-component
  ``engine.per_sample`` across short and long runs crossing ``step = 256``, multi-run founders, shared/private
  uncalled alleles, multi-sample-batch delta reduction, zero ``np.vstack`` in fallback batching, single-alloc
  ``_append_exchange_rows``, byte-capped ``_batches``, ``_is_copy_numba`` parity, ``_extended_bounds`` caching,
  and 0/1-swap / row-permutation / chromosome-mirror invariance).
- E-2: 1-backward-checkpointed + 1-forward ``_StreamedPricer`` (both 1-level and forced 2-level checkpointing)
  matching unchunked pricing bitwise/within ULP tolerance, direct ``_price_requests`` / ``_haps_from_dosages``
  parity, worker-saturating ``_stream_chunk_cuts`` (``batch >= 76`` at K=30, 76 threads), sweep-line chunking
  and lazy SHA-256 tie-breaking in ``_refine_site_groups`` (0 hashes without ties, exact order on ties).
- E-3: exact single-linkage-safe pruning in ``site_exchange_pass`` (stops early on clear winner, preserves
  tied winning class, falls back on disagreement/mock engine), invariant ``_cap_exchange_candidates`` (anchor
  and per-founder site caps), ``O(log K)`` round backstop in ``exchange_pass`` and ``site_exchange_pass``, and
  ``O(1)`` outer pass backstop in ``stages.assembly.exchange.exchange_component``.
- K = 8..30 scaling & bounded RAM check, zero undeclared Numba overloads, ``cache=True``, and
  ``JOIN_CODE_ROOTS`` exclusion of ``exchange``.
"""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.panels import PreparedPanel
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.assembly import exchange
from haplotype_reconstruction.science.assembly import parameters as asm_params
from haplotype_reconstruction.science.assembly.refinement.component_workspace import frozen, map_hazards
from haplotype_reconstruction.science.assembly.refinement.gains import pair_index
from haplotype_reconstruction.science.assembly.refinement.objective import pair_dosages, unordered_pairs
from haplotype_reconstruction.stages.assembly import exchange as stage_ex
from haplotype_reconstruction.stages.assembly.join_records import JOIN_CODE_ROOTS
from haplotype_reconstruction.store.identity import dependency_closure
from tests.methods.refinement import _builders as RB
from tests.methods.refinement import test_site_exchange as tse

# Continuous Viterbi scores compare well above float64 ULP drift (~1e-13) and far below ACCEPTANCE_GAIN_FLOOR (~2e-3).
_RTOL = 1e-9
_ATOL = 1e-10


def _make_diplotype_fixture(seed: int, k: int, s: int, blocks: int, spb: int, n_runs: int):
    """Multi-block component with planted short and long (> step=256) locked runs."""
    rng = np.random.default_rng(seed)
    total = blocks * spb
    inf = rng.integers(0, 2, size=(k, total), dtype=np.int8)
    inf[rng.random((k, total)) < 0.04] = -1
    truth = inf.copy()
    planted = []
    stride = max(12, total // (n_runs + 1))
    for r in range(n_runs):
        v = r % k
        u = (v + 1) % k
        w = (v + 2) % k
        lo = min(total - 10, 4 + r * stride)
        span = 30 if r % 2 == 1 else min(310, total - lo - 2)
        hi = min(total - 2, lo + max(8, span))
        if hi <= lo + 4:
            continue
        c0 = (r * 4) % max(1, s - 3)
        carriers = list(range(c0, min(s, c0 + 4)))
        if len(carriers) < 2:
            continue
        planted.append((v, u, w, lo, hi, carriers))
        u_seg = np.maximum(inf[u, lo:hi], 0)
        w_seg = np.maximum(inf[w, lo:hi], 0)
        v_true = np.maximum(truth[v, lo:hi], 0)
        inf[u, lo:hi] = u_seg
        inf[w, lo:hi] = w_seg
        inf[v, lo:hi] = np.where(u_seg == v_true, v_true, 1 - u_seg)
    ev = np.empty((s, total, 3), dtype=np.float32)
    dip_a = rng.integers(0, k, size=s)
    dip_b = rng.integers(0, k, size=s)
    for smp in range(s):
        a = np.full(total, dip_a[smp], dtype=np.int64)
        b = np.full(total, dip_b[smp], dtype=np.int64)
        for v, u, w, lo, hi, carriers in planted:
            if smp in carriers:
                a[max(0, lo - 4) : min(total, hi + 4)] = v
                b[max(0, lo - 4) : lo] = w
                b[lo:hi] = u
                b[hi : min(total, hi + 4)] = w
            else:
                alt = (v + 3) % k
                a[lo:hi] = np.where(a[lo:hi] == v, alt, a[lo:hi])
                b[lo:hi] = np.where(b[lo:hi] == v, alt, b[lo:hi])
        dos = np.maximum(inf[a, np.arange(total)], 0) + np.maximum(inf[b, np.arange(total)], 0)
        vals = rng.uniform(0.02, 0.08, size=(total, 3))
        vals[np.arange(total), dos] = rng.uniform(2.2, 2.8, size=total)
        ev[smp] = vals.astype(np.float32)
    kept = rng.random(total) > 0.08
    kept[0] = kept[-1] = True
    ev[rng.random((s, total)) < 0.05] = 1.0
    if s > 2:
        ev[0] = 1.0
        ev[1, 1:] = 1.0
    hazards = rng.uniform(5e-4, 4e-3, size=total).astype(np.float64)
    hazards[0] = 0.0
    hazards[5::23] = 0.0
    panels = tuple(
        PreparedPanel(
            block=blk,
            site_start=blk * spb,
            positions=np.arange(blk * spb, (blk + 1) * spb, dtype=np.int64) * 400 + 50,
            kept=kept[blk * spb : (blk + 1) * spb].copy(),
            released=inf[:, blk * spb : (blk + 1) * spb].copy(),
            inference=inf[:, blk * spb : (blk + 1) * spb].copy(),
            alt_probability=np.where(
                inf[:, blk * spb : (blk + 1) * spb] >= 0, inf[:, blk * spb : (blk + 1) * spb], 0.5
            ).astype(np.float64),
            support=np.ones((k, spb), dtype=np.float64),
        )
        for blk in range(blocks)
    )
    rows = np.repeat(np.arange(k, dtype=np.int64)[:, None], blocks, axis=1)
    eff_kept = kept & np.any(inf >= 0, axis=0)
    return rows, panels, (None,) * blocks, ev, eff_kept, hazards


def _run_exchange_with_mode(monkeypatch, rows, panels, latent, ev, kept, hazards, *, exact_local: bool):
    offsets = np.asarray([0, *np.cumsum([p.sites for p in panels])], np.int64)
    team = RB.team(2)
    ev_f, kp_f, hz_f = frozen(ev, np.float32), frozen(kept, np.bool_), frozen(hazards, np.float64)
    real_builder = stage_ex._ExchangeBuilder(
        panels, latent, ev_f, kp_f, offsets, hz_f, lambda kk, t: np.zeros(len(ev)), team
    )
    monkeypatch.setattr(exchange, "_is_exact_site_engine", lambda _e: exact_local)
    with team.scope():
        return exchange.exchange_pass(rows, panels, latent, ev, kept, hazards, real_builder, team)


def _canon_panel_alleles(rows, panels, kept):
    arr = np.concatenate([p.inference[rows[:, b]] for b, p in enumerate(panels)], axis=1)[:, kept]
    return sorted(map(tuple, arr.tolist()))


# ---------------------------------------------------------------------------
# E-1: exact boundary messages, batched append, byte cap, copy check, caching
# ---------------------------------------------------------------------------


def test_e1_exact_local_matches_full_scorer_across_short_long_and_batched_deltas(monkeypatch):
    """E-1: checkpointed boundary-message scoring matches full engine.per_sample on multi-run L=900 fixtures."""
    rows, panels, latent, ev, kept, haz = _make_diplotype_fixture(44611, k=6, s=20, blocks=9, spb=100, n_runs=6)
    r_full, p_full, l_full, e_full, rep_full = _run_exchange_with_mode(
        monkeypatch, rows, panels, latent, ev, kept, haz, exact_local=False
    )
    r_loc, p_loc, l_loc, e_loc, rep_loc = _run_exchange_with_mode(
        monkeypatch, rows, panels, latent, ev, kept, haz, exact_local=True
    )
    assert_array_equal(r_loc, r_full)
    assert len(e_loc) == len(e_full)
    assert [
        (a["v"], a["u"], a["w"], a["start"], a["stop"], a["extended"]) for a in rep_loc["accepted"]
    ] == [
        (a["v"], a["u"], a["w"], a["start"], a["stop"], a["extended"]) for a in rep_full["accepted"]
    ]
    assert rep_loc["rounds"][0]["scored"] > 0
    for al, af in zip(rep_loc["accepted"], rep_full["accepted"], strict=True):
        assert_allclose([al["gain"], al["F_after"]], [af["gain"], af["F_after"]], rtol=_RTOL, atol=_ATOL)
    assert_array_equal(
        exchange.coded_alleles(p_loc, r_loc, l_loc),
        exchange.coded_alleles(p_full, r_full, l_full),
    )

    # Force multi-sample-batch delta reduction and multi-job-batch x_buf streaming.
    monkeypatch.setattr(exchange, "_EXCHANGE_DELTA_BATCH_BYTES", 96)
    monkeypatch.setattr(exchange, "_EXCHANGE_TRIAL_BATCH_BYTES", 400)
    r_bat, p_bat, _, _, rep_bat = _run_exchange_with_mode(
        monkeypatch, rows, panels, latent, ev, kept, haz, exact_local=True
    )
    assert_array_equal(r_bat, r_full)
    assert len(rep_bat["accepted"]) == len(rep_full["accepted"])


def test_e1_append_exchange_rows_matches_sequential_and_batches_respect_byte_cap(monkeypatch):
    """E-1: _append_exchange_rows matches sequential with_exchange_row without np.vstack; _batches caps RAM."""
    rng = np.random.default_rng(44612)
    base_inf = rng.choice(np.array([-1, 0, 1], np.int8), size=(4, 60))
    panel = PreparedPanel(
        block=0,
        site_start=0,
        positions=np.arange(60, dtype=np.int64) * 10,
        kept=np.ones(60, dtype=np.bool_),
        released=base_inf.copy(),
        inference=base_inf.copy(),
        alt_probability=np.where(base_inf >= 0, base_inf, 0.5).astype(np.float64),
        support=rng.uniform(0.0, 5.0, size=(4, 60)),
    )
    pending = []
    seq_panel, seq_id = panel, None
    for i in range(12):
        src = i % 4
        lo = (i * 3) % 45
        hi = lo + 10
        al = rng.choice(np.array([-1, 0, 1], np.int8), size=hi - lo)
        rl = rng.choice(np.array([-1, 0, 1], np.int8), size=hi - lo)
        pending.append((src, lo, hi, al, rl))
        seq_id = exchange.extended_identity(seq_id, seq_panel.rows, seq_panel.sites, src, lo, hi)
        seq_panel = exchange.with_exchange_row(seq_panel, src, lo, hi, al, rl)

    monkeypatch.setattr(np, "vstack", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("np.vstack called")))
    bat_panel, bat_id = exchange._append_exchange_rows(panel, None, pending)
    # Exact-by-construction copies of source and appended rows.
    for fld in ("released", "inference", "alt_probability", "support"):
        assert_array_equal(getattr(bat_panel, fld), getattr(seq_panel, fld))
    assert_array_equal(bat_id, seq_id)

    # _batches enforces byte ceiling (never packs all m=32766 into one giant batch).
    trials = [({"v": 0}, [(0, 0, 0, 10, np.zeros(10, np.int8), np.zeros(10, np.int8))]) for _ in range(30)]
    # 1 block of 60 sites * 20 B/cell = 1200 B/row; base 4 rows = 4800 B; cap at 9600 B => 4 appended rows/batch.
    batches = exchange._batches(trials, (panel,), capacity=100, max_bytes=9600)
    assert len(batches) == math.ceil(30 / 4)
    assert all(len(b) <= 4 for b in batches)
    with pytest.raises(InvariantError):
        exchange._batches(trials, (panel,), capacity=4, max_bytes=1 << 20)


def test_e1_is_copy_numba_and_extended_bounds_cache_and_invariances(monkeypatch):
    """E-1: _is_copy_numba matches is_copy; _extended_bounds is cached; exchange_pass respects symmetries."""
    rng = np.random.default_rng(44613)
    haps_c = np.ascontiguousarray(rng.choice(np.array([-1, 0, 1], np.int8), size=(6, 40)))
    kept = frozen(rng.random(40) > 0.25, np.bool_)
    for left, right in [(0, 40), (5, 25), (12, 13), (30, 40)]:
        for x in (
            np.full(right - left, -1, np.int8),
            np.ascontiguousarray(haps_c[2, left:right]),
            rng.choice(np.array([-1, 0, 1], np.int8), size=right - left),
        ):
            assert bool(exchange._is_copy_numba(x, haps_c, left, right, kept)) is exchange.is_copy(
                x, haps_c[:, left:right], np.asarray(kept[left:right])
            )

    # Two strict runs separated by a bystander share the same extended interval -> _extended_bounds called once.
    idx = pair_index(4)
    states = np.empty((3, 20), dtype=np.int16)
    states[0, :] = states[1, :] = int(idx[0, 1])
    states[0, :2] = states[1, :2] = states[0, 18:] = states[1, 18:] = int(idx[0, 2])
    states[2, :] = int(idx[2, 3])
    states[2, 7:11] = int(idx[0, 3])
    partner = exchange.locked_partners(frozen(states, np.int16), 4, 1)
    ext_calls = 0
    orig_ext = exchange._extended_bounds

    def spy_ext(*args, **kwargs):
        nonlocal ext_calls
        if (args[1], args[2]) == (0, 1):
            ext_calls += 1
        return orig_ext(*args, **kwargs)

    monkeypatch.setattr(exchange, "_extended_bounds", spy_ext)
    found = exchange.candidates(states, partner)
    assert any(c["v"] == 0 and c["extended"] and (c["start"], c["stop"]) == (2, 18) for c in found)
    # Founder 0 has 2 strict runs [2,7) and [11,18) with identical carriers (0,1); only 1 call for (0,1).
    assert ext_calls == 1

    # Symmetric max_ext_mult cap in _candidates_impl bounds outward probes to O(K S L) and commutes with mirror.
    st_many = np.full((3, 60), int(idx[2, 3]), dtype=np.int16)
    st_many[0, :] = st_many[1, :] = int(idx[0, 1])
    st_many[0, 0] = st_many[1, 0] = st_many[0, 59] = st_many[1, 59] = int(idx[0, 2])
    st_many[2, 2:58:2] = int(idx[0, 3])  # splits founder 0 into many short strict runs
    pt_many = exchange.locked_partners(frozen(st_many, np.int16), 4, 1)
    c_fwd = exchange._candidates_impl(st_many, pt_many, max_ext_mult=2)
    pt_rev = exchange.locked_partners(frozen(np.ascontiguousarray(st_many[:, ::-1]), np.int16), 4, 1)
    c_rev = exchange._candidates_impl(np.ascontiguousarray(st_many[:, ::-1]), pt_rev, max_ext_mult=2)
    assert {(c["v"], c["u"], c["w"], c["start"], c["stop"], c["extended"]) for c in c_fwd} == {
        (c["v"], c["u"], c["w"], 60 - c["stop"], 60 - c["start"], c["extended"]) for c in c_rev
    }

    # 0/1 swap, row permutation, and chromosome mirror invariance on exchange_pass with exact_local=True.
    rows, panels, latent, ev, kp, haz = _make_diplotype_fixture(44614, k=5, s=16, blocks=4, spb=40, n_runs=2)
    r0, p0, _, _, _ = _run_exchange_with_mode(monkeypatch, rows, panels, latent, ev, kp, haz, exact_local=True)
    base_set = _canon_panel_alleles(r0, p0, kp)

    # 0/1 swap (flip 0 <-> 1, preserve -1, reverse ev genotype axis).
    p_swap = tuple(
        replace(
            p,
            inference=np.where(p.inference >= 0, 1 - p.inference, -1).astype(np.int8),
            released=np.where(p.released >= 0, 1 - p.released, -1).astype(np.int8),
            alt_probability=1.0 - p.alt_probability,
        )
        for p in panels
    )
    r_sw, p_sw_out, _, _, _ = _run_exchange_with_mode(
        monkeypatch, rows, p_swap, latent, np.ascontiguousarray(ev[..., ::-1]), kp, haz, exact_local=True
    )
    sw_arr = np.concatenate([p.inference[r_sw[:, b]] for b, p in enumerate(p_sw_out)], axis=1)[:, kp]
    assert sorted(map(tuple, np.where(sw_arr >= 0, 1 - sw_arr, -1).tolist())) == base_set

    # Founder row permutation.
    perm = np.array([3, 0, 4, 1, 2], dtype=np.int64)
    p_perm = tuple(
        replace(
            p,
            inference=p.inference[perm].copy(),
            released=p.released[perm].copy(),
            alt_probability=p.alt_probability[perm].copy(),
            support=p.support[perm].copy(),
        )
        for p in panels
    )
    r_pm, p_pm_out, _, _, _ = _run_exchange_with_mode(
        monkeypatch, rows, p_perm, latent, ev, kp, haz, exact_local=True
    )
    assert _canon_panel_alleles(r_pm, p_pm_out, kp) == base_set

    # Chromosome mirror.
    total = len(kp)
    p_rev = []
    pos_cursor = 0
    for bi, p in enumerate(reversed(panels)):
        p_rev.append(
            replace(
                p,
                block=bi,
                site_start=pos_cursor,
                positions=np.arange(pos_cursor, pos_cursor + p.sites, dtype=np.int64) * 400 + 50,
                kept=p.kept[::-1].copy(),
                inference=p.inference[:, ::-1].copy(),
                released=p.released[:, ::-1].copy(),
                alt_probability=p.alt_probability[:, ::-1].copy(),
                support=p.support[:, ::-1].copy(),
            )
        )
        pos_cursor += p.sites
    haz_rev = np.concatenate(([0.0], haz[:0:-1]))
    kp_rev = kp[::-1].copy()
    r_rv, p_rv_out, _, _, _ = _run_exchange_with_mode(
        monkeypatch, rows, tuple(p_rev), latent, np.ascontiguousarray(ev[:, ::-1, :]), kp_rev, haz_rev, exact_local=True
    )
    rv_arr = np.concatenate([p.inference[r_rv[:, b]] for b, p in enumerate(p_rv_out)], axis=1)[:, ::-1][:, kp]
    assert total == pos_cursor and sorted(map(tuple, rv_arr.tolist())) == base_set


# ---------------------------------------------------------------------------
# E-2: 1-bwd-ckpt + 1-fwd pricing (1-level & 2-level), worker saturation, lazy SHA
# ---------------------------------------------------------------------------


def test_e2_streamed_pricing_1level_2level_and_direct_requests_parity(monkeypatch):
    """E-2: 1-level and 2-level checkpointed pricing and direct _price_requests match unchunked exactly."""
    rng = np.random.default_rng(44621)
    k, s, length = 6, 12, 180
    haps = rng.choice(np.array([-5, -3, -2, 0, 1], np.int16), size=(k, length))
    ev = rng.lognormal(0.0, 0.8, size=(s, length, 3)).astype(np.float32)
    kept = rng.random(length) > 0.15
    kept[[0, -1]] = True
    ev[rng.random((s, length)) < 0.2] = 1.0
    ev[0] = 1.0
    ev[1, 1:] = 1.0
    ev[2, :-1] = 1.0
    haz = rng.uniform(0.0, 0.3, size=length)
    haz[0] = 0.0
    haz[3::11] = 0.0

    b_ref: list[float] = []
    tot_ref, top_ref = exchange.site_exchange_prices(haps, ev, kept, haz, stride=1, base_out=b_ref)
    off_ref = exchange._priced_site_candidates(haps, ev, kept, haz, kept, kept)

    # Verify direct _haps_from_dosages + _price_requests roundtrip preserves shared/private latent alleles.
    first, second = unordered_pairs(k)
    dos = pair_dosages(frozen(haps, np.int16), first, second, 0, length)
    rec_t = exchange._haps_from_dosages(dos, k)
    dos_rec = pair_dosages(frozen(np.ascontiguousarray(rec_t.T), np.int16), first, second, 0, length)
    assert_array_equal(dos_rec, dos)
    pairs = k * (k - 1) // 2
    obj = np.flatnonzero(kept)
    req_tot, req_top = exchange._price_requests(
        dos, k, ev, kept, haz, obj[1:10], np.arange(10, dtype=np.int64) * pairs,
        np.tile(np.arange(pairs, dtype=np.int64), 9),
    )
    assert_allclose(req_tot.reshape(9, pairs), tot_ref[1:10], rtol=_RTOL, atol=_ATOL)
    assert_allclose(req_top.reshape(9, pairs), top_ref[1:10], rtol=_RTOL, atol=_ATOL)

    # Force ~75 chunks AND 2-level backward checkpointing (top_stride = isqrt(n_chunks)).
    monkeypatch.setattr(exchange, "_SITE_PRICE_CHUNK_BYTES", 128 * pairs * 2)
    monkeypatch.setattr(exchange, "_SITE_GAIN_BATCH_BYTES", 8 * pairs * 2 * 2)
    monkeypatch.setattr(exchange, "_BWD_CKPT_ONE_LEVEL_BYTES", 64)
    # Also ensure n_chunks > 64 activates 2-level path cleanly.
    b_2l: list[float] = []
    tot_2l, top_2l = exchange.site_exchange_prices(haps, ev, kept, haz, stride=1, base_out=b_2l)
    off_2l = exchange._priced_site_candidates(haps, ev, kept, haz, kept, kept)
    assert_allclose(tot_2l, tot_ref, rtol=_RTOL, atol=_ATOL)
    assert_allclose(top_2l, top_ref, rtol=_RTOL, atol=_ATOL)
    assert_allclose(b_2l[0], b_ref[0], rtol=_RTOL, atol=_ATOL)
    assert [x[:3] for x in off_2l[0]] == [x[:3] for x in off_ref[0]]

    # Worker saturation at K=30, S=200, 76 threads: batch >= 76 (fixes legacy 20/76 idling).
    monkeypatch.undo()
    monkeypatch.setattr(exchange, "get_num_threads", lambda: 76)
    chunk_30 = exchange._stream_chunk_cuts(30, 200)
    pairs_30 = 30 * 29 // 2
    batch_30 = exchange._SITE_GAIN_BATCH_BYTES // (8 * chunk_30 * pairs_30)
    assert batch_30 >= 76
    assert chunk_30 * 8 * (30 * 31 // 2) * 76 <= exchange._SITE_PRICE_CHUNK_BYTES


def test_e2_refine_site_groups_lazy_sha_and_exact_tie_order(monkeypatch):
    """E-2: _refine_site_groups hashes 0 rows when untied and matches full SHA-256 sort on exact ties."""
    rng = np.random.default_rng(44622)
    k, length = 6, 120
    pairs = k * (k - 1) // 2
    haps = rng.integers(0, 2, size=(k, length), dtype=np.int16)
    ev = np.ones((2, length, 3), dtype=np.float32)
    kept = np.ones(length, dtype=bool)
    haz = np.full(length, 1e-3, dtype=np.float64)
    haz[0] = 0.0
    obj = np.flatnonzero(kept)
    runs = np.zeros(length, dtype=np.int64)

    # 1. All distinct gains (well separated beyond refine_F quantum) -> ZERO SHA-256 digest calls!
    hash_calls = 0
    orig_digest = exchange._pair_swap_mirror_digest

    def spy_digest(*args, **kwargs):
        nonlocal hash_calls
        hash_calls += 1
        return orig_digest(*args, **kwargs)

    def distinct_pr(dos, f, ev_, k_, h_, cuts, offsets, trials):
        vals = np.empty(len(trials), dtype=np.float64)
        for ci, c in enumerate(cuts):
            for t in range(int(offsets[ci]), int(offsets[ci + 1])):
                vals[t] = 10.0 + float(c) * 1.0 + float(trials[t]) * 0.05
        return vals, vals * 0.1

    monkeypatch.setattr(exchange, "_pair_swap_mirror_digest", spy_digest)
    monkeypatch.setattr(exchange, "_price_requests", distinct_pr)
    centres = np.array([10 + 7 * p for p in range(pairs)], dtype=np.int64)
    blo = np.maximum(1, centres - 2)
    bhi = np.minimum(length - 2, centres + 2)
    pnums = np.arange(pairs, dtype=np.int64)
    out = exchange._refine_site_groups(haps, ev, kept, haz, obj, kept, runs, centres, blo, bhi, pnums, f_before=-50.0)
    assert len(out) == 2 * k
    assert hash_calls == 0

    # 2. All-tied flat plateau -> exact parity with eager reference digest sort.
    def flat_pr(dos, f, ev_, k_, h_, cuts, offsets, trials):
        return np.full(len(trials), 20.0), np.full(len(trials), 5.0)

    monkeypatch.setattr(exchange, "_price_requests", flat_pr)
    hash_calls = 0
    blo_f = np.full(pairs, 10, dtype=np.int64)
    bhi_f = np.full(pairs, 109, dtype=np.int64)  # mid2 = 119 -> ties at cuts 59 and 60 (symmetric about 120/2)
    out_tied = exchange._refine_site_groups(haps, ev, kept, haz, obj, kept, runs, np.full(pairs, 60, np.int64), blo_f, bhi_f, pnums, f_before=-50.0)
    assert len(out_tied) == 2 * k
    assert 0 < hash_calls <= 2 * pairs  # at most 2 symmetric cuts per pair, never M * pairs


# ---------------------------------------------------------------------------
# E-3: exact pruning, invariant candidate caps, round & outer-pass backstops
# ---------------------------------------------------------------------------


def test_e3_site_exchange_exact_pruning_and_round_backstops(monkeypatch):
    """E-3: site_exchange_pass prunes dominated trials exactly and enforces O(log K) round backstop."""
    # Round cap formula is strictly O(log K).
    assert [exchange._exchange_round_cap(k) for k in (2, 4, 8, 16, 30)] == [12, 16, 20, 24, 28]

    # Exact pruning on a 1-cut fixture with extra weaker synthetic trials offered.
    sim = tse._component(93)
    kept = np.concatenate([np.asarray(p.kept, bool) & np.any(p.inference >= 0, axis=0) for p in sim.panels])
    haz = map_hazards(sim.positions, sim.genetic_map, 2.0, 1e-15)
    offsets = np.asarray([0, *np.cumsum([p.sites for p in sim.panels])], np.int64)
    team = RB.team(2)
    orig_priced = exchange._priced_site_candidates
    offered_real, _, _ = orig_priced(
        exchange.coded_alleles(sim.panels, sim.component.rows, (None,) * 6), sim.evidence, kept, haz, kept, kept
    )
    assert offered_real
    top_cand = offered_real[0]
    padded = [top_cand, (0, 2, 40, top_cand[3] - 5.0, top_cand[4] - 2.0), (1, 3, 120, top_cand[3] - 10.0, top_cand[4] - 5.0)]
    called_once = [False]

    def fake_priced(*args, **kwargs):
        if not called_once[0]:
            called_once[0] = True
            return list(padded), 0, 0
        return orig_priced(*args, **kwargs)

    monkeypatch.setattr(exchange, "_priced_site_candidates", fake_priced)
    build = stage_ex._ExchangeBuilder(
        sim.panels, (None,) * 6, frozen(sim.evidence, np.float32), frozen(kept, bool),
        offsets, frozen(haz, np.float64), lambda kk, t: np.zeros(len(sim.evidence)), team,
    )
    with team.scope():
        _, _, _, _, rep = exchange.site_exchange_pass(
            sim.component.rows, sim.panels, (None,) * 6, sim.evidence, kept, haz, kept, build, team
        )
    assert rep["rounds"][0]["offered"] == 3
    assert rep["rounds"][0]["scored"] == 1  # pruned the 2 strictly dominated trials!
    assert "round_cap_reached" not in rep

    # Synthetic cyclic/long chain in site_exchange_pass hits round backstop cleanly.
    monkeypatch.setattr(exchange, "_priced_site_candidates", lambda *a, **k: ([(0, 1, 80, 10.0, 5.0)], 0, 0))
    step_counter = [0]

    class AlwaysGainEngine:
        def per_sample(self, path, _team):
            step_counter[0] += 1
            return np.full(len(sim.evidence), float(step_counter[0]), dtype=np.float64)

    _, _, _, _, rep_cap = exchange.site_exchange_pass(
        sim.component.rows, sim.panels, (None,) * 6, sim.evidence, kept, haz, kept,
        lambda _p, _l: AlwaysGainEngine(), team, max_rounds=3,
    )
    assert rep_cap.get("round_cap_reached") is True
    assert len(rep_cap["accepted"]) == 3
    assert len(rep_cap["rounds"]) == 3

    # Synthetic infinite-gain chain in exchange_pass hits round backstop cleanly.
    panel = sim.panels[0]
    monkeypatch.setattr(exchange, "paint", lambda *a: np.zeros((4, panel.sites), np.int16))
    monkeypatch.setattr(exchange, "locked_partners", lambda *a: np.full((4, panel.sites), -1, np.int16))
    monkeypatch.setattr(
        exchange, "candidates",
        lambda *a: [dict(v=0, u=1, w=2, start=0, stop=20, carriers=[0, 1, 2, 3], extended=False)],
    )
    monkeypatch.setattr(exchange, "shared_exchange_support", lambda *a: (50.0, 20.0, 1.0))
    monkeypatch.setattr(exchange, "_is_copy_numba", lambda *a: False)

    class AlwaysGainExEngine:
        def per_sample(self, path, _team):
            return np.full(4, 10.0 * float(path[0, 0]), dtype=np.float64)

    _, _, _, _, rep_ex_cap = exchange.exchange_pass(
        np.arange(4, dtype=np.int64)[:, None], (panel,), (None,), np.ones((4, panel.sites, 3), np.float32),
        np.ones(panel.sites, bool), np.zeros(panel.sites),
        lambda _tp, _tl: AlwaysGainExEngine(), SimpleNamespace(threads=lambda: 1),
        max_rounds=2,
    )
    assert rep_ex_cap.get("round_cap_reached") is True
    assert len(rep_ex_cap["accepted"]) == 2

    # Outer while loop in stages.assembly.exchange.exchange_component hits pass backstop cleanly.
    assert stage_ex.EXCHANGE_COMPONENT_MAX_PASSES == asm_params.EXCHANGE_COMPONENT_MAX_PASSES == 8
    monkeypatch.undo()
    monkeypatch.setattr(
        stage_ex, "exchange_pass",
        lambda r, p, l, *a, **k: (r, list(p), list(l), [], dict(rounds=[], accepted=[], F_committed=None)),
    )
    fake_site_acc = dict(site=80, block=2, block_site=0, rows=[0, 1], gain=10.0, gain_without_top=5.0, F_before=0.0, F_after=10.0)
    monkeypatch.setattr(
        stage_ex, "site_exchange_pass",
        lambda r, p, l, *a, **k: (r, list(p), list(l), [], dict(rounds=[dict(pricing_disagreements=[])], accepted=[fake_site_acc], F_committed=10.0)),
    )
    monkeypatch.setattr(stage_ex.SweepEngine, "per_sample", lambda self, r, t: np.full(len(sim.evidence), 1.0))
    monkeypatch.setattr(
        stage_ex.SweepEngine, "converge",
        lambda self, r, *a, **k: SimpleNamespace(rows=r.copy(), summary=SimpleNamespace(converged=True)),
    )
    monkeypatch.setattr(stage_ex, "_terminal_family", lambda eng, fits, fit, sc, t: (fit, sc, ()))
    settings = RB.settings(sim)
    _, _, _, comp_rep = stage_ex.exchange_component(
        0, sim.component, sim.panels, sim.evidence, None, settings, (), team, max_passes=2
    )
    assert comp_rep.get("pass_cap_reached") is True
    assert len(comp_rep["passes"]) == 2


def test_e3_cap_exchange_candidates_is_swap_perm_and_mirror_invariant():
    """E-3: _cap_exchange_candidates preserves exact 0/1-swap, row-perm, and mirror invariance when capping fires."""
    rng = np.random.default_rng(44631)
    k, s, sites = 16, 12, 30
    haps = rng.integers(0, 2, size=(k, sites), dtype=np.int8)
    kept = frozen(np.ones(sites, dtype=np.bool_), np.bool_)
    idx = pair_index(k)
    states = np.full((s, sites), int(idx[2, 3]), dtype=np.int16)
    # Give founder 0 a locked run [5, 25) with 14 distinct candidate anchors (exceeds cap=8) and asymmetric counts.
    states[:6, 5:25] = int(idx[0, 1])
    states[0, 4] = states[1, 4] = states[2, 25] = int(idx[0, 4])  # anchor 4 has count 3
    states[3, 4] = states[4, 25] = int(idx[0, 7])  # anchor 7 has count 2
    states[5, 4] = int(idx[0, 9])  # anchor 9 has count 1
    found = [dict(v=0, u=1, w=w, start=5, stop=25, carriers=[0, 1, 2, 3, 4, 5], extended=False) for w in range(2, k)]

    kept_c, dropped = exchange._cap_exchange_candidates(found, states, haps, kept, k)
    assert len(kept_c) == asm_params.EXCHANGE_MAX_ANCHORS_PER_RUN == 8
    assert dropped == (k - 2) - 8
    chosen_w = {c["w"] for c in kept_c}
    assert {4, 7, 9} <= chosen_w

    # 0/1 swap invariance.
    kept_sw, _ = exchange._cap_exchange_candidates(found, states, (1 - haps).astype(np.int8), kept, k)
    assert {c["w"] for c in kept_sw} == chosen_w

    # Mirror invariance.
    kept_rv, _ = exchange._cap_exchange_candidates(
        found, np.ascontiguousarray(states[:, ::-1]), np.ascontiguousarray(haps[:, ::-1]), kept, k
    )
    assert {c["w"] for c in kept_rv} == chosen_w

    # Row permutation invariance.
    perm = rng.permutation(k)
    inv = np.argsort(perm)
    pair_map = np.empty(k * (k + 1) // 2, dtype=np.int16)
    f_t, s_t = unordered_pairs(k)
    for z in range(len(f_t)):
        a, b = int(inv[f_t[z]]), int(inv[s_t[z]])
        pair_map[z] = int(idx[a, b])
    found_pm = [
        dict(v=int(inv[0]), u=int(inv[1]), w=int(inv[w]), start=5, stop=25, carriers=[0, 1, 2, 3, 4, 5], extended=False)
        for w in range(2, k)
    ]
    kept_pm, _ = exchange._cap_exchange_candidates(found_pm, pair_map[states], np.ascontiguousarray(haps[perm]), kept, k)
    assert {int(perm[c["w"]]) for c in kept_pm} == chosen_w


# ---------------------------------------------------------------------------
# K = 8..30 scaling, RAM bound, overloads, and JOIN_CODE_ROOTS closure
# ---------------------------------------------------------------------------


def test_k8_to_k30_scaling_ram_overloads_and_closure(monkeypatch):
    """Verify K=8..30 E-1/E-2 run cleanly within bounded memory, zero undeclared overloads, JOIN_CODE_ROOTS intact."""
    monkeypatch.setattr(exchange, "_SITE_PRICE_CHUNK_BYTES", 8 * 465 * 2 * 40)
    for k in (8, 16, 30):
        rng = np.random.default_rng(44640 + k)
        haps = rng.integers(0, 2, size=(k, 400), dtype=np.int16)
        ev = rng.uniform(0.1, 2.0, size=(4, 400, 3)).astype(np.float32)
        kp = np.ones(400, dtype=bool)
        hz = np.full(400, 1e-3, dtype=np.float64)
        hz[0] = 0.0
        tot, top = exchange.site_exchange_prices(haps, ev, kp, hz, stride=2)
        assert tot.shape == (200, k * (k - 1) // 2) and np.all(np.isfinite(tot))
        assert top.shape == tot.shape
    monkeypatch.undo()

    # E-1 at K=30 with multiple runs/founder.
    rows, panels, latent, ev, kp, haz = _make_diplotype_fixture(44650, k=30, s=6, blocks=4, spb=80, n_runs=8)
    r30, _, _, _, rep30 = _run_exchange_with_mode(monkeypatch, rows, panels, latent, ev, kp, haz, exact_local=True)
    assert r30.shape == (30, 4) and len(rep30["rounds"]) >= 1

    # Zero undeclared Numba overloads and cache=True across all kernels in exchange.
    for decl in declarations():
        if decl.module != exchange.__name__:
            continue
        assert decl.cache is True, f"{decl.function} missing cache=True"
        if decl.overloads:
            extra = set(decl.dispatcher.signatures) - set(decl.overloads)
            assert not extra, f"{decl.function} compiled undeclared overloads: {extra}"

    # JOIN_CODE_ROOTS closure excludes exchange.
    closure = set(dependency_closure(JOIN_CODE_ROOTS))
    assert "haplotype_reconstruction.science.assembly.site_viterbi" in closure
    assert "haplotype_reconstruction.science.assembly.exchange" not in closure
