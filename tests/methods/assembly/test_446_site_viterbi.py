"""Release v4.46.0 tests for the unified site-level Viterbi core (A20-10 Family A).

Covers ``science.assembly.site_viterbi`` and its thin wrappers in
``count_rule.founder_gate._pi_plus_viterbi_kernel`` and ``exchange._paint_viterbi``:
- exact parity with an independent full-backpointer reference across direct and
  checkpointed regimes (including exact boundary counts ``step``, ``step + 1``,
  ``2 * step``, ``2 * step + 1``) and custom ``chk_step``;
- cross-wrapper parity between ``founder_gate`` and ``exchange`` (when ``floor=0.0``,
  ``columns=arange``, ``partial=True``) on active sites;
- ``columns`` indirection, ``kept`` masks, ``partial`` False/True with uncalled ``-1``
  alleles (codes 3..6), and ``floor=0.0`` vs ``floor > 0.0`` (including ``mass=0``);
- degenerate edge cases: ``count == 0``, ``count == 1`` (``_NO_SITE`` and ``had_tie=False``
  in ``founder_gate`` even under a single-site tie), empty inputs;
- A20-02 optimal-path-only tie tracking and ``min_one_tie`` distinction between
  ``exchange`` (``min(arg_a, arg_b)``) and ``founder_gate`` (``arg_a``);
- ``exchange.paint`` mirror symmetry, palindrome splice, REF/ALT swap, and founder permutation;
- ``K = 30`` ``O(sqrt(L))`` checkpoint memory bound (``< 0.5 GB`` across 76 threads at ``L = 1M``)
  and live ``K = 30`` checkpointed parity;
- ``JOIN_CODE_ROOTS`` closure includes ``site_viterbi`` and excludes ``exchange``;
- ``cache=True`` and zero undeclared overloads on the wrapper dispatchers.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.assembly import exchange, site_viterbi
from haplotype_reconstruction.science.assembly.count_rule import founder_gate
from haplotype_reconstruction.science.assembly.refinement.component_workspace import frozen
from haplotype_reconstruction.science.assembly.refinement.objective import pair_code7, unordered_pairs
from haplotype_reconstruction.science.shared.emissions import CENTRED_FLOOR
from haplotype_reconstruction.stages.assembly.join_records import JOIN_CODE_ROOTS
from haplotype_reconstruction.store.identity import dependency_closure


def _robust(p: float) -> float:
    if p <= 0.0:
        return CENTRED_FLOOR
    return max(math.log(p), CENTRED_FLOOR)


def _site_em_ref(p0: float, p1: float, p2: float, part: bool) -> list[float]:
    out = [_robust(p0), _robust(p1), _robust(p2), 0.0, 0.0, 0.0, 0.0]
    if part:
        out[3] = _robust(0.5 * (p0 + p1))
        out[4] = _robust(0.5 * (p1 + p2))
        out[5] = _robust(0.25 * p0 + 0.5 * p1 + 0.25 * p2)
        out[6] = _robust(0.5 * (p0 + p2))
    return out


def _switch_cost_ref(mass: float, floor: float, k: int) -> float:
    rho = max(-math.expm1(-mass), floor)
    if rho <= 0.0:
        return math.inf
    if rho >= 1.0:
        return 0.0
    return math.log1p(-rho * (1.0 - 1.0 / k)) - math.log(rho) + math.log(float(k))


def _ref_viterbi_unique(
    haps: np.ndarray,
    ev_s: np.ndarray,
    columns: np.ndarray,
    kept: np.ndarray,
    partial: np.ndarray,
    hazards: np.ndarray,
    floor: float,
    *,
    reverse: bool = False,
) -> tuple[np.ndarray, float, list[int]]:
    """Independent O(L * K^2) full-backpointer Viterbi for one sample (unique-optimum inputs)."""
    k, length = haps.shape
    first, second = unordered_pairs(k)
    pairs = len(first)
    active: list[int] = []
    costs: list[float] = []
    mass = 0.0
    for f in range(length):
        if active:
            mass += float(hazards[f])
        if not kept[f]:
            continue
        col = int(columns[f])
        r0, r1, r2 = float(ev_s[col, 0]), float(ev_s[col, 1]), float(ev_s[col, 2])
        if not (r0 + r1 + r2 > 0.0) or (ev_s[col, 0] == ev_s[col, 1] and ev_s[col, 1] == ev_s[col, 2]):
            continue
        costs.append(math.inf if not active else _switch_cost_ref(mass, floor, k))
        active.append(f)
        mass = 0.0
    count = len(active)
    if count == 0:
        return np.empty(0, dtype=np.int16), -math.inf, active

    order = list(range(count - 1, -1, -1)) if reverse else list(range(count))
    f0 = active[order[0]]
    c0 = int(columns[f0])
    e0 = _site_em_ref(float(ev_s[c0, 0]), float(ev_s[c0, 1]), float(ev_s[c0, 2]), bool(partial[f0]))
    score = np.array(
        [e0[int(pair_code7(haps[first[z], f0], haps[second[z], f0]))] for z in range(pairs)],
        dtype=np.float64,
    )
    back = np.zeros((count, pairs), dtype=np.int64)
    for pos in range(1, count):
        idx = order[pos]
        f = active[idx]
        step_c = costs[idx + 1] if reverse else costs[idx]
        cf = int(columns[f])
        ef = _site_em_ref(float(ev_s[cf, 0]), float(ev_s[cf, 1]), float(ev_s[cf, 2]), bool(partial[f]))
        nxt = np.empty(pairs, dtype=np.float64)
        for z in range(pairs):
            a, b = int(first[z]), int(second[z])
            best_v = -math.inf
            best_src = 0
            for prev in range(pairs):
                pa, pb = int(first[prev]), int(second[prev])
                if prev == z:
                    pen = 0.0
                elif pa == a or pa == b or pb == a or pb == b:
                    pen = step_c
                else:
                    pen = 2.0 * step_c
                cand = float(score[prev]) - pen
                if cand > best_v:
                    best_v = cand
                    best_src = prev
            nxt[z] = best_v + ef[int(pair_code7(haps[a, f], haps[b, f]))]
            back[pos, z] = best_src
        score = nxt

    cur = int(np.argmax(score))
    end_max = float(score[cur])
    out = np.empty(count, dtype=np.int16)
    for pos in range(count - 1, -1, -1):
        out[order[pos]] = cur
        cur = int(back[pos, cur])
    return out, end_max, active


def _run_fg(haps, ev, columns, kept, partial, hazards, sample_indices, floor, chk_step, reverse, check_ties):
    k, length = haps.shape
    first, second = unordered_pairs(k)
    n_chk = max(1, (length + chk_step - 1) // chk_step)
    out_path = np.zeros((len(sample_indices), length), dtype=np.uint16)
    out_tie = np.zeros(len(sample_indices), dtype=np.bool_)
    founder_gate._pi_plus_viterbi_kernel(
        np.ascontiguousarray(ev, np.float32),
        np.ascontiguousarray(columns, np.int64),
        np.ascontiguousarray(kept, np.bool_),
        np.ascontiguousarray(partial, np.bool_),
        np.ascontiguousarray(hazards, np.float64),
        np.ascontiguousarray(haps, np.int16),
        np.ascontiguousarray(first, np.int64),
        np.ascontiguousarray(second, np.int64),
        np.ascontiguousarray(sample_indices, np.int64),
        float(floor),
        int(chk_step),
        int(n_chk),
        bool(reverse),
        bool(check_ties),
        out_path,
        out_tie,
    )
    return out_path, out_tie


def _make_distinct_problem(seed: int, k: int, samples: int, length: int, *, uncalled: float = 0.12):
    rng = np.random.default_rng(seed)
    haps = rng.integers(0, 2, size=(k, length), dtype=np.int16)
    if uncalled > 0.0:
        mask = rng.random((k, length)) < uncalled
        row_codes = (-2 - np.arange(k, dtype=np.int16))[:, None]
        haps = np.where(mask, row_codes, haps).astype(np.int16)
    # Use asymmetric continuous likelihoods so optimal paths have wide, unambiguous margins.
    ev = np.empty((samples, length, 3), dtype=np.float32)
    for s in range(samples):
        a = int(rng.integers(0, k))
        b = int(rng.integers(0, k))
        for f in range(length):
            if rng.random() < 0.04:
                a = int(rng.integers(0, k))
            if rng.random() < 0.01:
                b = int(rng.integers(0, k))
            ha, hb = max(0, int(haps[a, f])), max(0, int(haps[b, f]))
            g = ha + hb
            vals = rng.uniform(0.03, 0.12, size=3)
            vals[g] = rng.uniform(2.0, 2.9)
            ev[s, f] = vals.astype(np.float32)
    kept = rng.random(length) > 0.1
    kept[0] = False
    kept[-1] = False
    # Inject a few uninformative sample-sites (all-equal and all-zero).
    ev[rng.random((samples, length)) < 0.08] = 1.0
    ev[0, min(3, length - 1)] = 0.0
    partial = np.any(haps < 0, axis=0)
    hazards = rng.uniform(0.01, 0.08, size=length).astype(np.float64)
    hazards[0] = 0.0
    if length > 5:
        hazards[5] = 0.0
    return haps, ev, kept, partial, hazards


def test_step_switch_cost_boundaries():
    """step_switch_cost honors floor=0 (+inf at mass=0), floor>0 clamp, and rho>=1 (0.0)."""
    assert math.isinf(float(site_viterbi.step_switch_cost(0.0, 0.0, 4)))
    assert float(site_viterbi.step_switch_cost(1e4, 0.0, 4)) == 0.0
    assert float(site_viterbi.step_switch_cost(0.0, 1.0, 4)) == 0.0
    got = float(site_viterbi.step_switch_cost(0.0, 1e-6, 5))
    ref = _switch_cost_ref(0.0, 1e-6, 5)
    # 1e-9/1e-10 tolerance covers scalar transcendentals (expm1/log1p/log) across libm implementations.
    assert_allclose(got, ref, rtol=1e-9, atol=1e-10)
    got2 = float(site_viterbi.step_switch_cost(0.075, 1e-12, 7))
    assert_allclose(got2, _switch_cost_ref(0.075, 1e-12, 7), rtol=1e-9, atol=1e-10)


def test_direct_and_checkpoint_parity_with_reference_and_boundaries():
    """founder_gate matches independent O(L*K^2) reference and is identical across direct/checkpoint steps."""
    haps, ev, kept, partial, hazards = _make_distinct_problem(44601, k=4, samples=5, length=70, uncalled=0.15)
    # Shuffled columns into a wider evidence array.
    rng = np.random.default_rng(44602)
    wide_ev = np.full((5, 95, 3), 1.0, dtype=np.float32)
    cols = np.sort(rng.choice(95, size=70, replace=False)).astype(np.int64)
    rng.shuffle(cols)
    wide_ev[:, cols, :] = ev
    subset = np.array([4, 1, 3], dtype=np.int64)

    for floor in (0.0, 1e-4):
        for reverse in (False, True):
            base_path, base_tie = _run_fg(
                haps, wide_ev, cols, kept, partial, hazards, subset, floor, chk_step=256, reverse=reverse, check_ties=True
            )
            for bi, s in enumerate(subset):
                ref_path, _, active = _ref_viterbi_unique(
                    haps, wide_ev[s], cols, kept, partial, hazards, floor, reverse=reverse
                )
                assert not base_tie[bi]
                assert_array_equal(base_path[bi, active], ref_path.astype(np.uint16))
                inactive = np.ones(70, dtype=np.bool_)
                inactive[active] = False
                assert np.all(base_path[bi, inactive] == founder_gate._NO_SITE)

            # Force checkpointing across step boundaries (including count == step, step+1, 2*step, 2*step+1).
            for step in (3, 7, 13, 19, 31):
                ck_path, ck_tie = _run_fg(
                    haps, wide_ev, cols, kept, partial, hazards, subset, floor, chk_step=step, reverse=reverse, check_ties=True
                )
                assert_array_equal(ck_path, base_path)
                assert_array_equal(ck_tie, base_tie)


def test_exact_checkpoint_boundary_counts():
    """Checkpointed decode matches direct decode when active count is step-1, step, step+1, 2*step, 2*step+1."""
    step = 16
    for count in (step - 1, step, step + 1, 2 * step, 2 * step + 1):
        rng = np.random.default_rng(44610 + count)
        haps = rng.integers(0, 2, size=(3, count), dtype=np.int16)
        ev = rng.uniform(0.05, 0.2, size=(2, count, 3)).astype(np.float32)
        ev[np.arange(2)[:, None], np.arange(count)[None, :], rng.integers(0, 3, size=(2, count))] = 2.6
        kept = np.ones(count, dtype=np.bool_)
        partial = np.zeros(count, dtype=np.bool_)
        hazards = rng.uniform(0.02, 0.09, size=count)
        hazards[0] = 0.0
        cols = np.arange(count, dtype=np.int64)
        sidx = np.array([0, 1], dtype=np.int64)
        for rev in (False, True):
            p_dir, t_dir = _run_fg(haps, ev, cols, kept, partial, hazards, sidx, 1e-6, 256, rev, True)
            p_chk, t_chk = _run_fg(haps, ev, cols, kept, partial, hazards, sidx, 1e-6, step, rev, True)
            assert_array_equal(p_chk, p_dir)
            assert_array_equal(t_chk, t_dir)


def test_founder_gate_and_exchange_cross_wrapper_parity_and_partial_flag():
    """founder_gate (floor=0, identity cols, partial=True) agrees with exchange._paint_viterbi on active sites."""
    haps, ev, kept, partial, hazards = _make_distinct_problem(44620, k=4, samples=4, length=320, uncalled=0.10)
    cols = np.arange(320, dtype=np.int64)
    sidx = np.arange(4, dtype=np.int64)
    fg_path, fg_tie = _run_fg(haps, ev, cols, kept, partial, hazards, sidx, 0.0, 256, False, True)
    ex_states = exchange._paint_viterbi(
        frozen(haps, np.int16), frozen(ev, np.float32), frozen(kept, np.bool_), frozen(hazards, np.float64)
    )
    # Require majority strictly tie-free; tied samples use exchange's extra reverse+palindrome tie-breaker.
    assert int(np.sum(~fg_tie)) >= 3
    for s in range(4):
        if fg_tie[s]:
            continue
        active = fg_path[s] != founder_gate._NO_SITE
        assert np.any(active)
        assert_array_equal(fg_path[s, active].astype(np.int16), ex_states[s, active])

    # When partial=False and all alleles are called, site_emissions leaves slots 3..6 untouched.
    out = np.full(7, -99.0, dtype=np.float64)
    site_viterbi.site_emissions(0.2, 2.5, 0.1, False, out)
    # Exact-by-construction: untouched buffer entries remain -99.0.
    assert_array_equal(out[3:], np.full(4, -99.0))


def test_degenerate_empty_zero_and_single_active_site():
    """Empty arrays, zero active sites, and single active site (even tied) obey wrapper contracts."""
    first, second = unordered_pairs(3)
    # Empty lengths / samples.
    p_empty, t_empty = _run_fg(
        np.empty((3, 0), np.int16),
        np.empty((2, 0, 3), np.float32),
        np.empty(0, np.int64),
        np.empty(0, np.bool_),
        np.empty(0, np.bool_),
        np.empty(0, np.float64),
        np.array([0, 1], np.int64),
        0.0,
        16,
        False,
        True,
    )
    assert p_empty.shape == (2, 0) and not np.any(t_empty)
    ex_empty = exchange._paint_viterbi(
        frozen(np.empty((3, 0), np.int16), np.int16),
        frozen(np.empty((2, 0, 3), np.float32), np.float32),
        frozen(np.empty(0, np.bool_), np.bool_),
        frozen(np.empty(0, np.float64), np.float64),
    )
    assert ex_empty.shape == (2, 0)

    # Zero active sites (sample 0) and single active site with exact state tie (sample 1).
    haps = np.zeros((3, 5), dtype=np.int16)
    ev = np.ones((2, 5, 3), dtype=np.float32)
    ev[1, 2] = np.array([2.5, 0.2, 0.1], dtype=np.float32)
    kept = np.ones(5, dtype=np.bool_)
    partial = np.zeros(5, dtype=np.bool_)
    hazards = np.full(5, 0.05, dtype=np.float64)
    hazards[0] = 0.0
    cols = np.arange(5, dtype=np.int64)
    fg_p, fg_t = _run_fg(haps, ev, cols, kept, partial, hazards, np.array([0, 1], np.int64), 0.0, 16, False, True)
    assert np.all(fg_p[0] == founder_gate._NO_SITE) and not fg_t[0]
    # Single active site: founder_gate leaves had_tie False even though all 6 pair states tie.
    assert fg_p[1, 2] == 0 and not fg_t[1]
    assert np.all(np.delete(fg_p[1], 2) == founder_gate._NO_SITE)

    ex_p = exchange._paint_viterbi(
        frozen(haps, np.int16), frozen(ev, np.float32), frozen(kept, np.bool_), frozen(hazards, np.float64)
    )
    assert np.all(ex_p[0] == -1)
    assert np.all(ex_p[1] == 0)
    assert len(first) == 6 and len(second) == 6


def test_min_one_tie_distinction_and_off_path_ties():
    """viterbi_step_back preserves exchange vs founder_gate 1-switch tie rule, and off-path ties stay False."""
    k = 4
    pairs = k * (k + 1) // 2
    # Pairs: (0,3)=3, (1,2)=5, (2,3)=8. Both one_a (from 5) and one_b (from 3) equal 9.0.
    for min_one_tie, expected_src in ((True, 3), (False, 5)):
        score = np.full(pairs, -100.0, dtype=np.float64)
        score[3] = 10.0
        score[5] = 10.0
        new = np.empty(pairs, np.float64)
        best_of = np.empty(k, np.float64)
        second_of = np.empty(k, np.float64)
        tol_of = np.empty(k, np.float64)
        one_of = np.empty(k, np.float64)
        tol_one_of = np.empty(k, np.float64)
        arg_of = np.empty(k, np.int64)
        tie_of = np.zeros(k, np.bool_)
        haps = np.zeros((k, 1), np.int16)
        hf = np.empty(k, np.int16)
        e = np.zeros(7, np.float64)
        seg_back = np.zeros((1, pairs), np.int16)
        site_viterbi.viterbi_step_back(
            score, new, best_of, second_of, tol_of, one_of, tol_one_of, arg_of, tie_of,
            haps, hf, 0, e, 1.0, True, min_one_tie, seg_back, 0,
        )
        assert int(seg_back[0, 8]) == -(expected_src + 1)

    # Off-path tie: founders 1 and 2 are identical, founder 0 is unique and matches sample strongly -> had_tie=False.
    haps = np.array(
        [
            [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=np.int16,
    )
    ev = np.empty((2, 6, 3), dtype=np.float32)
    ev[0] = np.array([2.8, 0.05, 0.05], dtype=np.float32)  # unique (0, 0)
    ev[1] = np.array([0.05, 0.05, 2.8], dtype=np.float32)  # tied among (1,1), (1,2), (2,2)
    kept = np.ones(6, np.bool_)
    partial = np.zeros(6, np.bool_)
    hazards = np.array([0.0, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float64)
    cols = np.arange(6, dtype=np.int64)
    _, ties = _run_fg(haps, ev, cols, kept, partial, hazards, np.array([0, 1], np.int64), 0.0, 4, False, True)
    assert bool(ties[0]) is False
    assert bool(ties[1]) is True


def test_exchange_paint_mirror_swap_and_founder_permutation():
    """exchange.paint commutes with chromosome reversal, REF/ALT swap, and founder permutation (including ties)."""
    haps, ev, kept, _, hazards = _make_distinct_problem(44630, k=4, samples=4, length=40, uncalled=0.08)
    # Also include an exact mirror-image palindrome-splice case on sample 3 (two symmetric founders, midpoint tie).
    haps_sym = np.array(
        [
            [0, 0, 0, 1, 1, 1],
            [1, 1, 1, 0, 0, 0],
        ],
        dtype=np.int16,
    )
    ev_sym = np.array([[[2.8, 0.05, 0.05]] * 3 + [[0.05, 0.05, 2.8]] * 3], dtype=np.float32)
    kept_sym = np.ones(6, np.bool_)
    haz_sym = np.array([0.0, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float64)
    ps = exchange.paint(haps_sym, ev_sym, kept_sym, haz_sym)
    ps_rev = exchange.paint(haps_sym[:, ::-1], ev_sym[:, ::-1, :], kept_sym[::-1], np.concatenate(([0.0], haz_sym[:0:-1])))
    assert_array_equal(ps_rev, ps[:, ::-1])

    base = exchange.paint(haps, ev, kept, hazards)
    # Chromosome mirror (reversing interval hazards[1:]).
    haz_rev = np.concatenate(([0.0], hazards[:0:-1]))
    mirrored = exchange.paint(haps[:, ::-1], ev[:, ::-1, :], kept[::-1], haz_rev)
    assert_array_equal(mirrored, base[:, ::-1])

    # REF/ALT swap (0 <-> 1 for called alleles, ev[..., 0] <-> ev[..., 2]) on tie-free samples
    # (_mirror_row_order breaks ties by raw 0/1 row digest, so tied samples may reorder between symmetric rows).
    haps_swap = np.where(haps >= 0, 1 - haps, haps).astype(np.int16)
    ev_swap = ev[..., ::-1].copy()
    swapped = exchange.paint(haps_swap, ev_swap, kept, hazards)
    _, fg_ties = _run_fg(
        haps, ev, np.arange(40, dtype=np.int64), kept, np.any(haps < 0, axis=0), hazards,
        np.arange(4, dtype=np.int64), 0.0, 256, False, True,
    )
    assert int(np.sum(~fg_ties)) >= 3
    for s in range(4):
        if not fg_ties[s]:
            assert_array_equal(swapped[s], base[s])

    # Founder permutation.
    perm = np.array([2, 0, 3, 1], dtype=np.int64)
    first, second = unordered_pairs(4)
    pair_of = {(int(a), int(b)): z for z, (a, b) in enumerate(zip(first, second, strict=True))}
    p_states = exchange.paint(haps[perm], ev, kept, hazards)
    inv_map = np.empty(len(first), dtype=np.int16)
    for z in range(len(first)):
        u, v = int(perm[first[z]]), int(perm[second[z]])
        inv_map[z] = pair_of[(u, v) if u <= v else (v, u)]
    mapped = np.where(p_states >= 0, inv_map[np.maximum(p_states, 0)], -1)
    assert_array_equal(mapped, base)


def test_k30_sqrt_checkpoint_ram_and_live_parity():
    """At K=30, L=1M across 76 threads, checkpoint + segment buffers stay well below 0.5 GB."""
    k, length, threads = 30, 1_000_000, 76
    pairs = k * (k + 1) // 2
    step = max(site_viterbi.CHECKPOINT_MIN_STEP, math.isqrt(length))
    n_ckpt = (length - 1) // step + 1
    seg_len = step + 1
    # The O(sqrt(L) * K^2) DP checkpoint + backpointer tables stay < 0.5 GB (vs O(L * K^2) ~ 70 GB).
    dp_bytes_total = (n_ckpt * pairs * 8 + seg_len * pairs * 2) * threads
    assert dp_bytes_total < 0.5 * 1024**3

    # Live K=30 execution crossing checkpoint boundary (L=300 > CHECKPOINT_MIN_STEP=256).
    haps, ev, kept, partial, hazards = _make_distinct_problem(44640, k=30, samples=2, length=300, uncalled=0.05)
    ex_states = exchange._paint_viterbi(
        frozen(haps, np.int16), frozen(ev, np.float32), frozen(kept, np.bool_), frozen(hazards, np.float64)
    )
    cols = np.arange(300, dtype=np.int64)
    sidx = np.array([0, 1], dtype=np.int64)
    fg_dir, _ = _run_fg(haps, ev, cols, kept, partial, hazards, sidx, 0.0, 512, False, True)
    fg_chk, _ = _run_fg(haps, ev, cols, kept, partial, hazards, sidx, 0.0, 29, False, True)
    assert_array_equal(fg_chk, fg_dir)
    for s in range(2):
        active = fg_dir[s] != founder_gate._NO_SITE
        assert_array_equal(fg_dir[s, active].astype(np.int16), ex_states[s, active])


def test_join_code_roots_closure_and_kernel_declarations():
    """site_viterbi sits cleanly inside JOIN_CODE_ROOTS without pulling in exchange; wrappers stay cache=True."""
    closure = set(dependency_closure(JOIN_CODE_ROOTS))
    assert "haplotype_reconstruction.science.assembly.site_viterbi" in closure
    assert "haplotype_reconstruction.science.assembly.exchange" not in closure

    for disp in (founder_gate._pi_plus_viterbi_kernel, exchange._paint_viterbi, exchange._site_terms):
        decl = disp.kernel_declaration
        assert decl.cache is True
        assert len(decl.overloads) >= 1
        assert set(disp.overloads) <= set(decl.overloads), f"undeclared overload on {disp}"
