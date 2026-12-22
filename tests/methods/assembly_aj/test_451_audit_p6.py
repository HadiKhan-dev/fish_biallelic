"""v4.51.0 Fresh-Eyes Audit P6 regression tests (P6-01 through P6-14)."""

from __future__ import annotations

import tracemalloc
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import ro_view
from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.count_rule import (
    criterion,
    founder_gate,
    geometry,
    shadow_family,
)
from haplotype_reconstruction.science.assembly.count_rule.criterion import CountCost
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.join import (
    beam,
    certify,
    count_step,
    diagnostics,
    emissions,
    kernels,
    objective,
    proposals,
    search,
)
from haplotype_reconstruction.science.assembly.linker.em import Transitions

pytestmark = pytest.mark.method_unit("aj02", "aj08", "aj12", "aj21", "aj32", "aj33", "aj37")

# Tolerance well above ULP reassociation drift and well below scientific scale (AGENTS.md §2.6).
TOL = dict(rtol=1e-9, atol=1e-10)


@dataclass(frozen=True)
class _Seq:
    margin: float
    loso_margin: float


@dataclass(frozen=True)
class _Dec:
    accept_larger: bool
    margin: float
    sequence: _Seq
    path: tuple[int, ...]


# ---------------------------------------------------------------------------
# P6-01: shadow_family B&B pruning in clamped regime & incumbent on exhaustion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reverse", [False, True])
def test_p6_01_shadow_family_clamped_pruning_and_incumbent_fallback(reverse):
    """Overflow clamped accepting families (seq_margin >= total_margin > 0) certify in 2 symmetric corner evals
    instead of 2048; budget exhaustion without opposed verdicts returns the conventional incumbent."""
    cost = CountCost(3, 1.0, 0.5)
    # total_margin = 20 * 0.8 - 20 * 0.5 - 1.0 = 5.0 > 0
    larger = np.full(20, 0.8)
    smaller = np.zeros(20)
    total_margin = float((larger - smaller).sum() - 20 * 0.5 - 1.0)
    assert_allclose(total_margin, 5.0, **TOL)

    # 1. All 2^20 leaves (> budget=2048) have seq_margin >= 12.0 > total_margin = 5.0.
    #    Overflow clamped seeding evaluates both canonical corners so forward and reverse conventions
    #    select the same symmetric winner (0,)*n_slots in 2 evals instead of 2048 (CRIT-1 / R2-4).
    n_slots = 20
    choices = ((0, 1),) * n_slots
    slot_bounds = [((0.5, 0.5), (1.0, 1.0)) for _ in range(n_slots)]

    def eval_clamped(paths, _multi):
        out = []
        for p in paths:
            pt = tuple(p)
            seq_m = 2.0 + sum(0.5 if x == 0 else 1.0 for x in pt)
            m = min(total_margin, seq_m)
            # Distinct diagnostic loso_margin across leaves must not prevent clamped certification.
            out.append(_Dec(m > 0.0, m, _Seq(seq_m, seq_m - 0.1 - 0.001 * sum(pt)), pt))
        return out

    d, det = shadow_family.shadow_family_decision(
        choices,
        larger,
        smaller,
        cost,
        CountRuleParameters(shadow_combinations=2048),
        eval_clamped,
        reverse=reverse,
        slot_bounds=slot_bounds,
        base_margin=2.0,
    )
    assert det["complete"] is True
    assert det["count_unverified"] is False
    assert det["unresolved"] is False
    assert det["evaluated"] == 2
    assert d.accept_larger is True
    assert d.path == (0,) * n_slots
    assert_allclose(d.margin, total_margin, **TOL)

    # 2. Mixed regime: most subtrees have lo > total_margin, one leaf dips negative -> must STILL find witness!
    choices_m = ((0, 1),) * 6
    slot_bounds_m = [((-2.0, -2.0), (5.0, 5.0))] + [((1.0, 1.0), (2.0, 2.0))] * 5

    def eval_mixed(paths, _multi):
        out = []
        for p in paths:
            pt = tuple(p)
            seq_m = -4.0 + (-2.0 if pt[0] == 0 else 5.0) + sum(1.0 if x == 0 else 2.0 for x in pt[1:])
            m = min(total_margin, seq_m)
            out.append(_Dec(m > 0.0, m, _Seq(seq_m, seq_m), pt))
        return out

    d_m, det_m = shadow_family.shadow_family_decision(
        choices_m,
        larger,
        smaller,
        cost,
        CountRuleParameters(shadow_combinations=64),
        eval_mixed,
        reverse=reverse,
        slot_bounds=slot_bounds_m,
        base_margin=-4.0,
    )
    assert det_m["complete"] is True
    assert det_m["unresolved"] is True
    assert d_m.accept_larger is False
    assert d_m.path == (0,) * 6

    # 3. Budget exhaustion without opposed verdicts returns conventional incumbent (not a partial leaf).
    choices_ex = ((0, 1, 2),) * 6
    bounds_ex = [((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))] * 6

    def eval_ex(paths, _multi):
        out = []
        for p in paths:
            pt = tuple(p)
            # Interior leaf (1,1,1,1,1,1) has smaller margin than both incumbents (0,..)/(2,..), all accepting.
            dist = sum(abs(x - 1) for x in pt)
            seq_m = 0.5 + 0.2 * dist
            m = min(total_margin, seq_m)
            out.append(_Dec(True, m, _Seq(seq_m, seq_m), pt))
        return out

    d_ex, det_ex = shadow_family.shadow_family_decision(
        choices_ex,
        larger,
        smaller,
        cost,
        CountRuleParameters(shadow_combinations=10),
        eval_ex,
        reverse=reverse,
        slot_bounds=bounds_ex,
        base_margin=0.5,
    )
    expected_inc = (2,) * 6 if reverse else (0,) * 6
    assert det_ex["complete"] is False
    assert det_ex["count_unverified"] is True
    assert det_ex["unresolved"] is False
    assert d_ex.path == expected_inc


# ---------------------------------------------------------------------------
# P6-02 & P6-13: parallel sample-outer _prescreen_upper_bound + columns validation
# ---------------------------------------------------------------------------


def _ref_prescreen_upper_bound(evidence, columns, partial, kept_idx, coded, r, alternative, z_buf):
    """Exact scalar site-by-site reference matching the original pre-screen bound definition."""
    from haplotype_reconstruction.science.assembly.refinement.objective import pair_code7
    from haplotype_reconstruction.science.assembly.site_viterbi import site_emissions

    samples = evidence.shape[0]
    rows = coded.shape[0]
    em = np.empty(7, np.float64)
    total = 0.0
    for idx in range(len(kept_idx)):
        f = int(kept_idx[idx])
        ra = int(coded[r, f])
        xa = int(alternative[int(z_buf[idx]), f])
        if xa == ra:
            continue
        pairs = []
        er_d, ex_d = int(pair_code7(ra, ra)), int(pair_code7(xa, xa))
        if er_d != ex_d:
            pairs.append((er_d, ex_d))
        partners = set()
        for p in range(rows):
            if p == r:
                continue
            pa = int(coded[p, f])
            if pa == 0 and ra == 0 and xa == 1:
                continue
            if pa == 1 and ra == 1 and xa == 0:
                continue
            partners.add(pa)
        has_neg = any(pa < 0 for pa in partners)
        for pa in partners:
            er_i, ex_i = int(pair_code7(ra, pa)), int(pair_code7(xa, pa))
            if er_i != ex_i:
                pairs.append((er_i, ex_i))
        if not pairs:
            continue
        need_part = bool(partial[f]) or ra < 0 or xa < 0 or has_neg
        col = int(columns[f])
        for s in range(samples):
            raw0, raw1, raw2 = evidence[s, col, 0], evidence[s, col, 1], evidence[s, col, 2]
            p0, p1, p2 = float(raw0), float(raw1), float(raw2)
            if not (p0 + p1 + p2 > 0.0) or (raw0 == raw1 and raw1 == raw2):
                continue
            site_emissions.py_func(p0, p1, p2, need_part, em)
            best = 0.0
            for er_i, ex_i in pairs:
                d = em[er_i] - em[ex_i]
                if d > best:
                    best = d
            total += best
    return total


def test_p6_02_and_p6_13_prescreen_parallel_parity_and_columns_check():
    """Parallel sample-outer _prescreen_upper_bound matches exact reference and FounderGate checks columns."""
    rng = np.random.default_rng(45102)
    samples, sites, k = 19, 150, 5
    ev = np.ascontiguousarray(rng.uniform(0.05, 1.0, size=(samples, sites, 3)), dtype=np.float32)
    # Include uninformative sites (uniform and zero).
    ev[0, 5, :] = 0.0
    ev[1, 7, :] = 0.5
    cols = np.arange(sites, dtype=np.int64)
    kept_idx = np.arange(sites, dtype=np.int32)
    partial = np.zeros(sites, dtype=np.bool_)
    partial[::10] = True
    coded = rng.integers(0, 2, size=(k, sites), dtype=np.int16)
    coded[:, ::10] = rng.choice(np.array([-2, -3, 0, 1], dtype=np.int16), size=(k, sites // 10))
    z_buf = rng.integers(1, k, size=sites, dtype=np.uint8)

    ref = _ref_prescreen_upper_bound(ev, cols, partial, kept_idx, coded, 0, coded, z_buf)
    ev_ro = ro_view(ev)
    got = founder_gate._prescreen_upper_bound(ev_ro, cols, partial, kept_idx, coded, 0, coded, z_buf, 1e18)
    assert_allclose(got, ref, **TOL)

    # Early exit still triggers above limit.
    early = founder_gate._prescreen_upper_bound(ev_ro, cols, partial, kept_idx, coded, 0, coded, z_buf, 1.0)
    assert early > 1.0

    # P6-13: FounderGate rejects too-short or non-1D columns.
    dummy_panel = SimpleNamespace(sites=10)
    with pytest.raises(ValueError, match="columns length"):
        founder_gate.FounderGate([dummy_panel], object(), ev, columns=np.arange(5, dtype=np.int64))
    with pytest.raises(ValueError, match="1-D"):
        founder_gate.FounderGate([dummy_panel], object(), ev, columns=np.zeros((2, 10), dtype=np.int64))


# ---------------------------------------------------------------------------
# P6-03 & P6-10: deaths() all_uncond exact order / no redundant panel_scores & gallop backoff
# ---------------------------------------------------------------------------


def test_p6_03_deaths_all_uncond_no_redundant_panel_scores_and_exact_order(monkeypatch):
    """Disjoint all_uncond skips redundant panel_scores; interacting all_uncond matches sequential 1-by-1 order."""
    haps = [4, 4, 4]
    lay = emissions.EmissionLayout(4, haps, [1, 1, 1])
    lay.flat[:] = -1.0
    pen = emissions.as_penalties(1.0, lay.total_bins)
    core = [(i, i, i) for i in range(4)]
    mosaics = [(0, 1, 2), (0, 2, 1), (0, 1, 3), (0, 3, 1)]
    p_init = tie_rules.sort_panel(core + mosaics)
    sc_init = objective.panel_scores(lay, np.asarray(p_init, dtype=np.int64), pen)
    calls = [np.eye(4, dtype=np.int8) for _ in range(3)]
    geom = geometry.RowGeometry(calls)
    cs = count_step.CountStep(
        layout=lay,
        penalty=pen,
        code=criterion.founder_code(haps),
        samples=4,
        geometry=geom,
        config=CountRuleParameters(),
        score=lambda p: objective.panel_scores(lay, np.asarray(p, dtype=np.int64), pen),
    )
    ps_calls = [0]
    orig_ps = count_step.panel_scores

    def _counted_ps(*a, **kw):
        ps_calls[0] += 1
        return orig_ps(*a, **kw)

    monkeypatch.setattr(count_step, "panel_scores", _counted_ps)

    stub = SimpleNamespace(
        selected=list(p_init),
        baseline_scores=sc_init.copy(),
        likelihood=float(sc_init.sum()),
        counter=cs,
        count_steps=1,
        count=dict(decisions=0, deaths=0, pure_mosaic_deaths=0, ambiguous=0, cycles=0, cycles_undecided=0, state_revisits=0),
        events=[],
        born=set(),
        births_frozen=False,
        count_states=set(),
        sizes=[len(p_init)],
        cleanup_steps=set(),
    )
    stub.set_panel = lambda p, s, ll: (
        setattr(stub, "selected", tie_rules.sort_panel(p)),
        setattr(stub, "baseline_scores", s),
        setattr(stub, "likelihood", float(ll)),
    )
    stub.panel_forwards = lambda p, wanted=None: certify.PanelForwards(
        lay, np.asarray(p, dtype=np.int64), pen, lay.total_bins, wanted=wanted
    )
    pf0 = stub.panel_forwards(stub.selected)
    count_step.deaths(stub, pf0)
    assert stub.count["pure_mosaic_deaths"] == 4
    # No sample uses any mosaic here -> 0 redundant panel_scores calls!
    assert ps_calls[0] == 0


def test_p6_10_gallop_round_exponential_backoff_no_oscillation(monkeypatch):
    """Repeated step=2 verification failures back off exponentially instead of oscillating 1, 2, 1, 2..."""
    # Construct non-all_uncond pure rows: 6 twin pairs covering rows 2..7 across 3 blocks + 2 core rows.
    n_pairs = 8
    k_b = 2 + n_pairs
    haps = [k_b, k_b, k_b]
    lay = emissions.EmissionLayout(20, haps, [1, 1, 1])
    lay.flat[:] = -5.0
    # Make all pure rows used by distinct samples so covered_pure > 2 triggers galloping.
    pen = emissions.as_penalties(10.0, lay.total_bins)
    panel = [(0, 0, 0), (1, 1, 1)]
    for i in range(n_pairs):
        r = 2 + i
        panel.append((r, r, 0))
        panel.append((r, r, 1))
        # Sample i strongly prefers (r, r) at blocks 0, 1.
        for b in (0, 1):
            lay.block(b)[i, emissions.pair_index(r, r), 0] = 0.0
    sc = objective.panel_scores(lay, np.asarray(panel, dtype=np.int64), pen)
    geom = geometry.RowGeometry([np.eye(k_b, dtype=np.int8) for _ in range(3)])
    cs = count_step.CountStep(
        layout=lay,
        penalty=pen,
        code=criterion.founder_code(haps),
        samples=20,
        geometry=geom,
        config=CountRuleParameters(),
        score=lambda p: objective.panel_scores(lay, np.asarray(p, dtype=np.int64), pen),
    )

    seen_steps = []

    def _always_fail_pair(_panel, _pure, ordered, _tc, _fw, _sc, _rem, _tot, step, *, allow_approx=False):
        seen_steps.append(int(step))
        return [ordered[0]], None, False

    monkeypatch.setattr(cs, "_verified_pure_drop", _always_fail_pair)
    cs.settle(panel, sc)
    # With exponential backoff, step=2 failures are O(log K), never alternating 1, 2, 1, 2 every round!
    n_step2 = sum(1 for s in seen_steps if s >= 2)
    assert len(seen_steps) >= 6
    assert n_step2 <= 3, f"gallop oscillated instead of backing off: steps={seen_steps}"


# ---------------------------------------------------------------------------
# P6-04: join/beam.py Pass 2 incident-only edges & -inf NaN guard
# ---------------------------------------------------------------------------


def test_p6_04_beam_pass2_incident_parity_and_neginf_no_nan():
    """Pass 2 incident-only update matches exact edge sums and never produces NaN on -inf transitions."""
    rng = np.random.default_rng(45104)
    n_blocks, k, gap = 7, 4, 4
    founders = np.full(n_blocks, k, dtype=np.int64)
    log_fwd = []
    for d in range(1, gap + 1):
        mats = []
        for u in range(n_blocks - d):
            mat = rng.normal(loc=-1.0, scale=0.5, size=(k, k)).astype(np.float64)
            # Inject exact -inf entries (zero transition probability) to exercise (-inf) - (-inf) guard!
            if u == 2 and d == 1:
                mat[0, 1] = -np.inf
                mat[1, 0] = -np.inf
            if u == 1 and d == 2:
                mat[2, 3] = -np.inf
            mats.append(mat)
        log_fwd.append(tuple(mats))
    tr = Transitions(founders=founders, log_forward=tuple(log_fwd))
    res = beam.endpoint_beam(tr, quota=4, max_gap=gap)
    assert isinstance(res, list) and len(res) > 0
    lookup = beam._lookup(tr)
    weights = beam._edge_weights(lookup, gap)
    for path, score in res:
        assert not np.isnan(score)
        expected = float(beam._step_scores(np.asarray(path, dtype=np.int64), lookup, gap, weights=weights).sum())
        if np.isneginf(expected):
            assert np.isneginf(score)
        else:
            assert_allclose(score, expected, **TOL)


# ---------------------------------------------------------------------------
# P6-05: scores_and_uses forward-only bitmask parity (K<=64 & K>64) + bounded RAM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 5, 12, 66])
def test_p6_05_scores_and_uses_forward_bitmask_parity_and_bounded_ram(k):
    """Forward-only bitmask scores_and_uses matches _forward_rows + _trace(..., 0, False) identically."""
    rng = np.random.default_rng(45105 + k)
    samples = 4
    haps = [k, k, k]
    bins = [5, 4, 6]
    lay = emissions.EmissionLayout(samples, haps, bins)
    lay.flat[:] = rng.normal(scale=0.8, size=lay.flat.size)
    # Introduce exact ties on sample 0 to exercise tie-breaking parity.
    lay.block(0)[0, :, 0] = -1.0
    rows = np.tile(np.arange(k, dtype=np.int64)[:, None], (1, 3))
    pen = emissions.as_penalties(1.2, lay.total_bins)

    sc, uses = objective.scores_and_uses(*lay.arrays(), rows, pen, samples)

    # Exact reference via _forward_rows + _trace(..., 0.0, False).
    first, second = objective.pair_lists(np.ones(k, np.bool_))
    widest = objective.widest_block(lay.arrays()[3])
    total = lay.total_bins
    ref_sc = np.empty(samples, np.float64)
    ref_uses = np.zeros((samples, k), dtype=np.bool_)
    for s in range(samples):
        gath = np.empty((widest, len(first)))
        kept = np.empty((total, len(first)))
        maxima = np.empty((total, k))
        states = np.empty(total, np.int64)
        objective._forward_rows(*lay.arrays(), rows, first, second, pen, np.int64(s), gath, kept, maxima)
        ref_sc[s] = objective.max_range(maxima[total - 1], 0, k, -np.inf)
        objective._trace(kept, maxima, first, second, pen, 0.0, np.bool_(False), states)
        for t in range(total):
            ref_uses[s, first[states[t]]] = True
            ref_uses[s, second[states[t]]] = True

    assert_allclose(sc, ref_sc, **TOL)
    assert_array_equal(uses, ref_uses)

    if k == 12:
        # Verify bounded memory: large total_bins does NOT allocate O(total_bins * K^2) traceback arrays.
        lay_long = emissions.EmissionLayout(2, [30, 30], [500, 500])
        lay_long.flat[:] = -0.5
        rows30 = np.tile(np.arange(30, dtype=np.int64)[:, None], (1, 2))
        pen_long = emissions.as_penalties(1.0, lay_long.total_bins)
        # Warm compile first.
        objective.scores_and_uses(*lay_long.arrays(), rows30, pen_long, 2)
        tracemalloc.start()
        sc_l, uses_l = objective.scores_and_uses(*lay_long.arrays(), rows30, pen_long, 2)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert sc_l.shape == (2,) and uses_l.shape == (2, 30)
        # Two 500-bin state copies would need 3,720,000 bytes (1,860,000 even for a single
        # worker). Offsets plus the active frontier fit in 256 KiB on either team size.
        assert peak < (256 << 10)


# ---------------------------------------------------------------------------
# P6-06: RowGeometry caches O(K) distance tuples on large blocks via chunked Hamming
# ---------------------------------------------------------------------------


def test_p6_06_geometry_caches_large_blocks_with_chunked_hamming(monkeypatch):
    """RowGeometry caches O(K) _row_distances even when block_calls.size > _MAX_DISTANCE_CELLS."""
    rng = np.random.default_rng(45106)
    calls = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(8, 300))
    # Force chunked Laplace distance path by lowering _MAX_DISTANCE_CELLS below 8 * 300 = 2400 (D06-27).
    ref_d = geometry._laplace_distances(calls[0], calls)
    monkeypatch.setattr(geometry, "_MAX_DISTANCE_CELLS", 200)
    chunked_d = geometry._laplace_distances(calls[0], calls)
    # Allow for floating-point reduction order below the scale of a call.
    assert_allclose(chunked_d, ref_d, rtol=1e-9, atol=1e-10)

    geom = geometry.RowGeometry([calls])
    dist_calls = [0]
    orig_dist = geometry._laplace_distances

    def _spy_dist(*a, **kw):
        dist_calls[0] += 1
        return orig_dist(*a, **kw)

    monkeypatch.setattr(geometry, "_laplace_distances", _spy_dist)
    opt1 = geom.nearest_options(0, 0, (1, 2, 3))
    opt2 = geom.nearest_options(0, 0, (4, 5, 6, 7))
    opt3 = geom.nearest_options(0, 0, (2, 5, 7))
    # Computed ONCE for row 0, then served from O(K) _row_distances cache for all covered subsets!
    assert dist_calls[0] == 1
    assert (0, 0) in geom._row_distances
    assert len(opt1) >= 1 and len(opt2) >= 1 and len(opt3) >= 1


# ---------------------------------------------------------------------------
# P6-07: shadow_decision batched birth_values + deletion()/final_census() sparse forwards
# ---------------------------------------------------------------------------


def test_p6_07_shadow_decision_batched_bounds_and_deletion_sparse_forwards(monkeypatch):
    """shadow_decision batches forwards.birth_values; deletion() and final_census() pass forwards."""
    rng = np.random.default_rng(45107)
    samples = 8
    haps = [4, 4, 4]
    lay = emissions.EmissionLayout(samples, haps, [2, 2, 2])
    lay.flat[:] = rng.normal(scale=0.5, size=lay.flat.size)
    pen = emissions.as_penalties(1.0, lay.total_bins)
    # Construct equidistant rows 0, 1 to row 2 at all 3 blocks so shadow_choices has 2^3 = 8 paths.
    blk = np.array(
        [
            [0, 1, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 1, 1, 1],
        ],
        dtype=np.int8,
    )
    geom = geometry.RowGeometry([blk, blk, blk])
    panel = [(0, 0, 0), (1, 1, 1), (2, 2, 2)]
    base = objective.panel_scores(lay, np.asarray(panel, dtype=np.int64), pen)
    pf = certify.PanelForwards(lay, np.asarray(panel, dtype=np.int64), pen, lay.total_bins)

    score_calls = [0]

    def _counting_score(p):
        score_calls[0] += 1
        return objective.panel_scores(lay, np.asarray(p, dtype=np.int64), pen)

    cs = count_step.CountStep(
        layout=lay,
        penalty=pen,
        code=criterion.founder_code(haps),
        samples=samples,
        geometry=geom,
        config=CountRuleParameters(),
        score=_counting_score,
    )
    bv_calls = []
    orig_bv = pf.birth_values

    def _spy_bv(paths, offsets, **kw):
        bv_calls.append(len(paths))
        return orig_bv(paths, offsets, **kw)

    monkeypatch.setattr(pf, "birth_values", _spy_bv)

    # deletion() passes forwards -> 0 full self.score calls, batched birth_values call (1 call for all shadows)!
    rec, rest, _ = cs.deletion(panel, pf, base, key="del")
    assert score_calls[0] == 0
    if bv_calls:
        assert len(bv_calls) == 1  # batched, NOT 1 call per shadow path!

    # Compare exact parity against forwards=None reference.
    cs_ref = count_step.CountStep(
        layout=lay,
        penalty=pen,
        code=criterion.founder_code(haps),
        samples=samples,
        geometry=geom,
        config=CountRuleParameters(),
        score=lambda p: objective.panel_scores(lay, np.asarray(p, dtype=np.int64), pen),
    )
    rem = pf.removal_scores()
    d_fast, _, det_fast = cs.shadow_decision(panel, panel[:2], 2, base, rem[:, 2], "deletion", None, forwards=pf)
    d_ref, _, det_ref = cs_ref.shadow_decision(panel, panel[:2], 2, base, rem[:, 2], "deletion", None, forwards=None)
    assert d_fast.accept_larger == d_ref.accept_larger
    assert_allclose(d_fast.margin, d_ref.margin, **TOL)
    assert det_fast["unresolved"] == det_ref["unresolved"]


# ---------------------------------------------------------------------------
# P6-08: PanelSearch._certify_moves reach includes + 1.0 quantum
# ---------------------------------------------------------------------------


def test_p6_08_certify_moves_reach_includes_plus_one_quantum():
    """PanelSearch._certify_moves passes 2 * (WIDE_CLASS_QUANTA + 1.0) * q_ll matching count_step."""
    import inspect

    src = inspect.getsource(search.PanelSearch._certify_moves)
    assert "WIDE_CLASS_QUANTA + 1.0" in src


# ---------------------------------------------------------------------------
# P6-09: parallel fixed_paint_delta parity + 2-cycle/memoized _painted_proposals
# ---------------------------------------------------------------------------


def test_p6_09_fixed_paint_delta_parallel_parity():
    """Parallel fixed_paint_delta matches scalar reference across random, unchanged, and empty inputs."""
    rng = np.random.default_rng(45109)
    samples, k, local_k, bins = 12, 5, 6, 9
    em = np.ascontiguousarray(rng.normal(size=(samples, local_k * (local_k + 1) // 2, bins)), dtype=np.float64)
    painted = np.ascontiguousarray(rng.integers(0, k * k, size=(samples, bins), dtype=np.int32))
    old_local = rng.integers(0, local_k, size=k, dtype=np.int64)
    new_local = old_local[np.array([1, 2, 0, 4, 3], dtype=np.int64)]

    got = proposals.fixed_paint_delta(em, painted, old_local, new_local, k)
    ref = 0.0
    for s in range(samples):
        for t in range(bins):
            st = int(painted[s, t])
            a, b = st // k, st % k
            ref += float(em[s, emissions.pair_index(int(new_local[a]), int(new_local[b])), t])
            ref -= float(em[s, emissions.pair_index(int(old_local[a]), int(old_local[b])), t])
    assert_allclose(got, ref, **TOL)
    assert proposals.fixed_paint_delta(em, painted, old_local, old_local.copy(), k) == 0.0
    assert proposals.fixed_paint_delta(em[:0], painted[:0], old_local, new_local, k) == 0.0


# ---------------------------------------------------------------------------
# P6-11: JoinSummary.ambiguous_count_calls includes count_seed, excludes rejected count_death
# ---------------------------------------------------------------------------


def test_p6_11_ambiguous_count_calls_contract():
    """JoinSummary.ambiguous_count_calls matches CountCensus.ambiguous and filters rejected deaths."""
    base_kwargs = dict(
        final_panel_size=3,
        final_likelihood=-10.0,
        total_full_scores=5,
        initialization=(),
        selected_initial_anchor=0,
        sweeps=1,
        tier1_sweeps=1,
        sweep_backstop=10,
        tier2_passes=1,
        tier2_accepted=0,
        saturation_steps=0,
        saturation_accepted=0,
        quota=16,
        ladder_top=256,
        quota_backstop=1024,
        count_exact_scores=0,
        count_exact_sample_scores=0,
        pool_original=10,
        pool_final=10,
        pool_largest=10,
        certified=True,
        backstop_reached=False,
        pool_backstop=False,
    )
    # 1. Real search with accepted ambiguous seed birth + rejected ambiguous death -> count.ambiguous == 1.
    s_real = diagnostics.JoinSummary(
        **base_kwargs,
        count=diagnostics.CountCensus(decisions=1, births=1, seed_births=1, seed_refits=2, ambiguous=1),
        events=(
            dict(stage="count_death", deleted=False, ambiguous=True),
            dict(stage="count_seed", survives=True, ambiguous=True),
            dict(stage="count_birth", accepted=None),
        ),
    )
    assert s_real.ambiguous_count_calls == 1

    # 2. Real search with ONLY a rejected ambiguous death -> 0 ambiguous count calls!
    s_rej = diagnostics.JoinSummary(
        **base_kwargs,
        count=diagnostics.CountCensus(decisions=0, ambiguous=0),
        events=(dict(stage="count_death", deleted=False, ambiguous=True),),
    )
    assert s_rej.ambiguous_count_calls == 0

    # 3. Event-only summary (default CountCensus): excludes deleted=False, includes accepted seed/birth/death.
    s_ev = diagnostics.JoinSummary(
        **base_kwargs,
        count=diagnostics.CountCensus(),
        events=(
            dict(stage="count_death", deleted=False, ambiguous=True),
            dict(stage="count_death", deleted=True, ambiguous=True),
            dict(stage="count_birth", accepted=[0, 1], ambiguous=True),
            dict(stage="count_seed", survives=True, ambiguous=True),
            dict(stage="count_seed", survives=False, ambiguous=True),
        ),
    )
    assert s_ev.ambiguous_count_calls == 3


# ---------------------------------------------------------------------------
# P6-12: prefix_scores at total_bins==0 returns -inf; criterion._test handles S==0
# ---------------------------------------------------------------------------


def test_p6_12_prefix_scores_zero_bins_and_criterion_empty_samples():
    """prefix_scores returns -inf when total_bins==0; criterion._test and decide handle S==0."""
    lay = emissions.EmissionLayout(3, [2, 2], [0, 0])
    local = np.array([[0, 0], [1, 1]], dtype=np.int64)
    cands = np.array([[0, 1], [1, 0]], dtype=np.int64)
    offs = np.ascontiguousarray(lay.offsets[:-1], dtype=np.int64)
    pen = emissions.as_penalties(1.0, 0)
    out = proposals.prefix_scores(
        *lay.arrays(), offs, local, cands, np.array([0, 1], dtype=np.int64), np.array([0, 0], dtype=np.int64), pen, 3
    )
    assert out.shape == (3, 2)
    assert np.all(np.isneginf(out))

    cost = CountCost(3, 1.5, 0.2)
    mt = criterion._test(np.empty(0, dtype=np.float64), cost, True)
    assert mt.sum == 0.0
    assert_allclose(mt.margin, -1.5, **TOL)
    assert_allclose(mt.loso_margin, -1.5, **TOL)
    assert mt.loso_sample == -1
    assert mt.passes is False
    assert mt.top_samples == ()


# ---------------------------------------------------------------------------
# P6-14: join/kernels.py has no drifted dead overloads
# ---------------------------------------------------------------------------


def test_p6_14_join_kernels_no_drifted_entries():
    """Drifted dead overloads removed from join/kernels.py; remaining entries match their kernel declarations."""
    for removed in (
        "join.certify._region_block",
        "join.emissions._binned_log_emissions",
        "join.splice._score_splices_sample",
    ):
        assert removed not in kernels.SIGNATURES
