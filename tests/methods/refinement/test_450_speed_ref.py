"""Release 4.50 speed items X3-01 and 13-03: each changed kernel against the reference kept beside it.

- X3-01: window.held / window.held_site against the per-site accessors (locate, site_logs, site_cost), and the
  site recursions of objective and count on held stretches against their ``*_reference`` kernels, in both
  orientations, on resident and streaming windows, with partial sites, at K = 3, 5 and 30.
- 13-03: count._pair_replicates_upper (edge-chunked table) against count._pair_replicates_upper_reference.

The gains kernels of X3-01 (_dense_blocks_focal, _dense_blocks_lex_focal) are compared with a direct reference on
resident and streaming windows by test_w3d1_refinement_perf.test_b055_*.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.assembly.refinement import count, objective, window
from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs
from tests.methods.refinement import _builders as B

# The changed kernels add the same terms in the same order as their references, so the values are expected to be
# equal; the tolerance only keeps the tests independent of last-bit differences (AGENTS.md 2.6) and is far below any
# score difference that decides anything (log-likelihood units).
RTOL = 1e-9
ATOL = 1e-10


def _close(got, ref):
    assert_allclose(got, ref, rtol=RTOL, atol=ATOL)


# ------------------------------------------------------------------ X3-01


def _streaming_window(ws, founders, cap_sites, reverse):
    """A streaming (non-resident) window tuple of ``cap_sites`` sites holding nothing yet."""
    cap = int(cap_sites)
    logs = np.zeros((ws.samples, cap, 3), np.float64)
    plogs = np.zeros((ws.samples, max(1, cap), 4), np.float64)
    pmap = np.full(cap, -1, np.int64)
    costs = np.full((ws.samples, cap), np.inf, np.float32)
    meta = np.array([0, 0, 0, 0, int(founders), -1, int(ws.offsets[-1]), 0], np.int64)
    return (ws.evidence, ws.kept, ws.partial, ws.hazards, logs, plogs, pmap, costs, meta, bool(reverse))


def _component(seed, founders, *, blocks=5, sites=7, samples=9):
    syn = B.make_component(
        seed,
        founders=founders,
        blocks=blocks,
        sites=sites,
        samples=samples,
        switch_rate=0.1,
        missing=0.1,
        uncalled=0.1,
        extra_rows=1,
    )
    ws = B.workspace(syn)
    eng = B.engine(ws)
    rows = syn.component.rows.astype(np.int64).copy()
    return ws, eng, rows


def _held_windows(ws, eng, founders, reverse):
    """(name, window) pairs that hold the whole component in the given orientation."""
    orient = eng._reversed if reverse else eng.forward
    sites = int(ws.offsets[-1])
    stream = _streaming_window(ws, founders, sites, reverse)
    window.cover(stream, 0, sites, 0, ws.samples, False)
    return orient, (("resident", eng.window(orient, founders, B.team(1))), ("streaming", stream))


def _accessor_site(win, s, j):
    """One site through the per-site accessors: (informative, centred logs, cost)."""
    e = np.zeros(7)
    ec = np.zeros(7)
    f, k, r = window.locate(win, s, j)
    if not window.site_logs(win, s, f, k, r, e):
        return False, ec, 0.0
    objective.centred(e, ec)
    return True, ec, float(window.site_cost(win, s, f, k, r))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("founders", [3, 5])
def test_held_columns_are_the_accessors_sites(founders, reverse):
    """held() gives the buffer column of every site of a held stretch, and held_site() the accessors' values."""
    ws, eng, _ = _component(450100 + founders, founders)
    sites = int(ws.offsets[-1])
    _, windows = _held_windows(ws, eng, founders, reverse)
    partial_seen = 0
    informative_seen = 0
    for _name, win in windows:
        for s in (0, ws.samples // 2, ws.samples - 1):
            for j0, j1 in ((0, sites), (int(ws.offsets[1]), int(ws.offsets[3])), (sites - 1, sites)):
                k, step, r = window.held(win, s, j0, j1)
                assert step == (-1 if reverse else 1)
                for j in range(j0, j1):
                    col = k + (j - j0) * step
                    ec = np.zeros(7)
                    ok = bool(window.held_site(win, r, col, ec))
                    ok_ref, ec_ref, cost_ref = _accessor_site(win, s, j)
                    assert ok == ok_ref
                    if not ok:
                        continue
                    informative_seen += 1
                    width = 7 if win[6][col] >= 0 else 3
                    partial_seen += width == 7
                    _close(ec[:width], ec_ref[:width])
                    # The stored switch cost read back through either route: equal by construction.
                    assert float(win[7][r, col]) == cost_ref
            # An empty stretch and a sample outside the window are not held.
            assert window.held(win, s, 2, 2)[1] == 0
        assert window.held(win, ws.samples, 0, sites)[1] == 0
    assert informative_seen > 0 and partial_seen > 0, "the fixture must have informative and partial sites"


def test_held_refuses_what_a_streaming_window_does_not_hold():
    """A stretch outside the held sites, or held with the other orientation's costs, takes the accessor route."""
    founders = 4
    ws, _eng, _ = _component(450110, founders, blocks=6, sites=6)
    sites = int(ws.offsets[-1])
    lo, hi = int(ws.offsets[1]), int(ws.offsets[3])
    for reverse in (False, True):
        win = _streaming_window(ws, founders, hi - lo, reverse)
        assert window.held(win, 0, lo, hi)[1] == 0  # nothing read yet
        window.cover(win, lo, hi, 0, ws.samples, False)
        assert window.held(win, 0, lo, hi)[1] == (-1 if reverse else 1)
        assert window.held(win, 0, lo + 1, hi - 1)[1] != 0
        assert window.held(win, 0, lo - 1, hi)[1] == 0
        assert window.held(win, 0, lo, hi + 1)[1] == 0
        assert window.held(win, 0, 0, sites)[1] == 0
        # The same buffer read in the other orientation carries the wrong costs.
        other = win[:9] + (not reverse,)
        assert window.held(other, 0, sites - hi, sites - lo)[1] == 0


def _spans(ws):
    sites = int(ws.offsets[-1])
    mid = int(ws.offsets[len(ws.offsets) // 2])
    return ((0, sites), (0, mid), (mid, sites), (mid, mid + 1), (mid, mid))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("founders", [3, 5, 30])
def test_site_recursions_equal_their_references_on_held_stretches(founders, reverse):
    """forward/backward_sites(_lex), forward_sites_direct and _score_switches_sample: direct route = reference."""
    small = founders == 30
    ws, eng, rows = _component(
        # 30 founders need blocks long enough for 30 distinct local rows (the builder redraws until they are:
        # 5 sites give 32 possible rows and the draw never succeeds; 12 give 4,096).
        450200 + founders, founders, blocks=3 if small else 5, sites=12 if small else 7, samples=5 if small else 9
    )
    orient, windows = _held_windows(ws, eng, founders, reverse)
    sites = int(ws.offsets[-1])
    haps = np.ascontiguousarray(orient.haps(rows), np.int16)
    first, second = unordered_pairs(founders)
    states = len(first)
    dos = objective.pair_dosages(haps, first, second, 0, sites)
    rng = np.random.default_rng(450300 + founders)
    for _name, win in windows:
        for s in range(ws.samples):
            for j0, j1 in _spans(ws):
                start = rng.normal(size=states)
                got, ref = start.copy(), start.copy()
                objective.forward_sites(got, dos, 0, win, s, j0, j1, np.zeros(founders), np.zeros(7))
                objective.forward_sites_reference(ref, dos, 0, win, s, j0, j1, np.zeros(founders), np.zeros(7))
                _close(got, ref)
                direct, direct_ref = start.copy(), start.copy()
                objective.forward_sites_direct(direct, haps, 0, win, s, j0, j1, np.zeros(founders), np.zeros(7))
                objective.forward_sites_direct_reference(
                    direct_ref, haps, 0, win, s, j0, j1, np.zeros(founders), np.zeros(7)
                )
                _close(direct, direct_ref)
                _close(direct, ref)
                got, ref = start.copy(), start.copy()
                objective.backward_sites(got, dos, 0, win, s, j0, j1, np.zeros(founders), np.zeros(7))
                objective.backward_sites_reference(ref, dos, 0, win, s, j0, j1, np.zeros(founders), np.zeros(7))
                _close(got, ref)
                for forward in (True, False):
                    lex = objective.forward_sites_lex if forward else objective.backward_sites_lex
                    lex_ref = (
                        objective.forward_sites_lex_reference if forward else objective.backward_sites_lex_reference
                    )
                    got, ref = start.copy(), start.copy()
                    cnt, cnt_ref = np.zeros(states), np.zeros(states)
                    lex(got, cnt, dos, 0, win, s, j0, j1, np.zeros(founders), np.zeros(founders), np.zeros(7))
                    lex_ref(ref, cnt_ref, dos, 0, win, s, j0, j1, np.zeros(founders), np.zeros(founders), np.zeros(7))
                    _close(got, ref)
                    assert_array_equal(cnt, cnt_ref)  # switch counts: integer-valued
                got_rows, ref_rows = np.zeros((1, states)), np.zeros((1, states))
                got_cnt, ref_cnt = np.zeros((1, states), np.int64), np.zeros((1, states), np.int64)
                strip = np.ascontiguousarray(dos[j0:j1])  # the strip's own table: row j - j0
                objective._score_switches_sample(got_rows, got_cnt, s, s, strip, j0, j1, win, founders)
                objective._score_switches_sample_reference(ref_rows, ref_cnt, s, s, strip, j0, j1, win, founders)
                _close(got_rows, ref_rows)
                assert_array_equal(got_cnt, ref_cnt)


@pytest.mark.parametrize("reverse", [False, True])
def test_mapped_block_recursion_equals_its_reference(reverse):
    """count._forward_sites_mapped (one founder row left out of a block's shared dosage table): direct route =
    reference = the plain recursion on the smaller panel's own table."""
    founders = 4
    ws, eng, _ = _component(450400, founders)
    orient, windows = _held_windows(ws, eng, founders, reverse)
    full_first, full_second = unordered_pairs(founders + 1)
    full_states = len(full_first)
    pair_of = {(int(a), int(b)): q for q, (a, b) in enumerate(zip(full_first, full_second, strict=True))}
    first, second = unordered_pairs(founders)
    states = len(first)
    for b in (0, ws.blocks - 1):
        lo, hi = int(orient.offsets[b]), int(orient.offsets[b + 1])
        leaf = np.ascontiguousarray(orient.leaves[b][: founders + 1], np.int16)
        flat = np.empty((hi - lo) * full_states, np.int8)
        for j in range(hi - lo):
            for q in range(full_states):
                flat[j * full_states + q] = objective.pair_code7(leaf[full_first[q], j], leaf[full_second[q], j])
        for omit in range(founders + 1):
            kept = [r for r in range(founders + 1) if r != omit]
            col_map = np.empty(states, np.int64)
            for z in range(states):
                x, y = kept[int(first[z])], kept[int(second[z])]
                col_map[z] = pair_of[(x, y)] if (x, y) in pair_of else pair_of[(y, x)]
            sub = np.ascontiguousarray(leaf[kept])
            sub_dos = objective.pair_dosages(sub, first, second, 0, hi - lo)
            for _name, win in windows:
                for s in range(ws.samples):
                    got, ref, plain = np.zeros(states), np.zeros(states), np.zeros(states)
                    count._forward_sites_mapped(
                        got, flat, 0, full_states, col_map, win, s, lo, hi, np.zeros(founders), np.zeros(7)
                    )
                    count._forward_sites_mapped_reference(
                        ref, flat, 0, full_states, col_map, win, s, lo, hi, np.zeros(founders), np.zeros(7)
                    )
                    objective.forward_sites_reference(
                        plain, sub_dos, lo, win, s, lo, hi, np.zeros(founders), np.zeros(7)
                    )
                    _close(got, ref)
                    _close(got, plain)


# ------------------------------------------------------------------ 13-03


@pytest.mark.parametrize(
    "samples, ra, rb, target, replicates",
    [
        (7, 3, 4, 2, 5),  # one chunk, one group
        (11, 2, 3, 9, 33),  # target above the edge count; a second group of one replicate
        (320, 30, 31, 29, 70),  # K = 30: 930 edges in ten chunks, three replicate groups
        (40000, 2, 2, 3, 3),  # chunks of one edge
        (5, 1, 1, 0, 4),  # no edge kept
    ],
)
def test_pair_replicates_upper_equals_its_reference(samples, ra, rb, target, replicates):
    rng = np.random.default_rng(450500 + samples + ra)
    weights = rng.multinomial(samples, np.full(samples, 1.0 / samples), size=replicates).astype(np.float64)
    assert (weights == 0.0).any()
    m_a, m_b = rng.normal(size=samples), rng.normal(size=samples)
    f1_a, fh_a = -np.abs(rng.normal(size=(ra, samples))), -np.abs(rng.normal(size=(ra, samples))) * 2.0
    b1_b, bh_b = -np.abs(rng.normal(size=(rb, samples))), -np.abs(rng.normal(size=(rb, samples))) * 2.0
    cs = np.abs(rng.normal(size=samples)) * 1.5
    tau = np.abs(rng.normal(size=samples)) * 0.2
    args = (weights, m_a, m_b, f1_a, fh_a, b1_b, bh_b, cs, tau, target)
    got = count._pair_replicates_upper(*args)
    ref = count._pair_replicates_upper_reference(*args)
    assert got.shape == ref.shape == (replicates,)
    _close(got, ref)
    # An independent NumPy evaluation of the bound (another summation order: tolerance only).
    wv = np.maximum(0.5 * (f1_a[:, None, :] + b1_b[None, :, :]) + cs, 0.0) - tau
    hv = np.maximum(fh_a[:, None, :] + bh_b[None, :, :] + 2.0 * cs, 0.0) - 2.0 * tau
    excess = np.maximum(np.maximum(wv, hv), 0.0).reshape(ra * rb, samples)
    edge = np.sort(weights @ excess.T, axis=1)[:, ::-1][:, : min(target, ra * rb)]
    plain = weights @ (m_a + m_b - 2.0 * cs + 2.0 * tau) + np.where(edge > 0.0, edge, 0.0).sum(axis=1)
    assert_allclose(got, plain, rtol=1e-9, atol=1e-9 * samples)
