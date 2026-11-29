"""RS03: exact move gains of content moves and suffix exchanges, from the panel's messages."""

import numpy as np
import pytest

from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("rs03")

# Gains are differences of two max-path sums of ~20 site terms per sample: 1e-9 nats is far above rounding and far
# below the acceptance threshold (2^-9 nats).
ATOL = 1e-9


@pytest.mark.parametrize("founders", [2, 3, 9])
def test_exchange_gains_equal_the_all_state_enumeration(founders):
    """Sample s's exchange value is max_q f[q] + g[perm(q)], perm the transposition of founders a and b."""
    from haplotype_reconstruction.science.assembly.refinement.gains import exchange_gains, exchange_pairs
    from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs

    states = founders * (founders + 1) // 2
    first, second = unordered_pairs(founders)
    index = {(int(a), int(b)): q for q, (a, b) in enumerate(zip(first, second))}
    rng = np.random.default_rng(founders)
    f = rng.normal(size=(5, states))
    g = rng.normal(size=(5, states))
    pa, pb = exchange_pairs(founders)
    expected = []
    for a, b in zip(pa.tolist(), pb.tolist()):
        swap = {a: b, b: a}
        perm = [index[tuple(sorted((swap.get(x, x), swap.get(y, y))))] for x, y in zip(first.tolist(), second.tolist())]
        expected.append(np.sum(np.max(f + g[:, perm], axis=1) - np.max(f + g, axis=1)))
    assert [(int(a), int(b)) for a, b in zip(pa, pb)] == [(a, b) for a in range(founders) for b in range(a + 1, founders)]
    # Five per-sample differences: 1e-12 nats is far above rounding.
    np.testing.assert_allclose(exchange_gains(f, g, False), expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("junction", [1, 3])
def test_exchange_gain_is_the_score_change_of_the_exchanged_panel(junction):
    from haplotype_reconstruction.science.assembly.refinement.gains import exchange_gains, exchange_pairs

    syn = B.make_component(71, founders=3, blocks=5, sites=4, samples=6, missing=0.2)
    ws = B.workspace(syn)
    rows = np.random.default_rng(71).integers(0, 3, size=(3, 5))
    m = B.messages(ws, rows)
    gains = exchange_gains(m["fwd"][junction], m["bwd"][junction], False)
    base = B.raw_scores(ws, rows).sum()
    pa, pb = exchange_pairs(3)
    for p, (a, b) in enumerate(zip(pa.tolist(), pb.tolist())):
        swapped = rows.copy()
        swapped[[a, b], junction:] = rows[[b, a], junction:]
        assert gains[p] == pytest.approx(B.raw_scores(ws, swapped).sum() - base, abs=ATOL)


def _content_inputs(ws, rows, moves):
    """candidate_gains inputs for moves [(founder, p1, p2, new rows on [p1, p2))] from the panel's messages."""
    m = B.messages(ws, rows)
    focal = np.array([k for k, _, _, _ in moves], np.int64)
    first_block = np.array([p1 for _, p1, _, _ in moves], np.int64)
    end_block = np.array([p2 for _, _, p2, _ in moves], np.int64)
    cand = np.concatenate([np.asarray(r, np.int64) for *_, r in moves])
    row_offsets = np.concatenate([[0], np.cumsum([len(r) for *_, r in moves])]).astype(np.int64)
    f_start = np.stack([m["fwd"][p1] for p1 in first_block])
    g_start = np.stack([m["bwd"][p1] for p1 in first_block])
    g_end = np.stack([m["bwd"][p2] for p2 in end_block])
    scale_sum = np.stack([m["bscale"][p1:p2].sum(axis=0) for p1, p2 in zip(first_block, end_block)])
    return m, focal, first_block, end_block, cand, row_offsets, f_start, g_start, g_end, scale_sum


MOVES = [(0, 0, 2, [1, 2]), (1, 2, 3, [0]), (2, 1, 5, [0, 0, 1, 1]), (1, 4, 5, [2])]


def test_content_move_gains_are_the_per_sample_score_changes():
    from haplotype_reconstruction.science.assembly.refinement.gains import candidate_gains

    syn = B.make_component(72, founders=3, blocks=5, sites=4, samples=6, missing=0.2, uncalled=0.1)
    ws = B.workspace(syn)
    rows = np.asarray(syn.component.rows, np.int64)
    m, focal, p1, p2, cand, offs, fs, gs, ge, ss = _content_inputs(ws, rows, MOVES)
    gains = candidate_gains(m["haps"], ws.leaves, m["win"], ws.offsets, fs, gs, focal, p1, p2, cand, offs, ge, ss)
    base = B.raw_scores(ws, rows)
    for i, (k, a, c, new) in enumerate(MOVES):
        moved = rows.copy()
        moved[k, a:c] = new
        np.testing.assert_allclose(gains[i], B.raw_scores(ws, moved) - base, rtol=0, atol=ATOL, err_msg=str(MOVES[i]))


def test_lexicographic_gains_agree_bitwise_with_plain_gains():
    """The coarse-move guard recomputes gains with the lexicographic messages and asserts bitwise agreement (RS10)."""
    from haplotype_reconstruction.science.assembly.refinement.gains import candidate_gains, candidate_gains_lex

    syn = B.make_component(73, founders=3, blocks=5, sites=4, samples=6, missing=0.2)
    ws = B.workspace(syn)
    rows = np.asarray(syn.component.rows, np.int64)
    m, focal, p1, p2, cand, offs, fs, gs, ge, ss = _content_inputs(ws, rows, MOVES)
    lex = B.messages(ws, rows, lex=True)
    fcs = np.stack([lex["fcnt"][a] for a in p1])
    gcs = np.stack([lex["bcnt"][a] for a in p1])
    gce = np.stack([lex["bcnt"][c] for c in p2])
    plain = candidate_gains(m["haps"], ws.leaves, m["win"], ws.offsets, fs, gs, focal, p1, p2, cand, offs, ge, ss)
    gains, switch_change = candidate_gains_lex(
        m["haps"], ws.leaves, m["win"], ws.offsets, fs, fcs, gs, gcs, focal, p1, p2, cand, offs, ge, gce, ss
    )
    np.testing.assert_array_equal(gains, plain)  # documented bitwise agreement
    assert np.all(np.isfinite(switch_change))
