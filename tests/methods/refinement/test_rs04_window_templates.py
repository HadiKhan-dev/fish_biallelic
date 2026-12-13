"""RS04: window templates (fine before coarse, focal founders in index order) and window alphabets."""

import numpy as np
import pytest

from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("rs04")


def expected_starts(units, width, stride):
    """Chromosome-mirror-symmetric palindromic window starts covering [0, units) with max step <= stride."""
    if width >= units:
        return [0]
    last = units - width
    steps = (last + stride - 1) // stride
    if steps % 2 == 0 and last % 2 == 1:
        steps += 1
    q, r = divmod(last, steps)
    half_r = r // 2
    center_extra = r % 2
    mid = steps // 2
    starts = [0]
    pos = 0
    for i in range(steps):
        if i < half_r or i >= steps - half_r or (center_extra and i == mid):
            pos += q + 1
        else:
            pos += q
        starts.append(pos)
    assert [last - a for a in reversed(starts)] == starts
    return starts


@pytest.mark.parametrize("blocks", [3, 8, 12, 13, 20])
def test_fine_templates_cover_blocks_with_morgan_clamped_width_and_stride(blocks):
    from haplotype_reconstruction.science.assembly.refinement.parameters import (
        FINE_WINDOW_MAX,
        FINE_WINDOW_MIN,
        FINE_WINDOW_MORGANS,
    )
    from haplotype_reconstruction.science.assembly.refinement.proposals import RefinementWindows, window_templates

    assert (FINE_WINDOW_MORGANS, FINE_WINDOW_MIN, FINE_WINDOW_MAX) == (0.015, 4, 12)
    # Without a map, fine windows fall back to the upper clamp (12, stride 6).
    templates = window_templates(blocks, None)
    assert templates == [("fine", a, min(blocks, a + 12)) for a in expected_starts(blocks, 12, 6)]
    assert templates[-1][2] == blocks  # the last block is always covered
    # With Morgan-derived widths (e.g. 0.25 cM blocks -> fine width 6, stride 3).
    rw = RefinementWindows(6, 3, 4, 2, 48, 12, 6)
    morgan_templates = window_templates(blocks, None, windows=rw)
    assert morgan_templates == [("fine", a, min(blocks, a + 6)) for a in expected_starts(blocks, 6, 3)]
    assert morgan_templates[-1][2] == blocks


@pytest.mark.parametrize("units", [2, 4, 6, 7, 10])
def test_coarse_templates_follow_every_fine_template(units):
    from haplotype_reconstruction.science.assembly.refinement.parameters import (
        COARSE_WINDOW_MAX,
        COARSE_WINDOW_MIN,
        COARSE_WINDOW_MORGANS,
    )
    from haplotype_reconstruction.science.assembly.refinement.proposals import RefinementWindows, window_templates

    assert (COARSE_WINDOW_MORGANS, COARSE_WINDOW_MIN, COARSE_WINDOW_MAX) == (0.08, 2, 6)
    groups = [(2 * u, 2 * u + 2) for u in range(units)]
    templates = window_templates(2 * units, groups)
    kinds = [kind for kind, _, _ in templates]
    assert kinds == sorted(kinds, key=lambda k: k != "fine")  # every fine template before every coarse one
    coarse = [t for t in templates if t[0] == "coarse"]
    assert coarse == [("coarse", i, min(units, i + 6)) for i in expected_starts(units, 6, 3)]
    rw = RefinementWindows(6, 3, 4, 2, 48, 12, 6)
    morgan_coarse = [t for t in window_templates(2 * units, groups, windows=rw) if t[0] == "coarse"]
    assert morgan_coarse == [("coarse", i, min(units, i + 4)) for i in expected_starts(units, 4, 2)]


def test_proposals_list_focal_founders_in_index_order_with_block_row_alphabets():
    """A fine template solves every founder in index order; its alphabet on each block is the block's prepared rows."""
    from haplotype_reconstruction.science.assembly.refinement.proposals import WindowSolver

    syn = B.make_component(91, founders=3, blocks=4, sites=4, samples=5, extra_rows=2)
    ws = B.workspace(syn)
    solver = WindowSolver(ws.emissions, None, ws.penalty, 1 << 25)
    assert solver.sizes == [5, 5, 5, 5]  # three founders' rows plus two extra prepared rows per block
    rows = np.asarray(syn.component.rows, np.int64)
    m = B.messages(ws, rows)
    out = solver.fine(rows, m["fwd"], m["bwd"], 0, 4)
    assert [k for _, _, _, k, _, _ in out] == [0, 1, 2]
    for _, a, c, k, offered, _ in out:
        assert (a, c) == (0, 4)
        if offered is not None:
            assert np.all((0 <= offered) & (offered < 5))


def test_coarse_alphabets_are_the_distinct_founder_and_context_paths_in_content_order():
    from haplotype_reconstruction.science.assembly.refinement.proposals import WindowSolver

    syn = B.make_component(92, founders=3, blocks=4, sites=4, samples=4, extra_rows=1)
    ws = B.workspace(syn)
    groups = [(0, 2), (2, 4)]
    paths = [np.array([[3, 3], [0, 0]], np.int64), np.array([[1, 2]], np.int64)]
    solver = WindowSolver(ws.emissions, (groups, paths), ws.penalty, 1 << 25)
    X = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 1, 2]], np.int64)
    _, _, _, alphabets, a, c = solver._coarse_problem(X, 0, 2)
    expected0 = sorted({(0, 0), (1, 1), (2, 2), (3, 3)})  # founders' span rows and context paths, deduplicated
    expected1 = sorted({(0, 0), (1, 1), (1, 2)})
    assert [tuple(map(int, r)) for r in alphabets[0]] == expected0
    assert [tuple(map(int, r)) for r in alphabets[1]] == expected1
    assert (a, c) == (0, 4)
