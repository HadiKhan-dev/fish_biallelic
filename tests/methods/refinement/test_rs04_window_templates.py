"""RS04: window templates (fine before coarse, focal founders in index order) and window alphabets."""

import numpy as np
import pytest

from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("rs04")


def expected_starts(units, width, stride):
    """Regular strides plus the final window when its end falls between strides (one window when it covers all)."""
    if width >= units:
        return [0]
    return sorted(set(range(0, units - width + 1, stride)) | {units - width})


@pytest.mark.parametrize("blocks", [3, 8, 9, 13, 20])
def test_fine_templates_cover_blocks_with_width_eight_and_stride_four(blocks):
    from haplotype_reconstruction.science.assembly.refinement.parameters import FINE_STRIDE, FINE_WINDOW
    from haplotype_reconstruction.science.assembly.refinement.proposals import window_templates

    templates = window_templates(blocks, None)
    assert (FINE_WINDOW, FINE_STRIDE) == (8, 4)
    assert templates == [("fine", a, min(blocks, a + 8)) for a in expected_starts(blocks, 8, 4)]
    assert templates[-1][2] == blocks  # the last block is always covered


@pytest.mark.parametrize("units", [2, 4, 5, 7])
def test_coarse_templates_follow_every_fine_template(units):
    from haplotype_reconstruction.science.assembly.refinement.parameters import COARSE_STRIDE, COARSE_WINDOW
    from haplotype_reconstruction.science.assembly.refinement.proposals import window_templates

    groups = [(2 * u, 2 * u + 2) for u in range(units)]
    templates = window_templates(2 * units, groups)
    kinds = [kind for kind, _, _ in templates]
    assert kinds == sorted(kinds, key=lambda k: k != "fine")  # every fine template before every coarse one
    coarse = [t for t in templates if t[0] == "coarse"]
    assert (COARSE_WINDOW, COARSE_STRIDE) == (4, 2)
    assert coarse == [("coarse", i, min(units, i + 4)) for i in expected_starts(units, 4, 2)]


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
