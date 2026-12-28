"""The same zero-distance seam applies to the full grid and each local leader."""
from types import SimpleNamespace

import numpy as np
import pytest

from haploom import chromosome, local, path_data, path_search, path_sum


def _example(arms):
    # Contradictory emissions on opposite sides of the seam can both be
    # explained by changing ancestry if a spurious transition is allowed.
    gl = np.zeros((1, 6, 3))
    gl[0, 1] = np.log([1., .01, .0001])
    gl[0, 4] = gl[0, 1, ::-1]
    seen = np.ones((1, 6), bool)
    data = path_data.prepare_data(gl, np.broadcast_to([.25, .5, .25], gl.shape),
                                  seen, 1+np.arange(6), depth=seen*1, outlier=0.)
    blocks = []
    for indices in arms:
        at = np.array(indices)
        p = np.repeat([[0.], [1.]], len(at), axis=1)
        row = SimpleNamespace(calls=p.astype(np.int8), alt_probability=p, row_orientation=np.ones_like(p),
                              orientation_groups=p.astype(int), failure_probability=np.zeros(len(at)),
                              has_depth=np.ones(1, bool))
        blocks.append(local.LocalResult(at[0], at[-1]+1, at, None, row))
    return data, blocks


@pytest.mark.parametrize("arms", [([0, 1, 2], [3, 4, 5]), ([0, 1], [4, 5])])
def test_plateau_across_local_blocks_has_no_fictitious_redraw(arms):
    data, blocks = _example(arms)
    m = np.array([0., .0008, .0008, .0008, .0008, .0014])
    grid = path_search.prepare(data, blocks, m, 0., map)
    np.testing.assert_array_equal(grid.spans, [[0, 2], [2, 4]])
    # The terminal groups have common map positions. Tolerance allows
    # reduction drift while remaining far below one useful transition.
    np.testing.assert_allclose(grid.reset, -np.expm1(-2.*np.array([.0008, 0., .0006])),
                               rtol=1e-9, atol=1e-10)
    paths = np.tile([0, 1], (len(grid.starts), 1))
    score = path_sum.score(*grid.args(paths, np.full(2, .5)))
    # At every genotype the product is .0001. Each marker is normalized
    # by the same cohort likelihood and the two outside sites are neutral.
    norm = .25 + .5*.01 + .25*.0001
    np.testing.assert_allclose(score, np.log(.0001/norm**2), rtol=1e-9, atol=1e-10)
    pilot, outside = chromosome._exterior(data, blocks, [1], m, 0., map)
    np.testing.assert_array_equal(pilot, grid.spans)
    single = path_search.prepare(data, blocks[1:], m, 0., map)
    assert len(single.starts) == outside.shape[1] - pilot[1, 0] == 2


def test_small_positive_seam_keeps_the_moving_grid_and_its_reservation():
    data, blocks = _example(([0, 1, 2], [3, 4, 5]))
    panels = SimpleNamespace(blocks=blocks)
    gaps = np.array([.0008, 0., 0., 0., .0006])
    flat = chromosome.workspace(panels, 1, 6, gaps, row_room=3)[0]
    for moving in (.0001, 1.e-12):
        gaps[2] = moving
        grid = path_search.prepare(data, blocks, np.r_[0., gaps.cumsum()], 0., map)
        np.testing.assert_array_equal(grid.spans, [[0, 1], [1, 2]])
        # A genuinely positive seam retains the original center law.
        np.testing.assert_allclose(grid.reset, -np.expm1(-2.*(.0007+moving)), rtol=1e-9, atol=1e-10)
        assert chromosome.workspace(panels, 1, 6, gaps, row_room=3)[0] < flat


def test_equal_coordinate_run_is_never_binned_site_by_site():
    data, blocks = _example(([0, 1, 2], [3, 4, 5]))
    grid = path_search.prepare(data, blocks, np.zeros(6), 0., map)
    np.testing.assert_array_equal(grid.starts, [0, 3])

