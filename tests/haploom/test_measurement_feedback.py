"""Selection must measure a library the same way before and during feedback."""

from dataclasses import replace

import numpy as np
import pytest

from haploom import chromosome, local, local_stage, path_data, path_refit, path_search, path_stage
from haploom import quality_stage, runs
from tests.haploom.test_measurement_axis import _study


@pytest.mark.parametrize("partial", [False, True])
def test_feedback_cannot_create_new_support_from_an_existing_witness(tmp_path, partial):
    ad = np.tile([40, 0], (3, 4, 1))
    settings, root, node = _study(tmp_path, ad)
    runs.run(settings, output=root, stop_after="quality", budget=node)
    with quality_stage.assessment(root, "chr0", budget=node) as (q, reader):
        if partial:
            # Two positive fractional measurements plus an exact copy.
            weight = replace(q.precision, source=np.array([0, 1, 0]), weight=np.array([.55, .55, 0.]),
                             component=np.zeros(3, int), supported_pairs=1)
            q = replace(q, precision=weight)
        sites, projected = local_stage._projection(q, reader, q.intervals_morgans, 0, 4, map, None)
        initial, _ = local._discover(projected, .001)
        mass = (initial.unknown_copies+.5)/(initial.copies+1.)
        selected = local._select(projected, initial, .001, mass)
        gl, bg, seen, depth, skew, swapped = path_stage._founder_view(q, reader, 2, map)

    data = path_data.prepare_data(gl, bg, seen, q.positions_bp, depth=depth, outlier=.001, sharing=q.sharing,
                                  heterozygote_skew=skew, swapped=swapped, gaps=q.intervals_morgans,
                                  precision=q.precision)
    block = local.LocalResult(0, 4, sites, initial, selected)
    morgan = np.r_[0., np.cumsum(q.intervals_morgans)]
    grid = path_search.prepare(data, [block], morgan, mass, map)
    guide = path_refit.feedback(data, [block], grid, grid.initial)
    revised, changes = chromosome._reselect(data, [block], grid, grid.initial, guide,
                                             row_room=None, scored=[block])
    new = revised[0].selected
    assert not changes
    assert np.all(new.calls < 0)
    # Reordered evaluation is immaterial to the two-witness threshold.
    np.testing.assert_allclose(new.copies, 2.2 if partial else 2., rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(new.supporters, selected.supporters, rtol=1e-8, atol=1e-9)
    np.testing.assert_array_equal(new.unknown_slots, selected.unknown_slots)
    assert len(grid.fitting_samples) == (2 if partial else 1)
