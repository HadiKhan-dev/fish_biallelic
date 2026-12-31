"""The same zero-distance seam applies to the full grid and each local leader."""
from scipy.special import logit
from tests.haploom.bit_fixtures import ProbabilityRows
from types import SimpleNamespace

import numpy as np
import pytest

from haploom import chromosome, local, path_data, path_identity, path_search, path_sum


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
        row = ProbabilityRows(calls=p.astype(np.int8), alt_probability=p, row_orientation=np.ones_like(p),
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


@pytest.mark.parametrize("center,bridge,stalled,broken", [
    ("distinct", "ends", True, True),
    ("distinct", "full", False, False),
    ("distinct", "heterozygote", False, True),
    ("shared", "ends", False, False),
    ("shared", "heterozygote", False, True),
    ("shared", "missing", True, True),
    ("shared", "reset", True, True),
    ("trailing", "full", False, False),
    ("leading", "full", False, False),
    ("flat", "full", True, False),
])
def test_witnessed_single_row_span_preserves_map_and_ambiguity(center, bridge, stalled, broken):
    # One library can link the ends across any number of shared blocks.
    # A distinct center has its own local carriers. Without observations
    # connecting them to the ends, its orientation remains unresolved.
    blocks = np.arange(13)
    region = np.full(13, -1)
    if center != "flat":
        ends = {"trailing": [0, 6], "leading": [6, 12]}.get(center, [0, 12])
        region[ends] = [0, 2]
    if center == "distinct":
        region[6:8] = 1
    seen = np.ones((55, 13), bool)
    seen[:-1] = (region < 0) | (np.repeat(np.arange(3), 18)[:, None] == region)
    if bridge == "ends" and center == "distinct":
        seen[-1, 6:8] = False
    if bridge == "missing":
        seen[-1, -1] = False
    dosage = np.r_[np.tile(np.repeat([0, 1, 2], 6), 3), int(bridge == "heterozygote")]
    depth = 12 * seen
    alt = depth * dosage[:, None] * (region >= 0) // 2
    p = np.array([.005, .5, .995])
    gl = alt[..., None] * np.log(p) + (depth-alt)[..., None] * np.log1p(-p)
    data = path_data.prepare_data(gl, np.broadcast_to([.25, .5, .25], gl.shape),
                                  seen, 1+100*blocks, depth=depth, outlier=.002)
    panels = []
    for i, group in enumerate(region):
        q = np.array([[.001], [.999]]) if group >= 0 else np.array([[.001]])
        row = chromosome._Selected((q > .5).astype(np.int8), logit(q), logit(np.ones_like(q)),
                                   np.arange(len(q))[:, None], np.zeros(1))
        panels.append(local.LocalResult(i, i+1, blocks[i:i+1], None, row))
    morgans = np.zeros(13)
    if bridge == "reset":
        morgans[8:] = 20.  # Saturate the map transition inside the shared tract.
    grid = path_search.prepare(data, panels, morgans, .01, map)
    panel, events, rivals = path_search.reconstruct(grid, panels, data, morgans)
    # A proposal stop cannot turn zero distance into independent draws.
    # Allow summation-order noise well below a meaningful likelihood gap.
    expected = path_sum.score(*grid.args(panel.paths, panel.frequency))
    np.testing.assert_allclose(panel.log_likelihood, expected, rtol=1e-8, atol=1e-8)
    # A heterozygote can support a terminal mesh without orienting its
    # rows. Test the completed join independently of the identity below.
    levels = [e for e in events if e["operation"] == "assembly level"]
    assert any(b["terminal"] for e in levels for b in e["batches"]) == (not stalled)
    if center in ("shared", "trailing", "leading") and not stalled:
        level, = levels
        assert level["inputs"] == 3 and level["batches"][0]["bins"] == len(blocks)
    links = path_identity.identity(grid, panel, rivals, blocks)
    assert bool(links.breaks) == broken
    if bridge == "reset":
        assert 8 in links.breaks
    if center == "shared" and bridge == "missing":
        # Both ends remain unresolved. The eleven intervening flat
        # dictionaries have no independent orientation to break.
        assert links.breaks == (1, 12)
    if not broken:
        assert not links.flags
        if center == "flat":
            assert panel.paths.shape == (13, 1)
        else:
            np.testing.assert_array_equal(panel.paths[ends[0]], panel.paths[ends[1]])
        assert not panel.paths[region < 0].any()


@pytest.mark.parametrize("bridge,mass,linked", [
    ("none", .01, False), ("ordinary", .01, True), ("mixed", .01, True), ("mixed", 0., False),
    ("heterozygote", .01, False), ("heterozygote", 0., False),
])
def test_separate_middle_requires_an_informative_connection(bridge, mass, linked):
    # Both sets of local carriers have the same abundance skew. A
    # bridging observation can instead identify the middle directly.
    words = np.array([[0, 1], [1, 0]], np.int8)
    side = np.repeat([0, 1, 1, 0], 2)
    names = np.tile(np.repeat([0, 1], [8, 4]), 2)
    seen = np.repeat([0, 1], 12)[:, None] == side
    observed = 8
    dose = 2*np.tile(words[names], (1, 4))
    if bridge == 'heterozygote':
        # This library sees both flanks and the middle, but exchanging
        # both founder names leaves its ordered transfer unchanged.
        seen[observed] = True
        dose[observed] = 1
    elif bridge != 'none':
        seen[observed, 2:4] = True
    gl = np.where((dose[:, :, None] == np.arange(3)) | ~seen[:, :, None], 0., -9.)
    # Product for each named pair is .01. Against the unexplained
    # copy the two different words give .01125 and .13005.
    if bridge == 'mixed':
        gl[observed, 2:4] = np.log([[1., .5, .01], [1., .02, .01]])
    bg = np.broadcast_to([.25, .5, .25], gl.shape)
    rows = []
    for start in range(0, 8, 2):
        at = start+np.arange(2)
        alt = words.astype(float)
        release = ProbabilityRows(calls=words, alt_probability=alt, calibrated_alt_probability=alt,
                                  row_orientation=np.ones_like(alt), failure_probability=np.zeros(2),
                                  orientation_groups=np.broadcast_to(np.arange(2)[:, None], words.shape),
                                  has_depth=seen[:, at].any(axis=1))
        rows.append(local.LocalResult(start, start+2, at, None, release))
    bp = 1+200*np.arange(8)
    depth = 12*seen
    if bridge == 'mixed':
        depth[observed, 2:4] = [1, 6]
    args = dict(log_gl=gl, background=bg, observed=seen, bp=bp, gaps=np.zeros(7), depth=depth,
                panels=SimpleNamespace(blocks=rows, mass=mass), outlier=0., feedback_rounds=0)
    fit = chromosome.assemble(**args)
    result, = fit.components
    assert len(result.paths) == 2
    assert result.breaks == (() if linked else (2, 6))
    # Preserve the fitted connection between the ends and all local
    # words. Only the link to the middle needs a separate witness.
    np.testing.assert_array_equal(result.calls[:, :2], result.calls[:, -2:])
    assert (result.calls >= 0).all()
    assert len(fit.segments) == (1 if linked else 3)
