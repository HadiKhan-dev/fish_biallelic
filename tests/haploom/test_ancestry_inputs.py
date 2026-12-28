"""Input and execution invariants for the conditional diploid caller."""

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from haploom.ancestry import paint

ROOT = Path(__file__).resolve().parents[2]
# Allow ordinary log contraction drift far below one informative marker.
TOL = dict(atol=1e-10, rtol=1e-9)


def _case():
    return dict(panel=[[0, 0], [1, 1]], intervals_morgans=[.5], weights=[1, 1],
                log_likelihoods=[[[0, 0, 0], [0, 0, 0]]], rate_per_morgan=1, sites=[1])


@pytest.mark.parametrize("bad", [
    dict(panel=[]), dict(panel=[[0, 0], [1, 256]]), dict(panel=[[0., 1.]]),
    dict(weights=[1, 0]), dict(weights=[1, math.inf]), dict(weights=[1]), dict(weights=[True, 1]),
    dict(rate_per_morgan=True), dict(rate_per_morgan=-1), dict(rate_per_morgan=math.inf),
    dict(intervals_morgans=[False]), dict(intervals_morgans=[-.1]), dict(intervals_morgans=[]),
    dict(log_likelihoods=[[0., 0., 0.]]), dict(log_likelihoods=[[[0., 0., math.inf]]*2]),
    dict(log_likelihoods=np.ma.array(np.zeros((1, 2, 3)), mask=[[[0, 0, 0], [1, 0, 0]]])),
    dict(sites=[-1]), dict(sites=[1, 1]), dict(sites=[1, 0]), dict(sites=[2]),
    dict(sites=[True]), dict(sites=[.5]), dict(threads=0), dict(threads=1.5),
])
def test_invalid_known_panel_or_observations(bad):
    with pytest.raises(ValueError):
        paint(**(_case() | bad))


def test_prior_masses_and_rare_forced_state_survive_normalization():
    data = _case()
    data.update(weights=[1e-300, 1e300], log_likelihoods=[[[0, -math.inf, -math.inf], [0, 0, 0]]],
                rate_per_morgan=0)
    out = paint(**data)
    np.testing.assert_allclose(out.log_likelihood, [-1200 * math.log(10)], **TOL)
    np.testing.assert_allclose(out.pair_probability[0, 0], [[1, 0], [0, 0]], **TOL)


def test_neutral_column_and_joint_posterior_use_the_same_transition():
    data = _case()
    data["log_likelihoods"] = [[[-3, -1, 0], [0, -1, -2]]]
    reference = paint(**data)
    split = data | dict(panel=[[0, 0, 0], [1, 1, 1]], intervals_morgans=[.17, .33], sites=[2],
                        log_likelihoods=[[[-3, -1, 0], [0, 0, 0], [0, -1, -2]]])
    new = paint(**split)
    np.testing.assert_allclose(new.genotype_probability[:, [0, 2]], reference.genotype_probability, **TOL)
    np.testing.assert_allclose(new.pair_probability, reference.pair_probability, **TOL)
    np.testing.assert_allclose(new.log_likelihood, reference.log_likelihood, **TOL)
    # Either subedge redraw makes the far endpoint independent of the start.
    fraction = np.expm1(-np.array([.17, .33])) / math.expm1(-.5)
    np.testing.assert_allclose(new.redraw_probability, reference.redraw_probability * fraction, **TOL)


def test_parallel_replay_and_error_restore_callers_mask_and_arrays():
    from numba import get_num_threads

    length = 57
    panel = np.tile(np.arange(4, dtype=np.int16)[:, None] % 2, (1, length))[:, ::-1]
    values = np.zeros((6, length, 3), order="F")
    values[2, 12, 2] = -1000
    values[4, :, 1] = -1
    gaps = np.full(length-1, .01)
    gaps[::3] = 0
    sites = np.array([0, 8, 9, 24, length-1])
    arrays = (panel, gaps, values, sites)
    copies = [a.copy() for a in arrays]
    for a in arrays:
        a.flags.writeable = False
    before = get_num_threads()
    a = paint(panel, gaps, values, [1, 2, 3, 4], 1, sites=sites)
    b = paint(panel, gaps, values, [1, 2, 3, 4], 1, sites=sites, threads=min(3, before))
    assert get_num_threads() == before
    for key, x in vars(a).items():
        y = getattr(b, key)
        assert not np.shares_memory(x, y)
        np.testing.assert_allclose(x, y, **TOL)
        if key != "log_likelihood":
            np.testing.assert_array_equal(x > 0, y > 0)
    impossible = values.copy()
    impossible[-1, 7] = -math.inf
    with pytest.raises(ValueError, match="impossible"):
        paint(panel, gaps, impossible, [1, 2, 3, 4], 1, threads=min(2, before))
    assert get_num_threads() == before
    for x, y in zip(arrays, copies, strict=True):
        np.testing.assert_array_equal(x, y)  # Exact unchanged copies.


def test_command_example_and_impossible_plateau(tmp_path):
    source = ROOT / "docs/examples/paint.json"
    command = [ROOT / "bin/haploom", "paint"]
    answer = subprocess.run([*command, source], cwd=tmp_path, text=True, capture_output=True, check=True, timeout=8)
    result = json.loads(answer.stdout)
    np.testing.assert_allclose(result["genotype_probability"][0][1], np.array([9, 6, 1])/16, **TOL)
    np.testing.assert_allclose(result["redraw_probability"], [[1/3, 5/6]], **TOL)
    data = json.loads(source.read_text())
    data["intervals_morgans"] = [0, 0]
    bad = tmp_path / "inconsistent.json"
    bad.write_text(json.dumps(data))
    error = subprocess.run([*command, bad], cwd=tmp_path, text=True, capture_output=True, timeout=8)
    assert error.returncode == 2 and not error.stdout and "impossible" in error.stderr
