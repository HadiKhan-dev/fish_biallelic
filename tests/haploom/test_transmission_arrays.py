"""Thread and batch boundaries for a controlled conditional meiosis."""

import numpy as np
import pytest
from numba import get_num_threads

from haploom import transmission


def _batch():
    # The two-marker calculation multiplied across 12 identical gametes.
    panels = np.array([[[0, 0], [1, 1]], [[1, 0], [0, 1]]], dtype=np.int64)
    data = np.tile([[0.9, 0.1], [0.1, 0.9]], (12, 1, 1))
    return panels, np.array([np.log(1.25) / 2]), data, [1, 1]


def test_ordered_meioses_with_read_only_views_and_a_thread_grant():
    panels, gaps, data, prior = _batch()
    data.setflags(write=False)
    before = get_num_threads()
    # Ensure a single-thread caller is valid even on constrained machines.
    for team in {1, min(before, 2)}:
        answer = transmission(panels[:, ::-1], gaps, data, prior, threads=team)
        assert get_num_threads() == before
        # Both endpoint masses have an analytic form. Tolerance absorbs log arithmetic.
        p = 1 / (1 + (378 / 122) ** 12)
        tol = dict(rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(answer.panel_probability, [p, 1 - p], **tol)
        np.testing.assert_allclose(answer.conditional_change[0], [41 / 122] * 12, **tol)
        np.testing.assert_allclose(answer.conditional_change[1], [1 / 42] * 12, **tol)
        np.testing.assert_allclose(answer.change_probability, [p * 41 / 122 + (1 - p) / 42] * 12, **tol)


@pytest.mark.parametrize("bad", ["wide", "negative", "float", "mask", "missing", "nonfinite", "axis"])
def test_check_unsupported_arrays_before_converting_or_indexing(bad):
    panels, gaps, data, prior = _batch()
    if bad == "wide":
        panels[1, 0, 1] = 256
    elif bad == "negative":
        panels[0, 1, 1] = -1
    elif bad == "float":
        panels = panels.astype(float)
    elif bad == "mask":
        data = np.ma.asarray(data)
        data[1, 1, 0] = np.ma.masked
    elif bad == "missing":
        data[3, 0, 1] = -1
    elif bad == "nonfinite":
        gaps[0] = np.inf
    else:
        data = data[:, :, :1]
    with pytest.raises(ValueError):
        transmission(panels, gaps, data, prior)


def test_nonpositive_grant():
    with pytest.raises(ValueError, match="threads"):
        transmission(*_batch(), threads=0)


@pytest.mark.parametrize("gametes", [1, 9])
def test_binary_panel_flags_index_likelihoods_on_both_sides_of_cutover(gametes):
    panel = np.asarray([[[False, False], [True, True]]])
    likelihoods = np.tile([[0.9, 0.1], [0.1, 0.9]], (gametes, 1, 1))
    for supplied in (panel, [panel[0]]):
        answer = transmission(supplied, [np.log(1.25) / 2], likelihoods, [1])
        # Exact two-marker law with tolerance for logarithms.
        np.testing.assert_allclose(answer.change_probability, [41 / 122] * gametes, rtol=1e-9, atol=1e-10)


def test_reject_unselected_invalid_likelihood_after_impossible_site_and_restore_mask():
    panels, gaps, data, prior = _batch()
    panels.fill(0)
    data[-1, 0] = (0, 1)
    data[-1, 1, 1] = np.nan
    before = get_num_threads()
    for threads in {1, min(2, before)}:
        with pytest.raises(ValueError, match="likelihoods must be finite"):
            transmission(panels, gaps, data, prior, threads=threads)
        assert get_num_threads() == before
