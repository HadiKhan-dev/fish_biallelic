"""EC21: held-out stretch scores and sequential nested model selection.

A more complex candidate replaces the current one when its total held-out gain G over the exposed stretches is positive
(4.32: a model choice by held-out gain, no standard-error margin; SE = sqrt(B var(stretch gains)) is reported); unexposed
stretches are dropped,
non-finite complex candidates skipped, and a non-finite baseline gives no selection (the fixed fallback)."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.evidence.read_model.calibrate import block_scores, histograms, select
from haplotype_reconstruction.science.evidence.read_model.fit import fixed_model
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters

pytestmark = pytest.mark.method_unit("ec21")

NAMES = ["binomial", "sample_binomial", "sample_joint"]


def _blocks(gains1, gains2=None, base=-100.0):
    gains1 = np.asarray(gains1, float)
    gains2 = np.zeros_like(gains1) if gains2 is None else np.asarray(gains2, float)
    return np.column_stack((np.full(len(gains1), base), base + gains1, base + gains2))


def test_positive_held_out_gain_selects_and_the_standard_error_is_reported():
    """Gains (1, 1, 1, 5): G = 8, var = 4, SE = sqrt(4 * 4) = 4, z = 2 exactly in binary floating point."""
    blocks = _blocks([1, 1, 1, 5])
    chosen, steps = select(blocks[:, :2], NAMES[:2], ReadModelParameters())
    assert steps[0]["z"] == 2.0  # exact by construction (small integers)
    assert steps[0]["gain"] == 8.0 and steps[0]["standard_error"] == 4.0
    assert chosen == "sample_binomial" and steps[0]["accepted"]
    # a small positive gain, far below two standard errors, also selects: the held-out gain decides
    chosen, steps = select(_blocks([3, -2, 2, -2.5])[:, :2], NAMES[:2], ReadModelParameters())
    assert steps[0]["gain"] == 0.5 and steps[0]["z"] < 1 and chosen == "sample_binomial"


def test_positive_gain_is_required():
    blocks = _blocks([-1, -1, -1, -5])
    chosen, steps = select(blocks[:, :2], NAMES[:2], ReadModelParameters())
    assert chosen == "binomial" and steps[0]["z"] < 0 and not steps[0]["accepted"]
    chosen, steps = select(_blocks([0, 0, 0, 0])[:, :2], NAMES[:2], ReadModelParameters())
    assert chosen == "binomial" and not steps[0]["accepted"]  # exactly zero gain keeps the simpler model


def test_few_exposed_stretches_still_decide_by_the_gain():
    gains = [10.0, 11.0, 12.0]
    chosen, steps = select(_blocks(gains)[:, :2], NAMES[:2], ReadModelParameters())
    assert chosen == "sample_binomial" and steps[0]["blocks"] == 3
    # an unexposed stretch does not count
    chosen, steps = select(_blocks(gains + [13.0])[:, :2], NAMES[:2], ReadModelParameters(), exposure=np.array([5, 5, 5, 0]))
    assert chosen == "sample_binomial" and steps[0]["blocks"] == 3


def test_unexposed_stretches_are_discarded_before_scoring():
    blocks = _blocks([1, 1, 1, 5, 1000.0])
    exposure = np.array([3, 3, 3, 3, 0])
    _, steps = select(blocks[:, :2], NAMES[:2], ReadModelParameters(), exposure)
    assert steps[0]["gain"] == 8.0 and steps[0]["exposure"] == 12  # integer-valued sums, exact
    assert_allclose(steps[0]["largest_block_share"], 0.25, rtol=1e-9)


def test_comparisons_are_sequential_and_a_rejection_does_not_stop_them():
    # sample_binomial loses; sample_joint gains clearly over the shared model and is compared against it
    blocks = _blocks([-1, -2, -1, -2, -1], [3, 4, 3, 4, 3])
    chosen, steps = select(blocks, NAMES, ReadModelParameters())
    assert [step["candidate"] for step in steps] == ["sample_binomial", "sample_joint"]
    assert [step["against"] for step in steps] == ["binomial", "binomial"]
    assert chosen == "sample_joint"
    # once sample_binomial is accepted, sample_joint is compared against it
    blocks = _blocks([3, 4, 3, 4, 3], [3.5, 4.5, 3.5, 4.5, 3.5])
    chosen, steps = select(blocks, NAMES, ReadModelParameters())
    assert steps[1]["against"] == "sample_binomial" and chosen == "sample_joint"


def test_non_finite_complex_candidate_is_skipped():
    blocks = _blocks([3, 4, 3, 4, 3], [5, 6, 5, 6, 5])
    blocks[2, 1] = np.nan
    chosen, steps = select(blocks, NAMES, ReadModelParameters())
    assert [step["candidate"] for step in steps] == ["sample_joint"]
    assert chosen == "sample_joint"


def test_unusable_baseline_gives_no_selection():
    blocks = _blocks([3, 4, 3, 4, 3])
    blocks[0, 0] = -np.inf
    chosen, steps = select(blocks, NAMES, ReadModelParameters())
    assert chosen is None and steps == []


def test_leave_one_out_flips_count_changed_decisions():
    """Diagnostics only: the number of single-stretch deletions whose decision differs."""
    gains = np.array([1.0, 1.0, 1.0, -2.5])  # G = 0.5 > 0: accepted; deleting any +1 stretch leaves G = -0.5
    _, steps = select(_blocks(gains)[:, :2], NAMES[:2], ReadModelParameters())
    assert steps[0]["accepted"] and steps[0]["leave_one_out_flips"] == 3


def test_held_out_stretch_scores_follow_physical_folds():
    """Folds are palindromic physical H|T|T|H cycles of ~4*fold_window_bp (A09-09); rows are in position order,
    with each held-out stretch's admitted cells as exposure."""
    from haplotype_reconstruction.science.evidence.read_model.calibrate import _fold_assignment

    config = ReadModelParameters(fold_window_bp=100, maximum_fit_depth=10)
    positions = np.array([10, 150, 210, 260, 390, 430, 650, 720, 799, 1010, 1250], np.int64)
    counts = np.zeros((2, len(positions), 2), np.int32)
    counts[0, :, 0] = [1, 2, 3, 0, 4, 5, 6, 30, 1, 2, 3]  # sample 0: depth 30 at 720 is beyond the fit depth
    counts[1, :, 1] = [2, 0, 1, 1, 1, 1, 0, 2, 2, 2, 2]
    train, held, depth, alt, used, high = histograms(counts, positions, config)
    training, stretch = _fold_assignment(positions, config)
    observed = counts.sum(axis=2)
    admitted = (observed > 0) & (observed <= 10)
    assert sum(used) == int(admitted.sum()) and high == 1
    assert train.sum() == admitted[:, training].sum() and held.sum() == admitted[:, ~training].sum()
    model = fixed_model(0.02, 2)
    scores, exposure = block_scores(counts, positions, config, depth, alt, [model])
    stretches = np.unique(stretch[~training])
    expected_exposure = [int(admitted[:, (~training) & (stretch == s)].sum()) for s in stretches]
    assert scores.shape == (len(stretches), 1)
    assert list(exposure) == expected_exposure
    assert sum(used) == 18
