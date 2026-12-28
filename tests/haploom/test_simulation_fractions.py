"""Population sampling and loss counts have exact decimal boundaries."""

from fractions import Fraction

import numpy as np
import pytest

from haploom.cohorts import _Cohorts
from haploom.libraries import ReadModel, shared


def test_unrounded_design_products_do_not_lose_one_marker_or_individual():
    assert _Cohorts(sizes=[9], depths=[1], observed_fraction=Fraction(1, 3)).observed == 3
    assert _Cohorts(sizes=[40000], depths=[0], observed_fraction=.57).observed == 22800
    assert _Cohorts(sizes=[10], depths=[0], observed_fraction=.4999999999999999).observed == 4
    state = shared(ReadModel(dropout_fraction=.29), np.arange(1, 100001), "x",
                   lambda *keys: np.random.default_rng(9))
    weights = state.target("A", None)
    assert np.count_nonzero(weights) == 71000
    # The mean remains one up to ordinary summation error.
    assert weights.mean() == pytest.approx(1., abs=1e-10, rel=1e-9)
