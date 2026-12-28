"""Panel odds must survive scale removal even if displayed absolute scores coincide."""

from math import exp, expm1, log1p

import numpy as np
import pytest

from haploom import transmission


@pytest.mark.parametrize("contrast,all_sites", [(6e-9, False), (2.0**-45, True)])
def test_joint_panel_order_survives_rounding_of_common_log_scale(contrast, all_sites):
    n, length = 32, 4096
    x = 2.0**-900
    likelihoods = np.full((n, length, 2), x)
    if all_sites:
        likelihoods[:, :, 0] *= 1 + contrast
    else:
        likelihoods[0, -1, 0] *= 1 + contrast
    panels = np.zeros((2, 2, length), dtype=np.int8)
    panels[1] = 1
    # The dosage is fixed within each panel, irrespective of switch history.
    # The second panel starts with half the log advantage contributed by reads to the first.
    log_odds = (n * length if all_sites else 1) * log1p(contrast)
    prior = [1.0, 1.0 + expm1(log_odds / 2)]
    answer = transmission(panels, np.zeros(length - 1), likelihoods, prior)
    assert answer.panel_probability[0] > answer.panel_probability[1]
    # Allow rounding below the inter-panel gap. The rank check excludes a collapsed tie.
    expected = 1 / (1 + exp(-log_odds / 2))
    assert answer.panel_probability == pytest.approx((expected, 1 - expected), rel=1e-9, abs=1e-10)


def test_opposing_exact_powers_preserve_prior_across_gametes():
    # The likelihood product on either copy in each group is 2**-768.
    # Rounding the logarithms separately can break this identity.
    group = [(2.0**-768, 1), (1, 2.0**-256), (1, 2.0**-256), (1, 2.0**-256)]
    data = np.tile(group, (64, 2048, 1))
    panels = np.zeros((2, 2, data.shape[1]), dtype=np.int8)
    panels[1] = 1
    result = transmission(panels, np.zeros(data.shape[1] - 1), data, [1, 1 + 1.8e-9])
    # Allow accumulated rounding but preserve the sign of the specified preference.
    assert result.panel_probability[1] > result.panel_probability[0]
    assert result.panel_probability[0] == pytest.approx(1 / (2 + 1.8e-9), rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("x", [1., 2.0**-900])
def test_rescaling_alternating_plateau_pairs_does_not_change_order(x):
    # Both homozygous panels see exactly x/8 per pair of sites.
    data = np.tile([(x, x / 8), (1 / 8, 1)], (128, 512, 1))
    panels = np.zeros((2, 2, data.shape[1]), dtype=np.int8)
    panels[1] = 1
    answer = transmission(panels, np.zeros(data.shape[1] - 1), data, [1, 1 + 2e-9])
    # The prior alone determines the order. Permit rounding below the inter-panel margin.
    assert answer.panel_probability[1] > answer.panel_probability[0]
    assert answer.panel_probability[0] == pytest.approx(1 / (2 + 2e-9), rel=1e-9, abs=1e-10)


@pytest.mark.skipif(np.finfo(np.longdouble).tiny >= np.finfo(float).tiny, reason="needs extended exponents")
@pytest.mark.parametrize("length", [2, 33])
@pytest.mark.parametrize("field", ["distance", "likelihood"])
def test_downcast_cannot_make_a_nonzero_weight_impossible(length, field):
    panels = np.zeros((1, 2, length), dtype=np.int8)
    panels[0, 1] = 1
    gaps = np.zeros(length - 1, dtype=np.longdouble)
    data = np.ones((1, length, 2), dtype=np.longdouble)
    if field == "distance":
        gaps[0] = np.longdouble("1e-400")
        data[0, 0], data[0, -1] = (1, 0), (0, 1)
    else:
        data[0, 0, 0] = np.longdouble("1e-400")
    with pytest.raises(ValueError, match="binary64"):
        transmission(panels, gaps, data, [1])


def test_dyadic_factors_can_cancel_between_gametes():
    group = np.array([(2.0**-768, 1), (1, 2.0**-256), (1, 2.0**-256), (1, 2.0**-256)])
    data = np.tile(group[:, None, :], (16, 8192, 1))
    panels = np.zeros((2, 2, data.shape[1]), dtype=np.int8)
    panels[1] = 1
    result = transmission(panels, np.zeros(data.shape[1] - 1), data, [1, 1 + 1.8e-9])
    # Every group of four gametes has the same product for each panel.
    # The sign test catches a lost prior, with rounding below the panel gap.
    assert result.panel_probability[1] > result.panel_probability[0]
    assert result.panel_probability[0] == pytest.approx(1 / (2 + 1.8e-9), rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("x", [1., 2.0**-900])
def test_one_power_difference_can_cancel_the_mantissa(x):
    data = np.full((128, 1024, 2), x)
    data[:, -2:] = [(1.5 * x, 1.125 * x), (1.5 * x, 2 * x)]
    panels = np.zeros((2, 2, data.shape[1]), dtype=np.int8)
    panels[1] = 1
    result = transmission(panels, np.zeros(data.shape[1] - 1), data, [1 + 2e-9, 1])
    # 1.5² = 1.125 × 2, including after rescaling. Compare below the prior gap.
    assert result.panel_probability[0] > result.panel_probability[1]
    assert result.panel_probability[1] == pytest.approx(1 / (2 + 2e-9), rel=1e-9, abs=1e-10)
