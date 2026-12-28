"""Independent conditional-meiosis checks on specified synthetic donor alternatives."""

from itertools import product
from math import log, prod

import pytest

from haploom import transmission

# Each panel has the same local rows on either side of a shared tract.
PANELS = (((0, 0, 0), (1, 0, 1)), ((0, 0, 1), (1, 0, 0)))
GAPS = (log(1.25) / 4,) * 2  # Total endpoint change probability 1/10.
FLANKS = ((0.9, 0.1), (1, 1), (0.1, 0.9))


def _approx(expected):
    # Well above roundoff in the tiny sums and logs, far below the differences between hypotheses.
    return pytest.approx(expected, rel=1e-9, abs=1e-10)


def test_unknown_continuation_changes_the_interpretation_of_a_switch():
    result = transmission(PANELS, GAPS, (FLANKS,), (1, 1))

    # Mean observation likelihoods for no change and change are (0.09, 0.41)
    # in the first orientation and reversed in the second. Weight by (0.9, 0.1).
    assert result.panel_log_likelihood == _approx((log(0.122), log(0.378)))
    assert result.panel_probability == _approx((0.244, 0.756))
    assert result.conditional_change[0] == _approx((41 / 122,))
    assert result.conditional_change[1] == _approx((1 / 42,))
    assert result.change_probability == _approx((0.1,))

    # Negative controls. Force the favored orientation or pass cM as Morgans.
    assert result.conditional_change[1] != _approx((0.1,))
    wrong_units = transmission(PANELS, tuple(100 * gap for gap in GAPS), (FLANKS,), (1, 1))
    assert wrong_units.change_probability != _approx((0.1,))


def test_two_independent_gametes_share_one_orientation():
    result = transmission(PANELS, GAPS, (FLANKS, FLANKS), (1, 1))

    # In thousandths, the changed masses are 41 and 9. For either gamete,
    # sum over the other gamete's path under the SAME orientation before mixing.
    total = 122**2 + 378**2
    change = (41 * 122 + 9 * 378) / total
    assert result.panel_log_likelihood == _approx((2 * log(0.122), 2 * log(0.378)))
    assert result.panel_probability == _approx((122**2 / total, 378**2 / total))
    assert result.change_probability == _approx((change, change))


def _joint_masses(panel, gametes, switch):
    """Sum full joint paths directly. This oracle only sees two gametes at four markers."""
    paths = tuple(product((0, 1), repeat=4))
    total = 0.0
    changed = [0.0, 0.0]
    for pair in product(paths, repeat=2):
        weight = 1 / 4  # Two independent uniform starting copies.
        for path, evidence in zip(pair, gametes, strict=True):
            weight *= prod(p if path[i] != path[i + 1] else 1 - p for i, p in enumerate(switch))
            weight *= prod(evidence[i][panel[copy][i]] for i, copy in enumerate(path))
        total += weight
        for g, path in enumerate(pair):
            if path[0] != path[-1]:  # Two changes cancel in the endpoint event.
                changed[g] += weight
    return total, changed


def test_asymmetric_joint_paths_with_unequal_panel_priors():
    panels = (
        ((0, 1, 0, 0), (1, 0, 1, 1)),
        ((0, 1, 1, 0), (1, 0, 0, 1)),
        ((0, 1, 0, 1), (1, 0, 1, 0)),
    )
    gametes = (((7, 1), (3, 4), (1, 2), (5, 3)), ((2, 3), (1, 5), (6, 1), (1, 4)))
    prior = (2, 1, 4)
    # Choose dyadic switch probabilities first. All path products and sums
    # with these integer likelihoods are exactly representable in binary64.
    masses = [_joint_masses(panel, gametes, (1 / 8, 0, 1 / 4)) for panel in panels]
    result = transmission(panels, (log(4 / 3) / 2, 0, log(2) / 2), gametes, prior)

    total = sum(p * mass for p, (mass, _) in zip(prior, masses, strict=True))
    for h, (mass, changed) in enumerate(masses):
        assert result.panel_log_likelihood[h] == _approx(log(mass))
        assert result.panel_probability[h] == _approx(prior[h] * mass / total)
        assert result.conditional_change[h] == _approx(tuple(value / mass for value in changed))
    for g, probability in enumerate(result.change_probability):
        numerator = sum(p * changed[g] for p, (_, changed) in zip(prior, masses, strict=True))
        assert probability == _approx(numerator / total)


def test_one_impossible_gamete_rules_out_a_panel_on_a_plateau():
    panels = (((0, 0), (1, 1)), ((0, 1), (1, 0)))
    gametes = (((1, 0), (0, 1)), ((0.8, 0.2), (0.3, 0.7)))
    result = transmission(panels, (0,), gametes, (3, 1))
    # Only the second orientation admits the first observation without switching.
    assert result.panel_log_likelihood[0] is None
    assert result.panel_log_likelihood[1] == _approx(log(0.5 * 0.31))
    assert result.panel_probability == _approx((0, 1))
    assert result.conditional_change[0] == (None, None)
    assert result.conditional_change[1] == _approx((0, 0))
    assert result.change_probability == _approx((0, 0))


def test_a_tiny_positive_interval_can_explain_a_forced_switch():
    distance = 1e-20
    result = transmission((((0, 0), (1, 1)),), (distance,), (((1, 0), (0, 1)),), (1,))
    # The sole path starts on copy zero. The relative correction to r ~ d
    # is O(d), negligible in log evidence. A switch floor would be visible here.
    assert result.panel_log_likelihood == _approx((log(distance / 2),))
    assert result.change_probability == _approx((1,))


def test_a_rare_copy_can_be_the_only_survivor_on_a_plateau():
    # After 200 markers, the all-one path has mass 0.5 * 10**-400.
    # The last observation excludes its competitor. Normalizing each
    # marker in ordinary probability space can still lose the surviving path.
    panel = ((0,) * 201, (1,) * 201)
    gamete = ((1, 0.01),) * 200 + ((0, 1),)
    result = transmission((panel,), (0,) * 200, (gamete,), (1,))
    assert result.panel_log_likelihood == _approx((-log(2) - 200 * log(100),))
    assert result.change_probability == _approx((0,))


def test_long_reversed_tracts_do_not_gain_support_from_likelihood_scale():
    # Same number of sites of each kind. Both likelihoods are the exact
    # same product, accumulated in opposite orders on a plateau.
    row = [0] * 5000 + [1] * 5000
    panels = [[row, row], [row[::-1], row[::-1]]]
    evidence = [[(1e-300, 0.1)] * len(row)]
    answer = transmission(panels, [0] * (len(row) - 1), evidence, [1, 1])
    assert answer.panel_probability == _approx((0.5, 0.5))
