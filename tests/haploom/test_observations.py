"""What can two flanks tell us when they belong to the same or different gametes?"""

from math import log

import pytest

from haploom import transmission

SAME = ((0, 0), (1, 1))
OPPOSITE = ((0, 1), (1, 0))
PANELS = (SAME, OPPOSITE)
DISTANCE = log(1.25) / 2  # 0.1 probability of odd crossover parity
LEFT, RIGHT, MISSING = (0.9, 0.1), (0.1, 0.9), (1, 1)
LINKED = ((LEFT, RIGHT), (LEFT, MISSING))


def close(expected):
    # Allow rounding in logs and composed transitions, far below any contrast here.
    return pytest.approx(expected, rel=1e-9, abs=1e-10)


def test_opposite_flanks_on_different_gametes_leave_continuity_unidentified():
    evidence = ((LEFT, MISSING), (MISSING, RIGHT), (MISSING, MISSING))
    result = transmission(PANELS, (DISTANCE,), evidence, (3, 1))

    # Uniform initial copy gives each observed flank likelihood 1/2, whatever the phase.
    assert result.panel_log_likelihood == close((log(0.25), log(0.25)))
    assert result.panel_probability == close((0.75, 0.25))
    assert result.change_probability == close((0.1, 0.1, 0.1))
    for row in result.conditional_change:
        assert row == close((0.1, 0.1, 0.1))


@pytest.mark.parametrize(
    "panels, gaps, evidence",
    [
        pytest.param(PANELS, (DISTANCE,), LINKED, id="original"),
        pytest.param((SAME[::-1], OPPOSITE), (DISTANCE,), LINKED, id="exchange-homologues"),
        pytest.param((OPPOSITE, SAME), (DISTANCE,), ((LEFT, RIGHT[::-1]), (LEFT, MISSING)), id="recode-right"),
        pytest.param(
            (((0, 0, 0), (1, 0, 1)), ((0, 0, 1), (1, 0, 0))),
            (DISTANCE / 4, 3 * DISTANCE / 4),
            ((LEFT, MISSING, RIGHT), (LEFT, MISSING, MISSING)),
            id="insert-neutral-marker",
        ),
    ],
)
def test_linked_evidence_survives_equivalent_encodings(panels, gaps, evidence):
    result = transmission(panels, gaps, evidence, (3, 1))

    # For gamete one the likelihoods are 0.9 × 0.09 + 0.1 × 0.41 and the reverse.
    # Gamete two contributes a factor 1/2 to both, leaving the panel odds unchanged.
    assert result.panel_log_likelihood == close((log(0.061), log(0.189)))
    assert result.panel_probability == close((61 / 124, 63 / 124))
    assert result.conditional_change[0] == close((41 / 122, 0.1))
    assert result.conditional_change[1] == close((1 / 42, 0.1))
    assert result.change_probability == close((11 / 62, 0.1))


def test_reorder_gametes_and_panels_with_their_prior_masses():
    result = transmission(PANELS[::-1], (DISTANCE,), LINKED[::-1], (2, 6))
    assert result.panel_log_likelihood == close((log(0.189), log(0.061)))
    assert result.panel_probability == close((63 / 124, 61 / 124))
    assert result.conditional_change[0] == close((0.1, 1 / 42))
    assert result.conditional_change[1] == close((0.1, 41 / 122))
    assert result.change_probability == close((0.1, 11 / 62))


@pytest.mark.parametrize(
    "replacement",
    [
        {"intervals_morgans": ()},
        {"intervals_morgans": (-0.01,)},
        {"likelihoods": ((LEFT, (0.1,)),)},
        {"likelihoods": ((LEFT, (0.1, float("nan"))),)},
        {"panels": (SAME, ((0, 2), (1, 0)))},
        {"prior": (1,)},
    ],
)
def test_malformed_input_raises_value_error(replacement):
    inputs = dict(panels=PANELS, intervals_morgans=(DISTANCE,), likelihoods=LINKED, prior=(3, 1))
    with pytest.raises(ValueError):
        transmission(**(inputs | replacement))
