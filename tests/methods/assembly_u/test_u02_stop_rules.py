"""u02: hierarchy roles, stop rules in precedence order, initial components and the L1 context hand-off.

Spec (docs/methods/assembly.md#u02): stop reasons are evaluated on the unrefined level output in the order single
component, no count reduction after the initial level, requested context depth, then the final minimum-depth /
all-breaks condition; one component per block starts the hierarchy; refined then unrefined first-level paths form
the context carried to later levels.
"""

import numpy as np
import pytest

from haplotype_reconstruction.contracts.panels import FounderComponent
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.assembly.alternatives import (
    COMPONENT_COUNT_NOT_REDUCED,
    CONTEXT_LEVELS_REACHED,
    ONLY_PHASE_BREAKS_REMAIN,
    SINGLE_COMPONENT,
)
from haplotype_reconstruction.science.assembly.parameters import AssemblyParameters
from haplotype_reconstruction.science.assembly.run import Role, initial_components, next_context, stop_reason
from haplotype_reconstruction.stages.assembly.final import AssemblySession, start_assembly
from tests.methods.assembly_u._builders import prepared_chain

pytestmark = pytest.mark.method_unit("u02")

BREAK = "insufficient_joint_informative_samples"


def components(count, breaks=()):
    """``count`` one-block components; a phase break after each index in ``breaks``."""
    return tuple(
        FounderComponent(i, i + 1, np.zeros((2, 1), np.int32), break_before=BREAK if i - 1 in breaks else None,
                         break_after=BREAK if i in breaks else None)
        for i in range(count)
    )


@pytest.mark.parametrize("role, levels", [(Role.FINAL, None), (Role.CONTEXT, 1), (Role.CONTEXT, 2)])
@pytest.mark.parametrize("level", [1, 2, 5])
def test_single_component_stops_first(role, levels, level):
    # one component wins over every other reason, even when the count did not fall
    assert stop_reason(role, levels, level, 1, components(1), minimum_levels=3) == SINGLE_COMPONENT


@pytest.mark.parametrize("before, after, stops", [(4, 4, True), (4, 5, True), (4, 3, False)])
def test_no_reduction_stops_only_after_the_initial_level(before, after, stops):
    joined = components(after)
    assert stop_reason(Role.FINAL, None, 1, before, joined, minimum_levels=9) is None
    expected = COMPONENT_COUNT_NOT_REDUCED if stops else None
    assert stop_reason(Role.FINAL, None, 2, before, joined, minimum_levels=9) == expected
    # it also precedes the context depth rule
    reached = stop_reason(Role.CONTEXT, 2, 2, before, joined, minimum_levels=9)
    assert reached == (COMPONENT_COUNT_NOT_REDUCED if stops else CONTEXT_LEVELS_REACHED)


@pytest.mark.parametrize("levels", [1, 2])
def test_context_stops_exactly_at_its_requested_depth(levels):
    for level in range(1, levels + 2):
        reason = stop_reason(Role.CONTEXT, levels, level, 10, components(10 - level), minimum_levels=1)
        assert reason == (CONTEXT_LEVELS_REACHED if level >= levels else None)


def test_context_never_uses_the_final_break_rule():
    # every boundary is a break and the minimum depth is met, but a context stops only at its depth
    assert stop_reason(Role.CONTEXT, 2, 1, 5, components(4, breaks=(0, 1, 2)), minimum_levels=1) is None


@pytest.mark.parametrize("minimum", [1, 2, 3])
def test_final_stops_on_breaks_only_from_the_minimum_depth(minimum):
    joined = components(4, breaks=(0, 1, 2))
    for level in range(1, 5):
        # the count falls each level, so only the break rule can stop the final role
        reason = stop_reason(Role.FINAL, None, level, 5, joined, minimum_levels=minimum)
        assert reason == (ONLY_PHASE_BREAKS_REMAIN if level >= minimum else None)


def test_final_continues_while_any_boundary_is_joinable():
    joined = components(4, breaks=(0, 2))  # boundary 1 is not a break
    assert stop_reason(Role.FINAL, None, 3, 5, joined, minimum_levels=1) is None


def test_initial_components_are_one_identity_component_per_block():
    prepared = prepared_chain([np.zeros((r, 3), np.int8) for r in (2, 4, 1)])
    initial = initial_components(prepared)
    assert [(c.start, c.stop) for c in initial] == [(0, 1), (1, 2), (2, 3)]
    for component, panel in zip(initial, prepared, strict=True):
        assert component.rows.shape == (panel.rows, 1)
        assert component.rows[:, 0].tolist() == list(range(panel.rows))
        assert component.break_before is None and component.break_after is None


def test_first_level_context_is_refined_then_unrefined_and_fixed_afterwards():
    refined, joined, previous = ("r1", "r2"), ("j1",), ("old",)
    assert next_context(1, refined, joined, previous) == ("r1", "r2", "j1")
    for level in (2, 3):
        assert next_context(level, refined, joined, previous) == previous


def _session(role, levels):
    return AssemblySession(None, AssemblyParameters(), role, levels, None, TieSettings(), None, 1)


@pytest.mark.parametrize("levels", [None, 0, 3])
def test_context_assembly_requires_one_or_two_levels(levels):
    with pytest.raises(SettingsError):
        start_assembly(_session(Role.CONTEXT, levels))


def test_final_assembly_refuses_a_level_cap():
    with pytest.raises(SettingsError):
        start_assembly(_session(Role.FINAL, 2))
