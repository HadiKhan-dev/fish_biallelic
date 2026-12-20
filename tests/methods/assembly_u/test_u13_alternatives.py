"""u13: alternatives carried between levels and shared branch searches.

Spec (docs/methods/assembly.md#u13): incoming families are consumed only when they match an exact component span
and contain the nominal panel; joint branches are enumerated only within the complete-family budget (never a
subset); terminal winners keep the best class per count and the whole tied family; branches with equal join views
(the arrays the search reads) run one search and each maps the local outcome through its own input rows; with a tie
census every branch is searched.
"""

from dataclasses import replace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.assembly import ReleaseFamily
from haplotype_reconstruction.contracts.panels import FounderComponent
from haplotype_reconstruction.science.assembly.alternatives import (
    PARENT_JOIN_ALTERNATIVES,
    SAME_K_EQUAL_LL,
    UNRESOLVED_COMPONENT_CORRESPONDENCE,
    UNRESOLVED_CONTINUATION,
    component_choices,
    joint_choices,
    terminal_winners,
)
from haplotype_reconstruction.science.assembly.hierarchy.batch import join_view, run_batch, source_partition
from haplotype_reconstruction.science.assembly.orders import canonical_rows, panel_key
from haplotype_reconstruction.science.assembly.parameters import BRANCH_LIMIT
from tests.methods.assembly_u._builders import genotype_scoring, join_settings, join_task, prepared_panel

pytestmark = pytest.mark.method_unit("u13")


def comp(start, stop, rows):
    return FounderComponent(start, stop, np.asarray(rows, np.int32))


def family(start, stop, panels, *, status="equal_F", **extra):
    return ReleaseFamily.from_mapping(dict(start=start, stop=stop, panels=[np.asarray(p, np.int32) for p in panels],
                                           reason="test", status=status, **extra))


def test_no_families_gives_the_nominal_components_only():
    components = (comp(0, 1, [[0], [1]]), comp(1, 3, [[0, 1], [1, 0]]))
    choices, consumed, pending = component_choices(components, ())
    assert [len(c) for c in choices] == [1, 1] and choices[0][0] is components[0]
    assert consumed == () and pending == ()


def test_matching_family_is_consumed_in_content_order():
    nominal = comp(1, 3, [[1, 0], [0, 1]])
    alternative = [[0, 0], [1, 1]]
    components = (comp(0, 1, [[0], [1]]), nominal)
    fam = family(1, 3, [nominal.rows, alternative])
    choices, consumed, pending = component_choices(components, (fam,))
    assert len(consumed) == 1 and pending == ()
    keys = [panel_key(c.rows) for c in choices[1]]
    assert keys == sorted(keys) and set(keys) == {panel_key(nominal.rows), panel_key(alternative)}
    assert all((c.start, c.stop) == (1, 3) for c in choices[1])


def test_unmatched_span_or_unresolved_family_stays_pending():
    components = (comp(0, 1, [[0], [1]]), comp(1, 3, [[1, 0], [0, 1]]))
    off_span = family(1, 2, [[[0], [1]]])
    unresolved = family(1, 3, [components[1].rows], unresolved_search=True, status="unresolved_search")
    choices, consumed, pending = component_choices(components, (off_span, unresolved))
    assert consumed == () and [len(c) for c in choices] == [1, 1]
    assert pending[0].unresolved_search and pending[0].status == "equal_F"  # an existing status is preserved
    assert pending[1].status == "unresolved_search"
    bare = ReleaseFamily.from_mapping(dict(start=5, stop=6, panels=[np.zeros((1, 1), np.int32)], reason="r"))
    assert component_choices(components, (bare,))[2][0].status == UNRESOLVED_CONTINUATION


def test_family_without_the_nominal_panel_is_an_unresolved_correspondence():
    components = (comp(0, 2, [[0, 0], [1, 1]]),)
    fam = family(0, 2, [[[0, 1], [1, 0]], [[1, 1], [1, 1]]])
    choices, consumed, pending = component_choices(components, (fam,))
    assert consumed == () and len(choices[0]) == 1
    assert pending[0].status == UNRESOLVED_COMPONENT_CORRESPONDENCE and pending[0].unresolved_search


@pytest.mark.parametrize("sizes, enumerated", [((4, 4), True), ((4, 4, 1), True), ((17,), False), ((4, 5), False)])
def test_joint_branches_are_complete_or_absent(sizes, enumerated):
    choices = [tuple(f"c{i}{j}" for j in range(size)) for i, size in enumerate(sizes)]
    branches, size = joint_choices(choices)
    assert size == int(np.prod(sizes))
    assert BRANCH_LIMIT == 16
    if enumerated:
        assert len(branches) == size and len(set(branches)) == size
    else:
        assert branches == ()  # never a convenient subset of the family


def result(rows, ll):
    return type("R", (), dict(rows=np.asarray(rows, np.int32), log_likelihood=ll))()


def test_terminal_winners_keep_each_count_and_whole_tied_classes():
    results = [
        result([[0, 0], [1, 1]], -100.0),
        result([[0, 1], [1, 0]], -100.0),  # exact tie with the first
        result([[1, 1], [0, 0]], -100.0),  # the first panel again (same content)
        result([[0, 0], [1, 0]], -103.0),  # a clear loser at K = 2
        result([[0, 0], [1, 1], [0, 1]], -140.0),  # K = 3 is never compared with K = 2 by likelihood
    ]
    winners = terminal_winners(results)
    keys = [panel_key(w.rows) for w in winners]
    assert keys == sorted(keys)
    assert set(keys) == {panel_key([[0, 0], [1, 1]]), panel_key([[0, 1], [1, 0]]), panel_key([[0, 0], [1, 1], [0, 1]])}


def test_terminal_winners_class_includes_noise_level_differences():
    near = [result([[0, 0], [1, 1]], -100.0), result([[0, 1], [1, 0]], -100.0 + 1e-8)]
    assert len(terminal_winners(near)) == 2  # 1e-8 is far inside the join_ll quantum (2^-19)
    apart = [result([[0, 0], [1, 1]], -100.0), result([[0, 1], [1, 0]], -99.0)]
    assert [panel_key(w.rows) for w in terminal_winners(apart)] == [panel_key([[0, 1], [1, 0]])]


def test_source_partition_reads_only_which_founders_share_a_row():
    rows = np.array([[5, 7, 2], [3, 7, 2], [5, 1, 9]], np.int32)
    assert source_partition(rows).tolist() == [[0, 0, 0], [1, 0, 0], [0, 2, 2]]
    relabelled = np.array([[8, 4, 0], [6, 4, 0], [8, 3, 1]], np.int32)
    assert source_partition(relabelled).tolist() == source_partition(rows).tolist()


# Three one-block components of two founders over prepared rows: 0 and 1 differ; 2 aliases 0 (same inference and
# released calls); 3 differs from 0 at a kept usable site; 4 differs from 0 only at site 4, which the batch's common
# usable mask removes; 5 has 0's inference but a released completion fill. Row 0 has an uncalled site.
ROW_A = [0, 1, 1, 0, 1, -1]
ROW_B = [1, 0, 0, 1, 0, 1]
ROWS = np.array([ROW_A, ROW_B, ROW_A, [0, 0, 1, 0, 1, -1], [0, 1, 1, 0, 0, -1], ROW_A], np.int8)
RELEASED = ROWS.copy()
RELEASED[5, 5] = 1
COMMON = tuple(np.array([True, True, True, True, False, True]) for _ in range(3))


def branch_task(*middles, census=None):
    prepared = tuple(prepared_panel(b, 6 * b, ROWS, released=RELEASED) for b in range(3))

    def components(middle):
        rows = {0: [[0], [1]], 1: [[middle[0]], [middle[1]]], 2: [[0], [1]]}
        return tuple(comp(b, b + 1, rows[b]) for b in range(3))

    branches = tuple(components(m) for m in middles)
    task = join_task(branches[0], prepared, np.arange(10), join_settings(census=census),
                     branches=branches if len(branches) > 1 else (), common_usable=COMMON, common_usable_lost=3)
    # samples copy pairs of the two true paths (rows A and B in every block), with clear genotype evidence
    truth = np.array([[0 if a < 0 else a for a in ROW_A], ROW_B] * 1)
    pairs = [(0, 0), (0, 1), (1, 1), (0, 1), (0, 1), (1, 1), (0, 0), (0, 1), (1, 1), (0, 1)]
    dosage = np.array([np.tile(truth[a] + truth[b], 3) for a, b in pairs])
    return task, genotype_scoring(dosage, strength=0.9)


def view(task, index):
    return join_view(replace(task, components=task.branches[index], branches=()))


@pytest.mark.parametrize(
    "middles, equal",
    [
        (((0, 1), (2, 1)), True),  # alias rows
        (((0, 1), (3, 1)), False),  # one kept usable inference cell
        # A cell outside the common usable sites is a call the count rule's founder gate reads at a kept site (aj37):
        # the branches search apart.
        (((0, 1), (4, 1)), False),
        (((0, 1), (5, 1)), True),  # a released fill only
        (((0, 2), (0, 0)), False),  # which founders share a prepared row (a shared unknown allele)
    ],
)
def test_join_view_is_what_the_search_reads(middles, equal):
    task, _ = branch_task(*middles)
    assert (view(task, 0) == view(task, 1)) is equal


def test_alias_branches_share_one_search_and_keep_their_own_rows():
    task, scoring = branch_task((0, 1), (2, 1))
    joined = run_batch(task, scoring, None)
    assert joined.shadow["searches"] == 1 and joined.shadow["branch_search"] == [0, 0]
    assert joined.shadow["branch_LL"][0] == joined.shadow["branch_LL"][1]  # one search: equal by construction
    families = [f for f in joined.release_alternatives if f["reason"] == PARENT_JOIN_ALTERNATIVES]
    assert len(families) == 1 and families[0]["status"] == SAME_K_EQUAL_LL
    panels = {panel_key(p) for p in families[0]["panels"]}
    alias = joined.rows.copy()
    alias[:, 1] = np.where(alias[:, 1] == 0, 2, alias[:, 1])  # the alias branch maps row 0 of block 1 to row 2
    assert panels == {panel_key(joined.rows), panel_key(canonical_rows(alias)[0])}
    assert panel_key(joined.rows) == min(panels)  # same count and switches: the content-smallest represents


def test_branches_with_different_views_are_searched_apart():
    task, scoring = branch_task((0, 1), (2, 1), (3, 1))
    joined = run_batch(task, scoring, None)
    assert joined.shadow["searches"] == 2 and joined.shadow["branch_search"] == [0, 0, 1]
    assert joined.shadow["combinations"] == 3


def test_tie_census_searches_every_branch():
    events = []
    task, scoring = branch_task((0, 1), (2, 1), census=events.append)
    joined = run_batch(task, scoring, None)
    assert joined.shadow["searches"] == 2 and joined.shadow["branch_search"] == [0, 1]


def test_branch_search_uses_called_probabilities_even_when_row_labels_alias():
    from haplotype_reconstruction.science.assembly.count_rule.geometry import RowGeometry
    from haplotype_reconstruction.science.assembly.hierarchy.batch import _input_blocks

    task, _ = branch_task((0, 1), (2, 1))
    middle = task.prepared[1]
    calls = middle.inference.copy()
    calls[1] = calls[0]
    calls[1, 0] = 1
    calls[3] = calls[0]
    calls[3, 1] = 0
    alt = np.where(calls == 1, 0.999, np.where(calls == 0, 0.001, 0.5))
    alt[0, 0], alt[2, 1] = 0.14, 0.86
    middle = replace(middle, alt_probability=alt, inference=calls, released=calls)
    keys = []
    for row, expected in [(0, (1,)), (2, (2,))]:
        branch = replace(
            task, branches=(), prepared=(task.prepared[0], middle, task.prepared[2]),
            components=(task.components[0], comp(1, 2, [[row], [1], [3]]), task.components[2]),
        ).stripped_for_transport()
        geometry = RowGeometry.from_panels(_input_blocks(branch))
        assert geometry.nearest_options(1, 0, (1, 2)) == expected
        keys.append(join_view(branch))
    assert keys[0] != keys[1]
