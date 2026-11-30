"""Carry release family decisions across tail exchanges and painting permutations."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal, assert_equal

from haplotype_reconstruction.contracts.assembly import ReleaseAxes
from haplotype_reconstruction.contracts.panels import FounderComponent, materialise, relabel_rows
from haplotype_reconstruction.contracts.payload import to_payload
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.science.assembly.release import release_founders
from haplotype_reconstruction.stages.release.compute import _tail_release_source
from tests.methods.assembly_u._builders import prepared_chain

pytestmark = pytest.mark.method_unit("u16")


def _paths(*rows):
    return np.array([list(row) for row in rows], dtype=np.int32)


def _origin(rows, cut, a, b):
    origin = np.tile(np.arange(len(rows), dtype=np.int32)[:, None], (1, rows.shape[1]))
    origin[[a, b], cut:] = origin[[b, a], cut:]
    return origin


def _family(selected, *alternatives, **options):
    return dict(start=0, stop=selected.shape[1], reason="equal_F", panels=(selected, *alternatives)) | options


def _release(family, origin=None, **sources):
    source = family["panels"][0]
    blocks = source.shape[1]
    positions = np.arange(10, 20 * blocks + 10, 10, dtype=np.int64)
    offsets = np.arange(0, 2 * blocks, 2, dtype=np.int64)
    # Two sites distinguish all three prepared rows. Carry calls in final refit row order.
    catalogue = np.array([[0, 0], [1, 1], [0, 1]], dtype=np.int8)
    rows = source if origin is None else source[origin, np.arange(blocks)]
    calls = catalogue[rows].reshape(len(rows), -1)
    if origin is not None:
        sources = dict(
            source_components=(FounderComponent(0, blocks, source),), source_rows=(source,), source_origin=(origin,)
        )
    return release_founders(
        (ReleaseAxes(0, blocks, rows, offsets),),
        ((positions, calls),),
        (family,),
        nominal_components=(FounderComponent(0, blocks, rows),),
        prepared_alleles=(catalogue,) * blocks,
        **sources,
    )


def _cuts(release):
    return tuple(segment.block_stop for segment in release.segments[:-1])


def _calls_by_displayed_row(segment):
    return segment.calls[np.argsort(segment.source_founder_rows)]


def _vetoes_by_displayed_row(segment):
    return tuple(sorted(segment.source_founder_rows[row] for row in segment.r5_withheld_rows))


def test_tail_carries_multiplicity_masks_and_vetoes_without_relinking_family_members():
    selected = _paths("0000", "1111")
    family = _family(selected, _paths("2000", "1112", "0011"))
    origin = _origin(selected, 2, 0, 1)
    source, final = _release(family), _release(family, origin)

    assert _cuts(source) == _cuts(final) == (1, 2, 3)
    assert source.founder_continuity_breaks == final.founder_continuity_breaks == 3
    assert source.assembly_ambiguous_alleles == final.assembly_ambiguous_alleles == 4
    assert source.assembly_continuation_unverified_records == final.assembly_continuation_unverified_records == 0
    assert tuple(segment.ambiguity for segment in final.segments) == tuple(
        segment.ambiguity for segment in source.segments
    )
    original_calls = [_calls_by_displayed_row(segment) for segment in source.segments]
    final_calls = [_calls_by_displayed_row(segment) for segment in final.segments]
    assert_array_equal(np.concatenate(original_calls, axis=1), [[0, 0, -1, -1, 0, 0, 0, 0],
                                                               [1, 1, 1, 1, -1, -1, 1, 1]])
    assert_array_equal(np.concatenate(final_calls, axis=1), [[0, 0, -1, -1, -1, -1, 1, 1],
                                                            [1, 1, 1, 1, 0, 0, 0, 0]])
    for b, (before, after) in enumerate(zip(original_calls, final_calls, strict=True)):
        assert_array_equal(after, before[origin[:, b]])
    assert tuple(map(_vetoes_by_displayed_row, source.segments)) == ((), (0,), (1,), ())
    assert tuple(map(_vetoes_by_displayed_row, final.segments)) == ((), (0,), (0,), ())


def test_tail_preserves_equal_f_continuity_cuts_and_intervals():
    selected = _paths("01110", "11001", "10100")
    family = _family(selected, _paths("11100", "01000", "10111"))
    source, final = _release(family), _release(family, _origin(selected, 2, 1, 2))

    assert _cuts(source) == _cuts(final) == (2, 4)
    assert tuple(segment.ambiguity for segment in final.segments) == tuple(
        segment.ambiguity for segment in source.segments
    )
    assert {
        (record["kind"], record["block_start"], record["block_stop"], tuple(record["uncertainty_interval"]))
        for segment in final.segments
        for record in segment.ambiguity
    } == {("continuity_ambiguity", 2, 2, (40, 50)), ("continuity_ambiguity", 4, 4, (80, 90))}
    assert final.assembly_ambiguous_alleles == final.assembly_continuation_unverified_records == 0


@pytest.mark.parametrize(
    ("alternative", "before", "after", "vetoes"),
    [
        pytest.param(("0020", "1111"), [[0, -1], [1, 1]], [[1, 1], [0, -1]], (1,), id="equal-count-anchors"),
        pytest.param(
            ("0000", "1121", "2002"), [[0, 0], [-1, -1]], [[-1, -1], [0, 0]], (0,), id="unequal-count-shared-path"
        ),
    ],
)
def test_tail_carries_terminal_masks_from_the_source_row(alternative, before, after, vetoes):
    selected = _paths("0000", "1111")
    family = _family(selected, _paths(*alternative))
    source, final = _release(family), _release(family, _origin(selected, 1, 0, 1))
    assert _cuts(source) == _cuts(final)
    (original,) = [segment for segment in source.segments if segment.block_start == 2]
    (exchanged,) = [segment for segment in final.segments if segment.block_start == 2]
    assert original.block_stop == exchanged.block_stop == 3
    assert_array_equal(_calls_by_displayed_row(original), before)
    assert_array_equal(_calls_by_displayed_row(exchanged), after)
    assert _vetoes_by_displayed_row(original) == tuple(1 - row for row in vetoes)
    assert _vetoes_by_displayed_row(exchanged) == vetoes


def test_tail_preserves_the_evaluated_overflow_prior_and_carries_its_mask():
    selected = _paths("0000", "1111")
    family = _family(
        selected,
        _paths("0020", "1111"),
        _paths("0000", "1211"),
        reason="unresolved_joint_budget",
        unresolved_search=True,
        representative_prior="minimum_switches",
        minimum_switches=(5, 5, 6),
    )
    source, final = _release(family), _release(family, _origin(selected, 1, 0, 1))

    assert _cuts(source) == _cuts(final) == (2, 3)
    assert source.assembly_ambiguous_alleles == final.assembly_ambiguous_alleles == 1
    original, exchanged = source.segments[1], final.segments[1]
    assert original.continuation_unverified == exchanged.continuation_unverified
    info = exchanged.continuation_unverified[0]["overflow_release"]
    assert info["continuity_cuts"] == [2, 3]
    assert info["prior_evaluation"] == dict(
        prior="minimum_switches", evaluated_panels=3, eligible_panels=2, exact_minimum_switches=5,
        status="evaluated_prior_tie",
    )
    assert_array_equal(_calls_by_displayed_row(exchanged), [[1, 1], [0, -1]])
    assert _vetoes_by_displayed_row(exchanged) == (1,)


def test_tail_origin_composes_with_painting_and_checks_refit_rows():
    before = _paths("0012", "1120", "2201")
    origin = _origin(before, 1, 0, 1)
    row_maps = np.array([[1, 0, 2], [2, 0, 1], [0, 2, 1], [1, 2, 0]], dtype=np.int64)
    component = FounderComponent(0, 4, before[origin, np.arange(4)])
    prepared = prepared_chain([[[0, 0], [1, 1], [0, 1]]] * 4)
    (painted,) = materialise((component,), prepared)
    painted = relabel_rows(painted, row_maps)
    axes = ReleaseAxes(painted.start, painted.stop, painted.rows, painted.atomic_offsets)
    source, displayed, carried = _tail_release_source(component, axes, origin, row_maps)

    assert_array_equal(source.rows, before)
    assert_array_equal(displayed, [[1, 2, 1, 0], [0, 0, 0, 1], [2, 1, 2, 2]])
    brute = np.array([
        [np.flatnonzero(displayed[:, b] == allele).item() for b, allele in enumerate(row)]
        for row in painted.rows
    ])
    assert_array_equal(carried, brute)
    source, displayed, carried = _tail_release_source(component, replace(axes, rows=component.rows), origin, None)
    assert_array_equal(source.rows, before)
    assert_array_equal(displayed, before)
    assert_array_equal(carried, origin)
    with pytest.raises(InvariantError, match="refit rows disagree"):
        _tail_release_source(component, replace(axes, rows=axes.rows[::-1]), origin, row_maps)
    # A single stored map row must not broadcast over the whole component.
    constant_maps = np.broadcast_to(row_maps[:1], row_maps.shape)
    constant_axes = replace(axes, rows=component.rows[constant_maps.T, np.arange(4)])
    with pytest.raises(InvariantError, match="refit rows disagree"):
        _tail_release_source(component, constant_axes, origin, row_maps[:1])


def test_release_without_an_origin_map_matches_the_original_call():
    selected = _paths("0000", "1111")
    family = _family(selected, _paths("0020", "1111"))
    original = _release(family)
    for absent in (None, (None,)):
        explicit = _release(family, source_components=absent, source_rows=absent, source_origin=absent)
        assert_equal(to_payload(explicit), to_payload(original))
