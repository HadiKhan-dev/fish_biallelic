"""FP05: pedigree order (ancestry depths, acyclicity, ancestors before descendants, the solve's explicit index
convention within a depth), children lists sorted by encoded track index and descendant lists by pedigree rank."""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.contracts.pedigree import ParentEdges
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.stages.phase.boundaries import validate_parent_edges
from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp05")

# Deliberately unsorted: children before parents in index order, a grandchild, half sibs and a two-parent child.
PEDIGREE = [[3, 5], [-1, -1], [1, -1], [-1, -1], [2, 0], [-1, -1], [3, -1]]


def _model(rng, reverse):
    S, B = 3, 4
    return fb.label_model(fb.symmetric_emissions(rng, len(PEDIGREE), S, B), PEDIGREE, fb.random_rates(rng, B), reverse=reverse)


def _descendants(par, n):
    out, stack = set(), [n]
    while stack:
        u = stack.pop()
        for c in range(len(par)):
            if u in par[c] and c not in out:
                out.add(c)
                stack.append(c)
    return out


@pytest.mark.parametrize("reverse", [False, True])
def test_order_visits_ancestors_first_and_uses_the_explicit_index_convention_within_a_depth(rng, reverse):
    model = _model(rng, reverse)
    depth = fb.depths(PEDIGREE)
    assert depth.tolist() == [1, 0, 1, 0, 2, 0, 1]
    expected = sorted(range(len(PEDIGREE)), key=lambda i: (depth[i], -i if reverse else i))
    assert model.order.tolist() == expected
    np.testing.assert_array_equal(model.rank[model.order], np.arange(len(PEDIGREE)))
    for c, (p0, p1) in enumerate(PEDIGREE):
        for p in (p0, p1):
            if p >= 0:
                assert model.rank[p] < model.rank[c]


@pytest.mark.parametrize("reverse", [False, True])
def test_children_by_encoded_track_and_descendants_by_rank(rng, reverse):
    model = _model(rng, reverse)
    for n in range(len(PEDIGREE)):
        assert model.child_tracks[n].tolist() == fb.children_tracks(PEDIGREE, n)
        desc = _descendants(PEDIGREE, n)
        assert model.desc[n].tolist() == sorted(desc, key=lambda i: model.rank[i])
        assert model.affected[n].tolist() == [n] + model.desc[n].tolist()
    assert model.child_tracks[3].tolist() == [0, 12]  # 2 * child + slot: sample 0 slot 0 and sample 6 slot 0


def test_release_descendant_order_is_depth_then_ascending_index_in_both_conventions(rng):
    first, mirror = _model(rng, False), _model(rng, True)
    depth = fb.depths(PEDIGREE)
    for n in range(len(PEDIGREE)):
        expected = sorted(_descendants(PEDIGREE, n), key=lambda i: (depth[i], i))
        assert first.release_desc[n].tolist() == expected
        assert mirror.release_desc[n].tolist() == expected
    # the search's descendant order differs between the conventions where a depth holds several descendants
    assert first.desc[3].tolist() != mirror.desc[3].tolist()


def test_a_directed_cycle_is_refused(rng):
    with pytest.raises(InvariantError):
        fb.label_model(fb.symmetric_emissions(rng, 3, 2, 3), [[2, -1], [0, -1], [1, -1]], fb.random_rates(rng, 3))


def _edges(n, rows):
    rows = sorted(rows, key=lambda r: (r[1], r[2]))
    return ParentEdges(
        tuple(f"s{i}" for i in range(n)),
        np.asarray([r[0] for r in rows], dtype=np.int64),
        np.asarray([r[1] for r in rows], dtype=np.int64),
        np.asarray([r[2] for r in rows], dtype=np.int64),
        np.zeros(n, dtype=np.int64),
        np.full(n, 2, dtype=np.int64),
    )


def test_released_edges_pass_the_stage_boundary():
    validate_parent_edges(_edges(4, [(0, 2, 0), (1, 2, 1), (2, 3, 0)]))


@pytest.mark.parametrize(
    "rows",
    [
        [(0, 1, 0), (1, 2, 0), (2, 0, 0)],  # a directed cycle
        [(1, 1, 0)],  # a self edge
        [(0, 2, 0), (1, 2, 0)],  # two parents in one slot
        [(0, 2, 2)],  # a slot outside {0, 1}
        [(5, 2, 0)],  # a parent outside the sample axis
    ],
)
def test_invalid_parent_edges_are_refused_at_the_stage_boundary(rows):
    with pytest.raises(InvariantError):
        validate_parent_edges(_edges(4, rows))
