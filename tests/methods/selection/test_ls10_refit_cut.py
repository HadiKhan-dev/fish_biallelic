"""LS10: refit admission cut, whole tie classes and whole-class limits per kind (docs/methods/selection.md#ls10).

Spec: chained decision classes per proposal kind; complete classes are admitted, in class order, until at least the
target (refits_per_kind), a class that would take the total past the hard cap (refits_per_kind_cap) being left out
whole (overflow); a leading oversized class can leave a kind with no refits; every admitted start is refitted with its
own frequencies; no trial means the climb stops.
"""

import numpy as np
import pytest

import selection_ls_builders as B
from haplotype_reconstruction.core.ties import tie_classes
from haplotype_reconstruction.science.selection.fit import fit_fixed
from haplotype_reconstruction.science.selection.parameters import PathSearchParameters
from haplotype_reconstruction.science.selection.search import search_panel, tied_cut

pytestmark = pytest.mark.method_unit("ls10")


def _reference_cut(values, quantum, limit, cap):
    """Whole classes of the chained (single-linkage, gap > quantum separates) sorted values, best first."""
    ordered = sorted(values, reverse=True)
    sizes, size = [], 1
    for previous, value in zip(ordered, ordered[1:]):
        if previous - value <= quantum:
            size += 1
        else:
            sizes.append(size)
            size = 1
    sizes.append(size)
    if len(values) <= limit:
        return len(values), False
    take = 0
    for size in sizes:
        if take >= limit:
            break
        if take + size > cap:
            return take, True
        take += size
    return take, False


Q = 2.0**-10


@pytest.mark.parametrize(
    "values, limit, cap, expected",
    [
        ([5.0, 4.0, 3.0], 8, 16, (3, False)),  # fewer proposals than the target: all
        ([9, 8, 7, 6, 5, 4, 3, 2, 1, 0], 8, 16, (8, False)),  # singletons up to the target
        ([9, 8, 7, 6, 5, 4, 3, 2.0, 2.0 - Q / 2, 2.0 - Q, 1], 8, 16, (10, False)),  # a class crossing the target joins whole
        ([9, 8, 7] + [5.0 - i * Q / 2 for i in range(14)] + [0], 8, 16, (3, True)),  # 3 + 14 > 16: left out whole
        ([5.0 - i * Q / 2 for i in range(20)], 8, 16, (0, True)),  # a leading oversized class: no refit of this kind
        ([9, 8, 7] + [5.0 - i * Q / 2 for i in range(13)] + [0], 8, 16, (16, False)),  # exactly at the cap: admitted
    ],
)
def test_tied_cut_admits_whole_classes(values, limit, cap, expected):
    classes = tie_classes(values, Q, descending=True)
    assert tied_cut(classes, limit, cap) == expected
    assert _reference_cut(values, Q, limit, cap) == expected


@pytest.mark.parametrize("seed", range(4))
def test_tied_cut_agrees_with_reference_on_random_values(seed):
    rng = np.random.default_rng(seed)
    values = list(np.round(rng.normal(0, 3 * Q, size=40) / (Q / 4)) * (Q / 4))  # dense values with many chains
    classes = tie_classes(values, Q, descending=True)
    for limit, cap in [(8, 16), (4, 6), (1, 1)]:
        assert tied_cut(classes, limit, cap) == _reference_cut(values, Q, limit, cap)


def test_no_trial_stops_the_climb():
    """A singleton panel with an empty bank has no drop, merge or add: the search stops with no round traced."""
    rng = np.random.default_rng(3)
    founder = rng.integers(0, 2, size=10)
    d = B.simulate_block(rng, founders=founder[None, :], copies=np.zeros((12, 2), np.int64), depth=3.0)
    prepared = B.prepared(d["gl"], d["observed"], B.intervals(rng, 10))
    config = PathSearchParameters()
    outcome = search_panel(founder[None, :], np.empty((0, 10), np.int64), prepared, config, reverse=False)
    assert outcome.trace == () and not outcome.round_backstop
    start_fit = fit_fixed(founder[None, :], None, prepared, config)
    np.testing.assert_array_equal(outcome.fit.panel, start_fit.panel)
    np.testing.assert_allclose(outcome.selection_objective, start_fit.objective, rtol=1e-9)
