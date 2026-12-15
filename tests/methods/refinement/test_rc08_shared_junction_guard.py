"""RC08: the shared-junction guard's C_shared from traced switch events.

Hand-made events on K = 3 founders. Unordered states in upper-triangle order: 0 {0,0}, 1 {0,1}, 2 {0,2}, 3 {1,1},
4 {1,2}, 5 {2,2}. Founder 1 differs from founder 0 only at sites 2 and 7, so a 0 -> 1 transition placed anywhere in
3..7 has the evidence interval (2, 7] and one placed in 8..9 has (7, 10].
"""

import numpy as np
import pytest
from numba.typed import List

from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("rc08")

SITES = 10
HAPS = np.zeros((3, SITES), np.int16)
HAPS[1, [2, 7]] = 1
HAPS[2, :] = 1


@pytest.fixture(scope="module")
def window():
    syn = B.make_component(81, founders=3, blocks=2, sites=5, samples=3)  # every sample-site informative
    ws = B.workspace(syn)
    return ws, ws.windows.view(3)


def _first_second():
    from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs

    return unordered_pairs(3)


def _savings(window, per_sample_events, costs, saved, focal=0):
    from haplotype_reconstruction.science.assembly.refinement.guard import shared_savings

    _, win = window
    samples = sorted(per_sample_events)
    events = np.array([e for s in samples for e in per_sample_events[s]], np.int64).reshape(-1, 3)
    offsets = np.concatenate([[0], np.cumsum([len(per_sample_events[s]) for s in samples])]).astype(np.int64)
    first, second = _first_second()
    return shared_savings(
        np.array(samples, np.int64), offsets, events, np.asarray(costs, np.float64), np.asarray(saved, np.float64),
        focal, first, second, HAPS, win, SITES,
    )


def test_a_transition_shared_by_two_samples_is_uncredited(window):
    # Sample 0: 0 -> 1 at site 5 (state {0,2} -> {1,2}); sample 1: the same transition at site 4. Overlapping (2, 7].
    total = _savings(window, {0: [(5, 2, 4)], 1: [(4, 2, 4)]}, [9.0, 8.0], [20.0, 20.0])
    assert total == 17.0  # exact: sums of the given costs


def test_each_sample_is_capped_by_its_saved_cost(window):
    total = _savings(window, {0: [(5, 2, 4)], 1: [(4, 2, 4)]}, [9.0, 8.0], [20.0, 0.5])
    assert total == 9.5  # exact: min(saved, cost) per sample


def test_transitions_with_disjoint_evidence_intervals_are_not_shared(window):
    # Site 8 lies in (7, 10], which does not overlap (2, 7].
    assert _savings(window, {0: [(5, 2, 4)], 1: [(8, 2, 4)]}, [9.0, 8.0], [20.0, 20.0]) == 0.0


def test_an_excursion_of_the_founders_own_carrier_is_excluded(window):
    # Sample 0 leaves founder 0 at site 3 and rejoins it at site 6 (a paired excursion): not one-way, so sample 1's
    # matching transition finds no partner and nothing is uncredited.
    events = {0: [(3, 2, 4), (6, 4, 2)], 1: [(4, 2, 4)]}
    assert _savings(window, events, [9.0, 9.0, 8.0], [20.0, 20.0]) == 0.0


def test_transitions_not_touching_the_edited_founder_are_ignored(window):
    # 1 -> 2 transitions ({0,1} -> {0,2}) do not involve the focal founder 0.
    assert _savings(window, {0: [(5, 1, 2)], 1: [(4, 1, 2)]}, [9.0, 8.0], [20.0, 20.0]) == 0.0


def test_a_double_change_is_charged_per_shared_transition_of_its_better_pairing(window):
    # Sample 0 changes both homologues {0,0} -> {1,2} at site 5 (cost 2c = 18); its pairings are (0->1, 0->2) and
    # (0->2, 0->1). Sample 1 shares one 0 -> 1 transition: c = 9 for sample 0, never the whole 2c.
    total = _savings(window, {0: [(5, 0, 4)], 1: [(4, 2, 4)]}, [18.0, 8.0], [50.0, 50.0])
    assert total == 9.0 + 8.0  # exact


def test_removed_events_are_the_sorted_set_difference_with_old_costs():
    from haplotype_reconstruction.science.assembly.refinement.guard import removed_events_raw

    old = np.array([[7, 1, 3], [2, 0, 1], [7, 1, 3], [5, 2, 4]], np.int64)  # (7,1,3) twice: set semantics
    costs = np.array([1.0, 2.0, 1.0, 3.0])
    new = np.array([[5, 2, 4], [9, 0, 2]], np.int64)
    out, out_costs = removed_events_raw(old, old, len(old), new, len(new), costs)
    np.testing.assert_array_equal(out, [[2, 0, 1], [7, 1, 3]])
    np.testing.assert_array_equal(out_costs, [2.0, 1.0])  # exact copies


def test_events_are_canonicalised_to_the_leftmost_site_of_their_evidence_interval(window):
    from haplotype_reconstruction.science.assembly.refinement.guard import canonical_sites

    ws, win = window
    first, second = _first_second()
    events = np.array([[5, 2, 4], [4, 2, 4], [9, 2, 4]], np.int64)
    leaves = List([np.zeros((1, 5), np.int16), np.zeros((1, 5), np.int16)])
    out = canonical_sites(events, 3, 0, HAPS, leaves, win, ws.offsets, first, second, -1, 0, 0, np.zeros(0, np.int64), 0)
    # Sites 5 and 4 lie in (2, 7]: both move to 3, so the two tracebacks name one event; site 9 lies in (7, 10]: 8.
    np.testing.assert_array_equal(out[:, 0], [3, 3, 8])
    np.testing.assert_array_equal(out[:, 1:], events[:, 1:])
