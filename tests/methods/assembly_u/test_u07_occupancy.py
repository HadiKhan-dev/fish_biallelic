"""u07: unknown-mass veto, occupancy gate and prepared-panel construction.

Spec (docs/methods/assembly.md#u07 and the occupancy module): the unknown-mass veto and unverifiable single-founder
panels come first; then the abundant route (sum of squared carrier probabilities above its band around 8 and at
least 5 carriers at >= 0.8; a sum inside the band is not abundant); otherwise the best atomic neighbour by
qualifying samples then continuity score, tied neighbours with different sample sets abstaining; rare-continuity
fills are released only where a qualifying sample is focal-informative; released fills are a subset of the
candidates; completion fills only kept sites.
"""

import numpy as np
import pytest

from haplotype_reconstruction.contracts.panels import LocalPanel
from haplotype_reconstruction.science.assembly.completion.crossfit import CarrierProfiles
from haplotype_reconstruction.science.assembly.completion.links import BoundaryLink
from haplotype_reconstruction.science.assembly.completion.occupancy import occupancy_gate
from haplotype_reconstruction.science.assembly.completion.parameters import CompletionParameters, OccupancyParameters
from haplotype_reconstruction.science.assembly.completion.run import complete
from haplotype_reconstruction.science.assembly.evidence import AssemblyEvidence

pytestmark = pytest.mark.method_unit("u07")

RULE = OccupancyParameters()
N, L = 24, 6


def profile(carriers, informative=None):
    carriers = np.asarray(carriers, dtype=np.float64)
    informative = np.ones(len(carriers), bool) if informative is None else np.asarray(informative, bool)
    return CarrierProfiles(2 * carriers, carriers, informative, np.where(informative, 4, 0).astype(np.int64))


def carriers(columns):
    """float64[N, K] carrier probabilities, column k from columns[k] = {sample: probability}."""
    out = np.zeros((N, len(columns)))
    for k, column in enumerate(columns):
        for sample, value in column.items():
            out[sample, k] = value
    return out


def link(pairs, informative=None):
    informative = np.ones(N, bool) if informative is None else informative
    return BoundaryLink(informative, np.asarray(pairs, np.int64).reshape(-1, 2))


def gate(profiles, links=(), veto=None, focal=None, candidates=None, rule=RULE):
    candidates = candidates or [np.ones((p.carrier_probability.shape[1], L), bool) for p in profiles]
    focal = focal or [np.ones((N, L), bool) for _ in profiles]
    veto = [False] * len(profiles) if veto is None else veto
    return occupancy_gate(candidates, tuple(profiles), focal, tuple(links), rule, veto)


def reasons(result):
    return dict(result.reason_counts)


def test_unknown_mass_veto_precedes_every_route():
    abundant = profile(carriers([{s: 0.99 for s in range(N)}, {}]))
    result = gate([abundant], veto=[True])
    assert not result.released[0].any()
    assert reasons(result) == {"discovery_wildcard_panel_underfit": 2}
    single = profile(carriers([{s: 0.99 for s in range(N)}]))
    assert reasons(gate([single], veto=[True])) == {"discovery_wildcard_panel_underfit": 1}


def test_single_founder_panel_is_unverifiable():
    single = profile(carriers([{s: 0.99 for s in range(N)}]))
    result = gate([single])
    assert not result.released[0].any()
    assert reasons(result) == {"single_founder_panel_underfit_unverifiable": 1}


def test_abundant_row_releases_all_its_candidates():
    p = profile(carriers([{s: 0.95 for s in range(10)}, {}]))  # sum of squares 9.025, ten carriers >= 0.8
    candidates = [np.array([[True, False, True, True, False, True], [True] * L])]
    result = gate([p], candidates=candidates)
    assert result.released[0][0].tolist() == candidates[0][0].tolist()
    assert not result.released[0][1].any()
    assert reasons(result)["abundant_occupancy"] == 1


@pytest.mark.parametrize("count, abundant", [(8, False), (9, True)])
def test_saturated_sum_on_the_threshold_is_not_abundant(count, abundant):
    # carrier probability exactly 1.0: the sum of squares equals the integer count; 8 sits on the threshold
    p = profile(carriers([{s: 1.0 for s in range(count)}, {}]))
    result = gate([p])
    assert bool(result.released[0][0].any()) is abundant
    if not abundant:
        assert reasons(result)["no_atomic_identifiable_neighbor"] == 2


def test_abundant_route_needs_enough_high_confidence_carriers():
    many_moderate = {s: 0.6 for s in range(4, N)}
    many_moderate.update({s: 1.0 for s in range(4)})  # sum 4 + 20 x 0.36 = 11.2 > 8, only 4 carriers >= 0.8
    result = gate([profile(carriers([many_moderate, {}]))])
    assert not result.released[0].any()


def test_uninformative_samples_do_not_count_toward_occupancy():
    informative = np.zeros(N, bool)
    informative[:4] = True
    p = profile(carriers([{s: 0.99 for s in range(N)}, {}]), informative)
    assert not gate([p]).released[0].any()


def rare_pair(local, neighbour, samples):
    """Block 0 row 0 linked to block 1 row 0; ``samples`` carry both rows with the given probabilities."""
    left = profile(carriers([{s: local for s in samples}, {s: 0.3 for s in range(N)}]))
    right = profile(carriers([{s: neighbour for s in samples}, {s: 0.3 for s in range(N)}]))
    return [left, right], [link([[0, 0]])]


def test_rare_continuity_releases_where_a_qualifying_sample_is_focal():
    profiles, links = rare_pair(0.95, 0.9, [3, 7])
    focal = [np.zeros((N, L), bool), np.ones((N, L), bool)]
    focal[0][3, [0, 1]] = True
    focal[0][7, [4]] = True
    focal[0][11, [5]] = True  # not a qualifying sample
    result = gate(profiles, links, focal=focal)
    assert result.released[0][0].tolist() == [True, True, False, False, True, False]
    assert result.rare_without_focal_observation == 3
    assert result.released[1][0].all()  # the neighbour's own row qualifies through the same link
    assert reasons(result)["rare_atomic_same_sample_continuity"] == 2


# With the default thresholds the product rule (0.72) equals the product of the two probability minima (0.9 x 0.8),
# so the same-sample continuity reason is exercised with a stricter product threshold.
STRICT_PRODUCT = OccupancyParameters(minimum_same_sample_continuity=0.8)


@pytest.mark.parametrize(
    "local, neighbour, samples, rule, reason",
    [
        (0.95, 0.9, [3], RULE, "insufficient_rare_continuity_samples"),
        (0.9, 0.85, [3, 7], STRICT_PRODUCT, "insufficient_same_sample_continuity"),
        (0.95, 0.7, [3, 7], RULE, "insufficient_neighbor_carrier_probability"),
        (0.85, 0.95, [3, 7], RULE, "insufficient_local_carrier_probability"),
    ],
)
def test_rare_continuity_abstention_reasons(local, neighbour, samples, rule, reason):
    profiles, links = rare_pair(local, neighbour, samples)
    result = gate(profiles, links, rule=rule)
    assert not result.released[0][0].any()
    assert reasons(result)[reason] >= 1


def tied_neighbours(second_samples):
    """Block 1 row 0 linked to block 0 row 0 and block 2 row 0 with equal continuity scores."""
    middle = profile(carriers([{s: 0.95 for s in (2, 5, 9, 12)}, {s: 0.3 for s in range(N)}]))
    left = profile(carriers([{s: 0.9 for s in (2, 5)}, {s: 0.3 for s in range(N)}]))
    right = profile(carriers([{s: 0.9 for s in second_samples}, {s: 0.3 for s in range(N)}]))
    return [left, middle, right], [link([[0, 0]]), link([[0, 0]])]


def test_tied_neighbours_with_different_samples_abstain():
    profiles, links = tied_neighbours((9, 12))
    result = gate(profiles, links)
    assert not result.released[1][0].any()
    assert reasons(result)["ambiguous_tied_atomic_neighbors"] == 1


def test_tied_neighbours_with_the_same_samples_release():
    profiles, links = tied_neighbours((2, 5))
    result = gate(profiles, links)
    assert result.released[1][0].all()


def test_released_fills_are_a_subset_of_the_candidates(rng):
    profiles = [profile(rng.random((N, 3)) ** 0.3) for _ in range(3)]
    candidates = [rng.random((3, L)) < 0.5 for _ in range(3)]
    links = [link([[0, 1], [2, 2]]), link([[1, 0]])]
    focal = [rng.random((N, L)) < 0.5 for _ in range(3)]
    result = occupancy_gate(candidates, tuple(profiles), focal, tuple(links), RULE, [False] * 3)
    for released, candidate in zip(result.released, candidates, strict=True):
        assert not np.any(released & ~candidate)
    assert sum(count for _, count in result.reason_counts) == 9
    assert [reason for reason, _ in result.reason_counts] == sorted(reason for reason, _ in result.reason_counts)


# ---------------------------------------------------------------- prepared panels through the whole completion


def _completion_inputs(rng, *, veto_block=None):
    founders, sites, n, blocks = 3, 100, 45, 2
    truth = rng.integers(0, 2, size=(founders, blocks * sites)).astype(np.int8)
    for f in range(founders):
        truth[f, f::founders] = 1 - truth[(f + 1) % founders, f::founders]
    pairs = [(a, b) for a in range(founders) for b in range(a, founders)]
    states = np.arange(n) % len(pairs)
    dosage = np.array([truth[pairs[s][0]] + truth[pairs[s][1]] for s in states])
    gl = np.full((n, blocks * sites, 3), 0.015)
    np.put_along_axis(gl, dosage[..., None], 0.97, axis=2)
    observed = np.ones((n, blocks * sites), bool)
    loo = np.full((n, blocks * sites, 2), 1.0 / 3.0, np.float32)
    evidence = AssemblyEvidence.from_likelihoods(np.arange(blocks * sites, dtype=np.int64) * 10, gl, observed,
                                                 np.ones(blocks * sites, bool), "id", cohort=None, loo=loo,
                                                 outlier_rate=0.01)
    panels = []
    for b in range(blocks):
        span = slice(b * sites, (b + 1) * sites)
        calls = truth[:, span].copy()
        kept = np.ones(sites, bool)
        calls[2, 10] = -1  # a kept unresolved allele
        calls[1, 20] = -1  # an unresolved allele at a site that is not a discovery site
        kept[20] = False
        slots = np.zeros(n, np.int8)
        if veto_block == b:
            slots[0] = 1
        panels.append(
            LocalPanel(b, b * sites, np.arange(sites, dtype=np.int64) * 10 + b * sites * 10, kept, calls,
                       np.where(calls >= 0, calls, 0.5).astype(np.float64), np.ones((founders, sites)),
                       np.ones(n, bool), slots, float(slots.sum()) / (2 * n))
        )
    return panels, evidence, truth


def test_completion_releases_kept_fills_into_prepared_panels(rng):
    panels, evidence, truth = _completion_inputs(rng)
    prepared, summary = complete(panels, evidence, CompletionParameters())
    assert summary.released_fills.tolist() == [1, 1]
    assert np.all(summary.released_fills <= summary.candidate_fills)
    for b, (panel, out) in enumerate(zip(panels, prepared, strict=True)):
        assert out.released[2, 10] == truth[2, b * 100 + 10]
        assert out.released[1, 20] == -1  # never filled off the discovery sites
        expected_change = np.zeros((3, 100), bool)
        expected_change[2, 10] = True
        assert np.array_equal(out.released != panel.calls, expected_change)
        # the inference snapshot keeps the pre-fill calls, with non-discovery sites unknown
        expected_inference = panel.calls.copy()
        expected_inference[:, ~panel.kept] = -1
        assert np.array_equal(out.inference, expected_inference)
        assert abs(out.alt_probability[2, 10] - truth[2, b * 100 + 10]) < 0.01
        assert np.array_equal(np.delete(out.alt_probability.ravel(), 2 * 100 + 10),
                              np.delete(panel.alt_probability.ravel(), 2 * 100 + 10))


def test_unknown_mass_veto_blocks_every_fill_of_its_block(rng):
    panels, evidence, _ = _completion_inputs(rng, veto_block=1)
    prepared, summary = complete(panels, evidence, CompletionParameters())
    assert summary.unknown_mass_veto.tolist() == [False, True]
    assert summary.released_fills.tolist() == [1, 0]
    assert np.array_equal(prepared[1].released, panels[1].calls)
