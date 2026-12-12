"""FP10: identity junction candidates and withheld joins (pin test).

Tests distinct switching-sample counting, exclusion of copied-homologue switches, inclusion of not-a-copy switches,
pinning flanks bounded by Morgan/site flank parameters and parental label changes,
free-partner alternative max, inclusive junction_pin_nats threshold, unaffected-flank passing, non-pinning by
children, and union across both solves."""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.science.phase.junctions import (
    JunctionInputs,
    homologue_pinned,
    junction_candidates,
    withheld_joins,
)
from haplotype_reconstruction.science.phase.parameters import PhaseParameters

pytestmark = pytest.mark.method_unit("fp10")


def _inputs(X, V, E, par, config=None, *, bin_dm=0.01, bin_bp=200_000.0, bin_sites=500):
    X = np.asarray(X, dtype=np.int64)
    B = X.shape[2]
    dm = np.full(max(0, B - 1), bin_dm, dtype=np.float64) if np.ndim(bin_dm) == 0 else np.asarray(bin_dm, dtype=np.float64)
    centers = (
        np.arange(B, dtype=np.float64) * float(bin_bp)
        if np.ndim(bin_bp) == 0
        else np.asarray(bin_bp, dtype=np.float64)
    )
    sites = (
        np.full(B, int(bin_sites), dtype=np.int64)
        if np.ndim(bin_sites) == 0
        else np.asarray(bin_sites, dtype=np.int64)
    )
    return JunctionInputs(
        X,
        np.asarray(V, dtype=np.int8),
        np.asarray(E, dtype=np.float64),
        np.asarray(par, dtype=np.int64),
        PhaseParameters() if config is None else config,
        dm,
        centers,
        sites,
    )


def test_junction_candidates_counts_distinct_free_or_not_copy_samples_and_sorts_descending():
    """One sample switching on both tracks counts once; copied switches are excluded; not-a-copy switches count;
    sorting is (count, edge, min_label, max_label) descending."""
    N, S, B = 5, 4, 5
    X = np.zeros((N, 2, B), dtype=np.int64)
    V = np.full((N, 2, B), -1, dtype=np.int8)
    par = np.full((N, 2), -1, dtype=np.int64)
    E = np.zeros((N, S, S, B), dtype=np.float64)

    # Edge 2, pair (0, 1): sample 0 switches on BOTH tracks (counts once); sample 1 is linked and copied (excluded).
    X[0, 0, :2], X[0, 0, 2:] = 0, 1
    X[0, 1, :2], X[0, 1, 2:] = 1, 0
    par[1, 0] = 0
    V[1, 0, :] = 0  # copied throughout: switch at edge 2 is NOT counted
    X[1, 0, :2], X[1, 0, 2:] = 0, 1
    X[1, 1, :] = 2

    # Edge 3, pair (1, 2): sample 2 (free) and sample 3 (linked, enters not-a-copy V=2 at bin 3) -> 2 distinct samples.
    X[2, 0, :3], X[2, 0, 3:] = 1, 2
    X[2, 1, :] = 3
    par[3, 0] = 0
    V[3, 0, :3], V[3, 0, 3:] = 0, 2  # not-a-copy at j=3 -> counted
    X[3, 0, :3], X[3, 0, 3:] = 2, 1
    X[3, 1, :] = 3

    # Edge 4, pair (0, 2): sample 2 and sample 4 (free) -> 2 distinct samples (same count as edge 3, later edge -> first).
    X[2, 1, 4:] = 0
    X[2, 1, :4] = 2
    X[4, 0, :4], X[4, 0, 4:] = 0, 2
    X[4, 1, :] = 3

    # Wait: sample 2 switched on track 1 at edge 4 (2->0) and sample 4 switched on track 0 at edge 4 (0->2).
    # Sample 0 at edge 2 has count 1 < junction_min_samples=2 -> excluded.
    cands = junction_candidates(_inputs(X, V, E, par, PhaseParameters(junction_min_samples=2)))
    assert cands == [(2, 4, 0, 2), (2, 3, 1, 2)]


def test_withheld_joins_pinning_inclusive_threshold_and_free_partner():
    """A child carrying {0, 1} across edge j is pinned iff it copies the same parental homologue on both sides
    and the parent's own reads beat EVERY partner with the swapped label by >= junction_pin_nats on each flank."""
    N, S, B = 2, 4, 6
    j = 3
    # Parent 0 carries (0, 2) throughout (homologue 0 carries 0, partner is 2; does not carry {0, 1}).
    # Child 1 carries (0, 1) throughout, with slot 0 copying parent 0 homologue 0.
    X = np.zeros((N, 2, B), dtype=np.int64)
    X[0, 0, :] = 0
    X[0, 1, :] = 2
    X[1, 0, :] = 0
    X[1, 1, :] = 1
    par = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    V = np.full((N, 2, B), -1, dtype=np.int8)
    V[1, 0, :] = 0
    cands = [(2, j, 0, 1)]
    cfg = PhaseParameters(junction_pin_nats=6.0, junction_pin_morgans=0.01, junction_pin_min_sites=100)

    # 2 bins per flank (bins 1,2 and 3,4 at 0.01 M/edge, 500 sites/bin): exact LLR = 3.0 per bin -> 6.0 per flank!
    E = np.full((N, S, S, B), -3.0)
    E[0, 0, 2, :] = E[0, 2, 0, :] = 0.0
    state = _inputs(X, V, E, par, cfg, bin_dm=0.01, bin_sites=500)
    assert homologue_pinned(state, 0, 0, j, 0, 1) is True
    assert withheld_joins(state, cands) == {}

    # Just below threshold (5.9 < 6.0) -> withheld.
    E_low = E.copy()
    E_low[0, 1, 2, 3] = -2.9  # flank [3, 4] has (0 - (-2.9)) + (0 - (-3.0)) = 5.9 < 6.0
    E_low[0, 2, 1, 3] = -2.9
    state_low = _inputs(X, V, E_low, par, cfg, bin_dm=0.01, bin_sites=500)
    assert homologue_pinned(state_low, 0, 0, j, 0, 1) is False
    assert withheld_joins(state_low, cands) == {1: [j]}

    # Free-partner check: partner w=3 (not y=2) explains (1, 3) almost as well as (0, 2) -> NOT pinned!
    E_free = E.copy()
    E_free[0, 1, 3, 4] = -0.5
    E_free[0, 3, 1, 4] = -0.5
    state_free = _inputs(X, V, E_free, par, cfg, bin_dm=0.01, bin_sites=500)
    assert homologue_pinned(state_free, 0, 0, j, 0, 1) is False
    assert withheld_joins(state_free, cands) == {1: [j]}


def test_pinning_flank_scales_by_morgans_and_stops_at_parental_label_change():
    """Window spans junction_pin_morgans (and sparse site floor), stopping at any parental label change."""
    N, S, B = 2, 4, 8
    j = 4
    X = np.zeros((N, 2, B), dtype=np.int64)
    X[0, 0, :] = 0
    X[0, 1, :] = 2
    X[1, 0, :] = 0
    X[1, 1, :] = 1
    par = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    V = np.full((N, 2, B), -1, dtype=np.int8)
    V[1, 0, :] = 0

    # Each bin contributes 2.5 nats. Threshold is 8.0 -> needs 4 bins (10.0 nats), fails with 2 bins (5.0 nats).
    E = np.full((N, S, S, B), -2.5)
    E[0, 0, 2, :] = E[0, 2, 0, :] = 0.0
    cfg = PhaseParameters(junction_pin_nats=8.0, junction_pin_morgans=0.015, junction_pin_min_sites=100)

    # bin_dm=0.01 M/edge -> only 2 bins (step 0: 0 M, step 1: 0.01 M; step 2: 0.02 M > 0.015) -> 5.0 < 8.0 (not pinned).
    assert homologue_pinned(_inputs(X, V, E, par, cfg, bin_dm=0.01, bin_sites=500), 0, 0, j, 0, 1) is False
    # bin_dm=0.005 M/edge -> 4 bins (0, 0.005, 0.010, 0.015 M) -> 10.0 >= 8.0 (pinned).
    assert homologue_pinned(_inputs(X, V, E, par, cfg, bin_dm=0.005, bin_sites=500), 0, 0, j, 0, 1) is True

    # Parental partner label changes at bin 6 (on right flank) -> only bins 4 and 5 count (5.0 < 8.0 -> not pinned).
    X_change = X.copy()
    X_change[0, 1, 6:] = 3
    E_change = E.copy()
    E_change[0, 0, 3, 6:] = E_change[0, 3, 0, 6:] = 0.0
    assert homologue_pinned(_inputs(X_change, V, E_change, par, cfg, bin_dm=0.005, bin_sites=500), 0, 0, j, 0, 1) is False


def test_parent_carrying_both_labels_unaffected_flank_crossover_and_children_cannot_pin():
    """Checks: (1) parent carrying {a, b} is never pinned; (2) crossover (V changes across j) is not pinned;
    (3) flank with neither a nor b passes; (4) children never pin an unlinked parent."""
    N, S, B = 3, 4, 6
    j = 3
    par = np.array([[-1, -1], [0, -1], [0, -1]], dtype=np.int64)
    cands = [(2, j, 0, 1)]
    cfg = PhaseParameters(junction_pin_nats=5.0, junction_pin_morgans=0.01, junction_pin_min_sites=100)

    # Case 1 & 4: unlinked parent 0 carries {0, 1} with huge emissions; children 1 & 2 copy it -> parent 0 is NOT
    # pinned by its children, and child 1 (carrying {0, 1}) is NOT pinned because parent 0 carries {0, 1}.
    X = np.zeros((N, 2, B), dtype=np.int64)
    X[0, 0, :], X[0, 1, :] = 0, 1
    X[1, 0, :], X[1, 1, :] = 0, 1
    X[2, 0, :], X[2, 1, :] = 0, 2
    V = np.full((N, 2, B), -1, dtype=np.int8)
    V[1, 0, :] = 0
    V[2, 0, :] = 0
    E = np.full((N, S, S, B), -50.0)
    E[0, 0, 1, :] = E[0, 1, 0, :] = 0.0
    E[1, 0, 1, :] = E[1, 1, 0, :] = 0.0
    E[2, 0, 2, :] = E[2, 2, 0, :] = 0.0
    state = _inputs(X, V, E, par, cfg)
    assert withheld_joins(state, cands) == {0: [j], 1: [j]}

    # Case 2: parent 0 carries (0, 2) (pinning), but child 1 switches copied parental homologue (V: 0 -> 1) at j.
    X2 = X.copy()
    X2[0, 0, :], X2[0, 1, :] = 0, 2
    X2[1, 0, :], X2[1, 1, :] = 0, 1
    V2 = V.copy()
    V2[1, 0, :j], V2[1, 0, j:] = 0, 1
    E2 = np.full((N, S, S, B), -20.0)
    E2[0, 0, 2, :] = E2[0, 2, 0, :] = 0.0
    assert withheld_joins(_inputs(X2, V2, E2, par, cfg), cands) == {1: [j]}

    # Case 3: parent 0 carries (3, 2) on left flank (unaffected by {0, 1}) and (0, 2) pinned on right flank -> passes.
    X3 = X2.copy()
    X3[0, 0, :j] = 3
    V3 = V.copy()
    V3[1, 0, :] = 0
    E3 = np.full((N, S, S, B), -20.0)
    E3[0, 3, 2, :j] = E3[0, 2, 3, :j] = 0.0
    E3[0, 0, 2, j:] = E3[0, 2, 0, j:] = 0.0
    assert homologue_pinned(_inputs(X3, V3, E3, par, cfg), 0, 0, j, 0, 1) is True
    assert withheld_joins(_inputs(X3, V3, E3, par, cfg), cands) == {}
