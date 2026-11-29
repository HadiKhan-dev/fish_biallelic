"""FP12: per-sample forced-break assembly and break counters.

Unions painting ties, withheld joins and ambiguous pairing boundaries from both solves; propagates pairing
boundaries to the parent and all its children; tracks tie-only cuts separately so the child-anchored gate can
bridge only those; counts overlapping break reasons in phase_contig without double-counting withheld joins."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from haplotype_reconstruction.science.phase.component import _forced_breaks, phase_contig
from haplotype_reconstruction.science.phase.inputs import edge_rates
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp12")


def test_forced_breaks_unions_both_solves_propagates_pairings_and_isolates_tie_cuts(rng):
    """Verify exact union of ties, withheld joins and pairing ambiguity from both solves, propagation of pairing
    breaks to parent and children, and separation of tie-only cuts."""
    # Pedigree: 0 (unlinked parent), 1 (child of 0), 2 (unlinked switcher), 3 (unlinked switcher)
    pedigree = ((-1, -1), (0, -1), (-1, -1), (-1, -1))
    B, S = 6, 4
    inputs, _ = fb.component(rng, K=3, bins=B, sites_per_bin=3, pedigree=pedigree)
    params = PhaseParameters(junction_min_samples=2, junction_pin_nats=10.0)
    rates = edge_rates(inputs.painting, inputs.genetic_map, params)
    E = np.zeros((4, S, S, B), dtype=np.float64)
    par = np.asarray(pedigree, dtype=np.int64)

    default = fb.label_model(E, par, rates, params, reverse=False)
    mirror = fb.label_model(E, par, rates, params, reverse=True)

    # Set up distinct junction candidates in each solve so both solves contribute withheld joins for sample 0:
    # Default solve: samples 2 & 3 switch 0 <-> 1 at bin 2; sample 0 carries {0, 1} across bin 2 -> withheld[0] has 2.
    for m in (default, mirror):
        m.X[:, :, :] = 2
        m.X[0, 0, :], m.X[0, 1, :] = 0, 1
        m.X[1, 0, :], m.X[1, 1, :] = 0, 2
        m.V[1, 0, :] = 0
    default.X[2, 0, :2], default.X[2, 0, 2:] = 0, 1
    default.X[3, 0, :2], default.X[3, 0, 2:] = 1, 0
    # Mirror solve: samples 2 & 3 switch 0 <-> 1 at bin 4; sample 0 carries {0, 1} across bin 4 -> withheld[0] has 4.
    mirror.X[2, 0, :4], mirror.X[2, 0, 4:] = 0, 1
    mirror.X[3, 0, :4], mirror.X[3, 0, 4:] = 1, 0

    # Ambiguous pairing for parent 0 at bin 3 in mirror solve (gain > -pairing_odds): must propagate to parent 0 & child 1.
    mirror.pairings = [(0, 3, -1.0)]
    # Also include a non-internal edge 0 to check it is filtered from break_bins.
    default.pairings = [(0, 0, -0.5)]

    # Painting ties for sample 0 at bins 1, 2, 3 (site index before bin b is 3*b - 1).
    positions = inputs.observations.positions
    bin_edges = inputs.painting.bins.edges
    painting_ties = {
        0: np.array([2, 5, 8], dtype=np.int64),  # positions[i+1] lands in bins 1, 2, 3
        1: np.array([2], dtype=np.int64),        # sample 1 is linked -> gets no free-sample painting ties
        2: np.empty(0, dtype=np.int64),
        3: np.empty(0, dtype=np.int64),
    }

    _, withheld, pairing, break_bins, tie_cuts = _forced_breaks(
        inputs, (default, mirror), par, bin_edges, painting_ties
    )

    # Union of withheld joins from both solves.
    assert withheld == {0: [2, 4]}
    # Ambiguous pairing propagated to both parent 0 and child 1.
    assert 3 in pairing[0] and 3 in pairing[1]
    # Sample 0: ties {1, 2, 3} | joins {2, 4} | pairs {3} -> break_bins = (1, 2, 3, 4); tie-only cut = (1,).
    assert break_bins[0] == (1, 2, 3, 4)
    assert tie_cuts[0] == (1,)
    # Child 1: no free-sample ties, receives propagated pairing break 3 only.
    assert break_bins[1] == (3,)
    assert tie_cuts[1] == ()


def test_phase_contig_break_counters_do_not_double_count_overlapping_tie_and_join(rng):
    """When a painting tie overlaps a withheld join at the same bin for a sample, tie_breaks counts the tie and
    withheld_joins counts only joins - tie_bins (no double counting)."""
    # Pedigree: 4 unlinked samples. Sample 0 carries (0, 1) across bin 3 with a painting tie at bin 3;
    # samples 1 and 2 switch 0 -> 1 at bin 3 -> creates a junction candidate (3, 0, 1) withheld for sample 0
    # AND for sample 3 (which also carries (0, 1) across bin 3, without a painting tie!).
    pedigree = ((-1, -1), (-1, -1), (-1, -1), (-1, -1))
    B = 6
    truth = np.zeros((4, 2, B), dtype=np.int64)
    # Sample 0: (0, 1) throughout (in truth/GLs), but painting chunk has a double swap at bin 3 -> painting tie at bin 3.
    truth[0, 0, :], truth[0, 1, :] = 0, 1
    # Samples 1 & 2: free tracks switching 0 -> 1 at bin 3 (with distinct partner 2).
    truth[1, 0, :3], truth[1, 0, 3:] = 0, 1
    truth[1, 1, :] = 2
    truth[2, 0, :3], truth[2, 0, 3:] = 1, 0
    truth[2, 1, :] = 2
    # Sample 3: (0, 1) throughout, no painting tie.
    truth[3, 0, :], truth[3, 1, :] = 0, 1

    inputs, _ = fb.component(rng, K=3, bins=B, sites_per_bin=6, pedigree=pedigree, truth=truth)
    # Give sample 0 a swapped painting track at bin 3 so painting records a tie boundary at bin 3 (direct == crossed).
    mids = inputs.painting.member_ids.copy()
    mids[0, 0, 3:], mids[0, 1, 3:] = mids[0, 1, 3:].copy(), mids[0, 0, 3:].copy()
    labels = inputs.painting.labels.copy()
    labels[0, 0, 3:], labels[0, 1, 3:] = labels[0, 1, 3:].copy(), labels[0, 0, 3:].copy()
    painted = dataclasses.replace(inputs.painting, member_ids=mids, labels=labels, classes=labels.copy())
    inputs = dataclasses.replace(inputs, painting=painted)

    params = PhaseParameters(junction_min_samples=2)
    phased = phase_contig(
        inputs.contig,
        inputs.observations.sample_ids,
        inputs.observations.positions,
        (inputs,),
        params,
        inputs.pedigree,
    )
    # Sample 0 has tie at bin 3 AND withheld join at bin 3 -> counts in tie_breaks (1), NOT again in withheld_joins.
    # Sample 3 has withheld join at bin 3 only (no tie) -> counts in withheld_joins (1).
    assert phased.diagnostics.tie_breaks == 1
    assert phased.diagnostics.withheld_joins == 1
