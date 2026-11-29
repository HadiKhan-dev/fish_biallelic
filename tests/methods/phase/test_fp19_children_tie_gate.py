"""FP19: children-anchored painting-tie gate (B).

For an unlinked sample WITH children, inspects nearest finite orientation bins before and at/after each tie-only
cut; bridges iff both sides exist and reach set_posterior (inclusive). Non-tie breaks (withheld joins, pairing
breaks), linked samples, and gauge-only samples do not use this gate. Agreement retains any break either solve
keeps."""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.contracts.phase import PhaseRates, SampleRelease
from haplotype_reconstruction.science.phase.agreement import agreement
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from haplotype_reconstruction.science.phase.release import _bridged_ties, release_sample
from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp19")


def test_bridged_ties_boundary_equality_and_missing_side_rules():
    """Exact threshold equality (>= tau_s) bridges; missing finite witness on either side keeps the break."""
    tau = 0.999
    # Bins: 0=0.9995, 1=NaN, 2=0.999 (exact threshold), 3=NaN, 4=0.998 (below), 5=NaN
    orientation = np.array([0.9995, np.nan, 0.999, np.nan, 0.998, np.nan], dtype=np.float64)
    # Cut at 1: left=bin 0 (0.9995), right=bin 2 (0.999) -> min=0.999 >= 0.999 -> BRIDGED
    # Cut at 2: left=bin 0 (0.9995), right=bin 2 (0.999) -> BRIDGED (right side is at-or-after cut!)
    # Cut at 3: left=bin 2 (0.999), right=bin 4 (0.998) -> min=0.998 < 0.999 -> KEPT
    # Cut at 5: no finite bin at or after 5 -> KEPT
    # Cut at 0: no finite bin before 0 -> KEPT
    assert _bridged_ties((0, 1, 2, 3, 5), orientation, tau) == {1, 2}


def _parent_with_children_model(*, strong_child_right=True):
    """Unlinked parent 0 carrying (0, 1) on bins 0..2 and (2, 3) on bins 3..5; two children copy parent 0 so
    children anchor parent 0's orientation across the tie at bin 3 when strong_child_right=True."""
    S, B = 4, 6
    par = np.array([[-1, -1], [0, -1], [0, -1]], dtype=np.int64)
    E = np.full((3, S, S, B), -25.0)
    # Parent 0: (0, 1) on bins 0..2, (2, 3) on bins 3..5.
    for b in range(3):
        E[0, 0, 1, b] = E[0, 1, 0, b] = 0.0
    for b in range(3, B):
        E[0, 2, 3, b] = E[0, 3, 2, b] = 0.0
    # Child 1 copies parent homologue 0 throughout (0 -> 2 at bin 3, partner 1/3 doesn't matter, use partner 0/2).
    for b in range(3):
        E[1, 0, 0, b] = 0.0
        E[2, 1, 1, b] = 0.0
    if strong_child_right:
        # Both children strongly fix homologue 0 = label 2 and homologue 1 = label 3 after bin 3.
        for b in range(3, B):
            E[1, 2, 2, b] = 0.0
            E[2, 3, 3, b] = 0.0
    else:
        # After bin 3, children have flat emissions -> they give no orientation to parent 0 on bins 3..5!
        E[1, :, :, 3:] = 0.0
        E[2, :, :, 3:] = 0.0

    rates = PhaseRates(np.full(B - 1, 0.02), np.full(B - 1, 0.005), np.full(B - 1, 1e-4), np.full(B - 1, 0.3))
    model = fb.label_model(E, par, rates)
    model.X[0, 0] = [0, 0, 0, 2, 2, 2]
    model.X[0, 1] = [1, 1, 1, 3, 3, 3]
    model.V[1, 0] = 0
    model.X[1, 0] = [0, 0, 0, 2, 2, 2]
    model.X[1, 1] = [0, 0, 0, 2, 2, 2]
    model.V[2, 0] = 1
    model.X[2, 0] = [1, 1, 1, 3, 3, 3]
    model.X[2, 1] = [1, 1, 1, 3, 3, 3]
    return model


def test_children_anchored_gate_bridges_confident_tie_only_cuts_and_never_bridges_forced_non_ties():
    """Unlinked parent with children bridges a tie-only cut when children orient both sides, keeps it when
    orientation drops on one side, and NEVER bridges a non-tie break (withheld join)."""
    B, SITES = 6, 2
    site_bin = np.repeat(np.arange(B, dtype=np.int64), SITES)
    # Labels 0, 2 carry allele 0; labels 1, 3 carry allele 1 -> every bin is a heterozygous witness.
    alleles = np.repeat(np.array([[0] * B, [1] * B, [0] * B, [1] * B], dtype=np.int8), SITES, axis=1)
    gl = fb.het_gl(B * SITES)

    # Strong children on both sides: tie-only cut at bin 3 IS bridged.
    m_strong = _parent_with_children_model(strong_child_right=True)
    ctx_tie = fb.release_context(site_bin, alleles, gl, break_bins=(3,), tie_bins=(3,))
    rel_bridged = release_sample(m_strong, 0, ctx_tie)
    assert rel_bridged.set_breaks == ()

    # Same strong children, but bin 3 is a forced non-tie cut (e.g. withheld join -> NOT in tie_bins): NEVER bridged.
    ctx_join = fb.release_context(site_bin, alleles, gl, break_bins=(3,), tie_bins=())
    rel_join = release_sample(m_strong, 0, ctx_join)
    assert rel_join.set_breaks == (3,)

    # Weak children on right side: orientation certainty drops to ~0.5 on bins 3..5 -> tie cut is KEPT.
    m_weak = _parent_with_children_model(strong_child_right=False)
    rel_kept = release_sample(m_weak, 0, ctx_tie)
    assert rel_kept.set_breaks == (3,)


def test_linked_and_gauge_samples_do_not_use_children_tie_gate():
    """A linked sample (even with children) and a gauge-only sample (no children) never bridge breaks through
    the children-anchored gate."""
    B, SITES = 6, 2
    site_bin = np.repeat(np.arange(B, dtype=np.int64), SITES)
    alleles = np.repeat(np.array([[0] * B, [1] * B, [0] * B, [1] * B], dtype=np.int8), SITES, axis=1)
    gl = fb.het_gl(B * SITES)

    # Gauge-only sample (no parents, no children), constant pair (0, 1) -> orientation certainty is ~1 on both sides,
    # yet tie_bins=(3,) must NOT be bridged because gauge samples do not use the children tie gate.
    E_g = fb.pair_emissions([(0, 1)] * B, 4)[None]
    rates = PhaseRates(np.full(B - 1, 0.02), np.full(B - 1, 0.005), np.full(B - 1, 1e-4), np.full(B - 1, 0.3))
    m_gauge = fb.label_model(E_g, [[-1, -1]], rates)
    m_gauge.X[0, 0], m_gauge.X[0, 1] = 0, 1
    ctx = fb.release_context(site_bin, alleles, gl, break_bins=(3,), tie_bins=(3,))
    rel_gauge = release_sample(m_gauge, 0, ctx)
    assert 3 in rel_gauge.set_breaks

    # Linked sample with a child (0 -> 1 -> 2): sample 1 is linked (anchored_by_parent=True) and has child 2 ->
    # explicit break_bins=(3,) is NOT bridged even if passed in tie_bins.
    E_l = np.broadcast_to(E_g, (3, 4, 4, B)).copy()
    m_linked = fb.label_model(E_l, [[-1, -1], [0, -1], [1, -1]], rates)
    for n in range(3):
        m_linked.X[n, 0], m_linked.X[n, 1] = 0, 1
    m_linked.V[1, 0] = 0
    m_linked.V[2, 0] = 0
    rel_linked = release_sample(m_linked, 1, ctx)
    assert rel_linked.set_breaks == (3,)


def test_agreement_retains_tie_break_if_either_solve_keeps_it():
    """Each solve decides the tie gate independently; agreement keeps any break that either solve retains."""
    site_bin = np.repeat(np.arange(4, dtype=np.int64), 2)
    calls = np.tile(np.array([[0, 1]], dtype=np.int8), (8, 1))
    und = np.zeros(8, dtype=bool)
    bridged = SampleRelease(calls, und, (), None, None)
    kept = SampleRelease(calls, und, (2,), None, None)

    assert agreement(bridged, kept, site_bin).set_starts.tolist() == [4]
    assert agreement(kept, bridged, site_bin).set_starts.tolist() == [4]
    assert agreement(bridged, bridged, site_bin).set_starts.tolist() == []
