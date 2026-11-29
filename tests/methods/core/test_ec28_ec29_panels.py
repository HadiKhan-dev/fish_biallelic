"""Method-unit tests for core panel contracts and founder-component materialisation (docs/methods/core.md).

Covers:
- ec28: LocalPanel type, read-only boundaries, and unknown_copy_mass derived view.
- ec29: PreparedPanel digest, FounderComponent/ComponentPanel materialisation, shared latent alleles vs
  released calls, span-by-span relabelling, and duplicate partner-change detection.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.panels import (
    SITE_FOUNDER_FIELDS,
    SPAN_FOUNDER_FIELDS,
    CountCall,
    CountStepDecision,
    FounderComponent,
    LocalPanel,
    PartnerChange,
    PreparedPanel,
    materialise,
    materialise_one,
    partner_changes,
    relabel_rows,
    unknown_copy_mass,
)

pytestmark = pytest.mark.method_unit("ec28", "ec29")


def _make_prepared_panel(
    rng: np.random.Generator,
    block: int,
    site_start: int,
    n_rows: int = 4,
    n_sites: int = 10,
    pos_offset: int = 1000,
) -> PreparedPanel:
    positions = pos_offset + np.cumsum(rng.integers(10, 100, size=n_sites)).astype(np.int64)
    kept = rng.random(n_sites) > 0.2
    kept[0] = True
    inference = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(n_rows, n_sites), p=[0.25, 0.375, 0.375])
    inference[:, ~kept] = -1
    released = inference.copy()
    # Add completion fills at some kept sites where inference == -1.
    fill_mask = (inference < 0) & kept[None, :] & (rng.random((n_rows, n_sites)) < 0.6)
    released[fill_mask] = rng.integers(0, 2, size=int(fill_mask.sum()), dtype=np.int8)
    # Also allow an occasional released call at a non-kept site (carried from local selection, not a fill).
    if not kept.all():
        not_kept_site = int(np.flatnonzero(~kept)[0])
        released[0, not_kept_site] = 1
    alt_probability = rng.uniform(0.05, 0.95, size=(n_rows, n_sites))
    alt_probability[released < 0] = 0.5
    support = rng.uniform(0.0, 10.0, size=(n_rows, n_sites))
    return PreparedPanel(
        block=block,
        site_start=site_start,
        positions=positions,
        kept=kept,
        released=released,
        inference=inference,
        alt_probability=alt_probability,
        support=support,
    )


# ---------------------------------------------------------------------------------------------
# ec28: Local panel type and unknown-copy mass
# ---------------------------------------------------------------------------------------------


def test_ec28_local_panel_immutability_and_properties(rng):
    n_founders, n_sites, n_samples = 4, 12, 8
    positions = np.arange(100, 100 + n_sites * 50, 50, dtype=np.int64)
    kept = np.ones(n_sites, dtype=bool)
    kept[-2:] = False
    calls = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(n_founders, n_sites))
    calls[:, ~kept] = -1
    alt_prob = rng.uniform(0.0, 1.0, size=(n_founders, n_sites))
    alt_prob[:, ~kept] = 0.5
    support = rng.uniform(0.0, 5.0, size=(n_founders, n_sites))
    support[:, ~kept] = 0.0
    has_depth = np.array([True, True, False, True, True, False, True, True], dtype=bool)
    unknown_slots = np.array([0, 1, 2, 2, 0, 2, 1, 0], dtype=np.int8)
    mass = unknown_copy_mass(unknown_slots, has_depth)

    panel = LocalPanel(
        block=3,
        site_start=600,
        positions=positions,
        kept=kept,
        calls=calls,
        alt_probability=alt_prob,
        support=support,
        has_depth=has_depth,
        unknown_slots=unknown_slots,
        unknown_mass=mass,
    )

    assert panel.founders == n_founders
    assert panel.sites == n_sites
    # Stored directly from unknown_copy_mass; exact float equality holds by construction.
    assert panel.unknown_mass == mass
    with pytest.raises(FrozenInstanceError):
        panel.block = 4  # type: ignore[misc]
    for name in ("positions", "kept", "calls", "alt_probability", "support", "has_depth", "unknown_slots"):
        assert not getattr(panel, name).flags.writeable


def test_ec28_unknown_copy_mass_formula_and_invariants(rng):
    # Closed-form check: samples without depth (even with unknown_slots=2) are excluded from numerator and denominator.
    has_depth = np.array([True, False, True, True, False], dtype=bool)
    slots = np.array([1, 2, 2, 0, 2], dtype=np.int8)
    expected = (1 + 2 + 0) / (2 * 3)
    # Simple ratio of small integers; float64 rounding is O(1e-16).
    np.testing.assert_allclose(unknown_copy_mass(slots, has_depth), expected, rtol=1e-9, atol=1e-10)

    # Zero-depth boundary: returns exactly 0.0 without division by zero.
    no_depth = np.zeros(5, dtype=bool)
    assert unknown_copy_mass(np.full(5, 2, dtype=np.int8), no_depth) == 0.0
    assert unknown_copy_mass(np.zeros(0, dtype=np.int8), np.zeros(0, dtype=bool)) == 0.0

    # Permutation invariance, [0, 1] bounds, and monotonicity across random cohorts.
    for _ in range(10):
        n = int(rng.integers(3, 30))
        depth_mask = rng.random(n) > 0.25
        u = rng.integers(0, 3, size=n, dtype=np.int8)
        m = unknown_copy_mass(u, depth_mask)
        assert 0.0 <= m <= 1.0

        perm = rng.permutation(n)
        # Summation order can differ at last bit; 1e-14 is far above float64 rounding.
        np.testing.assert_allclose(unknown_copy_mass(u[perm], depth_mask[perm]), m, rtol=1e-9, atol=1e-10)

        raised = np.minimum(u + 1, 2).astype(np.int8)
        assert unknown_copy_mass(raised, depth_mask) >= m


# ---------------------------------------------------------------------------------------------
# ec29: PreparedPanel digest, materialisation, relabelling, shared latent alleles
# ---------------------------------------------------------------------------------------------


def test_ec29_prepared_panel_filled_and_digest_contract(rng):
    panel = _make_prepared_panel(rng, block=0, site_start=0, n_rows=4, n_sites=15)

    # Every array field is read-only.
    for name in ("positions", "kept", "released", "inference", "alt_probability", "support"):
        assert not getattr(panel, name).flags.writeable

    # filled marks exactly kept sites where released >= 0 and inference < 0.
    expected_filled = (panel.released >= 0) & (panel.inference < 0) & panel.kept[None, :]
    assert np.array_equal(panel.filled, expected_filled)
    assert not panel.filled[:, ~panel.kept].any()

    base = panel.digest
    # Fields outside join/refinement content (block, alt_probability, support) must NOT change the digest.
    assert replace(panel, block=99).digest == base
    assert replace(panel, alt_probability=np.full_like(panel.alt_probability, 0.5)).digest == base
    assert replace(panel, support=np.zeros_like(panel.support)).digest == base

    # Every bound field (site_start, positions, kept, released, inference) MUST change the digest.
    assert replace(panel, site_start=panel.site_start + 1).digest != base

    pos2 = panel.positions.copy()
    pos2[0] += 1
    assert replace(panel, positions=pos2).digest != base

    kept2 = panel.kept.copy()
    kept2[0] = not kept2[0]
    assert replace(panel, kept=kept2).digest != base

    rel2 = panel.released.copy()
    rel2[0, 0] = np.int8(1 - rel2[0, 0]) if rel2[0, 0] >= 0 else np.int8(0)
    assert replace(panel, released=rel2).digest != base

    inf2 = panel.inference.copy()
    inf2[0, 0] = np.int8(1 - inf2[0, 0]) if inf2[0, 0] >= 0 else np.int8(0)
    assert replace(panel, inference=inf2).digest != base


def test_ec29_materialise_and_shared_latent_alleles(rng):
    # Three prepared panels with a non-contiguous site_start gap between panel 1 and panel 2.
    p0 = _make_prepared_panel(rng, block=0, site_start=0, n_rows=3, n_sites=6, pos_offset=100)
    p1 = _make_prepared_panel(rng, block=1, site_start=6, n_rows=4, n_sites=8, pos_offset=2000)
    p2 = _make_prepared_panel(rng, block=3, site_start=25, n_rows=3, n_sites=5, pos_offset=5000)
    prepared = (p0, p1, p2)

    # Founder 0 and founder 2 copy the same local row in panel 1 (shared latent allele), distinct in panel 0 and 2.
    rows = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], dtype=np.int32)
    decision = CountStepDecision(
        kind="deletion", founders=3, accept_larger=True, skipped_by_bound=False, margin=1.5, band=(0.8, 2.2), ambiguous=False
    )
    call = CountCall(founders=3, founders_before=3, ambiguous=False, decisions=(decision,))
    comp = FounderComponent(start=0, stop=3, rows=rows, break_before="insufficient_joint_informative_samples", count_call=call)

    assert comp.founders == 3
    assert comp.blocks == 3
    assert not comp.rows.flags.writeable

    mat = materialise_one(0, comp, prepared)
    mats = materialise((comp,), prepared)
    assert len(mats) == 1
    assert np.array_equal(mats[0].released, mat.released)

    # Offsets, counts, and contig site_indices reflect the gap before panel 2.
    assert np.array_equal(mat.atomic_offsets, np.array([0, 6, 14], dtype=np.int64))
    assert np.array_equal(mat.atomic_counts, np.array([6, 8, 5], dtype=np.int64))
    assert np.array_equal(mat.atomic_site_starts, np.array([0, 6, 25], dtype=np.int64))
    assert mat.site_start == 0
    expected_indices = np.concatenate([np.arange(0, 6), np.arange(6, 14), np.arange(25, 30)]).astype(np.int64)
    assert np.array_equal(mat.site_indices(), expected_indices)
    assert mat.break_before == "insufficient_joint_informative_samples"
    assert mat.break_after is None
    assert mat.count_call == call

    # Released and inference stay distinct views matching each panel's gathered rows.
    for b, (panel, start, stop) in enumerate(zip(prepared, (0, 6, 14), (6, 14, 19), strict=True)):
        for f in range(3):
            r = rows[f, b]
            assert np.array_equal(mat.released[f, start:stop], panel.released[r])
            assert np.array_equal(mat.inference[f, start:stop], panel.inference[r])
            # Exact copies from prepared panel arrays.
            assert np.array_equal(mat.alt_probability[f, start:stop], panel.alt_probability[r])
            assert np.array_equal(mat.support[f, start:stop], panel.support[r])

    # source_rows identifies shared latent alleles at every site of span 1 and nowhere else.
    src = mat.source_rows
    assert np.array_equal(src[0, 6:14], src[2, 6:14])
    assert not np.any(src[0, :6] == src[2, :6])
    assert not np.any(src[0, 14:] == src[2, 14:])


@pytest.mark.parametrize("k_founders", [2, 8, 30])
def test_ec29_relabel_rows_roundtrip_and_k_scaling(rng, k_founders):
    n_spans = 4
    panels = tuple(
        _make_prepared_panel(rng, block=b, site_start=b * 5, n_rows=k_founders, n_sites=5, pos_offset=1000 * (b + 1))
        for b in range(n_spans)
    )
    rows = np.column_stack([rng.permutation(k_founders) for _ in range(n_spans)]).astype(np.int32)
    comp = FounderComponent(start=0, stop=n_spans, rows=rows, break_after="unresolved_beam_materialization")
    panel = materialise_one(0, comp, panels)

    row_maps = np.vstack([rng.permutation(k_founders) for _ in range(n_spans)])
    relabelled = relabel_rows(panel, row_maps)

    # Non-founder fields are untouched.
    assert np.array_equal(relabelled.positions, panel.positions)
    assert np.array_equal(relabelled.kept, panel.kept)
    assert np.array_equal(relabelled.atomic_offsets, panel.atomic_offsets)
    assert np.array_equal(relabelled.atomic_site_starts, panel.atomic_site_starts)
    assert relabelled.break_after == panel.break_after

    # Per-span check against definition: new founder k in span a carries old founder row_maps[a, k].
    offsets = np.append(panel.atomic_offsets, len(panel.positions))
    for a in range(n_spans):
        lo, hi = int(offsets[a]), int(offsets[a + 1])
        for name in SITE_FOUNDER_FIELDS:
            assert np.array_equal(getattr(relabelled, name)[:, lo:hi], getattr(panel, name)[row_maps[a], lo:hi])
        for name in SPAN_FOUNDER_FIELDS:
            assert np.array_equal(getattr(relabelled, name)[:, a], getattr(panel, name)[row_maps[a], a])

    # Composing with the inverse permutation per span restores every field exactly.
    inv_maps = np.argsort(row_maps, axis=1)
    restored = relabel_rows(relabelled, inv_maps)
    for name in SITE_FOUNDER_FIELDS + SPAN_FOUNDER_FIELDS:
        assert np.array_equal(getattr(restored, name), getattr(panel, name))


def test_ec29_partner_changes_order_and_validation():
    # Block 0: founders (0, 1) share row 0; (2, 3) share row 1.
    # Block 1: founders (0, 2) share row 5; (1, 3) share row 6 -> all 4 founders switch to disjoint partners.
    # Block 2: founders (0, 2, 3) share row 7; founder 1 is singleton row 8 ->
    #   founders 0 & 2 still share with each other (overlapping -> NOT a change);
    #   founder 1 has no right partner (empty -> NOT a change);
    #   founder 3 had partner (1,), now has partners (0, 2) (disjoint -> change!).
    rows = np.array(
        [
            [0, 5, 7],
            [0, 6, 8],
            [1, 5, 7],
            [1, 6, 7],
        ],
        dtype=np.int32,
    )
    changes = partner_changes(rows)
    expected = (
        PartnerChange(row=0, block=1, left_local_row=0, right_local_row=5, left_partners=(1,), right_partners=(2,)),
        PartnerChange(row=1, block=1, left_local_row=0, right_local_row=6, left_partners=(0,), right_partners=(3,)),
        PartnerChange(row=2, block=1, left_local_row=1, right_local_row=5, left_partners=(3,), right_partners=(0,)),
        PartnerChange(row=3, block=1, left_local_row=1, right_local_row=6, left_partners=(2,), right_partners=(1,)),
        PartnerChange(row=3, block=2, left_local_row=6, right_local_row=7, left_partners=(1,), right_partners=(0, 2)),
    )
    assert changes == expected

    with pytest.raises(ValueError, match="matrix"):
        partner_changes(np.array([0, 1, 2], dtype=np.int32))
