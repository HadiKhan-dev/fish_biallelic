"""Regression tests for ADV_UPSTREAM fixes in selection (bank mixed row keys, rounds consensus reverse)."""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.selection import PathFit, PathRelease
from haplotype_reconstruction.science.selection import bank, rounds
from haplotype_reconstruction.science.selection.parameters import SEARCH_MAX_STARTS, PathReleaseParameters
from haplotype_reconstruction.science.selection.search import SearchOutcome


def test_cap_bank_rows_mixed_binary_and_nonbinary_no_false_novel_and_zero_cap():
    # L = 1 exposes packbits([1]) == b"\x80" != int8([1]).tobytes() == b"\x01".
    prio = [np.array([[1]], dtype=np.int64)]
    extra = [np.array([[1], [0], [2]], dtype=np.int64)]
    # cap = 2 leaves room = 1: row [1] is already in prio, so [0] (not duplicate [1]) must win.
    got, capped = bank._cap_bank_rows(prio, extra, cap=2, length=1, reverse=False)
    assert capped is True
    assert_array_equal(got, np.array([[0], [1]], dtype=np.int64))

    # Multi-column case where extra contains a non-binary value alongside a binary duplicate of prio.
    prio3 = [np.array([[0, 1, 0], [1, 1, 0]], dtype=np.int64)]
    extra3 = [np.array([[0, 0, 1], [0, 1, 0], [0, 2, 0], [1, 0, 0]], dtype=np.int64)]
    got3, capped3 = bank._cap_bank_rows(prio3, extra3, cap=4, length=3, reverse=False)
    assert capped3 is True
    assert len(got3) == 4
    rows_set = {tuple(r.tolist()) for r in got3}
    assert rows_set == {(0, 0, 1), (0, 1, 0), (0, 2, 0), (1, 1, 0)}

    # Reverse direction with non-binary prio and binary extra.
    got_nb, capped_nb = bank._cap_bank_rows(
        [np.array([[0, 1], [2, 0]], dtype=np.int64)],
        [np.array([[0, 1], [1, 0]], dtype=np.int64)],
        cap=3,
        length=2,
        reverse=False,
    )
    assert capped_nb is False
    assert {tuple(r.tolist()) for r in got_nb} == {(0, 1), (1, 0), (2, 0)}

    # cap = 0 with reverse=True must return 0 rows (not prio[-0:] == prio).
    empty_rev, cap_rev = bank._cap_bank_rows(prio3, [], cap=0, length=3, reverse=True)
    assert cap_rev is True and empty_rev.shape == (0, 3)


def test_complete_proposals_mixed_binary_and_nonbinary_row_keys():
    # Binary original + proposal containing a non-binary allele (2) alongside a binary duplicate of original.
    orig = np.array([[0, 1, 0], [1, 0, 0]], dtype=np.int64)
    # Row 0 completes to two equidistant donors: [0, 1, 1] and [1, 0, 1] (both binary).
    # Row 1 carries allele 2 so proposal is non-binary; orig_keys, donors, and base_keys must all share int8 encoding.
    prop_a = np.array([[-1, 1, 0], [0, 2, 1]], dtype=np.int64)
    prop_b = np.array([[-1, -1, 0], [0, 1, 0]], dtype=np.int64)
    # Also ensure generator input is accepted cleanly.
    sources, bank_rows, missing, overflow = bank.complete_proposals(orig, (p for p in (prop_a, prop_b)), variant_cap=8)
    assert missing == 3
    assert overflow == 0
    bank_set = {tuple(r.tolist()) for r in bank_rows}
    assert (0, 1, 0) in bank_set
    assert (1, 0, 0) in bank_set
    assert (0, 2, 1) in bank_set
    # No duplicate binary rows should appear in bank_rows.
    assert len(bank_set) == len(bank_rows)
    assert len(sources) >= 2

    # Non-binary original_latent (e.g. containing -1 or 2) with binary donor row.
    orig_nb = np.array([[0, 1, 0], [2, 0, 1]], dtype=np.int64)
    prop_bin = np.array([[0, 1, 0], [1, 1, 1]], dtype=np.int64)
    _, bank_nb, _, _ = bank.complete_proposals(orig_nb, (prop_bin,), variant_cap=8)
    assert {tuple(r.tolist()) for r in bank_nb} == {(0, 1, 0), (1, 1, 1), (2, 0, 1)}


def test_consensus_panel_with_witness_respects_reverse_conventions(monkeypatch):
    length = 8
    n_alt = SEARCH_MAX_STARTS + 6
    panels = []
    for i in range(n_alt):
        row = np.array([(i >> b) & 1 for b in range(length - 1, -1, -1)], dtype=np.int64)
        panels.append(row[None, :])
    outcomes = [
        SearchOutcome(
            fit=PathFit(
                panel=p,
                frequencies=np.array([1.0]),
                allele_probability=np.where(p == 1, 0.95, 0.05),
                occupancy=np.ones(p.shape, dtype=np.float64),
                log_likelihood=-1.0,
                objective=-1.0,
                converged=True,
                termination="conditional_fixed_point",
            ),
            selection_objective=-1.0,
            trace=(),
            search_start="start",
            round_backstop=False,
            context_founders=None,
            free_rows=1,
            input_key="",
            work=(),
        )
        for p in panels
    ]
    stub_rel = PathRelease(
        np.zeros((1, length), dtype=np.int8),
        np.full((1, length), 0.95),
        np.full((1, length), 3.0),
        0.0,
        np.ones(1, dtype=bool),
        np.zeros(1, dtype=np.int8),
        0.0,
    )
    seen_fwd: list[bytes] = []
    seen_rev: list[bytes] = []

    def make_spy(bucket: list[bytes]):
        def spy_release(fit_obj, *_a, **_kw):
            bucket.append(fit_obj.panel.tobytes())
            return stub_rel

        return spy_release

    mid_out = outcomes[SEARCH_MAX_STARTS // 2]
    task = rounds.BlockTask(
        index=0,
        block=0,
        site_start=0,
        positions=np.arange(length, dtype=np.int64),
        kept=np.ones(length, dtype=bool),
        columns=np.arange(length, dtype=np.int64),
        intervals=np.full(length - 1, 0.01),
        latent=mid_out.fit.panel,
        proposals=(),
        founders=None,
        incumbent=None,
        incumbent_release=None,
        memo=None,
        keep_memo=False,
    )
    ordered_bytes = [o.fit.panel.tobytes() for o in sorted(outcomes, key=lambda o: o.fit.panel.tobytes())]

    monkeypatch.setattr(rounds, "release", make_spy(seen_fwd))
    rounds._consensus_panel_with_witness(task, mid_out, stub_rel, outcomes, None, PathReleaseParameters(), reverse=False)
    assert set(seen_fwd) | {mid_out.fit.panel.tobytes()} == set(ordered_bytes[:SEARCH_MAX_STARTS])

    monkeypatch.setattr(rounds, "release", make_spy(seen_rev))
    rounds._consensus_panel_with_witness(task, mid_out, stub_rel, outcomes, None, PathReleaseParameters(), reverse=True)
    assert set(seen_rev) | {mid_out.fit.panel.tobytes()} == set(ordered_bytes[-SEARCH_MAX_STARTS:])
