"""Method-unit tests for OU03 (unobserved founder-allele withholding / painted-carrier rule)."""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.contracts.assembly import AssemblyProduct
from haplotype_reconstruction.contracts.evidence import ContigEvidence
from haplotype_reconstruction.contracts.painting import TrackStatus
from haplotype_reconstruction.contracts.panels import FounderComponent
from haplotype_reconstruction.contracts.refit import ComponentRefit, FounderRefit
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.science.assembly.release import withhold_unobserved
from haplotype_reconstruction.stages.release.compute import ReleaseInputs, compute_release
from tests.methods.export._builders import (
    make_component_painting,
    make_component_panel,
    make_painting,
)

pytestmark = pytest.mark.method_unit("ou03")


def _reference_carrier_observed(
    member_ids: np.ndarray,
    member_sets: tuple[tuple[int, ...], ...],
    eligible: np.ndarray,
    edges: np.ndarray,
    positions: np.ndarray,
    columns: np.ndarray,
    observed: np.ndarray,
    n_rows: int,
) -> np.ndarray:
    """Independent plain-Python reference implementation of the painted-carrier rule."""
    n_bins = max(0, len(edges) - 1)
    result = np.zeros((n_rows, len(positions)), dtype=bool)
    if n_bins == 0:
        return result
    for s_idx, pos in enumerate(positions.tolist()):
        # Find half-open bin [edges[b], edges[b + 1]) containing pos.
        b_idx = -1
        for b in range(n_bins):
            if edges[b] <= pos < edges[b + 1]:
                b_idx = b
                break
        if b_idx < 0:
            continue
        col = int(columns[s_idx])
        for n in range(len(eligible)):
            if not eligible[n] or not observed[n, col]:
                continue
            for track in (0, 1):
                for row in member_sets[int(member_ids[n, track, b_idx])]:
                    if 0 <= row < n_rows:
                        result[row, s_idx] = True
    return result


def test_ou03_carrier_observed_tracks_named_pooled_ineligible_and_out_of_range():
    """Checks both tracks, named vs pooled rows, ineligible samples, zero-depth sites,
    out-of-bin positions and out-of-range member indices."""
    positions = np.asarray([10, 20, 30, 40], dtype=np.int64)
    # 3 founder rows, 2 bins: [10, 25) covers pos 10, 20; [25, 35) covers pos 30; pos 40 is outside bins!
    edges = np.asarray([10, 25, 35], dtype=np.int64)
    panel = make_component_panel(positions, np.zeros((3, 4), dtype=np.int8))
    # member_sets: 0=(), 1=(0,), 2=(1, 2) [pooled], 3=(2, 99) [contains out-of-range row 99]
    member_sets = ((), (0,), (1, 2), (2, 99))
    # 3 samples:
    #  s0: eligible, track 0 has (0,) in bin 0 and () in bin 1; track 1 has (1, 2) in bin 0 and (2, 99) in bin 1
    #  s1: INELIGIBLE, track 0 has (0,) in both bins (must never contribute!)
    #  s2: eligible, track 0 has () in bin 0 and (0,) in bin 1, track 1 has ()
    eligible = np.asarray([True, False, True], dtype=bool)
    member_ids = np.asarray(
        [
            [[1, 0], [2, 3]],  # s0: track 0 -> (0,), (); track 1 -> (1, 2), (2, 99)
            [[1, 1], [1, 1]],  # s1: ineligible
            [[0, 1], [0, 0]],  # s2: track 0 -> (), (0,)
        ],
        dtype=np.int32,
    )
    labels = np.full((3, 2, 2), -1, dtype=np.int32)
    labels[0, 0, 0] = 0
    labels[2, 0, 1] = 0
    status = np.full((3, 2, 2), int(TrackStatus.SINGLETON_NAMED), dtype=np.uint8)
    status[0, 1, 0] = int(TrackStatus.POOLED_EQUIVALENCE)
    status[1, :, :] = int(TrackStatus.INELIGIBLE_NO_EVIDENCE)

    comp = make_component_painting(
        panel=panel,
        edges=edges,
        eligible=eligible,
        labels=labels,
        status=status,
        member_ids=member_ids,
        member_sets=member_sets,
    )
    # Evidence axis has 6 sites; panel positions sit at columns [0, 2, 4, 5].
    columns = np.asarray([0, 2, 4, 5], dtype=np.int64)
    observed = np.asarray(
        [
            [True, False, False, False, True, True],  # s0: observed at pos 10, 30, 40 (NOT pos 20)
            [True, True, True, True, True, True],  # s1: ineligible (ignored despite all True)
            [False, False, False, False, True, True],  # s2: observed at pos 30, 40
        ],
        dtype=bool,
    )
    got = comp.carrier_observed(positions, columns, observed, n_rows=3)
    # Expected:
    #  pos 10 (bin 0): s0 observed -> track 0 names row 0, track 1 pools rows 1, 2 -> all 3 rows True
    #  pos 20 (bin 0): s0 NOT observed, s1 ineligible, s2 NOT observed -> all 3 rows False
    #  pos 30 (bin 1): s0 track 1 has (2, 99) -> row 2 True (99 ignored); s2 track 0 has (0,) -> row 0 True; row 1 False
    #  pos 40 (outside bins): all 3 rows False
    expected = np.asarray(
        [
            [True, False, True, False],
            [True, False, False, False],
            [True, False, True, False],
        ],
        dtype=bool,
    )
    assert np.array_equal(got, expected)


def test_ou03_carrier_observed_empty_bins_returns_all_false():
    positions = np.asarray([10, 20], dtype=np.int64)
    panel = make_component_panel(positions, np.zeros((2, 2), dtype=np.int8))
    comp = make_component_painting(
        panel=panel,
        edges=(),
        eligible=(True,),
        labels=np.zeros((1, 2, 0), dtype=np.int32),
        status=np.zeros((1, 2, 0), dtype=np.uint8),
        member_ids=np.zeros((1, 2, 0), dtype=np.int32),
        member_sets=((),),
    )
    got = comp.carrier_observed(positions, np.asarray([0, 1]), np.ones((1, 2), dtype=bool), n_rows=2)
    assert got.shape == (2, 2)
    assert not np.any(got)


@pytest.mark.parametrize("n_founders", [2, 8, 30])
def test_ou03_carrier_observed_random_reference_and_k_scaling(rng, n_founders):
    """Matches independent Python reference across random panels and scales cleanly to K=30."""
    n_samples, n_sites, n_bins = 6, 15, 3
    positions = np.arange(100, 100 + 10 * n_sites, 10, dtype=np.int64)
    edges = np.asarray([100, 150, 200, 250], dtype=np.int64)
    panel = make_component_panel(positions, np.zeros((n_founders, n_sites), dtype=np.int8))

    # Build member sets including empty, singletons, pairs, and an out-of-range row.
    member_sets = (
        (),
        *((i,) for i in range(n_founders)),
        (0, n_founders - 1),
        (1 % n_founders, n_founders + 5),
    )
    member_ids = rng.integers(0, len(member_sets), size=(n_samples, 2, n_bins), dtype=np.int32)
    eligible = rng.random(n_samples) > 0.2
    labels = np.full((n_samples, 2, n_bins), -1, dtype=np.int32)
    status = np.full((n_samples, 2, n_bins), int(TrackStatus.POOLED_EQUIVALENCE), dtype=np.uint8)
    comp = make_component_painting(
        panel=panel,
        edges=edges,
        eligible=eligible,
        labels=labels,
        status=status,
        member_ids=member_ids,
        member_sets=member_sets,
    )
    observed = rng.random((n_samples, n_sites + 5)) > 0.4
    columns = np.sort(rng.choice(n_sites + 5, size=n_sites, replace=False)).astype(np.int64)

    got = comp.carrier_observed(positions, columns, observed, n_rows=n_founders)
    expected = _reference_carrier_observed(member_ids, member_sets, eligible, edges, positions, columns, observed, n_founders)
    assert np.array_equal(got, expected)


def test_ou03_withhold_unobserved_counts_immutability_and_errors():
    """Withholds only called unobserved alleles, never counts already-missing calls, and never mutates inputs."""
    pos = np.asarray([10, 20, 30], dtype=np.int64)
    calls = np.asarray([[0, 1, -1], [1, -1, 0]], dtype=np.int8)
    original_copy = calls.copy()
    seen = np.asarray([[True, False, False], [False, False, True]], dtype=bool)

    masked, counts, masks = withhold_unobserved([(pos, calls)], [seen])
    # Input array must be unchanged.
    assert np.array_equal(calls, original_copy)
    # Cells (0, 1) and (1, 0) were called and unseen -> withheld (count 2). Already-missing (0, 2) and (1, 1) are NOT counted.
    assert counts == (2,)
    assert np.array_equal(masks[0], np.asarray([[False, True, False], [True, False, False]]))
    assert np.array_equal(masked[0][1], np.asarray([[0, -1, -1], [-1, -1, 0]], dtype=np.int8))

    # Mismatched component count or shape raises InvariantError.
    with pytest.raises(InvariantError, match="differ"):
        withhold_unobserved([(pos, calls)], [])
    with pytest.raises(InvariantError, match="axes differ"):
        withhold_unobserved([(pos, calls)], [np.ones((2, 2), dtype=bool)])


def test_ou03_compute_release_uses_refit_calls_and_checks_alignment():
    """compute_release masks refit calls (not painting panel calls) and refuses misaligned evidence."""
    ev_positions = np.asarray([10, 20, 30, 40], dtype=np.int64)
    panel_positions = np.asarray([20, 40], dtype=np.int64)
    # Painting panel had -1 at (0, 1), while refit filled it to 1; no carrier observes site 40 for founder 0.
    paint_calls = np.asarray([[0, -1], [1, 1]], dtype=np.int8)
    refit_calls = np.asarray([[0, 1], [1, 0]], dtype=np.int8)
    paint_panel = make_component_panel(panel_positions, paint_calls)
    refit_panel = make_component_panel(panel_positions, refit_calls)

    # Sample 0 carries (0,) and (1,) over [20, 41), observed at pos 20 (ev col 1) ONLY (not pos 40, ev col 3).
    comp_paint = make_component_painting(
        panel=paint_panel,
        edges=np.asarray([20, 41], dtype=np.int64),
        eligible=(True,),
        labels=np.asarray([[[0], [1]]], dtype=np.int32),
        status=np.full((1, 2, 1), int(TrackStatus.SINGLETON_NAMED), dtype=np.uint8),
        member_ids=np.asarray([[[1], [2]]], dtype=np.int32),
        member_sets=((), (0,), (1,)),
    )
    painting = make_painting(sample_ids=("s0",), components=(comp_paint,))
    refit = FounderRefit(
        contig="chr1",
        sample_ids=("s0",),
        components=(
            ComponentRefit(
                released=refit_calls,
                inference=refit_calls,
                changed_rows=np.asarray([0], dtype=np.int64),
                changed_sites=np.asarray([1], dtype=np.int64),
                gain_nats=np.asarray([5.0], dtype=np.float64),
                filled=np.asarray([True]),
                panel=refit_panel,
            ),
        ),
        excluded_samples=(),
    )
    assembly = AssemblyProduct(
        components=(FounderComponent(0, 1, np.asarray([[0], [1]], dtype=np.int32)),),
        levels=(),
        release_alternatives=(),
    )
    observed = np.asarray([[False, True, False, False]], dtype=bool)
    evidence = ContigEvidence(
        payload_identity="pid",
        contig="chr1",
        sample_ids=("s0",),
        positions=ev_positions,
        counts=None,
        likelihoods=np.full((1, 4, 3), 1.0 / 3.0, dtype=np.float64),
        observed=observed,
        discovery_sites=np.ones(4, dtype=bool),
        founder_excluded=np.zeros(1, dtype=bool),
        block_spans=np.asarray([[0, 4]], dtype=np.int64),
    )

    rel = compute_release(ReleaseInputs(assembly=assembly, painting=painting, refit=refit, evidence=evidence))
    # Site 40 is unobserved for both founders: refit had 2 called alleles there -> both withheld (unobserved count = 2).
    assert rel.unobserved_founder_alleles == 2
    assert rel.carrier_withheld_by_component == (2,)
    assert np.array_equal(rel.segments[0].calls, np.asarray([[0, -1], [1, -1]], dtype=np.int8))

    # Missing panel site in evidence raises InvariantError.
    bad_ev = ContigEvidence(
        payload_identity="pid",
        contig="chr1",
        sample_ids=("s0",),
        positions=np.asarray([10, 20, 30], dtype=np.int64),
        counts=None,
        likelihoods=np.full((1, 3, 3), 1.0 / 3.0, dtype=np.float64),
        observed=np.ones((1, 3), dtype=bool),
        discovery_sites=np.ones(3, dtype=bool),
        founder_excluded=np.zeros(1, dtype=bool),
        block_spans=np.asarray([[0, 3]], dtype=np.int64),
    )
    with pytest.raises(InvariantError, match="missing from the evidence record"):
        compute_release(ReleaseInputs(assembly=assembly, painting=painting, refit=refit, evidence=bad_ev))
