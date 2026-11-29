"""PD02: decision input assembly (contig score records stacked into units; eligible edges child-major with ascending
parents; identical junction dyads across contigs; per child M0, ascending M1, panel M2 rows; full and scored state
multiplicities separate; C-contiguous indexing; composite log likelihoods used as supplied)."""

from dataclasses import replace

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.contracts.pedigree import (
    M0,
    M1,
    M2,
    BlockScores,
    CandidatePanel,
    ChromosomeScores,
    MapBlock,
    ParentEligibility,
)
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.pedigree import alternatives as alternatives_module
from haplotype_reconstruction.science.pedigree.parameters import PedigreeParameters
from haplotype_reconstruction.science.pedigree.regimes import MaterialAxis
from haplotype_reconstruction.science.pedigree.stacking import stack

pytestmark = pytest.mark.method_unit("pd02")

N = 4
IDS = builders.names(N)
ELIGIBILITY = ParentEligibility.unrestricted(IDS)
EDGES = np.argwhere(ELIGIBILITY.parents)
TRIOS = builders.full_panel(N)
PANEL = CandidatePanel(TRIOS, np.where(ELIGIBILITY.parents, 0.0, -np.inf))
RETAINED = np.array([[0, 2], [3, 1]], dtype=np.int64)  # (child, parent) pairs with their own M1 per piece


def _record(contig, offset, end, nominal, rng, floor, dyads=EDGES, retained=RETAINED):
    """One contig's pieces on the given nominal units (integer-valued fields: sums are exact by construction)."""
    p = len(nominal)
    e, t, r = len(EDGES), len(TRIOS), len(retained)

    def ints(*shape, low=-20, high=0):
        return rng.integers(low, high, size=shape).astype(np.float64)

    pieces = BlockScores(
        tuple(MapBlock(0, 10 * i, 10 * i + 10, 0.5, int(u)) for i, u in enumerate(nominal)),
        retained,
        ints(p, r), ints(p, N), ints(p, t), ints(p, e, low=0, high=5), ints(p, e, low=5, high=10),
        ints(p, t, low=0, high=5), ints(p, t, low=5, high=10), ints(p, low=10, high=20),
        rng.integers(1, 9, size=p), ints(p, N, low=0, high=4), ints(p, N, low=10, high=20),
        ints(p, len(dyads)),
    )
    return ChromosomeScores(contig, offset, end, int(pieces.informative_markers.sum()), 1, 1, dyads,
                            np.asarray(floor, dtype=np.float64), end - offset, pieces)


def _records(rng):
    # contig A covers units 0 and 1; contig B covers units 1 and 3 (unit 2 receives no piece: an empty nominal unit)
    a = _record("A", 0.0, 1.6, [0, 1], rng, floor=[-30.0, -31.0, -32.0, -33.0])
    b = _record("B", 1.6, 4.0, [1, 3], rng, floor=[-40.0, -41.0, -42.0, -43.0])
    return a, b


def test_units_sum_pieces_and_drop_empty_units(rng):
    a, b = _records(rng)
    scores = stack(IDS, PANEL, (a, b), ELIGIBILITY, PedigreeParameters())
    assert scores.contigs == ("unit:0", "unit:1", "unit:3")
    assert scores.real_contigs == ("A", "B")
    assert scores.material_morgans == 4.0  # the last contig's end, stored and read back
    expected = {
        "zero": [a.pieces.zero[0], a.pieces.zero[1] + b.pieces.zero[0], b.pieces.zero[1]],
        "two": [a.pieces.two[0], a.pieces.two[1] + b.pieces.two[0], b.pieces.two[1]],
        "edge_exposed": [a.pieces.edge_exposed[0], a.pieces.edge_exposed[1] + b.pieces.edge_exposed[0],
                         b.pieces.edge_exposed[1]],
        "transmission_log_likelihood": [a.pieces.transmission_log_likelihood[0],
                                        a.pieces.transmission_log_likelihood[1]
                                        + b.pieces.transmission_log_likelihood[0],
                                        b.pieces.transmission_log_likelihood[1]],
        "total_bins": [a.pieces.total_bins[0], a.pieces.total_bins[1] + b.pieces.total_bins[0],
                       b.pieces.total_bins[1]],
    }
    for name, rows in expected.items():
        # integer-valued float64 sums of a few terms are exact
        np.testing.assert_array_equal(getattr(scores, name), np.asarray(rows), err_msg=name)


def test_eligible_edges_child_major_ascending_parents(rng):
    scores = stack(IDS, PANEL, _records(rng), ELIGIBILITY, PedigreeParameters())
    expected = [(c, p) for c in range(N) for p in range(N) if c != p]
    assert scores.edges.tolist() == [list(e) for e in expected]
    for name in ("edges", "zero", "one", "two", "edge_exposed", "pair_exposed", "junctions",
                 "transmission_log_likelihood", "junction_dyads"):
        assert getattr(scores, name).flags.c_contiguous, name


def test_retained_pairs_keep_raw_scores_and_others_take_the_floor_profile(rng):
    """Retained M1 is the summed raw piece score; every other identity takes the child's floor
    M0_unit + bins_unit / bins_genome (sum_k F_k - M0_genome), whose unit sum is the genome floor sum_k F_k."""
    a, b = _records(rng)
    scores = stack(IDS, PANEL, (a, b), ELIGIBILITY, PedigreeParameters())
    bins = scores.total_bins
    floors = a.floor + b.floor
    for e, (child, parent) in enumerate(scores.edges.tolist()):
        hit = np.flatnonzero((RETAINED[:, 0] == child) & (RETAINED[:, 1] == parent))
        if len(hit):
            r = int(hit[0])
            raw = [a.pieces.one_raw[0, r], a.pieces.one_raw[1, r] + b.pieces.one_raw[0, r], b.pieces.one_raw[1, r]]
            np.testing.assert_allclose(scores.one[:, e], raw, rtol=1e-9, atol=1e-10)
        else:
            expected = scores.zero[:, child] + bins / bins.sum() * (floors[child] - scores.zero[:, child].sum())
            # a few float64 operations on values below 100 nats: 1e-9 is far above rounding, far below any score
            np.testing.assert_allclose(scores.one[:, e], expected, rtol=0, atol=1e-9)
            np.testing.assert_allclose(scores.one[:, e].sum(), floors[child], rtol=0, atol=1e-9)


def test_junction_dyads_must_agree_across_contigs(rng):
    a, b = _records(rng)
    swapped = _record("B", 1.6, 4.0, [1, 3], rng, floor=b.floor, dyads=np.ascontiguousarray(EDGES[::-1]))
    with pytest.raises(InputError, match="orient different dyads"):
        stack(IDS, PANEL, (a, swapped), ELIGIBILITY, PedigreeParameters())


def test_retained_pairs_must_agree_across_contigs(rng):
    a, b = _records(rng)
    other = _record("B", 1.6, 4.0, [1, 3], rng, floor=b.floor, retained=RETAINED[:1])
    with pytest.raises(InputError, match="retain different pairs"):
        stack(IDS, PANEL, (a, other), ELIGIBILITY, PedigreeParameters())


def test_records_must_chain_into_the_material_axis(rng):
    a, b = _records(rng)
    axis = MaterialAxis(("A", "B"), (0.0, 1.5), (1.5, 4.0), 4.0, 4)
    with pytest.raises(InputError, match="offset differs"):
        stack(IDS, PANEL, (a, b), ELIGIBILITY, PedigreeParameters(), axis=axis)
    with pytest.raises(InputError, match="every informative contig"):
        stack(IDS, PANEL, (a,), ELIGIBILITY, PedigreeParameters(),
              axis=MaterialAxis(("A", "B"), (0.0, 1.6), (1.6, 4.0), 4.0, 4))


def test_sample_axis_must_match_eligibility(rng):
    with pytest.raises(InputError, match="eligibility differs"):
        stack(tuple(reversed(IDS)), PANEL, _records(rng), ELIGIBILITY, PedigreeParameters())


def test_configuration_rows_order_and_likelihoods_as_supplied():
    """Per child: M0, then M1 rows with ascending parents, then the panel's M2 rows in panel order; each row's per-unit
    log likelihood is the supplied score column (copied, not transformed)."""
    n = 5
    scores = builders.pedigree_scores(n=n, units=4)
    rng = np.random.default_rng(5)
    scores = replace(scores, zero=rng.normal(size=scores.zero.shape), one=rng.normal(size=scores.one.shape),
                     two=rng.normal(size=scores.two.shape))
    eligibility = ParentEligibility.unrestricted(scores.sample_ids)
    alt = alternatives_module.build(scores, eligibility)
    assert alt.rows.flags.c_contiguous and alt.log_likelihoods.flags.c_contiguous
    trios = scores.panel.trios
    for child in range(n):
        rows = alt.child_rows[child]
        states = alt.states[rows]
        assert states[0] == M0 and np.all(alt.rows[rows[0], 1:] == -1)
        m1 = rows[states == M1]
        m2 = rows[states == M2]
        assert np.all(np.diff(rows) == 1)  # contiguous, M0 first then M1 then M2
        assert list(states) == [M0] + [M1] * len(m1) + [M2] * len(m2)
        assert alt.rows[m1, 1].tolist() == [p for p in range(n) if p != child]
        panel_rows = np.flatnonzero(trios[:, 0] == child)
        assert alt.panel_row[m2].tolist() == panel_rows.tolist()
        assert alt.rows[m2].tolist() == trios[panel_rows].tolist()
        assert np.all(alt.m0_row[rows] == rows[0])
        # stored and read back: exact
        np.testing.assert_array_equal(alt.log_likelihoods[:, rows[0]], scores.zero[:, child])
        edge_cols = np.flatnonzero(scores.edges[:, 0] == child)
        np.testing.assert_array_equal(alt.log_likelihoods[:, m1], scores.one[:, edge_cols])
        np.testing.assert_array_equal(alt.log_likelihoods[:, m2], scores.two[:, panel_rows])
