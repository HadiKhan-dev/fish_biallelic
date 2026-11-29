"""LS08: proposal generation, drop / merge consensus / add, and start de-duplication (docs/methods/selection.md#ls08).

Spec: register the incumbent, then generate drops (row i deleted, frequencies renormalised), lexicographic merges
(i < j: row j deleted, row i set to the occupancy-weighted consensus, ALT above 1/2, row i's allele within
CONSENSUS_TIE of 1/2, row j's under the reversed convention; the pair's mass on the consensus) and bank-order adds
(frequencies f K / (K + 1) and 1 / (K + 1)); skip bank rows already in the panel; de-duplicate starts with the same
canonical panel and frequencies equal within PROPOSAL_FREQUENCY_TIE by first occurrence; a merge may collapse more
than one row; a singleton panel has no drop or merge.
"""

import numpy as np
import pytest

from haplotype_reconstruction.contracts.selection import PathFit
from haplotype_reconstruction.science.selection.parameters import CONSENSUS_TIE, PROPOSAL_FREQUENCY_TIE
from haplotype_reconstruction.science.selection.search import merge_consensus, proposals

pytestmark = pytest.mark.method_unit("ls08")


def _fit(panel, frequencies, allele_probability=None, occupancy=None):
    panel = np.asarray(panel, dtype=np.int64)
    k, length = panel.shape
    return PathFit(
        panel=panel,
        frequencies=np.asarray(frequencies, dtype=np.float64),
        allele_probability=panel.astype(float) if allele_probability is None else np.asarray(allele_probability, float),
        occupancy=np.ones((k, length)) if occupancy is None else np.asarray(occupancy, float),
        log_likelihood=0.0,
        objective=0.0,
        converged=True,
        termination="conditional_fixed_point",
    )


def _canonical(panel, f):
    rows = sorted({tuple(row) for row in panel.tolist()})
    mass = np.array([sum(f[i] for i, row in enumerate(panel.tolist()) if tuple(row) == key) for key in rows])
    return np.array(rows, dtype=np.int64), mass / mass.sum()


def _expected(fit, bank):
    """The documented proposal sequence, written independently of the implementation."""
    panel, f = np.asarray(fit.panel), np.asarray(fit.frequencies)
    k = len(panel)
    seen = [(panel.tobytes(), f)]
    out = []

    def offer(kind, p, q, origin):
        p, q = _canonical(p, q)
        for key, other in seen:
            if key == p.tobytes() and len(other) == len(q) and np.max(np.abs(other - q)) <= PROPOSAL_FREQUENCY_TIE:
                return
        seen.append((p.tobytes(), q))
        out.append((kind, p, q, origin))

    if k > 1:
        for i in range(k):
            offer("drop", np.delete(panel, i, axis=0), np.delete(f, i), i)
        for i in range(k):
            for j in range(i + 1, k):
                weight = fit.occupancy[i] + fit.occupancy[j]
                mean = (fit.occupancy[i] * fit.allele_probability[i] + fit.occupancy[j] * fit.allele_probability[j]) / weight
                consensus = np.where(np.abs(mean - 0.5) <= CONSENSUS_TIE, panel[i], mean > 0.5).astype(np.int64)
                p = np.delete(panel, j, axis=0)
                q = np.delete(f, j)
                p[i] = consensus
                q[i] += f[j]
                offer("merge", p, q, (i, j))
    for row in bank:
        if any(np.array_equal(row, r) for r in panel):
            continue
        offer("add", np.vstack([panel, row]), np.r_[f * k / (k + 1), 1.0 / (k + 1)], None)
    return out


def _check(fit, bank):
    got = list(proposals(fit, np.asarray(bank, dtype=np.int64), reverse=False))
    expected = _expected(fit, np.asarray(bank, dtype=np.int64))
    assert [g[0] for g in got] == [e[0] for e in expected]
    for (kind, p, q, origin), (_k, ep, eq, eorigin) in zip(got, expected):
        np.testing.assert_array_equal(p, ep)
        # Frequencies are sums and quotients of a few numbers: 1e-14 is above their rounding, far below any tie.
        np.testing.assert_allclose(q, eq, rtol=1e-9, atol=1e-10)
        if kind == "merge":
            assert tuple(origin[:2]) == eorigin
        else:
            assert origin == eorigin
    return got


def test_order_drops_merges_adds_and_skipped_bank_rows():
    panel = np.array([[0, 0, 1, 1, 0], [0, 1, 0, 1, 1], [1, 1, 1, 0, 0]])
    rng = np.random.default_rng(0)
    probability = np.clip(panel + rng.uniform(-0.4, 0.4, panel.shape), 0, 1)
    occupancy = rng.uniform(0.5, 3.0, panel.shape)
    fit = _fit(panel, [0.5, 0.3, 0.2], probability, occupancy)
    new = np.array([1, 0, 0, 0, 1])
    bank = np.vstack([panel[1], new, new, [0, 0, 0, 0, 0]])  # a panel row, a new row twice, another new row
    got = _check(fit, bank)
    kinds = [g[0] for g in got]
    assert kinds.count("drop") == 3 and kinds.count("merge") == 3 and kinds.count("add") == 2
    first_add = next(g for g in got if g[0] == "add")
    np.testing.assert_allclose(sorted(first_add[2]), sorted([0.5 * 0.75, 0.3 * 0.75, 0.2 * 0.75, 0.25]), rtol=1e-9)


def test_merge_equal_to_a_drop_is_skipped_by_first_occurrence():
    """K = 2 rows whose consensus is row 0: the merge start (row 0, mass 1) equals the drop of row 1, generated first."""
    panel = np.array([[0, 0, 1, 0], [1, 1, 1, 0]])
    probability = np.array([[0.0, 0.0, 1.0, 0.0], [0.4, 0.4, 1.0, 0.0]])  # occupancy-weighted means below 1/2
    got = _check(_fit(panel, [0.6, 0.4], probability), [])
    assert [g[0] for g in got] == ["drop", "drop"]


def test_merge_with_different_mass_is_kept_beside_the_drop():
    """K = 3: merging rows 0 and 1 into row 0 gives row set {r0, r2} with masses (f0 + f1, f2), unlike the drop of row
    1 (renormalised (f0, f2)): both are distinct starts."""
    panel = np.array([[0, 0, 1, 0], [0, 1, 1, 0], [1, 1, 0, 1]])
    probability = panel.astype(float)
    probability[1, 1] = 0.3  # the consensus of rows 0 and 1 is row 0
    got = _check(_fit(panel, [0.5, 0.3, 0.2], probability), [])
    same_rows = [g for g in got if g[1].tobytes() == np.delete(panel, 1, axis=0).tobytes()]
    assert [g[0] for g in same_rows] == ["drop", "merge"]


def test_merge_can_collapse_two_rows():
    """A consensus equal to a third row removes two rows (K - 2)."""
    panel = np.array([[0, 0, 0, 0], [0, 1, 1, 1], [1, 1, 1, 1]])
    probability = np.vstack([panel[2], panel[2], panel[2]]).astype(float)  # rows 0 and 1 both posterior-ALT everywhere
    got = _check(_fit(panel, [0.3, 0.3, 0.4], probability), [])
    collapsed = [g for g in got if g[0] == "merge" and len(g[1]) == 1]
    assert len(collapsed) == 1
    np.testing.assert_array_equal(collapsed[0][1], panel[2:])
    np.testing.assert_allclose(collapsed[0][2], [1.0], rtol=1e-9)


def test_singleton_panel_has_only_adds():
    fit = _fit([[0, 1, 1]], [1.0])
    got = _check(fit, [[0, 1, 1], [1, 1, 1]])
    assert [g[0] for g in got] == ["add"]


def test_merge_consensus_band_and_reversed_convention():
    row_i = np.array([0, 0, 0, 1, 1, 1])
    row_j = np.array([1, 1, 1, 0, 0, 0])
    # Exact binary fractions: 1/2 +- 2^-20 is inside the closed band, 1/2 +- 2^-19 outside.
    mean = np.array([0.5, 0.5 + 2.0**-20, 0.5 + 2.0**-19, 0.5, 0.5 - 2.0**-20, 0.5 - 2.0**-19])
    assert CONSENSUS_TIE == 2.0**-20
    np.testing.assert_array_equal(merge_consensus(row_i, mean, row_j, reverse=False), [0, 0, 1, 1, 1, 0])
    np.testing.assert_array_equal(merge_consensus(row_i, mean, row_j, reverse=True), [1, 1, 1, 0, 0, 0])
