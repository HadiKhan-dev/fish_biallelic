"""Refinement fallback reports and budgeted seeded search."""

from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.assembly import CountDecisionRecord, LevelSummary
from haplotype_reconstruction.science.assembly.refinement import proposals, seeded_search
from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs
from haplotype_reconstruction.science.assembly.refinement.parameters import HYBRID_FRONTIER, RefinementParameters
from haplotype_reconstruction.science.assembly.refinement.run import summarise
from haplotype_reconstruction.stages.assembly.records import to_payload

pytestmark = pytest.mark.method_unit("refinement:rs05", "refinement:rs06", "refinement:rc09")


def test_overflow_records_seeded_solve_even_when_verdict_is_ordinary():
    # Same heterogeneous overflow window as test_r4_adversarial_k12_to_k30_within_work_budget.
    k, w, n = 30, 6, 6
    rng = np.random.default_rng(44650 + k * 10 + 1 + n)
    q = k * (k + 1) // 2
    em = [rng.normal(scale=2.2, size=(n, q, 1)) for _ in range(w)]
    cols = rng.integers(0, k, size=(w, k), dtype=np.int64)
    start, end = rng.normal(scale=0.3, size=(2, n, q))
    solver = proposals.WindowSolver(em, None, 3.5, RefinementParameters().window_work_coefficient)
    out = solver._template(solver.emissions, None, cols, np.full(w, k, np.int64), start, end)
    diagnostics = [d for _, _, d in out]
    assert any(d["frontier"] == HYBRID_FRONTIER + 1 for d in diagnostics)
    for d in diagnostics:
        assert d["status"] in (proposals.CHANGED, proposals.UNCHANGED)
        assert d["fallback"] == (d["frontier"] > HYBRID_FRONTIER)


@pytest.mark.parametrize("sequence_passes", [False, True])
def test_level_census_preserves_decisive_sequence_test_through_payload(sequence_passes):
    criterion = {"accept_larger": False, "total": {"passes": True}, "sequence": {"passes": sequence_passes}}
    decision = CountDecisionRecord("deletion", "d", 3, False, False, False, criterion=criterion)
    item = SimpleNamespace(fits=(), weak_label_junctions=(), decisions=(decision,), work_counters={})
    census = LevelSummary(**to_payload(summarise(1, 1, [item], 0.0)))
    assert census.decided_by_sequence_part == int(not sequence_passes)
    assert census.line().endswith(f"sequence part {int(not sequence_passes)}")


def test_seeded_background_once_per_chunk_when_reserved(monkeypatch):
    k, w, n = 30, 4, 17
    q = k * (k + 1) // 2
    rng = np.random.default_rng(44817)
    first, second = unordered_pairs(k)
    fz = np.flatnonzero((first == 0) | (second == 0))
    bg = np.flatnonzero((first != 0) & (second != 0))
    cols = rng.integers(k, size=(w, k))
    em = seeded_search._ro_f64_list([rng.normal(size=(n, q, 2)) for _ in range(w)])
    cands = np.tile(np.arange(k), w)
    offsets = np.arange(w + 1) * k
    start, end = rng.normal(size=(2, n, q))
    args = (
        em, cols, cands, offsets, 0, cols[:, 0].copy(), first, second, fz, bg, 1.25, start, end,
        np.full((w + 1, n, q), 100.), 1e-6, False,
    )
    b = 2 * w
    context_bytes = 8 * ((b + 1) ** 2 + 2 * k)
    per_sample = 8 * (b * (k * k + len(bg)) + q * (3 + w)) + context_bytes
    budget = n * context_bytes + 6 * per_sample
    solve = seeded_search._search_emissions_kernel
    best, gain, stats = solve(*args, 0)
    assert stats[1] == n
    for cap in (per_sample, budget):
        rows, value, counts = solve(*args, cap)
        np.testing.assert_array_equal(rows, best)
        np.testing.assert_array_equal(counts, stats)
        # Chunk sums may reassociate below the scientific decision scale.
        np.testing.assert_allclose(value, gain, rtol=1e-9, atol=1e-10)

    # Count only the full-window background contexts. Per-unit wishes use
    # distinct boundaries and stay inside their compiled routine.
    calls = []
    context = seeded_search.context

    def counted(be, *args):
        calls.append(len(be))
        return context(be, *args)

    monkeypatch.setattr(seeded_search, "context", counted)
    monkeypatch.setattr(seeded_search, "_search_emissions_chunked", seeded_search._search_emissions_chunked.py_func)
    with np.errstate(over="ignore"):  # The uint64 memo hash wraps in Python and Numba.
        rows, _, _ = solve.py_func(*args, budget)
    np.testing.assert_array_equal(rows, best)
    assert calls == [6, 6, 5]
