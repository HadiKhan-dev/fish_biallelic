"""Round scheduling, shared context geometry and per-block context refits."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.selection import ContextProposal
from haplotype_reconstruction.science.selection import context_refit, run
from haplotype_reconstruction.science.selection.objective import ContextFounders
from haplotype_reconstruction.science.selection.parameters import ContextRefitParameters, SelectionParameters
from haplotype_reconstruction.science.selection.release import context_witnessed
from tests.methods.painting import _builders as painting


@pytest.mark.method_unit("ls25")
def test_selection_schedules_three_rounds_and_passes_only_current_context_witnesses():
    positions = np.array([1000, 2000, 6000])
    discovered = SimpleNamespace(
        block=7, site_start=4, positions=positions, kept=np.array([True, False, True]),
        latent=np.array([[0, 1]]), tied_panels=(np.array([[1, 1]]),),
    )
    initial = run.initial_tasks((None, discovered), ChromosomeGeneticMap("c1"), label="c1")
    task, = initial
    assert task.index == 0 and task.block == 7
    assert_array_equal(task.columns, [4, 6])
    calls = np.array([[0, -1, 1]], dtype=np.int8)
    prior = SimpleNamespace(outcome=object(), release=object(), memo=object())
    proposal = ContextProposal(7, True, calls, multiplicity=np.array([2]), witnessed=np.array([[True, False, False]]))
    missing = ContextProposal(7, False, calls)
    first, = run.round_tasks(initial, 0, None, (), None, label="c1")
    second, = run.round_tasks(initial, 1, (prior,), ((calls,),), (proposal,), label="c1")
    third, = run.round_tasks(initial, 2, (prior,), ((calls,), (calls,)), (missing,), label="c1")
    assert [item.label for item in (first, second, third)] == ["c1/initial/i0", "c1/l1/i0", "c1/l2/i0"]
    assert [len(item.proposals) for item in (first, second, third)] == [0, 2, 3]
    assert first.incumbent is None and third.incumbent is prior.outcome
    assert [item.keep_memo for item in (first, second, third)] == [True, True, False]
    assert third.founders is None and third.witness is None
    assert_array_equal(second.founders, [[0, 1], [0, 1]])
    assert_array_equal(second.witness, [[True, False], [True, False]])
    ctx = ContextFounders(second.founders)
    assert len(ctx) == 2 and ctx.source.tolist() == [0, 1]
    assert [m.tolist() for m in ctx.members] == [[0, 1], [0, 1]]
    assert_array_equal(third.proposals[-1], [[0, 1]])


def _context_tasks():
    positions = np.array([10, 20, 100, 200])
    panels = (
        SimpleNamespace(positions=positions[:2], block=3, sites=2),
        SimpleNamespace(positions=positions[2:], block=4, sites=2),
    )
    inference = [[0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0]]
    released = [[0, 1, 0, 0], [1, -1, 0, 0], [0, 1, 1, 0]]
    full = painting.make_panel(inference, positions=positions, offsets=(0, 2), released=released)
    partial = painting.make_panel([[0, 1, 0]], positions=np.array([10, 20, 25]), index=1)
    observed = np.ones((3, len(positions)), dtype=bool)
    map_ = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=2)
    return panels, (full, partial), observed, positions, map_, SelectionParameters()


@pytest.mark.method_unit("ls26")
def test_context_checks_coverage_and_deduplicates_inference_with_template_consensus():
    inputs = _context_tasks()
    (task,), skipped = context_refit.refit_tasks(*inputs, unknown_mass=0.01)  # a fixture mass
    assert skipped == 1 and task.members == (0, 1) and task.block_ids == (3, 4)
    assert_array_equal(task.columns, [0, 1, 2, 3])
    assert_array_equal(task.h, [[0, 1, 0, 0], [0, 1, 1, 0]])
    assert_array_equal(task.template, [[-1, 1, 0, 0], [0, 1, 1, 0]])
    assert_array_equal(task.carriers, [2, 1])  # duplicate inference rows each contribute an integer count
    # The two centres are 15 and 150 bp, and the explicit fallback map is 2 cM/Mb.
    assert_allclose(task.intervals_morgans, [135 * 2e-8], rtol=1e-9, atol=0)
    (reflected,), _ = context_refit.refit_tasks(*inputs, unknown_mass=0.01, search_alleles_reversed=True)
    assert reflected.search_alleles_reversed
    assert_array_equal(reflected.h, 1 - task.h[::-1])


@pytest.mark.method_unit("ls27")
def test_two_bin_cavity_matches_dense_ordered_pair_messages():
    h = np.array([[0, 0, 0, 0]], dtype=np.int8)
    gl = np.array([[[0.75, 0.20, 0.05], [0.6, 0.3, 0.1], [0.15, 0.2, 0.65], [0.25, 0.4, 0.35]]])
    observed = np.array([[True, False, True, True]])
    starts, stops = np.array([0, 2]), np.array([2, 4])
    # The background state reads the unexplained copy's law, per cell: cohort homozygote shares (q0, q2).
    cohort = np.array([[[0.5, 0.1], [0.3, 0.3], [0.2, 0.5], [0.6, 0.2]]])
    log_emit, frequency = context_refit._emission_grid(h, gl, observed, cohort, starts, stops)
    # An uncalled founder allele: the Dirichlet-smoothed panel-call frequency, one ALT pseudo-copy among three.
    assert_allclose(frequency, np.full(4, 1 / 3), rtol=0, atol=1e-10)
    q0, q2 = cohort[0, :, 0], cohort[0, :, 1]
    q1 = 1 - q0 - q2
    f = q2 + 0.5 * q1  # one background copy: ALT with the cohort ALT frequency
    dosage = np.zeros((4, 2, 2, 3))
    dosage[:, 0, 0] = [1.0, 0.0, 0.0]  # the founder (REF at every site) on both homologues
    dosage[:, 0, 1] = dosage[:, 1, 0] = np.stack([1 - f, f, np.zeros(4)], axis=1)
    dosage[:, 1, 1] = np.stack([q0, q1, q2], axis=1)  # two background copies: the cohort genotype
    per_site = np.einsum("lg,lijg->lij", gl[0], dosage)
    expected_emission = np.stack([per_site[0], per_site[2] * per_site[3]])
    # The bin products and the sum of log terms use different reduction orders.
    assert_allclose(log_emit[0], np.log(expected_emission), rtol=0, atol=1e-10)
    pi = np.array([0.8, 0.2])
    r = -np.expm1(-3.0 * 0.2)
    redraw = (1 - r) * np.eye(2) + r * np.tile(pi, (2, 1))
    pair_redraw = np.kron(redraw, redraw)
    prior = np.outer(pi, pi).ravel()
    emit = expected_emission.reshape(2, 4)
    first = prior * (pair_redraw @ emit[1])
    second = (prior * emit[0]) @ pair_redraw
    cavity = np.stack([first / first.sum(), second / second.sum()])
    expected = np.empty((1, 2))
    slots = context_refit._carrier_weights(log_emit, np.array([0.2]), 3.0, 0.2, 1e-4, expected_out=expected)
    post = (emit * cavity) / (emit * cavity).sum(axis=1, keepdims=True)
    assert_allclose(expected[0], post @ [0, 1, 1, 2], rtol=1e-9, atol=1e-10)
    assert_allclose(log_emit.reshape(2, 4), cavity, rtol=0, atol=1e-10)
    assert_array_equal(slots[0], np.array([0, 1, 1, 2])[(emit * cavity).argmax(axis=1)])


@pytest.mark.method_unit("ls28")
def test_site_refit_calls_supported_sites_and_retains_a_template_at_unobserved_sites():
    # Two bins match production multi-block components (strided per-bin cavity view for _refit_sites).
    h = np.array([[1, 0, 1]], dtype=np.int8)
    gl = np.broadcast_to([0.001, 0.004, 0.995], (4, 3, 3)).copy()
    observed = np.tile([True, False, True], (4, 1))
    gl[:, 1] = 1 / 3
    result, posterior, support, _, _, witness = context_refit.refit_component(
        h, gl, observed, np.array([0, 2]), np.array([2, 3]), np.array([0.01]), 3.0,
        ContextRefitParameters(min_support=1.0, posterior_threshold=0.80), 0.01, reverse=False,
    )
    assert_array_equal(result, [[1, 0, 1]])
    assert_array_equal(witness, [[True, False, True]])
    assert posterior[0, 0] > 0.90 and support[0, 0] >= 2.0


@pytest.mark.method_unit("ls28", "ls29")
def test_finished_context_uses_fallback_and_combines_support_posterior_and_multiplicity():
    (task,), _ = context_refit.refit_tasks(*_context_tasks(), unknown_mass=0.01)
    result = np.array([[0, -1, 0, 0], [0, 1, 1, 0]], dtype=np.int8)
    q = np.array([[0.1, 0.7, 0.2, 0.1], [0.3, 0.9, 0.95, 0.1]])
    support = np.array([[1.0, 0, 1.0, 2.0], [3.0, 0, 2.0, 1.0]])
    slots = np.array([[0, 1], [1, 0], [0, 0]], dtype=np.int8)
    witness = np.array([[True, False, True, True], [False, True, True, True]])
    observed = np.ones((3, 4), dtype=bool)
    observed[2, :2] = False
    index, proposals, changes, fills, sites, founders, summary = context_refit.finish_component(
        task, (result, q, support, slots, {"sites": 4}, witness), observed
    )
    assert (index, changes, fills, sites, founders, summary) == (0, 0, 1, 4, 2, {"sites": 4})
    first, second = proposals
    assert first.covered and (first.block, second.block) == (3, 4)
    assert_array_equal(first.calls, [[0, 1]])
    assert_array_equal(first.multiplicity, [3])
    assert_array_equal(first.witnessed, [[True, True]])
    assert_array_equal(first.unknown_slots, [0, 1, 2])
    assert_array_equal(second.unknown_slots, [1, 0, 0])
    # Duplicate rows use the support-weighted mean and fall back to the ordinary mean at zero support.
    assert_allclose(first.support, [[4.0, 0.0]], rtol=0, atol=1e-10)
    assert_allclose(first.posterior_alt, [[0.25, 0.8]], rtol=0, atol=1e-10)


@pytest.mark.method_unit("ls22", "ls28")
def test_context_witnessed_unions_duplicate_kept_rows_under_permutation_and_swap():
    """Two full-block context founders differing only at a non-kept site stay distinct in
    finish_component, then collapse into one claimer after slicing [:, kept] in ContextFounders;
    context_witnessed must OR-combine witness masks across all merged members so rescue is
    strictly invariant to row permutation and 0/1 REF/ALT swap."""
    positions = np.array([10, 20, 30, 40])
    panels = (SimpleNamespace(positions=positions, block=5, sites=4),)
    raw_h = np.array([[0, 1, 0, 0], [0, 1, 0, 1]], dtype=np.int8)
    kept = np.array([True, True, True, False], dtype=bool)
    witnessed_raw = np.array([[True, False, False, True], [False, True, True, True]], dtype=bool)
    observed = np.ones((3, 4), dtype=bool)
    map_ = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=2)
    support_base = np.full(raw_h.shape, 3.0)
    slots = np.zeros((3, 1), dtype=np.int8)

    def run_case(order: list[int], *, swap_alleles: bool, search_reversed: bool) -> np.ndarray:
        h_in = (1 - raw_h[order]).astype(np.int8) if swap_alleles else raw_h[order].copy()
        w_in = witnessed_raw[order].copy()
        comp = painting.make_panel(h_in.tolist(), positions=positions, offsets=(0,), released=h_in.tolist())
        (task,), skipped = context_refit.refit_tasks(
            panels, (comp,), observed, positions, map_, SelectionParameters(),
            unknown_mass=0.01, search_alleles_reversed=search_reversed,
        )
        assert skipped == 0 and len(task.h) == 2
        # Align refit outputs with task.h's canonical row order (in the search allele frame).
        search_h = (1 - h_in) if search_reversed else h_in
        perm = [next(i for i, row in enumerate(search_h) if np.array_equal(row, target)) for target in task.h]
        result = task.h.copy()
        q = np.where(result == 1, 0.99, 0.01)
        sup = support_base[order][perm]
        wit = w_in[perm]
        _, proposals, _, _, _, _, _ = context_refit.finish_component(
            task, (result, q, sup, slots, {"sites": 4}, wit), observed
        )
        (proposal,) = proposals
        assert proposal.founders is not None and proposal.founder_witness is not None
        founders_kept = np.ascontiguousarray(proposal.founders[:, kept], dtype=np.int64)
        witness_kept = np.ascontiguousarray(proposal.founder_witness[:, kept], dtype=bool)
        assert founders_kept.shape == (2, 3)
        ctx = ContextFounders(founders_kept)
        assert len(ctx) == 2 and [m.tolist() for m in ctx.members] == [[0, 1], [0, 1]]
        panel_kept = (1 - raw_h[:1, kept]) if swap_alleles else raw_h[:1, kept]
        return context_witnessed(panel_kept.astype(np.int64), ctx, witness_kept)

    expected = np.array([[True, True, True]], dtype=bool)
    for order in ([0, 1], [1, 0]):
        for swap_alleles in (False, True):
            for search_reversed in (False, True):
                got = run_case(order, swap_alleles=swap_alleles, search_reversed=search_reversed)
                assert_array_equal(got, expected)

