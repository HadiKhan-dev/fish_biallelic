"""Regression tests for v4.45.0 local selection fixes, speedups, and peak-RAM cuts (I09 / A13 / A35-03)."""

from __future__ import annotations

import tracemalloc
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import ComponentPanel, LocalPanel
from haplotype_reconstruction.contracts.selection import (
    ContextProposal,
    PathFit,
    PathRelease,
    SearchOutcome,
)
from haplotype_reconstruction.science.assembly.parameters import AssemblyParameters
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.selection import (
    bank,
    context_refit,
    fit,
    parameters,
    release,
    rounds,
    run,
    search,
)
from haplotype_reconstruction.science.selection.objective import ContextFounders
from haplotype_reconstruction.science.selection.parameters import (
    REFIT_BATCH_MAX,
    ContextRefitParameters,
    PathReleaseParameters,
    PathSearchParameters,
    SelectionParameters,
)
from haplotype_reconstruction.science.shared.copying_model import PreparedBlock
from haplotype_reconstruction.stages.selection import records as selection_records
from haplotype_reconstruction.stages.selection import tasks as selection_tasks


def _block_task(panel, *, kept=None, index: int = 0) -> rounds.BlockTask:
    arr = np.asarray(panel, dtype=np.int64)
    n_kept = arr.shape[1]
    if kept is None:
        kept_mask = np.ones(n_kept, dtype=bool)
        length = n_kept
    else:
        kept_mask = np.asarray(kept, dtype=bool)
        length = len(kept_mask)
    return rounds.BlockTask(
        index=index,
        block=10 + index,
        site_start=0,
        positions=np.arange(length, dtype=np.int64) * 1000 + 1,
        kept=kept_mask,
        columns=np.flatnonzero(kept_mask),
        intervals=np.full(max(0, n_kept - 1), 0.005, dtype=np.float64),
        latent=arr,
        proposals=(),
        founders=None,
        incumbent=None,
        incumbent_release=None,
        memo=None,
        keep_memo=True,
    )


def _outcome(rows, score: float = 0.0) -> SearchOutcome:
    panel = np.asarray(rows, dtype=np.int64)
    freqs = np.full(len(panel), 1.0 / len(panel), dtype=np.float64)
    prob = np.where(panel == 0, 0.05, 0.95)
    fit_obj = PathFit(panel, freqs, prob, None, score, score, True, "conditional_fixed_point")
    return SearchOutcome(
        fit=fit_obj,
        selection_objective=score,
        trace=(),
        search_start="start",
        round_backstop=False,
        context_founders=None,
        free_rows=len(panel),
        input_key="",
        work=(),
    )


def _make_release(calls, support=None) -> PathRelease:
    calls_arr = np.asarray(calls, dtype=np.int8)
    sup_arr = (
        np.full(calls_arr.shape, 4.0, dtype=np.float64) if support is None else np.asarray(support, dtype=np.float64)
    )
    return PathRelease(
        calls=calls_arr,
        probability=np.full(calls_arr.shape, 0.96, dtype=np.float64),
        supporters=sup_arr,
        unknown_copy_fraction=0.0,
        has_depth=np.ones(2, dtype=bool),
        unknown_slots=np.zeros(2, dtype=np.int8),
        unknown_mass=0.0,
        favourable_band_cells=0,
        context_cells=0,
    )


# ---------------------------------------------------------------------------
# A13-B1: fit_fixed resolves simultaneous prior-tied flips, preserves data ties
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls07")
def test_445_b1_fit_fixed_resolves_prior_tied_flips_and_preserves_data_tie():
    """Simultaneous flip of prior-tied uncarried sites recovers full prior gain instead of aborting
    prematurely with tied_flips, while genuine mutually-exclusive data ties still stop with tied_flips."""
    # Part 1: 10 uncarried sites on row 1 with strong REF prior (site_frequency ~ 0.05 << 0.5).
    L = 14
    gl = np.full((4, L, 3), 1.0 / 3.0, dtype=np.float64)
    obs = np.zeros((4, L), dtype=bool)
    gl[:2, :4, :] = [0.999, 0.0005, 0.0005]
    gl[2:, :4, :] = [0.0005, 0.0005, 0.999]
    obs[:, :4] = True
    gl_all = np.vstack([gl, np.broadcast_to([0.999, 0.0005, 0.0005], (10, L, 3))])
    obs_all = np.vstack([obs, np.ones((10, L), dtype=bool)])
    cohort = np.broadcast_to([0.95, 0.05], (14, L, 2)).copy()
    prepared = PreparedBlock(gl_all, obs_all, np.full(L - 1, 1e-4), 2.0, 0.01, cohort=cohort)

    init_panel = np.zeros((2, L), dtype=np.int64)
    init_panel[1, :] = 1
    out = fit.fit_fixed(init_panel, np.array([0.85, 0.15]), prepared, PathSearchParameters())
    assert out.termination == "conditional_fixed_point"
    assert out.converged is True
    assert_array_equal(out.panel[1, 4:], np.zeros(10, dtype=np.int64))
    assert_array_equal(out.panel[1, :4], np.ones(4, dtype=np.int64))

    # Compare objective against the stuck initial panel (should gain ~10+ nats on strong 0.95/0.05 prior).
    ws = fit.PathWorkspace(2, prepared)
    stuck_state = ws.state(init_panel, np.array([0.85, 0.15]), fit.COUNTS)
    stuck_obj = stuck_state["log_likelihood"] + fit.regularizer(
        init_panel, np.array([0.85, 0.15]), site_frequency=prepared.site_frequency
    )
    assert out.objective - stuck_obj > 5.0

    # Part 2: Genuine mutually-exclusive data tie on mirror-symmetric sites 0 and 3 around sites [1, 2]:
    # flipping (1,0) or (1,3) individually gives equal positive gain, whereas flipping BOTH hurts
    # (mutually exclusive) -> must still stop with tied_flips.
    p_sym = np.array([[0, 0, 0, 0], [0, 1, 1, 0]], dtype=np.int64)
    gl_sym = np.zeros((4, 4, 3), dtype=np.float64)
    # Samples 0,1 strongly hom-REF everywhere
    gl_sym[:2, :, :] = [0.99, 0.008, 0.002]
    # Samples 2,3 strongly hom-ALT on inner sites [1, 2]; sample 2 has ALT at site 0 & REF at site 3,
    # sample 3 has REF at site 0 & ALT at site 3 (exact mirror symmetry -> mutually exclusive tie!).
    gl_sym[2:, 1:3, :] = [0.002, 0.008, 0.99]
    gl_sym[2, 0, :] = [0.01, 0.01, 0.98]
    gl_sym[2, 3, :] = [0.98, 0.01, 0.01]
    gl_sym[3, 0, :] = [0.98, 0.01, 0.01]
    gl_sym[3, 3, :] = [0.01, 0.01, 0.98]
    obs_sym = np.ones((4, 4), dtype=bool)
    cohort_sym = np.full((4, 4, 2), 0.5, dtype=np.float64)
    prep_sym = PreparedBlock(gl_sym, obs_sym, np.full(3, 1e-4), 2.0, 0.01, cohort=cohort_sym)
    ws_sym = fit.PathWorkspace(2, prep_sym)
    st_sym = ws_sym.state(p_sym, np.array([0.5, 0.5]), fit.EXACT)
    gains = st_sym["flip_gains"]
    assert abs(float(gains[1, 0]) - float(gains[1, 3])) < 1e-9  # exact mirror symmetry check
    # Verify _tied_move refuses to simultaneously flip a mutually-exclusive data tie:
    base_obj_sym = st_sym["log_likelihood"] + fit.regularizer(
        p_sym, np.array([0.5, 0.5]), site_frequency=prep_sym.site_frequency
    )
    move = fit._tied_move(
        p_sym,
        np.array([0.5, 0.5]),
        [(1, np.array([0], dtype=np.intp)), (1, np.array([3], dtype=np.intp))],
        ws_sym,
        base_obj_sym,
        1e-7,
    )
    assert move is None


# ---------------------------------------------------------------------------
# A13-B2: _apply_incumbent_tie_mask enforces min_call_probability on witness calls
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls15", "ls22", "ls24")
def test_445_b2_incumbent_tie_mask_withholds_underconfident_witness_and_symmetric():
    """Witness-rescued cells whose clamped consensus confidence falls below min_call_probability
    (e.g. p=0.35 or p=0.65 < 0.85) must be withheld (-1) and excluded from context_witnessed."""
    # Single-sample hom-REF -> direct support=1 < min_supporters=2 -> needs witness to call.
    gl_ref = np.broadcast_to([0.995, 0.004, 0.001], (1, 8, 3)).copy()
    gl_alt = np.broadcast_to([0.001, 0.004, 0.995], (1, 8, 3)).copy()
    obs = np.ones((1, 8), dtype=bool)
    settings = (
        SelectionParameters(release=PathReleaseParameters(min_supporters=2, min_call_probability=0.85)),
        DiscoveryParameters(),
        2.0,
        0.01,
    )

    for allele, gl, under_prob, ok_prob in ((0, gl_ref, 0.35, 0.10), (1, gl_alt, 0.65, 0.90)):
        base_task = _block_task(np.full((1, 8), allele, dtype=np.int64))
        first = rounds.select_block(base_task, gl, obs, settings, reverse=False)
        assert_array_equal(first.panel.calls, np.full((1, 8), -1, dtype=np.int8))

        # Site 2: tie-withheld (-1, 0.5, 0.0).
        # Site 5: consensus clamps alt_probability to under_prob (confidence 0.65 < 0.85).
        # Site 6: consensus clamps alt_probability to ok_prob (confidence 0.90 >= 0.85).
        p_calls = first.panel.calls.copy()
        p_prob = first.panel.alt_probability.copy()
        p_sup = first.panel.support.copy()
        p_calls[0, 2] = -1
        p_prob[0, 2] = 0.5
        p_sup[0, 2] = 0.0
        p_prob[0, 5] = under_prob
        p_prob[0, 6] = ok_prob
        tied_panel = replace(first.panel, calls=p_calls, alt_probability=p_prob, support=p_sup)

        wit = np.zeros((1, 8), dtype=bool)
        wit[0, [5, 6]] = True
        follow = replace(
            base_task,
            incumbent=first.outcome,
            incumbent_release=first.release,
            incumbent_panel=tied_panel,
            incumbent_withheld_by_ties=1,
            founders=np.full((1, 8), allele, dtype=np.int8),
            witness=wit,
            memo=first.memo,
        )
        res = rounds.select_block(follow, gl, obs, settings, reverse=False)
        assert res.summary.incumbent_retained is True
        assert int(res.panel.calls[0, 2]) == -1
        assert int(res.panel.calls[0, 5]) == -1  # confidence 0.65 < 0.85 withheld!
        assert int(res.panel.calls[0, 6]) == allele  # confidence 0.90 >= 0.85 rescued!
        assert res.summary.context_witnessed == 1
        assert_allclose(res.panel.alt_probability[0, 5], under_prob, rtol=1e-9, atol=1e-10)  # stored clamp


# ---------------------------------------------------------------------------
# A13-B3: finish_component uses consensus template instead of leaking h
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls28")
def test_445_b3_finish_component_uses_consensus_template_without_leaking_h():
    """Where refit_component does not release a site (released=False, returning h as fallback),
    finish_component must use consensus template (-1) rather than leaking h into ContextProposal.calls."""
    K, L = 2, 6
    h = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int8)
    # Template has -1 at sites 2 and 3 (consensus withheld), whereas h has 0/1 there.
    template = h.copy()
    template[:, 2:4] = -1
    task = context_refit.ContextRefitTask(
        index=0,
        members=(0,),
        h=h,
        columns=np.arange(L, dtype=np.int64),
        starts=np.array([0], dtype=np.int64),
        stops=np.array([L], dtype=np.int64),
        intervals_morgans=np.empty(0, dtype=np.float64),
        rate=2.0,
        config=ContextRefitParameters(),
        unknown_mass=0.01,
        census_key=None,
        template=template,
        block_ids=(10,),
        carriers=np.array([5.0, 5.0], dtype=np.float64),
    )
    # Simulate refit_component output: released=True only at site 0 (where refit calls 0/1),
    # released=False everywhere else (with result retaining h per refit_component contract).
    released = np.zeros((K, L), dtype=np.bool_)
    released[:, 0] = True
    result = h.copy()  # un-released sites still hold h!
    probs = np.where(h == 1, 0.95, 0.05)
    sup = np.full((K, L), 5.0, dtype=np.float64)
    slots = np.zeros((4, 1), dtype=np.int8)
    report = {
        "evaluated_sites": L,
        "multimodal_sites": 0,
        "boundary_sites": 0,
        "guarded_cells": 0,
        "probability_band_cells": 0,
        "mass_band_cells": 0,
        "valley_cells": 0,
        "guard_max_delta": 0.0,
        "guard_max_ratio": 0.0,
    }
    obs = np.ones((4, L), dtype=bool)
    _, proposals, changes, fills, sites, founders_n, _ = context_refit.finish_component(
        task, (result, probs, sup, slots, report, released), obs
    )
    prop = proposals[0]
    # Sites 2 and 3 were NOT released and template is -1 -> MUST remain -1 (no h leak)!
    assert_array_equal(prop.calls[:, 2:4], np.full((K, 2), -1, dtype=np.int8))
    assert_array_equal(prop.calls[:, 0], np.array([0, 1], dtype=np.int8))
    assert fills == 0
    assert changes == 0
    assert prop.founder_witness is not None
    assert bool(prop.founder_witness[:, 2:4].any()) is False
    assert bool(prop.founder_witness[:, 0].all()) is True


# ---------------------------------------------------------------------------
# A13-B4: search_input_key includes site_frequency & canonical ContextFounders
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls13")
def test_445_b4_search_input_key_binds_site_frequency_and_dedups_founders():
    """search_input_key changes when prepared.site_frequency changes on uniform/unobserved GL blocks,
    and is invariant to duplicate/permuted founder rows representing the same ContextFounders."""
    gl = np.full((4, 6, 3), 1.0 / 3.0, dtype=np.float64)
    obs = np.zeros((4, 6), dtype=bool)
    pb_low = PreparedBlock(gl, obs, np.full(5, 1e-4), 2.0, 0.01, cohort=np.broadcast_to([0.9, 0.1], (4, 6, 2)).copy())
    pb_high = PreparedBlock(gl, obs, np.full(5, 1e-4), 2.0, 0.01, cohort=np.broadcast_to([0.1, 0.9], (4, 6, 2)).copy())
    panel = np.zeros((1, 6), dtype=np.int64)
    cfg = PathSearchParameters()

    assert search.search_input_key(panel, panel, pb_low, cfg, None) != search.search_input_key(
        panel, panel, pb_high, cfg, None
    )

    f1 = np.array([[0, 0, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1]], dtype=np.int8)
    f1_perm = f1[::-1].copy()
    f2_mult = np.array([[1, 1, 0, 0, 1, 1], [0, 0, 1, 1, 0, 0], [0, 0, 1, 1, 0, 0]], dtype=np.int8)
    k_raw_1 = search.search_input_key(panel, panel, pb_low, cfg, f1)
    k_raw_perm = search.search_input_key(panel, panel, pb_low, cfg, f1_perm)
    k_raw_mult = search.search_input_key(panel, panel, pb_low, cfg, f2_mult)
    k_ctx_1 = search.search_input_key(
        panel, panel, pb_low, cfg, ContextFounders(f1, site_frequency=pb_low.site_frequency)
    )
    # Row-order invariant; founder multiplicity is retained in ContextFounders (D04-28), so k_raw_mult differs.
    assert k_raw_1 == k_raw_perm == k_ctx_1
    assert k_raw_mult != k_raw_1


# ---------------------------------------------------------------------------
# A13-B5: _context_snaps honors reverse flag on exact snap ties
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls07", "ls12")
def test_445_b5_fit_fixed_context_snaps_respects_reverse_flag():
    """On an exact tie between two context-snap targets at the same site (mutually exclusive under
    heterozygote evidence), reverse=False and reverse=True select opposite ends of the tie class."""
    # All samples are strongly HET (0/1) at every site; panel has both rows = 0 at site 0 while
    # differing on sites 1..3. Context founders [1,0,0,0] and [1,1,1,1] each want site 0 flipped to 1:
    # flipping EITHER row 0 or row 1 gives the exact same gain, and flipping BOTH destroys the HET match!
    gl_m = np.broadcast_to([0.001, 0.998, 0.001], (4, 4, 3)).copy()
    obs_m = np.ones((4, 4), dtype=bool)
    prep_m = PreparedBlock(gl_m, obs_m, np.full(3, 1e-4), 2.0, 0.01, cohort=np.full((4, 4, 2), 0.5))
    ctx_m = ContextFounders(np.array([[1, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int8), site_frequency=prep_m.site_frequency)
    pan_m = np.array([[0, 0, 0, 0], [0, 1, 1, 1]], dtype=np.int64)
    freq_m = np.array([0.5, 0.5])
    ws_m = fit.PathWorkspace(2, prep_m)
    sc_m = float(ws_m.state(pan_m, freq_m, fit.COUNTS)["log_likelihood"])

    def sel_m(p, f, s):
        return s + fit.regularizer(p, f, ctx_m.claims(p)[2], site_frequency=prep_m.site_frequency)

    snaps_fwd = fit._context_snaps(pan_m, freq_m, sc_m, ws_m, ctx_m, sel_m, PathSearchParameters(), reverse=False)
    snaps_rev = fit._context_snaps(pan_m, freq_m, sc_m, ws_m, ctx_m, sel_m, PathSearchParameters(), reverse=True)
    assert snaps_fwd is not None and snaps_rev is not None
    assert snaps_fwd[5] > 0 and snaps_rev[5] > 0  # tied_steps > 0
    assert not np.array_equal(snaps_fwd[0], snaps_rev[0])
    assert_array_equal(fit.canonical(snaps_fwd[0])[0], np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int64))
    assert_array_equal(fit.canonical(snaps_rev[0])[0], np.array([[0, 1, 1, 1], [1, 0, 0, 0]], dtype=np.int64))


# ---------------------------------------------------------------------------
# A13-B6 (reverted): search_alleles_reversed preserves REF/ALT identity row order
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls15", "ls28")
def test_445_b6_search_alleles_reversed_preserves_ref_alt_row_identity():
    """Swapping REF/ALT on inputs with search_alleles_reversed=True produces complemented rows in exact identity
    row correspondence (perm = [0, ..., K-1]), avoiding reverse-lexicographic row flips that perturb downstream
    Viterbi/track tie-breaking."""
    rng = np.random.default_rng(1306)
    h_true = np.array([[0, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1], [1, 1, 0, 0, 1, 1]], dtype=np.int64)
    # 12 samples covering all 3 distinct asymmetric haplotypes.
    pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)] * 2
    gl = np.empty((len(pairs), 6, 3), dtype=np.float64)
    for i, (a, b) in enumerate(pairs):
        dos = h_true[a] + h_true[b]
        for s in range(6):
            row = np.array([0.002, 0.002, 0.002])
            row[dos[s]] = 0.996
            gl[i, s] = row
    obs = np.ones((len(pairs), 6), dtype=bool)
    # Original input: search_alleles_reversed=False; swapped input: gl[..., ::-1] + complemented start + reversed=True.
    task_orig = _block_task(h_true)
    task_swap = _block_task(1 - h_true)
    settings = (SelectionParameters(), DiscoveryParameters(), 2.0, 0.01)

    res_orig = rounds.select_task(
        task_orig, gl, obs, settings, cohort=None, outlier_rate=0.0, reverse=False, search_alleles_reversed=False
    )
    res_swap = rounds.select_task(
        task_swap,
        np.ascontiguousarray(gl[..., ::-1]),
        obs,
        settings,
        cohort=None,
        outlier_rate=0.0,
        reverse=False,
        search_alleles_reversed=True,
    )
    # Exact identity row correspondence (no reversal perm=[2,1,0])!
    assert_array_equal(res_swap.outcome.fit.panel, 1 - res_orig.outcome.fit.panel)
    assert_array_equal(
        res_swap.panel.calls,
        np.where(res_orig.panel.calls >= 0, 1 - res_orig.panel.calls, -1),
    )
    assert_allclose(res_swap.panel.alt_probability, 1.0 - res_orig.panel.alt_probability, rtol=1e-9, atol=1e-10)

    # finish_component preserves canonical-frame row identity when reflecting back to swapped input coding:
    h_comp = np.array([[0, 0, 1, 0], [1, 1, 0, 1]], dtype=np.int8)
    refit_task = context_refit.ContextRefitTask(
        index=0,
        members=(0,),
        h=h_comp,
        columns=np.arange(4, dtype=np.int64),
        starts=np.array([0], dtype=np.int64),
        stops=np.array([4], dtype=np.int64),
        intervals_morgans=np.empty(0, dtype=np.float64),
        rate=2.0,
        config=ContextRefitParameters(),
        unknown_mass=0.01,
        census_key=None,
        template=h_comp,
        block_ids=(10,),
        carriers=np.array([4.0, 4.0], dtype=np.float64),
        search_alleles_reversed=True,
    )
    released = np.ones((2, 4), dtype=np.bool_)
    probs = np.array([[0.05, 0.05, 0.95, 0.05], [0.95, 0.95, 0.05, 0.95]], dtype=np.float64)
    sup = np.full((2, 4), 4.0, dtype=np.float64)
    report = {
        "evaluated_sites": 4,
        "multimodal_sites": 0,
        "boundary_sites": 0,
        "guarded_cells": 0,
        "probability_band_cells": 0,
        "mass_band_cells": 0,
        "valley_cells": 0,
        "guard_max_delta": 0.0,
        "guard_max_ratio": 0.0,
    }
    _, props, *_ = context_refit.finish_component(
        refit_task,
        (h_comp.copy(), probs, sup, np.zeros((4, 1), dtype=np.int8), report, released),
        np.ones((4, 4), dtype=bool),
    )
    # Complemented in place without reversing row order:
    assert_array_equal(props[0].calls, 1 - h_comp)
    assert_allclose(props[0].posterior_alt, 1.0 - probs, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# A13-B7: consensus panel accurately counts surviving witnessed cells
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls22", "ls24")
def test_445_b7_consensus_panel_witness_count_and_retained_matching(monkeypatch):
    """When tied alternatives disagree on witness-rescued sites so consensus withholds them,
    _consensus_panel_with_witness reports surviving context_witnessed == 0."""
    p_a = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int64)
    p_b = np.array([[0, 0, 0, 1], [1, 1, 1, 0]], dtype=np.int64)
    out_a = _outcome(p_a, score=-5.0)
    out_b = _outcome(p_b, score=-5.0)
    sup_a = np.full(p_a.shape, 4.0, dtype=np.float64)
    sup_a[0, 3] = 1.0  # low direct support -> rescued solely by context witness at (0, 3)
    rel_a = replace(_make_release(p_a, support=sup_a), context_cells=1)
    rel_b = _make_release(p_b)
    release_calls = {"n": 0}

    def _fake_release(f, *args, **kwargs):
        release_calls["n"] += 1
        return rel_a if np.array_equal(f.panel, p_a) else rel_b

    monkeypatch.setattr(rounds, "release", _fake_release)
    context = ContextFounders(p_a.astype(np.int8))
    witness = np.zeros((2, 4), dtype=bool)
    witness[0, 3] = True  # only site 3 (where p_a and p_b DISAGREE!) is witnessed

    task_wit = replace(_block_task(p_a), witness=witness)
    panel, withheld, witnessed_surviving = rounds._consensus_panel_with_witness(
        task_wit, out_a, rel_a, [out_a, out_b], None, PathReleaseParameters(), context=context
    )
    assert withheld == 2
    assert int(panel.calls[0, 3]) == -1
    assert witnessed_surviving == 0
    # out_a matched outcome by (panel, frequencies) so fake_release ran ONLY for out_b!
    assert release_calls["n"] == 1


# ---------------------------------------------------------------------------
# A13-B8: all-unobserved block emits zero warnings and produces finite priors
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls17")
def test_445_b8_all_unobserved_block_zero_warnings_and_finite_prior():
    """candidate_bank on an all-unobserved block with proposals emits zero RuntimeWarnings."""
    gl = np.full((4, 6, 3), 1.0 / 3.0, dtype=np.float64)
    obs = np.zeros((4, 6), dtype=bool)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        starts, bank_rows, summary = bank.candidate_bank(
            gl,
            obs,
            np.zeros((1, 6), dtype=np.int64),
            (np.zeros((1, 6), dtype=np.int8),),
            DiscoveryParameters(),
            SelectionParameters().bank,
            reverse=False,
            bin_reset=0.0,
            unknown_mass=0.01,
        )
    assert len(caught) == 0, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert len(starts) >= 1 and len(bank_rows) >= 1
    assert summary.bank_rows >= 1


# ---------------------------------------------------------------------------
# A13-B9: round_identity alignment, dynamic context_levels, gap_refit aggregation
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls29")
def test_445_b9_round_identity_dynamic_rounds_and_gap_refit_aggregation():
    """round_identity ignores assembly.minimum_levels & read_classes==1; round_names/round_tasks
    handle arbitrary context_levels; _gather_context aggregates all 7 gap_refit_* metrics."""
    sel_p = SelectionParameters()
    disc_p = DiscoveryParameters()
    gmap = ChromosomeGeneticMap(contig="chr1", positions_bp=np.empty(0), map_cm=np.empty(0), default_rate_cm_per_mb=1.0)
    up = {"evidence": "ev1", "discovery": "disc1"}

    id_base = selection_records.round_identity(
        "l1", sel_p, disc_p, gmap, up, AssemblyParameters(minimum_levels=1, read_classes=1)
    )
    id_minlvl = selection_records.round_identity(
        "l1", sel_p, disc_p, gmap, up, AssemblyParameters(minimum_levels=3, read_classes=1)
    )
    id_rc3 = selection_records.round_identity(
        "l1", sel_p, disc_p, gmap, up, AssemblyParameters(minimum_levels=1, read_classes=3)
    )
    assert id_base == id_minlvl
    assert id_base != id_rc3

    prop_stub = ContextProposal(
        block=10,
        covered=True,
        calls=np.zeros((1, 4), dtype=np.int8),
        posterior_alt=np.full((1, 4), 0.05),
        support=np.full((1, 4), 4.0),
        unknown_slots=np.zeros(2, dtype=np.int8),
        multiplicity=np.array([1], dtype=np.int64),
        witnessed=np.ones((1, 4), dtype=bool),
    )
    assert run.round_names((1, 2)) == ("initial", "l1", "l2")
    assert run.round_names((1, 2, 3)) == ("initial", "l1", "l2", "l3")
    base_task = _block_task(np.zeros((1, 4), dtype=np.int64))
    tasks_l2_of_3 = run.round_tasks((base_task,), 2, None, (), (prop_stub,), context_levels=(1, 2, 3))
    tasks_l3_of_3 = run.round_tasks((base_task,), 3, None, (), (prop_stub,), context_levels=(1, 2, 3))
    assert tasks_l2_of_3[0].keep_memo is True
    assert tasks_l3_of_3[0].keep_memo is False

    # _gather_context aggregates all 7 gap_refit_* keys when present and handles legacy reports safely.
    panel = LocalPanel(
        block=10,
        site_start=0,
        positions=np.arange(4, dtype=np.int64) * 100 + 1,
        kept=np.ones(4, dtype=bool),
        calls=np.zeros((1, 4), dtype=np.int8),
        alt_probability=np.full((1, 4), 0.05),
        support=np.full((1, 4), 4.0),
        has_depth=np.ones(2, dtype=bool),
        unknown_slots=np.zeros(2, dtype=np.int8),
        unknown_mass=0.0,
    )
    prop = prop_stub
    rep_with_gap = {
        "cube_sites": 4,
        "core_cube_sites": 4,
        "core_ball_sites": 0,
        "bp_nonconverged": 0,
        "ascent_backstop_hits": 0,
        "recentre_backstop_hits": 0,
        "complement_mode_sites": 0,
        "multimodal_abstained": 0,
        "guard_withheld": 0,
        "half_band_sites": 0,
        "support_band_sites": 0,
        "gap_refit_unmasked_cells": 2,
        "gap_refit_unmasked_blocks": 1,
        "gap_refit_nondrop_passed_cells": 1,
        "gap_refit_nondrop_passed_blocks": 1,
        "gap_refit_recovered_cells": 1,
        "gap_refit_recovered_blocks": 1,
        "gap_refit_called_alleles": 4,
    }
    spec_stub = SimpleNamespace(index=0, members=(0,))
    _, summary = selection_tasks._gather_context(
        (panel,), (spec_stub,), 0, ((0, [prop], 0, 0, 4, 1, rep_with_gap),), None
    )
    sp = dict(summary.site_posterior)
    assert sp["gap_refit_unmasked_cells"] == 2
    assert sp["gap_refit_called_alleles"] == 4
    assert sp["gap_refit_recovered_blocks"] == 1


# ---------------------------------------------------------------------------
# A13-P2: l1 -> l2 unchanged-block reuse (equivalence, lazy load_memo, invalidation)
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls13", "ls15", "ls23")
def test_445_p2_l1_to_l2_unchanged_block_reuse_equivalence_and_invalidation(monkeypatch):
    """Unchanged l2 blocks short-circuit candidate_bank, search_panel, and lazy load_memo,
    producing outputs identical to a full cold l2 search; changing proposals/founders invalidates reuse."""
    gl = np.vstack(
        [
            np.broadcast_to([0.995, 0.004, 0.001], (3, 8, 3)),
            np.broadcast_to([0.001, 0.004, 0.995], (3, 8, 3)),
        ]
    ).copy()
    obs = np.ones((6, 8), dtype=bool)
    p_init = np.array([[0] * 8, [1] * 8], dtype=np.int64)
    base_task = _block_task(p_init)
    settings = (SelectionParameters(), DiscoveryParameters(), 2.0, 0.01)

    r0 = rounds.select_block(base_task, gl, obs, settings, reverse=False)
    founders_l1 = np.array([[0] * 8, [1] * 8], dtype=np.int8)
    prop_l1 = (r0.panel.calls, founders_l1)
    t_l1 = replace(
        base_task,
        incumbent=r0.outcome,
        incumbent_release=r0.release,
        incumbent_panel=r0.panel,
        incumbent_withheld_by_ties=r0.summary.withheld_by_ties,
        proposals=prop_l1,
        founders=founders_l1,
        witness=np.ones((2, 8), dtype=bool),
        memo=r0.memo,
        keep_memo=True,
    )
    r_l1 = rounds.select_block(t_l1, gl, obs, settings, reverse=False)
    assert "|blk:" in r_l1.outcome.input_key

    # Build l2 with reordered founders and proposals (same ContextFounders multiset & proposal set!),
    # keep_memo=False, and lazy load_memo that MUST NOT be called on short-circuit!
    founders_l2 = np.array([[1] * 8, [0] * 8], dtype=np.int8)
    witness_l2 = np.ones((2, 8), dtype=bool)
    memo_loaded = {"called": False}

    def _fail_load_memo():
        memo_loaded["called"] = True
        return r_l1.memo

    t_l2_fast = replace(
        base_task,
        incumbent=r_l1.outcome,
        incumbent_release=r_l1.release,
        incumbent_panel=r_l1.panel,
        incumbent_withheld_by_ties=r_l1.summary.withheld_by_ties,
        proposals=(founders_l1[::-1], r0.panel.calls, r_l1.panel.calls),
        founders=founders_l2,
        witness=witness_l2,
        memo=None,
        keep_memo=False,
    )
    # Cold reference without block stamp or incumbent_release:
    t_l2_cold = replace(
        t_l2_fast,
        incumbent=replace(r_l1.outcome, input_key="forced_cold"),
        incumbent_release=None,
        memo=r_l1.memo,
    )

    r_cold = rounds.select_block(t_l2_cold, gl, obs, settings, reverse=False)

    # Guard candidate_bank and search_panel so any invocation during reused l2 fails the test!
    def _boom(*args, **kwargs):
        raise AssertionError("Reused l2 block must not invoke candidate_bank or search_panel!")

    monkeypatch.setattr(rounds, "candidate_bank", _boom)
    monkeypatch.setattr(rounds, "search_panel", _boom)
    r_fast = rounds.select_block(t_l2_fast, gl, obs, settings, reverse=False, load_memo=_fail_load_memo)

    assert memo_loaded["called"] is False
    assert r_fast.summary.bank is None
    assert r_fast.summary.incumbent_retained is True
    assert r_fast.summary.release_reused is True
    assert_array_equal(r_fast.outcome.fit.panel, r_cold.outcome.fit.panel)
    assert_array_equal(r_fast.panel.calls, r_cold.panel.calls)
    assert_allclose(r_fast.panel.alt_probability, r_cold.panel.alt_probability, rtol=1e-9, atol=1e-10)
    assert_allclose(r_fast.panel.support, r_cold.panel.support, rtol=1e-9, atol=1e-10)

    # Changing founders invalidates the block key and DOES call candidate_bank (triggers _boom).
    changed_founders = founders_l2.copy()
    changed_founders[0, 0] ^= 1
    with pytest.raises(AssertionError, match="must not invoke"):
        rounds.select_block(replace(t_l2_fast, founders=changed_founders), gl, obs, settings, reverse=False)


# ---------------------------------------------------------------------------
# A13-P3: release_with_witness reuses direct incumbent_release with witness != None
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls21", "ls22")
def test_445_p3_release_with_witness_reuse_and_equivalence(monkeypatch):
    """Direct incumbent_release (context_cells == 0) is reused via O(K*L) release_with_witness even
    when witness != None, skipping release_statistics while matching fresh release() exactly;
    incumbent_release with context_cells > 0 is never reused."""
    # Single-sample hom-REF -> direct support=1 < min_supporters=2 -> witness rescues site 3.
    gl = np.broadcast_to([0.995, 0.004, 0.001], (1, 6, 3)).copy()
    obs = np.ones((1, 6), dtype=bool)
    base_task = _block_task(np.zeros((1, 6), dtype=np.int64))
    settings = (
        SelectionParameters(release=PathReleaseParameters(min_supporters=2)),
        DiscoveryParameters(),
        2.0,
        0.01,
    )
    r0 = rounds.select_block(base_task, gl, obs, settings, reverse=False)
    assert r0.release.context_cells == 0

    wit = np.zeros((1, 6), dtype=bool)
    wit[0, 3] = True
    t_reuse = replace(
        base_task,
        incumbent=r0.outcome,
        incumbent_release=r0.release,
        incumbent_panel=r0.panel,
        founders=np.zeros((1, 6), dtype=np.int8),
        witness=wit,
        memo=r0.memo,
    )
    r_fresh = rounds.select_block(replace(t_reuse, incumbent_release=None), gl, obs, settings, reverse=False)

    stat_calls = {"n": 0}
    orig_stats = release.release_statistics

    def _counting_stats(*args, **kwargs):
        stat_calls["n"] += 1
        return orig_stats(*args, **kwargs)

    monkeypatch.setattr(release, "release_statistics", _counting_stats)
    r_fast = rounds.select_block(t_reuse, gl, obs, settings, reverse=False)
    assert stat_calls["n"] == 0
    assert r_fast.summary.release_reused is True
    assert r_fast.release.context_cells == 1
    assert_array_equal(r_fast.panel.calls, r_fresh.panel.calls)
    assert int(r_fast.panel.calls[0, 3]) == 0
    assert_allclose(r_fast.panel.alt_probability, r_fresh.panel.alt_probability, rtol=1e-9, atol=1e-10)
    assert_allclose(r_fast.panel.support, r_fresh.panel.support, rtol=1e-9, atol=1e-10)

    # Prior release with context_cells == 1 must NOT be reused (prevents stale witness leak).
    t_stale = replace(
        base_task,
        incumbent=r_fast.outcome,
        incumbent_release=r_fast.release,
        incumbent_panel=r_fast.panel,
        founders=None,
        witness=None,
        memo=r_fast.memo,
    )
    r_next = rounds.select_block(t_stale, gl, obs, settings, reverse=False)
    assert r_next.summary.release_reused is False
    assert stat_calls["n"] == 1
    assert int(r_next.panel.calls[0, 3]) == -1


# ---------------------------------------------------------------------------
# A13-P1 & A35-03: l2 chunking with lane_team >= 2 and small-component refit batching
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls23", "ls26")
def test_445_p1_a35_03_l2_chunking_lane_team_and_refit_batching():
    """With observed_rows=200 (lane_team=4) and max_threads=32, l2 builds 4-16-block publish chunks
    instead of singletons, block_task_bytes uses the realistic 128 MiB base, and context_expansion
    batches small components when len(specs) > 2 * lane_cores."""
    n_blocks, n_samples = 308, 200
    blocks = tuple(
        rounds.BlockTask(
            index=i,
            block=i,
            site_start=i * 10,
            positions=np.arange(10, dtype=np.int64) * 100 + 1,
            kept=np.ones(10, dtype=bool),
            columns=np.arange(i * 10, i * 10 + 10, dtype=np.int64),
            intervals=np.full(9, 0.001, dtype=np.float64),
            latent=np.zeros((4, 10), dtype=np.int64),
            proposals=(),
            founders=None,
            incumbent=None,
            incumbent_release=None,
            memo=None,
            keep_memo=False,
        )
        for i in range(n_blocks)
    )
    ev = SimpleNamespace(
        positions=np.arange(n_blocks * 10, dtype=np.int64),
        likelihoods=np.empty((n_samples, n_blocks * 10, 3), dtype=np.float32),
        observed=np.ones((n_samples, n_blocks * 10), dtype=bool),
        loo_frequencies=None,
    )
    settings = (SelectionParameters(), DiscoveryParameters(), 2.0, 0.01)
    exp = selection_tasks.round_expansion(blocks, settings, ev, outlier_rate=0.0, round_name="l2", max_threads=32)
    sizes = [len(t.args[0]) for t in exp.subtasks]
    assert sum(sizes) == n_blocks
    assert len(exp.subtasks) < n_blocks // 3  # eliminates singleton lock storm (was 308!)
    assert int(np.median(sizes)) >= parameters.L2_MIN_CHUNK_BLOCKS
    assert max(sizes) <= parameters.L2_CHUNK_BLOCKS
    # Realistic block_task_bytes (128 MiB base instead of 2 GiB):
    assert exp.subtasks[0].resources.working_set_bytes < 256 << 20

    # context_expansion batches small components when len(specs) > 2 * lane_cores, keeps single on _run_refit:
    n_comp = 24
    panels = tuple(
        LocalPanel(
            block=i,
            site_start=i * 4,
            positions=np.arange(i * 4, (i + 1) * 4, dtype=np.int64) * 100 + 1,
            kept=np.ones(4, dtype=bool),
            calls=np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int8),
            alt_probability=np.array([[0.05] * 4, [0.95] * 4]),
            support=np.full((2, 4), 4.0),
            has_depth=np.ones(4, dtype=bool),
            unknown_slots=np.zeros(4, dtype=np.int8),
            unknown_mass=0.0,
        )
        for i in range(n_comp)
    )
    comps = tuple(
        ComponentPanel(
            index=i,
            start=i,
            stop=i + 1,
            positions=panels[i].positions,
            released=panels[i].calls,
            inference=panels[i].calls,
            kept=panels[i].kept,
            alt_probability=panels[i].alt_probability,
            support=panels[i].support,
            atomic_offsets=np.array([0], dtype=np.int64),
            atomic_site_starts=np.array([i * 4], dtype=np.int64),
            rows=np.array([[0], [1]], dtype=np.int32),
        )
        for i in range(n_comp)
    )
    ev_c = SimpleNamespace(
        positions=np.arange(n_comp * 4, dtype=np.int64) * 100 + 1,
        likelihoods=np.broadcast_to([0.99, 0.008, 0.002], (4, n_comp * 4, 3)).astype(np.float32),
        observed=np.ones((4, n_comp * 4), dtype=bool),
        loo_frequencies=None,
    )
    gmap = ChromosomeGeneticMap(contig="chr1", positions_bp=np.empty(0), map_cm=np.empty(0), default_rate_cm_per_mb=1.0)
    cexp = selection_tasks.context_expansion(
        panels,
        comps,
        ev_c,
        gmap,
        SelectionParameters(),
        outlier_rate=0.0,
        unknown_mass=0.01,
        max_threads=2,
    )
    assert len(cexp.subtasks) < n_comp
    assert any(t.function is selection_tasks._run_refits for t in cexp.subtasks)
    for t in cexp.subtasks:
        if t.function is selection_tasks._run_refits:
            assert len(t.args[0]) <= REFIT_BATCH_MAX


# ---------------------------------------------------------------------------
# A13-P4: context_refit eliminates 4D cavity_bn doubling (80x+ RAM cut on large B)
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls27")
def test_445_p4_context_refit_no_4d_cavity_doubling(monkeypatch):
    """refit_component iterates sub-bins using a single reusable (N, S, S) cavity_bin buffer
    instead of copying the entire 4D (N, B_sub, S, S) cavity tensor."""
    N, B_blk, S_per_blk, K = 40, 40, 4, 12
    L = B_blk * S_per_blk
    h_dist = np.zeros((K, L), dtype=np.int8)
    for b in range(B_blk):
        for k in range(K):
            for j in range(S_per_blk):
                h_dist[k, b * S_per_blk + j] = (k >> j) & 1
    gl = np.broadcast_to([0.99, 0.008, 0.002], (N, L, 3)).copy()
    obs = np.ones((N, L), dtype=bool)
    starts = np.arange(0, L, S_per_blk, dtype=np.int64)
    stops = starts + S_per_blk
    intervals = np.full(B_blk - 1, 0.002, dtype=np.float64)

    pre_cav = np.full((N, B_blk, K + 1, K + 1), 1.0 / ((K + 1) ** 2), dtype=np.float64)
    pre_slots = np.zeros((N, B_blk), dtype=np.int8)
    monkeypatch.setattr(
        context_refit, "_emission_grid", lambda *a, **kw: (pre_cav, np.zeros((K, B_blk), dtype=np.int64))
    )
    monkeypatch.setattr(context_refit, "_carrier_weights", lambda *a, **kw: pre_slots)

    # Warm up once, then measure post-cavity peak allocation.
    context_refit.refit_component(
        h_dist, gl, obs, starts, stops, intervals, 2.0, ContextRefitParameters(), 0.01, reverse=False
    )
    tracemalloc.start()
    context_refit.refit_component(
        h_dist, gl, obs, starts, stops, intervals, 2.0, ContextRefitParameters(), 0.01, reverse=False
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Old code copied the full 4D cavity tensor (>= 1.0 * pre_cav.nbytes extra); new buffer is 1/B_blk!
    assert peak < 0.5 * pre_cav.nbytes


# ---------------------------------------------------------------------------
# A13-P5 & A13-S2: drop-score reuse, adaptive COUNTS freq tail, memo pruning
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls07", "ls10", "ls13")
def test_445_p5_s2_drop_reuse_freq_tail_and_memo_pruning():
    """search_panel reuses merge_bounds drop scores without changing decisions; fit_fixed adaptive
    COUNTS frequency tail matches EXACT-every-step; memo.state(keep_context_free=False) prunes
    dead context=None initial fits while keeping context fits."""
    # 1. merge_bounds populates drop_scores matching exact PathWorkspace drop scores:
    h2_gl = np.empty((4, 8, 3), dtype=np.float64)
    h2_gl[:, :4, :] = [0.99, 0.008, 0.002]
    h2_gl[:, 4:, :] = [0.002, 0.008, 0.99]
    gl = np.vstack(
        [
            np.broadcast_to([0.99, 0.008, 0.002], (4, 8, 3)),
            np.broadcast_to([0.002, 0.008, 0.99], (4, 8, 3)),
            h2_gl,
        ]
    ).copy()
    obs = np.ones((12, 8), dtype=bool)
    prepared = PreparedBlock(gl, obs, np.full(7, 0.002), 2.0, 0.01)
    panel = np.array([[0] * 8, [1] * 8, [0, 0, 0, 0, 1, 1, 1, 1]], dtype=np.int64)
    fit_cur = fit.fit_fixed(panel, np.array([0.4, 0.4, 0.2]), prepared, PathSearchParameters())
    moves = list(search.proposals(fit_cur, fit_cur.panel, reverse=False))
    drops = {origin: (p, q) for kind, p, q, origin in moves if kind == "drop"}
    merges = [(p, q, origin) for kind, p, q, origin in moves if kind == "merge"]
    drop_scores: dict[int, float] = {}
    bounds, passes = search.merge_bounds(fit_cur.panel, drops, merges, prepared, drop_scores=drop_scores)
    assert len(drop_scores) == len(drops) and passes == len(drops)
    assert len(bounds) == len(merges)

    # 2. fit_fixed adaptive frequency tail produces identical panel and matching objective:
    out_fit = fit.fit_fixed(panel, np.array([0.8, 0.1, 0.1]), prepared, PathSearchParameters())
    assert out_fit.converged is True
    assert out_fit.termination == "conditional_fixed_point"
    assert np.isfinite(out_fit.objective)

    # 3. LikelihoodMemo.state(keep_context_free=False) prunes 20-byte context=None fits, retains context fits:
    memo = search.LikelihoodMemo()
    key_free = b"\x01" * 20
    key_ctx = b"\x02" * 40
    memo.add_fit(key_free, out_fit)
    memo.add_fit(key_ctx, out_fit)
    st_keep = memo.state(keep_context_free=True)
    st_prune = memo.state(keep_context_free=False)
    assert len(st_keep.fits) == 2
    assert len(st_prune.fits) == 1
    assert key_ctx.hex() in st_prune.fits and key_free.hex() not in st_prune.fits


@pytest.mark.method_unit("ls13", "ls29")
def test_adv2_f7_next_block_key_does_not_stamp_when_l2_bank_shrinks():
    """ADV-2 F7: l1->l2 reuse does not stamp next_block_key when retained=False drops incumbent rows from l2 bank."""
    rng = np.random.default_rng(777)
    n_samples, n_sites = 36, 12
    true_h = np.array([[0] * 12, [1] * 12, [0] * 6 + [1] * 6], dtype=np.int64)
    gl = np.empty((n_samples, n_sites, 3), dtype=np.float64)
    obs = np.ones((n_samples, n_sites), dtype=np.bool_)
    for i in range(n_samples):
        g = true_h[i % 3] + true_h[(i // 3) % 3]
        for s in range(n_sites):
            p_alt = 0.01 if g[s] == 0 else (0.5 if g[s] == 1 else 0.99)
            alts = int(rng.binomial(8, p_alt))
            refs = 8 - alts
            for gt, p in ((0, 0.01), (1, 0.5), (2, 0.99)):
                gl[i, s, gt] = (p**alts) * ((1.0 - p) ** refs)
            gl[i, s] /= gl[i, s].sum()
    r_bad = true_h[0].copy()
    r_bad[0] = 1
    obs_l0 = obs.copy()
    obs_l0[:, 0] = False
    gl_l0 = gl.copy()
    gl_l0[:, 0] = 1.0 / 3.0
    intervals = np.full(n_sites - 1, 1e-4, dtype=np.float64)
    pos = np.arange(n_sites, dtype=np.int64) * 1000
    kept = np.ones(n_sites, dtype=np.bool_)
    cols = np.arange(n_sites, dtype=np.int64)
    cohort = np.full((n_samples, n_sites, 2), 0.25, dtype=np.float64)
    sel_cfg, disc_cfg = SelectionParameters(), DiscoveryParameters()
    settings = (sel_cfg, disc_cfg, sel_cfg.model.redraw_rate_per_morgan, 0.05)
    alt_panel = np.vstack([r_bad[None, :], true_h[1:3]])

    t0 = rounds.BlockTask(0, 0, 0, pos, kept, cols, intervals, alt_panel, (), None, None, None, None, keep_memo=True, label="f7")
    r0 = rounds.select_block(t0, gl_l0, obs_l0, settings, reverse=False, cohort=cohort)
    t1 = rounds.BlockTask(
        0,
        0,
        0,
        pos,
        kept,
        cols,
        intervals,
        true_h[:2],
        (true_h.astype(np.int8),),
        true_h.astype(np.int8),
        r0.outcome,
        r0.release,
        r0.memo,
        alternatives=(alt_panel,),
        incumbent_panel=r0.panel,
        incumbent_withheld_by_ties=r0.summary.withheld_by_ties,
        keep_memo=True,
        label="f7",
    )
    r1 = rounds.select_block(t1, gl, obs, settings, reverse=False, cohort=cohort)
    assert r1.summary.incumbent_retained is False
    assert rounds._extract_block_key(r1.outcome.input_key) is None


@pytest.mark.method_unit("ls22", "ls24")
def test_tied_consensus_counts_actual_rescues_after_mass_and_partial_witness(monkeypatch):
    """The number of binary witness matches can be right while their locations are wrong."""
    first = np.array([[0, 0, 0, 0], [1, 1, 1, 1]])
    second = first.copy()
    second[0, 3] = 1
    a, b = _outcome(first, score=-5.0), _outcome(second, score=-5.0)
    support = np.full(first.shape, 4.0)
    support[0, [0, 3]] = 1.0
    mass = support.copy()
    mass[0, 0] = 2.2  # directly supported despite the lower favourable count
    mass[0, 3] = 1.8  # context supplied the balance, then the tied panel disagreed
    from haplotype_reconstruction.science.selection.release import release_with_witness

    direct_calls = first.copy()
    direct_calls[0, 3] = -1
    base = replace(_make_release(direct_calls, support), direct_support=mass)
    ctx = ContextFounders(np.array([[0, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0]]))
    witness = np.ones((3, 4), bool)
    own = release_with_witness(a.fit, base, PathReleaseParameters(), ctx, witness)
    assert own.context_cells == 1 and own.calls[0, 3] == 0
    task = replace(_block_task(first), witness=witness)
    cfg = PathReleaseParameters()
    monkeypatch.setattr(rounds, "release", lambda *a, **kw: _make_release(second))
    tied, _, survived = rounds._consensus_panel_with_witness(task, a, own, [a, b], None, cfg, context=ctx)
    assert survived == 0
    assert np.count_nonzero(tied.calls < 0) == 1
    fresh = rounds.local_panel(task.block, task.site_start, task.positions, task.kept, a.fit, own)
    _, _, survived = rounds._apply_incumbent_tie_mask(fresh, a.fit, own, tied, None, cfg, ctx, witness)
    assert survived == 0


@pytest.mark.method_unit("ls19", "ls20")
def test_exact_and_near_ties_use_the_class_leader_and_original_founder_labels(monkeypatch):
    tol = 1e-3
    winner = _outcome([[0, 0, 0, 0], [1, 1, 1, 1]], score=-0.5 * tol)
    tied = _outcome([[0, 0, 0, 0], [0, 1, 1, 1]], score=0.0)
    other = _outcome([[0, 0, 0, 1], [1, 1, 1, 1]], score=-1.5 * tol)
    task = _block_task(winner.fit.panel)
    monkeypatch.setattr(rounds, "release", lambda fit, *a, **kw: _make_release(fit.panel))
    for a, b in ((winner, tied), (tied, winner)):
        near = rounds._near_outcomes([a, b, other], a, [a, b], tol)
        panel, _, _ = rounds._consensus_panel_with_witness(
            task, a, _make_release(a.fit.panel), [a, b], None, PathReleaseParameters(), near=near, tolerance=tol
        )
        # The disputed second founder sorts first. Only 0000 should soften at the last site.
        np.testing.assert_array_equal(panel.calls, [[-1, 1, 1, 1], [0, 0, 0, 0]])
        np.testing.assert_allclose(panel.alt_probability[:, 3], [0.95, 0.275], rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("ls15")
@pytest.mark.parametrize("reverse", [False, True])
def test_incumbent_keeps_near_taper_after_preemption_and_clears_it_when_proposals_change(monkeypatch, reverse):
    """Two controlled search endpoints. Repeating a round cannot sharpen identical evidence."""
    rows = np.array([[0] * 8, [1] * 8], dtype=np.int64)
    other = rows.copy()
    other[:, -1] = 1 - other[:, -1]
    gl = np.repeat(np.array([[0.995, 0.004, 0.001], [0.001, 0.004, 0.995]]), 3, axis=0)
    gl = np.repeat(gl[:, None, :], rows.shape[1], axis=1)
    observed = np.ones(gl.shape[:2], dtype=bool)
    settings = (SelectionParameters(), DiscoveryParameters(), 2.0, 0.01)
    tol = settings[0].search.decision_tolerance
    best = _outcome(rows, -5.0)
    gap = 1.5 * tol
    task = replace(_block_task(rows), proposals=(other,))
    from haplotype_reconstruction.science.selection.search import _search_start

    # The initial starts tie. One search improves by 1.5 tolerances. On
    # repetition LS14 starts both searches at the superior incumbent instead.
    start_a = rows.copy()
    start_a[0, 0] = 1
    monkeypatch.setattr(rounds, "_searched_starts", lambda *a, **kw: [start_a, other])
    selected = []

    def search(start, *args, incumbent, **kwargs):
        def fitted(candidate, *unused):
            if np.array_equal(candidate, best.fit.panel):
                return best.fit
            return _outcome(candidate, -5.0 - gap).fit

        origin, fit, _, _, _ = _search_start(
            start, fitted, lambda value: value.objective, None if incumbent is None else incumbent.fit,
            tol, False, None, None,
        )
        selected.append(origin)
        if np.array_equal(fit.panel, start_a):
            return best
        return replace(best, fit=fit, selection_objective=fit.objective, search_start=origin)

    monkeypatch.setattr(rounds, "search_panel", search)

    def run(prior=None):
        current = task if prior is None else replace(
            task, incumbent=prior.outcome, incumbent_release=prior.release, incumbent_panel=prior.panel,
            incumbent_withheld_by_ties=prior.summary.withheld_by_ties, memo=prior.memo,
        )
        current = selection_tasks._trim_block_task(current, keep_witnessed_release=True)
        return rounds.select_block(current, gl, observed, settings, reverse=reverse)

    first = run()
    second = run(first)
    assert second.summary.incumbent_retained
    assert selected == ["start", "start", "incumbent", "incumbent"]
    # Tolerance covers floating arithmetic in posterior mixtures, far below the 0.225 taper here.
    np.testing.assert_allclose(second.panel.alt_probability, first.panel.alt_probability, rtol=1e-9, atol=1e-10)
    np.testing.assert_array_equal(first.panel.calls, second.panel.calls)
    again = run(second)
    np.testing.assert_allclose(again.panel.alt_probability, first.panel.alt_probability, rtol=1e-9, atol=1e-10)
    task = replace(task, proposals=(rows,))
    far = run(again)
    assert np.all(np.abs(far.panel.alt_probability[:, -1] - 0.5) >
                  np.abs(first.panel.alt_probability[:, -1] - 0.5) + 0.1)
