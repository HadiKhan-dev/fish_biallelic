"""Wave 1D2 numerical & stage safety tests for painting, refit, phase, and recombination.

Reproduces and verifies: B-063, B-073 (S=6M), B-075, B-093, B-192, B-193, B-195, B-202, B-206, B-226, B-234.
"""

from __future__ import annotations

import math
import shutil
from types import SimpleNamespace
from typing import get_type_hints
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.pedigree import ParentEdges
from haplotype_reconstruction.contracts.phase import PhaseDiagnostics, PhasedSamples
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.outputs.reports.recombination import map_figure, map_table
from haplotype_reconstruction.science.painting.calibration import hidden_scores, path_score, predictive_score
from haplotype_reconstruction.science.painting.contamination import donor_frequency, donor_probabilities
from haplotype_reconstruction.science.painting.fidelity import fidelity_table, initial_log, track_states
from haplotype_reconstruction.science.painting.read_chain import read_chain_kernel
from haplotype_reconstruction.science.painting.read_factor import swap_classes
from haplotype_reconstruction.science.painting.read_pairs import ORDERED_CODES, ordered_pair_terms
from haplotype_reconstruction.science.painting.transitions import destination_law, track_transition
from haplotype_reconstruction.science.phase.junctions import JunctionInputs, homologue_pinned
from haplotype_reconstruction.science.phase.model import LabelModel
from haplotype_reconstruction.science.phase.parameters import IMPOSSIBLE_LOG_WEIGHT, PhaseParameters
from haplotype_reconstruction.science.phase.read_emissions import project_read_state
from haplotype_reconstruction.science.recombination.follow import map_chromosome
from haplotype_reconstruction.science.recombination.map import genetic_coordinates, map_bins
from haplotype_reconstruction.science.recombination.parameters import RecombinationParameters
from haplotype_reconstruction.science.refit.miss import _shares
from haplotype_reconstruction.stages.context import StageRun
from haplotype_reconstruction.stages.framework import TaskKey
from haplotype_reconstruction.stages.painting import records as painting_records
from haplotype_reconstruction.stages.painting import repaint as repaint_stage
from haplotype_reconstruction.stages.recombination import records as recomb_records
from haplotype_reconstruction.stages.recombination import tasks as recomb_tasks
from haplotype_reconstruction.stages.refit import records as refit_records
from haplotype_reconstruction.stages.refit import tasks as refit_tasks
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.protocol import Derivation, publish
from haplotype_reconstruction.store.store import CheckpointStore


# --------------------------------------------------------------------------- B-063: read_chain_kernel NaN guards
def _minimal_read_chain_inputs(n_labels: int = 3, n_bins: int = 3, n_classes: int = 3):
    capable = np.array([1] * (n_labels - 1) + [0], dtype=np.int64)
    tracks = track_states(capable)
    n_track = tracks.n_track
    n_pairs = n_track * n_track
    first_u, second_u = np.triu_indices(n_labels)
    n_unordered = len(first_u)
    pair_unordered = np.empty(n_pairs, dtype=np.int64)
    pair_swap = np.empty(n_pairs, dtype=np.bool_)
    u_index = {(int(a), int(b)): idx for idx, (a, b) in enumerate(zip(first_u, second_u, strict=True))}
    for p in range(n_pairs):
        a, b = int(tracks.emission[p // n_track]), int(tracks.emission[p % n_track])
        if a <= b:
            pair_unordered[p] = u_index[(a, b)]
            pair_swap[p] = False
        else:
            pair_unordered[p] = u_index[(b, a)]
            pair_swap[p] = True
    perm = np.ascontiguousarray(swap_classes((n_classes - 3) // 2), dtype=np.int64)
    dest = destination_law(n_labels, 0.05)
    share = 0.02
    init = np.ascontiguousarray(initial_log(tracks, capable, share, dest), dtype=np.float64)
    trans = np.ascontiguousarray(track_transition(np.full(n_bins - 1, 0.05), dest), dtype=np.float64)
    fids = np.ascontiguousarray(fidelity_table(np.full(n_bins - 1, 1000.0), share, 1e-4), dtype=np.float64)
    read = np.zeros((1, n_unordered, n_bins, n_classes, n_classes), dtype=np.float32)
    for c in range(n_classes):
        read[:, :, :, c, c] = 1.0
    read_log = np.zeros((1, n_unordered, n_bins), dtype=np.float64)
    read_init = np.full((1, n_classes), 1.0 / n_classes, dtype=np.float64)
    emissions = np.zeros((1, n_pairs, n_bins), dtype=np.float64)
    eligible = np.array([True], dtype=np.bool_)
    return dict(
        emissions=emissions, read=read, read_log=read_log, pair_unordered=pair_unordered,
        pair_swap=pair_swap, perm=perm, read_init=read_init, tracks=tracks, capable=capable,
        initial=init, trans=trans, fids=fids, share=share, eligible=eligible,
    )


def _call_read_chain(inp, **kwargs):
    t = inp["tracks"]
    return read_chain_kernel(
        inp["emissions"], inp["read"], inp["read_log"], inp["pair_unordered"], inp["pair_swap"],
        inp["perm"], inp["read_init"], t.labels, t.fidelity, t.error_of, inp["capable"],
        inp["initial"], inp["trans"], inp["fids"], float(inp["share"]), inp["eligible"],
        kwargs.get("want_masses", True), kwargs.get("emission_masses", True),
        kwargs.get("label_masses", True), kwargs.get("bin_likelihood", True),
        need_stats=kwargs.get("need_stats", True),
    )


def test_b063_read_chain_zero_row_sum_high_log_does_not_poison_top_or_produce_nan():
    """B-063: a pair whose read matrix kills all mass (row_sum == 0, w_sum == 0) with a much larger log emission
    must not set top (which previously underflowed all live pairs or multiplied 0.0 * inf -> NaN)."""
    inp = _minimal_read_chain_inputs(n_labels=3, n_bins=3, n_classes=3)
    # Kill unordered pair 0 at bins 0 and 1, and give it a huge log score (+1000) so naive max(logs) overflows exp().
    inp["read"][0, 0, 0, :, :] = 0.0
    inp["read"][0, 0, 1, :, :] = 0.0
    inp["read_log"][0, 0, 0] = 1000.0
    inp["read_log"][0, 0, 1] = 1000.0

    # Reference: same killed pair with log_scale = -1000 (cannot affect top).
    ref_inp = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in inp.items()}
    ref_inp["read_log"][0, 0, 0] = -1000.0
    ref_inp["read_log"][0, 0, 1] = -1000.0

    out = _call_read_chain(inp)
    ref = _call_read_chain(ref_inp)

    for arr in out:
        assert not np.any(np.isnan(arr)), "read_chain_kernel produced NaN"
    assert np.isfinite(out[9][0])  # log_likelihood
    # Scientific agreement with reference well-below any meaningful scale.
    for arr, r_arr in zip(out, ref, strict=True):
        assert_allclose(arr, r_arr, rtol=1e-9, atol=1e-10)


def test_b063_read_chain_all_zero_mass_produces_minus_inf_ll_and_no_nans():
    """B-063: when every pair has zero read mass at bin 0 or a later bin (scale == 0, total == 0, norm == 0),
    read_chain_kernel reports -inf log-likelihood and zero stats/masses without any NaN."""
    for zero_bin in (0, 1, 2):
        inp = _minimal_read_chain_inputs(n_labels=3, n_bins=3, n_classes=3)
        inp["read"][0, :, zero_bin, :, :] = 0.0
        for need_stats in (True, False):
            out = _call_read_chain(inp, need_stats=need_stats)
            for arr in out:
                assert not np.any(np.isnan(arr)), f"NaN for zero_bin={zero_bin}, need_stats={need_stats}"
            assert out[9][0] == -np.inf  # log_likelihood
            assert out[11][0, zero_bin] == -np.inf  # bin_log_likelihood


# --------------------------------------------------------------------------- B-192: read_pairs q1 clamp + renorm
def test_b192_ordered_pair_terms_clamps_q1_and_renormalizes_on_float32_overshoot():
    """B-192: float32 rounding making q0 + q2 > 1 must clamp q1 = 0 and renormalize (q0, q2) instead of using a
    negative q1 weight for heterozygote GL."""
    active = np.array([[True, True]], dtype=np.bool_)
    bypass = np.array([True], dtype=np.bool_)
    operators = np.zeros((2, 1, 1, 1), dtype=np.float64)
    laws = np.ones((2, 1, 1), dtype=np.float64)
    likelihoods = np.ones((1, 2, 4, 1), dtype=np.float64)
    # Site 0: q0 + q2 = 1.2 (> 1.0) with gl = (0.2, 0.8, 0.0).
    # Unclamped: cohort = 0.6*0.2 + (-0.2)*0.8 + 0.6*0.0 = -0.04 < 0 (site wrongly dropped!).
    # Clamped & renormalized: q = (0.5, 0.0, 0.5), cohort = 0.5*0.2 = 0.1 > 0.
    # Site 1: well-conditioned q0=0.25, q2=0.25 -> q1=0.5, unchanged.
    gl = np.array([[[0.2, 0.8, 0.0], [0.2, 0.5, 0.3]]], dtype=np.float64)
    loo = np.array([[[0.6, 0.6], [0.25, 0.25]]], dtype=np.float32)
    terms = np.zeros((1, 2, ORDERED_CODES, 1), dtype=np.float64)
    edges = np.zeros((1, 2, 1, 1), dtype=np.float64)
    initial = np.zeros((1, 1), dtype=np.float64)
    site_laws = np.zeros((1, 2, 1), dtype=np.float64)

    ordered_pair_terms(active, bypass, operators, laws, likelihoods, gl, loo, 0.01, 0.0, terms, edges, initial, site_laws)

    assert np.all(np.isfinite(terms))
    # Site 0, code 0 (hom REF 00): pair = g0 = 0.2, cohort = 0.5 * 0.2 = 0.1 -> ratio = (0.99 * 0.2 + 0.01 * 0.1) / 0.1
    expected_s0_c0 = math.log((0.99 * 0.2 + 0.01 * 0.1) / 0.1)
    assert_allclose(terms[0, 0, 0, 0], expected_s0_c0, rtol=1e-9, atol=1e-10)
    # Site 1 (well-conditioned): cohort = 0.25*0.2 + 0.5*0.5 + 0.25*0.3 = 0.375
    expected_s1_c0 = math.log((0.99 * 0.2 + 0.01 * 0.375) / 0.375)
    assert_allclose(terms[0, 1, 0, 0], expected_s1_c0, rtol=1e-9, atol=1e-10)


# --------------------------------------------------------------------------- B-193: calibration prediction floor
def test_b193_calibration_scores_floor_zero_prediction_on_singleton_cells():
    """B-193: zero-GL singleton cells with prediction == 0 must floor before np.log instead of returning -inf."""
    # Two classes + BACKGROUND (S = 3), 1 sample, 2 sites.
    # Site 0: singleton ALT (gl = (0, 0, 1)) where model puts 100% on hom REF (p0 = 1) and cohort = (1, 0, 0) -> pred = 0.
    # Site 1: well-conditioned cell (gl = (0.8, 0.2, 0.0), cohort = (0.5, 0.3, 0.2)).
    mass = np.zeros((1, 3, 3), dtype=np.float64)
    mass[0, 0, 0] = 1.0
    probs = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 0.5]], dtype=np.float64)
    values = np.array([[[0.0, 0.0, 1.0], [0.8, 0.2, 0.0]]], dtype=np.float64)
    observed = np.array([[True, True]], dtype=np.bool_)
    cohort = np.array([[1.0, 0.0], [0.5, 0.2]], dtype=np.float64)
    paths = np.array([[0, 0]], dtype=np.int64)
    eps = 0.01
    floor_log = math.log(float(np.finfo(np.float64).tiny))
    site1_pred = (1.0 - eps) * 0.8 + eps * (0.5 * 0.8 + 0.3 * 0.2)
    expected_total = floor_log + math.log(site1_pred)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        pred_val, count = predictive_score(mass, probs, values, observed, eps, cohort)
        path_val = path_score(paths, probs, values, observed, eps, cohort)
        h_pred, h_path, h_count = hidden_scores(
            mass.reshape(1, 9, 1),
            paths[:, :, None],
            np.array([0, 0], dtype=np.int64),
            probs,
            values,
            observed,
            eps,
            np.array([[0.0, 0.5 * 0.8 + 0.3 * 0.2]], dtype=np.float64),
        )

    assert count == 2 and h_count == 2
    assert math.isfinite(pred_val) and math.isfinite(path_val)
    assert np.all(np.isfinite(h_pred)) and np.all(np.isfinite(h_path))
    assert_allclose([pred_val, path_val, h_pred[0], h_path[0]], [expected_total] * 4, rtol=1e-9, atol=1e-10)


# --------------------------------------------------------------------------- B-195: donor_frequency fallback
def test_b195_donor_frequency_falls_back_to_prior_at_zero_posterior_sum():
    """B-195: when posterior = mixed * prior sums to 0 at an unnamed site, donor_frequency returns prior @ phi."""
    donor_error = 0.02
    phi = donor_probabilities(donor_error)
    # Site 0: qq=0 -> prior=[1,0,0], GL=[0,0,1], eps=0 -> posterior=[0,0,0] -> fallback prior @ phi = donor_error.
    # Site 1: qq=0.5 -> prior=[0.25,0.5,0.25], GL=[0,0,0], eps=0 -> posterior=[0,0,0] -> fallback prior @ phi = 0.5.
    # Site 2: well-conditioned positive posterior (GL=[0,0,1], qq=0.5, eps=0 -> posterior=[0,0,1] -> phi[2] = 1 - e).
    law_d = np.zeros((3, 3), dtype=np.float64)
    donor_gl = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    loo = np.array([0.0, 0.5, 0.5], dtype=np.float64)
    bg = np.array([0.0, 0.0, 0.25], dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = donor_frequency(law_d, donor_error, donor_gl, loo, bg, epsilon=0.0, allele_misread=0.0)

    assert_allclose(out, [phi[0], 0.5, phi[2]], rtol=1e-9, atol=1e-10)


# --------------------------------------------------------------------------- B-073: _shares S = 6M WGS scale
@pytest.mark.method_unit("fr09")
def test_b073_shares_converges_without_invariant_error_at_large_wgs_scale():
    """B-073: removing O(S^2) max(diag(curvature)) from _shares scale_bound allows large WGS tables with a rare class
    (where old max(diag(curvature)) ~ S^2 pushed scale_bound > MISS_SHARE_TOLERANCE) to converge cleanly and fast."""
    n_sites = 600_000
    table = np.zeros((n_sites, 8), dtype=np.float64)
    table[:, 1:] = -20.0
    table[0, 0] = -20.0
    table[0, 1] = 0.0

    share, total, steps, kkt, capped = _shares(table)
    assert not capped
    assert steps < 2000
    assert kkt <= 1e-9
    assert math.isfinite(total)
    exact_x1 = (1.0 - math.exp(-20.0) * n_sites) / n_sites
    assert_allclose(share[1], exact_x1, rtol=1e-5, atol=1e-10)
    assert_allclose(share.sum(), 1.0, rtol=1e-9, atol=1e-10)


# --------------------------------------------------------------------------- B-075 & B-202: task resource requests
@pytest.mark.method_unit("fr09")
def test_b075_b202_repaint_refit_and_miss_fit_resource_requests(tmp_path, monkeypatch):
    """B-075 & B-202: repaint/refit only downgrade ResourceRequest to (1, 1) on a full derivation-identity match
    (not raw .has(KEY)), and miss_fit_task requests full available context.cores."""
    store = CheckpointStore(str(tmp_path))
    contig = "chr1"
    cfile = store.contig(contig)
    manifest = {"contigs": [contig]}
    context = StageRun(
        root=str(tmp_path), output=str(tmp_path / "out"), resolved=SimpleNamespace(),
        maps=SimpleNamespace(), manifest=manifest, cores=16, ties=TieSettings(),
    )

    # B-202: miss_fit_task uses full available cores.
    mf_task = refit_tasks.miss_fit_task(TaskKey("miss_fit", "run"), context)
    assert mf_task.resources.min_cores == 1
    assert mf_task.resources.max_cores == 16

    # Fresh store (absent records): both repaint and refit request full context.cores.
    rp_key = TaskKey("repaint", "contig", contig)
    rf_key = TaskKey("refit", "contig", contig)
    rp_fresh = repaint_stage.task(rp_key, context)
    rf_fresh = refit_tasks.task(rf_key, context)
    assert rp_fresh.resources.max_cores == 16
    assert rp_fresh.kwargs["cores"] == 16
    assert rf_fresh.resources.max_cores == 16

    # Publish STALE records under a different derivation identity ("stale-id").
    for name in (repaint_stage.REFIT_REFERENCE, repaint_stage.REFIT_REFERENCE + "/summary",
                 "identity/" + repaint_stage.REFIT_REFERENCE):
        publish(cfile, name, "stale-repaint-id", {"schema": repaint_stage.SCHEMA})
    for name in (refit_records.FOUNDER_REFIT, refit_records.SUMMARY, refit_records.IDENTITY):
        publish(cfile, name, "stale-refit-id", {"schema": refit_records.SCHEMA})

    # Expected identities point to NEW derivations -> must NOT downgrade to (1, 1)!
    monkeypatch.setattr(repaint_stage, "expected", lambda *a, **kw: SimpleNamespace(identity="current-repaint-id"))
    monkeypatch.setattr(refit_records, "expected", lambda *a, **kw: SimpleNamespace(identity="current-refit-id"))
    rp_stale = repaint_stage.task(rp_key, context)
    rf_stale = refit_tasks.task(rf_key, context)
    assert rp_stale.resources.max_cores == 16
    assert rp_stale.kwargs["cores"] == 16
    assert rf_stale.resources.max_cores == 16

    # Expected identities MATCH the stored records -> downgrade cleanly to (1, 1)!
    monkeypatch.setattr(repaint_stage, "expected", lambda *a, **kw: SimpleNamespace(identity="stale-repaint-id"))
    monkeypatch.setattr(refit_records, "expected", lambda *a, **kw: SimpleNamespace(identity="stale-refit-id"))
    rp_match = repaint_stage.task(rp_key, context)
    rf_match = refit_tasks.task(rf_key, context)
    assert rp_match.resources.max_cores == 1
    assert rp_match.kwargs["cores"] == 1
    assert rf_match.resources.max_cores == 1


# --------------------------------------------------------------------------- B-206: bound_upstream inode key
def test_b206_bound_upstream_cache_invalidates_when_store_recreated_at_same_path(tmp_path, monkeypatch):
    """B-206: bound_upstream includes container st_ino in its cache key so a store recreated at the same path
    with an identical manifest never receives stale cached upstream identities."""
    from haplotype_reconstruction.stages.assembly import records as assembly_records
    from haplotype_reconstruction.stages.evidence import records as evidence_records
    from haplotype_reconstruction.stages.relatedness import working_map

    root = tmp_path / "run_root"
    contig = "chr1"
    manifest = {"contigs": [contig], "sample_ids": ["s0"]}

    version = {"n": 0}
    calls = {"n": 0}

    def fake_assembly(store, m, *, product, contig):
        calls["n"] += 1
        return SimpleNamespace(key="assembly/final", identity=f"asm-{version['n']}")

    def fake_evidence(store, m, *, product, contig):
        return SimpleNamespace(key="evidence", identity=f"ev-{version['n']}")

    monkeypatch.setattr(assembly_records, "result_reader", fake_assembly)
    monkeypatch.setattr(evidence_records, "result_reader", fake_evidence)
    monkeypatch.setattr(working_map, "map_identity", lambda store, m, c: f"map-{version['n']}")

    # First store at root.
    store1 = CheckpointStore(str(root))
    publish(store1.run, "manifest_marker", "m1", {"v": 1})
    publish(store1.contig(contig), "marker", "c1", {"v": 1})
    first = painting_records.bound_upstream(store1, manifest, contig)
    assert first == ("assembly/final", "asm-0", "evidence", "ev-0", "map-0")
    assert calls["n"] == 1
    # Same store/inode hits cache.
    assert painting_records.bound_upstream(store1, manifest, contig) == first
    assert calls["n"] == 1

    # Recreate the entire store at the exact same path (new inodes, identical manifest).
    # Keep a dummy file open/created first so the filesystem allocates fresh inodes.
    holder = tmp_path / "inode_holder"
    shutil.rmtree(root)
    holder.write_text("hold old inode")
    version["n"] = 1
    store2 = CheckpointStore(str(root))
    publish(store2.run, "manifest_marker", "m2", {"v": 2})
    publish(store2.contig(contig), "marker", "c2", {"v": 2})

    second = painting_records.bound_upstream(store2, manifest, contig)
    assert second == ("assembly/final", "asm-1", "evidence", "ev-1", "map-1")
    assert calls["n"] == 2


# --------------------------------------------------------------------------- B-093: Phase -inf / NaN guards
def test_b093_phase_read_emissions_uses_impossible_log_weight_not_minus_inf():
    """B-093: project_read_state writes IMPOSSIBLE_LOG_WEIGHT (-1e300) instead of -inf when mass <= 0 or log_scale
    is -inf, while keeping well-conditioned positive-mass pairs unchanged."""
    # N=1, S=2 (3 unordered pairs: (0,0), (0,1), (1,1)), B=2, C=3.
    emissions = np.full((1, 2, 2, 2), -1.5, dtype=np.float64)
    matrices = np.zeros((1, 3, 2, 3, 3), dtype=np.float32)
    for c in range(3):
        matrices[0, :, :, c, c] = 1.0
    # Pair 0 (0,0) bin 0: zero mass -> IMPOSSIBLE_LOG_WEIGHT.
    matrices[0, 0, 0, :, :] = 0.0
    # Pair 2 (1,1) bin 1: -inf log_scale -> IMPOSSIBLE_LOG_WEIGHT.
    log_scale = np.zeros((1, 3, 2), dtype=np.float64)
    log_scale[0, 2, 1] = -np.inf
    initial = np.full((1, 3), 1.0 / 3.0, dtype=np.float64)
    perm = np.ascontiguousarray(swap_classes(0), dtype=np.int64)
    bypass = np.array([False], dtype=np.bool_)

    project_read_state(emissions, matrices, log_scale, initial, perm, bypass)

    assert np.all(np.isfinite(emissions))
    assert emissions[0, 0, 0, 0] == IMPOSSIBLE_LOG_WEIGHT
    assert emissions[0, 1, 1, 1] == IMPOSSIBLE_LOG_WEIGHT
    # Well-conditioned pair (0, 1) has mass = 1.0, log_scale = 0.0 -> emission unchanged (-1.5).
    assert_allclose(emissions[0, 0, 1, 0], -1.5, rtol=1e-9, atol=1e-10)
    assert_allclose(emissions[0, 1, 0, 0], -1.5, rtol=1e-9, atol=1e-10)


def test_b093_junctions_guard_minus_inf_diff_and_fail_closed_on_nan():
    """B-093: homologue_pinned guards (-inf) - (-inf) = NaN on zero-mass bins and fails closed (returns False)
    whenever llr is NaN."""
    cfg = PhaseParameters(junction_pin_nats=5.0)
    # Parent p=0 carries (0, 2) across bins 0..3; junction edge j=2 swaps (0, 1).
    X = np.zeros((1, 2, 4), dtype=np.int64)
    X[0, 0, :] = 0
    X[0, 1, :] = 2
    V = np.full((1, 2, 4), -1, dtype=np.int8)
    par = np.full((1, 2), -1, dtype=np.int64)
    dm = np.full(3, 0.001, dtype=np.float64)
    centers = np.array([100.0, 200.0, 300.0, 400.0], dtype=np.float64)
    counts = np.full(4, 10, dtype=np.int64)

    # Case 1: all bins have (-inf, -inf) -> old code gave llr = NaN and returned True! Must return False.
    E_all_inf = np.full((1, 3, 3, 4), -np.inf, dtype=np.float64)
    inp_all = JunctionInputs(X, V, E_all_inf, par, cfg, dm, centers, counts)
    assert homologue_pinned(inp_all, 0, 0, 2, 0, 1) is False

    # Case 2: one zero-mass bin (-inf vs -inf) on left flank, strong finite evidence (+10 nats) on other bins -> pinned!
    E_mixed = np.full((1, 3, 3, 4), -10.0, dtype=np.float64)
    E_mixed[0, 0, 2, :] = 0.0
    E_mixed[0, 2, 0, :] = 0.0
    E_mixed[0, :, :, 1] = -np.inf  # bin 1 uninformative (-inf vs -inf), bin 0 still has +10 nats
    inp_mixed = JunctionInputs(X, V, E_mixed, par, cfg, dm, centers, counts)
    assert homologue_pinned(inp_mixed, 0, 0, 2, 0, 1) is True

    # Case 3: conflicting +inf and -inf on the same flank -> llr = NaN -> must fail closed (False).
    E_conflict = np.full((1, 3, 3, 4), -10.0, dtype=np.float64)
    E_conflict[0, 0, 2, :] = 0.0
    E_conflict[0, 1, :, 0] = -np.inf  # bin 0 gives +inf
    E_conflict[0, 0, 2, 1] = -np.inf  # bin 1 gives -inf -> sum is NaN
    inp_conflict = JunctionInputs(X, V, E_conflict, par, cfg, dm, centers, counts)
    assert homologue_pinned(inp_conflict, 0, 0, 2, 0, 1) is False


def test_b093_model_gain_and_ambiguous_pairings_handle_minus_inf_and_nan():
    """B-093: LabelModel._gain avoids (-inf) - (-inf) = NaN and opposing-inf fsum ValueError; ambiguous_pairings
    treats NaN gain as ambiguous (fails closed)."""
    cfg = PhaseParameters()
    # Two samples (parent 0, child 1), S=2, B=2.
    E = np.zeros((2, 2, 2, 2), dtype=np.float64)
    E[0, :, :, 0] = -np.inf  # sample 0 impossible at bin 0 regardless of state
    par = np.array([[-1, -1], [0, -1]], dtype=np.int64)
    reset = np.array([0.05])
    theta_m = np.array([0.05])
    alpha = np.array([0.01])
    beta = np.array([0.1])
    model = LabelModel(E, par, reset, theta_m, alpha, beta, cfg)

    rows = np.array([0], dtype=np.int64)
    X0 = model.X[rows].copy()
    V0 = model.V[rows].copy()
    model.X[0, 0, 1] = 1  # change sample 0 at bin 1 (both before & after are -inf because of bin 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        gain, changed = model._gain(rows, X0, V0)
    assert len(changed) == 1
    assert gain == 0.0 and not math.isnan(gain)

    # Opposing +inf and -inf across two changed samples returns NaN instead of raising ValueError in fsum.
    E2 = np.zeros((2, 2, 2, 2), dtype=np.float64)
    E2[0, 0, 0, 0] = -np.inf  # sample 0 moves from -inf to finite (+inf)
    E2[1, 1, 0, 0] = -np.inf  # sample 1 moves from finite to -inf (-inf)
    model2 = LabelModel(E2, np.full((2, 2), -1, dtype=np.int64), reset, theta_m, alpha, beta, cfg)
    rows2 = np.array([0, 1], dtype=np.int64)
    X0_2, V0_2 = model2.X[rows2].copy(), model2.V[rows2].copy()
    model2.X[0, 0, 0] = 1
    model2.X[1, 0, 0] = 1
    gain2, _ = model2._gain(rows2, X0_2, V0_2)
    assert math.isnan(gain2)

    # ambiguous_pairings fails closed on NaN, keeps exact behaviour on finite/inf gains.
    model2.pairings = [
        (0, 1, float("nan")),
        (0, 2, -model2.pairing_odds - 1.0),  # clearly worse -> NOT ambiguous
        (0, 3, -model2.pairing_odds + 1.0),  # within pairing_odds -> ambiguous
        (0, 4, -np.inf),                     # impossible alternative -> NOT ambiguous
    ]
    assert model2.ambiguous_pairings() == [(0, 1), (0, 3)]


# --------------------------------------------------------------------------- B-226 & B-234: Recombination
def _empty_phased_samples(contig: str, sample_ids: tuple[str, ...], edges: ParentEdges) -> PhasedSamples:
    n_samples = len(sample_ids)
    n_edges = len(edges.parents)
    return PhasedSamples(
        contig=contig,
        sample_ids=sample_ids,
        positions=np.zeros(0, dtype=np.int64),
        component_ids=np.zeros(0, dtype=np.int32),
        bin_edges=np.zeros(0, dtype=np.int64),
        bin_edge_offsets=np.zeros(1, dtype=np.int64),
        bin_centers=np.zeros(0, dtype=np.float64),
        calls=np.zeros((n_samples, 0, 2), dtype=np.int8),
        coverage=np.zeros((0, 2), dtype=np.int64),
        coverage_offsets=np.zeros(n_samples + 1, dtype=np.int64),
        edges_identity=edges.identity,
        frame_undetermined=np.zeros((n_samples, 0), dtype=np.int8),
        phase_breaks=np.zeros(0, dtype=np.int64),
        phase_break_offsets=np.zeros(n_samples + 1, dtype=np.int64),
        chain_source=np.zeros((n_edges, 0), dtype=np.int8),
        chain_support=np.zeros((n_edges, 0), dtype=np.float32),
        chain_reset=np.zeros((n_edges, 0), dtype=np.bool_),
        diagnostics=PhaseDiagnostics((), (), (), (), 0, 0, 0, 0, 0, 0, (), ()),
    )


def test_b226_empty_contig_recombination_preserves_map_contract():
    """B-226: empty contig (len(positions) == 0) does not raise IndexError in map_bins, genetic_coordinates,
    or map_chromosome, and satisfies RecombinationMap (Bm=0, Bm+1=1) contract and report consumers."""
    supplied_map = ChromosomeGeneticMap(
        "chr_empty",
        positions_bp=np.array([100.0, 1000.0], dtype=np.float64),
        map_cm=np.array([0.0, 1.0], dtype=np.float64),
    )
    fallback_map = ChromosomeGeneticMap("chr_empty")

    empty_pos = np.zeros(0, dtype=np.int64)
    empty_comp = np.zeros(0, dtype=np.int32)
    bins = map_bins(empty_pos, empty_comp, 1000)
    assert_array_equal(bins, np.zeros(1, dtype=np.float64))
    assert genetic_coordinates(empty_pos, supplied_map) == (None, None, None)

    names = ("parent", "child")
    edges = ParentEdges(names, np.array([0]), np.array([1]), np.array([0]), np.array([0, 1]), np.array([2, 2]))
    phase = _empty_phased_samples("chr_empty", names, edges)
    params = RecombinationParameters(bin_bp=1000)

    for gmap in (supplied_map, fallback_map):
        product = map_chromosome(phase, edges, params, gmap)
        curve = product.map
        assert curve.edges_bp.shape == (1,)
        assert curve.cumulative_observed_cM.shape == (1,)
        assert curve.cumulative_observed_cM[0] == 0.0
        assert curve.crossover_count.shape == (0,)
        assert curve.exposure_meiosis_bp.shape == (0,)
        assert curve.expected_crossovers.shape == (0,)
        assert curve.called_exposure_meiosis_bp.shape == (0,)
        assert curve.called_rate_cM_per_Mb.shape == (0,)
        assert curve.covered_bp.shape == (0,)
        assert curve.effective_meioses.shape == (0,)
        assert curve.rate_cM_per_Mb.shape == (0,)
        assert curve.cM_on_covered_bp.shape == (0,)
        assert product.expected_crossovers.shape == (1, 0)
        assert product.exposure.shape == (1, 0)
        assert product.summary.cumulative_observed_cM == 0.0
        assert product.summary.crossovers == 0
        # Downstream report table and figure consumers handle Bm=0 cleanly.
        table = map_table(curve)
        assert all(len(col) == 0 for col in table.values())
        fig = map_figure("chr_empty", curve)
        assert fig is not None


def test_b234_recombination_publish_contig_marks_complete_on_resume_and_expected_return_hint(tmp_path, monkeypatch):
    """B-234: publish_contig writes complete/recombination on a resume hit (e.g. crash between records.write and
    mark_complete), and recombination.records.expected carries return annotation Derivation."""
    assert get_type_hints(recomb_records.expected)["return"] is Derivation

    names = ("parent", "child")
    edges = ParentEdges(names, np.array([0]), np.array([1]), np.array([0]), np.array([0, 1]), np.array([2, 2]))
    gmap = ChromosomeGeneticMap("chr1")
    params = RecombinationParameters(bin_bp=1000)
    phase = _empty_phased_samples("chr1", names, edges)
    expected = recomb_records.derivation("chr1", names, "phase-id", edges, params, gmap)

    cfile = CheckpointFile(tmp_path / "chr1.ckpt", kind="contig", name="chr1")
    product = recomb_tasks.execute_recombination(phase, edges, params, gmap)
    # Simulate crash after records.write() and before mark_complete().
    recomb_records.write(cfile, expected, product)
    assert cfile.has(recomb_records.KEY)
    assert not cfile.has("complete/" + recomb_records.KEY)

    def fail_if_recomputed(*args, **kwargs):
        raise AssertionError("publish_contig should have resumed without recomputing")

    monkeypatch.setattr(recomb_tasks, "execute_recombination", fail_if_recomputed)
    resumed = recomb_tasks.publish_contig(cfile, phase, edges, params, gmap, expected)
    assert resumed.contig == "chr1"
    assert cfile.has("complete/" + recomb_records.KEY)
