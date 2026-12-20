"""Wave 3H equivalence, memory-bound, concurrency, and kernel-overload regression tests.

Covers all Wave 3H master-table items (strictly Behav scientific-equivalence preserving):
- B-068 & B-069: label_continuity raw-only parts= verification and fused thread-local link reduction
- B-070: read_operator/read_inputs/read_factor on-the-fly tempering, shared['rows'] drop, unordered {g1, g2} canon
- B-071 & B-197: read_chain uint16 backpointers, sqrt(B) checkpoints, atomic _read_headroom, feature[1] dedup
- B-198, B-199, B-200: fidelity need_stats=False & sum-only contraction, genotype_laws stride-1 tiling & zero-mass guard,
  emissions <=11 site-law representatives & bin class dedup
- B-201, B-203, B-204: CorrectedLikelihoods CoW view, lazy PairArray/read-state miss_profile, streamed refit_chromosome
  & histogram, _count_profiles pair-aggregated Gauss-Seidel, _founder_yield_em per-bin DSU & pair EM
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from haplotype_reconstruction.contracts.evidence import ContigEvidence
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.likelihoods import (
    CodedLikelihoods,
    LikelihoodSlice,
    LikelihoodView,
    gather_likelihoods,
)
from haplotype_reconstruction.contracts.observations import PairArray, pair_views
from haplotype_reconstruction.contracts.painting import ComponentPainting, Painting
from haplotype_reconstruction.contracts.panels import ComponentPanel
from haplotype_reconstruction.core.kernels import declarations, install_signature_guard
from haplotype_reconstruction.engine import memory as engine_memory
from haplotype_reconstruction.science.evidence.read_model.fit import fixed_model
from haplotype_reconstruction.science.painting import (
    emissions,
    fidelity,
    genotype_laws,
    label_continuity,
    read_chain,
    read_decode,
    read_factor,
    read_inputs,
    read_operator,
    states as painting_states,
    transitions,
)
from haplotype_reconstruction.science.painting.parameters import PaintingParameters, ReadStateParameters
from haplotype_reconstruction.science.shared import reads as shared_reads
from haplotype_reconstruction.science.refit import miss as refit_miss
from haplotype_reconstruction.science.refit import run as refit_run
from haplotype_reconstruction.science.refit import yield_loss as refit_yl
from haplotype_reconstruction.science.refit.parameters import RefitParameters
from haplotype_reconstruction.stages.painting import compute as painting_compute
from haplotype_reconstruction.stages.painting.contamination import CorrectedLikelihoods


# --------------------------------------------------------------------------- B-068 & B-069: label_continuity


def test_b069_fused_link_transposition_matches_dense_reference():
    """Fused thread-local _add_link_transposition_gains matches materializing full [n_links, W, S^2] left/right."""
    rng = np.random.default_rng(6901)
    n_samples, n_states, n_slots, n_links, n_segments = 6, 6, 4, 4, 5
    width = n_states * n_states
    n_parts = n_links * 2
    part_emissions = rng.normal(-2.0, 1.0, size=(n_samples, width, n_parts))
    part_segment = np.repeat(np.arange(n_segments, dtype=np.int64), 2)[:n_parts]
    state_maps = np.broadcast_to(np.arange(width, dtype=np.int64)[None, :], (n_segments, width)).copy()
    link_slot = np.arange(n_links, dtype=np.int64)
    link_segment = np.arange(1, n_links + 1, dtype=np.int64)
    link_first_part = np.arange(0, n_parts, 2, dtype=np.int64)
    link_stop_part = link_first_part + 2
    forward = rng.normal(-1.0, 0.8, size=(n_samples, n_slots, width))
    backward = rng.normal(-1.0, 0.8, size=(n_samples, n_slots, width))
    eligible = np.array([True, True, False, True, True, True], dtype=np.bool_)
    pairs = np.array([[i, j] for i in range(n_states - 1) for j in range(i + 1, n_states - 1)], dtype=np.int64)

    # Reference: explicitly materialize [n_links, n_samples, S^2] left/right arrays + legacy _add_transposition_gains.
    ref_left = np.empty((n_links, n_samples, width), dtype=np.float64)
    ref_right = np.empty((n_links, n_samples, width), dtype=np.float64)
    for lk in range(n_links):
        ref_left[lk] = forward[:, link_slot[lk], :]
        ref_right[lk] = backward[:, link_slot[lk], :]
        for part in range(int(link_first_part[lk]), int(link_stop_part[lk])):
            seg = int(part_segment[part])
            if seg < int(link_segment[lk]):
                ref_left[lk] += part_emissions[:, state_maps[seg], part]
            else:
                ref_right[lk] += part_emissions[:, state_maps[seg], part]
    ref_gains = np.zeros((n_links, len(pairs)), dtype=np.float64)
    base_max = np.max(ref_left[:, eligible] + ref_right[:, eligible], axis=-1)
    for p_idx, (a, b) in enumerate(pairs):
        order = np.arange(n_states, dtype=np.int64)
        order[[a, b]] = order[[b, a]]
        diplotypes = (n_states * order[:, None] + order).ravel()
        ref_gains[:, p_idx] = (
            np.max(ref_left[:, eligible] + ref_right[:, eligible][..., diplotypes], axis=-1) - base_max
        ).sum(axis=1)

    got_gains = np.zeros((n_links, len(pairs)), dtype=np.float64)
    label_continuity._add_link_transposition_gains(
        got_gains, part_emissions, part_segment, state_maps, link_slot, link_segment,
        link_first_part, link_stop_part, forward, backward, eligible, pairs, n_states,
    )
    # Floating-point accumulation order is identical per sample/link; rtol=1e-9/atol=1e-10 tolerates FMA/ULP drift.
    assert_allclose(got_gains, ref_gains, rtol=1e-9, atol=1e-10)


def test_b068_is_read_builder_detects_direct_and_partial_wrapped():
    """_is_read_builder detects ReadEmissionBuilder directly and through functools.partial, rejecting scalar builders."""
    class _FakeReadBuilder:
        def sample_bytes(self, *args, **kwargs):
            return 1024

        def __call__(self, *args, **kwargs):
            return None

    fake_read = _FakeReadBuilder()
    assert label_continuity._is_read_builder(fake_read)
    assert label_continuity._is_read_builder(partial(fake_read, columns=np.arange(4)))
    assert not label_continuity._is_read_builder(emissions.tempered_emissions)
    assert not label_continuity._is_read_builder(partial(emissions.tempered_emissions, allele_misread=0.0))


# --------------------------------------------------------------------------- B-070: read_factor / operator / inputs


def test_b070_unordered_canon_and_on_the_fly_tempering_match_ordered():
    """Unordered {g1, g2} canonicalization + on-the-fly per-bin tempering matches ordered bin_matrices."""
    rng = np.random.default_rng(7001)
    n_samples, n_labels, n_bins = 4, 8, 6
    minor = 1  # own classes = 5
    own = 2 * minor + 3
    sites_per_bin = 12
    n_sites = n_bins * sites_per_bin
    bin_starts = np.arange(0, n_sites, sites_per_bin, dtype=np.int64)
    bin_stops = bin_starts + sites_per_bin

    # Build homologue-swap-symmetric per-site operator inputs matching read_operator physics:
    # transition [L, N, C, C] and law [L, N, C] are own_perm-invariant; class_lik [N, L, 4, C] has
    # 00 & 11 own_perm-invariant and 10[c] == 01[own_perm[c]].
    base_op = rng.uniform(0.05, 1.0, size=(n_sites, n_samples, own, own))
    own_perm = read_factor.swap_classes(minor)
    trans = 0.5 * (base_op + base_op[:, :, own_perm, :][:, :, :, own_perm])
    trans /= trans.sum(axis=-1, keepdims=True)
    raw_law = rng.uniform(0.05, 1.0, size=(n_sites, n_samples, own))
    law = 0.5 * (raw_law + raw_law[:, :, own_perm])
    law /= law.sum(axis=-1, keepdims=True)
    raw_clik = rng.uniform(0.05, 1.0, size=(n_samples, n_sites, 4, own))
    clik = raw_clik.copy()
    clik[:, :, 0, :] = 0.5 * (raw_clik[:, :, 0, :] + raw_clik[:, :, 0, own_perm])
    clik[:, :, 3, :] = 0.5 * (raw_clik[:, :, 3, :] + raw_clik[:, :, 3, own_perm])
    clik[:, :, 2, :] = clik[:, :, 1, :][..., own_perm]
    gl = rng.dirichlet(np.ones(3), size=(n_samples, n_sites))
    seen = rng.random((n_samples, n_sites)) > 0.1
    alt_rows = rng.choice([0.0, 0.5, 1.0], size=(n_labels, n_sites), p=[0.45, 0.1, 0.45])
    alt_rows[-1] = rng.uniform(0.1, 0.9, size=n_sites)
    cohort = rng.dirichlet(np.ones(3), size=(n_samples, n_sites))
    background = (gl * cohort).sum(axis=2)
    miss = np.zeros(n_sites, dtype=np.float64)
    counts = np.zeros((n_samples, n_sites, 2), dtype=np.float64)
    err = np.full(n_samples, 0.01, dtype=np.float64)
    loss = np.zeros(n_samples, dtype=np.float64)
    depth = np.zeros(n_samples, dtype=np.float64)
    bypass = np.zeros(n_samples, dtype=np.bool_)

    tape, initial = read_operator.site_tape(
        (trans, law, clik), seen, alt_rows, gl, background, 0.01, bin_starts, bin_stops,
        counts, err, loss, depth, bypass, miss=miss, homozygote_factor=0.0,
    )
    swap_perm = own_perm
    # Test both untempered (w=1) and tempered (0 < w < 1) weights.
    for weight in (np.ones((n_samples, n_bins)), rng.uniform(0.25, 0.95, size=(n_samples, n_bins))):
        ref_mat, ref_log = read_operator.bin_matrices(tape, initial, weight, swap_perm=None)
        shared: dict = {}
        got_mat, got_log = read_operator.bin_matrices(tape, initial, weight, shared=shared, swap_perm=swap_perm)
        # Matrices are float32 (~1e-7 precision); log scales are float64 (rtol=1e-9, atol=1e-10).
        assert_allclose(got_mat, ref_mat, rtol=1e-5, atol=1e-6)
        assert_allclose(got_log, ref_log, rtol=1e-9, atol=1e-10)
        # Verify _DeferredMatrices reuses and then releases shared['rows'] after its last tempered consumer finishes.
        if np.any(weight != 1.0):
            assert "rows" in shared
            deferred = read_inputs._DeferredMatrices(tape, initial, weight, swap_perm, shared, [1])
            d_mat, d_log = deferred()
            assert "rows" not in shared
            assert_allclose(d_log, ref_log, rtol=1e-9, atol=1e-10)
            assert_allclose(d_mat, ref_mat, rtol=1e-5, atol=1e-6)

    # Read-only weight & swap_perm compile 0 new Numba overloads (requires writable C-contiguous normalization).
    install_signature_guard()
    ro_weight = rng.uniform(0.25, 0.95, size=(n_samples, n_bins))
    ro_weight.flags.writeable = False
    ro_perm = own_perm.copy()
    ro_perm.flags.writeable = False
    before_sigs = (
        set(read_operator._compile_bins.signatures),
        set(read_operator._untempered_rows.signatures),
        set(read_operator.carry_correction.signatures),
    )
    ro_mat, ro_log = read_operator.bin_matrices(tape, initial, ro_weight, swap_perm=ro_perm)
    after_sigs = (
        set(read_operator._compile_bins.signatures),
        set(read_operator._untempered_rows.signatures),
        set(read_operator.carry_correction.signatures),
    )
    assert after_sigs == before_sigs, "read-only weight/swap_perm must compile 0 new Numba overloads"
    ref_ro_mat, ref_ro_log = read_operator.bin_matrices(tape, initial, ro_weight.copy(), swap_perm=None)
    # float32 matrices (~1e-7 precision) and float64 log scales (above ULP drift per AGENTS.md §2.6).
    assert_allclose(ro_mat, ref_ro_mat, rtol=1e-5, atol=1e-6)
    assert_allclose(ro_log, ref_ro_log, rtol=1e-9, atol=1e-10)


def test_b070_unit_batch_foreign_own_blocks_swap_perm_and_validation(monkeypatch):
    """own_blocks(unit_batches=True, foreign_read_share>0, >=3 founders, bypassed) stays in-bounds in Python & Numba."""
    rng = np.random.default_rng(7031)
    n_samples, n_founders, n_bins, sites_per_bin = 3, 4, 4, 6
    n_labels = n_founders + 1  # >= 3 founders + BACKGROUND
    n_sites = n_bins * sites_per_bin
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 500
    # Deep counts at every site so every sample bypasses the read state (_unit_batch == True -> own=1, width=2).
    counts = np.full((n_samples, n_sites, 2), 80, dtype=np.int32)
    cohort = np.broadcast_to(np.array([0.25, 0.25], dtype=np.float64), (n_samples, n_sites, 2)).copy()
    error_rate = np.full(n_samples, 0.01, dtype=np.float64)
    covering = np.full(n_samples, 80.0, dtype=np.float64)

    rs_params = ReadStateParameters()
    builder = read_inputs.ReadEmissionBuilder(
        base=partial(emissions.tempered_emissions, cohort=cohort),
        counts=counts,
        positions=positions,
        survival=shared_reads.no_survival(rs_params),
        error_rate=error_rate,
        covering=covering,
        cohort=cohort,
        minor=1,  # 2 * minor + 3 = 5 own classes, while unit_batches + foreign_read_share yields width = 2
        parameters=rs_params,
        unit_batches=True,
        corrected_rows=tuple(range(n_samples)),  # D08-07: deep + zero foreign_depth yields genuine unit bypass
        foreign_read_share=0.05,
    )
    assert_array_equal(builder._swap_perm(1), np.array([0], dtype=np.int64))
    assert_array_equal(builder._swap_perm(2), np.array([0, 1], dtype=np.int64))

    rows = np.arange(n_samples, dtype=np.int64)
    sites = np.arange(n_sites, dtype=np.int64)
    gl = rng.dirichlet(np.ones(3), size=(n_samples, n_sites))
    observed = np.ones((n_samples, n_sites), dtype=np.bool_)
    # Construct founder haplotypes with duplicate bins so unordered_pair_representatives emits swapped[p, b] == True.
    alt_rows = np.zeros((n_labels, n_sites), dtype=np.float64)
    alt_rows[0] = 0.0
    alt_rows[1] = 1.0
    alt_rows[2] = 0.0  # matches founder 0 -> pair (1, 2) mirrors representative (0, 1) with swapped=True
    alt_rows[3] = 1.0  # matches founder 1 -> pair (2, 3) shares representative (0, 1)
    alt_rows[-1] = 0.4
    starts = np.arange(0, n_sites, sites_per_bin, dtype=np.int64)
    stops = starts + sites_per_bin

    tape, initial = read_operator.site_tape(
        *builder._operator_inputs(rows, sites, gl, observed, alt_rows, 0.01, starts, stops)
    )
    assert initial.shape == (n_samples, 2)
    assert bool(tape[8].all())  # all bypassed
    perm = builder._swap_perm(initial.shape[1])
    assert_array_equal(perm, np.array([0, 1], dtype=np.int64))

    rep, swapped = read_factor.unordered_pair_representatives(alt_rows, starts, stops, tape[2], tape[3])
    assert bool(swapped.any()), "fixture must exercise mirrored unordered pairs with swapped[p, b] == True"

    # 1. Compiled Numba path through builder.own_blocks (both unit and tempered weights).
    expected_mat = np.zeros((n_samples, len(tape[2]), n_bins, 2, 2), dtype=np.float32)
    expected_mat[..., 0, 0] = 1.0
    expected_log = np.zeros((n_samples, len(tape[2]), n_bins), dtype=np.float64)
    for weight in (np.ones((n_samples, n_bins)), np.full((n_samples, n_bins), 0.6)):
        got_mat, got_log, got_init = builder.own_blocks(
            rows, sites, gl, observed, alt_rows, 0.01, starts, stops, weight
        )
        assert got_init.shape == (n_samples, 2)
        # Bypassed float outputs are compared with tolerance above ULP drift per AGENTS.md §2.6.
        assert_allclose(got_mat, expected_mat, rtol=1e-9, atol=1e-10)
        assert_allclose(got_log, expected_log, rtol=1e-9, atol=1e-10)

    # 2. Pure-Python .py_func execution of _compile_bins and _untempered_rows (bounds-checked by NumPy).
    py_mat = np.full_like(expected_mat, -7.0)
    py_log = np.full_like(expected_log, -7.0)
    read_operator._compile_bins.py_func(tape, np.full((n_samples, n_bins), 0.6), rep, swapped, perm, py_mat, py_log)
    assert_allclose(py_mat, expected_mat, rtol=1e-9, atol=1e-10)
    assert_allclose(py_log, expected_log, rtol=1e-9, atol=1e-10)

    py_rows = np.full((n_samples, len(tape[2]), n_bins, 2), -7.0, dtype=np.float64)
    py_rlogs = np.full((n_samples, len(tape[2]), n_bins), -7.0, dtype=np.float64)
    read_operator._untempered_rows.py_func(tape, rep, swapped, perm, py_rows, py_rlogs)
    expected_rows = np.zeros_like(py_rows)
    expected_rows[..., 0] = 1.0
    assert_allclose(py_rows, expected_rows, rtol=1e-9, atol=1e-10)
    assert_allclose(py_rlogs, expected_log, rtol=1e-9, atol=1e-10)

    # 3. bin_matrices rejects malformed, non-integer, out-of-range, duplicate, or non-involution swap_perm.
    unit_w = np.ones((n_samples, n_bins), dtype=np.float64)
    for bad_perm in (
        np.array([0, 3, 4, 1, 2], dtype=np.int64),  # wrong length (the original 3D bug)
        np.array([0, 2], dtype=np.int64),            # index >= width
        np.array([-1, 0], dtype=np.int64),           # negative index
        np.array([[0, 1]], dtype=np.int64),          # wrong ndim
        np.array([0.5, 1.5], dtype=np.float64),      # float dtype
        np.array([False, True], dtype=np.bool_),     # bool dtype
    ):
        with pytest.raises(ValueError, match="swap_perm"):
            read_operator.bin_matrices(tape, initial, unit_w, swap_perm=bad_perm)

    initial_w3 = np.ones((n_samples, 3), dtype=np.float64)
    for bad_w3_perm in (
        np.array([0, 0, 0], dtype=np.int64),  # duplicate entries (not a permutation)
        np.array([1, 2, 0], dtype=np.int64),  # 3-cycle (not an involution)
    ):
        with pytest.raises(ValueError, match="involution"):
            read_operator.bin_matrices(tape, initial_w3, unit_w, swap_perm=bad_w3_perm)

    # 4. [NIT #6] When > 1 build shares a tape (even with unit weights), unordered_pair_representatives is reused.
    rep_calls = 0
    orig_urep = read_operator.unordered_pair_representatives

    def spy_urep(*a, **k):
        nonlocal rep_calls
        rep_calls += 1
        return orig_urep(*a, **k)

    monkeypatch.setattr(read_operator, "unordered_pair_representatives", spy_urep)
    shallow_counts = np.full((n_samples, n_sites, 2), 2, dtype=np.int32)
    multi_builder = read_inputs.ReadEmissionBuilder(
        base=partial(emissions.tempered_emissions, cohort=cohort),
        counts=shallow_counts,
        positions=positions,
        survival=shared_reads.no_survival(rs_params),
        error_rate=error_rate,
        covering=np.full(n_samples, 2.0, dtype=np.float64),
        cohort=cohort,
        minor=1,
        parameters=rs_params,
        confidence_correlation=0.0,  # differs from site_correlation=0.2, produces all-1.0 confidence weights
    )
    em_out, _, _ = multi_builder(
        gl, observed, sites, slice(None), alt_rows[:-1], alt_rows[-1], starts, stops,
        PaintingParameters(), robustness_epsilon=0.01, site_correlation=0.2,
    )
    assert rep_calls == 1
    assert em_out.confidence is not None
    assert em_out.confidence.shared is not None and "rows" not in em_out.confidence.shared
    em_out.confidence()
    assert rep_calls == 1, "deferred unit-weight confidence build must reuse shared unordered_pair_representatives"


# --------------------------------------------------------------------------- B-071 & B-197: read_chain & headroom


def _random_read_chain_problem(seed: int, n_samples: int = 4, n_labels: int = 4, n_bins: int = 19, width: int = 5):
    rng = np.random.default_rng(seed)
    capable = np.ones(n_labels, dtype=np.int64)
    capable[-1] = 0
    tracks = fidelity.track_states(capable)
    n_track = tracks.n_track
    n_pairs = n_track * n_track
    n_u = n_labels * (n_labels + 1) // 2
    pair_u, pair_swap = read_chain.track_pair_maps(tracks.labels, tracks.emission, n_labels)
    perm = np.arange(width, dtype=np.int64)
    if width >= 3:
        perm[1], perm[2] = 2, 1
    raw = rng.normal(-3.0, 1.5, size=(n_samples, n_labels * n_labels, n_bins))
    em = fidelity.structured_emissions(raw, tracks)
    read_mat = rng.uniform(0.05, 1.0, size=(n_samples, n_u, n_bins, width, width)).astype(np.float32)
    read_log = rng.normal(-0.5, 0.3, size=(n_samples, n_u, n_bins))
    read_init = rng.dirichlet(np.ones(width), size=n_samples)
    dest = transitions.destination_law(n_labels, 0.05)
    morgans = rng.uniform(0.002, 0.02, size=n_bins - 1)
    edge_bp = rng.uniform(500.0, 5000.0, size=n_bins - 1)
    trans = transitions.track_transition(transitions.reset_probabilities(morgans, 1.5), dest)
    fid = fidelity.fidelity_table(edge_bp, 0.04, 1e-4)
    initial = fidelity.initial_log(tracks, capable, 0.04, dest)
    return (
        em, read_mat, read_log, pair_u, pair_swap, perm, read_init,
        tracks.labels, tracks.fidelity, tracks.error_of, capable, initial,
        trans, fid, 0.04,
    )


@pytest.mark.parametrize("stride", [2, 3, 5])
def test_b071_read_chain_checkpointing_matches_uncheckpointed(stride):
    """_read_chain_kernel with sqrt(B) checkpointing matches stride=1 on all outputs and log-likelihood-only mode."""
    args = _random_read_chain_problem(7101 + stride, n_samples=4, n_labels=4, n_bins=19, width=4)
    eligible = np.array([True, True, False, True], dtype=np.bool_)
    for need_stats in (True, False):
        ref = read_chain.read_chain_kernel(
            *args, eligible, True, True, True, True, need_stats=need_stats, checkpoint_stride=1
        )
        got = read_chain.read_chain_kernel(
            *args, eligible, True, True, True, True, need_stats=need_stats, checkpoint_stride=stride
        )
        for idx, (a, b) in enumerate(zip(got, ref, strict=True)):
            # Segment replay recomputes identical floating-point forward steps; rtol=1e-9/atol=1e-10 guards ULP drift.
            assert_allclose(a, b, rtol=1e-9, atol=1e-10, err_msg=f"output {idx} mismatch (need_stats={need_stats})")

    # Log-likelihood-only mode (skips backward completely) matches full forward-backward log-likelihood.
    ref_full = read_chain.read_chain_kernel(*args, eligible, True, False, False, True, need_stats=True, checkpoint_stride=1)
    got_ll = read_chain.read_chain_kernel(*args, eligible, False, False, False, True, need_stats=False, checkpoint_stride=stride)
    assert_allclose(got_ll[9], ref_full[9], rtol=1e-9, atol=1e-10)
    assert_allclose(got_ll[11], ref_full[11], rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("stride", [2, 3, 5])
def test_b071_b197_read_viterbi_checkpoint_and_uint16_exact_paths(stride):
    """_read_viterbi_kernel with uint16 backpointers, feature[1] dedup, and checkpointing matches stride=1 exactly."""
    args = _random_read_chain_problem(7197 + stride, n_samples=4, n_labels=4, n_bins=21, width=5)
    bypass = np.array([False, True, False, False], dtype=np.bool_)
    tie = 1e-10
    for both, direction in ((True, 0), (False, 0), (False, 1)):
        ref = read_chain.read_viterbi_kernel(*args, tie, direction, both=both, bypass=bypass, checkpoint_stride=1)
        got = read_chain.read_viterbi_kernel(*args, tie, direction, both=both, bypass=bypass, checkpoint_stride=stride)
        # Discrete Viterbi path states must match identically.
        assert_array_equal(got, ref)


def test_b071_working_set_bytes_and_uint16_overflow_guard():
    """Checkpointed working_set_bytes at K=30 B=4000 C=6 is >10x below dense int64 tables; >65535 pairs raises."""
    n_track, n_bins, width = 61, 4000, 6
    n_pairs = n_track * n_track
    dense_viterbi = n_bins * n_pairs * 8 + (n_bins - 1) * n_pairs * (width + 1) * 8
    dense_fb = n_bins * n_pairs * width * 8
    ckpt_viterbi = read_chain.working_set_bytes(n_track, n_bins, width, search=True)
    ckpt_fb = read_chain.working_set_bytes(n_track, n_bins, width, search=False)
    assert ckpt_viterbi * 10 < dense_viterbi
    assert ckpt_fb * 10 < dense_fb

    # uint16 overflow guard fires cleanly before invoking the kernel.
    huge_em = np.empty((1, 65536, 2), dtype=np.float64)
    dummy_init = np.ones((1, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="65535"):
        read_chain.read_viterbi_kernel(huge_em, None, None, None, None, None, dummy_init, 0)


def test_b071_atomic_read_headroom_coordination(tmp_path, monkeypatch):
    """Concurrent tasks reserve headroom atomically without double-allocating and release cleanly on exit."""
    ledger_base = tmp_path / "gov_ledger"
    fake_gov = SimpleNamespace(handle=str(ledger_base), limit=100 << 30, pressure_sample=lambda: (20 << 30, 100 << 30))
    monkeypatch.setattr(painting_compute, "current_governor", lambda: fake_gov)
    monkeypatch.setattr(painting_compute, "memory_pressure", lambda: (20 << 30, 100 << 30, 80 << 30))
    monkeypatch.setattr(painting_compute, "affinity_cpus", lambda: 64)
    monkeypatch.setattr(painting_compute, "thread_budget", lambda: SimpleNamespace(threads=lambda: 16))
    # Freeze RSS delta to 0 so reservations remain unmaterialized during concurrent planning.
    monkeypatch.setattr(painting_compute, "_process_rss_bytes", lambda pid: 100 << 20)

    # Mock minimal builder, states, bins for _read_batches.
    builder = SimpleNamespace(
        minor=1,
        cache_bytes=0,
        cache_statistics=lambda: {"bytes": 0},
        fit_bytes=lambda *a: 1 << 20,
        sample_bytes=lambda *a, **kw: 100 << 20,
    )
    states = SimpleNamespace(n_states=6, anchored=np.ones(5, dtype=bool), n_sites=1000)
    bins = SimpleNamespace(n_bins=100)
    selected = np.arange(1000, dtype=np.int64)

    leases = [painting_compute._HeadroomLease() for _ in range(4)]
    try:
        # Four 16-core tasks run concurrently on a 64-core node with 70 GiB soft headroom.
        def reserve_one(lease):
            return painting_compute._read_batches(builder, selected, states, bins, 16, 16, 1, 0, lease=lease)

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(reserve_one, leases))
        assert all(lease.active for lease in leases)
        # All 4 leases recorded in the shared ledger file; remaining headroom reflects their sum.
        rem = painting_compute._read_headroom(16)
        full = 70 << 30
        assert rem < full
        assert all(r[0] >= 1 and r[1] >= 1 for r in results)
    finally:
        for lease in leases:
            lease.release()
    # After releasing all leases, full 16/64 share is restored.
    assert painting_compute._read_headroom(16) == (70 << 30) * 16 // 64


def test_b071_headroom_sidecar_cleanup_short_write_and_safe_release(tmp_path, monkeypatch):
    """MemoryGovernor.close() unlinks .read_headroom, commit_file handles short writes, and release() survives OSError."""
    # 1. MemoryGovernor.close() removes both the main ledger and its .read_headroom sidecar.
    monkeypatch.setattr(engine_memory, "_directory", lambda: tmp_path)
    gov = engine_memory.MemoryGovernor.create(memory_limit=8 << 30)
    try:
        ledger_path = Path(gov.handle)
        sidecar_path = Path(f"{gov.handle}.read_headroom")
        sidecar_path.write_text("{}", encoding="utf-8")
        assert ledger_path.exists() and sidecar_path.exists()
    finally:
        gov.close()
    assert not ledger_path.exists()
    assert not sidecar_path.exists()

    # 2. commit_file completes cleanly under short os.write returns (7 bytes per call).
    short_ledger = tmp_path / "short_gov"
    fake_gov = SimpleNamespace(handle=str(short_ledger), limit=100 << 30, pressure_sample=lambda: (20 << 30, 100 << 30))
    monkeypatch.setattr(painting_compute, "current_governor", lambda: fake_gov)
    real_write = os.write
    write_calls = 0

    def short_write(fd, data):
        nonlocal write_calls
        write_calls += 1
        return real_write(fd, bytes(data)[:7])

    monkeypatch.setattr(painting_compute.os, "write", short_write)
    expected_payload = {"tok1": {"pid": os.getpid(), "started": 1, "bytes": 123456, "rss": 654321, "cores": 4}}
    with painting_compute._locked_headroom_state() as (_, commit):
        commit(expected_payload)
    assert write_calls > 1
    with painting_compute._locked_headroom_state() as (loaded, _):
        assert loaded == expected_payload

    # 3. _HeadroomLease.release() catches OSError from commit and always resets lease.active = False.
    lease = painting_compute._HeadroomLease()
    lease.token = "tok1"
    lease.active = True

    def failing_write(fd, data):
        raise OSError("simulated transient filesystem error")

    monkeypatch.setattr(painting_compute.os, "write", failing_write)
    lease.release()  # must not raise
    assert lease.active is False

    # 4. _locked_headroom_state closes fd on BaseException (e.g. KeyboardInterrupt during flock or os.read).
    opened_fds: list[int] = []
    closed_fds: list[int] = []
    real_open = os.open
    real_close = os.close

    def track_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        opened_fds.append(fd)
        return fd

    def track_close(fd):
        closed_fds.append(fd)
        return real_close(fd)

    monkeypatch.setattr(painting_compute.os, "open", track_open)
    monkeypatch.setattr(painting_compute.os, "close", track_close)

    def interrupt_flock(fd, op):
        raise KeyboardInterrupt("simulated interrupt in flock")

    monkeypatch.setattr(painting_compute.fcntl, "flock", interrupt_flock)
    with pytest.raises(KeyboardInterrupt, match="flock"):
        with painting_compute._locked_headroom_state():
            pass
    assert len(opened_fds) == 1 and closed_fds == opened_fds

    monkeypatch.undo()
    monkeypatch.setattr(painting_compute, "current_governor", lambda: fake_gov)
    monkeypatch.setattr(painting_compute.os, "open", track_open)
    monkeypatch.setattr(painting_compute.os, "close", track_close)

    def interrupt_read(fd, n):
        raise KeyboardInterrupt("simulated interrupt in read")

    monkeypatch.setattr(painting_compute.os, "read", interrupt_read)
    with pytest.raises(KeyboardInterrupt, match="read"):
        with painting_compute._locked_headroom_state():
            pass
    assert len(opened_fds) == 2 and closed_fds == opened_fds


# --------------------------------------------------------------------------- B-198, B-199, B-200: painting kernels


def test_b198_fidelity_need_stats_false_and_sum_only_match_full():
    """fidelity.chain_statistics(..., need_stats=False) matches full pass on log-likelihood and all posterior masses."""
    rng = np.random.default_rng(19801)
    n_samples, n_labels, n_bins = 5, 6, 20
    capable = np.ones(n_labels, dtype=np.int64)
    capable[-1] = 0
    tracks = fidelity.track_states(capable)
    raw = rng.normal(-2.5, 1.2, size=(n_samples, n_labels * n_labels, n_bins))
    em = fidelity.structured_emissions(raw, tracks)
    dest = transitions.destination_law(n_labels, 0.08)
    trans = transitions.track_transition(transitions.reset_probabilities(rng.uniform(0.005, 0.03, n_bins - 1), 2.0), dest)
    fid = fidelity.fidelity_table(rng.uniform(1000.0, 5000.0, n_bins - 1), 0.05, 2e-4)
    eligible = np.array([True, False, True, True, True], dtype=np.bool_)

    full = fidelity.chain_statistics(
        em, tracks, capable, trans, fid, 0.05, eligible, dest,
        want_masses=True, emission_masses=True, label_masses=True, bin_likelihood=True, stays=True, need_stats=True,
    )
    fast = fidelity.chain_statistics(
        em, tracks, capable, trans, fid, 0.05, eligible, dest,
        want_masses=True, emission_masses=True, label_masses=True, bin_likelihood=True, stays=True, need_stats=False,
    )
    # Sum-only contraction omits 6 stat arrays but computes mathematically identical backward messages.
    assert_allclose(fast[9], full[9], rtol=1e-9, atol=1e-10)
    assert_allclose(fast[10], full[10], rtol=1e-9, atol=1e-10)
    assert_allclose(fast[11], full[11], rtol=1e-9, atol=1e-10)

    ll_only = fidelity.chain_statistics(
        em, tracks, capable, trans, fid, 0.05, eligible, dest,
        want_masses=False, emission_masses=False, label_masses=False, bin_likelihood=True, need_stats=False,
    )
    assert_allclose(ll_only[9], full[9], rtol=1e-9, atol=1e-10)
    assert_allclose(ll_only[11], full[11], rtol=1e-9, atol=1e-10)


def test_b199_dosage_laws_tiled_equivalence_swap_and_zero_mass_guard():
    """Tiled stride-1 _dosage_laws matches brute-force on monotonic & non-monotonic site_bin, swaps cleanly, no NaN."""
    rng = np.random.default_rng(19901)
    n_samples, labels, n_bins, n_sites = 5, 9, 25, 110
    masses = rng.dirichlet(np.ones(labels * labels), size=(n_samples, n_bins)).transpose(0, 2, 1).copy()
    masses[2, :, 7] = 0.0  # zero-mass bin exercises total <= 0 guard
    masses[1, :, 3] = 1e-320  # subnormal positive total (~8.1e-319) would overflow 1.0 / total to inf
    probs = rng.choice([0.0, 0.5, 1.0], size=(labels, n_sites), p=[0.45, 0.1, 0.45])
    probs[-1] = rng.uniform(0.05, 0.95, size=n_sites)

    def _ref_dosage(m_arr, sb, p_arr):
        out = np.empty((len(m_arr), len(sb), 2), dtype=np.float32)
        for n in range(len(m_arr)):
            for s, b in enumerate(sb):
                ref = alt = tot = 0.0
                for i in range(labels):
                    x = p_arr[i, s]
                    for j in range(labels):
                        y = p_arr[j, s]
                        w = m_arr[n, i * labels + j, b]
                        tot += w
                        if i == j and i < labels - 1:
                            ref += w * (1.0 - x)
                            alt += w * x
                        else:
                            ref += w * (1.0 - x) * (1.0 - y)
                            alt += w * x * y
                if tot > 0.0:
                    out[n, s, 0] = ref / tot
                    out[n, s, 1] = alt / tot
                else:
                    bg = p_arr[-1, s]
                    out[n, s, 0] = (1.0 - bg) ** 2
                    out[n, s, 1] = bg ** 2
        return out

    mono_bin = rng.integers(0, n_bins, size=n_sites, dtype=np.int64)
    mono_bin[:2] = 3
    mono_bin = np.sort(mono_bin)
    assert np.sum(mono_bin == 3) >= 2
    bin3_sites = np.flatnonzero(mono_bin == 3)
    s_bin3_0, s_bin3_1 = int(bin3_sites[0]), int(bin3_sites[1])
    # Exercise ref == 0.0 and alt == 0.0 under subnormal positive total (~8.1e-319):
    # multiplying by 1.0 / total would compute 0.0 * inf = NaN, whereas direct ref / total stays exact and finite.
    probs[:, s_bin3_0] = 1.0
    probs[:, s_bin3_1] = 0.0

    perm_order = rng.permutation(n_sites)
    perm_bin = mono_bin[perm_order]
    perm_probs = probs[:, perm_order]
    p_bin3_0 = int(np.flatnonzero(perm_order == s_bin3_0)[0])
    p_bin3_1 = int(np.flatnonzero(perm_order == s_bin3_1)[0])

    for sb, p_arr, b3_0, b3_1 in ((mono_bin, probs, s_bin3_0, s_bin3_1), (perm_bin, perm_probs, p_bin3_0, p_bin3_1)):
        got = genotype_laws.dosage_laws(masses, sb, p_arr)
        ref = _ref_dosage(masses, sb, p_arr)
        assert np.all(np.isfinite(got))
        # Exact [0, 1] and [1, 0] homozygote endpoints on subnormal bin 3 (tolerance per AGENTS.md §2.6).
        assert_allclose(got[1, b3_0], np.array([0.0, 1.0], dtype=np.float32), rtol=1e-9, atol=1e-10)
        assert_allclose(got[1, b3_1], np.array([1.0, 0.0], dtype=np.float32), rtol=1e-9, atol=1e-10)
        # float32 output precision (~1e-7); rtol=1e-5/atol=1e-6 covers float32 rounding.
        assert_allclose(got, ref, rtol=1e-5, atol=1e-6)
        # 0/1 swap equivariance (including zero-mass and subnormal bins).
        swapped = genotype_laws.dosage_laws(masses, sb, 1.0 - p_arr)
        assert_allclose(swapped[..., ::-1], got, rtol=1e-5, atol=1e-6)


def test_b200_emissions_unique_site_laws_compact_fallback_and_nan_isolation():
    """_emission_kernel and _tempered_into match _pair_bin_score on binary, shared-fill, multi-fractional, and NaN GLs."""
    rng = np.random.default_rng(20001)
    n_samples, n_classes, n_bins = 4, 12, 6
    n_states = n_classes + 1
    sites_per_bin = 10
    n_sites = n_bins * sites_per_bin
    gl = rng.dirichlet(np.ones(3), size=(n_samples, n_sites))
    obs = rng.random((n_samples, n_sites)) > 0.15
    bg = rng.uniform(0.05, 0.95, size=n_sites)
    alt = rng.choice([0.0, 1.0], size=(n_classes, n_sites)).astype(np.float64)
    # Bin 1: single shared fill value 0.5 on two classes -> exercises shared (2,2) SAME vs independent (2,2) DIFF.
    alt[1, 10:20] = 0.5
    alt[2, 10:20] = 0.5
    # Bin 2: two distinct fractional alleles -> forces non-compact _pair_bin_score fallback.
    alt[0, 22] = 0.25
    alt[3, 22] = 0.75
    # Bin 3: NaN in L0 only for sample 0 -> pairs with p0=0 (e.g. (1,1)) must NOT be polluted by L0=NaN.
    gl[0, 33, 0] = np.nan
    obs[0, 33] = True
    alt[4, 33] = 1.0
    alt[5, 33] = 1.0
    # Duplicate class haplotypes in bin 0 to exercise class-rep collapsing.
    alt[6, 0:10] = alt[0, 0:10]
    alt[7, 0:10] = alt[0, 0:10]

    bin_starts = np.arange(0, n_sites, sites_per_bin, dtype=np.int64)
    bin_stops = bin_starts + sites_per_bin
    log_floor = -12.0
    floor_p = math.exp(log_floor)
    uniform_log = max(math.log(1.0 / 3.0), log_floor)

    # Brute-force reference directly via _pair_bin_score.
    ref = np.empty((n_samples, n_states * n_states, n_bins), dtype=np.float64)
    for n in range(n_samples):
        for i in range(n_states):
            for j in range(i, n_states):
                for b in range(n_bins):
                    val = emissions._pair_bin_score(
                        gl, obs, alt, bg, n, i, j, n_classes,
                        int(bin_starts[b]), int(bin_stops[b]), 0, floor_p, uniform_log,
                    )
                    ref[n, i * n_states + j, b] = val
                    ref[n, j * n_states + i, b] = val

    got = emissions._emission_kernel(gl, obs, alt, bg, bin_starts, bin_stops, log_floor)
    # Direct log-sum vs product-rescaling matches well within rtol=1e-9/atol=1e-10 (exact NaN propagation preserved).
    assert_array_equal(np.isnan(got), np.isnan(ref))
    finite = ~np.isnan(ref)
    assert_allclose(got[finite], ref[finite], rtol=1e-9, atol=1e-10)
    # Verify IEEE-754 NaN GL propagation in bin 3 sample 0 matches _pair_bin_score identically across all pairs.
    assert np.all(np.isnan(got[0, :, 3]))
    # Verify shared (2, 2) SAME differs from independent (2, 2) DIFF in bin 1.
    assert not np.allclose(got[:, 1 * n_states + 1, 1], got[:, 1 * n_states + 2, 1])

    # Verify _tempered_into matches binned_emissions / design_effect identically.
    cfg = PaintingParameters(emission_log_floor=log_floor)
    part_bins = np.arange(n_bins, dtype=np.int64)
    win_idx = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    raw_out = np.empty_like(got)
    flags_out = np.empty((n_samples, n_sites), dtype=np.bool_)
    inf_out = np.empty((n_samples, n_sites), dtype=np.bool_)
    emissions.tempered_into(
        gl, obs, alt, bg, bin_starts, bin_stops, part_bins, bin_starts, win_idx,
        (0, n_bins), (0, n_bins), 0, cfg, raw_out, flags_out, inf_out, 0, site_correlation=0.2,
    )
    inf_counts = np.add.reduceat(inf_out.astype(np.int64), bin_starts, axis=1)
    de = emissions.window_design_effect(inf_counts, win_idx, 0.2)
    ref_temp = ref / de[:, None, :]
    assert_array_equal(np.isnan(raw_out), np.isnan(ref_temp))
    assert_allclose(raw_out[finite], ref_temp[finite], rtol=1e-9, atol=1e-10)


# --------------------------------------------------------------------------- B-201, B-203, B-204: refit & contamination


def _coded_evidence_from_dense(rng, n_samples: int, n_sites: int):
    counts = rng.poisson(6.0, size=(n_samples, n_sites, 2)).astype(np.int32)
    err = np.full(n_samples, 0.01)
    het = np.full(n_samples, 0.5)
    # Build lossless CodedLikelihoods for coded samples + dense fallback on last sample.
    widths = np.ones(n_samples, dtype=np.uint8)
    widths[-1] = 0
    rows = np.arange(n_samples, dtype=np.int64)
    rows[-1] = 0
    offsets = [0]
    pairs_list = []
    values_list = []
    codes8 = np.zeros((n_samples - 1, n_sites), dtype=np.uint8)
    for n in range(n_samples - 1):
        uniq, inv = np.unique(counts[n], axis=0, return_inverse=True)
        codes8[n] = inv.astype(np.uint8)
        pairs_list.append(uniq.astype(np.int32))
        e = err[n]
        r_c, a_c = uniq[:, 0].astype(np.float64), uniq[:, 1].astype(np.float64)
        l0 = a_c * np.log(e) + r_c * np.log1p(-e)
        l1 = (r_c + a_c) * np.log(0.5)
        l2 = r_c * np.log(e) + a_c * np.log1p(-e)
        m = np.maximum(l0, np.maximum(l1, l2))
        v = np.stack([np.exp(l0 - m), np.exp(l1 - m), np.exp(l2 - m)], axis=1)
        v /= v.sum(axis=1, keepdims=True)
        values_list.append(v)
        offsets.append(offsets[-1] + len(uniq))
    e = err[-1]
    r_c, a_c = counts[-1, :, 0].astype(np.float64), counts[-1, :, 1].astype(np.float64)
    l0 = a_c * np.log(e) + r_c * np.log1p(-e)
    l1 = (r_c + a_c) * np.log(0.5)
    l2 = r_c * np.log(e) + a_c * np.log1p(-e)
    m = np.maximum(l0, np.maximum(l1, l2))
    dense_gl = np.stack([np.exp(l0 - m), np.exp(l1 - m), np.exp(l2 - m)], axis=1)
    dense_gl /= dense_gl.sum(axis=1, keepdims=True)
    coded = CodedLikelihoods(
        sites=n_sites,
        widths=widths,
        rows=rows,
        offsets=np.asarray(offsets, dtype=np.int64),
        pairs=np.vstack(pairs_list),
        values=np.vstack(values_list),
        codes8=codes8,
        codes16=np.zeros((0, n_sites), dtype=np.uint16),
        codes32=np.zeros((0, n_sites), dtype=np.uint32),
        dense=dense_gl[None, :, :],
    )
    cnt_view, obs_view = pair_views(coded, counts)
    return coded, cnt_view, obs_view, counts


def test_b201_corrected_likelihoods_cow_view_equivalence_and_nbytes():
    """CorrectedLikelihoods replaces only flagged rows without copying unflagged samples and matches dense copy."""
    rng = np.random.default_rng(20101)
    n_samples, n_sites = 12, 40
    coded, _, _, _ = _coded_evidence_from_dense(rng, n_samples, n_sites)
    flagged = np.array([2, 9], dtype=np.int64)
    repl = rng.dirichlet(np.ones(3), size=(len(flagged), n_sites))

    view = CorrectedLikelihoods(coded, flagged, repl)
    ref = coded.materialise()
    ref[flagged] = repl

    assert view.nbytes == repl.nbytes
    assert view.nbytes < ref.nbytes // 4
    # Exact equality by construction: view stores and returns identical float64 rows without arithmetic.
    assert_array_equal(view.materialise(), ref)
    cols = np.array([0, 5, 13, 39], dtype=np.int64)
    assert_array_equal(gather_likelihoods(view, cols, slice(0, 4)), ref[0:4][:, cols])
    assert_array_equal(gather_likelihoods(view, cols, slice(4, 8)), ref[4:8][:, cols])  # zero flagged rows hit
    assert_array_equal(gather_likelihoods(view, cols, slice(2, 3)), ref[2:3][:, cols])  # all flagged rows hit
    assert_array_equal(view[2], ref[2])
    assert_array_equal(view[-1], ref[-1])
    assert_array_equal(view[1:4], ref[1:4])
    assert_array_equal(view[[2, 5, 9]], ref[[2, 5, 9]])
    assert_array_equal(view[5, 13], ref[5, 13])
    assert_array_equal(view[2, cols], ref[2, cols])
    # True NumPy paired fancy indexing (matching lengths) and shape-mismatch IndexError.
    assert_array_equal(view[[2, 5, 9], [0, 5, 13]], ref[[2, 5, 9], [0, 5, 13]])
    with pytest.raises(IndexError):
        _ = view[[2, 5, 9], [0, 5, 13, 39]]
    assert_array_equal(view[[2, 5, 9], 13], ref[[2, 5, 9], 13])
    assert_array_equal(view[:, 13], ref[:, 13])
    # 3D indexing (slice, scalar, fancy, and ellipsis) matches dense ndarray; len > 3 raises IndexError.
    assert_array_equal(view[:, :, ::2], ref[:, :, ::2])
    assert_array_equal(view[2, cols, 1], ref[2, cols, 1])
    assert_array_equal(view[5, cols, 1], ref[5, cols, 1])
    assert_array_equal(view[2, 13, 1], ref[2, 13, 1])
    assert_array_equal(view[5, :, 0], ref[5, :, 0])
    assert_array_equal(view[[2, 5, 9], [0, 5, 13], 1], ref[[2, 5, 9], [0, 5, 13], 1])
    assert_array_equal(view[:, 13, ::2], ref[:, 13, ::2])
    assert_array_equal(view[..., 1], ref[..., 1])
    assert_array_equal(view[...], ref[...])
    # Multi-axis fancy indexing, mixed scalar/slice/fancy transposition, and >1D broadcasting parity.
    assert_array_equal(view[[2, 5], [0, 1], [0, 2]], ref[[2, 5], [0, 1], [0, 2]])
    assert_array_equal(view[:, [0, 5], [0, 2]], ref[:, [0, 5], [0, 2]])
    assert_array_equal(view[[2, 5], :, [0, 2]], ref[[2, 5], :, [0, 2]])
    assert_array_equal(view[2, :, [0, 2]], ref[2, :, [0, 2]])
    assert_array_equal(view[[[2, 5], [9, 2]], [0, 5]], ref[[[2, 5], [9, 2]], [0, 5]])
    # 0D, 1D, 2D, and 3D boolean masks.
    assert_array_equal(view[True], ref[True])
    assert_array_equal(view[False], ref[False])
    assert_array_equal(view[0, True], ref[0, True])
    assert_array_equal(view[0, False], ref[0, False])
    assert_array_equal(view[:, True, :], ref[:, True, :])
    sample_mask = np.arange(n_samples) % 3 == 0
    site_mask = np.arange(n_sites) % 4 == 1
    observed = rng.random((n_samples, n_sites)) > 0.7
    site_gt_mask = rng.random((n_sites, 3)) > 0.75
    mask_3d = rng.random((n_samples, n_sites, 3)) > 0.85
    assert_array_equal(view[sample_mask], ref[sample_mask])
    assert_array_equal(view[:, site_mask], ref[:, site_mask])
    assert_array_equal(view[observed], ref[observed])
    assert_array_equal(view[observed, 1], ref[observed, 1])
    assert_array_equal(view[:, site_gt_mask], ref[:, site_gt_mask])
    assert_array_equal(view[mask_3d], ref[mask_3d])
    assert_array_equal(view[np.zeros((n_samples, n_sites), dtype=bool)], ref[np.zeros((n_samples, n_sites), dtype=bool)])
    # np.newaxis (None) placement, including 3 data axes + None.
    assert_array_equal(view[None, :, :], ref[None, :, :])
    assert_array_equal(view[:, :, None], ref[:, :, None])
    assert_array_equal(view[None, :, :, :], ref[None, :, :, :])
    assert_array_equal(view[:, :, :, None], ref[:, :, :, None])
    assert_array_equal(view[None, [2, 5], [0, 1]], ref[None, [2, 5], [0, 1]])
    assert_array_equal(view[0, 1, 2, None], ref[0, 1, 2, None])
    assert_array_equal(view[None, ..., None], ref[None, ..., None])
    # Negative column arrays on LikelihoodSlice normalize against slice length BEFORE LikelihoodSlice.gather.
    ls = LikelihoodSlice(coded, 10, 30)
    view_ls = CorrectedLikelihoods(ls, flagged, repl[:, 10:30])
    ref_ls = ref[:, 10:30]
    assert_array_equal(view_ls[5, [-1, 0]], ref_ls[5, [-1, 0]])
    assert_array_equal(view_ls[2, [-1, 0]], ref_ls[2, [-1, 0]])
    assert_array_equal(view_ls[:, [-1, -20, 0]], ref_ls[:, [-1, -20, 0]])
    assert_array_equal(view_ls[[2, 5], [-1, 0]], ref_ls[[2, 5], [-1, 0]])
    with pytest.raises(IndexError):
        _ = view_ls[5, [-21, 0]]
    with pytest.raises(IndexError):
        _ = view_ls[5, [20, 0]]
    # Invalid indices raise IndexError: wrong-shape bool masks, float/str arrays, >3 data axes, multiple ellipses.
    for bad_sel in (
        (slice(None), slice(None), slice(None), slice(None)),
        (0, 1, 2, 0),
        (None, slice(None), slice(None), slice(None), slice(None)),
        (True, slice(None), slice(None), slice(None), slice(None)),
        (Ellipsis, Ellipsis),
        np.ones(n_samples - 1, dtype=bool),
        (slice(None), np.ones(n_sites + 1, dtype=bool)),
        np.ones((n_samples, n_sites - 1), dtype=bool),
        np.ones((n_samples, n_sites, 2), dtype=bool),
        np.array([0.0, 1.0]),
        np.array([], dtype=np.float64),
        (slice(None), np.array([0.5])),
        np.array(["0"]),
    ):
        with pytest.raises(IndexError):
            _ = view[bad_sel]

    # Verify __getitem__ never materializes unselected rows or columns from the underlying source.
    gathered_calls: list[tuple[list[int], list[int]]] = []

    class _SpySource(LikelihoodView):
        shape = coded.shape

        def gather(self, samples: slice, columns):
            rows_hit = list(range(*samples.indices(self.shape[0])))
            cols_hit = (
                list(range(*columns.indices(self.shape[1])))
                if isinstance(columns, slice)
                else [int(c) for c in np.asarray(columns)]
            )
            gathered_calls.append((rows_hit, cols_hit))
            return coded.gather(samples, columns)

    spy_view = CorrectedLikelihoods(_SpySource(), flagged, repl)
    assert_array_equal(spy_view[[2, 5, 9], [0, 5, 13]], ref[[2, 5, 9], [0, 5, 13]])
    # Rows 2 and 9 are flagged (served from repl); only unflagged row 5 and columns {0, 5, 13} hit source.
    assert gathered_calls == [([5], [0, 5, 13])]
    gathered_calls.clear()
    assert_array_equal(spy_view[False], ref[False])
    assert gathered_calls == []


def test_b201_read_state_posterior_carriers_skips_gl_and_streamed_refit_matches_single_chunk(monkeypatch):
    """Read-state posterior_carriers never reads GLs; streamed refit & histogram match single-chunk identically."""
    rng = np.random.default_rng(20102)
    n_samples, k_founders, n_sites = 14, 4, 60
    coded, cnt_view, obs_view, dense_counts = _coded_evidence_from_dense(rng, n_samples, n_sites)
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 500
    gmap = ChromosomeGeneticMap("chr1", positions, positions * 1e-8)
    alleles = rng.choice([0, 1], size=(k_founders, n_sites)).astype(np.int8)
    alleles[0, 10:15] = -1
    panel = ComponentPanel(
        index=0,
        start=0,
        stop=1,
        positions=positions,
        released=alleles.copy(),
        inference=alleles.copy(),
        kept=np.ones(n_sites, dtype=bool),
        alt_probability=np.where(alleles < 0, 0.5, alleles.astype(np.float64)),
        support=np.full((k_founders, n_sites), 10.0, dtype=np.float64),
        atomic_offsets=np.array([0], dtype=np.int64),
        atomic_site_starts=np.array([0], dtype=np.int64),
        rows=np.arange(k_founders, dtype=np.int32)[:, None],
    )
    loo = np.clip(rng.uniform(0.1, 0.9, size=n_sites), 0.05, 0.95)
    loo_laws = np.broadcast_to(
        np.stack([(1.0 - loo) ** 2, loo ** 2], axis=-1)[None, :, :], (n_samples, n_sites, 2)
    ).astype(np.float32).copy()
    states = painting_states.build_states(positions, alleles, np.ones(n_sites, dtype=bool), loo)
    cfg_gl = PaintingParameters(
        read_classes=1, max_bin_sites=6, reference_window_max_sites=12, reference_window_min_sites=6, min_bin_sites=2
    )
    bins = painting_states.build_bins(states.positions, gmap, cfg_gl)
    n_bins = bins.n_bins
    n_states = states.n_states

    # Deterministic decoded paths & stored pair masses.
    paths = rng.integers(0, k_founders, size=(n_samples, 2, n_bins), dtype=np.int32)
    pair_states = np.zeros((n_samples, n_bins, 4, 2), dtype=np.uint8)
    pair_masses = np.zeros((n_samples, n_bins, 4), dtype=np.float32)
    for n in range(n_samples):
        for b in range(n_bins):
            a, c = sorted((int(paths[n, 0, b]), int(paths[n, 1, b])))
            pair_states[n, b, 0] = (a, c)
            pair_masses[n, b, 0] = 0.85
            pair_states[n, b, 1] = (0, min(1, k_founders - 1))
            pair_masses[n, b, 1] = 0.10

    trans = transitions.PaintingTransitions(
        n_states,
        np.full(max(0, n_bins - 1), 0.01),
        transitions.destination_law(n_states, 0.05),
        site_correlation=0.15,
    )
    comp = ComponentPainting(
        states=states,
        bins=bins,
        transitions=trans,
        local_keys=np.broadcast_to(np.arange(n_states, dtype=np.int32)[None, :], (n_bins, n_states)).copy(),
        eligible=np.ones(n_samples, dtype=bool),
        labels=paths,
        classes=paths,
        status=np.zeros((n_samples, 2, n_bins), dtype=np.uint8),
        direct=np.ones((n_samples, 2, n_bins), dtype=bool),
        member_ids=np.zeros((n_samples, 2, n_bins), dtype=np.int32),
        member_sets=((),),
        switch_counts=np.zeros(n_samples, dtype=np.int64),
        paths=paths.astype(np.int8),
        panel=panel,
        pair_states=pair_states,
        pair_masses=pair_masses,
    )
    sample_ids = tuple(f"s{i}" for i in range(n_samples))
    ev_lazy = ContigEvidence(
        contig="chr1",
        sample_ids=sample_ids,
        positions=positions,
        likelihoods=coded,
        observed=obs_view,
        counts=cnt_view,
        discovery_sites=np.arange(n_sites, dtype=np.int64),
        founder_excluded=np.zeros(n_samples, dtype=bool),
        site_information=np.ones(n_sites, dtype=np.float64),
        cohort_frequencies=loo.astype(np.float64),
        loo_frequencies=loo_laws,
        payload_identity="w3h_test",
    )

    # 1. Read-state posterior_carriers must NEVER touch evidence.likelihoods.gather.
    class _NoGL(LikelihoodView):
        shape = coded.shape

        def gather(self, samples, columns):
            raise AssertionError("read-state posterior_carriers must not gather GLs")

    painting_rs = Painting(
        contig="chr1", sample_ids=sample_ids, components=(comp,), label_continuity=(),
        parameters=PaintingParameters(
            read_classes=5, max_bin_sites=6, reference_window_max_sites=12, reference_window_min_sites=6, min_bin_sites=2
        ),
        robustness_epsilon=0.01, allele_misread=0.0, emission_divisor=1.0, path_divisor=1.0,
    )
    ev_no_gl = ContigEvidence(
        contig="chr1", sample_ids=sample_ids, positions=positions,
        likelihoods=_NoGL(), observed=obs_view, counts=cnt_view,
        discovery_sites=ev_lazy.discovery_sites, founder_excluded=ev_lazy.founder_excluded,
        site_information=ev_lazy.site_information, cohort_frequencies=ev_lazy.cohort_frequencies,
        loo_frequencies=ev_lazy.loo_frequencies,
        payload_identity="w3h_test",
    )
    carriers_rs = refit_miss.posterior_carriers(painting_rs, ev_no_gl, ev_lazy.loo_frequencies)
    assert len(carriers_rs) == 1 and len(carriers_rs[0][0]) == n_sites

    # CountLaw must stay lazy over PairArray (never call .materialise()).
    read_model = fixed_model(0.01, n_samples)
    err, het = read_model.error_and_heterozygote()
    law = refit_miss.CountLaw(painting_rs, ev_lazy, err, het, read_model.heterozygote_inverse_concentration, None, None)
    assert isinstance(law.counts, PairArray)
    prof = refit_miss.site_profiles(painting_rs, carriers_rs, ev_lazy, err, het,
                                    read_model.heterozygote_inverse_concentration, law=law)
    assert len(prof.sites) == n_sites

    # 2. Streamed multi-chunk chromosome_histogram & refit_chromosome match single-chunk on BOTH routes + FR10 yield.
    painting_gl = Painting(
        contig="chr1", sample_ids=sample_ids, components=(comp,), label_continuity=(),
        parameters=cfg_gl, robustness_epsilon=0.01, allele_misread=0.0, emission_divisor=1.0, path_divisor=1.0,
    )
    refit_cfg = RefitParameters()
    for p_obj in (painting_gl, painting_rs):
        monkeypatch.setattr(refit_run, "_REFIT_CHUNK_BYTES", 256 << 20)
        h_one = refit_run.chromosome_histogram(p_obj, ev_lazy, refit_cfg)
        r_one = refit_run.refit_chromosome(p_obj, ev_lazy, refit_cfg, read_model=read_model)

        # Force tiny chunks (multiple chunks across reference windows).
        monkeypatch.setattr(refit_run, "_REFIT_CHUNK_BYTES", 1024 * 12)
        assert len(refit_run._chunk_plan(n_sites, n_samples, comp, p_obj.parameters.read_classes == 1, 1024 * 12)) > 2
        h_many = refit_run.chromosome_histogram(p_obj, ev_lazy, refit_cfg)
        r_many = refit_run.refit_chromosome(p_obj, ev_lazy, refit_cfg, read_model=read_model)

        # Discrete counts, calls, and changed indices must match identically across chunk sizes.
        assert_array_equal(h_many, h_one)
        assert_array_equal(r_many.components[0].released, r_one.components[0].released)
        assert_array_equal(r_many.components[0].inference, r_one.components[0].inference)
        assert_array_equal(r_many.components[0].changed_rows, r_one.components[0].changed_rows)
        assert_array_equal(r_many.components[0].changed_sites, r_one.components[0].changed_sites)
        assert_array_equal(r_many.components[0].move_source, r_one.components[0].move_source)


def test_b203_count_profiles_pair_gauss_seidel_matches_brute_force():
    """Pair-aggregated Gauss-Seidel _count_profiles matches brute-force cell-scanning Gauss-Seidel on all 8 tables."""
    rng = np.random.default_rng(20301)
    n_samples, n_sites, n_rows = 24, 12, 6
    counts = rng.poisson(5.0, size=(n_samples, n_sites, 2)).astype(np.int32)
    laws3 = rng.dirichlet(np.ones(3), size=(n_samples, n_sites))
    laws = np.ascontiguousarray(laws3[..., [0, 2]])
    scored = (counts.sum(axis=2) > 0) & (rng.random((n_samples, n_sites)) > 0.1)
    weight = rng.uniform(0.2, 1.0, size=(n_samples, n_sites))
    first = rng.integers(0, n_rows, size=(n_samples, n_sites), dtype=np.int64)
    second = rng.integers(0, n_rows, size=(n_samples, n_sites), dtype=np.int64)
    start = rng.integers(0, 2, size=(n_rows, n_sites), dtype=np.int8)
    alternate = 1 - start
    balanced = np.zeros(n_sites, dtype=np.bool_)
    balanced[[1, 5, 9]] = True
    error = rng.uniform(0.005, 0.02, size=n_samples)
    het = rng.uniform(0.45, 0.55, size=n_samples)
    inverse = 0.05
    loss_grid = np.array([0.2, 0.6], dtype=np.float64)
    conv_grid = np.array([0.1, 0.3], dtype=np.float64)
    mis_grid = np.array([0.2], dtype=np.float64)
    bal_grid = np.array([0.25], dtype=np.float64)
    means = np.vstack(
        [het[None, :]]
        + [(het + (1.0 - het) * c)[None, :] for c in conv_grid]
        + [(het * (1.0 - c))[None, :] for c in conv_grid]
        + [np.full((1, n_samples), b) for b in bal_grid]
        + [np.full((1, n_samples), 1.0 - b) for b in bal_grid]
    )
    depth = int(counts.sum(axis=2).max())
    tables = np.empty((means.shape[0], n_samples, 3, depth + 1))
    refit_miss._het_tables(np.ascontiguousarray(means), inverse, tables)

    out_got = [
        np.empty(n_sites),
        np.empty((n_sites, len(loss_grid))),
        np.empty((n_sites, len(loss_grid))),
        np.empty((n_sites, len(conv_grid))),
        np.empty((n_sites, len(conv_grid))),
        np.empty((n_sites, len(mis_grid))),
        np.empty((n_sites, len(bal_grid))),
        np.empty((n_sites, len(bal_grid))),
    ]
    refit_miss._count_profiles(
        counts, laws, scored, weight, first, second, start, alternate, balanced,
        error, het, tables, inverse, 0.01, 0.002, 0.0,
        loss_grid, conv_grid, mis_grid, bal_grid, 8, *out_got,
    )

    # Pure-Python brute-force Gauss-Seidel reference on ordinary model (t=0) and alt_loss[0] (t=1).
    from haplotype_reconstruction.science.shared.observation import misread_unordered, miss_unordered

    for s in range(n_sites):
        idx = np.flatnonzero(scored[:, s])
        if len(idx) == 0:
            assert out_got[0][s] == 0.0
            continue
        for model_t, got_val in ((0, out_got[0][s]), (1, out_got[1][s, 0])):
            tbl = np.empty((len(idx), 3), dtype=np.float64)
            for ci, n in enumerate(idx):
                r_c, a_c = int(counts[n, s, 0]), int(counts[n, s, 1])
                e, h = float(error[n]), float(het[n])
                l0 = a_c * math.log(e) + r_c * math.log1p(-e)
                l1 = float(refit_miss._het_log(tables, 0, int(n), h, inverse, a_c, r_c))
                l2 = r_c * math.log(e) + a_c * math.log1p(-e)
                top = max(l0, l1, l2)
                x0, x1, x2 = math.exp(l0 - top), math.exp(l1 - top), math.exp(l2 - top)
                if model_t == 1:
                    x0, x1, x2 = miss_unordered(x0, x1, x2, float(loss_grid[0]), 0.0)
                q0, q2 = float(laws[n, s, 0]), float(laws[n, s, 1])
                q1 = max(0.0, (1.0 - q0) - q2)
                drawn = q0 * x0 + q1 * x1 + q2 * x2
                y0, y1, y2 = misread_unordered(x0, x1, x2, 0.002)
                w = float(weight[n, s])
                for g, yg in enumerate((y0, y1, y2)):
                    tbl[ci, g] = top + math.log(max(w * (0.99 * yg + 0.01 * drawn) + (1.0 - w) * drawn, refit_miss.MISS_LOG_FLOOR))
            # v4.45.0 A24-09: founder-row permutation-invariant steepest ascent. Each sweep scores every active row
            # against the sweep's start state, then flips a non-interacting independent set in decreasing gain,
            # ties (within 1e-12) broken by the row's ascending carrier-pair ids (ids in scored-sample scan order).
            pair_ids: dict[tuple[int, int], int] = {}
            for n in idx:
                a, b = sorted((int(first[n, s]), int(second[n, s])))
                pair_ids.setdefault((a, b), len(pair_ids))
            row_pids = {r: sorted(pid for (a, b), pid in pair_ids.items() if r in (a, b)) for r in range(n_rows)}
            neighbours = {r: {a if b == r else b for (a, b) in pair_ids if r in (a, b)} for r in range(n_rows)}
            best = -math.inf
            for att in range(2 if balanced[s] else 1):
                al = (start[:, s] if att == 0 else alternate[:, s]).astype(np.int64).copy()
                for _ in range(8):
                    gains = {}
                    for row in range(n_rows):
                        if not row_pids[row]:
                            continue
                        delta = 0.0
                        for ci, n in enumerate(idx):
                            a, b = int(first[n, s]), int(second[n, s])
                            if a != row and b != row:
                                continue
                            old = al[a] + al[b]
                            new = old + (1 - 2 * al[row]) * ((a == row) + (b == row))
                            delta += tbl[ci, new] - tbl[ci, old]
                        if delta > 1e-12:
                            gains[row] = delta
                    if not gains:
                        break
                    touched: set[int] = set()
                    while True:
                        free = [r for r in gains if r not in touched]
                        if not free:
                            break
                        top_gain = max(gains[r] for r in free)
                        pick = min((r for r in free if gains[r] >= top_gain - 1e-12), key=lambda r: row_pids[r])
                        al[pick] = 1 - al[pick]
                        touched.add(pick)
                        touched |= neighbours[pick]
                tot = sum(tbl[ci, al[int(first[n, s])] + al[int(second[n, s])]] for ci, n in enumerate(idx))
                best = max(best, tot)
            # Pair-grouped ascent follows the identical trajectory; rtol=1e-9/atol=1e-10 covers ULP drift.
            assert_allclose(got_val, best, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("n_bins", [4, 72])
def test_b204_founder_yield_em_both_branches_and_chunked_halo(n_bins):
    """Per-bin DSU & pair-EM matches brute-force in both n_used<64 and n_used>=64 branches, plus ultra-low fallback."""
    rng = np.random.default_rng(20400 + n_bins)
    n_samples, K = 30, 6
    sites_per_bin = 4
    m = n_bins * sites_per_bin
    x0 = rng.integers(0, K, size=(n_samples, n_bins), dtype=np.int64)
    x1 = rng.integers(0, K, size=(n_samples, n_bins), dtype=np.int64)
    site_bin = np.repeat(np.arange(n_bins, dtype=np.int64), sites_per_bin)
    excluded = np.zeros(n_samples, dtype=np.bool_)
    excluded[0] = True
    mu = rng.uniform(4.0, 12.0, size=n_samples)
    W_C = rng.uniform(0.5, 3.0, size=m)
    # Trigger slow ultra-low-exposure fallback on site 1 (e = mu * wc <= 1e-12 for some samples).
    W_C[1] = 1e-13
    W_O = rng.poisson(10.0, size=(n_samples, m)).astype(np.float64)
    # Depress founder 0 depth strongly at bin 2.
    mask_f0 = (x0[:, 2] == 0) | (x1[:, 2] == 0)
    W_O[mask_f0, 8:12] *= 0.2

    got = refit_yl._founder_yield_em(
        refit_yl._frozen(W_O, np.float64),
        refit_yl._frozen(mu, np.float64),
        refit_yl._frozen(W_C, np.float64),
        refit_yl._frozen(x0, np.int64),
        refit_yl._frozen(x1, np.int64),
        refit_yl._frozen(site_bin, np.int64),
        refit_yl._frozen(excluded, np.bool_),
        K, 15, 1.0,
    )
    # Compare against exact per-site slow kernel on a sample of sites including bin 0, ultra-low site 1, and bin 2.
    rho_ref = np.ones((K, m), dtype=np.float64)
    f_ref = np.zeros(m, dtype=np.float64)
    df1_ref = np.zeros(m, dtype=np.int32)
    df2_ref = np.zeros(m, dtype=np.int32)
    phi_ref = np.ones(m, dtype=np.float64)
    exp_ref = np.zeros((K, m), dtype=np.float64)
    iso_ref = np.zeros((K, m), dtype=np.bool_)
    for s in (0, 1, 8, 9, m - 1):
        refit_yl._score_yield_site_slow(
            np.int64(s), np.int64(site_bin[s]), float(W_C[s]),
            refit_yl._frozen(W_O, np.float64), refit_yl._frozen(mu, np.float64),
            refit_yl._frozen(x0, np.int64), refit_yl._frozen(x1, np.int64),
            refit_yl._frozen(excluded, np.bool_), np.int64(K), np.int64(15), 1.0,
            rho_ref, f_ref, df1_ref, df2_ref, phi_ref, exp_ref, iso_ref,
        )
        # Discrete DSU outputs must match identically; continuous EM & F-stat match within rtol=1e-9/atol=1e-10.
        assert got[2][s] == df1_ref[s]
        assert got[3][s] == df2_ref[s]
        assert_array_equal(got[6][:, s], iso_ref[:, s])
        assert_allclose(got[0][:, s], rho_ref[:, s], rtol=1e-9, atol=1e-10)
        assert_allclose(got[1][s], f_ref[s], rtol=1e-9, atol=1e-10)
        assert_allclose(got[4][s], phi_ref[s], rtol=1e-9, atol=1e-10)
        assert_allclose(got[5][:, s], exp_ref[:, s], rtol=1e-9, atol=1e-10)


def test_b201_b204_contig_depth_and_yield_estimate_pair_array_matches_dense():
    """Streaming PairArray contig_depth_profile & halo-chunked estimate_component_yields match dense single-shot."""
    rng = np.random.default_rng(20499)
    n_samples, K, n_sites = 16, 4, 80
    _, cnt_view, _, dense_counts = _coded_evidence_from_dense(rng, n_samples, n_sites)
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 200
    bin_edges = np.array([positions[0], positions[n_sites // 2], positions[-1] + 1], dtype=np.int64)
    x0 = rng.integers(0, K, size=(n_samples, 2), dtype=np.int64)
    x1 = rng.integers(0, K, size=(n_samples, 2), dtype=np.int64)
    excluded = np.zeros(n_samples, dtype=np.bool_)
    excluded[0] = True
    sidx = np.arange(n_sites, dtype=np.int64)

    mu_d, dp_d, den_d = refit_yl.contig_depth_profile(dense_counts, excluded)
    mu_p, dp_p, den_p = refit_yl.contig_depth_profile(cnt_view, excluded)
    # Continuous depth statistics compare within rtol=1e-9/atol=1e-10 (above float64 ULP drift per AGENTS.md §2.6);
    # dp is an exact int64 site-depth total so exact equality holds by construction.
    assert_allclose(mu_p, mu_d, rtol=1e-9, atol=1e-10)
    assert_array_equal(dp_p, dp_d)
    assert_allclose(den_p, den_d, rtol=1e-9, atol=1e-10)

    est_d = refit_yl.estimate_component_yields(
        dense_counts, sidx, positions, x0, x1, bin_edges, excluded, K, mu_d, dp_d, den_d
    )
    est_p = refit_yl.estimate_component_yields(
        cnt_view, sidx, positions, x0, x1, bin_edges, excluded, K, mu_p, dp_p, den_p
    )
    assert_array_equal(est_p.active_sites, est_d.active_sites)
    assert_allclose(est_p.rho_loss, est_d.rho_loss, rtol=1e-9, atol=1e-10)
    assert_allclose(est_p.pval, est_d.pval, rtol=1e-9, atol=1e-10)
    assert_allclose(est_p.phi, est_d.phi, rtol=1e-9, atol=1e-10)
    assert_allclose(est_p.f_stat, est_d.f_stat, rtol=1e-9, atol=1e-10)


# --------------------------------------------------------------------------- Kernel overload & cache audit


def test_w3h_all_modified_kernels_declare_cache_and_unique_overloads():
    """Every @kernel in Wave 3H modified modules declares cache=True, unique overloads, and zero undeclared compiles."""
    install_signature_guard()
    mod_names = {
        mod.__name__
        for mod in (
            label_continuity,
            read_factor,
            read_operator,
            read_inputs,
            read_chain,
            fidelity,
            genotype_laws,
            emissions,
            refit_miss,
            refit_yl,
        )
    }
    checked = 0
    for decl in declarations():
        if decl.module not in mod_names:
            continue
        checked += 1
        assert decl.cache is True, f"{decl.module}.{decl.function} must declare cache=True"
        assert len(decl.overloads) >= 1, f"{decl.module}.{decl.function} must declare at least one overload"
        assert len(set(decl.overloads)) == len(decl.overloads), (
            f"{decl.module}.{decl.function} has duplicate overloads"
        )
        declared = set(decl.overloads)
        compiled = set(getattr(decl.dispatcher, "signatures", ()))
        assert compiled <= declared, (
            f"{decl.module}.{decl.function} compiled undeclared signatures: {compiled - declared}"
        )
    assert checked >= 20
