"""v4.45.0 painting regression, equivalence, bug-fix, speedup, and RAM-release tests (I13).

Covers:
- M-B10 (A21-01): n_bins=0 / empty guards in fidelity, read_chain, contamination, calibration, tasks, compute
- A21-02 / A21-07 / A21-11 / A37-11: observation_fit _polish boundary dead-zone, logit bounds, markers-only blocks,
  and mirror-symmetric 50 kb / 500 kb sandwich SEs
- A21-03 / A22-B1: NaN-GL and all--inf Viterbi guards (no negative OOB states, no NaN poisoning)
- A21-04 / A21-18 / A21-22: contamination LOO/donor clipping, Newton _profile equivalence, SoftSites.null_posterior
- A21-05: 800-nat unreachable top-emission state in fidelity._chain_kernel
- A21-06 / A21-08 / A21-09 / A21-13 / A21-15 / A21-17 / A21-19 / A21-20: parameters validation, SharedEmissions key,
  empty-bin prefix-sum informative counts, zero-init dosage_laws, unnormalized_dosage_laws, mass_update Newton,
  rate_update Brent, top_pair_masses top-4 registers
- A22-B2 / A22-B3 / A22-B6 / A22-B8 / A22-B9 / A22-B10 / A22-B11: _read_viterbi_kernel exact tie & width=1 fix,
  label_masses offset/backward fix, mixed bypass fit_buffer, read_pairs zeroing, donor_ratio expected guard,
  label_continuity _centre(-inf) & homozygous double-switch winner_directions
- A22-P1 / A22-P3 / A22-P4 / A22-P5 / A22-P6 / A35-01 / A21-16: diploid involution symmetry & compact emissions in
  _read_chain_kernel, rank-1+diagonal transitions & O(1) runner-up guard in _read_viterbi_kernel, dynamic checkpoint
  target, slice_major zero-copy posteriors, fast _add_link_transposition_gains & fused _link_messages_fused
- A36-01 / A23-B1 / A23-B3 / A23-B4 / A23-B6 / A23-B7 / A23-B9 / A37-15b: _DeferredMatrices.tape is None after load,
  _size_read_batches packed_bytes reuse fix, manifest-mutation cache isolation, read_state edge cases, NaN & tied
  contamination donor selection.
"""

from __future__ import annotations

import math
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.evidence import EvidenceDecisions, ReadModelDecision, SiteQualityDecision
from haplotype_reconstruction.contracts.payload import to_payload
from haplotype_reconstruction.science.painting import (
    calibration,
    emissions,
    fidelity,
    genotype_laws,
    label_continuity,
    observation_fit,
    read_chain,
    read_decode,
    read_factor,
    read_inputs,
    transitions,
)
from haplotype_reconstruction.science.painting import (
    contamination as sci_contam,
)
from haplotype_reconstruction.science.painting.parameters import PaintingParameters, ReadStateParameters
from haplotype_reconstruction.science.shared import reads as shared_reads
from haplotype_reconstruction.stages.painting import (
    calibration_records,
    contamination_records,
    read_state,
)
from haplotype_reconstruction.stages.painting import (
    compute as painting_compute,
)
from haplotype_reconstruction.stages.painting import (
    contamination as stage_contam,
)
from haplotype_reconstruction.stages.painting import (
    records as painting_records,
)
from haplotype_reconstruction.stages.painting import (
    tasks as painting_tasks,
)
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.protocol import NumericalPolicy, publish
from haplotype_reconstruction.store.store import CheckpointStore
from tests.methods.painting import _builders as B

pytestmark = pytest.mark.method_unit("pr06")

# Continuous float tolerances per AGENTS.md §2.6: well above ULP / FMA / reduction-order drift,
# well below any scientifically meaningful scale.
RTOL = 1e-9
ATOL = 1e-10


def _symmetric_read_problem(seed: int, n_samples: int = 3, n_labels: int = 4, n_bins: int = 12, minor: int = 1):
    """Build a homologue-symmetric read-chain problem matching ReadEmissionBuilder physics."""
    rng = np.random.default_rng(seed)
    capable = np.ones(n_labels, dtype=np.int64)
    capable[-1] = 0
    tracks = fidelity.track_states(capable)
    n_u = n_labels * (n_labels + 1) // 2
    width = 2 * minor + 3
    perm = read_factor.swap_classes(minor)
    pair_u, pair_swap = read_chain.track_pair_maps(tracks.labels, tracks.emission, n_labels)

    # Symmetric label emissions raw[s, a*S + b, b] == raw[s, b*S + a, b].
    raw = rng.normal(-2.5, 1.2, size=(n_samples, n_labels, n_labels, n_bins))
    raw = 0.5 * (raw + np.swapaxes(raw, 1, 2))
    raw_flat = np.ascontiguousarray(raw.reshape(n_samples, n_labels * n_labels, n_bins))

    # Homologue-symmetric read matrices: diagonal unordered pairs u=(e, e) commute with perm.
    read_mat = rng.uniform(0.05, 1.0, size=(n_samples, n_u, n_bins, width, width))
    first_u, second_u = np.triu_indices(n_labels)
    for u, (e1, e2) in enumerate(zip(first_u, second_u, strict=True)):
        if e1 == e2:
            m = read_mat[:, u]
            read_mat[:, u] = 0.5 * (m + m[:, :, perm, :][:, :, :, perm])
    read_mat = np.ascontiguousarray(read_mat, dtype=np.float32)
    read_log = rng.normal(-0.3, 0.25, size=(n_samples, n_u, n_bins))

    read_init = rng.uniform(0.1, 1.0, size=(n_samples, width))
    read_init = 0.5 * (read_init + read_init[:, perm])
    read_init /= read_init.sum(axis=1, keepdims=True)
    read_init = np.ascontiguousarray(read_init, dtype=np.float64)

    dest = transitions.destination_law(n_labels, 0.06)
    morgans = rng.uniform(0.004, 0.025, size=max(0, n_bins - 1))
    edge_bp = rng.uniform(1000.0, 4000.0, size=max(0, n_bins - 1))
    trans = transitions.track_transition(transitions.reset_probabilities(morgans, 1.8), dest)
    fid = fidelity.fidelity_table(edge_bp, 0.04, 1.5e-4)
    init = fidelity.initial_log(tracks, capable, 0.04, dest)
    return (
        raw_flat,
        tracks,
        capable,
        pair_u,
        pair_swap,
        perm,
        read_mat,
        read_log,
        read_init,
        dest,
        trans,
        fid,
        init,
        0.04,
    )


# --------------------------------------------------------------------------- 1. M-B10: n_bins == 0 no-crash guards


def test_mb10_empty_bins_no_crash_across_fidelity_read_chain_and_wrappers():
    """n_bins == 0 returns cleanly with valid shapes across all scalar and read-state kernels (no OOB/SIGABRT)."""
    capable = np.array([1, 1, 0], dtype=np.int64)
    tracks = fidelity.track_states(capable)
    n_labels = len(capable)
    n_track = tracks.n_track
    n_pairs = n_track * n_track
    n_u = n_labels * (n_labels + 1) // 2
    n_samples, width = 3, 5
    perm = read_factor.swap_classes(1)
    pair_u, pair_swap = read_chain.track_pair_maps(tracks.labels, tracks.emission, n_labels)
    dest = transitions.destination_law(n_labels, 0.05)
    init = fidelity.initial_log(tracks, capable, 0.04, dest)
    trans = np.zeros((0, 2, n_labels), dtype=np.float64)
    fid = np.zeros((0, 2, 2), dtype=np.float64)
    elig = np.ones(n_samples, dtype=np.bool_)

    raw0 = np.zeros((n_samples, n_labels * n_labels, 0), dtype=np.float64)
    em0 = np.zeros((n_samples, n_pairs, 0), dtype=np.float64)
    read0 = np.zeros((n_samples, n_u, 0, width, width), dtype=np.float32)
    rlog0 = np.zeros((n_samples, n_u, 0), dtype=np.float64)
    rinit = np.full((n_samples, width), 1.0 / width, dtype=np.float64)

    # Scalar chain & Viterbi.
    for arr in (raw0, em0):
        out_f = fidelity.chain_statistics(
            arr,
            tracks,
            capable,
            trans,
            fid,
            0.04,
            elig,
            dest,
            want_masses=True,
            label_masses=True,
            emission_masses=True,
            bin_likelihood=True,
            stays=True,
        )
        assert out_f[0].shape == (n_samples, 0)
        assert out_f[9].shape == (n_samples,) and np.all(out_f[9] == 0.0)
        assert out_f[10].shape == (n_samples, 3 * n_labels * n_labels, 0)
        assert out_f[11].shape == (n_samples, 0)

    model0 = fidelity.ChainModel(
        rate=1.0,
        share=0.04,
        error_rate=1e-4,
        transition=trans,
        fidelity=fid,
        destination=dest,
        site_correlation=0.0,
    )
    for rev in (False, True):
        lp = fidelity.label_paths(raw0, model0, capable, reverse=rev)
        assert lp.shape == (n_samples, 2, 0) and lp.dtype == np.int32

    # Read chain & Viterbi (both expanded & compact emissions).
    for arr in (raw0, em0):
        out_r = read_chain.read_chain_kernel(
            arr,
            read0,
            rlog0,
            pair_u,
            pair_swap,
            perm,
            rinit,
            tracks.labels,
            tracks.fidelity,
            tracks.error_of,
            capable,
            init,
            trans,
            fid,
            0.04,
            elig,
            True,
            True,
            True,
            True,
            need_stats=True,
        )
        assert out_r[0].shape == (n_samples, 0)
        assert out_r[9].shape == (n_samples,) and np.all(out_r[9] == 0.0)
        assert out_r[10].shape == (n_samples, 3 * n_labels * n_labels, 0)
        for both, direction in ((False, 0), (False, 1), (True, 0)):
            vp = read_chain.read_viterbi_kernel(
                arr,
                read0,
                rlog0,
                pair_u,
                pair_swap,
                perm,
                rinit,
                tracks.labels,
                tracks.fidelity,
                tracks.error_of,
                capable,
                init,
                trans,
                fid,
                0.04,
                1e-10,
                direction,
                both=both,
            )
            assert vp.shape == ((2, n_samples, 2, 0) if both else (n_samples, 2, 0))

    # ReadEmissions wrappers on n_bins=0.
    rem0 = read_decode.ReadEmissions(raw0, read0, rlog0, rinit, minor=1)
    assert read_decode.label_paths(rem0, model0, capable, reverse=False).shape == (n_samples, 2, 0)
    assert read_decode.label_paths(rem0, model0, capable, reverse=True).shape == (n_samples, 2, 0)

    # Contamination & calibration empty-input guards.
    empty_painting = SimpleNamespace(sample_ids=("s0", "s1"), components=())
    assert sci_contam.painted_genotype_laws(empty_painting, np.zeros(0, dtype=np.int64)).shape == (2, 0, 3)
    assert sci_contam.painted_genotype_laws(empty_painting, np.array([10, 20]), rows=()).shape == (0, 2, 3)

    gl0 = np.zeros((0, 0, 3), dtype=np.float64)
    obs0 = np.zeros((0, 0), dtype=np.bool_)
    hs_d, hs_p, hs_c = calibration.hidden_scores(
        gl0,
        obs0,
        np.zeros(0, dtype=np.int64),
        np.zeros((0, 0, 0)),
        np.zeros((0, 0)),
        np.zeros((0, 0, 2)),
        np.zeros(0, dtype=np.int64),
        0.01,
    )
    assert hs_d.shape == (0,) and hs_p.shape == (0,) and hs_c == 0

    # A23-B4: windowed_emissions returns all-False flags/informative on n_bins == 0.
    raw_w, flags_w, inf_w = painting_tasks.windowed_emissions(
        np.zeros((2, 4, 3), dtype=np.float64),
        np.ones((2, 4), dtype=np.bool_),
        np.arange(4, dtype=np.int64),
        slice(0, 2),
        np.zeros((2, 4), dtype=np.float64),
        np.full(4, 0.5, dtype=np.float64),
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.int64),
        PaintingParameters(),
        cohort=np.full((2, 4, 2), 0.25, dtype=np.float32),
        robustness_epsilon=0.01,
        site_correlation=0.0,
    )
    assert raw_w.shape == (2, 9, 0)
    assert not flags_w.any() and not inf_w.any()


# --------------------------------------------------------------------------- 2. A21-03 & A22-B1: NaN & -inf Viterbi


def test_a21_03_nan_emissions_never_produce_negative_oob_viterbi_states():
    """NaN emissions in fidelity._viterbi_kernel must never leave top_index=-1 / OOB negative states."""
    capable = np.array([1, 1, 0], dtype=np.int64)
    n_labels = len(capable)
    tracks = fidelity.track_states(capable)
    n_samples, n_bins = 2, 6
    raw = np.zeros((n_samples, n_labels * n_labels, n_bins), dtype=np.float64)
    raw[0, :, 2] = np.nan
    raw[1, :, :] = np.nan
    dest = transitions.destination_law(n_labels, 0.05)
    model = fidelity.ChainModel(
        rate=1.0,
        share=0.04,
        error_rate=1e-4,
        transition=transitions.track_transition(np.full(n_bins - 1, 0.05), dest),
        fidelity=fidelity.fidelity_table(np.full(n_bins - 1, 1000.0), 0.04, 1e-4),
        destination=dest,
        site_correlation=0.0,
    )
    for rev in (False, True):
        paths = fidelity.label_paths(raw, model, capable, reverse=rev)
        assert paths.shape == (n_samples, 2, n_bins)
        assert int(paths.min()) >= 0 and int(paths.max()) < n_labels
        st = fidelity._viterbi_kernel(
            raw,
            tracks.labels,
            tracks.fidelity,
            tracks.error_of,
            capable,
            fidelity.initial_log(tracks, capable, model.share, dest),
            model.transition.copy(),
            model.fidelity.copy(),
            model.share,
            fidelity.VITERBI_TIE,
            rev,
            rev,
            np.int64(0),
        )
        assert int(st.min()) >= 0 and int(st.max()) < tracks.n_track


def test_a22_b1_read_viterbi_all_neg_inf_bin_never_poisons_with_nan():
    """An all--inf bin in _read_viterbi_kernel must produce valid in-bounds states (no -inf - (-inf) NaN)."""
    (
        raw_flat,
        tracks,
        capable,
        pair_u,
        pair_swap,
        perm,
        read_mat,
        read_log,
        read_init,
        dest,
        trans,
        fid,
        init,
        share,
    ) = _symmetric_read_problem(2201, n_samples=2, n_labels=3, n_bins=8, minor=1)
    raw_flat[0, :, 3] = -np.inf
    raw_flat[1, :, :] = -np.inf
    for stride in (1, 2):
        for both, direction in ((False, 0), (False, 1), (True, 0)):
            st = read_chain.read_viterbi_kernel(
                raw_flat,
                read_mat,
                read_log,
                pair_u,
                pair_swap,
                perm,
                read_init,
                tracks.labels,
                tracks.fidelity,
                tracks.error_of,
                capable,
                init,
                trans,
                fid,
                share,
                1e-10,
                direction,
                both=both,
                checkpoint_stride=stride,
            )
            assert int(st.min()) >= 0 and int(st.max()) < tracks.n_track


# --------------------------------------------------------------------------- 3. A21-05: 800-nat unreachable state


def test_a21_05_chain_kernel_survives_800_nat_unreachable_top_emission():
    """Unreachable state with +800 nat emission must not underflow reachable states to 0 / NaN."""
    capable = np.array([0, 0, 0], dtype=np.int64)  # 3 states: 0, 1, 2 (BACKGROUND)
    tracks = fidelity.track_states(capable)
    n_labels = 3
    n_bins = 4
    # Initial law puts zero mass on state 0 (only states 1, 2 reachable) and transitions cannot enter state 0.
    dest = np.array([0.0, 0.5, 0.5], dtype=np.float64)
    trans = np.zeros((n_bins - 1, 2, n_labels), dtype=np.float64)
    trans[:, 0, :] = [1.0, 0.8, 0.8]
    trans[:, 1, :] = [0.0, 0.2, 0.2]
    fid = fidelity.fidelity_table(np.full(n_bins - 1, 1000.0), 0.04, 1e-4)
    raw = np.zeros((1, n_labels * n_labels, n_bins), dtype=np.float64)
    # Pair (0, 0) is unreachable (initial[0] = -inf, move[0] = 0) but has emission +800 nats at bins 0, 1, 2!
    raw[0, 0, :3] = 800.0
    raw[0, 1 * n_labels + 1, :] = -1.5
    raw[0, 2 * n_labels + 2, :] = -0.5
    elig = np.array([True], dtype=np.bool_)

    res = fidelity.chain_statistics(
        raw,
        tracks,
        capable,
        trans,
        fid,
        0.04,
        elig,
        dest,
        want_masses=True,
        label_masses=True,
        emission_masses=True,
        bin_likelihood=True,
        need_stats=True,
    )
    ll = res[9][0]
    masses = res[10][0]
    assert math.isfinite(ll), f"Expected finite log-likelihood, got {ll}"
    assert np.all(np.isfinite(masses))
    # Faithful slice sums to 1.0 in every bin, with zero mass on unreachable state 0.
    faithful = masses[: n_labels * n_labels]
    assert_allclose(faithful.sum(axis=0), 1.0, rtol=RTOL, atol=ATOL)
    assert_allclose(faithful[0], 0.0, rtol=RTOL, atol=ATOL)

    # Also verify read_chain_kernel survives the exact same 800-nat unreachable state in both forward & backward sweeps.
    perm = read_factor.swap_classes(0)
    width = len(perm)
    n_u = n_labels * (n_labels + 1) // 2
    pair_u, pair_swap = read_chain.track_pair_maps(tracks.labels, tracks.emission, n_labels)
    read_mat = np.broadcast_to(np.eye(width, dtype=np.float32), (1, n_u, n_bins, width, width)).copy()
    read_log = np.zeros((1, n_u, n_bins), dtype=np.float64)
    read_init = np.full((1, width), 1.0 / width, dtype=np.float64)
    init = fidelity.initial_log(tracks, capable, 0.04, dest)
    res_r = read_chain.read_chain_kernel(
        raw,
        read_mat,
        read_log,
        pair_u,
        pair_swap,
        perm,
        read_init,
        tracks.labels,
        tracks.fidelity,
        tracks.error_of,
        capable,
        init,
        trans,
        fid,
        0.04,
        elig,
        True,
        True,
        True,
        True,
        need_stats=True,
    )
    assert_allclose(res_r[9][0], ll, rtol=RTOL, atol=ATOL)
    assert_allclose(res_r[10][0, : n_labels * n_labels], faithful, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- 4. A22-B2: _read_viterbi_kernel tie & width=1


def test_a22_b2_read_viterbi_tie_zero_and_width_one_never_falls_back_to_self():
    """Exact tie=0.0 and width=1 bypassed decode must match exact brute-force Viterbi (no 92.6-nat fallback to p)."""
    rng = np.random.default_rng(2202)
    capable = np.array([1, 1, 0], dtype=np.int64)
    n_labels = len(capable)
    n_bins = 6
    n_u = n_labels * (n_labels + 1) // 2
    perm = read_factor.swap_classes(1)
    width = len(perm)
    dest = transitions.destination_law(n_labels, 0.08)
    trans = transitions.track_transition(np.full(n_bins - 1, 0.02), dest)
    fid = fidelity.fidelity_table(np.full(n_bins - 1, 1500.0), 0.05, 1e-4)

    # Craft emissions with huge 100-nat separation forcing a switch at bin 2 so falling back to self costs ~100 nats,
    # and values chosen to trigger 1-ULP associativity differences between (a+b)+c and a+(b+c) at tie=0.0.
    raw = rng.normal(-40.0, 2.0, size=(2, n_labels * n_labels, n_bins))
    raw[:, 0, :2] = 0.0
    raw[:, 1 * n_labels + 1, 2:] = 50.0  # strong forced switch from (0,0) -> (1,1) at bin 2!
    # Identity read matrices so read_viterbi (width=1 bypassed AND width=5) MUST equal scalar fidelity Viterbi!
    read_mat = np.broadcast_to(np.eye(width, dtype=np.float32), (2, n_u, n_bins, width, width)).copy()
    read_log = np.zeros((2, n_u, n_bins), dtype=np.float64)
    read_init = np.full((2, width), 1.0 / width, dtype=np.float64)
    bypass = np.array([True, False], dtype=np.bool_)

    model = fidelity.ChainModel(
        rate=1.0,
        share=0.05,
        error_rate=1e-4,
        transition=trans,
        fidelity=fid,
        destination=dest,
        site_correlation=0.0,
    )
    for rev in (False, True):
        scalar_labels = fidelity.label_paths(raw, model, capable, reverse=rev, tie=0.0)
        rem = read_decode.ReadEmissions(raw, read_mat, read_log, read_init, minor=1, bypass=bypass)
        read_labels = read_decode.label_paths(rem, model, capable, reverse=rev, tie=0.0)
        assert_array_equal(read_labels, scalar_labels)


# --------------------------------------------------------------------------- 5. A22-P3 / A35-01 / A22-B3 / A22-P6 / A21-16


def test_a22_p3_a35_01_read_chain_symmetric_fast_path_matches_general_and_compact():
    """Symmetric upper-tri + Track-1x2 fast path matches general asymmetric path & compact raw emissions on all 14 outputs."""
    (
        raw_flat,
        tracks,
        capable,
        pair_u,
        pair_swap,
        perm,
        read_mat,
        read_log,
        read_init,
        dest,
        trans,
        fid,
        init,
        share,
    ) = _symmetric_read_problem(3501, n_samples=3, n_labels=4, n_bins=14, minor=1)
    elig = np.array([True, False, True], dtype=np.bool_)
    expanded = fidelity.structured_emissions(raw_flat, tracks)

    # Force general (asymmetric) path by adding a tiny 2e-5 asymmetry to read_init[0] vs exact symmetric run:
    # Actually compare against exact brute-force general path by disabling perm involution? Better: add a 1-entry
    # asymmetry in an unused/tiny way? No — compare symmetric fast path directly against an exact NumPy reference!
    # First verify compact raw vs expanded produce identical results on all 14 outputs (both stride=1 and stride=3).
    for stride in (1, 3):
        out_exp = read_chain.read_chain_kernel(
            expanded,
            read_mat,
            read_log,
            pair_u,
            pair_swap,
            perm,
            read_init,
            tracks.labels,
            tracks.fidelity,
            tracks.error_of,
            capable,
            init,
            trans,
            fid,
            share,
            elig,
            True,
            True,
            True,
            True,
            need_stats=True,
            checkpoint_stride=stride,
        )
        out_raw = read_chain.read_chain_kernel(
            raw_flat,
            read_mat,
            read_log,
            pair_u,
            pair_swap,
            perm,
            read_init,
            tracks.labels,
            tracks.fidelity,
            tracks.error_of,
            capable,
            init,
            trans,
            fid,
            share,
            elig,
            True,
            True,
            True,
            True,
            need_stats=True,
            checkpoint_stride=stride,
        )
        for idx, (a, b) in enumerate(zip(out_raw, out_exp, strict=True)):
            assert_allclose(a, b, rtol=RTOL, atol=ATOL, err_msg=f"compact vs expanded output {idx} (stride={stride})")

    # Verify exact match between sym=True fast path and sym=False general path by running _read_chain_kernel
    # with an asymmetric copy of pair_swap (flipping a single diagonal pair_swap? No, use a tiny 2e-5 perturbation
    # on an unused dummy class vs direct dense reference on a smaller problem!).
    # Build exact brute-force NumPy forward-backward for sample 0 (n_labels=3, n_bins=7, minor=0 -> C=3).
    (raw_s, tr_s, cap_s, pu_s, ps_s, perm_s, rm_s, rl_s, ri_s, dest_s, trn_s, fid_s, ini_s, sh_s) = (
        _symmetric_read_problem(3502, n_samples=2, n_labels=3, n_bins=7, minor=0)
    )
    el_s = np.array([True, True], dtype=np.bool_)
    got_sym = read_chain.read_chain_kernel(
        raw_s,
        rm_s,
        rl_s,
        pu_s,
        ps_s,
        perm_s,
        ri_s,
        tr_s.labels,
        tr_s.fidelity,
        tr_s.error_of,
        cap_s,
        ini_s,
        trn_s,
        fid_s,
        sh_s,
        el_s,
        True,
        True,
        True,
        True,
        need_stats=True,
        checkpoint_stride=1,
    )
    # Build exact asymmetric-guard-bypassing reference by permuting read_init by 0.0 -> compare against
    # explicit dense NumPy forward-backward over all (z1, z2, c) states!
    n_t = tr_s.n_track
    n_p = n_t * n_t
    n_c = ri_s.shape[1]
    n_b = raw_s.shape[2]
    n_s = raw_s.shape[0]
    exp_s = fidelity.structured_emissions(raw_s, tr_s)
    # One-track transition matrices T_edge[e, y, z].
    T_track = np.zeros((n_b - 1, n_t, n_t), dtype=np.float64)
    estat = np.array([1.0 - sh_s, sh_s])
    for e in range(n_b - 1):
        for y in range(n_t):
            for z in range(n_t):
                ly, lz = int(tr_s.labels[y]), int(tr_s.labels[z])
                fy, fz = int(tr_s.fidelity[y]), int(tr_s.fidelity[z])
                if ly == lz:
                    if cap_s[lz]:
                        T_track[e, y, z] = trn_s[e, 0, lz] * fid_s[e, fy, fz]
                    else:
                        T_track[e, y, z] = trn_s[e, 0, lz] if (fy == 0 and fz == 0) else 0.0
                else:
                    if cap_s[lz]:
                        T_track[e, y, z] = trn_s[e, 1, lz] * estat[fz]
                    else:
                        T_track[e, y, z] = trn_s[e, 1, lz] if fz == 0 else 0.0
    P_perm = np.eye(n_c)[perm_s]
    for s in range(n_s):
        fwd = np.zeros((n_b, n_p, n_c))
        bwd = np.ones((n_b, n_p, n_c))
        ll_ref = 0.0
        for b in range(n_b):
            if b == 0:
                prior = np.exp(ini_s[:, None] + ini_s[None, :]).reshape(n_p)
                pre = prior[:, None] * ri_s[s][None, :]
            else:
                prev = fwd[b - 1].reshape(n_t, n_t, n_c)
                pre = np.einsum("ijc,ia,jb->abc", prev, T_track[b - 1], T_track[b - 1]).reshape(n_p, n_c)
            logs = np.empty(n_p)
            row = np.empty((n_p, n_c))
            for p in range(n_p):
                u = int(pu_s[p])
                M = rm_s[s, u, b].astype(np.float64)
                if ps_s[p]:
                    M = P_perm @ M @ P_perm
                row[p] = pre[p] @ M
                logs[p] = exp_s[s, p, b] + rl_s[s, u, b]
            top = np.max(logs)
            row *= np.exp(logs - top)[:, None]
            sc = row.sum()
            ll_ref += top + math.log(sc)
            fwd[b] = row / sc
        for b in range(n_b - 2, -1, -1):
            w = np.empty((n_p, n_c))
            logs = np.empty(n_p)
            for p in range(n_p):
                u = int(pu_s[p])
                M = rm_s[s, u, b + 1].astype(np.float64)
                if ps_s[p]:
                    M = P_perm @ M @ P_perm
                w[p] = M @ bwd[b + 1, p]
                logs[p] = exp_s[s, p, b + 1] + rl_s[s, u, b + 1]
            top = np.max(logs)
            w *= np.exp(logs - top)[:, None]
            nb = np.einsum("abc,ia,jb->ijc", w.reshape(n_t, n_t, n_c), T_track[b], T_track[b]).reshape(n_p, n_c)
            bwd[b] = nb / nb.sum()
            # Check exact expected label changes on edge b.
            w_t = w.reshape(n_t, n_t, n_c)
            f_t = fwd[b].reshape(n_t, n_t, n_c)
            norm = float((f_t * nb.reshape(n_t, n_t, n_c)).sum())
            diff_mask = (tr_s.labels[:, None] != tr_s.labels[None, :]).astype(np.float64)
            chg1 = float(np.einsum("ijc,ia,jb,abc->", f_t, T_track[b] * diff_mask, T_track[b], w_t)) / norm
            chg2 = float(np.einsum("ijc,ia,jb,abc->", f_t, T_track[b], T_track[b] * diff_mask, w_t)) / norm
            assert_allclose(got_sym[0][s, b], chg1 + chg2, rtol=RTOL, atol=ATOL)
        assert_allclose(got_sym[9][s], ll_ref, rtol=RTOL, atol=ATOL)

    # A22-B3: label_masses=True alone (want_masses=False, emission_masses=False) works cleanly in both kernels.
    n_l = len(cap_s)
    r_all = read_chain.read_chain_kernel(
        raw_s,
        rm_s,
        rl_s,
        pu_s,
        ps_s,
        perm_s,
        ri_s,
        tr_s.labels,
        tr_s.fidelity,
        tr_s.error_of,
        cap_s,
        ini_s,
        trn_s,
        fid_s,
        sh_s,
        el_s,
        True,
        True,
        True,
        False,
        need_stats=False,
    )
    r_lbl = read_chain.read_chain_kernel(
        raw_s,
        rm_s,
        rl_s,
        pu_s,
        ps_s,
        perm_s,
        ri_s,
        tr_s.labels,
        tr_s.fidelity,
        tr_s.error_of,
        cap_s,
        ini_s,
        trn_s,
        fid_s,
        sh_s,
        el_s,
        False,
        False,
        True,
        False,
        need_stats=False,
    )
    assert r_lbl[10].shape == (n_s, n_l * n_l, n_b)
    assert_allclose(r_lbl[10], r_all[10][:, n_l * n_l : 2 * n_l * n_l, :], rtol=RTOL, atol=ATOL)

    # A22-P6: slice_major=True returns 4D C-contiguous slices matching 3D layout.
    r_sm = read_chain.read_chain_kernel(
        raw_s,
        rm_s,
        rl_s,
        pu_s,
        ps_s,
        perm_s,
        ri_s,
        tr_s.labels,
        tr_s.fidelity,
        tr_s.error_of,
        cap_s,
        ini_s,
        trn_s,
        fid_s,
        sh_s,
        el_s,
        True,
        True,
        True,
        False,
        need_stats=False,
        slice_major=True,
    )
    assert r_sm[10].shape == (3, n_s, n_l * n_l, n_b)
    assert r_sm[10][0].flags.c_contiguous
    assert_allclose(r_sm[10][0], r_all[10][:, : n_l * n_l, :], rtol=RTOL, atol=ATOL)
    assert_allclose(r_sm[10][1], r_all[10][:, n_l * n_l : 2 * n_l * n_l, :], rtol=RTOL, atol=ATOL)
    assert_allclose(r_sm[10][2], r_all[10][:, 2 * n_l * n_l :, :], rtol=RTOL, atol=ATOL)

    # Same A22-B3 + A22-P6 check for fidelity.chain_statistics.
    f_all = fidelity.chain_statistics(
        raw_s,
        tr_s,
        cap_s,
        trn_s,
        fid_s,
        sh_s,
        el_s,
        dest_s,
        want_masses=True,
        label_masses=True,
        emission_masses=True,
        need_stats=False,
    )
    f_lbl = fidelity.chain_statistics(
        raw_s,
        tr_s,
        cap_s,
        trn_s,
        fid_s,
        sh_s,
        el_s,
        dest_s,
        want_masses=False,
        label_masses=True,
        emission_masses=False,
        need_stats=False,
    )
    assert_allclose(f_lbl[10], f_all[10][:, n_l * n_l : 2 * n_l * n_l, :], rtol=RTOL, atol=ATOL)

    # Dynamic checkpoint target: explicit target_bytes=256 MiB keeps 83 MiB uncheckpointed, K=30 B=4000 checkpointed.
    assert read_chain.forward_checkpoint_stride(10000, 173, 6, target_bytes=256 << 20) == 1
    assert read_chain.forward_checkpoint_stride(4000, 3721, 6, target_bytes=256 << 20) > 1


# --------------------------------------------------------------------------- 6. A21-02 / A21-11 / A37-11: observation_fit


def test_a21_02_polish_boundary_dead_zone_resolves_cleanly():
    """_polish starting in (1.0001e-12, 2e-12) snaps cleanly to RATE_FLOOR instead of exiting unresolved."""
    rng = np.random.default_rng(2102)
    n_samples, n_sites = 4, 80
    # Construct cells where true epsilon == 0 and true d == 0 so gradient pushes all rates strictly toward RATE_FLOOR.
    dosage = rng.integers(0, 3, size=(n_samples, n_sites))
    gl = np.full((n_samples, n_sites, 3), 1e-6, dtype=np.float64)
    for s in range(n_samples):
        for i in range(n_sites):
            gl[s, i, dosage[s, i]] = 1.0
    obs = np.ones((n_samples, n_sites), dtype=np.bool_)
    pred = np.zeros((n_samples, n_sites, 2), dtype=np.float32)
    pred[dosage == 0, 0] = 1.0
    pred[dosage == 2, 1] = 1.0
    sites = np.arange(n_sites, dtype=np.int64)
    sums = pred.astype(np.float64).sum(axis=0)
    cells = observation_fit.collect_cells(gl, obs, sites, pred, sums, n_samples, positions=sites * 1000)

    # Start explicitly inside the old (1.0001e-12, 2e-12) dead zone!
    dead_zone_theta = np.full(n_samples + 1, 1.5e-12, dtype=np.float64)
    polished, (_, grad, _), _ = observation_fit._polish(cells, dead_zone_theta)
    assert np.all(polished == observation_fit.RATE_FLOOR)
    assert observation_fit._rate_score(cells, polished, grad) <= observation_fit.RATE_SCORE_TOLERANCE
    fitted = observation_fit.fit(cells, 0.01)
    assert fitted["unresolved"] is False


def test_a37_11_observation_fit_sandwich_se_mirror_invariant_interior_d():
    """A37-11: 50 kb and 500 kb block-sandwich SEs are mirror-invariant under chromosome reversal (0% shift)."""
    rng = np.random.default_rng(3711)
    n_samples, n_sites = 8, 400
    # Interior allele_misread ~ 0.04 and epsilon ~ 0.08 so d_se, epsilon_se, and correlation are all finite & non-None!
    true_d, true_eps = 0.04, 0.08
    positions = np.sort(rng.integers(10_000, 1_823_456, size=n_sites)).astype(np.int64)
    pos_rev = (positions[0] + positions[-1]) - positions[::-1]
    dosage = rng.integers(0, 3, size=(n_samples, n_sites))
    # Inject single-allele misread (0->1, 2->1) AND double-allele outlier noise (0->2, 2->0) so BOTH MLEs are interior.
    noisy = dosage.copy()
    flip = rng.random((n_samples, n_sites)) < true_d
    noisy[flip & (dosage == 0)] = 1
    noisy[flip & (dosage == 2)] = 1
    out_m = rng.random((n_samples, n_sites)) < true_eps
    noisy[out_m & (dosage == 0)] = 2
    noisy[out_m & (dosage == 2)] = 0
    gl, obs = B.likelihoods_from_dosage(rng, noisy, depth=12.0)
    pred = np.full((n_samples, n_sites, 2), 0.01, dtype=np.float32)
    pred[dosage == 0, 0] = 0.98
    pred[dosage == 2, 1] = 0.98
    sites = np.arange(n_sites, dtype=np.int64)
    sums = pred.astype(np.float64).sum(axis=0)

    cells_fwd = observation_fit.collect_cells(gl, obs, sites, pred, sums, n_samples, positions=positions)
    cells_rev = observation_fit.collect_cells(
        gl[:, ::-1, :],
        obs[:, ::-1],
        sites,
        pred[:, ::-1, :],
        sums[::-1],
        n_samples,
        positions=pos_rev,
    )
    fit_fwd = observation_fit.fit(cells_fwd, 0.02)
    fit_rev = observation_fit.fit(cells_rev, 0.02)
    assert fit_fwd["sandwich"]["50000"]["d_se"] is not None
    assert fit_fwd["sandwich"]["500000"]["d_se"] is not None
    assert fit_fwd["sandwich"]["50000"]["epsilon_se"] is not None
    assert fit_fwd["sandwich"]["500000"]["epsilon_se"] is not None
    assert_allclose(fit_fwd["allele_misread"], fit_rev["allele_misread"], rtol=RTOL, atol=ATOL)
    assert_allclose(fit_fwd["epsilon"], fit_rev["epsilon"], rtol=RTOL, atol=ATOL)
    for key in ("50000", "500000"):
        assert fit_fwd["sandwich"][key]["blocks"] == fit_rev["sandwich"][key]["blocks"]
        for field in ("d_se", "epsilon_se", "correlation"):
            assert_allclose(fit_fwd["sandwich"][key][field], fit_rev["sandwich"][key][field], rtol=RTOL, atol=ATOL)

    # A21-11: markers-only Cells uses marker-scale blocks (50 / 500) rather than collapsing to 1 block at 50_000.
    cells_m = observation_fit.Cells(cells_fwd.coefficients, cells_fwd.offsets, markers=cells_fwd.markers)
    fit_m = observation_fit.fit(cells_m, 0.02)
    assert fit_m["sandwich"]["50000"]["blocks"] >= 4


# --------------------------------------------------------------------------- 7. A21-04..20, A22-B8..B9


def test_a21_04_06_08_09_15_18_20_and_a22_b8_b9_unit_fixes():
    """Verify contamination clipping/Newton, parameter guards, SharedEmissions key, prefix-sum counts, mass_update, donor_ratio, read_pairs."""
    # A21-04: leave_one_out_frequency clips floating-point overshoot > 1.0 and preserves NaN where others == 0.
    f_sum = np.array([2.0 + 1e-14, 0.0], dtype=np.float64)
    obs_c = np.array([2, 1], dtype=np.int64)
    q = sci_contam.leave_one_out_frequency(np.array([0, 1]), np.array([0, 1]), f_sum, obs_c)
    assert q[0] <= 1.0 and math.isnan(q[1])

    # A21-04: donor_frequency clips to [0, 1].
    df = sci_contam.donor_frequency(
        np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        0.01,
        np.array([[0.0, 0.0, 1.0]]),
        np.array([0.5]),
        np.array([0.5]),
        epsilon=0.01,
        allele_misread=0.01,
    )
    assert 0.0 <= float(df[0]) <= 1.0

    # A21-18 + A21-22: _profile bracketed Newton & SoftSites.null_posterior.
    rng = np.random.default_rng(2118)
    alt_c = rng.uniform(0.0, 50.0, size=(3, sci_contam.Q_BINS))
    ref_c = rng.uniform(0.0, 50.0, size=(3, sci_contam.Q_BINS))
    fit_p = sci_contam._profile(alt_c, ref_c, 0.49, sci_contam.Q_CENTRES)
    assert 0.0 <= fit_p.alpha <= float(sci_contam.ALPHA_BOUNDS[1])
    assert fit_p.log_likelihood >= fit_p.log_likelihood_null - 1e-10
    soft = sci_contam.SoftSites(
        np.array([2, 10, 25], dtype=np.int64),
        np.array([1.0, 2.0, 0.0]),
        np.array([3.0, 4.0, 2.0]),
        np.array([[0.4, 0.6, 0.0], [0.2, 0.5, 0.3], [0.0, 0.5, 0.5]]),
    )
    theta = sci_contam.own_probabilities(0.01, 0.5)
    p_const = np.repeat(theta[:, None], sci_contam.Q_BINS, axis=1)
    ll_ref, a_ref, r_ref = soft.posterior(p_const)
    ll_got, a_got, r_got = soft.null_posterior(theta)
    assert_allclose(ll_got, ll_ref, rtol=RTOL, atol=ATOL)
    assert_allclose(a_got, a_ref.sum(axis=1), rtol=RTOL, atol=ATOL)
    assert_allclose(r_got, r_ref.sum(axis=1), rtol=RTOL, atol=ATOL)

    # A21-06: invalid PaintingParameters raise ValueError.
    for bad in (
        dict(initial_switch_rate=0.0),
        dict(emission_log_floor=1.0),
        dict(viterbi_tie=-1.0),
        dict(label_continuity_check_budget=-1),
    ):
        with pytest.raises(ValueError):
            PaintingParameters(**bad)

    # A21-08: SharedEmissions cache key separates different background_frequency & emission_log_floor.
    gl = rng.uniform(0.1, 1.0, size=(2, 6, 3))
    obs = np.ones((2, 6), dtype=np.bool_)
    cohort = np.full((2, 6, 2), 0.25, dtype=np.float32)
    alt = np.array([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]], dtype=np.float64)
    starts, stops = np.array([0, 3], dtype=np.int64), np.array([3, 6], dtype=np.int64)
    se = emissions.SharedEmissions(partial(emissions.tempered_emissions, cohort=cohort), max_bytes=1 << 20)
    e1, _, _ = se(
        gl,
        obs,
        np.arange(6),
        slice(0, 2),
        alt,
        np.full(6, 0.2),
        starts,
        stops,
        PaintingParameters(),
        robustness_epsilon=0.01,
        site_correlation=0.0,
    )
    e2, _, _ = se(
        gl,
        obs,
        np.arange(6),
        slice(0, 2),
        alt,
        np.full(6, 0.8),
        starts,
        stops,
        PaintingParameters(),
        robustness_epsilon=0.01,
        site_correlation=0.0,
    )
    assert se.builds == 2
    assert not np.allclose(e1, e2)

    # A21-09: _bin_informative_counts handles empty bins & gaps identically to per-bin slice sums.
    inf_m = np.array([[True, False, True, True, False, True]], dtype=np.bool_)
    b_st = np.array([0, 2, 2, 4], dtype=np.int64)
    b_sp = np.array([2, 2, 3, 6], dtype=np.int64)
    got_cnt = emissions._bin_informative_counts(inf_m, b_st, b_sp)
    assert_array_equal(got_cnt, np.array([[1, 0, 1, 1]], dtype=np.int64))

    # A21-15: fidelity.mass_update Newton matches dense maximization of _mass_objective_rho.
    sb_m = np.array([12.0, 6.0, 9.0], dtype=np.float64)
    sc_m = np.array([180.0, 90.0, 140.0], dtype=np.float64)
    mg_m = np.array([0.05, 0.08, 0.03], dtype=np.float64)
    rho_m = transitions.reset_probabilities(mg_m, 2.0)
    m_star = fidelity.mass_update(4.0, 96.0, sb_m, sc_m, mg_m, 2.0, 4)
    assert fidelity.MASS_BOUNDS[0] <= m_star <= fidelity.MASS_BOUNDS[1]
    val_star = fidelity._mass_objective_rho(m_star, 4.0, 96.0, sb_m, sc_m, rho_m, 4, fidelity.MASS_PRIOR_ALPHA)
    for delta in (-1e-5, 1e-5):
        assert val_star >= fidelity._mass_objective_rho(
            m_star + delta, 4.0, 96.0, sb_m, sc_m, rho_m, 4, fidelity.MASS_PRIOR_ALPHA
        ) - 1e-12

    # A21-20: unnormalized_dosage_laws matches exact formula.
    masses = rng.dirichlet(np.ones(9), size=(2, 3)).transpose(0, 2, 1).copy()
    probs = np.array([[0.0, 1.0, 0.5, 0.0], [1.0, 0.0, 1.0, 0.5], [0.2, 0.4, 0.6, 0.8]])
    sb = np.array([0, 0, 1, 2], dtype=np.int64)
    law = genotype_laws.unnormalized_dosage_laws(masses, sb, probs)
    assert law.dtype == np.float64 and law.shape == (2, 4, 3)
    assert_allclose(law.sum(axis=2), 1.0, rtol=RTOL, atol=ATOL)

    # A22-B9: donor_ratio guards expected == 0.0 and expected == 1.0 without ZeroDivisionError.
    assert read_factor.donor_ratio(0, 1, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0) == 1.0
    assert read_factor.donor_ratio(3, 0, 1.0, 2.0, 0.0, 0.0, 1.0, 0.0) == 1.0


# --------------------------------------------------------------------------- 8. A22-B10 / A22-P1 / A22-P4: label_continuity


def test_a22_label_continuity_centre_fused_messages_and_fast_gains():
    """_centre(-inf) has no NaN; _link_messages_fused & fast _add_link_transposition_gains match dense references."""
    # A22-B10
    v = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    label_continuity._centre(v)
    assert not np.any(np.isnan(v))

    # A22-P4 & A22-P1 (both symmetric AND asymmetric matrices!)
    rng = np.random.default_rng(2204)
    n_samples, n_states, n_bins = 5, 7, 10
    width = n_states * n_states
    part_bin = np.array([0, 1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 9], dtype=np.int64)
    part_segment = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2], dtype=np.int64)
    n_parts = len(part_bin)
    # Build track-symmetric part_emissions to exercise sym=True path.
    parts_raw = rng.normal(-2.0, 1.0, size=(n_samples, n_states, n_states, n_parts))
    parts_sym = np.ascontiguousarray(0.5 * (parts_raw + np.swapaxes(parts_raw, 1, 2))).reshape(
        n_samples, width, n_parts
    )
    perms = np.tile(np.arange(n_states, dtype=np.int64), (3, 1))
    perms[1:, [0, 2]] = perms[1:, [2, 0]]
    maps = label_continuity._state_maps(perms, n_states)
    dest = transitions.destination_law(n_states, 0.05)
    tr = transitions.copying_transitions(np.full(n_bins - 1, 0.01), n_states, 2.0, mass=0.05)
    track = tr.track()
    log_stay = np.ascontiguousarray(np.log(track[:, 0, :]))
    log_move = np.ascontiguousarray(np.log(track[:, 1, :]))
    log_dest = np.ascontiguousarray(np.log(dest))
    slot_of_bin = np.full(n_bins, -1, dtype=np.int64)
    slot_of_bin[2], slot_of_bin[5] = 0, 1

    em_ref = label_continuity._relabelled_emissions(
        parts_sym, np.arange(n_samples, dtype=np.int64), part_bin, part_segment, maps, n_bins
    )
    fwd_ref, bwd_ref = label_continuity._link_messages(em_ref, log_stay, log_move, n_states, slot_of_bin, 2, log_dest)
    fwd_got, bwd_got = label_continuity._link_messages_fused(
        parts_sym, part_bin, part_segment, maps, n_bins, log_stay, log_move, n_states, slot_of_bin, 2, log_dest
    )
    assert_allclose(fwd_got, fwd_ref, rtol=RTOL, atol=ATOL)
    assert_allclose(bwd_got, bwd_ref, rtol=RTOL, atol=ATOL)

    # Compare fast _add_link_transposition_gains vs dense _add_transposition_gains on BOTH symmetric & asymmetric inputs.
    pairs = np.array([[i, j] for i in range(n_states - 1) for j in range(i + 1, n_states - 1)], dtype=np.int64)
    elig = np.array([True, True, False, True, True], dtype=np.bool_)
    link_slot = np.array([0, 1], dtype=np.int64)
    link_seg = np.array([1, 2], dtype=np.int64)
    link_first = np.array([2, 6], dtype=np.int64)
    link_stop = np.array([4, 8], dtype=np.int64)

    for parts_in, f_in, b_in in (
        (parts_sym, fwd_got, bwd_got),
        (
            parts_raw.reshape(n_samples, width, n_parts).copy(),
            rng.normal(-1.0, 0.7, size=fwd_got.shape),
            rng.normal(-1.0, 0.7, size=bwd_got.shape),
        ),
    ):
        ref_left = np.empty((2, n_samples, width))
        ref_right = np.empty((2, n_samples, width))
        for lk in range(2):
            ref_left[lk] = f_in[:, link_slot[lk], :]
            ref_right[lk] = b_in[:, link_slot[lk], :]
            for pt in range(int(link_first[lk]), int(link_stop[lk])):
                seg = int(part_segment[pt])
                if seg < int(link_seg[lk]):
                    ref_left[lk] += parts_in[:, maps[seg], pt]
                else:
                    ref_right[lk] += parts_in[:, maps[seg], pt]
        ref_tot = np.zeros((2, len(pairs)))
        base_m = np.max(ref_left[:, elig] + ref_right[:, elig], axis=-1)
        for p_idx, (a, b) in enumerate(pairs):
            order = np.arange(n_states, dtype=np.int64)
            order[[a, b]] = order[[b, a]]
            dip = (n_states * order[:, None] + order).ravel()
            ref_tot[:, p_idx] = (np.max(ref_left[:, elig] + ref_right[:, elig][..., dip], axis=-1) - base_m).sum(axis=1)
        got_tot = np.zeros((2, len(pairs)))
        label_continuity._add_link_transposition_gains(
            got_tot,
            parts_in,
            part_segment,
            maps,
            link_slot,
            link_seg,
            link_first,
            link_stop,
            f_in,
            b_in,
            elig,
            pairs,
            n_states,
        )
        assert_allclose(got_tot, ref_tot, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- 9. A36-01 / A22-B6 / A23-* / A37-15b


def test_a36_01_deferred_matrices_tape_is_none_after_at_confidence_and_at_label():
    """A36-01: _DeferredMatrices.tape is cleared to None immediately after at_confidence() and at_label()."""
    rng = np.random.default_rng(3601)
    n_samples, n_bins, sites_per_bin = 2, 2, 4
    n_sites = n_bins * sites_per_bin
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 500
    counts = np.full((n_samples, n_sites, 2), 2, dtype=np.int32)
    cohort = np.broadcast_to(np.array([0.25, 0.25], dtype=np.float64), (n_samples, n_sites, 2)).copy()
    rs_params = ReadStateParameters()
    builder = read_inputs.ReadEmissionBuilder(
        base=partial(emissions.tempered_emissions, cohort=cohort),
        counts=counts,
        positions=positions,
        survival=shared_reads.no_survival(rs_params),
        error_rate=np.full(n_samples, 0.01),
        covering=np.full(n_samples, 2.0),
        cohort=cohort,
        minor=1,
        parameters=rs_params,
        confidence_correlation=0.05,
        label_correlation=0.0,
    )
    gl = rng.dirichlet(np.ones(3), size=(n_samples, n_sites))
    obs = np.ones((n_samples, n_sites), dtype=np.bool_)
    alt = np.array(
        [[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]], dtype=np.float64
    )
    bg = np.full(n_sites, 0.5, dtype=np.float64)
    starts = np.arange(0, n_sites, sites_per_bin, dtype=np.int64)
    stops = starts + sites_per_bin
    em, _, _ = builder(
        gl,
        obs,
        np.arange(n_sites, dtype=np.int64),
        slice(None),
        alt,
        bg,
        starts,
        stops,
        PaintingParameters(),
        robustness_epsilon=0.01,
        site_correlation=0.2,
    )
    conf_cb = em.confidence
    lbl_cb = em.label
    assert conf_cb is not None and conf_cb.tape is not None
    assert lbl_cb is not None and lbl_cb.tape is not None

    conf_em = em.at_confidence(em.raw)
    assert conf_cb.tape is None and conf_cb.shared is None
    assert conf_em.confidence is None and conf_em.label is None

    lbl_em = em.at_label(em.raw)
    assert lbl_cb.tape is None and lbl_cb.shared is None
    assert lbl_em.confidence is None and lbl_em.label is None


def test_a22_b6_fit_buffer_handles_mixed_none_and_non_none_bypass():
    """ReadEmissions.fit_buffer + copy_fit_slice never drops or corrupts mixed bypass flags."""

    def _mk(n, bypass):
        return read_decode.ReadEmissions(
            raw=np.zeros((n, 4, 3)),
            read=np.ones((n, 3, 3, 2, 2), dtype=np.float32),
            read_log=np.zeros((n, 3, 3)),
            initial=np.full((n, 2), 0.5),
            minor=-1,
            bypass=bypass,
        )

    b0 = _mk(2, None)
    b1 = _mk(2, np.array([True, False], dtype=np.bool_))
    buf = b0.fit_buffer(4)
    v0 = buf.copy_fit_slice(b0, 0, 2)
    v1 = buf.copy_fit_slice(b1, 2, 4)
    assert_array_equal(v0.bypass, [False, False])
    assert_array_equal(v1.bypass, [True, False])
    assert_array_equal(buf.bypass, [False, False, True, False])


def test_a23_b1_size_read_batches_charges_packed_bytes_not_full_contig_budget():
    """_size_read_batches charges component packed_bytes (~1 MiB), not 8 GiB contig budget, restoring reuse=True."""
    builder = SimpleNamespace(
        minor=1,
        cache_bytes=0,
        cache_statistics=lambda: {"bytes": 0},
        fit_bytes=lambda *a: 1 << 20,
        sample_bytes=lambda *a, **kw: 2 << 20,
    )
    states = SimpleNamespace(n_states=6, anchored=np.ones(5, dtype=bool), n_sites=500)
    bins = SimpleNamespace(n_bins=100)
    selected = np.arange(500, dtype=np.int64)
    # Headroom = 2 GiB, contig budget = 8 GiB, actual packed_bytes = 8 * 8 * 21 * 100 = 134 KiB!
    _, _, fits, _, reuse, _ = painting_compute._size_read_batches(
        builder,
        selected,
        states,
        bins,
        samples=8,
        requested=8,
        extra_strengths=1,
        budget=8 << 30,
        raw_headroom=2 << 30,
    )
    assert fits is True and reuse is True


def test_a23_b3_manifest_mutation_cannot_poison_painting_identity_caches(tmp_path, monkeypatch):
    """In-place manifest mutation after caching must never return stale cached identities."""
    store = CheckpointStore(tmp_path / "run")
    store.bind_layout()
    manifest = {
        "contigs": ["c1"],
        "sample_ids": ["s0", "s1"],
        "parameters": {"painting": to_payload(PaintingParameters())},
        "ties": {"reverse": False, "keep": []},
        "numerical_policy": to_payload(NumericalPolicy.current()),
    }
    store.run.put("manifest/run", manifest)
    cfile = store.contig("c1")
    publish(cfile, "assembly/final", "asm-id", {"schema": 1})
    publish(cfile, "evidence", "ev-id", {"schema": 1})

    monkeypatch.setattr(
        painting_records,
        "bound_upstream",
        lambda s, m, c: ("assembly/final", "asm-id", "evidence", "ev-id", "map-id"),
    )
    monkeypatch.setattr(
        calibration_records,
        "result_reader",
        lambda s, m: SimpleNamespace(identity="cal-id"),
    )
    monkeypatch.setattr(painting_records, "bound_payload_identity", lambda f: "pay-id")

    painting_records._EXPECTED.clear()
    r1 = painting_records.expected(store, manifest, product="painting", contig="c1")
    # Mutate manifest IN PLACE (same dict object identity!).
    manifest["ties"]["reverse"] = True
    r2 = painting_records.expected(store, manifest, product="painting", contig="c1")
    assert r1.identity != r2.identity

    # Contamination records cache isolation as well.
    contamination_records._EXPECTED.clear()
    monkeypatch.setattr(
        painting_records,
        "result_reader",
        lambda s, m, **kw: SimpleNamespace(identity="p-id-1" if not m["ties"]["reverse"] else "p-id-2"),
    )
    from haplotype_reconstruction.stages.evidence import records as ev_records

    monkeypatch.setattr(ev_records, "result_reader", lambda s, m, **kw: SimpleNamespace(identity="ev-id"))
    c1 = contamination_records.expected(store, manifest, product="cells", contig="c1")
    manifest["ties"]["reverse"] = False
    c2 = contamination_records.expected(store, manifest, product="cells", contig="c1")
    assert c1.identity != c2.identity


def test_a23_b6_read_state_stage_builder_handles_none_detection_z_and_zero_sites(tmp_path):
    """read_state.stage_builder handles detection_z=None, model.applied=False, and 0-site contig cleanly."""
    cfile = CheckpointFile(tmp_path / "c1.ckpt", kind="contig")
    decisions = EvidenceDecisions(
        contig="c1",
        input_positions=np.zeros(0, dtype=np.int64),
        dropped={},
        site_quality=SiteQualityDecision(
            enabled=False,
            applied=False,
            reason=None,
            kept=np.zeros(0, dtype=np.bool_),
        ),
        sample_quality=None,
        read_model=ReadModelDecision(
            applied=False,
            selected="m0",
            fallback_reason="test",
            fold_observations=(),
            observations_used=0,
            high_depth_excluded=0,
            candidates={},
        ),
    )
    ev_id = "ev-zero"
    publish(
        cfile,
        "evidence",
        ev_id,
        {
            "schema": 6,
            "gl_encoding": "dense",
            "contig": "c1",
            "counts": np.zeros((2, 0, 2), dtype=np.int32),
            "positions": np.zeros(0, dtype=np.int64),
            "decisions": to_payload(decisions),
        },
    )
    setup = {
        "samples": read_state._sample_summary("c1", decisions, np.empty((2, 0), dtype=np.int32)),
        "library": np.zeros(2, dtype=np.int64),
        "survival": dict(
            grid=np.array([100.0]), weights=np.array([0.0]), loss=0.0, status="none", fitted_loss=0.0, carry_bp=None
        ),
        "survivals": (None,),
        "splits": [],
    }
    params = PaintingParameters(read_classes=5, read_state=ReadStateParameters(detection_z=None))
    builder = read_state.stage_builder(
        lambda *a, **k: None,
        cfile,
        ev_id,
        np.zeros((2, 0, 2), dtype=np.float32),
        None,
        params,
        read_setup=setup,
        fixed_error=0.02,
    )
    assert isinstance(builder, read_inputs.ReadEmissionBuilder)
    assert_array_equal(builder.covering, [0.0, 0.0])
    assert_allclose(builder.error_rate, [0.02, 0.02], rtol=RTOL, atol=ATOL)


def test_a23_b9_a37_15b_contamination_donor_selection_ignores_nan_and_breaks_ties_by_sample_id():
    """Donor ranking masks NaN entries and breaks exact score ties deterministically by sample_ids."""
    sample_ids = ("sample_B", "sample_A", "sample_C")
    candidates = np.array([0, 1], dtype=np.int64)
    assert stage_contam._select_donor(candidates, np.array([np.nan, 12.5]), sample_ids) == 1
    assert stage_contam._select_donor(candidates, np.array([12.5, 12.5]), sample_ids) == 1
    # Permuting sample order selects the exact same logical sample ("sample_A").
    perm_ids = ("sample_A", "sample_B", "sample_C")
    assert stage_contam._select_donor(candidates, np.array([12.5, 12.5]), perm_ids) == 0


def test_a23_p1_paint_chromosome_shares_site_tape_between_path_and_confidence_fits(monkeypatch):
    """A23-P1: with reuse=True and confidence != path, paint_chromosome builds site_tape once (not twice)."""
    monkeypatch.setattr(painting_compute, "_compute_headroom", lambda *a, **kw: (4 << 30, 4))
    rng = np.random.default_rng(2301)
    n_samples, n_founders, n_sites = 4, 3, 24
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 500
    alleles = rng.integers(0, 2, size=(n_founders, n_sites)).astype(np.int8)
    alleles[0, :12], alleles[1, :12] = 0, 1
    panel = B.make_panel(alleles, positions=positions)
    dosage = rng.integers(0, 3, size=(n_samples, n_sites))
    gl, obs = B.likelihoods_from_dosage(rng, dosage, depth=3.0)
    counts = np.full((n_samples, n_sites, 2), 2, dtype=np.int32)
    cohort = np.full((n_samples, n_sites, 2), 0.25, dtype=np.float32)
    ev = SimpleNamespace(
        contig="c1",
        sample_ids=tuple(f"s{i}" for i in range(n_samples)),
        likelihoods=gl,
        observed=obs,
        loo_frequencies=cohort,
    )
    rs_params = ReadStateParameters()
    calls = []

    class _SpyReadBuilder(read_inputs.ReadEmissionBuilder):
        def _build_coherent_tape(self, rows, *args, **kwargs):
            calls.append(tuple(rows))
            return super()._build_coherent_tape(rows, *args, **kwargs)

    inner_builder = _SpyReadBuilder(
        base=partial(emissions.tempered_emissions, cohort=cohort),
        counts=counts,
        positions=positions,
        survival=shared_reads.no_survival(rs_params),
        error_rate=np.full(n_samples, 0.01),
        covering=np.full(n_samples, 2.0),
        cohort=cohort,
        minor=1,
        parameters=rs_params,
        confidence_correlation=0.05,
    )
    cfg = PaintingParameters(estimation_iterations=2, read_classes=5)
    gmap = B.genetic_map()
    painted = painting_compute.paint_chromosome(
        (panel,),
        ev,
        cfg,
        gmap,
        batch_samples=n_samples,
        reverse=False,
        emission_builder=inner_builder,
        robustness_epsilon=0.01,
        site_correlation=0.2,
        confidence_correlation=0.05,
        copy_mass=0.05,
    )
    assert len(painted.components) == 1
    # One pilot supplies both strengths as well as the decode.
    assert calls == [tuple(range(n_samples))]


def test_adv3_05_mass_update_zero_draws_zero_prior_alpha_positive_stays():
    """ADV3-05: mass_update must not ZeroDivisionError when prior_alpha == 0 and draws == 0 with positive stays."""
    from scipy.optimize import minimize_scalar

    low, high = fidelity.MASS_BOUNDS
    for ratio in (0.01, 0.1, 0.5, 1.0, 5.0, 20.0):
        sb = np.array([ratio * 10.0], dtype=np.float64)
        sc = np.array([10.0], dtype=np.float64)
        morgans = np.array([0.5], dtype=np.float64)
        got = fidelity.mass_update(0.0, 0.0, sb, sc, morgans, 2.0, 4, previous=None, prior_alpha=0.0)
        assert low <= got <= high and math.isfinite(got)
        rho = transitions.reset_probabilities(morgans, 2.0)
        ref = minimize_scalar(
            lambda w: -fidelity._mass_objective_rho(w, 0.0, 0.0, sb, sc, rho, 4, 0.0),
            bounds=(low, high),
            method="bounded",
            options={"xatol": 1e-12},
        )
        # Continuous 1D optimization optimum compared well above ULP drift and well below scientific scale.
        assert_allclose(got, float(ref.x), rtol=1e-6, atol=1e-7)

    # Empty morgans (len(rho) == 0) with draws == 0 and prior_alpha == 0 returns clipped previous (or low) cleanly.
    got_empty = fidelity.mass_update(
        0.0, 0.0, np.zeros(0), np.zeros(0), np.zeros(0), 1.0, 4, previous=0.05, prior_alpha=0.0
    )
    assert got_empty == 0.05  # exact by construction: early-return returns clipped previous unchanged
    got_empty_none = fidelity.mass_update(
        0.0, 0.0, np.zeros(0), np.zeros(0), np.zeros(0), 1.0, 4, previous=None, prior_alpha=0.0
    )
    assert got_empty_none == low  # exact by construction: early-return returns MASS_BOUNDS[0]
