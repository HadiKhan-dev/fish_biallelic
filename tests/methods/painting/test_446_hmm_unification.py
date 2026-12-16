"""v4.46.0 regression tests for A38-K02 (unified painting HMM core) and A38-B07 (read_* / shared.reads cleanup).

Continuous float comparisons follow AGENTS.md §2.6 (rtol >= 1e-9, atol >= 1e-10); discrete outputs compare exactly.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.painting import (
    fidelity,
    hmm_core,
    read_chain,
    read_decode,
    read_factor,
)
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.painting.read_inputs import UNIT_MINOR
from haplotype_reconstruction.store.identity import dependency_closure

RTOL = 1e-9  # AGENTS.md §2.6: well above float64 reduction-order drift, far below any scientific scale.
ATOL = 1e-10


def _make_problem(seed: int, n_samples: int = 4, n_labels: int = 5, n_bins: int = 18, *, symmetric: bool = True):
    rng = np.random.default_rng(seed)
    capable = np.array([1, 1, 0, 1, 0][:n_labels], dtype=np.int64)
    capable[-1] = 0
    tracks = fidelity.track_states(capable)
    raw = rng.normal(-2.5, 1.8, size=(n_samples, n_labels * n_labels, n_bins))
    if symmetric:
        grid = raw.reshape(n_samples, n_labels, n_labels, n_bins)
        raw = 0.5 * (grid + grid.swapaxes(1, 2))
        raw = np.ascontiguousarray(raw.reshape(n_samples, n_labels * n_labels, n_bins))
    morgans = rng.uniform(0.005, 0.04, size=max(n_bins - 1, 0))
    edge_bp = rng.uniform(500.0, 20_000.0, size=max(n_bins - 1, 0))
    model = fidelity.model_for(morgans, n_labels, 1.8, 0.04, 1.5e-4, 0.0, edge_bp=edge_bp, mass=0.06)
    eligible = np.ones(n_samples, dtype=np.bool_)
    if n_samples >= 3:
        eligible[2] = False
    return rng, capable, tracks, raw, morgans, edge_bp, model, eligible


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("need_stats", [True, False])
@pytest.mark.parametrize("masses_flags", [(True, True, True), (True, False, False), (False, True, False), (False, False, False)])
def test_scalar_matches_degenerate_r1_read_class_fb(symmetric: bool, compact: bool, need_stats: bool, masses_flags):
    """Scalar R=1 chain_statistics agrees with degenerate R=1 read-class chain_statistics on all 14 outputs."""
    want_m, em_m, lbl_m = masses_flags
    _, capable, tracks, raw, _, _, model, eligible = _make_problem(44601 + int(symmetric), symmetric=symmetric)
    n_samples, _, n_bins = raw.shape
    n_labels = len(capable)
    n_u = n_labels * (n_labels + 1) // 2
    em = raw if compact else fidelity.structured_emissions(raw, tracks)
    rem = read_decode.ReadEmissions(
        em,
        np.ones((n_samples, n_u, n_bins, 1, 1), dtype=np.float32),
        np.zeros((n_samples, n_u, n_bins), dtype=np.float64),
        np.ones((n_samples, 1), dtype=np.float64),
        UNIT_MINOR,
    )
    out_s = fidelity.chain_statistics(
        em, tracks, capable, model.transition, model.fidelity, model.share, eligible, model.destination,
        want_masses=want_m, emission_masses=em_m, label_masses=lbl_m,
        bin_likelihood=True, stays=True, need_stats=need_stats,
    )
    out_r = read_decode.chain_statistics(
        rem, tracks, capable, model.transition, model.fidelity, model.share, eligible, model.destination,
        want_masses=want_m, emission_masses=em_m, label_masses=lbl_m,
        bin_likelihood=True, stays=True, need_stats=need_stats,
    )
    assert len(out_s) == len(out_r) == 14
    for idx, (a, b) in enumerate(zip(out_s, out_r, strict=True)):
        assert a.shape == b.shape, f"output {idx} shape mismatch: {a.shape} vs {b.shape}"
        assert_allclose(a, b, rtol=RTOL, atol=ATOL, err_msg=f"output {idx} mismatch")

    # Scalar fast path also matches the un-mirrored (asymmetric) evaluation when perturbed at 1e-13.
    if symmetric and compact and need_stats and masses_flags == (True, True, True):
        pert = raw.copy()
        pert[0, 1, 0] += 1e-13
        out_asym = fidelity.chain_statistics(
            pert, tracks, capable, model.transition, model.fidelity, model.share, eligible, model.destination,
            want_masses=True, emission_masses=True, label_masses=True,
            bin_likelihood=True, stays=True, need_stats=True,
        )
        for idx, (a, b) in enumerate(zip(out_s, out_asym, strict=True)):
            assert_allclose(a, b, rtol=RTOL, atol=ATOL, err_msg=f"sym vs asym output {idx}")


def test_scalar_matches_degenerate_r1_and_bypassed_read_viterbi_and_em():
    """Scalar and degenerate R=1 (and bypassed R=5) read-class routes return identical Viterbi paths and EM fits."""
    _, capable, _, raw, morgans, edge_bp, model, eligible = _make_problem(44602, n_samples=4, n_labels=4, n_bins=24)
    n_samples, _, n_bins = raw.shape
    n_labels = len(capable)
    n_u = n_labels * (n_labels + 1) // 2
    rem1 = read_decode.ReadEmissions(
        raw,
        np.ones((n_samples, n_u, n_bins, 1, 1), dtype=np.float32),
        np.zeros((n_samples, n_u, n_bins), dtype=np.float64),
        np.ones((n_samples, 1), dtype=np.float64),
        UNIT_MINOR,
    )
    read5 = np.zeros((n_samples, n_u, n_bins, 5, 5), dtype=np.float32)
    read5[..., 0, 0] = 1.0
    init5 = np.zeros((n_samples, 5), dtype=np.float64)
    init5[:, 0] = 1.0
    rem5_bypass = read_decode.ReadEmissions(
        raw, read5, np.zeros((n_samples, n_u, n_bins)), init5, minor=1,
        bypass=np.ones(n_samples, dtype=np.bool_),
    )
    for rev in (False, True):
        p_s = fidelity.label_paths(raw, model, capable, reverse=rev)
        p_r1 = read_decode.label_paths(rem1, model, capable, reverse=rev)
        p_r5 = read_decode.label_paths(rem5_bypass, model, capable, reverse=rev)
        assert_array_equal(p_r1, p_s)
        assert_array_equal(p_r5, p_s)

    cfg = PaintingParameters(estimation_iterations=4)
    for est_mass in (True, False):
        m_s = fidelity.estimate_chain(
            lambda: [(raw, eligible)], capable, morgans, cfg,
            site_correlation=0.0, final_likelihood=True, edge_bp=edge_bp, mass=0.05, estimate_mass=est_mass,
        )
        m_r = fidelity.estimate_chain(
            lambda: [(rem1, eligible)], capable, morgans, cfg,
            site_correlation=0.0, final_likelihood=True, edge_bp=edge_bp, mass=0.05, estimate_mass=est_mass,
        )
        assert_allclose(m_s.rate, m_r.rate, rtol=RTOL, atol=ATOL)
        assert_allclose(m_s.share, m_r.share, rtol=RTOL, atol=ATOL)
        assert_allclose(m_s.error_rate, m_r.error_rate, rtol=RTOL, atol=ATOL)
        assert_allclose(m_s.mass, m_r.mass, rtol=RTOL, atol=ATOL)
        assert_allclose(m_s.fitted_log_likelihood, m_r.fitted_log_likelihood, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("n_bins", [0, 1, 2, 7, 29])
def test_sqrt_checkpoint_viterbi_parity_scalar_and_read_class(n_bins: int):
    """Checkpointed Viterbi matches direct stride=1 bit-for-bit for both scalar and read-class (with foreign class)."""
    rng, capable, tracks, raw, _, _, model, _ = _make_problem(44610 + n_bins, n_samples=3, n_labels=4, n_bins=n_bins)
    if n_bins >= 5:
        raw[1, :, 2] = -4.0  # exact tie across all pairs
        raw[2, :, 3] = -np.inf
    for rev in (False, True):
        ref = fidelity.label_paths(raw, model, capable, reverse=rev, checkpoint_stride=1)
        for stride in (2, 3, 5, 7):
            assert_array_equal(fidelity.label_paths(raw, model, capable, reverse=rev, checkpoint_stride=stride), ref)

    n_samples, _, _ = raw.shape
    n_labels = len(capable)
    n_u = n_labels * (n_labels + 1) // 2
    width = 6  # C = 5 own + 1 foreign
    perm = read_factor.full_swap_classes(1, width)
    pair_u, pair_swap = read_chain.track_pair_maps(tracks.labels, tracks.emission, n_labels)
    read_mat = rng.uniform(0.05, 1.0, size=(n_samples, n_u, n_bins, width, width)).astype(np.float32)
    read_log = rng.normal(0.0, 0.4, size=(n_samples, n_u, n_bins))
    read_init = rng.dirichlet(np.ones(width), size=n_samples)
    init = fidelity.initial_log(tracks, capable, model.share, model.destination)
    t_arr = model.transition.copy()
    f_arr = model.fidelity.copy()
    for both, direction in ((True, 0), (False, 0), (False, 1)):
        ref_r = read_chain.read_viterbi_kernel(
            raw, read_mat, read_log, pair_u, pair_swap, perm, read_init,
            tracks.labels, tracks.fidelity, tracks.error_of, capable, init, t_arr, f_arr,
            float(model.share), float(fidelity.VITERBI_TIE), direction, both=both, checkpoint_stride=1,
        )
        for stride in (2, 3, 5):
            got_r = read_chain.read_viterbi_kernel(
                raw, read_mat, read_log, pair_u, pair_swap, perm, read_init,
                tracks.labels, tracks.fidelity, tracks.error_of, capable, init, t_arr, f_arr,
                float(model.share), float(fidelity.VITERBI_TIE), direction, both=both, checkpoint_stride=stride,
            )
            assert_array_equal(got_r, ref_r)


def test_mirror_and_track_swap_symmetry():
    """Stationary chain is invariant under chromosome mirroring and 0/1 homologue transposition."""
    _, capable, tracks, raw, morgans, edge_bp, model, eligible = _make_problem(44620, n_samples=3, n_labels=4, n_bins=20)
    n_samples, _, n_bins = raw.shape
    n_labels = len(capable)
    raw_rev = np.ascontiguousarray(raw[:, :, ::-1])
    model_rev = fidelity.model_for(morgans[::-1], n_labels, 1.8, 0.04, 1.5e-4, 0.0, edge_bp=edge_bp[::-1], mass=0.06)

    out_f = fidelity.chain_statistics(
        raw, tracks, capable, model.transition, model.fidelity, model.share, eligible, model.destination,
        want_masses=True, label_masses=True, stays=True,
    )
    out_r = fidelity.chain_statistics(
        raw_rev, tracks, capable, model_rev.transition, model_rev.fidelity, model_rev.share, eligible,
        model_rev.destination, want_masses=True, label_masses=True, stays=True,
    )
    assert_allclose(out_f[9], out_r[9], rtol=RTOL, atol=ATOL)  # log-likelihood
    assert_allclose(out_f[0], out_r[0][:, ::-1], rtol=RTOL, atol=ATOL)  # label_changes
    assert_allclose(out_f[1], out_r[2][:, ::-1], rtol=RTOL, atol=ATOL)  # starts <-> ends
    assert_allclose(out_f[2], out_r[1][:, ::-1], rtol=RTOL, atol=ATOL)
    assert_allclose(out_f[3], out_r[3][:, ::-1], rtol=RTOL, atol=ATOL)  # kept_faithful
    assert_allclose(out_f[4], out_r[4][:, ::-1], rtol=RTOL, atol=ATOL)  # kept_error
    assert_allclose(out_f[10], out_r[10][:, :, ::-1], rtol=RTOL, atol=ATOL)  # masses
    assert_allclose(out_f[11], out_r[11][:, ::-1], rtol=RTOL, atol=ATOL)  # background_stays
    assert_allclose(out_f[12], out_r[12][:, ::-1], rtol=RTOL, atol=ATOL)  # background_bins

    # 0/1 track swap on asymmetric emissions transposes posterior pair masses and preserves log-likelihood/stats.
    _, _, _, asym, _, _, _, _ = _make_problem(44621, n_samples=2, n_labels=4, n_bins=12, symmetric=False)
    asym_sw = np.ascontiguousarray(asym.reshape(2, 4, 4, 12).swapaxes(1, 2).reshape(2, 16, 12))
    m12 = fidelity.model_for(morgans[:11], 4, 1.8, 0.04, 1.5e-4, 0.0, edge_bp=edge_bp[:11], mass=0.06)
    e2 = np.array([True, True], dtype=np.bool_)
    a1 = fidelity.chain_statistics(asym, tracks, capable, m12.transition, m12.fidelity, m12.share, e2, m12.destination, want_masses=True, stays=True)
    a2 = fidelity.chain_statistics(asym_sw, tracks, capable, m12.transition, m12.fidelity, m12.share, e2, m12.destination, want_masses=True, stays=True)
    for idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12):
        assert_allclose(a1[idx], a2[idx], rtol=RTOL, atol=ATOL)
    assert_allclose(a1[10].reshape(2, 4, 4, 12).swapaxes(1, 2).reshape(2, 16, 12), a2[10], rtol=RTOL, atol=ATOL)


def test_unified_pair_representatives_and_full_swap_classes():
    """Unified read_factor._compute_pair_representatives preserves ordered and unordered canonicalisation."""
    # Labels 0 and 2 identical in bin 0; label 1 distinct; BACKGROUND = 3.
    alt = np.array(
        [
            [0.0, 1.0, 0.2, 0.8],
            [1.0, 0.0, 0.2, 0.8],
            [0.0, 1.0, 0.5, 0.5],
            [0.3, 0.4, 0.3, 0.4],
        ],
        dtype=np.float64,
    )
    starts = np.array([0, 2], dtype=np.int64)
    stops = np.array([2, 4], dtype=np.int64)
    starts.setflags(write=False)
    stops.setflags(write=False)
    first, second = np.triu_indices(4)
    ord_rep = read_factor.pair_representatives(alt, starts, stops, first, second)
    un_rep, un_swap = read_factor.unordered_pair_representatives(alt, starts, stops, first, second)
    idx = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(first, second, strict=True))}
    # In bin 0: (0, 1) and (1, 2) have profiles (A, B) vs (B, A) -> distinct ordered, swapped unordered.
    assert ord_rep[idx[(1, 2)], 0] == idx[(1, 2)]
    assert un_rep[idx[(1, 2)], 0] == idx[(0, 1)]
    assert bool(un_swap[idx[(1, 2)], 0]) is True
    assert_array_equal(read_factor.full_swap_classes(1, 6), np.array([0, 3, 4, 1, 2, 5], dtype=np.int64))
    assert_array_equal(read_factor.full_swap_classes(1, 1), np.array([0], dtype=np.int64))
    assert_array_equal(read_factor.full_swap_classes(-1, 1), np.array([0], dtype=np.int64))


def test_import_closures_and_zero_undeclared_overloads():
    """fidelity stays decoupled from read_operator; hmm_core/fidelity/read_chain/read_factor emit 0 undeclared sigs."""
    fid_cl = dependency_closure(("science.painting.fidelity",))
    assert "haplotype_reconstruction.science.painting.hmm_core" in fid_cl
    assert "haplotype_reconstruction.science.painting.read_operator" not in fid_cl
    assert "haplotype_reconstruction.science.evidence.read_model.emission" not in fid_cl

    watched = {
        hmm_core.__name__,
        fidelity.__name__,
        read_chain.__name__,
        read_factor.__name__,
        read_decode.__name__,
    }
    for decl in declarations():
        if decl.module not in watched:
            continue
        extra = set(decl.dispatcher.signatures) - set(decl.overloads)
        assert not extra, f"Undeclared overloads on {decl.module}.{decl.function}: {extra}"
