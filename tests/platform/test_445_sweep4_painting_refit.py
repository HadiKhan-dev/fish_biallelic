"""v4.45.0 SWEEP-4 regression tests covering painting and founder-refit fixes, speedups and architecture invariants.

Continuous float assertions follow AGENTS.md §2.6 (rtol >= 1e-9, atol >= 1e-10); discrete outputs compare exactly.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.painting import (
    api as painting_api,
)
from haplotype_reconstruction.science.painting import (
    calibration as painting_calibration,
)
from haplotype_reconstruction.science.painting import (
    contamination as painting_contamination,
)
from haplotype_reconstruction.science.painting import (
    fidelity as painting_fidelity,
)
from haplotype_reconstruction.science.painting import (
    label_continuity as painting_continuity,
)
from haplotype_reconstruction.science.painting import (
    observation_fit,
    read_chain,
    read_inputs,
    read_operator,
)
from haplotype_reconstruction.science.painting import (
    run as painting_run,
)
from haplotype_reconstruction.science.painting.parameters import (
    READ_STATE_BATCH_BYTES,
    READ_STATE_CACHE_BYTES,
    READ_TABLE_CACHE_BYTES,
    PaintingParameters,
    ReadStateParameters,
)
from haplotype_reconstruction.science.painting.read_operator import (
    ALLELE_FACTOR_ROWS,
    bin_matrices,
    coherent_bin_matrices,
    coherent_site_tables,
    het_gamma_table,
    site_tape,
)
from haplotype_reconstruction.science.refit import (
    miss as refit_miss,
)
from haplotype_reconstruction.science.refit import (
    parameters as refit_params,
)
from haplotype_reconstruction.science.refit import (
    refit as refit_core,
)
from haplotype_reconstruction.science.refit import (
    run as refit_run,
)
from haplotype_reconstruction.science.refit import (
    weights as refit_weights,
)
from haplotype_reconstruction.science.refit import (
    yield_loss as refit_yl,
)
from haplotype_reconstruction.science.shared import reads as shared_reads
from haplotype_reconstruction.science.shared.observation import miss_likelihoods
from haplotype_reconstruction.stages.framework import TaskKey
from haplotype_reconstruction.stages.painting import (
    calibration_records,
    calibration_tasks,
    evidence_windows,
    headroom as painting_headroom,
    read_library_records,
    repaint_records,
)
from haplotype_reconstruction.stages.painting import (
    compute as painting_compute,
)
from haplotype_reconstruction.stages.painting import (
    records as painting_records,
)
from haplotype_reconstruction.stages.painting import (
    repaint as painting_repaint,
)
from haplotype_reconstruction.stages.refit import (
    records as refit_records,
)
from haplotype_reconstruction.stages.refit import (
    tasks as refit_tasks,
)
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.identity import dependency_closure
from haplotype_reconstruction.store.store import CheckpointStore

RTOL = 1e-9
ATOL = 1e-10


def _synthetic_coherent_problem(
    seed: int = 44501,
    *,
    n_samples: int = 2,
    n_sites: int = 80,
    n_bins: int = 4,
    n_labels: int = 3,
    n_own: int = 5,
    obs_prob: float = 0.8,
    m_f: float = 0.25,
    survival_val: float = 0.6,
    miss: np.ndarray | None = None,
    hom_factor: float = 0.0,
    foreign_het_shift: bool = True,
):
    rng = np.random.default_rng(seed)
    T = np.zeros((n_sites, n_samples, n_own, n_own), dtype=np.float64)
    law = np.zeros((n_sites, n_samples, n_own), dtype=np.float64)
    for t in range(n_sites):
        for s in range(n_samples):
            p = rng.dirichlet(np.ones(n_own))
            law[t, s] = p
            stay = survival_val if t > 0 else 0.0
            T[t, s] = stay * np.eye(n_own) + (1.0 - stay) * np.broadcast_to(p, (n_own, n_own))
    class_lik = rng.uniform(0.1, 1.0, size=(n_samples, n_sites, 4, n_own))
    seen = rng.random((n_samples, n_sites)) < obs_prob
    seen[:, 0] = True
    alt_rows = rng.uniform(0.05, 0.95, size=(n_labels, n_sites))
    alt_rows[0] = 0.0
    alt_rows[1] = 1.0
    gl = rng.uniform(0.02, 1.0, size=(n_samples, n_sites, 3))
    gl /= gl.sum(axis=2, keepdims=True)
    if miss is not None:
        gl = miss_likelihoods(gl, miss, hom_factor)
    bg = rng.uniform(0.1, 0.9, size=(n_samples, n_sites))
    starts = np.linspace(0, n_sites, n_bins + 1, dtype=np.int64)[:-1]
    stops = np.linspace(0, n_sites, n_bins + 1, dtype=np.int64)[1:]
    counts = rng.integers(0, 6, size=(n_samples, n_sites, 2)).astype(np.float64)
    err = np.full(n_samples, 0.01, dtype=np.float64)
    loss_site = np.full((n_samples, n_sites), 0.05, dtype=np.float64)
    f_depth = np.full(n_samples, m_f, dtype=np.float64)
    surv = np.full((n_samples, n_sites), survival_val, dtype=np.float64)
    surv[:, 0] = 1.0
    bypass = np.zeros(n_samples, dtype=np.bool_)
    tape, initial = coherent_site_tables(
        (T, law, class_lik),
        seen,
        alt_rows,
        gl,
        bg,
        0.005,
        starts,
        stops,
        counts,
        err,
        loss_site,
        surv,
        f_depth,
        bypass,
        allele_misread=0.002,
        miss=miss,
        homozygote_factor=hom_factor,
        het_q=np.full(n_samples, 0.5),
        het_inv=0.05,
        apply_gamma=np.ones(n_samples, dtype=np.bool_),
    )
    return tape, initial, (T, law, class_lik, seen, alt_rows, gl, bg, starts, stops)


# --------------------------------------------------------------------------- ADV-FINAL F1–F4


@pytest.mark.parametrize("m_f", [0.25, 0.0])
def test_adv_final_f1_coherent_bins_w1_continuity(m_f):
    """ADV-FINAL F1: crossing w_val == 1.0 vs 1.0 - 1e-12 in a subset of bins has no O(1)-nat discontinuity."""
    tape, initial, _ = _synthetic_coherent_problem(seed=44511, m_f=m_f)
    w1_ex = np.array([[1.0, 0.7, 1.0, 0.8], [0.9, 1.0, 0.6, 1.0]], dtype=np.float64)
    w1_ep = np.minimum(w1_ex, 1.0 - 1e-12)
    m_ex, l_ex = coherent_bin_matrices(tape, initial, w1_ex, foreign_het_shift=True)
    m_ep, l_ep = coherent_bin_matrices(tape, initial, w1_ep, foreign_het_shift=True)
    # Continuous tolerance well above 1e-11 continuity delta, orders of magnitude below the old 2.612-nat jump.
    assert_allclose(l_ex, l_ep, rtol=1e-8, atol=1e-8)
    assert_allclose(m_ex, m_ep, rtol=1e-6, atol=1e-6)

    # Fused 2-strength path (any_temper2): same continuity for weight2 crossing 1.0.
    w2_ex = np.array([[0.8, 1.0, 0.9, 1.0], [1.0, 0.7, 1.0, 0.6]], dtype=np.float64)
    w2_ep = np.minimum(w2_ex, 1.0 - 1e-12)
    _, (m2_ex, l2_ex) = coherent_bin_matrices(tape, initial, w1_ex, weight2=w2_ex, foreign_het_shift=True)
    _, (m2_ep, l2_ep) = coherent_bin_matrices(tape, initial, w1_ex, weight2=w2_ep, foreign_het_shift=True)
    assert_allclose(l2_ex, l2_ep, rtol=1e-8, atol=1e-8)
    assert_allclose(m2_ex, m2_ep, rtol=1e-6, atol=1e-6)


def test_adv_final_f2_coherent_fhs_with_allele_loss_miss():
    """ADV-FINAL F2: foreign_het_shift=True decomposes heterozygotes cleanly under nonzero miss (L_m)."""
    # 1. Exact 1-site reproducer (gl=[1.0, 1e-3, 1e-6], miss=+1.0): fhs=True must equal fhs=False exactly.
    n_own = 3
    T = np.eye(n_own, dtype=np.float64)[None, None, :, :]
    law = np.full((1, 1, n_own), 1.0 / n_own, dtype=np.float64)
    clik = np.ones((1, 1, 4, n_own), dtype=np.float64)
    seen = np.array([[True]])
    alt_rows = np.array([[0.0], [1.0]], dtype=np.float64)
    gl = np.array([[[1.0, 1e-3, 1e-6]]], dtype=np.float64)
    bg = np.array([[0.2]], dtype=np.float64)
    starts, stops = np.array([0], dtype=np.int64), np.array([1], dtype=np.int64)
    counts = np.array([[[4.0, 0.0]]], dtype=np.float64)
    miss1 = np.array([1.0], dtype=np.float64)
    tape, init = coherent_site_tables(
        (T, law, clik), seen, alt_rows, gl, bg, 0.005, starts, stops,
        counts, np.array([0.01]), np.zeros((1, 1)), np.array([[1.0]]), np.array([0.4]), np.array([False]),
        allele_misread=0.0, miss=miss1, homozygote_factor=0.0,
        het_q=np.array([0.5]), het_inv=0.0, apply_gamma=np.array([False]),
    )
    m_on, l_on = coherent_bin_matrices(tape, init, np.ones((1, 1)), foreign_het_shift=True)
    m_off, l_off = coherent_bin_matrices(tape, init, np.ones((1, 1)), foreign_het_shift=False)
    assert_allclose(l_on, l_off, rtol=RTOL, atol=ATOL)
    assert_allclose(m_on, m_off, rtol=1e-6, atol=1e-6)

    # 2. 20-site valid L_m reproducer for both miss=+1.0 and miss=-1.0.
    for sign in (1.0, -1.0):
        miss20 = np.full(20, sign, dtype=np.float64)
        t20, i20, _ = _synthetic_coherent_problem(
            seed=44520, n_samples=1, n_sites=20, n_bins=2, n_labels=2, n_own=3,
            obs_prob=1.0, m_f=0.4, miss=miss20, hom_factor=0.0,
        )
        w = np.ones((1, 2), dtype=np.float64)
        m1, l1 = coherent_bin_matrices(t20, i20, w, foreign_het_shift=True)
        m0, l0 = coherent_bin_matrices(t20, i20, w, foreign_het_shift=False)
        assert_allclose(l1, l0, rtol=RTOL, atol=ATOL)
        assert_allclose(m1, m0, rtol=1e-6, atol=1e-6)


def test_adv_final_f3_component_model_sink_detaches_fit_buffer():
    """ADV-FINAL F3: emission_sink receives detached views so mixed-width fit_buffer is not pinned in RAM."""
    from tests.methods.painting import _builders as pb

    rng = np.random.default_rng(44530)
    haplotypes = rng.integers(0, 2, size=(3, 30), dtype=np.int8)
    panel = pb.make_panel(haplotypes)
    labels = pb.random_labels(rng, 4, 3, 30, switches=1)
    gl, obs = pb.likelihoods_from_dosage(rng, pb.mosaic_dosage(haplotypes, labels), depth=4.0)
    params = pb.config()
    gmap = pb.genetic_map()

    # Build a fake mixed-width emission builder: batch 0 returns width W=3, batch 1 returns width W=1 (unit).
    call_idx = [0]

    def mixed_builder(lik, ob, sites, samples, alt_p, bg_f, starts, stops, config, **kw):
        n_s = samples.stop - samples.start
        n_l = alt_p.shape[0] + 1
        n_b = len(starts)
        n_p = n_l * (n_l + 1) // 2
        raw = np.zeros((n_s, n_l * n_l, n_b), dtype=np.float64)
        flags = np.ones((n_s, len(sites)), dtype=np.bool_)
        inf = np.ones((n_s, len(sites)), dtype=np.bool_)
        w = 3 if call_idx[0] == 0 else 1
        call_idx[0] += 1
        mat = np.broadcast_to(np.eye(w, dtype=np.float32), (n_s, n_p, n_b, w, w)).copy()
        log_s = np.zeros((n_s, n_p, n_b), dtype=np.float64)
        init = np.full((n_s, w), 1.0 / w, dtype=np.float64)
        from haplotype_reconstruction.science.painting.read_decode import ReadEmissions

        return ReadEmissions(raw, mat, log_s, init, 0 if w == 3 else -1), flags, inf

    sunk = []
    painting_run.component_model(
        panel, gl, obs, panel.site_indices(), params, gmap,
        robustness_epsilon=0.01, site_correlation=0.0, batch_samples=2,
        cache_emissions=True, emission_builder=mixed_builder,
        fit_workspace_bytes=1 << 24,
        emission_sink=lambda b: sunk.append(b),
        copy_mass=pb.COPY_MASS,
    )
    assert len(sunk) == 2
    # Each sunk batch's read tensor must NOT be a slice view into a wider shared fit_buffer (shape[0] == 2).
    for item in sunk:
        read_arr = item[0].read
        assert read_arr.shape[0] == 2
        if read_arr.base is not None:
            assert read_arr.base.nbytes <= read_arr.nbytes


def test_adv_final_f4_het_gamma_table_infinite_het_inv():
    """ADV-FINAL F4: het_inv = +inf or NaN clamps cleanly to pure binomial (inv_c=0) instead of NaN."""
    counts = np.array([[[2.0, 3.0], [4.0, 1.0]], [[1.0, 1.0], [3.0, 2.0]]], dtype=np.float64)
    seen = np.ones((2, 2), dtype=np.bool_)
    q = np.array([0.5, 0.3], dtype=np.float64)
    apply_g = np.ones(2, dtype=np.bool_)
    ref_zero = het_gamma_table(counts, seen, q, 0.0, apply_g)
    assert np.all(np.isfinite(ref_zero))
    assert_allclose(ref_zero[0], np.ones(2), rtol=RTOL, atol=ATOL)
    for bad_inv in (math.inf, -math.inf, math.nan, 0.0, -1.0):
        tbl = het_gamma_table(counts, seen, q, bad_inv, apply_g)
        assert np.all(np.isfinite(tbl))
        assert_allclose(tbl, ref_zero, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- A22-B4, A22-B5, A22-B7, A22-P2, A22-S3


def test_a22_b4_mirror_symmetric_carry_correction_and_dead_removal():
    """A22-B4 + A22-S3: carry_correction is contig-reversal invariant; donor_arrival_weights is removed."""
    assert not hasattr(read_operator, "donor_arrival_weights")
    assert not hasattr(painting_api, "donor_arrival_weights")

    rng = np.random.default_rng(44540)
    n_samples, n_sites, n_bins, n_labels, n_own = 2, 40, 4, 2, 3
    T = np.zeros((n_sites, n_samples, n_own, n_own), dtype=np.float64)
    law = np.zeros((n_sites, n_samples, n_own), dtype=np.float64)
    p = np.array([0.5, 0.3, 0.2], dtype=np.float64)
    for t in range(n_sites):
        for s in range(n_samples):
            law[t, s] = p
            stay = 0.65 if t > 0 else 0.0
            T[t, s] = stay * np.eye(n_own) + (1.0 - stay) * np.broadcast_to(p, (n_own, n_own))
    clik = rng.uniform(0.15, 1.0, size=(n_samples, n_sites, 4, n_own))
    seen = rng.random((n_samples, n_sites)) < 0.85
    seen[:, 0] = True
    seen[:, -1] = True
    alt_rows = rng.uniform(0.0, 1.0, size=(n_labels, n_sites))
    gl = rng.uniform(0.05, 1.0, size=(n_samples, n_sites, 3))
    gl /= gl.sum(axis=2, keepdims=True)
    bg = rng.uniform(0.1, 0.9, size=(n_samples, n_sites))
    starts = np.linspace(0, n_sites, n_bins + 1, dtype=np.int64)[:-1]
    stops = np.linspace(0, n_sites, n_bins + 1, dtype=np.int64)[1:]
    weight = np.array([[0.7, 0.6, 0.8, 0.5], [0.5, 0.9, 0.6, 0.7]], dtype=np.float64)

    def chain_ll(mats, logs, init):
        out = np.empty((mats.shape[0], mats.shape[1]), dtype=np.float64)
        for s in range(mats.shape[0]):
            for pair in range(mats.shape[1]):
                v = init[s].copy()
                acc = 0.0
                for b in range(mats.shape[2]):
                    v = v @ mats[s, pair, b].astype(np.float64)
                    acc += logs[s, pair, b]
                out[s, pair] = acc + math.log(max(float(v.sum()), 1e-300))
        return out

    tape_f, init_f = site_tape(
        (T, law, clik), seen, alt_rows, gl, bg, 0.01, starts, stops,
        np.empty((0, 0, 0)), np.full(n_samples, 0.01), np.empty(0), np.zeros(n_samples),
        np.zeros(n_samples, dtype=np.bool_),
    )
    mf, lf = bin_matrices(tape_f, init_f, weight)

    # Reverse contig (time-reversible Markov chain with stationary law p).
    T_rev = T.copy()
    T_rev[1:] = T[1:][::-1]
    tape_r, init_r = site_tape(
        (T_rev, law[::-1].copy(), clik[:, ::-1].copy()),
        seen[:, ::-1].copy(), alt_rows[:, ::-1].copy(), gl[:, ::-1].copy(), bg[:, ::-1].copy(),
        0.01, starts, stops,
        np.empty((0, 0, 0)), np.full(n_samples, 0.01), np.empty(0), np.zeros(n_samples),
        np.zeros(n_samples, dtype=np.bool_),
    )
    mr, lr = bin_matrices(tape_r, init_r, weight[:, ::-1].copy())
    # Float32 bin matrices give ~1e-7 precision; old forward-only carry differed by ~0.15 nats.
    assert_allclose(chain_ll(mf, lf, init_f), chain_ll(mr, lr, init_r), rtol=1e-5, atol=1e-5)

    # Wrong-shape weight raises ValueError.
    with pytest.raises(ValueError, match="weight"):
        bin_matrices(tape_f, init_f, np.ones((n_samples, n_bins + 1)))


def test_a22_b5_b7_read_inputs_empty_noncontiguous_and_build_at():
    """A22-B5 & A22-B7: empty/non-contiguous rows in _operator_inputs and negative bins / bypass in build_at."""
    rng = np.random.default_rng(44550)
    n_samples, n_sites = 5, 24
    counts = rng.integers(0, 5, size=(n_samples, n_sites, 2), dtype=np.int32)
    counts[4] = 40  # sample 4 is deep (bypasses read state)
    positions = np.arange(n_sites, dtype=np.int64) * 200
    params = ReadStateParameters()
    surv = shared_reads.no_survival(params)
    gl = rng.uniform(0.05, 1.0, size=(n_samples, n_sites, 3))
    gl /= gl.sum(axis=2, keepdims=True)
    obs = np.ones((n_samples, n_sites), dtype=np.bool_)
    cohort = np.full((n_samples, n_sites, 2), 0.25, dtype=np.float64)

    def dummy_base(lik, ob, sites, samples, alt_p, bg_f, b0, b1, cfg, **kw):
        ns = samples.stop - samples.start
        nl = alt_p.shape[0] + 1
        return (
            np.zeros((ns, nl * nl, len(b0)), dtype=np.float64),
            np.ones((ns, len(sites)), dtype=np.bool_),
            np.ones((ns, len(sites)), dtype=np.bool_),
        )

    builder = read_inputs.ReadEmissionBuilder(
        dummy_base, counts, positions, surv, np.full(n_samples, 0.01),
        np.full(n_samples, 3.0), cohort, 1, params, unit_batches=True,
    )
    sites = np.arange(n_sites, dtype=np.int64)
    alt_rows = np.vstack([np.zeros((1, n_sites)), np.full((1, n_sites), 0.5)])
    starts = np.array([0, 8, 16], dtype=np.int64)
    stops = np.array([8, 16, 24], dtype=np.int64)

    # A22-B5: empty rows and non-contiguous rows [0, 3].
    empty_op = builder._operator_inputs(
        np.array([], dtype=np.int64), sites, gl[:0], obs[:0], alt_rows, 0.01, starts, stops,
    )
    assert empty_op[0][0].shape[1] == 0

    nc_rows = np.array([0, 3], dtype=np.int64)
    nc_op = builder._operator_inputs(nc_rows, sites, gl[nc_rows], obs[nc_rows], alt_rows, 0.01, starts, stops)
    s0_op = builder._operator_inputs(np.array([0]), sites, gl[[0]], obs[[0]], alt_rows, 0.01, starts, stops)
    s3_op = builder._operator_inputs(np.array([3]), sites, gl[[3]], obs[[3]], alt_rows, 0.01, starts, stops)
    assert_allclose(nc_op[0][2][0], s0_op[0][2][0], rtol=RTOL, atol=ATOL)
    assert_allclose(nc_op[0][2][1], s3_op[0][2][0], rtol=RTOL, atol=ATOL)

    # A22-B7: build_at resolves negative bins before ordering check & attaches bypass=ones on unit batches.
    cfg = PaintingParameters()
    re_neg, _, _ = builder.build_at(
        gl, obs, sites, slice(0, 2), np.zeros((1, n_sites)), np.full(n_sites, 0.5),
        starts, stops, cfg, robustness_epsilon=0.01, site_correlation=0.0, bins=[-2, -1],
    )
    re_pos, _, _ = builder.build_at(
        gl, obs, sites, slice(0, 2), np.zeros((1, n_sites)), np.full(n_sites, 0.5),
        starts, stops, cfg, robustness_epsilon=0.01, site_correlation=0.0, bins=[1, 2],
    )
    assert_allclose(re_neg.read_log, re_pos.read_log, rtol=RTOL, atol=ATOL)
    assert_allclose(re_neg.read, re_pos.read, rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError, match="ascending"):
        builder.build_at(
            gl, obs, sites, slice(0, 2), np.zeros((1, n_sites)), np.full(n_sites, 0.5),
            starts, stops, cfg, robustness_epsilon=0.01, site_correlation=0.0, bins=[-1, -2],
        )
    # Unit batch (sample 4 is deep): bypass must be all-True.
    re_unit, _, _ = builder.build_at(
        gl, obs, sites, slice(4, 5), np.zeros((1, n_sites)), np.full(n_sites, 0.5),
        starts, stops, cfg, robustness_epsilon=0.01, site_correlation=0.0, bins=[-1],
    )
    assert re_unit.bypass is not None and re_unit.bypass.dtype == np.bool_ and bool(re_unit.bypass.all())


def test_a22_p2_unobserved_run_precomposition_exact_equivalence():
    """A22-P2: pre-composed unobserved runs match exact site-by-site matrix product on sparse & empty bins."""
    # 75% missing with an all-unobserved middle bin (bin 1) and trailing unobserved run.
    tape, initial, (T, law, clik, seen, alt_rows, gl, bg, starts, stops) = _synthetic_coherent_problem(
        seed=44560, n_samples=2, n_sites=60, n_bins=5, n_labels=2, n_own=3, obs_prob=0.25, m_f=0.0,
    )
    seen[:, starts[1]:stops[1]] = False  # all-unobserved bin
    seen[:, stops[2] - 5:stops[2]] = False  # trailing unobserved run
    seen[:, starts[3]:starts[3] + 5] = False  # leading unobserved run
    # Build non-foreign tape and compare bin_matrices against direct site-by-site product (weight=1 -> no carry_corr).
    nf_tape, nf_init = site_tape(
        (T, law, clik), seen, alt_rows, gl, bg, 0.01, starts, stops,
        np.empty((0, 0, 0)), np.full(2, 0.01), np.empty(0), np.zeros(2), np.zeros(2, dtype=np.bool_),
    )
    w_one = np.ones((2, 5), dtype=np.float64)
    got_m, got_l = bin_matrices(nf_tape, nf_init, w_one)
    # Exact site-by-site reference product for weight == 1.0 (every bin is pure product of T_t * diag(f_t)).
    t_starts, t_stops, pair_i, pair_j, codes, _alt, transition, _law, _bypass, factors = nf_tape
    for s in range(2):
        for p_idx in range(len(pair_i)):
            x, y = int(pair_i[p_idx]), int(pair_j[p_idx])
            repeated = x == y
            for b in range(5):
                cur = np.eye(3, dtype=np.float64)
                for t in range(int(t_starts[b]), int(t_stops[b])):
                    if codes.size:
                        code = int(codes[t, x])
                        tbl = ALLELE_FACTOR_ROWS - 1 if repeated and code == 2 else 4 * code + int(codes[t, y])
                    else:
                        tbl = p_idx
                    f_t = factors[s, t, tbl]
                    cur = cur @ (transition[t, s] * f_t[None, :])
                norm = float(np.max(cur))
                ref_l = math.log(norm) if norm > 0.0 else 0.0
                ref_m = cur / norm if norm > 0.0 else cur
                assert_allclose(got_l[s, p_idx, b], ref_l, rtol=RTOL, atol=ATOL)
                assert_allclose(got_m[s, p_idx, b].astype(np.float64), ref_m, rtol=1e-6, atol=1e-6)


# ------------------------------------------------------------------ A23-B2, A23-B8, A23-P6, A23-S2, A23-S3, A27-16


def test_a23_b2_headroom_fallback_and_table_cache_accounting(monkeypatch):
    """A23-B2: pressure-less fallback covers cache+batch+table and table_bytes shrinks planned cache growth."""
    monkeypatch.setattr(painting_headroom, "memory_pressure", lambda: None)
    monkeypatch.setattr(painting_headroom, "current_governor", lambda: None)
    monkeypatch.setattr(painting_headroom, "thread_budget", lambda: None)
    monkeypatch.setattr(painting_headroom, "current_settings", lambda: None)

    headroom, _ = painting_headroom._compute_headroom(8, 0, 0, 0)
    assert headroom == READ_STATE_CACHE_BYTES + READ_STATE_BATCH_BYTES + READ_TABLE_CACHE_BYTES

    # With parts >= 16 GiB, headroom must NOT collapse to 0 (fit_batch > 1).
    def make_builder(table_bytes):
        return SimpleNamespace(
            minor=1,
            cache_bytes=READ_STATE_CACHE_BYTES,
            cache_statistics=lambda: {"bytes": 0, "table_bytes": table_bytes},
            fit_bytes=lambda sel, lab, cnt: 1024,
            sample_bytes=lambda sel, lab, cnt, extra, search=True: 2048,
        )

    states = SimpleNamespace(n_states=4, anchored=np.array([True, True, True, False]), n_sites=200_000)
    bins = SimpleNamespace(n_bins=1000)
    selected = np.arange(200_000, dtype=np.int64)
    fb, db, fits, _, reuse, planned_cold = painting_compute._size_read_batches(
        make_builder(0), selected, states, bins, 80, 8, 1, 1 << 30, headroom,
    )
    assert fb == 8 and db == 8 and fits and reuse
    _, _, _, _, _, planned_warm = painting_compute._size_read_batches(
        make_builder(READ_TABLE_CACHE_BYTES), selected, states, bins, 80, 8, 1, 1 << 30, headroom,
    )
    assert planned_warm == planned_cold - READ_TABLE_CACHE_BYTES

    # Tight headroom where retained + fit_work fits, even though subtracting the full optional parts cache
    # would leave < 0: _size_read_batches must trim the optional cache reserve to keep fits=True.
    tight_builder = SimpleNamespace(
        minor=1,
        cache_bytes=READ_STATE_CACHE_BYTES,
        cache_statistics=lambda: {"bytes": 0, "table_bytes": 0},
        fit_bytes=lambda sel, lab, cnt: 50 << 20,       # 80 * 50 MiB = 4 GiB retained
        sample_bytes=lambda sel, lab, cnt, extra, search=True: 256 << 20,
    )
    fb_t, _, fits_t, _, _, _ = painting_compute._size_read_batches(
        tight_builder, selected, states, bins, 80, 8, 1, 1 << 30, 8 << 30,
    )
    assert fits_t and fb_t >= 4


def test_a23_b8_calibration_records_upfront_validation(tmp_path, monkeypatch):
    """A23-B8: calibration_records.expected validates (product, contig, fold, divisor) before bound_upstream."""
    store = CheckpointStore(str(tmp_path))
    manifest = {"contigs": ["c1"], "analysis": {"included": ["c1"], "excluded": []}}
    called = []
    monkeypatch.setattr(painting_records, "bound_upstream", lambda *a, **k: called.append(a))

    for kw in (
        dict(product="bogus"),
        dict(product="read_setup", contig=None),
        dict(product="read_setup", contig="missing"),
        dict(product="calibration", contig="c1"),
        dict(product="outlier", contig="c1"),
        dict(product="reference_fold", contig="c1", fold=None),
        dict(product="divisor_fit", contig="c1", fold=0, divisor=None),
    ):
        with pytest.raises(InputError):
            calibration_records.expected(store, manifest, **kw)
    assert called == []


def test_a23_s2_a23_s3_a27_16_closures_and_library_groups(monkeypatch):
    """A23-S2, A23-S3, A27-16: read_setup library fast-path, trimmed code closures, and lean repaint_records."""
    # A23-S2: published_groups uses read_setup["library"] directly without _correlation_curves/_two_means.
    monkeypatch.setattr(
        read_library_records, "_correlation_curves",
        lambda *a, **k: pytest.fail("should not recompute correlation curves when read_setup is provided"),
    )
    monkeypatch.setattr(
        read_library_records, "_two_means",
        lambda *a, **k: pytest.fail("should not recompute two-means when read_setup is provided"),
    )
    groups = read_library_records.published_groups(
        None, None, [2, 3], ReadStateParameters(),
        read_setup={"library": np.array([1, 0, 1, 0, 1], dtype=np.int64)},
    )
    assert groups == [(1, 3), (0, 2, 4)]

    # A23-S3: painting closure excludes unrelated contamination/calibration/observation_fit modules;
    # calibration_tasks closure excludes stages.painting.compute.
    assert not hasattr(painting_records, "reference_key")
    paint_closure = set(dependency_closure(("stages.painting.tasks", "stages.painting.records")))
    assert "haplotype_reconstruction.science.painting.contamination" not in paint_closure
    assert "haplotype_reconstruction.science.painting.calibration" not in paint_closure
    assert "haplotype_reconstruction.science.painting.observation_fit" not in paint_closure

    cal_closure = set(dependency_closure(("stages.painting.calibration_tasks",)))
    assert "haplotype_reconstruction.stages.painting.compute" not in cal_closure

    # A27-16: repaint_records closure excludes compute, tasks, and repaint; repaint re-exports all symbols.
    rr_closure = set(dependency_closure(("stages.painting.repaint_records",)))
    for heavy in (
        "haplotype_reconstruction.stages.painting.compute",
        "haplotype_reconstruction.stages.painting.tasks",
        "haplotype_reconstruction.stages.painting.repaint",
    ):
        assert heavy not in rr_closure
    for name in ("REFIT_REFERENCE", "SCHEMA", "derivation", "expected", "result_reader"):
        assert getattr(painting_repaint, name) is getattr(repaint_records, name)


# --------------------------------------------------------------------------- A36-11


def test_a36_11_streamed_cells_matches_materialized_observation_fit(monkeypatch):
    """A36-11: StreamedCells matches materialized Cells across every observation_fit.fit output field."""
    from tests.methods.painting.test_p4_pooled_fine_blocks import _assert_fits_equivalent, _make_shard

    rng = np.random.default_rng(44570)
    c1_pos = np.arange(0, 1_500_000, 20_000, dtype=np.int64) + 12_000
    c2_pos = np.arange(0, 1_100_000, 25_000, dtype=np.int64) + 50_000
    shards = {
        "c1": _make_shard(rng, [c1_pos, c1_pos[1:], [], c1_pos[:-1]]),
        "c_empty": _make_shard(rng, [[], [], [], []]),
        "c2": _make_shard(rng, [c2_pos, c2_pos[::2], [], c2_pos[1:]]),
    }

    def fake_stored(store, manifest, product, contig=None, *, fold=None, fields=None):
        shard = shards[contig]
        return {k: shard[k] for k in fields}

    monkeypatch.setattr(calibration_tasks, "_stored", fake_stored)
    order = ("c1", "c_empty", "c2")
    mat_cells, _ = calibration_tasks._pooled_cells(None, {}, order, stream_threshold_bytes=1 << 30)
    str_cells, _ = calibration_tasks._pooled_cells(None, {}, order, stream_threshold_bytes=0)
    assert isinstance(mat_cells, observation_fit.Cells)
    assert isinstance(str_cells, observation_fit.StreamedCells)

    fit_mat = observation_fit.fit(mat_cells, 0.01)
    fit_str = observation_fit.fit(str_cells, 0.01)
    _assert_fits_equivalent(fit_str, fit_mat)
    assert_allclose(fit_str["sample_rate_profile"], fit_mat["sample_rate_profile"], rtol=RTOL, atol=ATOL)
    for key in ("d", "epsilon"):
        if fit_mat["boundary_profile"][key] is None:
            assert fit_str["boundary_profile"][key] is None
        else:
            assert_allclose(fit_str["boundary_profile"][key], fit_mat["boundary_profile"][key], rtol=RTOL, atol=ATOL)


# ------------------------------------------------------------------- A39-09, A39-10, A39-17, A38-D08/D09, A35-09


def test_a39_09_10_17_contamination_calibration_and_dead_code():
    """A39-09/10/17 + A38-D08/D09: overflow-safe SoftSites, empty/zero-law guards, correlation<=1, dead removals."""
    # A39-09: depth >= 1.9e8 overflows naive (bins*span + alt)*span + depth.
    big_depth = np.array([300_000_000, 300_000_000, 250_000_000], dtype=np.int64)
    big_alt = np.array([150_000_000, 150_000_000, 125_000_000], dtype=np.int64)
    bins = np.array([0, 0, 1], dtype=np.int64)
    law = np.array([[0.25, 0.5, 0.25], [0.25, 0.5, 0.25], [0.5, 0.25, 0.25]], dtype=np.float64)
    soft = painting_contamination.SoftSites(bins, big_alt, big_depth, law)
    u_bins, u_alt, u_depth, inv = soft._reads
    assert len(u_bins) == 2
    assert_array_equal(inv, [0, 0, 1])

    # Empty SoftSites._reads does not crash.
    empty = painting_contamination.SoftSites.empty()
    assert len(empty._reads[0]) == 0

    # A39-10: zero-weight law row produces finite likelihood without ZeroDivisionError or NaN.
    zero_law = painting_contamination.SoftSites(
        np.array([0, 1], dtype=np.int64),
        np.array([2, 1], dtype=np.int64),
        np.array([4, 4], dtype=np.int64),
        np.array([[0.0, 0.0, 0.0], [0.3, 0.4, 0.3]], dtype=np.float64),
    )
    ll = zero_law.log_likelihood(np.full((3, painting_contamination.Q_BINS), 0.25))
    assert math.isfinite(ll)

    # A39-17: reference_sites <= 1 returns 0.0 instead of ZeroDivisionError.
    assert painting_calibration.correlation(2.0, reference_sites=1) == 0.0
    assert painting_calibration.correlation(2.0, reference_sites=0) == 0.0

    # Dead code removed (A22-S1, A22-S2, A38-D09).
    assert not hasattr(painting_calibration, "predictive_score")
    assert not hasattr(painting_fidelity, "mass_objective")
    assert not hasattr(read_chain, "_sum_stage_x")
    assert not hasattr(read_chain, "_transposed_parts_x")
    assert not hasattr(read_chain, "_transposed_sum_x")
    assert not hasattr(painting_continuity, "_add_transposition_gains")


def test_a35_09_progress_uses_sibling_partial_file_and_cleans_up(tmp_path):
    """A35-09: _Progress writes to sibling .<tag>.partial, never bloats main .ckpt, and cleans up on remove()."""
    main_path = tmp_path / "c1.ckpt"
    main_file = CheckpointFile(main_path, kind="contig", name="c1")
    prog = evidence_windows._Progress(main_file, "abc1234567890def_id", tag="painting")
    prog.save("c0/model", {"value": 42})
    partial_path = tmp_path / "c1.ckpt.painting.abc1234567890def.partial"
    assert partial_path.exists()
    assert not main_path.exists()
    assert evidence_windows._Progress(main_file, "abc1234567890def_id", tag="painting").load("c0/model") == {
        "value": 42
    }
    prog.remove()
    assert not partial_path.exists()


# ------------------------------------------- A24-07/C11, A24-10, A24-11, A24-12, A24-13, A24-14, A24-16, A24-17


def test_a24_07_and_a24_12_bin_dsu_rank_c11_and_constants():
    """A24-07/C11: active-only DSU excludes ultra-low-exposure inactive edges; A24-12 keeps 14 and 1.0."""
    # A24-12 falsified in PROTO-SWEEP: keep YIELD_EM_ITERS == 14 and YIELD_PRIOR_ALPHA == 1.0.
    assert refit_params.YIELD_EM_ITERS == 14
    assert refit_params.YIELD_PRIOR_ALPHA == 1.0

    # C11 / A24-07: an inactive founder (H <= 1e-9, so all incident edges have e <= 2e-9 reads) must NOT
    # spuriously anchor active unidentifiable bipartite pair {0, 1}.
    valid_a = np.array([0, 0], dtype=np.int64)
    valid_c = np.array([1, 2], dtype=np.int64)
    active = np.array([True, True, False], dtype=np.bool_)
    iso = np.zeros(3, dtype=np.bool_)
    rank = refit_yl._bin_dsu_rank(3, 2, valid_a, valid_c, active, iso)
    assert rank == 1
    assert_array_equal(iso, [True, True, False])

    # Adding an active self-loop (0, 0) DOES anchor {0, 1} (rank 2, iso all False).
    rank_anc = refit_yl._bin_dsu_rank(
        3, 2, np.array([0, 0], dtype=np.int64), np.array([1, 0], dtype=np.int64), active, iso,
    )
    assert rank_anc == 2
    assert_array_equal(iso, [False, False, False])


def test_a24_10_fill_release_uses_cohort_alt_prior():
    """A24-10: fill release uses cohort_alt prior consistently with fill step and is 0/1-swap equivariant."""
    calls = np.array([[-1]], dtype=np.int8)
    tracks = np.zeros((2, 2, 1), dtype=np.int16)
    # Two homozygous carriers with modest ALT likelihood log-odds ~ 4.0 nats (below release_log_odds = 6.0 alone,
    # above 6.0 with cohort_alt = 0.99 prior +4.595 nats -> 8.595 >= 6.0).
    p_alt = math.exp(2.0) / (1.0 + math.exp(2.0))
    gl = np.tile([1.0 - p_alt, 0.05, p_alt], (2, 1, 1))
    obs = np.ones((2, 1), dtype=np.bool_)
    cols = np.array([0], dtype=np.int64)
    thr = np.array([np.inf] + [3.0] * 6, dtype=np.float64)

    out_flat = refit_core.refit_alleles(
        calls, tracks[:, 0], tracks[:, 1], gl, obs, cols,
        thresholds=thr, release_log_odds=6.0, cohort_alt=np.array([0.5]),
        coordinate_sweeps=3, min_supporters=2,
    )[0]
    assert_array_equal(out_flat, [[-1]])  # 4.0 < 6.0 withheld under flat prior

    out_skew = refit_core.refit_alleles(
        calls, tracks[:, 0], tracks[:, 1], gl, obs, cols,
        thresholds=thr, release_log_odds=6.0, cohort_alt=np.array([0.99]),
        coordinate_sweeps=3, min_supporters=2,
    )[0]
    assert_array_equal(out_skew, [[1]])  # 4.0 + log(99) >= 6.0 released!

    # 0/1 swap equivariance: swap GLs and cohort_alt -> 0.01 releases allele 0.
    out_swap = refit_core.refit_alleles(
        calls, tracks[:, 0], tracks[:, 1], gl[..., ::-1].copy(), obs, cols,
        thresholds=thr, release_log_odds=6.0, cohort_alt=np.array([0.01]),
        coordinate_sweeps=3, min_supporters=2,
    )[0]
    assert_array_equal(out_swap, [[0]])


def test_a24_11_weights_clamp_refit_records_contig_and_chunk_plan(tmp_path):
    """A24-11: float32 mass <= 1.0 clamp, refit result_reader contig=None InputError, _chunk_plan gap/empty split."""
    # (a) 3 * float32(1/3) = 1.0000000298 must be clamped to 1.0 in both _carrier_bin_masses and _held_out_kernel.
    third = np.float32(1.0 / 3.0)
    ps = refit_weights._frozen(np.array([[[[0, 0], [0, 1], [0, 2]]]], dtype=np.uint8), np.uint8)
    pm = refit_weights._frozen(np.array([[[third, third, third]]], dtype=np.float32), np.float32)
    car = refit_weights._frozen(np.array([[[0, 0]]], dtype=np.int64), np.int64)
    bin_m = refit_weights._carrier_bin_masses(ps, pm, car)
    assert float(bin_m.max()) <= 1.0
    held_m = refit_weights._held_out_kernel(
        refit_weights._frozen(np.full((1, 1, 3), 1.0 / 3.0), np.float64),
        refit_weights._frozen(np.array([[False]]), np.bool_),
        refit_weights._frozen(np.full((4, 1), 0.5), np.float64),
        refit_weights._frozen(np.array([0.5]), np.float64),
        refit_weights._frozen(np.array([0], dtype=np.int64), np.int64),
        refit_weights._frozen(np.array([[1.0]]), np.float64),
        ps, pm, car, 1e-6,
    )
    assert float(held_m.max()) <= 1.0

    # (b) refit_records.result_reader(..., product="refit", contig=None) raises InputError.
    store = CheckpointStore(str(tmp_path))
    manifest = {"contigs": ["c1"]}
    with pytest.raises(InputError):
        refit_records.result_reader(store, manifest, product="refit", contig=None)

    # (c) _chunk_plan splits long unselected gap between windows and skips empty windows cleanly.
    selected = np.array([10, 11, 2000, 2001], dtype=np.int64)
    bins = SimpleNamespace(
        n_bins=3,
        starts=np.array([0, 2, 2], dtype=np.int64),
        stops=np.array([2, 2, 4], dtype=np.int64),  # bin 1 is empty!
        window_index=np.array([0, 1, 2], dtype=np.int64),
    )
    comp = SimpleNamespace(bins=bins, states=SimpleNamespace(site_indices=selected))
    # target = chunk_bytes // (120 * 1) = 100 sites
    plan = refit_run._chunk_plan(2020, 1, comp, gl_route=True, chunk_bytes=120 * 100)
    # Contiguous full coverage [0, 2020) with no empty chunks and no unselected chunk > 100 sites.
    assert plan[0][0] == 0 and plan[-1][1] == 2020
    for idx, (c0, c1, b0, b1, _s0, _s1) in enumerate(plan):
        assert c1 > c0
        if idx > 0:
            assert c0 == plan[idx - 1][1]
        if b1 == b0:
            assert c1 - c0 <= 100
    assert len(plan) >= 20  # 1,988-site gap between col 12 and col 2000 was split!


def test_a24_13_14_16_17_refit_perf_and_nonfinite_equivalence():
    """A24-13 BLAS _shares, A24-14 lazy rr EM, A24-16 fused depth scan, and A24-17 unified non-finite conflicts."""
    # A24-13: _shares matches direct reference gradient/Hessian and converges cleanly on S=4096.
    rng = np.random.default_rng(44580)
    table = rng.normal(0.0, 2.0, size=(4200, 6))
    table[:, 0] += 3.0
    share, total, steps, kkt, capped = refit_miss._shares(table)
    assert not capped and kkt < 1e-10 and abs(float(share.sum()) - 1.0) < 1e-12
    weights, top, _ = refit_miss._group_weights(table, np.arange(6, dtype=np.int64))
    ref_ll = float(np.sum(top) + np.sum(np.log(weights @ share)))
    assert_allclose(total, ref_ll, rtol=RTOL, atol=ATOL)

    # A24-14 + A24-16: lazy estimate_component_yields + fused return_depth matches dense counts path bit-identically.
    n_samples, n_sites, K = 24, 120, 4
    counts = rng.poisson(10.0, size=(n_samples, n_sites, 2)).astype(np.int32)
    x0 = rng.integers(0, K, size=(n_samples, 3), dtype=np.int64)
    x1 = rng.integers(0, K, size=(n_samples, 3), dtype=np.int64)
    # Depress founder 0 across sites 40..60 (bin 1).
    mask0 = (x0[:, 1] == 0) | (x1[:, 1] == 0)
    counts[mask0, 40:60, :] = rng.poisson(2.0, size=(int(mask0.sum()), 20, 2)).astype(np.int32)
    excl = np.zeros(n_samples, dtype=np.bool_)
    positions = np.arange(n_sites, dtype=np.int64) * 100
    bin_edges = np.array([0, 4000, 8000, 12000], dtype=np.int64)
    site_idx = np.arange(n_sites, dtype=np.int64)

    mu1, sdp1, den1 = refit_yl.contig_depth_profile(counts, excl)
    mu2, sdp2, den2, depth_cache = refit_yl.contig_depth_profile(counts, excl, return_depth=True)
    assert depth_cache is not None and depth_cache.dtype == np.int32
    assert_allclose(mu1, mu2, rtol=RTOL, atol=ATOL)
    assert_array_equal(sdp1, sdp2)
    est_counts = refit_yl.estimate_component_yields(
        counts, site_idx, positions, x0, x1, bin_edges, excl, K, mu1, sdp1, den1,
    )
    est_depth = refit_yl.estimate_component_yields(
        counts, site_idx, positions, x0, x1, bin_edges, excl, K, mu2, sdp2, den2, depth=depth_cache,
    )
    assert len(est_counts.active_sites) > 0
    assert_array_equal(est_counts.active_sites, est_depth.active_sites)
    assert_allclose(est_counts.rho_loss, est_depth.rho_loss, rtol=RTOL, atol=ATOL)
    assert_allclose(est_counts.pval, est_depth.pval, rtol=RTOL, atol=ATOL)

    # A24-17: non-finite (zero likelihood) tied conflicting flips & swaps work cleanly and symmetrically.
    calls = np.zeros((2, 1), dtype=np.int8)
    tracks = np.tile([[[0], [1]]], (4, 1, 1))
    gl_zero = np.tile([0.0, 1.0, 0.0], (4, 1, 1))
    obs = np.ones((4, 1), dtype=np.bool_)
    for rev in (False, True):
        out_nf = refit_core.refit_alleles(
            calls, tracks[:, 0], tracks[:, 1], gl_zero, obs, np.array([0], dtype=np.int64),
            thresholds=np.array([np.inf] + [1.0] * 6), release_log_odds=0.0,
            cohort_alt=np.array([0.5]), coordinate_sweeps=3, min_supporters=2, reverse=rev,
        )[0]
        assert_array_equal(out_nf, [[-1], [-1]])


def test_a35_06_a24_20_refit_stage_tasks_and_records(tmp_path):
    """A35-06 & A24-20: bounded refit ResourceRequests and deduplicated deployed_read_model."""
    assert hasattr(refit_records, "deployed_read_model")
    assert not hasattr(refit_tasks, "_read_model")
    context = SimpleNamespace(root=str(tmp_path), resolved=None, ties=TieSettings(), cores=32, manifest=None)
    h_task = refit_tasks.histogram_task(TaskKey("refit_histogram", "contig", "c1"), context)
    assert h_task.resources.min_cores == 1 and h_task.resources.max_cores == 8
    mf_task = refit_tasks.miss_fit_task(TaskKey("miss_fit", "run", "run"), context)
    assert mf_task.resources.min_cores == 1 and mf_task.resources.max_cores == 16
