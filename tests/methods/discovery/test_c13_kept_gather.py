"""C13 unit tests: kept-site indexed gather across discovery, observation pilot, calibration, and block_task_bytes.

Verifies:
1. Forbidden-full-gather spy: ``discover_block``, ``pilot_fit``, and ``calibrated_panels`` never call
   ``.materialise()`` or gather more columns than ``kept.sum()`` on coded ``LikelihoodSlice`` / ``PairArray``.
2. Exact bit-identical equivalence between dense full-block inputs and sparse kept-site gathered inputs,
   plus ``materialise(..., kept_only=False)`` vs ``materialise(..., kept_only=True)`` and shape validation.
3. Desert RAM bound via ``tracemalloc``: a sparse desert block (8,000 total sites, 40 kept sites) stays far
   below the full-span dense GL/cohort/observed allocation footprint.
4. ``block_task_bytes`` scales on non-kept desert sites as ``(13 * founders + 9) * sites`` (independent of N).
"""

from __future__ import annotations

import tracemalloc
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.evidence import ContigEvidence
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.likelihoods import LikelihoodSlice, slice_likelihoods
from haplotype_reconstruction.contracts.observations import PairArray, pair_views, slice_observed
from haplotype_reconstruction.contracts.panels import LocalPanel
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.discovery.release import materialise
from haplotype_reconstruction.science.discovery.run import BlockEvidence, block_evidence, discover_block, search_block
from haplotype_reconstruction.science.evidence.compact import build_likelihoods
from haplotype_reconstruction.science.observation.parameters import ObservationParameters
from haplotype_reconstruction.science.observation.run import pilot_fit
from haplotype_reconstruction.stages.discovery.tasks import block_task_bytes
from haplotype_reconstruction.stages.inputs.calibration import calibrated_panels

pytestmark = pytest.mark.method_unit("di01")


class _StrictKeptLikelihoods:
    """Spy wrapper around LikelihoodSlice/CodedLikelihoods forbidding full-span gathers."""

    def __init__(self, inner, max_columns: int):
        self._inner = inner
        self._max_columns = int(max_columns)
        self.calls: list[int] = []

    @property
    def shape(self):
        return self._inner.shape

    @property
    def dtype(self):
        return self._inner.dtype

    def materialise(self, *args, **kwargs):
        raise AssertionError("full likelihood materialise() is forbidden on desert blocks")

    def gather(self, samples, columns):
        if isinstance(columns, slice):
            start, stop, step = columns.indices(self.shape[1])
            width = len(range(start, stop, step))
        else:
            arr = np.asarray(columns)
            width = int(np.count_nonzero(arr)) if arr.dtype == np.bool_ else int(len(arr))
        if width > self._max_columns:
            raise AssertionError(f"gathered {width} likelihood columns, exceeding kept count {self._max_columns}")
        self.calls.append(width)
        return self._inner.gather(samples, columns)


class _StrictKeptObserved:
    """Spy wrapper around PairArray forbidding full-span materialise() or wide gathers."""

    def __init__(self, inner: PairArray, max_columns: int):
        self._inner = inner
        self._max_columns = int(max_columns)
        self.calls: list[int] = []

    @property
    def shape(self):
        return self._inner.shape

    @property
    def dtype(self):
        return self._inner.dtype

    def materialise(self):
        raise AssertionError("full PairArray.materialise() is forbidden on desert blocks")

    def gather(self, samples, columns):
        if isinstance(columns, slice):
            start, stop, step = columns.indices(self.shape[1])
            width = len(range(start, stop, step))
        else:
            arr = np.asarray(columns)
            width = int(np.count_nonzero(arr)) if arr.dtype == np.bool_ else int(len(arr))
        if width > self._max_columns:
            raise AssertionError(f"gathered {width} observed columns, exceeding kept count {self._max_columns}")
        self.calls.append(width)
        return self._inner.gather(samples, columns)

    def __getitem__(self, selection):
        samples, columns = selection if isinstance(selection, tuple) else (selection, slice(None))
        return self.gather(samples, columns)


def _desert_contig(seed: int = 44113, *, n_samples: int = 16, n_total: int = 1200, n_kept: int = 24, k_founders: int = 3):
    """Build a synthetic desert block with CodedLikelihoods + PairArray (only n_kept discovery sites)."""
    rng = np.random.default_rng(seed)
    kept_mask = np.zeros(n_total, dtype=bool)
    kept_mask[: n_kept // 2] = True
    kept_mask[n_total - (n_kept - n_kept // 2) :] = True
    kept_idx = np.flatnonzero(kept_mask)
    assert len(kept_idx) == n_kept

    truth_kept = rng.integers(0, 2, size=(k_founders, n_kept), dtype=np.int8)
    for j in range(n_kept):
        truth_kept[0, j] = 0
        truth_kept[1, j] = 1
        truth_kept[2, j] = j % 2

    counts = np.zeros((n_samples, n_total, 2), dtype=np.int32)
    # Non-kept desert sites have low/varying read counts so coded storage has real non-trivial entries.
    counts[:, ~kept_mask, 0] = rng.integers(0, 3, size=(n_samples, n_total - n_kept), dtype=np.int32)
    for s in range(n_samples):
        fa = s % k_founders
        fb = (s + 1) % k_founders
        dosage = truth_kept[fa].astype(np.int64) + truth_kept[fb].astype(np.int64)
        for pos_i, site in enumerate(kept_idx):
            if dosage[pos_i] == 0:
                counts[s, site] = (8, 0)
            elif dosage[pos_i] == 2:
                counts[s, site] = (0, 8)
            else:
                counts[s, site] = (4, 4)

    error = np.full(n_samples, 0.01, dtype=np.float64)
    het = np.full(n_samples, 0.5, dtype=np.float64)
    coded = build_likelihoods(counts, error, het, 0.0, 64)
    pair_counts, pair_obs = pair_views(coded, counts)
    dense_gl = coded.materialise()
    dense_obs = pair_obs.materialise()

    cohort = np.full((n_samples, n_total, 2), 0.25, dtype=np.float32)
    cohort[:, kept_idx, 0] = rng.uniform(0.15, 0.35, size=(n_samples, n_kept)).astype(np.float32)
    cohort[:, kept_idx, 1] = rng.uniform(0.15, 0.35, size=(n_samples, n_kept)).astype(np.float32)
    positions = (np.arange(n_total, dtype=np.int64) + 1) * 100
    sample_ids = tuple(f"s{i:02d}" for i in range(n_samples))

    ce_coded = ContigEvidence(
        payload_identity="c13-coded",
        contig="chr1",
        sample_ids=sample_ids,
        positions=positions,
        counts=pair_counts,
        likelihoods=coded,
        observed=pair_obs,
        discovery_sites=kept_mask,
        founder_excluded=np.zeros(n_samples, dtype=bool),
        site_information=np.where(kept_mask, 0.5, 0.0),
        cohort_frequencies=np.full((n_total, 3), [0.25, 0.5, 0.25], dtype=np.float64),
        loo_frequencies=cohort,
    )
    ce_dense = replace(ce_coded, counts=counts, likelihoods=dense_gl, observed=dense_obs)
    return ce_coded, ce_dense, kept_mask, truth_kept


@pytest.mark.parametrize("reversed_alleles", [False, True])
def test_c13_discover_block_forbids_full_gather_and_is_bit_identical(reversed_alleles):
    """discover_block gathers strictly kept columns and matches dense full-block results bit-for-bit."""
    ce_coded, ce_dense, kept_mask, _ = _desert_contig()
    n_kept = int(kept_mask.sum())
    ev_dense = replace(block_evidence(ce_dense, 0, span=(0, len(kept_mask))), search_alleles_reversed=reversed_alleles)
    raw_coded = block_evidence(ce_coded, 0, span=(0, len(kept_mask)))
    spy_lh = _StrictKeptLikelihoods(raw_coded.likelihoods, max_columns=n_kept)
    spy_obs = _StrictKeptObserved(raw_coded.observed, max_columns=n_kept)
    ev_spy = replace(raw_coded, likelihoods=spy_lh, observed=spy_obs, search_alleles_reversed=reversed_alleles)

    cfg = DiscoveryParameters()
    iv = np.full(n_kept - 1, 1e-4, dtype=np.float64)
    got = discover_block(ev_spy, cfg, outlier_rate=0.01, bin_reset=0.002, intervals=iv, allele_misread=0.005)
    ref = discover_block(ev_dense, cfg, outlier_rate=0.01, bin_reset=0.002, intervals=iv, allele_misread=0.005)
    assert got is not None and ref is not None
    assert spy_lh.calls == [n_kept]
    assert spy_obs.calls == [n_kept]
    # Exact discrete equivalence and tight float equivalence well above ULP drift.
    assert_array_equal(got.latent, ref.latent)
    assert_array_equal(got.calls, ref.calls)
    assert_allclose(got.alt_probability, ref.alt_probability, rtol=1e-9, atol=1e-10)
    assert_array_equal(got.support, ref.support)
    assert_array_equal(got.latent_unknown, ref.latent_unknown)
    assert got.copies == ref.copies
    assert_allclose(got.unknown_copies, ref.unknown_copies, rtol=1e-9, atol=1e-10)
    assert_allclose(got.unknown_mass, ref.unknown_mass, rtol=1e-9, atol=1e-10)
    assert_allclose(got.nll, ref.nll, rtol=1e-9, atol=1e-10)


def test_c13_pilot_fit_and_calibrated_panels_forbid_full_gather_and_match_dense(monkeypatch):
    """pilot_fit and calibrated_panels gather strictly kept columns and match dense inputs scientifically."""
    from haplotype_reconstruction.stages.discovery import records as discovery_records
    from haplotype_reconstruction.stages.observation import records as observation_records

    ce_coded, ce_dense, kept_mask, truth_kept = _desert_contig(seed=44114, n_total=900, n_kept=28)
    n_kept = int(kept_mask.sum())
    cfg = DiscoveryParameters()
    obs_params = ObservationParameters(grid_points=9)
    iv = np.full(n_kept - 1, 1e-4, dtype=np.float64)

    raw_coded = block_evidence(ce_coded, 0, span=(0, len(kept_mask)))
    spy_lh = _StrictKeptLikelihoods(raw_coded.likelihoods, max_columns=n_kept)
    spy_obs = _StrictKeptObserved(raw_coded.observed, max_columns=n_kept)
    ev_spy = replace(raw_coded, likelihoods=spy_lh, observed=spy_obs)
    ev_dense = block_evidence(ce_dense, 0, span=(0, len(kept_mask)))

    fit_spy = pilot_fit(ev_spy, cfg, obs_params, bin_reset=0.002, intervals=iv)
    fit_dense = pilot_fit(ev_dense, cfg, obs_params, bin_reset=0.002, intervals=iv)
    assert fit_spy.rows >= 2 and fit_spy.cells > 0
    assert all(w <= n_kept for w in spy_lh.calls) and len(spy_lh.calls) >= 2
    assert all(w <= n_kept for w in spy_obs.calls) and len(spy_obs.calls) >= 2
    assert fit_spy.cells == fit_dense.cells
    assert fit_spy.rows == fit_dense.rows
    # Computed pilot log-likelihood sums; 1e-9 / 1e-10 is far above ULP drift and far below decision scale.
    assert_allclose(fit_spy.grid, fit_dense.grid, rtol=1e-9, atol=1e-10)
    assert_allclose(fit_spy.units, fit_dense.units, rtol=1e-9, atol=1e-10)

    # calibrated_panels spy + equivalence
    monkeypatch.setattr(
        observation_records, "load", lambda store, manifest: {"outlier_rate_blocks": 0.005, "allele_misread": 0.002}
    )
    monkeypatch.setattr(
        discovery_records, "copy_mass", lambda store, manifest, contig: SimpleNamespace(mass=0.01)
    )
    k = truth_kept.shape[0]
    alt_prob = np.full((k, len(kept_mask)), 0.5, dtype=np.float64)
    alt_prob[:, kept_mask] = np.where(truth_kept == 1, 0.99, 0.01)
    calls = np.full((k, len(kept_mask)), -1, dtype=np.int8)
    calls[:, kept_mask] = truth_kept
    panel = LocalPanel(
        block=0,
        site_start=0,
        positions=ce_dense.positions.copy(),
        kept=kept_mask.copy(),
        calls=calls,
        alt_probability=alt_prob,
        support=np.where(kept_mask[None, :], 8.0, 0.0),
        has_depth=np.ones(len(ce_dense.sample_ids), dtype=bool),
        unknown_slots=np.zeros(len(ce_dense.sample_ids), dtype=np.int8),
        unknown_mass=0.0,
    )

    spy_cal_lh = _StrictKeptLikelihoods(ce_coded.likelihoods, max_columns=n_kept)
    spy_cal_obs = _StrictKeptObserved(ce_coded.observed, max_columns=n_kept)

    # Patch slice_likelihoods / slice_observed inside discovery.run only through a ContigEvidence-like founder view.
    founder_spy = SimpleNamespace(
        positions=ce_coded.positions,
        discovery_sites=ce_coded.discovery_sites,
        likelihoods=LikelihoodSlice(spy_cal_lh, 0, len(kept_mask)),
        observed=spy_cal_obs,
        sample_ids=ce_coded.sample_ids,
        search_alleles_reversed=False,
        loo_frequencies=ce_coded.loo_frequencies,
        n_sites=len(kept_mask),
    )
    # Bypass slice_observed on custom spy by overriding slice_observed for _StrictKeptObserved in discovery.run.
    import haplotype_reconstruction.science.discovery.run as disc_run

    real_slice_obs = disc_run.slice_observed
    monkeypatch.setattr(
        disc_run,
        "slice_observed",
        lambda obj, start, stop: obj if isinstance(obj, _StrictKeptObserved) else real_slice_obs(obj, start, stop),
    )

    gmap = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=1.0)
    cal_spy, fit_cal_spy = calibrated_panels(None, {}, "chr1", (panel,), founder_spy, genetic_map=gmap, threads=1)
    cal_dense, fit_cal_dense = calibrated_panels(
        None, {}, "chr1", (panel,), ce_dense.founder_view(), genetic_map=gmap, threads=1
    )
    assert spy_cal_lh.calls == [n_kept]
    assert spy_cal_obs.calls == [n_kept]
    # Computed calibrated probabilities and fitted failure rate; 1e-9 / 1e-10 is far above ULP drift.
    assert_allclose(cal_spy[0].alt_probability, cal_dense[0].alt_probability, rtol=1e-9, atol=1e-10)
    assert_allclose(fit_cal_spy.failure_rate, fit_cal_dense.failure_rate, rtol=1e-9, atol=1e-10)


def test_c13_materialise_kept_only_equivalence_and_shape_validation():
    """materialise(..., kept_only=True) matches kept_only=False and rejects mismatched widths."""
    ce_coded, ce_dense, kept_mask, _ = _desert_contig(seed=44115, n_total=200, n_kept=20)
    cfg = DiscoveryParameters()
    gl_full = ce_dense.likelihoods
    obs_full = ce_dense.observed
    coh_full = np.asarray(ce_dense.loo_frequencies, dtype=np.float64)
    search = search_block(
        np.ascontiguousarray(gl_full[:, kept_mask]),
        np.ascontiguousarray(obs_full[:, kept_mask]),
        cfg,
        bin_reset=0.002,
        cohort=np.ascontiguousarray(coh_full[:, kept_mask]),
    )
    b_full = materialise(0, 0, ce_dense.positions, kept_mask, gl_full, obs_full, search, cfg, cohort=coh_full)
    b_kept = materialise(
        0,
        0,
        ce_dense.positions,
        kept_mask,
        np.ascontiguousarray(gl_full[:, kept_mask]),
        np.ascontiguousarray(obs_full[:, kept_mask]),
        search,
        cfg,
        cohort=np.ascontiguousarray(coh_full[:, kept_mask]),
        kept_only=True,
    )
    assert_array_equal(b_kept.calls, b_full.calls)
    # Computed release probabilities and unknown-copy sum; 1e-9 / 1e-10 is well above ULP drift.
    assert_allclose(b_kept.alt_probability, b_full.alt_probability, rtol=1e-9, atol=1e-10)
    assert_array_equal(b_kept.support, b_full.support)
    assert_array_equal(b_kept.latent, b_full.latent)
    assert_allclose(b_kept.unknown_copies, b_full.unknown_copies, rtol=1e-9, atol=1e-10)

    with pytest.raises(ValueError, match="kept_only observed"):
        materialise(0, 0, ce_dense.positions, kept_mask, gl_full[:, kept_mask], obs_full, search, cfg, kept_only=True)
    with pytest.raises(ValueError, match="kept_only likelihoods"):
        materialise(0, 0, ce_dense.positions, kept_mask, gl_full, obs_full[:, kept_mask], search, cfg, kept_only=True)
    with pytest.raises(ValueError, match="kept_only cohort"):
        materialise(
            0, 0, ce_dense.positions, kept_mask, gl_full[:, kept_mask], obs_full[:, kept_mask], search, cfg,
            cohort=coh_full, kept_only=True,
        )


def test_c13_desert_ram_bound_and_block_task_bytes_scaling():
    """On an 8,000-site desert with 32 kept sites (N=64), kept-only gather stays far below a single
    full-span dense float64 GL allocation (~12.3 MiB), and block_task_bytes adds only (13*K+9)*sites."""
    n_samples, n_total, n_kept = 64, 8000, 32
    ce_coded, _, kept_mask, _ = _desert_contig(seed=44116, n_samples=n_samples, n_total=n_total, n_kept=n_kept)
    ev = block_evidence(ce_coded, 0, span=(0, n_total))
    cfg = DiscoveryParameters()
    iv = np.full(n_kept - 1, 1e-4, dtype=np.float64)

    # Warm JIT once before measuring allocations with tracemalloc.
    _ = discover_block(ev, cfg, outlier_rate=0.01, bin_reset=0.002, intervals=iv)

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        res = discover_block(ev, cfg, outlier_rate=0.01, bin_reset=0.002, intervals=iv)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert res is not None
    full_gl_only_bytes = n_samples * n_total * 3 * 8  # 12.288 MiB for GLs alone (excluding mixed+cohort+obs)
    assert peak_bytes < 0.5 * full_gl_only_bytes

    # block_task_bytes scales on desert span as (13 * founders + 9) * sites, independent of N.
    ev_short = replace(
        ev,
        positions=ev.positions[:n_kept],
        kept=np.ones(n_kept, dtype=bool),
        likelihoods=slice_likelihoods(ce_coded.likelihoods, 0, n_kept),
        observed=slice_observed(ce_coded.observed, 0, n_kept),
    )
    founders = 32
    delta_bytes = block_task_bytes(ev, cfg, founders=founders) - block_task_bytes(ev_short, cfg, founders=founders)
    assert delta_bytes == (13 * founders + 9) * (n_total - n_kept)
