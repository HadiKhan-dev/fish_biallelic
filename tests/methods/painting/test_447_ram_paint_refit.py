"""v4.47.0 Wave 2b LINEAR-RAM tests (I47-12a) for painting and founder refit.

Covers:
- §4 Row 8: science.refit.miss.iter_posterior_carriers / posterior_carriers / site_profiles streaming and
  stages.refit.tasks.miss_profile_run (read-state and GL routes, oversized reference windows, 0/1 swap,
  founder-row permutation, monkeypatched non-native fallback, and edge cases).
- §4 Row 9: science.painting.observation_fit.collect_cells / iter_cell_chunks (chunk-boundary parity, skipped
  positions/markers allocations, bounded gather windows, 0/1 swap, row permutation, frozen inputs, edge cases).
- §4 Row 11: science.painting.contamination.PaintedLawIndex / donor_cell_block / direct 3D-law contractions and
  stages.painting.contamination.cells_run / run streaming (no law_components, no full-contig counts load,
  single-pass vs multi-chunk parity, 0/1 swap, soft sites, and declared Numba overloads).

Continuous comparisons use rtol=1e-9, atol=1e-10 (AGENTS.md §2.6): well above float64 ULP/summation-order
drift across chunk boundaries and far below any meaningful scientific scale. Discrete outputs compare exactly.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.evidence import ContigEvidence
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.likelihoods import LikelihoodView
from haplotype_reconstruction.contracts.painting import ComponentPainting, Painting, PaintingStates
from haplotype_reconstruction.contracts.panels import ComponentPanel
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.science.evidence.read_model.fit import fixed_model
from haplotype_reconstruction.science.painting import contamination, observation_fit, states as painting_states, transitions
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.refit import miss as refit_miss
from tests.methods.painting import _builders as B
from tests.methods.painting.test_w3h_painting_refit_perf import _coded_evidence_from_dense
from tests.methods.painting.test_w5_painting_refit_scientific import _build_two_contig_store

# Well above float64 ULP / chunk-reduction-order drift, far below any meaningful count, rate, or log-likelihood scale.
RTOL = 1e-9
ATOL = 1e-10


def _build_miss_fixture(
    seed: int = 44701,
    *,
    n_samples: int = 10,
    k_founders: int = 4,
    n_sites: int = 45,
    read_classes: int = 1,
    single_window: bool = False,
    swap_alleles: bool = False,
    row_perm: np.ndarray | None = None,
    include_empty_bin: bool = False,
    include_outside_pos: bool = False,
    include_extra_components: bool = False,
):
    rng = np.random.default_rng(seed)
    if n_samples == 0:
        dense_gl = np.empty((0, n_sites, 3), dtype=np.float64)
        dense_obs = np.empty((0, n_sites), dtype=bool)
        dense_counts = np.empty((0, n_sites, 2), dtype=np.int32)
    else:
        coded, _, obs_view, dense_counts = _coded_evidence_from_dense(rng, n_samples, n_sites)
        dense_gl = coded.materialise()
        dense_obs = obs_view.materialise()
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 250
    alleles = rng.choice([0, 1], size=(k_founders, n_sites)).astype(np.int8)
    alleles[0, 3:7] = -1
    if swap_alleles:
        dense_counts = dense_counts[..., ::-1].copy()
        dense_gl = dense_gl[..., ::-1].copy()
        alleles = np.where(alleles < 0, -1, 1 - alleles).astype(np.int8)
    if row_perm is not None:
        alleles = alleles[row_perm].copy()
        inv_perm = np.empty(k_founders, dtype=np.int64)
        inv_perm[row_perm] = np.arange(k_founders)
    else:
        inv_perm = np.arange(k_founders)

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
    loo = np.clip(rng.uniform(0.15, 0.85, size=n_sites), 0.05, 0.95)
    if swap_alleles:
        loo = 1.0 - loo
    loo_laws = np.broadcast_to(
        np.stack([(1.0 - loo) ** 2, loo ** 2], axis=-1)[None, :, :], (n_samples, n_sites, 2)
    ).astype(np.float64).copy()
    # Keep state ordering canonical (singleton anchored class per founder) and remap decoded paths under row_perm.
    classes = tuple((r,) for r in range(k_founders))
    sel_idx = np.arange(n_sites, dtype=np.int64)
    st_pos = positions.copy()
    states = PaintingStates(
        site_indices=sel_idx,
        positions=st_pos,
        named_alleles=alleles.copy(),
        classes=classes,
        background_frequency=loo.astype(np.float64),
    )
    gmap = ChromosomeGeneticMap("chr1", positions, positions * 1e-8)
    params = PaintingParameters(
        read_classes=read_classes,
        max_bin_sites=5,
        reference_window_max_sites=10,
        reference_window_min_sites=5,
        min_bin_sites=2,
    )
    bins = painting_states.build_bins(st_pos, gmap, params)
    starts = np.asarray(bins.starts, dtype=np.int64)
    stops = np.asarray(bins.stops, dtype=np.int64)
    centers = np.asarray(bins.centers, dtype=np.float64)
    edges = np.asarray(bins.edges, dtype=np.int64)
    w_idx = np.zeros(len(starts), dtype=np.int64) if single_window else np.asarray(bins.window_index, dtype=np.int64)
    if include_empty_bin and len(starts) >= 2:
        mid = len(starts) // 2
        starts = np.insert(starts, mid, starts[mid])
        stops = np.insert(stops, mid, starts[mid])
        centers = np.insert(centers, mid, float(edges[mid]))
        edges = np.insert(edges, mid, edges[mid])
        w_idx = np.insert(w_idx, mid, w_idx[mid])
    if include_outside_pos and len(edges) >= 2:
        edges = edges.copy()
        edges[-1] = st_pos[-3]
    bins = replace(bins, starts=starts, stops=stops, centers=centers, edges=edges, window_index=w_idx)
    n_bins = bins.n_bins
    n_states = states.n_states
    raw_paths = rng.integers(0, k_founders + 1, size=(n_samples, 2, n_bins), dtype=np.int32)
    if n_samples >= 3:
        raw_paths[1, 0, :] = -1  # unnamed track everywhere for sample 1
        raw_paths[2, 1, ::2] = k_founders  # BACKGROUND (unanchored) on alternating bins
    paths = np.where((raw_paths >= 0) & (raw_paths < k_founders), inv_perm[np.clip(raw_paths, 0, k_founders - 1)], raw_paths)
    pair_states = np.zeros((n_samples, n_bins, 4, 2), dtype=np.uint8)
    pair_masses = np.zeros((n_samples, n_bins, 4), dtype=np.float32)
    for n in range(n_samples):
        for b in range(n_bins):
            a, c = int(paths[n, 0, b]), int(paths[n, 1, b])
            if 0 <= a < n_states and 0 <= c < n_states:
                lo_s, hi_s = sorted((a, c))
                pair_states[n, b, 0] = (lo_s, hi_s)
                pair_masses[n, b, 0] = 0.72
            else:
                pair_states[n, b, 0] = (0, 0)
                pair_masses[n, b, 0] = 0.60
            alt_a, alt_c = sorted((int(inv_perm[0]), int(inv_perm[min(1, k_founders - 1)])))
            pair_states[n, b, 1] = (alt_a, alt_c)
            pair_masses[n, b, 1] = 0.18
            pair_states[n, b, 2] = (int(inv_perm[min(2, k_founders - 1)]), k_founders)
            pair_masses[n, b, 2] = 0.05
    eligible = np.ones(n_samples, dtype=bool)
    if n_samples >= 4:
        eligible[3] = False
    trans = transitions.PaintingTransitions(
        n_states,
        np.full(max(0, n_bins - 1), 0.01),
        transitions.destination_law(n_states, 0.05),
        site_correlation=0.2,
    )
    comp = ComponentPainting(
        states=states,
        bins=bins,
        transitions=trans,
        local_keys=np.broadcast_to(np.arange(n_states, dtype=np.int32)[None, :], (n_bins, n_states)).copy(),
        eligible=eligible,
        labels=paths.copy(),
        classes=paths.copy(),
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
    comps: list[ComponentPainting] = [comp]
    if include_extra_components:
        empty_states = PaintingStates(
            site_indices=np.empty(0, dtype=np.int64),
            positions=np.empty(0, dtype=np.int64),
            named_alleles=np.empty((k_founders, 0), dtype=np.int8),
            classes=classes,
            background_frequency=np.empty(0, dtype=np.float64),
        )
        zero_bins = replace(
            bins,
            starts=np.empty(0, dtype=np.int64),
            stops=np.empty(0, dtype=np.int64),
            centers=np.empty(0, dtype=np.float64),
            edges=np.zeros(1, dtype=np.int64),
            window_index=np.empty(0, dtype=np.int64),
        )
        zero_trans = transitions.PaintingTransitions(
            n_states, np.empty(0), transitions.destination_law(n_states, 0.05), site_correlation=0.2
        )
        comps.append(ComponentPainting(
            states=empty_states, bins=zero_bins, transitions=zero_trans,
            local_keys=np.empty((0, n_states), dtype=np.int32), eligible=eligible,
            labels=np.empty((n_samples, 2, 0), dtype=np.int32), classes=np.empty((n_samples, 2, 0), dtype=np.int32),
            status=np.empty((n_samples, 2, 0), dtype=np.uint8), direct=np.empty((n_samples, 2, 0), dtype=bool),
            member_ids=np.empty((n_samples, 2, 0), dtype=np.int32), member_sets=((),),
            switch_counts=np.zeros(n_samples, dtype=np.int64), paths=np.empty((n_samples, 2, 0), dtype=np.int8),
            panel=panel, pair_states=None, pair_masses=None,
        ))
        comps.append(ComponentPainting(
            states=states, bins=zero_bins, transitions=zero_trans,
            local_keys=np.empty((0, n_states), dtype=np.int32), eligible=eligible,
            labels=np.empty((n_samples, 2, 0), dtype=np.int32), classes=np.empty((n_samples, 2, 0), dtype=np.int32),
            status=np.empty((n_samples, 2, 0), dtype=np.uint8), direct=np.empty((n_samples, 2, 0), dtype=bool),
            member_ids=np.empty((n_samples, 2, 0), dtype=np.int32), member_sets=((),),
            switch_counts=np.zeros(n_samples, dtype=np.int64), paths=np.empty((n_samples, 2, 0), dtype=np.int8),
            panel=panel, pair_states=None, pair_masses=None,
        ))

    sample_ids = tuple(f"s{i}" for i in range(n_samples))
    founder_excluded = np.zeros(n_samples, dtype=bool)
    if n_samples >= 5:
        founder_excluded[4] = True
    ev = ContigEvidence(
        contig="chr1",
        sample_ids=sample_ids,
        positions=positions,
        likelihoods=dense_gl,
        observed=dense_obs,
        counts=dense_counts,
        discovery_sites=np.arange(n_sites, dtype=np.int64),
        founder_excluded=founder_excluded,
        site_information=np.ones(n_sites, dtype=np.float64),
        cohort_frequencies=loo.astype(np.float64),
        loo_frequencies=loo_laws,
        payload_identity="i47_12a_miss",
    )
    painting = Painting(
        contig="chr1",
        sample_ids=sample_ids,
        components=tuple(comps),
        label_continuity=(),
        parameters=params,
        robustness_epsilon=0.02,
        allele_misread=0.005,
        emission_divisor=1.0,
        path_divisor=1.0,
    )
    return painting, ev


# --------------------------------------------------------------------------- Row 8: miss.py


@pytest.mark.parametrize("read_classes", [1, 5])
@pytest.mark.parametrize("single_window", [False, True])
def test_row8_posterior_carriers_and_site_profiles_chunk_parity(monkeypatch, read_classes, single_window):
    """Streamed and materialized posterior_carriers + site_profiles match across tiny and huge chunk sizes."""
    painting, ev = _build_miss_fixture(
        seed=44702 + read_classes,
        read_classes=read_classes,
        single_window=single_window,
        include_empty_bin=True,
        include_outside_pos=True,
        include_extra_components=True,
    )
    ref = refit_miss.posterior_carriers(painting, ev, ev.loo_frequencies, chunk_bytes=1 << 30)
    assert len(ref) == 3
    assert ref[1][1].shape == (10, 0)
    # Zero-bin component has all -1 carriers and 0.0 weight.
    assert np.all(ref[2][1] == -1) and np.all(ref[2][2] == -1) and np.all(ref[2][3] == 0.0)

    rm = fixed_model(0.01, len(painting.sample_ids))
    err, het = rm.error_and_heterozygote()
    inv = rm.heterozygote_inverse_concentration
    p2 = Painting(
        contig=painting.contig, sample_ids=painting.sample_ids, components=painting.components[:2],
        label_continuity=(), parameters=painting.parameters, robustness_epsilon=painting.robustness_epsilon,
        allele_misread=painting.allele_misread, emission_divisor=1.0, path_divisor=1.0,
    )
    ref_prof = refit_miss.site_profiles(p2, ref[:2], ev, err, het, inv)

    for budget in (64, 2048, 8192):
        got = refit_miss.posterior_carriers(painting, ev, ev.loo_frequencies, chunk_bytes=budget)
        assert len(got) == len(ref)
        for (rc, rf, rs, rw), (gc, gf, gs, gw) in zip(ref, got, strict=True):
            assert gc.dtype == np.int64 and gf.dtype == np.int64 and gs.dtype == np.int64 and gw.dtype == np.float64
            assert_array_equal(gc, rc)
            assert_array_equal(gf, rf)
            assert_array_equal(gs, rs)
            # Chunk boundaries only partition independent sites/samples; match well above float64 ULP drift.
            assert_allclose(gw, rw, rtol=RTOL, atol=ATOL)

        streams = refit_miss.iter_posterior_carriers(p2, ev, ev.loo_frequencies, chunk_bytes=budget)
        chunks = list(streams[0].iter_chunks())
        if budget == 64:
            assert len(chunks) > 5
            assert all((s1 - s0) == 1 for s0, s1, _, _, _ in chunks)

        monkeypatch.setattr(refit_miss, "_MISS_CARRIER_CHUNK_BYTES", budget)
        got_prof = refit_miss.site_profiles(
            p2, refit_miss.iter_posterior_carriers(p2, ev, ev.loo_frequencies, chunk_bytes=budget),
            ev, err, het, inv,
        )
        assert_array_equal(got_prof.sites, ref_prof.sites)
        assert_array_equal(got_prof.cells, ref_prof.cells)
        for name in refit_miss.PROFILE_TABLES:
            assert_allclose(getattr(got_prof, name), getattr(ref_prof, name), rtol=RTOL, atol=ATOL)


def test_row8_read_state_skips_gl_validation_swap_and_row_perm(monkeypatch):
    """Read-state stream never touches GLs; eager validation holds; swap/row-perm symmetry holds under chunking."""
    painting_rs, ev = _build_miss_fixture(seed=44703, read_classes=5)

    class _NoGL(LikelihoodView):
        shape = ev.likelihoods.shape

        def gather(self, samples, columns):
            raise AssertionError("read-state iter_posterior_carriers must not gather GLs")

    ev_no_gl = ContigEvidence(
        contig=ev.contig, sample_ids=ev.sample_ids, positions=ev.positions, likelihoods=_NoGL(),
        observed=ev.observed, counts=ev.counts, discovery_sites=ev.discovery_sites,
        founder_excluded=ev.founder_excluded, site_information=ev.site_information,
        cohort_frequencies=ev.cohort_frequencies, loo_frequencies=ev.loo_frequencies,
        payload_identity=ev.payload_identity,
    )
    chunks = list(refit_miss.iter_posterior_carriers(painting_rs, ev_no_gl, ev.loo_frequencies, chunk_bytes=2048)[0].iter_chunks())
    assert sum(s1 - s0 for s0, s1, _, _, _ in chunks) == ev.n_sites

    # Eager validation on missing paths / pair_masses / invalid window_index.
    comp = painting_rs.components[0]
    bad_paths = Painting(
        contig="chr1", sample_ids=painting_rs.sample_ids,
        components=(ComponentPainting(**{**comp.__dict__, "paths": None}),),
        label_continuity=(), parameters=painting_rs.parameters, robustness_epsilon=0.01,
        allele_misread=0.0, emission_divisor=1.0, path_divisor=1.0,
    )
    with pytest.raises(InvariantError, match="decoded pair path"):
        refit_miss.iter_posterior_carriers(bad_paths, ev_no_gl, ev.loo_frequencies)

    bad_pm = Painting(
        contig="chr1", sample_ids=painting_rs.sample_ids,
        components=(ComponentPainting(**{**comp.__dict__, "pair_masses": None}),),
        label_continuity=(), parameters=painting_rs.parameters, robustness_epsilon=0.01,
        allele_misread=0.0, emission_divisor=1.0, path_divisor=1.0,
    )
    with pytest.raises(InvariantError, match="pair masses"):
        refit_miss.iter_posterior_carriers(bad_pm, ev_no_gl, ev.loo_frequencies)

    # 0/1 swap & founder-row permutation on GL route under tight chunking.
    p_fwd, e_fwd = _build_miss_fixture(seed=44704, read_classes=1, single_window=False)
    p_swp, e_swp = _build_miss_fixture(seed=44704, read_classes=1, single_window=False, swap_alleles=True)
    perm = np.array([2, 0, 3, 1], dtype=np.int64)
    p_prm, e_prm = _build_miss_fixture(seed=44704, read_classes=1, single_window=False, row_perm=perm)
    rm = fixed_model(0.01, len(p_fwd.sample_ids))
    err, het = rm.error_and_heterozygote()
    monkeypatch.setattr(refit_miss, "_MISS_CARRIER_CHUNK_BYTES", 2048)
    (_, ff, sf, wf), = refit_miss.posterior_carriers(p_fwd, e_fwd, e_fwd.loo_frequencies, chunk_bytes=2048)
    (_, fs, ss, ws), = refit_miss.posterior_carriers(p_swp, e_swp, e_swp.loo_frequencies, chunk_bytes=2048)
    (_, fp, sp, wp), = refit_miss.posterior_carriers(p_prm, e_prm, e_prm.loo_frequencies, chunk_bytes=2048)
    assert_array_equal(fs, ff)
    assert_array_equal(ss, sf)
    assert_allclose(ws, wf, rtol=RTOL, atol=ATOL)
    assert_allclose(wp, wf, rtol=RTOL, atol=ATOL)
    inv_p = np.empty_like(perm)
    inv_p[perm] = np.arange(len(perm))
    assert_array_equal(fp, np.where(ff < 0, -1, inv_p[np.maximum(ff, 0)]))
    assert_array_equal(sp, np.where(sf < 0, -1, inv_p[np.maximum(sf, 0)]))

    pf = refit_miss.site_profiles(
        p_fwd, refit_miss.iter_posterior_carriers(p_fwd, e_fwd, e_fwd.loo_frequencies, chunk_bytes=2048),
        e_fwd, err, het, 0.0,
    )
    ps = refit_miss.site_profiles(
        p_swp, refit_miss.iter_posterior_carriers(p_swp, e_swp, e_swp.loo_frequencies, chunk_bytes=2048),
        e_swp, err, het, 0.0,
    )
    pp = refit_miss.site_profiles(
        p_prm, refit_miss.iter_posterior_carriers(p_prm, e_prm, e_prm.loo_frequencies, chunk_bytes=2048),
        e_prm, err, het, 0.0,
    )
    assert_allclose(ps.ordinary, pf.ordinary, rtol=RTOL, atol=ATOL)
    assert_allclose(ps.misfit, pf.misfit, rtol=RTOL, atol=ATOL)
    assert_allclose(ps.alt_loss, pf.ref_loss, rtol=RTOL, atol=ATOL)
    assert_allclose(ps.ref_to_alt, pf.alt_to_ref, rtol=RTOL, atol=ATOL)
    assert_allclose(ps.alt_deficit, pf.ref_deficit, rtol=RTOL, atol=ATOL)
    for name in refit_miss.PROFILE_TABLES:
        assert_allclose(getattr(pp, name), getattr(pf, name), rtol=RTOL, atol=ATOL)


def test_row8_miss_fallback_and_zero_samples_and_stage_streams(tmp_path: Path, monkeypatch):
    """Non-native carrier_masses fallback streams chunks; zero samples succeed; miss_profile_run streams."""
    import haplotype_reconstruction.science.refit.weights as weights_mod
    from haplotype_reconstruction.stages.painting import calibration_records
    from haplotype_reconstruction.stages.refit import records as refit_records, tasks as refit_tasks
    from haplotype_reconstruction.store.protocol import resume
    from haplotype_reconstruction.store.store import CheckpointStore

    painting, ev = _build_miss_fixture(seed=44705, n_samples=0, n_sites=8, read_classes=1)
    (cols, f0, s0, w0), = refit_miss.posterior_carriers(painting, ev, ev.loo_frequencies, chunk_bytes=128)
    assert len(cols) == 8 and f0.shape == (0, 8) and s0.shape == (0, 8) and w0.shape == (0, 8)

    # Non-native monkeypatch seam with small chunk_bytes.
    painting_ok, ev_ok = _build_miss_fixture(seed=44706, n_samples=4, n_sites=15, read_classes=1)
    with monkeypatch.context() as mp:
        fake_w = np.full((4, 15, 3), 0.42, dtype=np.float64)
        fake_l = np.zeros((4, 2, 15), dtype=np.int16)
        fake_l[2, 1] = -1
        mp.setattr(weights_mod, "carrier_masses", lambda *a, **kw: fake_w)
        mp.setattr(weights_mod, "carrier_labels", lambda *a, **kw: fake_l)
        (_, ff, fs, fw), = refit_miss.posterior_carriers(painting_ok, ev_ok, ev_ok.loo_frequencies, chunk_bytes=256)
        assert np.all(ff[2] == -1) and np.all(fs[2] == -1) and np.all(fw[2] == 0.0)
        assert_allclose(fw[0], 0.42, rtol=RTOL, atol=ATOL)

    # Stage miss_profile_run uses iter_posterior_carriers and never calls materialized posterior_carriers.
    store = CheckpointStore(tmp_path / "run")
    reader = SimpleNamespace(manifest={"sample_ids": list(painting_ok.sample_ids)})
    rm = fixed_model(0.01, len(painting_ok.sample_ids))
    err, het = rm.error_and_heterozygote()
    expected_prof = refit_miss.site_profiles(
        painting_ok, refit_miss.posterior_carriers(painting_ok, ev_ok, ev_ok.loo_frequencies),
        ev_ok, err, het, rm.heterozygote_inverse_concentration,
    )
    monkeypatch.setattr(refit_tasks, "task_inputs", lambda _root: (reader, store))
    monkeypatch.setattr(refit_tasks, "_load_contig_inputs", lambda _r, _s, _c, *, counts: (painting_ok, ev_ok))
    monkeypatch.setattr(refit_records, "expected", lambda _s, _m, *, product, contig: SimpleNamespace(
        key=refit_records.MISS_PROFILE, identity="a" * 64
    ))
    monkeypatch.setattr(refit_records, "deployed_read_model", lambda _s, _m, _c, _n: rm)
    monkeypatch.setattr(calibration_records, "reference_law", lambda _s, _m, _c, loo: loo)
    monkeypatch.setattr(
        refit_miss, "posterior_carriers",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("miss_profile_run must stream via iter_posterior_carriers")),
    )
    monkeypatch.setattr(refit_miss, "_MISS_CARRIER_CHUNK_BYTES", 2048)
    ident = refit_tasks.miss_profile_run(str(tmp_path / "run"), "chr1", resolved=None)
    assert ident == "a" * 64
    payload = resume(store.contig("chr1"), refit_records.MISS_PROFILE, ident).payload
    assert_array_equal(payload["sites"], expected_prof.sites)
    assert_array_equal(payload["cells"], expected_prof.cells)
    for name in refit_miss.PROFILE_TABLES:
        assert_allclose(payload[name], getattr(expected_prof, name), rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- Row 9: observation_fit.py


@pytest.mark.parametrize("with_positions", [False, True])
@pytest.mark.parametrize("obs_prob", [0.0, 0.35, 1.0])
def test_row9_collect_cells_and_iter_chunks_parity_and_bounds(monkeypatch, with_positions, obs_prob):
    """collect_cells & iter_cell_chunks match unchunked exactly, skip omitted buffers, and bound gather windows."""
    rng = np.random.default_rng(44710 + int(with_positions) * 10 + int(obs_prob * 100))
    n_samples, n_sites = 9, 43
    dosage = rng.integers(0, 3, size=(n_samples, n_sites))
    gl, _ = B.likelihoods_from_dosage(rng, dosage, depth=5.0)
    obs = rng.random((n_samples, n_sites)) < obs_prob
    if obs_prob == 0.35:
        obs[4, :] = False  # all-unobserved sample
        obs[:, 10:20] = False  # all-unobserved site span
    own = rng.dirichlet([2.0, 2.0, 2.0], size=(n_samples, n_sites))[..., [0, 2]].astype(np.float32)
    sites = np.arange(n_sites, dtype=np.int64) * 3
    full_gl = np.full((n_samples, int(sites[-1]) + 1, 3), 1.0 / 3.0, dtype=np.float64)
    full_obs = np.zeros((n_samples, int(sites[-1]) + 1), dtype=bool)
    full_gl[:, sites] = gl
    full_obs[:, sites] = obs
    sums = own.astype(np.float64).sum(axis=0)
    positions = (sites * 100 + 7) if with_positions else None

    for arr in (full_gl, full_obs, own, sites, sums):
        arr.flags.writeable = False
    if positions is not None:
        positions.flags.writeable = False

    ref = observation_fit.collect_cells(full_gl, full_obs, sites, own, sums, n_samples, positions=positions, chunk_bytes=1 << 30)
    total_obs = int(ref.offsets[-1])

    orig_go = observation_fit.gather_observed
    orig_gl = observation_fit.gather_likelihoods
    orig_empty = np.empty
    for budget in (128, 1024, 4096):
        max_obs_cells = 0
        max_gl_cells = 0

        def spy_go(source, cols, samples=slice(None)):
            nonlocal max_obs_cells
            res = orig_go(source, cols, samples)
            max_obs_cells = max(max_obs_cells, int(res.size))
            return res

        def spy_gl(source, cols, samples=slice(None)):
            nonlocal max_gl_cells
            res = orig_gl(source, cols, samples)
            max_gl_cells = max(max_gl_cells, int(res.shape[0] * res.shape[1]))
            return res

        def spy_empty(shape, dtype=float, *args, **kwargs):
            dt = np.dtype(dtype)
            if total_obs > 0 and not with_positions and dt == np.int64 and shape == total_obs:
                raise AssertionError("collect_cells allocated cell_positions when positions=None")
            return orig_empty(shape, dtype=dtype, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(observation_fit, "gather_observed", spy_go)
            mp.setattr(observation_fit, "gather_likelihoods", spy_gl)
            mp.setattr(observation_fit.np, "empty", spy_empty)
            for batch in (1, 3, n_samples):
                got = observation_fit.collect_cells(
                    full_gl, full_obs, sites, own, sums, batch, positions=positions, chunk_bytes=budget,
                )
                assert_array_equal(got.offsets, ref.offsets)
                assert_array_equal(got.markers, ref.markers)
                # Identical per-cell arithmetic; rtol/atol guards against float64 ULP drift only.
                assert_allclose(got.coefficients, ref.coefficients, rtol=RTOL, atol=ATOL)
                if with_positions:
                    assert_array_equal(got.positions, ref.positions)
                else:
                    assert got.positions is None
        assert max_obs_cells <= budget
        assert max_gl_cells * observation_fit._COLLECT_SCRATCH_BYTES_PER_CELL <= budget

        # iter_cell_chunks parity.
        slabs = list(observation_fit.iter_cell_chunks(
            full_gl, full_obs, sites, own, sums, 3, positions=positions, chunk_bytes=budget,
        ))
        assert slabs[0][0] == 0 and slabs[-1][1] == n_samples
        coeffs_cat = np.concatenate([c.coefficients for _, _, c in slabs], axis=0)
        marks_cat = np.concatenate([c.markers for _, _, c in slabs], axis=0)
        counts_cat = np.concatenate([np.diff(c.offsets) for _, _, c in slabs], axis=0)
        assert_array_equal(np.r_[0, counts_cat.cumsum()], ref.offsets)
        assert_array_equal(marks_cat, ref.markers)
        assert_allclose(coeffs_cat, ref.coefficients, rtol=RTOL, atol=ATOL)
        if with_positions:
            pos_cat = np.concatenate([c.positions for _, _, c in slabs], axis=0)
            assert_array_equal(pos_cat, ref.positions)
        else:
            assert all(c.positions is None for _, _, c in slabs)

    # include_markers=False omits markers array cleanly.
    no_m = observation_fit.collect_cells(
        full_gl, full_obs, sites, own, sums, 3, positions=positions, include_markers=False, chunk_bytes=1024,
    )
    assert no_m.markers is None
    assert_allclose(no_m.coefficients, ref.coefficients, rtol=RTOL, atol=ATOL)

    declared = set(observation_fit._fit_coefficients.kernel_declaration.overloads)
    compiled = {tuple(sig) for sig in observation_fit._fit_coefficients.signatures}
    assert compiled <= declared
    if total_obs > 0:
        assert compiled


def test_row9_collect_cells_edges_swap_and_row_perm():
    """collect_cells handles empty/singleton inputs, 0/1 REF/ALT swap invariance, and sample-row permutation."""
    empty_s = observation_fit.collect_cells(
        np.empty((0, 5, 3)), np.empty((0, 5), bool), np.arange(5), np.empty((0, 5, 2)), np.zeros((5, 2)), 4,
    )
    assert_array_equal(empty_s.offsets, [0]) and empty_s.coefficients.shape == (0, 4) and empty_s.positions is None
    assert list(observation_fit.iter_cell_chunks(
        np.empty((0, 5, 3)), np.empty((0, 5), bool), np.arange(5), np.empty((0, 5, 2)), np.zeros((5, 2)), 4,
    )) == []

    empty_c = observation_fit.collect_cells(
        np.empty((3, 0, 3)), np.empty((3, 0), bool), np.empty(0, np.int64), np.empty((3, 0, 2)), np.empty((0, 2)), 2,
        positions=np.empty(0, np.int64),
    )
    assert_array_equal(empty_c.offsets, [0, 0, 0, 0]) and empty_c.positions.shape == (0,)

    rng = np.random.default_rng(44719)
    n, h = 6, 25
    gl, obs = B.likelihoods_from_dosage(rng, rng.integers(0, 3, (n, h)), depth=6.0)
    own = rng.dirichlet([1.5, 2.0, 1.5], (n, h))[..., [0, 2]].astype(np.float64)
    sites = np.arange(h, dtype=np.int64)
    sums = own.sum(axis=0)
    pos = sites * 500
    c_fwd = observation_fit.collect_cells(gl, obs, sites, own, sums, 2, positions=pos, chunk_bytes=512)
    c_swp = observation_fit.collect_cells(
        gl[..., ::-1], obs, sites, own[..., ::-1], sums[..., ::-1], 2, positions=pos, chunk_bytes=512,
    )
    assert_array_equal(c_swp.offsets, c_fwd.offsets)
    assert_array_equal(c_swp.markers, c_fwd.markers)
    # K_d and (q0, q1, q2) are 0/1-symmetric; coefficients match up to float64 rounding.
    assert_allclose(c_swp.coefficients, c_fwd.coefficients, rtol=RTOL, atol=ATOL)

    perm = np.array([4, 1, 5, 0, 3, 2], dtype=np.int64)
    c_prm = observation_fit.collect_cells(
        gl[perm], obs[perm], sites, own[perm], sums, 2, positions=pos, chunk_bytes=512,
    )
    for new_i, old_i in enumerate(perm):
        a0, b0 = int(c_fwd.offsets[old_i]), int(c_fwd.offsets[old_i + 1])
        a1, b1 = int(c_prm.offsets[new_i]), int(c_prm.offsets[new_i + 1])
        assert_allclose(c_prm.coefficients[a1:b1], c_fwd.coefficients[a0:b0], rtol=RTOL, atol=ATOL)
        assert_array_equal(c_prm.markers[a1:b1], c_fwd.markers[a0:b0])
        assert_array_equal(c_prm.positions[a1:b1], c_fwd.positions[a0:b0])

    # Single-sample input.
    c1 = observation_fit.collect_cells(gl[:1], obs[:1], sites, own[:1], own[:1].sum(axis=0), 4, chunk_bytes=256)
    assert c1.offsets[1] == int(obs[:1].sum())


# --------------------------------------------------------------------------- Row 11: contamination.py


@pytest.mark.parametrize("reversed_flag", [False, True])
def test_row11_painted_law_index_and_dense_donor_contractions(reversed_flag):
    """PaintedLawIndex.slice and direct 3D-law contractions match painted_genotype_laws + law_components."""
    painting, ev = _build_miss_fixture(seed=44720 + int(reversed_flag), n_samples=11, k_founders=4, n_sites=37)
    positions = np.sort(np.r_[ev.positions, ev.positions + 100])  # interleave unmapped evidence positions
    # Freeze component pair arrays to prove no read-only Numba mismatch.
    comp = painting.components[0]
    comp.pair_states.flags.writeable = False
    comp.pair_masses.flags.writeable = False
    comp.states.named_alleles.flags.writeable = False

    full = contamination.painted_genotype_laws(painting, positions, search_alleles_reversed=reversed_flag)
    idx = contamination.PaintedLawIndex(painting, positions, search_alleles_reversed=reversed_flag)
    for rows in (None, slice(2, 7), range(1, 5), (i for i in [9, 0, 9, 4]), [3], ()):
        if isinstance(rows, type((x for x in ()))):
            mat_rows = [9, 0, 9, 4]
        elif rows is None:
            mat_rows = list(range(11))
        elif isinstance(rows, slice):
            mat_rows = list(range(*rows.indices(11)))
        else:
            mat_rows = list(rows)
        for c0, c1 in ((0, len(positions)), (0, 1), (5, 19), (19, 19), (len(positions) - 4, len(positions))):
            got = idx.slice(rows if not isinstance(rows, type((x for x in ()))) else iter(mat_rows), c0, c1)
            assert_array_equal(got, full[mat_rows, c0:c1])
            assert got.dtype == np.float32

    # Generator passed directly to painted_genotype_laws.
    assert_array_equal(
        contamination.painted_genotype_laws(painting, positions, rows=(i for i in [2, 5]), search_alleles_reversed=reversed_flag),
        full[[2, 5]],
    )
    # 0/1 swap equivariance of PaintedLawIndex.
    full_flip = contamination.PaintedLawIndex(painting, positions, search_alleles_reversed=not reversed_flag).slice()
    assert_array_equal(full_flip, full[..., ::-1])

    # Unsorted component positions + overlapping components match full painted_genotype_laws.
    shuf = np.random.default_rng(44721).permutation(ev.n_sites)
    shuf_states = PaintingStates(
        site_indices=comp.states.site_indices[shuf],
        positions=comp.states.positions[shuf],
        named_alleles=comp.states.named_alleles[:, shuf],
        classes=comp.states.classes,
        background_frequency=comp.states.background_frequency[shuf],
    )
    sb_orig = np.repeat(np.arange(comp.bins.n_bins), np.asarray(comp.bins.stops) - np.asarray(comp.bins.starts))
    # Build 1-site bins preserving each site's original bin mass/state under shuffling.
    n_s = len(shuf)
    shuf_bins = replace(
        comp.bins,
        starts=np.arange(n_s, dtype=np.int64),
        stops=np.arange(1, n_s + 1, dtype=np.int64),
        centers=np.arange(n_s, dtype=np.float64),
        edges=np.arange(n_s + 1, dtype=np.int64),
        window_index=np.zeros(n_s, dtype=np.int64),
    )
    shuf_comp = ComponentPainting(**{
        **comp.__dict__, "states": shuf_states, "bins": shuf_bins,
        "pair_states": comp.pair_states[:, sb_orig[shuf]], "pair_masses": comp.pair_masses[:, sb_orig[shuf]],
    })
    shuf_idx = contamination.PaintedLawIndex(
        Painting(**{**painting.__dict__, "components": (shuf_comp,)}), positions, search_alleles_reversed=reversed_flag,
    )
    assert_array_equal(shuf_idx.slice(slice(None), 3, 27), full[:, 3:27])

    # Direct 3D-law contractions vs legacy law_components triplet.
    rng = np.random.default_rng(44722)
    laws = full
    depth = rng.integers(0, 15, size=laws.shape[:2], dtype=np.int32)
    alt = rng.binomial(depth, 0.4).astype(np.int32)
    comps = contamination.law_components(laws)
    ref_sums = contamination.law_component_sums(comps)
    ref_d_alt, ref_d_ref = contamination.donor_cell_rows(alt, depth, comps, 1, 8)
    ref_p_alt, ref_p_ref = contamination.pooled_donor_cell_rows(alt, depth, comps, ref_sums, 1, 8)
    sel = np.array([0, 4, 10], dtype=np.int64)
    ref_f_alt, ref_f_ref = contamination.donor_cell_rows_for(alt[sel], depth[sel], comps, sel)

    assert_allclose(contamination.law_component_sums(laws), ref_sums, rtol=RTOL, atol=ATOL)
    for budget in (128, 1024, 1 << 30):
        da, dr = contamination.donor_cell_rows(alt, depth, laws, 1, 8, chunk_bytes=budget)
        pa, pr = contamination.pooled_donor_cell_rows(alt, depth, laws, ref_sums, 1, 8, chunk_bytes=budget)
        fa, fr = contamination.donor_cell_rows_for(alt[sel], depth[sel], laws, sel, chunk_bytes=budget)
        ba, br = contamination.donor_cell_block(
            alt[sel], depth[sel], laws[sel], laws, chunk_bytes=budget,
            map_work=lambda fn, items: [fn(x) for x in items], donor_block=3,
        )
        # Chunked BLAS contractions differ from single-block only in float64 summation order.
        assert_allclose(da, ref_d_alt, rtol=RTOL, atol=ATOL)
        assert_allclose(dr, ref_d_ref, rtol=RTOL, atol=ATOL)
        assert_allclose(pa, ref_p_alt, rtol=RTOL, atol=ATOL)
        assert_allclose(pr, ref_p_ref, rtol=RTOL, atol=ATOL)
        assert_allclose(fa, ref_f_alt, rtol=RTOL, atol=ATOL)
        assert_allclose(fr, ref_f_ref, rtol=RTOL, atol=ATOL)
        assert_allclose(ba, ref_f_alt, rtol=RTOL, atol=ATOL)
        assert_allclose(br, ref_f_ref, rtol=RTOL, atol=ATOL)

    # 0/1 swap equivariance of donor_cell_block.
    sa, sr = contamination.donor_cell_block(
        depth[sel] - alt[sel], depth[sel], laws[sel][..., ::-1], laws[..., ::-1], chunk_bytes=256,
    )
    assert_allclose(sa, ref_f_ref[:, :, ::-1, ::-1], rtol=RTOL, atol=ATOL)
    assert_allclose(sr, ref_f_alt[:, :, ::-1, ::-1], rtol=RTOL, atol=ATOL)

    # Declared Numba overloads only.
    declared = set(contamination._genotype_law_kernel.kernel_declaration.overloads)
    compiled = {tuple(sig) for sig in contamination._genotype_law_kernel.signatures}
    assert compiled and compiled <= declared


@pytest.mark.parametrize("team", [1, 4])
def test_row11_stage_contamination_streaming_parity_and_no_law_components(tmp_path: Path, monkeypatch, team):
    """cells_run and run match across single-pass and tiny multi-chunk budgets without law_components or full counts."""
    from haplotype_reconstruction.stages.evidence import records as evidence_records
    from haplotype_reconstruction.stages.painting import (
        contamination as contam_stage,
        contamination_records as contam_records,
        records as painting_records,
    )
    from haplotype_reconstruction.store.protocol import resume

    rng = np.random.default_rng(44730 + team)
    n, length = 12, 500
    named = rng.integers(0, 2, size=(5, length), dtype=np.int8)
    ps = np.zeros((n, 1, 4, 2), dtype=np.uint8)
    pm = np.zeros((n, 1, 4), dtype=np.float32)
    for i in range(n):
        if i == 1:
            ps[i, 0, 0] = [4, 4]
            pm[i, 0, 0] = 0.90  # 10% unnamed mass, clean donor residual
        elif i == 0:
            ps[i, 0, 0] = [0, 1]
            pm[i, 0, 0] = 1.00
        else:
            a, b = sorted((i % 4, (i + 1) % 4))
            ps[i, 0, 0] = [a, b]
            pm[i, 0, 0] = 0.85
            ps[i, 0, 1] = [2, 3]
            pm[i, 0, 1] = 0.10  # split-dosage soft sites
    dos = np.array([named[ps[i, 0, 0, 0]] + named[ps[i, 0, 0, 1]] for i in range(n)])
    p = np.where(dos == 0, 0.002, np.where(dos == 1, 0.5, 0.998))
    # Contaminate sample 0 with 25% of donor 1 so run() exercises the flagged donor scan.
    p_donor = np.where(dos[1] == 0, 0.002, np.where(dos[1] == 1, 0.5, 0.998))
    p[0] = 0.75 * p[0] + 0.25 * p_donor
    depth = rng.integers(6, 16, size=(n, length))
    alt = rng.binomial(depth, p)
    counts = np.stack((depth - alt, alt), axis=-1).astype(np.int32)

    orig_load_arrays = evidence_records.load_arrays
    orig_open_arrays = evidence_records.open_arrays

    def _run_with_budget(subdir: str, budget: int):
        store_dir, store, manifest, ev_ids, pt_ids, _ = _build_two_contig_store(
            tmp_path / subdir, counts=counts, named_alleles=named, pair_states=ps, pair_masses=pm,
            heterozygote=np.full(n, 0.5), error=np.full(n, 0.002), c2_reversed=True, swap_all_alleles=False,
        )
        open_calls = 0

        def guard_load(file, names, *, expected_identity=None, out=None):
            if "counts" in tuple(names):
                raise AssertionError("cells_run/run must stream counts via open_arrays, not load_arrays")
            return orig_load_arrays(file, names, expected_identity=expected_identity, out=out)

        @contextmanager
        def spy_open(file, names, *, expected_identity):
            nonlocal open_calls
            open_calls += 1
            with orig_open_arrays(file, names, expected_identity=expected_identity) as win:
                yield win

        with monkeypatch.context() as mp:
            mp.setattr(evidence_records, "expected", lambda _s, _m, *, product, contig, **_kw: evidence_records.Reader(ev_ids[contig], product))
            mp.setattr(evidence_records, "result_reader", lambda _s, _m, *, product, contig, **_kw: evidence_records.Reader(ev_ids[contig], product))
            mp.setattr(painting_records, "expected", lambda _s, _m, *, product, contig, **_kw: painting_records.Reader(pt_ids[contig], product))
            mp.setattr(painting_records, "result_reader", lambda _s, _m, *, product, contig, **_kw: painting_records.Reader(pt_ids[contig], product))
            mp.setattr(evidence_records, "load_arrays", guard_load)
            mp.setattr(evidence_records, "open_arrays", spy_open)
            mp.setattr(
                contamination, "law_components",
                lambda *a, **kw: (_ for _ in ()).throw(AssertionError("stage must not call law_components")),
            )
            mp.setattr(contamination, "_CONTAM_CHUNK_BYTES", budget)
            contam_records._EXPECTED.clear()
            id1 = contam_stage.cells_run(str(store_dir), "c1", resolved=None, team=team)
            id2 = contam_stage.cells_run(str(store_dir), "c2", resolved=None, team=team)
            dec_id = contam_stage.run(str(store_dir), resolved=None, team=team)
        c1 = resume(store.contig("c1"), contam_records.CELLS, id1).payload
        c2 = resume(store.contig("c2"), contam_records.CELLS, id2).payload
        dec = resume(store.run, contam_records.CONTAMINATION, dec_id).payload
        return c1, c2, dec, open_calls

    ref_c1, ref_c2, ref_dec, ref_opens = _run_with_budget("single", 1 << 30)
    assert bool(ref_dec["flagged"][0]) and int(ref_dec["donor"][0]) == 1
    assert ref_c1["soft_sites"].sum() > 0
    # 2 contigs in cells_run + 2 pooled contigs in run = 4 open_arrays calls (once per contig per stage).
    assert ref_opens == 4

    for label, budget in (("tiny", 256), ("small", 4096)):
        got_c1, got_c2, got_dec, got_opens = _run_with_budget(label, budget)
        assert got_opens == 4
        for ref_c, got_c in ((ref_c1, got_c1), (ref_c2, got_c2)):
            for key in ("soft_sites", "soft_bins", "soft_alt", "soft_depth", "observed_count"):
                assert_array_equal(got_c[key], ref_c[key])
            for key in (
                "population_alt", "population_ref", "soft_law", "pooled_donor_alt", "pooled_donor_ref",
                "painted_sites", "fraction_sum",
            ):
                # Float64 accumulation across sample/site chunks agrees well above ULP drift.
                assert_allclose(got_c[key], ref_c[key], rtol=RTOL, atol=ATOL)
        assert_array_equal(got_dec["flagged"], ref_dec["flagged"])
        assert_array_equal(got_dec["donor"], ref_dec["donor"])
        for key in (
            "alpha", "error", "statistic", "z", "donor_alpha", "donor_error", "donor_statistic", "residual",
        ):
            assert_allclose(got_dec[key], ref_dec[key], rtol=RTOL, atol=ATOL, equal_nan=True)
        assert_allclose(got_dec["same_homozygote_baseline"], ref_dec["same_homozygote_baseline"], rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- ADV47-07 regression tests (F47-05)


def test_adv47_07_01_build_at_cache_clear_prefix_cap_and_parts_budget(monkeypatch):
    """ADV47-07-01: build_at clears stale _last_build_at before own_blocks/when disabled, caps prefix doubling, and honors _parts_bytes."""
    import weakref

    from haplotype_reconstruction.science.painting import read_inputs
    from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
    from haplotype_reconstruction.science.shared import reads as shared_reads

    def _freeze(arr: np.ndarray) -> np.ndarray:
        out = np.array(arr, copy=True)
        out.setflags(write=False)
        return out

    rng = np.random.default_rng(470701)
    n_samples, n_sites, n_bins = 4, 32, 8
    counts = rng.integers(0, 4, size=(n_samples, n_sites, 2), dtype=np.int32)
    positions = np.arange(n_sites, dtype=np.int64) * 150
    params = ReadStateParameters()
    surv = shared_reads.no_survival(params)
    gl = rng.uniform(0.05, 1.0, size=(n_samples, n_sites, 3))
    gl /= gl.sum(axis=2, keepdims=True)
    obs = np.ones((n_samples, n_sites), dtype=np.bool_)
    cohort = np.full((n_samples, n_sites, 2), 0.25, dtype=np.float64)
    alt = _freeze(np.array([[0.0, 1.0] * (n_sites // 2), [1.0, 0.0] * (n_sites // 2)], dtype=np.float64))
    bg = _freeze(np.full(n_sites, 0.5, dtype=np.float64))
    sites = _freeze(np.arange(n_sites, dtype=np.int64))
    starts = _freeze(np.arange(0, n_sites, 4, dtype=np.int64))
    stops = _freeze(starts + 4)
    w_idx = _freeze(np.arange(n_bins, dtype=np.int64))
    cfg = PaintingParameters()

    def dummy_base(lik, ob, st, sm, ap, bf, b0, b1, c, **kw):
        ns = sm.stop - sm.start
        nl = ap.shape[0] + 1
        return (
            np.arange(ns * nl * nl * len(b0), dtype=np.float64).reshape(ns, nl * nl, len(b0)) * 0.01,
            np.ones((ns, len(st)), dtype=np.bool_),
            np.ones((ns, len(st)), dtype=np.bool_),
        )

    builder = read_inputs.ReadEmissionBuilder(
        dummy_base, counts, positions, surv, np.full(n_samples, 0.01),
        np.full(n_samples, 2.5), cohort, 1, params, foreign_read_share=0.15,
    )
    full, _, _ = builder(
        gl, obs, sites, slice(0, 3), alt, bg, starts, stops, cfg,
        robustness_epsilon=0.01, site_correlation=0.25, window_index=w_idx,
    )

    # Measure exact entry_bytes decomposition from a cached prefix=1 entry.
    builder.build_at(
        gl, obs, sites, slice(0, 3), alt, bg, starts, stops, cfg,
        robustness_epsilon=0.01, site_correlation=0.25, bins=[0], window_index=w_idx,
    )
    entry = builder._last_build_at
    assert entry is not None and entry["prefix"] == 1
    ro_bytes = sum(int(ref.nbytes) for ref, _ in entry["entries"] if ref is not None)
    fixed_bytes = int(
        entry["raw"].nbytes + entry["full_weight"].nbytes + entry["initial"].nbytes + entry["bypass"].nbytes
        + entry["flags"].nbytes + entry["informative"].nbytes + ro_bytes
    )
    per_bin = int(entry["matrices"].nbytes + entry["log_scale"].nbytes)
    entry = None

    # Lowering cache_bytes <= 0 clears stale _last_build_at.
    builder.cache_bytes = 0
    builder.build_at(
        gl, obs, sites, slice(0, 3), alt, bg, starts, stops, cfg,
        robustness_epsilon=0.01, site_correlation=0.25, bins=[0], window_index=w_idx,
    )
    assert builder._last_build_at is None

    # Cap prefix doubling at max_fit = 6 within cache_bytes - _parts_bytes, releasing old entry before own_blocks.
    class _Probe:
        pass

    builder.cache_bytes = builder._parts_bytes + fixed_bytes + 6 * per_bin
    own_calls: list[int] = []
    cache_was_none: list[bool] = []
    probe_dead: list[bool] = []
    active_probe: list[weakref.ref[_Probe]] = []
    real_own = builder.own_blocks

    def spy_own(*a, **kw):
        own_calls.append(len(a[6]))
        cache_was_none.append(builder._last_build_at is None)
        if active_probe:
            probe_dead.append(active_probe[-1]() is None)
        return real_own(*a, **kw)

    monkeypatch.setattr(builder, "own_blocks", spy_own)
    for b in range(7):
        if builder._last_build_at is not None and builder._last_build_at["prefix"] < b + 1:
            p = _Probe()
            builder._last_build_at["_probe"] = p
            active_probe.append(weakref.ref(p))
            del p
        em_b, _, _ = builder.build_at(
            gl, obs, sites, slice(0, 3), alt, bg, starts, stops, cfg,
            robustness_epsilon=0.01, site_correlation=0.25, bins=[b], window_index=w_idx,
        )
        assert_allclose(em_b.read, full.read[:, :, [b]], rtol=RTOL, atol=ATOL)
        assert_allclose(em_b.read_log, full.read_log[:, :, [b]], rtol=RTOL, atol=ATOL)

    # Prefix doubles 1 -> 2 -> 4 -> 6 (capped at max_fit=6, NOT 8); bin 5 hits; bin 6 builds 7 (NOT 8) and discards.
    assert own_calls == [1, 2, 4, 6, 7]
    assert all(cache_was_none)
    assert probe_dead and all(probe_dead)
    assert builder._last_build_at is None

    # Shared budget with _parts_bytes: entry fits in cache_bytes alone, exceeds cache_bytes - _parts_bytes.
    need1 = fixed_bytes + per_bin
    builder._parts_bytes = 500
    builder.cache_bytes = need1 + 100
    builder.build_at(
        gl, obs, sites, slice(0, 3), alt, bg, starts, stops, cfg,
        robustness_epsilon=0.01, site_correlation=0.25, bins=[0], window_index=w_idx,
    )
    assert builder._last_build_at is None

    # Unit-batch path also clears stale entry and checks cache_bytes - _parts_bytes.
    builder_u = read_inputs.ReadEmissionBuilder(
        dummy_base, np.zeros_like(counts), positions, surv, np.full(n_samples, 0.01),
        np.full(n_samples, 2.5), cohort, 1, params, unit_batches=True, foreign_read_share=0.0,
    )
    monkeypatch.setattr(builder_u, "_bypassed", lambda rows, first, last: np.ones(len(rows), dtype=np.bool_))
    builder_u.build_at(
        gl, obs, sites, slice(0, 3), alt, bg, starts, stops, cfg,
        robustness_epsilon=0.01, site_correlation=0.25, bins=[0], window_index=w_idx,
    )
    assert builder_u._last_build_at is not None and builder_u._last_build_at["is_unit"] is True
    builder_u._parts_bytes = builder_u.cache_bytes
    builder_u.build_at(
        gl, obs, sites, slice(0, 2), alt, bg, starts, stops, cfg,
        robustness_epsilon=0.01, site_correlation=0.25, bins=[0], window_index=w_idx,
    )
    assert builder_u._last_build_at is None


@pytest.mark.parametrize("width", [1, 5])
def test_adv47_07_02_read_viterbi_clamps_large_checkpoint_stride(width: int):
    """ADV47-07-02: explicit checkpoint_stride >= n_hist clamps to 1 without over-allocation and matches stride=1."""
    from haplotype_reconstruction.science.painting import read_chain
    from tests.methods.painting.test_w3h_painting_refit_perf import _random_read_chain_problem

    base = _random_read_chain_problem(470702 + width, n_samples=3, n_labels=3, n_bins=10, width=width)
    bypass = np.array([False, True, False], dtype=np.bool_) if width > 1 else None
    for both, rev, orig_ord in ((False, False, False), (False, True, False), (False, True, True), (True, False, False)):
        args = (*base, 1e-9, rev)
        ref = read_chain.read_viterbi_kernel(*args, both=both, bypass=bypass, checkpoint_stride=1, original_order=orig_ord)
        for huge_stride in (9, 10, 10**9):
            got = read_chain.read_viterbi_kernel(
                *args, both=both, bypass=bypass, checkpoint_stride=huge_stride, original_order=orig_ord
            )
            assert_array_equal(got, ref)


def test_adv47_07_03_site_class_overrides_reuses_and_grows_het_tables(tmp_path: Path, monkeypatch):
    """ADV47-07-03: site_class_likelihoods reuses supplied tables and site_class_overrides allocates/grows across chunks."""
    from haplotype_reconstruction.contracts.refit import SiteMiss
    from haplotype_reconstruction.stages.refit import records as refit_records
    from haplotype_reconstruction.store.store import CheckpointStore

    rng = np.random.default_rng(470703)
    n_samples, n_sites = 4, 24
    class_sites = np.arange(n_sites, dtype=np.int64)
    conv = np.array([0.05, 0.2], dtype=np.float64)
    mis = np.array([0.1], dtype=np.float64)
    weights = rng.dirichlet(np.ones(1 + 2 * len(conv) + len(mis)), size=n_sites)
    err = np.full(n_samples, 0.01, dtype=np.float64)
    het = np.full(n_samples, 0.5, dtype=np.float64)
    loo = rng.dirichlet([2.0, 2.0, 2.0], size=(n_samples, n_sites))[..., [0, 2]].astype(np.float32)
    site = SiteMiss(
        sites=np.empty(0, dtype=np.int64), rates=np.empty(0, dtype=np.float64), homozygote_factor=0.0,
        class_sites=class_sites, class_weights=weights, conversion_grid=conv, misfit_grid=mis,
    )

    built_depths: list[int] = []
    orig_het = refit_miss._het_tables

    def spy_het(means, inv, out):
        built_depths.append(int(out.shape[3] - 1))
        return orig_het(means, inv, out)

    monkeypatch.setattr(refit_miss, "_het_tables", spy_het)

    # Direct site_class_likelihoods: reuse, rebuild when shallow, validation errors.
    c_dir = np.full((n_samples, 3, 2), 6, dtype=np.int32)  # depth 12
    laws_dir = loo[:, :3, :].astype(np.float64)
    ref_dir = refit_miss.site_class_likelihoods(c_dir, laws_dir, weights[:3], err, het, 8.0, conv, mis)
    built_depths.clear()
    tbl_ok = refit_miss.site_class_het_tables(het, conv, 8.0, 12)
    built_depths.clear()
    got_dir = refit_miss.site_class_likelihoods(c_dir, laws_dir, weights[:3], err, het, 8.0, conv, mis, tables=tbl_ok)
    assert built_depths == []
    assert_allclose(got_dir, ref_dir, rtol=RTOL, atol=ATOL)

    tbl_short = refit_miss.site_class_het_tables(het, conv, 8.0, 5)
    built_depths.clear()
    got_short = refit_miss.site_class_likelihoods(c_dir, laws_dir, weights[:3], err, het, 8.0, conv, mis, tables=tbl_short)
    assert built_depths == [12]
    assert_allclose(got_short, ref_dir, rtol=RTOL, atol=ATOL)

    tbl_ro = tbl_ok.copy()
    tbl_ro.setflags(write=False)
    with pytest.raises(ValueError, match="tables"):
        refit_miss.site_class_likelihoods(c_dir, laws_dir, weights[:3], err, het, 8.0, conv, mis, tables=tbl_ro)
    with pytest.raises(ValueError, match="tables"):
        refit_miss.site_class_likelihoods(
            c_dir, laws_dir, weights[:3], err, het, 8.0, conv, mis, tables=np.zeros((1, n_samples, 3, 13))
        )

    store = CheckpointStore(tmp_path / "run")
    painting = SimpleNamespace(components=())
    rm = SimpleNamespace(error_and_heterozygote=lambda: (err, het), heterozygote_inverse_concentration=12.0)

    # Constant max depth across 24 single-site chunks -> _het_tables built once.
    counts_const = rng.integers(0, 6, size=(n_samples, n_sites, 2), dtype=np.int32)
    counts_const[0, 0] = [7, 7]  # depth 14 in chunk 0
    ev_const = SimpleNamespace(counts=counts_const, positions=class_sites * 100, loo_frequencies=loo)
    _, gl_ref = refit_records.site_class_overrides(store, {}, "c1", ev_const, site, painting=painting, read_model=rm, chunk_bytes=1 << 24)
    built_depths.clear()
    _, gl_chk = refit_records.site_class_overrides(store, {}, "c1", ev_const, site, painting=painting, read_model=rm, chunk_bytes=1)
    assert built_depths == [14]
    assert_allclose(gl_chk, gl_ref, rtol=RTOL, atol=ATOL)

    # Strictly increasing depths (including > MISS_COUNT_TABLE_DEPTH) -> grows by doubling, capped at 512.
    counts_grow = np.zeros((n_samples, n_sites, 2), dtype=np.int32)
    for s in range(n_sites):
        d_s = (s + 1) if s < 20 else (600 + s)
        counts_grow[0, s] = [d_s // 2, d_s - d_s // 2]
    ev_grow = SimpleNamespace(counts=counts_grow, positions=class_sites * 100, loo_frequencies=loo)
    _, gl_ref_g = refit_records.site_class_overrides(store, {}, "c1", ev_grow, site, painting=painting, read_model=rm, chunk_bytes=1 << 24)
    built_depths.clear()
    _, gl_chk_g = refit_records.site_class_overrides(store, {}, "c1", ev_grow, site, painting=painting, read_model=rm, chunk_bytes=1)
    assert built_depths == [1, 2, 4, 8, 16, 32, refit_miss.MISS_COUNT_TABLE_DEPTH]
    assert_allclose(gl_chk_g, gl_ref_g, rtol=RTOL, atol=ATOL)

    # inverse == 0.0 -> never builds _het_tables.
    rm0 = SimpleNamespace(error_and_heterozygote=lambda: (err, het), heterozygote_inverse_concentration=0.0)
    built_depths.clear()
    refit_records.site_class_overrides(store, {}, "c1", ev_const, site, painting=painting, read_model=rm0, chunk_bytes=1)
    assert built_depths == []
