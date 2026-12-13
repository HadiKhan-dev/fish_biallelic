"""Wave 3E verification suite: scientific equivalence, memory/call bounds, and Numba overload audit
for B-014, B-015, B-016, B-127, B-128, B-130, B-136, B-137, B-138, and B-139."""

from __future__ import annotations

import os
import pickle
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.evidence import ContigEvidence
from haplotype_reconstruction.contracts.genetic_map import GeneticMapSet
from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods, LikelihoodSlice, gather_likelihoods
from haplotype_reconstruction.contracts.observations import gather_observed, pair_views
from haplotype_reconstruction.contracts.payload import to_payload
from haplotype_reconstruction.contracts.source import (
    DROPPED_DUPLICATE_POSITION,
    DROPPED_MULTIALLELIC,
    DROPPED_NOT_SNP,
    ContigReads,
)
from haplotype_reconstruction.core.digest import json_digest
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.discovery.parameters import BlockPartitionParameters, DiscoveryParameters
from haplotype_reconstruction.science.discovery.run import block_evidence
from haplotype_reconstruction.science.evidence import compact, likelihoods
from haplotype_reconstruction.science.evidence.parameters import EvidenceParameters
from haplotype_reconstruction.science.evidence.quality import sample_quality, site_quality
from haplotype_reconstruction.science.evidence.quality.parameters import SampleQualityParameters, SiteQualityParameters
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters
from haplotype_reconstruction.science.evidence.read_sharing import ReadSharing
from haplotype_reconstruction.science.evidence.run import prepare_contig
from haplotype_reconstruction.science.observation.parameters import ObservationParameters
from haplotype_reconstruction.science.relatedness import ancestry, class_kernels, rate
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.shared import calibration, cohort, copying_model
from haplotype_reconstruction.science.shared.parameters import CALIBRATION_EVIDENCE_EDGES, CALIBRATION_TERM_EDGES
from haplotype_reconstruction.simulation.design import ReadModel, SimulationConfig, SimulationDesign, SourceSpec
from haplotype_reconstruction.simulation.truth import (
    COMPLETE,
    MANIFEST,
    READS,
    SCHEMA as SIM_SCHEMA,
    TRUTH,
    SimulationManifest,
    truth_record,
)
from haplotype_reconstruction.stages.evidence import records as evidence_records
from haplotype_reconstruction.stages.evidence import tasks as evidence_tasks
from haplotype_reconstruction.stages.inputs.simulation import SimulationSource
from haplotype_reconstruction.stages.inputs.sources import canonical_order_source
from haplotype_reconstruction.stages.inputs.vcf import VcfSource, read_with_payload
from haplotype_reconstruction.stages.observation import tasks as observation_tasks
from haplotype_reconstruction.stages.sites import records as sites_records
from haplotype_reconstruction.stages.sites import tasks as sites_tasks
from haplotype_reconstruction.store.protocol import NumericalPolicy, bind_payload_identity, payload_identity, publish
from haplotype_reconstruction.store.store import CheckpointStore
from tests.methods.evidence import _builders as eb
from tests.methods.simulation import _builders as sb

pytestmark = pytest.mark.method_unit("ec23")


# ---------------------------------------------------------------------------
# B-014: build_likelihoods 2D lookup grid + tail dedup
# ---------------------------------------------------------------------------


def test_b014_build_likelihoods_grid_and_tail_equivalence():
    """2D grid + tail deduplication matches dense likelihoods_by_sample bit-for-bit across
    coded uint8/uint16/tail-overflow/dense rows, read-only inputs, empty inputs, and invalid error guard."""
    rng = np.random.default_rng(3014)
    n_samples, n_sites = 5, 3200
    counts = np.zeros((n_samples, n_sites, 2), dtype=np.int32)
    # Sample 0: pure in-grid low depth (uint8 coded)
    d0 = rng.poisson(3.0, size=n_sites)
    a0 = rng.binomial(d0, 0.4)
    counts[0, :, 0], counts[0, :, 1] = d0 - a0, a0
    counts[0, :30] = 0
    # Sample 1: in-grid + sparse tail counts (r > 64, a > 64, both > 64)
    d1 = rng.poisson(5.0, size=n_sites)
    a1 = rng.binomial(d1, 0.5)
    counts[1, :, 0], counts[1, :, 1] = d1 - a1, a1
    counts[1, 10] = (70, 3)
    counts[1, 11] = (4, 85)
    counts[1, 12] = (90, 95)
    counts[1, 13] = (70, 3)  # repeated tail pair
    # Sample 2: > 1024 tail cells (exercises _collect_tail_keys overflow path while staying uint8/uint16 coded)
    counts[2, :1200, 0] = 75 + (np.arange(1200) % 20)
    counts[2, :1200, 1] = 10 + (np.arange(1200) % 15)
    counts[2, 1200:, 0] = rng.integers(0, 10, size=n_sites - 1200)
    counts[2, 1200:, 1] = rng.integers(0, 10, size=n_sites - 1200)
    # Sample 3: uint16 coded (> 256 distinct pairs, < dense threshold)
    counts[3, :, 0] = np.arange(n_sites) % 300
    counts[3, :, 1] = (np.arange(n_sites) // 300) % 2
    # Sample 4: dense fallback (almost every pair distinct)
    counts[4] = rng.integers(0, 5000, size=(n_sites, 2), dtype=np.int32)

    error = np.linspace(0.005, 0.03, n_samples)
    het = np.linspace(0.46, 0.54, n_samples)

    counts_ro = counts.copy()
    counts_ro.flags.writeable = False
    error_ro = error.copy()
    error_ro.flags.writeable = False
    het_ro = het.copy()
    het_ro.flags.writeable = False

    stats: dict = {}
    coded = compact.build_likelihoods(counts_ro, error_ro, het_ro, 0.04, 64, statistics=stats)
    assert isinstance(coded, CodedLikelihoods)
    assert coded.widths[0] == 1 and coded.widths[1] == 1 and coded.widths[2] in (1, 2)
    assert coded.widths[3] == 2 and coded.widths[4] == 0
    assert stats["nonconstant_fallback"] == []

    dense = likelihoods.likelihoods_by_sample(counts_ro, error, het, 0.04, 64)
    # Coded lookup table vs dense per-site likelihoods: rtol=1e-9 / atol=1e-10 well above float64 ULP drift.
    assert_allclose(coded.materialise(), dense, rtol=1e-9, atol=1e-10)
    pair_counts, pair_obs = pair_views(coded, counts)
    assert_array_equal(pair_counts.materialise(), counts)
    assert_array_equal(pair_obs.materialise(), counts.sum(axis=2) > 0)

    # Pairs table per coded sample is sorted strictly ascending by unsigned (ref << 32) | alt key.
    for s in range(4):
        p = coded.pairs[coded.offsets[s] : coded.offsets[s + 1]]
        keys = (p[:, 0].astype(np.uint64) << np.uint64(32)) | p[:, 1].astype(np.uint64)
        assert np.all(keys[1:] > keys[:-1])

    # Empty sites edge case -> dense empty array.
    empty = compact.build_likelihoods(np.zeros((2, 0, 2), np.int32), error[:2], het[:2], 0.0, 64)
    assert isinstance(empty, np.ndarray) and empty.shape == (2, 0, 3)

    # Invalid error triggers ValueError on coded path.
    bad_err = error.copy()
    bad_err[0] = float("nan")
    with pytest.raises(ValueError, match="invalid genotype likelihoods"):
        compact.build_likelihoods(counts, bad_err, het, 0.0, 64)


# ---------------------------------------------------------------------------
# B-015: stages/sites resume avoids VCF re-hash & full ContigEvidence load
# ---------------------------------------------------------------------------


def test_b015_sites_resume_skips_vcf_rehash_and_full_evidence_load_and_detects_mutation(tmp_path, monkeypatch):
    """sites.tasks.run avoids full ContigEvidence decompression on fresh build AND skips VCF
    re-reading/SHA-256 hashing on resume when untouched, while catching mutated VCFs or flipped sample order."""
    vcf_path = eb.write_vcf(
        tmp_path / "cross.vcf.gz",
        "c1",
        500_000,
        ("z", "a", "m"),
        [
            eb.vcf_line("c1", 100 + i * 100, "A", "C", (("0/0", (4, 0)), ("0/1", (2, 2)), ("1/1", (0, 5))))
            for i in range(12)
        ],
    )
    source = canonical_order_source(VcfSource(vcf_path, ("c1",)))
    ev_params = EvidenceParameters(
        read_model=ReadModelParameters(enabled=False),
        site_quality=SiteQualityParameters(enabled=False),
        sample_quality=SampleQualityParameters(enabled=False),
    )
    store = CheckpointStore(tmp_path / "run")
    manifest = dict(
        schema=1,
        contigs=("c1",),
        sample_ids=source.sample_ids(),
        source=dict(kind="vcf"),
        parameters=dict(evidence=to_payload(ev_params)),
        ties=dict(reverse=False, keep=()),
        numerical_policy=to_payload(NumericalPolicy.current()),
    )
    store.bind_run_manifest(manifest)
    evidence_tasks.run_contig(store.root, source, "c1", ev_params, team=1)

    # 1. Fresh build of sites must NOT call full evidence_records.load (no GL/LOO decompression).
    def forbid_full_load(*args, **kwargs):
        raise AssertionError("sites.tasks.run must not decompress full ContigEvidence")

    monkeypatch.setattr(evidence_records, "load", forbid_full_load)
    sites_id = sites_tasks.run(str(store.root), "c1", source, team=1)
    assert sites_id == sites_records.expected(store, manifest, product="sites", contig="c1").identity

    # 2. Resume with untouched VCF must NOT re-read/hash VCF OR decompress ContigEvidence.
    vcf_reads = []
    real_read_with_payload = VcfSource.read_with_payload

    def spy_read_with_payload(self, *args, **kwargs):
        vcf_reads.append(args)
        return real_read_with_payload(self, *args, **kwargs)

    monkeypatch.setattr(VcfSource, "read_with_payload", spy_read_with_payload)
    resumed_id = sites_tasks.run(str(store.root), "c1", source, team=1)
    assert resumed_id == sites_id
    assert vcf_reads == []

    # 3. Touching mtime without changing content triggers fallback verification (1 read) and succeeds.
    st = vcf_path.stat()
    os.utime(vcf_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    touched_id = sites_tasks.run(str(store.root), "c1", source, team=1)
    assert touched_id == sites_id
    assert len(vcf_reads) == 1

    # 4. Flipped sample-order convention on same untouched file is caught and refused.
    flipped = canonical_order_source(VcfSource(vcf_path, ("c1",)), reverse=True)
    with pytest.raises(InputError, match="differs from recorded"):
        sites_tasks.run(str(store.root), "c1", flipped, team=1)

    # 5. Replacing VCF with altered AD depths raises InputError on resume.
    eb.write_vcf(
        vcf_path,
        "c1",
        500_000,
        ("z", "a", "m"),
        [
            eb.vcf_line("c1", 100 + i * 100, "A", "C", (("0/0", (9, 0)), ("0/1", (2, 2)), ("1/1", (0, 5))))
            for i in range(12)
        ],
    )
    mutated_source = canonical_order_source(VcfSource(vcf_path, ("c1",)))
    with pytest.raises(InputError, match="differs from recorded"):
        sites_tasks.run(str(store.root), "c1", mutated_source, team=1)


# ---------------------------------------------------------------------------
# B-016: stages/observation WindowArray pilot slicing & working_set_bytes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dense_evidence", [False, True])
def test_b016_observation_pilot_window_slicing_and_working_set_bytes(tmp_path, monkeypatch, dense_evidence):
    """observation_fits slices only pilot spans via WindowArray without full-contig decode,
    compacts LikelihoodSlice on pickle, and reports positive working_set_bytes."""
    rng = np.random.default_rng(3016 + int(dense_evidence))
    n_samples, n_sites = 10, 400
    if dense_evidence:
        counts = rng.integers(0, 1000, size=(n_samples, n_sites, 2), dtype=np.int32)
    else:
        d = rng.poisson(6.0, size=(n_samples, n_sites))
        a = rng.binomial(d, 0.5)
        counts = np.ascontiguousarray(np.stack((d - a, a), axis=-1), dtype=np.int32)
    positions = (np.arange(n_sites, dtype=np.int64) + 1) * 5_000
    reads = ContigReads("c1", tuple(f"s{i:02d}" for i in range(n_samples)), positions, counts)
    ev_params = EvidenceParameters(
        read_model=ReadModelParameters(enabled=False),
        site_quality=SiteQualityParameters(enabled=False),
        sample_quality=SampleQualityParameters(enabled=False),
    )
    prepared = prepare_contig(reads, ev_params)
    # Mark one sample founder-excluded so founder_view masking is verified through WindowArray path.
    excl = np.zeros(n_samples, dtype=bool)
    excl[2] = True
    prepared = replace(prepared, evidence=replace(prepared.evidence, founder_excluded=excl))
    assert isinstance(prepared.evidence.likelihoods, CodedLikelihoods) is (not dense_evidence)

    maps = GeneticMapSet(default_rate_cm_per_mb=2.0)
    disc_params = DiscoveryParameters(blocks=BlockPartitionParameters(min_information_nats=8.0, target_morgans=0.0025))
    rel_params = FamilyParameters(rate_estimate="veto")
    manifest = dict(
        schema=1,
        contigs=("c1",),
        sample_ids=reads.sample_ids,
        parameters=dict(
            evidence=to_payload(ev_params),
            discovery=to_payload(disc_params),
            relatedness=to_payload(rel_params),
        ),
        ties=dict(reverse=False, keep=()),
        numerical_policy=to_payload(NumericalPolicy.current()),
        map_identities={"c1": json_digest(maps.identity("c1"))},
        map_documents={"c1": maps.identity("c1")},
    )
    store = CheckpointStore(tmp_path)
    store.bind_run_manifest(manifest)
    file = store.contig("c1")
    bind_payload_identity(file, "pid-c1")
    ev_id = evidence_records.expected(store, manifest, product="evidence", contig="c1").identity
    evidence_records.write(file, prepared, ev_id, payload_identity="pid-c1")

    full_founder = evidence_records.load(file, expected_identity=ev_id).founder_view()
    resolved = SimpleNamespace(parameters=SimpleNamespace(evidence=ev_params, discovery=disc_params))

    # Forbid whole-contig ContigEvidence decode inside observation_fits expansion.
    monkeypatch.setattr(
        observation_tasks,
        "required_product",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("full ContigEvidence decode forbidden in observation_fits")),
    )
    exp = observation_tasks.run(str(tmp_path), "fits", "c1", resolved, maps, TieSettings(), cores=2)
    assert len(exp.subtasks) > 0

    for sub in exp.subtasks:
        assert sub.resources.working_set_bytes > 0
        block = sub.args[2]
        span = (block.site_start, block.site_start + len(block.positions))
        ref_block = block_evidence(full_founder, block.block, span=span)
        assert_array_equal(block.positions, ref_block.positions)
        assert_array_equal(block.kept, ref_block.kept)
        assert_array_equal(
            gather_likelihoods(block.likelihoods, slice(None)),
            gather_likelihoods(ref_block.likelihoods, slice(None)),
        )
        assert_array_equal(
            gather_observed(block.observed, slice(None)),
            gather_observed(ref_block.observed, slice(None)),
        )
        assert not gather_observed(block.observed, slice(None))[2].any()
        assert_array_equal(block.cohort, ref_block.cohort)
        if not dense_evidence:
            assert isinstance(block.likelihoods, LikelihoodSlice)
            assert block.likelihoods.source.sites == len(block.positions)
            assert block.likelihoods.source.sites < n_sites

    # Outer observation_fits task also reports positive working_set_bytes.
    ctx = SimpleNamespace(root=str(tmp_path), resolved=resolved, maps=maps, ties=TieSettings(), cores=2)
    outer = observation_tasks.task(SimpleNamespace(stage="observation_fits", scope="c1"), ctx)
    assert outer.resources.working_set_bytes > 0

    # LikelihoodSlice.__reduce__ compacts full-contig CodedLikelihoods down to [start:stop) on pickle.
    if not dense_evidence:
        full_slice = LikelihoodSlice(full_founder.likelihoods, 50, 90)
        raw_full = pickle.dumps(full_founder.likelihoods)
        raw_slice = pickle.dumps(full_slice)
        restored = pickle.loads(raw_slice)
        assert restored.source.sites == 40
        assert len(raw_slice) < len(raw_full)
        assert_array_equal(restored.gather(slice(None), slice(None)), full_slice.gather(slice(None), slice(None)))


def test_b016_pilot_blocks_from_windows_does_not_swallow_extract_errors(monkeypatch):
    """KeyError/TypeError inside extract() must propagate rather than being caught by the open_arrays fallback."""
    from contextlib import contextmanager

    open_calls: list[tuple[str, ...]] = []

    class _ExplodingWindow:
        def gather(self, *args):
            raise KeyError("internal extract bug")

    @contextmanager
    def _fake_open_arrays(file, names, *, expected_identity):
        open_calls.append(tuple(names))
        yield {"likelihoods": _ExplodingWindow(), "observed": _ExplodingWindow()}

    monkeypatch.setattr(evidence_records, "open_arrays", _fake_open_arrays)
    with pytest.raises(KeyError, match="internal extract bug"):
        observation_tasks._pilot_blocks_from_windows(
            None,
            "ev-id",
            ("s0",),
            np.array([100, 200], dtype=np.int64),
            np.array([True, True], dtype=np.bool_),
            np.array([False], dtype=np.bool_),
            False,
            np.array([[0, 2]], dtype=np.int64),
            np.array([0], dtype=np.int64),
        )
    # Must NOT have retried the fallback open_arrays call when open_arrays itself succeeded.
    assert open_calls == [("likelihoods", "observed", "loo_frequencies")]


# ---------------------------------------------------------------------------
# B-127: site_quality fused counts scans, hoisted buffers, r5 leakage skip
# ---------------------------------------------------------------------------


def test_b127_site_quality_fused_scans_and_r5_skip_equivalence():
    """Hoisted buffers, fused depth/dispersion scans, and r5 compute_leakage=False match exact definitions."""
    rng = np.random.default_rng(3127)
    n_samples, n_sites = 24, 600
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 500
    gt = rng.choice([0, 1, 2], size=(n_samples, n_sites), p=[0.45, 0.3, 0.25])
    dep = rng.poisson(40, size=(n_samples, n_sites)).astype(np.int32)
    dep = np.maximum(dep, 10)
    p = np.where(gt == 0, 0.005, np.where(gt == 2, 0.995, 0.5))
    alt = rng.binomial(dep, p).astype(np.int32)
    ref = (dep - alt).astype(np.int32)
    # Inject deep cell (> 256) to exercise dynamic leak_buf growth in _genotype_counts_into.
    ref[0, 5] = 180
    alt[0, 5] = 170
    # Inject global (non-regional) ~12% foreign-allele contamination into sample 0 so sample QC flags it
    # and triggers the r5 re-run path with compute_leakage=False.
    priv_mask = np.zeros(n_sites, dtype=bool)
    priv_mask[1::2] = True
    priv_mask[5] = False
    n_priv = int(priv_mask.sum())
    alt[:, priv_mask] = rng.binomial(dep[:, priv_mask], 0.005).astype(np.int32)
    alt[0, priv_mask] = rng.binomial(dep[0, priv_mask], 0.12).astype(np.int32)
    ref[:, priv_mask] = (dep[:, priv_mask] - alt[:, priv_mask]).astype(np.int32)
    assert n_priv >= 250
    counts = np.ascontiguousarray(np.stack([ref, alt], axis=-1), dtype=np.int32)

    # 1. compute_leakage=False matches F and covered of compute_leakage=True exactly.
    sub_samples = np.arange(1, n_samples, dtype=np.int64)
    D_out = np.empty(n_sites, dtype=np.float64)
    F_full, _, _, _, _, cov_full, _, _ = site_quality._genotype_expectations_counts(
        counts, sub_samples, 0.01, 0.5, 50, compute_leakage=True, total_depth=D_out
    )
    F_fast, _, _, _, _, cov_fast, _, _ = site_quality._genotype_expectations_counts(
        counts, sub_samples, 0.01, 0.5, 50, compute_leakage=False
    )
    # Computed float64 site expectations: rtol=1e-9 / atol=1e-10 well above float64 ULP drift.
    assert_allclose(F_fast, F_full, rtol=1e-9, atol=1e-10)
    assert_array_equal(cov_fast, cov_full)
    # Exact by construction: integer-valued counts summed in float64 (<= 2^53).
    assert_array_equal(D_out, counts[sub_samples].sum(axis=(0, 2), dtype=np.float64))

    # 2. _reference_depth_sum and _site_dispersion_index match explicit NumPy reference.
    ref_mask = np.ones(n_sites, dtype=bool)
    ref_mask[::7] = False
    D_all = counts.sum(axis=(0, 2), dtype=np.float64)
    dep_full = counts.sum(axis=2, dtype=np.float64)
    want_depth_sum = dep_full[:, ref_mask].sum(axis=1)
    got_depth_sum = site_quality._reference_depth_sum(counts, ref_mask)
    # Float summation order over sites; rtol=1e-9 / atol=1e-10 well above ULP drift.
    assert_allclose(got_depth_sum, want_depth_sum, rtol=1e-9, atol=1e-10)

    mean_depth = got_depth_sum / ref_mask.sum()
    expected = np.outer(D_all / mean_depth.sum(), mean_depth)
    want_X = ((dep_full.T - expected) ** 2 / np.maximum(expected, 1e-12)).sum(axis=1) / (n_samples - 1)
    got_X = site_quality._site_dispersion_index(counts, D_all, mean_depth, float(mean_depth.sum()), 1e-12)
    assert_allclose(got_X, want_X, rtol=1e-9, atol=1e-10)

    # 3. Full filter_sites with reversed alleles + r5 re-run preserves exact B-013 symmetry & flags.
    sq_cfg = SiteQualityParameters(minimum_calibration_sites=100)
    qc_cfg = SampleQualityParameters(enabled=True)
    d1, s1, sh1 = site_quality.filter_sites(positions, counts, sq_cfg, qc_cfg, team=1, search_alleles_reversed=False)
    swapped = np.ascontiguousarray(counts[..., ::-1], dtype=np.int32)
    d2, s2, sh2 = site_quality.filter_sites(positions, swapped, sq_cfg, qc_cfg, team=1, search_alleles_reversed=True)
    assert s1 is not None and s1.flagged[0]  # confirms r5 re-run path executed
    assert_array_equal(d1.kept, d2.kept)
    assert_array_equal(d1.rule_bits, d2.rule_bits)
    assert_array_equal(s1.flagged, s2.flagged)
    assert_allclose(sh1.phi_bins, sh2.phi_bins, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# B-128: vcf chunked loader + canonical order + SimulationSource.allele_totals
# ---------------------------------------------------------------------------


def test_b128_vcf_chunked_loader_and_simulation_allele_totals_equivalence(tmp_path, monkeypatch):
    """Chunked VCF loader + direct canonical sample permutation matches serial reference;
    SimulationSource.allele_totals slices sites via WindowArray without calling reads()."""
    lines = []
    # > 300 SNPs spanning multiple 256-row initial chunks and multiple physical windows, with duplicates & fallback GT.
    for i in range(320):
        pos = 100 + i * 2_000
        if i in (50, 200):
            # Duplicate position pair -> both dropped.
            lines.append(eb.vcf_line("c1", pos, "A", "C", (("0/0", (3, 0)), ("0/1", (1, 1)), ("1/1", (0, 4)))))
            lines.append(eb.vcf_line("c1", pos, "A", "G", (("0/0", (3, 0)), ("0/1", (1, 1)), ("1/1", (0, 4)))))
            continue
        if i == 100:
            lines.append(eb.vcf_line("c1", pos, "A", "C", (("0/1", None), ("1/1", None), ("./.", None)), with_ad=False))
            continue
        lines.append(
            eb.vcf_line(
                "c1",
                pos,
                "A",
                "C",
                (("0/0", (i % 7, 0)), ("0/1", (2, (i + 1) % 5)), ("1/1", (0, (i + 2) % 6))),
            )
        )
    lines.append(eb.vcf_line("c1", 700_000, "AT", "A", (("0/0", (1, 0)), ("0/0", (1, 0)), ("0/0", (1, 0)))))
    lines.append(eb.vcf_line("c1", 700_100, "G", "A,T", (("0/0", (1, 0)), ("0/0", (1, 0)), ("0/0", (1, 0)))))
    vcf_path = eb.write_vcf(tmp_path / "multi.vcf.gz", "c1", 800_000, ("z", "a", "m"), lines)

    r1, p1 = read_with_payload(vcf_path, "c1", workers=1)
    r2, p2 = read_with_payload(vcf_path, "c1", workers=2)
    assert_array_equal(r1.positions, r2.positions)
    assert_array_equal(r1.counts, r2.counts)
    assert_array_equal(p1.ad_usable, p2.ad_usable)
    assert_array_equal(p1.gt_types, p2.gt_types)
    assert payload_identity(p1) == payload_identity(p2)
    assert r1.dropped == {DROPPED_NOT_SNP: 1, DROPPED_MULTIALLELIC: 1, DROPPED_DUPLICATE_POSITION: 4}

    for rev in (False, True):
        src = canonical_order_source(VcfSource(vcf_path, ("c1",)), reverse=rev)
        order = src.order()
        cr, cp = src.read_with_payload("c1", team=2)
        cr_only = src.reads("c1", team=2)
        assert cr.sample_ids == cp.sample_ids == src.sample_ids()
        assert_array_equal(cr.counts, r1.counts[order])
        assert_array_equal(cr_only.counts, r1.counts[order])
        assert_array_equal(cp.gt_types, p1.gt_types[order])

    # SimulationSource.allele_totals slices sites without calling full SimulationSource.reads().
    tpl_dir = tmp_path / "templates"
    tpl_dir.mkdir(parents=True, exist_ok=True)
    tpl = sb.template(3128, haplotypes=6, sites=60)
    np.savez(tpl_dir / "c1.npz", positions=tpl.positions, alleles=tpl.alleles)
    sim_cfg = SimulationConfig(
        ("c1",),
        seed=3128,
        cohorts=(4, 4),
        depth=4.0,
        reads=ReadModel(),
        design=SimulationDesign(),
        source=SourceSpec(file=tpl_dir),
    )
    sim_store = CheckpointStore(tmp_path / "sim")
    sim_src = SimulationSource(sim_cfg)
    planned = sb.plan(seed=3128, contigs=("c1",), cohorts=(4, 4), templates=(tpl,), depth=4.0)
    task = planned.contigs[0]
    ident = sim_src.payload_identity("c1")
    _, _, sim_reads, sim_truth = sb.contig_products(task)
    cfile = sim_store.contig("c1")
    publish(cfile, TRUTH, ident, truth_record(sim_truth))
    publish(
        cfile,
        READS,
        ident,
        dict(schema=SIM_SCHEMA, sample_ids=sim_reads.sample_ids, positions=sim_reads.positions, counts=sim_reads.counts),
    )
    manifest = SimulationManifest(
        COMPLETE,
        sim_cfg.seed,
        sim_cfg.seed,
        sim_src.contigs(),
        sim_src.identity(),
        planned.observed.samples,
        planned.observed,
        planned.generated,
        populations=("",),
    )
    sim_store.run.put(MANIFEST, manifest.record())
    sim_src.materialise(sim_store)
    full_reads = sim_src.reads("c1")

    # Now forbid SimulationSource.reads during allele_totals!
    monkeypatch.setattr(
        SimulationSource,
        "reads",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("allele_totals must not decode full reads")),
    )
    sample_sub = (full_reads.sample_ids[0], full_reads.sample_ids[3], full_reads.sample_ids[5])
    row_idx = np.array([0, 3, 5], dtype=np.int64)
    for site_idx in (np.array([2, 10, 45]), np.array([45, 2, 10, 2]), np.array([], dtype=np.int64)):
        ref_t, alt_t, prov = sim_src.allele_totals("c1", full_reads.positions[site_idx], sample_sub)
        want = full_reads.counts[row_idx][:, site_idx].sum(axis=0, dtype=np.int64)
        assert_array_equal(ref_t, want[:, 0])
        assert_array_equal(alt_t, want[:, 1])
        assert_array_equal(prov, np.ones(len(site_idx), dtype=np.int8))


# ---------------------------------------------------------------------------
# B-130: sample_quality._Collector bounds lag window to nonzero phi_bins span
# ---------------------------------------------------------------------------


def _make_sharing(edges, phi_bins, *, range_bp, status):
    k = len(edges) - 1
    z = np.zeros(k, dtype=np.float64)
    return ReadSharing(
        edges=np.asarray(edges, dtype=np.int64),
        excess=np.asarray(phi_bins, dtype=np.float64),
        standard_error=np.full(k, np.inf),
        retained=np.ones(k, dtype=bool),
        phi_bins=np.asarray(phi_bins, dtype=np.float64),
        range_bp=int(range_bp),
        status=status,
        pairs=np.ones(k, dtype=np.int64),
        samples=10,
        sites=100,
        dispersion=1.0,
        excess_dispersion=0.0,
        pooled=z,
        pooled_se=np.full(k, np.inf),
        split=z,
        split_se=np.full(k, np.inf),
        split_share=z,
        split_determined=np.zeros(k, dtype=bool),
        pair_depth_ratio=z,
        intensity_scale=z,
        unseparated=z,
        clipped=z,
        depth_spread=0.0,
    )


def test_b130_sample_quality_collector_bounds_reach_to_nonzero_phi():
    """Unresolved ReadSharing with empty or short-lag nonzero phi_bins bounds _Collector.reach
    and matches full-reach neighbour weights exactly."""
    edges = np.array([0, 100, 500, 2_000, 100_000, 10_000_000], dtype=np.int64)
    # Case 1: unresolved with all-zero phi_bins -> reach must be 0, zero cells held open.
    zero_sh = _make_sharing(edges, np.zeros(len(edges) - 1), range_bp=10_000_000, status="unresolved")
    c_zero = sample_quality._Collector(4, 0.01, 0.01, 0.5, zero_sh, np.zeros(0, np.int64))
    assert c_zero.reach == 0
    alt = np.zeros((20, 4), dtype=np.int64)
    dep = np.full((20, 4), 5, dtype=np.int64)
    pos = np.arange(1, 21, dtype=np.int64) * 1_000
    c_zero.add(alt, dep, pos)
    assert c_zero.open_cells == 0

    # Case 2: unresolved with nonzero phi_bins only up to 500 bp -> reach == 500, identical histogram to 10 Mb reach.
    short_phi = np.array([0.4, 0.15, 0.0, 0.0, 0.0])
    short_sh = _make_sharing(edges, short_phi, range_bp=10_000_000, status="unresolved")
    c_bounded = sample_quality._Collector(6, 0.01, 0.01, 0.5, short_sh, np.zeros(0, np.int64))
    assert c_bounded.reach == 500

    c_ref = sample_quality._Collector(6, 0.01, 0.01, 0.5, short_sh, np.zeros(0, np.int64))
    c_ref.reach = 10_000_000  # force legacy unclipped 10 Mb reach

    rng = np.random.default_rng(3130)
    all_pos = np.cumsum(rng.integers(50, 400, size=120, dtype=np.int64))
    all_dep = rng.poisson(4, size=(120, 6)).astype(np.int64)
    all_alt = rng.binomial(all_dep, 0.02).astype(np.int64)
    for lo in range(0, 120, 20):
        c_bounded.add(all_alt[lo : lo + 20], all_dep[lo : lo + 20], all_pos[lo : lo + 20])
        c_ref.add(all_alt[lo : lo + 20], all_dep[lo : lo + 20], all_pos[lo : lo + 20])
    h_b, _, _ = c_bounded.finish()
    h_r, _, _ = c_ref.finish()
    for arr_b, arr_r in zip(h_b[:-1], h_r[:-1], strict=True):
        assert_array_equal(arr_b, arr_r)
    assert_allclose(h_b[-1], h_r[-1], rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# B-136: calibration parallel kernels, skip unused traceback, binary search bins
# ---------------------------------------------------------------------------


def test_b136_calibration_parallel_skip_path_and_binary_search_equivalence():
    """compute_path=False skips a_bin/b_bin while matching compute_path=True on all other outputs;
    parallel held-out kernel + binary search matches linear-scan/reference exactly."""
    rng = np.random.default_rng(3136)
    n_samples, n_sites, k = 16, 45, 5
    raw = rng.uniform(0.02, 1.0, size=(n_samples, n_sites, 3))
    gl = raw / raw.sum(axis=-1, keepdims=True)
    obs = rng.random((n_samples, n_sites)) < 0.75
    q = rng.dirichlet([1.5, 1.5, 1.5], size=(n_samples, n_sites))
    coh = np.ascontiguousarray(np.stack((q[..., 0], q[..., 2]), axis=-1), dtype=np.float64)
    alt_prob = rng.choice([0.05, 0.5, 0.95], size=(k, n_sites))
    # Wide morgans -> multiple Option 4B bins (9 bins of 5 sites each).
    morgans = np.linspace(0.0, 0.0022, n_sites)
    entry = calibration.unknown_entry_cost(k, 0.02)
    rows, info = calibration.map_rows(alt_prob)
    rows = np.ascontiguousarray(rows[info], dtype=np.int64)
    logl = np.ascontiguousarray(np.log(np.clip(np.where(obs[..., None], gl, 1.0 / 3.0), 1e-300, None)))

    q0, q2 = coh[..., 0], coh[..., 1]
    q1 = np.clip(1.0 - (q0 + q2), 0.0, 1.0)
    e0, e1, e2 = np.exp(logl[..., 0]), np.exp(logl[..., 1]), np.exp(logl[..., 2])
    cohort_ll = np.ascontiguousarray(np.log(np.clip((q0 * e0 + q2 * e2) + q1 * e1, 1e-300, None)))
    f, nf = calibration._allele_frequencies(coh)
    one_ref = np.ascontiguousarray(np.logaddexp(np.log(np.clip(nf, 1e-300, 1.0)) + logl[..., 0], np.log(np.clip(f, 1e-300, 1.0)) + logl[..., 1]))
    one_alt = np.ascontiguousarray(np.logaddexp(np.log(np.clip(nf, 1e-300, 1.0)) + logl[..., 1], np.log(np.clip(f, 1e-300, 1.0)) + logl[..., 2]))
    bs, be = calibration._cal_hmm_bins(morgans, 0.00025)
    assert len(bs) > 4
    fi, si = np.triu_indices(rows.shape[0])
    fi, si = np.ascontiguousarray(fi, dtype=np.int64), np.ascontiguousarray(si, dtype=np.int64)
    pens = calibration._cal_edge_penalties(morgans, bs, be, rows.shape[0])

    d1, d2, p_with, ab, bb, ca1, cb1 = calibration._cal_assign_binned_kernel(
        calibration._ro_view(logl, np.float64), cohort_ll, one_ref, one_alt,
        calibration._ro_view(rows, np.int64), bs, be, fi, si, pens, entry, 2.0**-13, compute_path=True
    )
    e1_, e2_, p_skip, ab0, bb0, ca2, cb2 = calibration._cal_assign_binned_kernel(
        calibration._ro_view(logl, np.float64), cohort_ll, one_ref, one_alt,
        calibration._ro_view(rows, np.int64), bs, be, fi, si, pens, entry, 2.0**-13, compute_path=False
    )
    assert ab.shape == (n_samples, len(bs)) and bb.shape == (n_samples, len(bs))
    assert ab0.shape == (0, 0) and bb0.shape == (0, 0)
    assert_array_equal(d1, e1_)
    assert_array_equal(d2, e2_)
    assert_array_equal(ca1, ca2)
    assert_array_equal(cb1, cb2)
    # Computed float64 Viterbi path scores: rtol=1e-9 / atol=1e-10 well above float64 ULP drift.
    assert_allclose(p_with, p_skip, rtol=1e-9, atol=1e-10)

    # Compare block_terms multi-lane heldout histogram vs 1-lane & reference _bin lookup.
    ev_ro = calibration._ro_view(CALIBRATION_EVIDENCE_EDGES, np.float64)
    tm_ro = calibration._ro_view(CALIBRATION_TERM_EDGES, np.float64)
    h1 = calibration._cal_heldout_binned_kernel(
        logl, calibration._ro_view(obs, np.bool_), one_ref, one_alt, rows, bs, be, ca1, cb1, 2.0**-16, ev_ro, tm_ro, 1
    )
    h4 = calibration._cal_heldout_binned_kernel(
        logl, calibration._ro_view(obs, np.bool_), one_ref, one_alt, rows, bs, be, ca1, cb1, 2.0**-16, ev_ro, tm_ro, 4
    )
    # Exact by construction: integer-valued counts.
    assert_array_equal(h1, h4)
    terms = calibration.block_terms(gl, obs, coh, alt_prob, 0.02, 2.0**-16, morgans=morgans)
    # Exact by construction: integer-valued counts.
    assert_array_equal(terms.heldout, h1)

    # Verify binary search matches _bin on exact edges, midpoints, +/-inf, and NaN.
    for edges in (CALIBRATION_EVIDENCE_EDGES, CALIBRATION_TERM_EDGES):
        n_bins = len(edges) - 1
        probes = np.concatenate([
            edges[np.isfinite(edges)],
            edges[np.isfinite(edges)] - 1e-12,
            edges[np.isfinite(edges)] + 1e-12,
            np.array([-1e9, -15.0, 0.0, 15.0, 40.0, 1e9, -np.inf, np.inf]),
        ])
        want = calibration._bin(edges, probes)
        for v, w in zip(probes, want, strict=True):
            lo, hi = 0, n_bins - 1
            while lo < hi:
                mid = (lo + hi + 1) >> 1
                if v >= edges[mid]:
                    lo = mid
                else:
                    hi = mid - 1
            assert lo == int(w)


# ---------------------------------------------------------------------------
# B-137: copying_model._release_samples symmetric + unobserved skip
# ---------------------------------------------------------------------------


def _reference_release_statistics(panel, frequencies, prepared, favourable_margin, count_band, keep_gains=False):
    """Independent full SxS NumPy reference of copying_model.release_statistics."""
    n, length, k = len(prepared.gl), prepared.gl.shape[1], len(panel)
    s = k + 1
    pi = prepared.state_prior(frequencies)
    rates = prepared.rates
    gains = np.zeros((k, length))
    supporters = np.zeros((k, length), dtype=np.int64)
    carrier_mass = np.zeros((k, length))
    occupancy = np.zeros((s, length))
    unknown_slots = np.zeros(n, dtype=np.int64)
    count_band_sites = np.zeros(n, dtype=np.int64)
    count_gaps = np.full(n, np.inf)
    band_cells = np.zeros(n, dtype=np.int64)
    sample_gains = np.full((n, k, length), np.nan) if keep_gains else None

    def em_mat(sample, site):
        if not prepared.observed[sample, site]:
            return np.ones((s, s))
        out = np.empty((s, s))
        for a in range(s):
            ha = int(panel[a, site]) if a < k else -1
            for b in range(s):
                hb = int(panel[b, site]) if b < k else -1
                out[a, b] = copying_model._emission(ha, hb, prepared.gl[sample, site])
        return out

    def predict(filt, rate_v):
        stay = 1.0 - rate_v
        row = filt.sum(axis=1)
        col = filt.sum(axis=0)
        return stay * stay * filt + stay * rate_v * (row[:, None] * pi[None, :] + pi[:, None] * col[None, :]) + rate_v * rate_v * np.outer(pi, pi)

    def bwd(wf, rate_v):
        stay = 1.0 - rate_v
        row = wf @ pi
        col = wf.T @ pi
        tot = float(pi @ wf @ pi)
        out = stay * stay * wf + stay * rate_v * (row[:, None] + col[None, :]) + rate_v * rate_v * tot
        mx = out.max()
        return out / mx if mx > 0 else out

    for sample in range(n):
        fwd = np.empty((length, s, s))
        filt = np.outer(pi, pi)
        for site in range(length):
            prior = filt if site == 0 else predict(filt, rates[site - 1])
            filt = prior * em_mat(sample, site)
            filt /= filt.sum()
            fwd[site] = filt
        backward = np.ones((s, s))
        slots = 0
        for site in range(length - 1, -1, -1):
            em = em_mat(sample, site)
            prior = np.outer(pi, pi) if site == 0 else predict(fwd[site - 1], rates[site - 1])
            weights = prior * backward
            mass = weights * em
            denom = float(mass.sum())
            post = mass / denom
            occupancy[:, site] += post.sum(axis=1) + post.sum(axis=0)
            obs_s = bool(prepared.observed[sample, site])
            if obs_s:
                none = float(post[:k, :k].sum())
                one = float(post[k, :k].sum() + post[:k, k].sum())
                two = float(post[k, k])
                best, strict, gap = copying_model._unknown_count(none, one, two, count_band)
                if best < strict:
                    count_band_sites[sample] += 1
                count_gaps[sample] = min(count_gaps[sample], gap)
                slots = max(slots, best)
            for a in range(k):
                mask = np.ones((s, s), dtype=bool)
                mask[a, :] = False
                mask[:, a] = False
                outside_a = float(mass[mask].sum())
                carrier = float(post[a, a] + 2.0 * (post[a, :].sum() - post[a, a]))
                if obs_s:
                    alt_mass = 0.0
                    fa = 1 - int(panel[a, site])
                    for b in range(s):
                        w = weights[a, b] if a == b else weights[a, b] + weights[b, a]
                        ab = fa if a == b else (int(panel[b, site]) if b < k else -1)
                        alt_mass += w * copying_model._emission(fa, ab, prepared.gl[sample, site])
                    eg = float(copying_model._log_ratio(outside_a + alt_mass, denom))
                else:
                    eg = 0.0
                gains[a, site] += eg
                if eg < -favourable_margin:
                    supporters[a, site] += 1 if carrier > 0.5 else 0
                    carrier_mass[a, site] += carrier
                elif carrier > 0.5 and obs_s and eg <= favourable_margin:
                    band_cells[sample] += 1
                if keep_gains and carrier > 0.5 and obs_s:
                    sample_gains[sample, a, site] = eg
            if site > 0:
                backward = bwd(em * backward, rates[site - 1])
        unknown_slots[sample] = slots
    return dict(
        conditional_flip_gains=gains,
        supporters=supporters,
        carrier_mass=carrier_mass,
        occupancy=occupancy,
        unknown_slots=np.where(prepared.observed.any(axis=1), unknown_slots, 2).astype(np.int8),
        unknown_band_sites=int(count_band_sites.sum()),
        unknown_gaps=count_gaps,
        band_cells=int(band_cells.sum()),
        sample_gains=sample_gains,
    )


def test_b137_release_samples_symmetric_and_unobserved_skip_equivalence():
    """Packed upper-triangle _release_samples with unobserved skip matches full SxS reference."""
    rng = np.random.default_rng(3137)
    n, length, k = 12, 35, 5
    panel = rng.integers(0, 2, size=(k, length), dtype=np.int64)
    raw = rng.uniform(0.02, 1.0, size=(n, length, 3))
    gl = raw / raw.sum(axis=-1, keepdims=True)
    # ~65% unobserved (1x coverage regime) plus one completely unobserved sample.
    observed = rng.random((n, length)) < 0.35
    observed[-1] = False
    intervals = rng.uniform(1e-4, 5e-3, size=length - 1)
    prepared = copying_model.PreparedBlock(gl, observed, intervals, redraw_rate=2.0, unknown_mass=0.05)
    freqs = np.full(k, 1.0 / k)

    got = copying_model.release_statistics(panel, freqs, prepared, 0.15, 0.1, keep_gains=True)
    want = _reference_release_statistics(panel, freqs, prepared, 0.15, 0.1, keep_gains=True)

    # Upper-triangle summation order agrees well below any decision scale (rtol=1e-9, atol=1e-10).
    assert_allclose(got["conditional_flip_gains"], want["conditional_flip_gains"], rtol=1e-9, atol=1e-10)
    assert_allclose(got["carrier_mass"], want["carrier_mass"], rtol=1e-9, atol=1e-10)
    assert_allclose(got["occupancy"], want["occupancy"], rtol=1e-9, atol=1e-10)
    assert_allclose(got["unknown_gaps"], want["unknown_gaps"], rtol=1e-9, atol=1e-10)
    mask_g = np.isfinite(want["sample_gains"])
    assert_array_equal(np.isfinite(got["sample_gains"]), mask_g)
    assert_allclose(got["sample_gains"][mask_g], want["sample_gains"][mask_g], rtol=1e-9, atol=1e-10)
    assert_array_equal(got["supporters"], want["supporters"])
    assert_array_equal(got["unknown_slots"], want["unknown_slots"])
    assert got["unknown_band_sites"] == want["unknown_band_sites"]
    assert got["band_cells"] == want["band_cells"]


# ---------------------------------------------------------------------------
# B-138: cohort.leave_one_out_frequencies rank-1 downdated 2x2 Newton + EM fallback
# ---------------------------------------------------------------------------


def test_b138_cohort_loo_rank1_newton_matches_exact_simplex_map():
    """Rank-1 downdated warm-started 2x2 Newton matches exact damped _simplex_map across
    polymorphic, boundary/monomorphic, count=0/1/2, flat-row, excluded, and extreme-GL sites."""
    rng = np.random.default_rng(3138)
    n_samples, n_sites = 30, 80
    raw = rng.uniform(1e-3, 1.0, size=(n_samples, n_sites, 3))
    gl = raw / raw.sum(axis=-1, keepdims=True)
    obs = rng.random((n_samples, n_sites)) < 0.7
    # Edge cases:
    obs[:, 0] = False  # count == 0
    obs[:, 1] = False
    obs[4, 1] = True  # count == 1
    obs[:, 2] = False
    obs[2, 2] = obs[7, 2] = True  # count == 2 with extreme contrasting homozygotes
    gl[2, 2] = [1.0 - 1e-12, 5e-13, 5e-13]
    gl[7, 2] = [5e-13, 5e-13, 1.0 - 1e-12]
    # Near-monomorphic site (slow EM convergence, tests boundary safety)
    gl[:, 3] = [1.0 - 1e-9, 9e-10, 1e-10]
    obs[:, 3] = True
    # Flat/uninformative sample row (am == bm == 0 shortcut)
    gl[0, 4] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    obs[:, 4] = True

    excluded = np.zeros(n_samples, dtype=bool)
    excluded[5] = True

    full, loo = cohort.leave_one_out_frequencies(gl, obs, n_sites, excluded=excluded, full_cohort=True)

    # Verify against independent exact _simplex_map reference on every site and sample.
    active = obs & (~excluded[:, None])
    for site in range(n_sites):
        rows = np.ascontiguousarray(gl[active[:, site], site], dtype=np.float64)
        count = len(rows)
        if count == 0:
            q_ref = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        else:
            q_ref = cohort._simplex_map(rows, count, cohort.COHORT_PRIOR, 1e-12, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        assert_allclose(full[site], q_ref, rtol=1e-9, atol=1e-10)
        idx_map = {n: i for i, n in enumerate(np.flatnonzero(active[:, site]))}
        for n in range(n_samples):
            if n in idx_map:
                sub = np.ascontiguousarray(np.delete(rows, idx_map[n], axis=0), dtype=np.float64)
                if len(sub) == 0:
                    p_ref = (1.0 / 3.0, 1.0 / 3.0)
                else:
                    p0, _, p2 = cohort._simplex_map(sub, len(sub), cohort.COHORT_PRIOR, 1e-12, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
                    p_ref = (p0, p2)
            else:
                p_ref = (q_ref[0], q_ref[2])
            # LOO is stored in float32 (~1e-7 resolution); 1e-6 covers float32 quantisation cleanly.
            assert_allclose(loo[n, site], p_ref, rtol=1e-6, atol=1e-6)


def test_b138_cohort_loo_boundary_crushed_downdate_counterexample():
    """Regression for rank-1 downdate landing near 5e-12: neither _fit_window nor _newton_fast
    may falsely declare convergence with a boundary-crushed coordinate (all 0/1/2 permutations)."""
    import itertools

    alpha = 0.9815079974925115
    base = np.empty((101, 3), dtype=np.float64)
    base[:50] = (0.0, 1.0, 0.0)
    base[50:100] = (0.0, 0.0, 1.0)
    base[100] = (alpha, 0.5 * (1.0 - alpha), 0.5 * (1.0 - alpha))

    perms = list(itertools.permutations((0, 1, 2)))
    gl = np.empty((101, len(perms), 3), dtype=np.float64)
    for site, perm in enumerate(perms):
        gl[:, site, :] = base[:, list(perm)]
    obs = np.ones((101, len(perms)), dtype=np.bool_)

    full, loo = cohort.leave_one_out_frequencies(gl, obs, len(perms), full_cohort=True)
    for site in range(len(perms)):
        rows = np.ascontiguousarray(gl[:, site, :], dtype=np.float64)
        ref_full = cohort._fit_site(
            rows.copy(), 101, 101, cohort.COHORT_PRIOR, cohort.COHORT_MAX_ITERATIONS, cohort.COHORT_TOLERANCE,
            1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0,
        )[:3]
        # Full cohort frequencies are float64: rtol=1e-9 / atol=1e-10 well above float64 ULP drift.
        assert_allclose(full[site], ref_full, rtol=1e-9, atol=1e-10)

        # Verify every sample's LOO against exact _fit_site (especially sample 100, the outlier row!).
        for omit in range(101):
            p0_ref, p1_ref, p2_ref, _ = cohort._fit_site(
                rows.copy(), 101, omit, cohort.COHORT_PRIOR, cohort.COHORT_MAX_ITERATIONS, cohort.COHORT_TOLERANCE,
                ref_full[0], ref_full[1], ref_full[2],
            )
            # Stored LOO is float32: rtol=1e-6 / atol=1e-7 covers float32 quantisation cleanly.
            assert_allclose(loo[omit, site], (p0_ref, p2_ref), rtol=1e-6, atol=1e-7)

        # Direct float64 _newton_fast verification on sample-100 LOO sub-rows:
        sub = np.ascontiguousarray(rows[:100], dtype=np.float64)
        p0_ref, p1_ref, p2_ref, _ = cohort._fit_site(
            rows.copy(), 101, 100, cohort.COHORT_PRIOR, cohort.COHORT_MAX_ITERATIONS, cohort.COHORT_TOLERANCE,
            ref_full[0], ref_full[1], ref_full[2],
        )
        # Starting undamped Newton from ref_full overshoots to ~5e-12 on iter 0; must return ok=False
        # (delegating to _fit_site) and NEVER falsely declare convergence at ~1e-11!
        _, _, _, ok_overshoot = cohort._newton_fast(
            sub, 100, cohort.COHORT_PRIOR, cohort.COHORT_TOLERANCE, ref_full[0], ref_full[1], ref_full[2]
        )
        assert ok_overshoot is False

        # Directly feeding a boundary-crushed ~5e-12 start must also NEVER falsely converge!
        eps = 5e-12
        crushed = [0.5 * (1.0 - eps), 0.5 * (1.0 - eps), 0.5 * (1.0 - eps)]
        zero_coord = perms[site].index(0)
        crushed[zero_coord] = eps
        _, _, _, ok_crushed = cohort._newton_fast(
            sub, 100, cohort.COHORT_PRIOR, cohort.COHORT_TOLERANCE, crushed[0], crushed[1], crushed[2]
        )
        assert ok_crushed is False

        # From an interior start inside the quadratic basin, _newton_fast converges in float64
        # to the exact _fit_site MAP within rtol=1e-9 / atol=1e-10.
        near = np.array([p0_ref, p1_ref, p2_ref], dtype=np.float64)
        near[zero_coord] *= 0.85
        near /= near.sum()
        got0, got1, got2, ok_near = cohort._newton_fast(
            sub, 100, cohort.COHORT_PRIOR, cohort.COHORT_TOLERANCE, float(near[0]), float(near[1]), float(near[2])
        )
        assert ok_near is True
        assert_allclose((got0, got1, got2), (p0_ref, p1_ref, p2_ref), rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# B-139: ancestry.child_terms + local_states + rate._class_weights
# ---------------------------------------------------------------------------


def _reference_child_terms(g, states, error, floor):
    """Verbatim reference of the original 10x10 Python child_terms loop."""
    def two_allele(arr, t1, t2):
        return (1 - t1) * (1 - t2) * arr[..., 0] + (t1 * (1 - t2) + t2 * (1 - t1)) * arr[..., 1] + t1 * t2 * arr[..., 2]

    G = len(ancestry.CONFIGURATIONS)
    out = np.empty(g.shape[:2] + (G * G,))
    for hu, (_, _, ua, ub) in enumerate(ancestry.CONFIGURATIONS):
        for hv, (_, _, va, vb) in enumerate(ancestry.CONFIGURATIONS):
            term = np.zeros(g.shape[:2])
            term += states[..., 0] * (two_allele(g, ua, va) if ua is not None and va is not None else error)
            term += states[..., 2] * (two_allele(g, ub, vb) if ub is not None and vb is not None else error)
            w1 = ancestry._GIVES_A[hu] * (1 - ancestry._GIVES_A[hv])
            w2 = (1 - ancestry._GIVES_A[hu]) * ancestry._GIVES_A[hv]
            if w1 + w2 > 0:
                mixed = 0.0
                if w1 > 0:
                    mixed = mixed + w1 * two_allele(g, ua, vb)
                if w2 > 0:
                    mixed = mixed + w2 * two_allele(g, ub, va)
                term += states[..., 1] * mixed / (w1 + w2)
            else:
                term += states[..., 1] * error
            out[..., G * hu + hv] = np.log(np.maximum(term, floor))
    return out


def test_b139_child_terms_local_states_and_parallel_class_weights_equivalence():
    """Zero-churn child_terms kernel, optional smoothed skip in local_states, and parallel
    rate._class_weights with precomputed exp(ancestry_prior) match exact references."""
    rng = np.random.default_rng(3139)
    n, m = 12, 80
    g = rng.uniform(0.0, 1.0, size=(n, m, 3))
    g[0, 0] = 0.0  # trigger floor clamp
    states = rng.dirichlet([1.0, 1.0, 1.0], size=(n, m))
    g_ro = g.copy()
    g_ro.flags.writeable = False

    got_ct = ancestry.child_terms(g_ro, states, 0.01, 1e-12)
    want_ct = _reference_child_terms(g, states, 0.01, 1e-12)
    # Exact dyadic coefficients + math.log agree to ~1e-15; rtol=1e-9 / atol=1e-10 covers float ULP drift.
    assert_allclose(got_ct, want_ct, rtol=1e-9, atol=1e-10)
    # Exact (hu, hv) symmetry by construction.
    assert_array_equal(got_ct.reshape(n, m, 10, 10), np.swapaxes(got_ct.reshape(n, m, 10, 10), 2, 3))

    # local_states with empty (0, 0, 3) smoothed matches full smoothed's others bit-for-bit.
    em = rng.uniform(0.05, 1.0, size=(n, m, 3))
    shares = rng.dirichlet([1.0, 1.0, 1.0], size=n)
    coords = np.linspace(0.0, 0.5, m)
    o_full, sm_full = np.empty((n, m, 3)), np.empty((n, m, 3))
    o_skip = np.empty((n, m, 3))
    ancestry.local_states(em, shares, coords, 2.0, o_full, sm_full)
    ancestry.local_states(em, shares, coords, 2.0, o_skip, np.empty((0, 0, 3), dtype=np.float64))
    # Computed float64 leave-one-out states: rtol=1e-9 / atol=1e-10 well above float64 ULP drift.
    assert_allclose(o_skip, o_full, rtol=1e-9, atol=1e-10)

    # Parallel rate._class_weights across M=2400 sites (forces n_chunks > 1) matches serial class_family_table.
    M_big, K_cls, G = 2400, 6, 10
    anc_child = rng.uniform(-3.0, 0.0, size=(8, M_big, G * G))
    anc_prior = np.log(rng.dirichlet(np.ones(G), size=(K_cls, M_big)))
    anc_post = np.log(rng.dirichlet(np.ones(G), size=(8, M_big)))
    laws = np.ascontiguousarray(np.exp(anc_prior))
    terms = SimpleNamespace(
        ancestry_child=anc_child,
        ancestry_prior=anc_prior,
        ancestry_posterior=anc_post,
        ancestry_composition=None,
    )
    rows = np.array([0, 1, 2, 3], dtype=np.int64)
    member_sum = np.ascontiguousarray(anc_child[rows].sum(0))

    for u, v in ((-1, -1), (4, -1), (-1, 5), (4, 5)):
        slot_w, both_w = rate._class_weights(terms, rows, (u, v), laws=laws)
        # Reference single-chunk class_family_table.
        post_ref = np.zeros((2, M_big, G))
        if u >= 0:
            post_ref[0] = anc_post[u]
        if v >= 0:
            post_ref[1] = anc_post[v]
        ref_both = np.empty((K_cls, K_cls))
        class_kernels.class_family_table(member_sum, member_sum, 0.0, -1, -1, laws, post_ref, 0, M_big, ref_both)
        ref_both = np.exp(ref_both - ref_both.max())
        ref_both /= ref_both.sum()
        assert_allclose(both_w, ref_both, rtol=1e-9, atol=1e-10)

        a = 0 if u >= 0 else -1
        b = 1 if v >= 0 else -1
        ref_slot = np.empty((K_cls if a < 0 else 1, K_cls if b < 0 else 1))
        class_kernels.class_family_table(member_sum, member_sum, 0.0, a, b, laws, post_ref, 0, M_big, ref_slot)
        ref_slot = np.exp(ref_slot - ref_slot.max())
        ref_slot /= ref_slot.sum()
        assert_allclose(slot_w, ref_slot, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# Strict Numba @kernel declaration, cache=True, and zero undeclared dispatch audit
# ---------------------------------------------------------------------------


def test_w3e_all_modified_kernels_declare_cache_and_zero_undeclared_overloads():
    """Every @kernel in Wave 3E modified modules declares cache=True, has zero duplicate overloads,
    and compiled zero undeclared overloads during the suite above."""
    watched = {
        "haplotype_reconstruction.science.evidence.likelihoods",
        "haplotype_reconstruction.science.evidence.quality.site_quality",
        "haplotype_reconstruction.science.evidence.quality.sample_quality",
        "haplotype_reconstruction.contracts.likelihoods",
        "haplotype_reconstruction.science.shared.calibration",
        "haplotype_reconstruction.science.shared.copying_model",
        "haplotype_reconstruction.science.shared.cohort",
        "haplotype_reconstruction.science.relatedness.ancestry",
        "haplotype_reconstruction.science.relatedness.rate",
    }
    found_modules = set()
    undeclared = []
    for decl in declarations():
        if decl.module not in watched:
            continue
        found_modules.add(decl.module)
        assert decl.cache is True, f"{decl.module}.{decl.function} missing cache=True"
        assert len(decl.overloads) == len(set(decl.overloads)), f"{decl.module}.{decl.function} has duplicate overloads"
        declared = set(decl.overloads)
        for sig in decl.dispatcher.signatures:
            if sig not in declared:
                undeclared.append((decl.module, decl.function, sig))
    assert found_modules == watched
    assert not undeclared, f"Undeclared compiled Numba overloads: {undeclared}"
