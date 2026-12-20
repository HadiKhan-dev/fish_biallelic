"""H1 unit and integration tests: map-free ContigEvidence schema 6, site_information,
and dynamic partition_blocks wiring into observation (configured map) and discovery (working map).
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.discovery import DiscoveryPlan, UnexplainedCopyEstimate
from haplotype_reconstruction.contracts.evidence import ContigEvidence
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap, GeneticMapSet
from haplotype_reconstruction.contracts.payload import to_payload
from haplotype_reconstruction.contracts.relatedness import RecombinationRateEstimate, RelatednessFamilies
from haplotype_reconstruction.contracts.source import ContigReads
from haplotype_reconstruction.core.digest import json_digest
from haplotype_reconstruction.core.errors import InputError, InvariantError
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.discovery import blocks as discovery_blocks
from haplotype_reconstruction.science.discovery.blocks import partition_blocks
from haplotype_reconstruction.science.discovery.parameters import BlockPartitionParameters, DiscoveryParameters
from haplotype_reconstruction.science.evidence.parameters import EvidenceParameters
from haplotype_reconstruction.science.evidence.quality.parameters import SampleQualityParameters, SiteQualityParameters
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters
from haplotype_reconstruction.science.evidence.run import prepare_contig
from haplotype_reconstruction.science.observation.parameters import ObservationParameters
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.shared import information as shared_info
from haplotype_reconstruction.stages.catalog import STAGES
from haplotype_reconstruction.stages.discovery import records as discovery_records
from haplotype_reconstruction.stages.discovery import tasks as discovery_tasks_mod
from haplotype_reconstruction.stages.evidence import records as evidence_records
from haplotype_reconstruction.stages.framework import Expansion, ResultRef, TaskKey
from haplotype_reconstruction.stages.graph import stage_kernel_modules
from haplotype_reconstruction.stages.observation import records as observation_records
from haplotype_reconstruction.stages.observation import tasks as observation_tasks
from haplotype_reconstruction.stages.relatedness import families_records
from haplotype_reconstruction.store.container import CheckpointFile, CheckpointMismatch
from haplotype_reconstruction.store.identity import code_dependency_identity
from haplotype_reconstruction.store.protocol import NumericalPolicy, bind_payload_identity, publish, read_items, resume
from haplotype_reconstruction.store.store import CheckpointStore

pytestmark = pytest.mark.method_unit("ec26")


def _synthetic_reads(
    contig: str = "c1",
    *,
    seed: int = 4401,
    n_samples: int = 16,
    n_sites: int = 90,
    spacing_bp: int = 10_000,
    k_founders: int = 3,
) -> ContigReads:
    """Create a polymorphic synthetic contig with distinct founders, clear segregation, and deterministic depths."""
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, 2, size=(k_founders, n_sites), dtype=np.int8)
    for j in range(n_sites):
        truth[0, j] = 0
        truth[1, j] = 1
        truth[2, j] = j % 2
    counts = np.zeros((n_samples, n_sites, 2), dtype=np.int32)
    for s in range(n_samples):
        fa = s % k_founders
        fb = (s + 1) % k_founders
        dosage = truth[fa].astype(np.int64) + truth[fb].astype(np.int64)
        for j in range(n_sites):
            if dosage[j] == 0:
                counts[s, j] = (8, 0)
            elif dosage[j] == 2:
                counts[s, j] = (0, 8)
            else:
                counts[s, j] = (4, 4)
    positions = (np.arange(n_sites, dtype=np.int64) + 1) * spacing_bp
    sample_ids = tuple(f"s{i:02d}" for i in range(n_samples))
    return ContigReads(contig, sample_ids, positions, counts)


def _ev_params() -> EvidenceParameters:
    return EvidenceParameters(
        read_model=ReadModelParameters(enabled=False),
        site_quality=SiteQualityParameters(enabled=False),
        sample_quality=SampleQualityParameters(enabled=False),
    )


def _execute_expansion(expansion: Expansion):
    """Run an Expansion's subtasks + gather synchronously in topological order (for unit tests)."""
    values = {}
    all_tasks = (*expansion.subtasks, expansion.gather)

    def _resolve(obj):
        if isinstance(obj, ResultRef):
            return values[obj.task]
        if isinstance(obj, tuple):
            return tuple(_resolve(item) for item in obj)
        if isinstance(obj, list):
            return [_resolve(item) for item in obj]
        if isinstance(obj, dict):
            return {k: _resolve(v) for k, v in obj.items()}
        return obj

    for task in all_tasks:
        args = _resolve(task.args)
        kwargs = _resolve(task.kwargs)
        values[task.key] = task.function(*args, **kwargs)
    return values[expansion.gather.key]


def _init_store_and_manifest(
    tmp_path,
    reads_by_contig: dict[str, ContigReads],
    maps: GeneticMapSet,
    *,
    discovery: DiscoveryParameters | None = None,
    rate_estimate: str = "veto",
):
    """Create a real CheckpointStore, bind payloads, publish SCHEMA=4 evidence, and write the run manifest."""
    ev_params = _ev_params()
    disc_params = DiscoveryParameters() if discovery is None else discovery
    rel_params = FamilyParameters(rate_estimate=rate_estimate)
    contigs = tuple(reads_by_contig.keys())
    sample_ids = next(iter(reads_by_contig.values())).sample_ids
    policy = NumericalPolicy.current()

    manifest = dict(
        schema=1,
        contigs=contigs,
        sample_ids=sample_ids,
        parameters=dict(
            evidence=to_payload(ev_params),
            discovery=to_payload(disc_params),
            relatedness=to_payload(rel_params),
        ),
        ties=dict(reverse=False, keep=()),
        numerical_policy=to_payload(policy),
        map_identities={c: json_digest(maps.identity(c)) for c in contigs},
        map_documents={c: maps.identity(c) for c in contigs},
    )
    store = CheckpointStore(tmp_path)
    store.bind_run_manifest(manifest)
    prepared_by_contig = {}
    for c, reads in reads_by_contig.items():
        file = store.contig(c)
        pid = f"payload-{c}"
        bind_payload_identity(file, pid)
        derivation = evidence_records.expected(store, manifest, product="evidence", contig=c).identity
        prepared = prepare_contig(reads, ev_params)
        evidence_records.write(file, prepared, derivation, payload_identity=pid)
        prepared_by_contig[c] = prepared
    return store, manifest, prepared_by_contig, ev_params, disc_params


def _publish_adopted_rate(store: CheckpointStore, manifest: dict, adopted_rate_cm_per_mb: float, supplied_rate: float):
    """Publish a real relatedness/families checkpoint adopting ``adopted_rate_cm_per_mb``."""
    contigs = tuple(manifest["contigs"])
    n = len(manifest["sample_ids"])
    rate = RecombinationRateEstimate(
        estimate_cm_per_mb=float(adopted_rate_cm_per_mb),
        interval_low_cm_per_mb=float(adopted_rate_cm_per_mb) * 0.9,
        interval_high_cm_per_mb=float(adopted_rate_cm_per_mb) * 1.1,
        interval_kind="profile",
        meioses=64,
        determined_sites=200.0,
        error_rate=0.005,
        artefact_rate_per_mb=0.0,
        artefact_length_kb=0.0,
        at_grid_edge=False,
        contigs=contigs,
        per_chromosome_cm_per_mb=np.full(len(contigs), adopted_rate_cm_per_mb, dtype=np.float64),
        family=np.array([0], dtype=np.int64),
        family_members=np.array([n], dtype=np.int64),
        family_model=("full_sib",),
        family_pairs=np.array([n * (n - 1) // 2], dtype=np.int64),
        family_sites=np.array([200.0], dtype=np.float64),
        family_estimate_cm_per_mb=np.array([adopted_rate_cm_per_mb], dtype=np.float64),
        family_status=("ok",),
        family_inconsistency=np.array([0.0], dtype=np.float64),
        gate_passed=True,
        gate_reason="ok",
        supplied_rate_cm_per_mb=float(supplied_rate),
        rate_estimate="adopt",
        map_free_contigs=contigs,
        decision="adopted",
        decision_reason="adopted_in_test",
        working_rate_cm_per_mb=float(adopted_rate_cm_per_mb),
        warning="",
    )
    product = RelatednessFamilies(
        sample_ids=tuple(manifest["sample_ids"]),
        contigs=contigs,
        family=np.zeros(n, dtype=np.int64),
        parents=np.full((1, 2), -1, dtype=np.int64),
        member_support=np.ones(n, dtype=np.float64),
        parent_support=np.full((1, 2), np.nan, dtype=np.float64),
        half_sib=np.zeros((0, 2), dtype=np.int64),
        half_sib_gain=np.zeros(0, dtype=np.float64),
        loglik=-10.0,
        sweeps=1,
        converged=True,
        family_sites=200,
        chromosome_sites=tuple(100 for _ in contigs),
        support_units=1,
        rate=rate,
    )
    req = families_records.expected(store, manifest, product="families")
    families_records.write(store.run, product, req.identity)


def test_h1_evidence_schema_4_contract_roundtrip_and_schema_3_rejection(tmp_path):
    """ContigEvidence schema 6 drops block_spans, stores frozen site_information, round-trips
    through CheckpointFile (dense + paired), and rejects legacy schema == 3 records cleanly."""
    reads = _synthetic_reads("c1", n_samples=12, n_sites=64)
    prepared = prepare_contig(reads, _ev_params())
    ev = prepared.evidence

    assert ev.schema == 6
    assert evidence_records.SCHEMA == 6
    assert not hasattr(ev, "block_spans")
    assert not hasattr(ev, "n_blocks")
    assert not hasattr(ev, "block")
    assert ev.site_information.dtype == np.float64
    assert ev.site_information.shape == (reads.n_sites,)
    assert not ev.site_information.flags.writeable
    assert np.all(ev.site_information > 0.0)  # all sites are cleanly polymorphic

    # Wrong shape on site_information fails loudly in __post_init__.
    with pytest.raises(ValueError, match="site_information must have shape"):
        replace(ev, site_information=np.zeros(reads.n_sites - 1, dtype=np.float64))

    # Round-trip via CheckpointFile (paired/coded via load; A38-D09 retired dead load_dense).
    file = CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    ident = evidence_records.identity(_ev_params(), "pid-1", ev.sample_ids)
    evidence_records.write(file, prepared, ident, payload_identity="pid-1")
    loaded = evidence_records.load(file, expected_identity=ident)
    assert loaded.schema == 6
    assert_array_equal(loaded.site_information, ev.site_information)  # stored array round trip
    assert not loaded.site_information.flags.writeable

    # Legacy schema 3 to 5 records are rejected before constructing ContigEvidence or reading items.
    for old_schema in (3, 4, 5):
        legacy = CheckpointFile(tmp_path / f"legacy_{old_schema}.ckpt", kind="contig", name="c1")
        publish(
            legacy,
            evidence_records.EVIDENCE,
            ident,
            dict(
                schema=old_schema,
                gl_encoding="dense",
                contig="c1",
                sample_ids=list(ev.sample_ids),
                payload_identity="pid-1",
                positions=ev.positions,
                discovery_sites=ev.discovery_sites,
                founder_excluded=ev.founder_excluded,
            ),
        )
        with pytest.raises(InputError, match=f"schema {old_schema}"):
            evidence_records.complete(legacy, ident)
        with pytest.raises(InputError, match=f"schema {old_schema}"):
            evidence_records.load(legacy, expected_identity=ident)
        with pytest.raises(InputError, match=f"schema {old_schema}"):
            evidence_records.load_arrays(legacy, ("positions",), expected_identity=ident)


def test_h1_site_information_degenerate_zeros_founder_exclusion_and_swap_invariance(monkeypatch):
    """prepare_contig computes site_information on the founder-view active cohort: exact 0 on
    monomorphs, fixed-het paralogs, unobserved sites, and non-discovery sites; excludes both
    all-zero-depth samples and QC-flagged samples (founder_excluded); validates input shapes;
    and preserves bitwise 0/1 REF/ALT swap invariance on site_information and partition_blocks."""
    from haplotype_reconstruction.science.evidence import run as evidence_run

    assert discovery_blocks.site_information is shared_info.site_information

    base = _synthetic_reads("c1", n_samples=16, n_sites=60)
    counts = np.array(base.counts, copy=True)
    # Site 0: monomorphic 0/0; Site 1: monomorphic 1/1; Site 2: fixed-het 0/1 paralog;
    # Site 3: all unobserved (0 depth); Site 4: non-discovery (total depth 4 < 5).
    counts[:, 0] = (8, 0)
    counts[:, 1] = (0, 8)
    counts[:, 2] = (5, 5)
    counts[:, 3] = (0, 0)
    counts[:, 4] = (0, 0)
    counts[0, 4] = (2, 0)
    counts[1, 4] = (0, 2)  # total depth 4 < minimum_total_depth (5)
    # Sample 15: completely unobserved across the entire contig (must be inactive, excluded from N_act).
    counts[-1, :] = (0, 0)

    reads = replace(base, counts=counts)
    ev = prepare_contig(reads, _ev_params()).evidence
    # Exact zero by construction on all 5 degenerate / non-discovery sites.
    assert_array_equal(ev.site_information[:5], np.zeros(5, dtype=np.float64))
    assert np.all(ev.site_information[5:] > 0.2)

    # Active count excludes the all-zero-depth sample (15 active out of 16); verify exact match to both
    # dense and PairArray paths (no eager full-contig dense projection on PairArray).
    gl_dense = np.asarray(
        ev.likelihoods if isinstance(ev.likelihoods, np.ndarray) else ev.likelihoods.gather(slice(None), slice(None)),
        dtype=np.float64,
    )
    obs_dense = np.asarray(
        ev.observed if isinstance(ev.observed, np.ndarray) else ev.observed.materialise(),
        dtype=np.bool_,
    )
    direct = shared_info.site_information(gl_dense, obs_dense, ev.cohort_frequencies, discovery_sites=ev.discovery_sites)
    direct_pair = shared_info.site_information(
        ev.likelihoods, ev.observed, ev.cohort_frequencies, discovery_sites=ev.discovery_sites, chunk_sites=17
    )
    direct_swap = shared_info.site_information(
        np.ascontiguousarray(gl_dense[..., ::-1]),
        obs_dense,
        np.ascontiguousarray(ev.cohort_frequencies[..., ::-1]),
        discovery_sites=ev.discovery_sites,
    )
    assert_array_equal(direct, ev.site_information)  # exact by construction: same founder-view inputs
    assert_array_equal(direct_pair, ev.site_information)  # exact by construction: chunked PairArray matches dense
    assert_array_equal(direct, direct_swap)  # exact by construction: symmetric 0/2 summation

    # Explicitly test non-empty founder_excluded in prepare_contig: flagging sample 1 excludes it from both
    # cohort_frequencies and site_information (exact match to founder_view() and to zeroing sample 1's counts).
    real_filter_sites = evidence_run.filter_sites
    flagged_mask = np.zeros(reads.n_samples, dtype=bool)
    flagged_mask[1] = True

    def filter_with_exclusion(*args, **kwargs):
        site_dec, _samples, sharing = real_filter_sites(*args, **kwargs)
        return site_dec, SimpleNamespace(
            applied=True, significance_threshold=30.0, lrt=40.0 * flagged_mask, flagged=flagged_mask
        ), sharing

    monkeypatch.setattr(evidence_run, "filter_sites", filter_with_exclusion)
    ev_excl = prepare_contig(reads, _ev_params()).evidence
    monkeypatch.undo()

    assert_array_equal(ev_excl.founder_excluded, flagged_mask)
    fv = ev_excl.founder_view()
    info_from_fv = shared_info.site_information(
        fv.likelihoods, fv.observed, fv.cohort_frequencies, discovery_sites=fv.discovery_sites
    )
    assert_array_equal(ev_excl.site_information, info_from_fv)  # exact match to founder_view()

    # Zeroing sample 1's reads (while keeping discovery_sites identical) must yield identical cohort & site_info.
    counts_no_s1 = counts.copy()
    counts_no_s1[1, :] = (0, 0)
    ev_no_s1 = prepare_contig(replace(reads, counts=counts_no_s1), _ev_params()).evidence
    assert_array_equal(ev_no_s1.discovery_sites, ev_excl.discovery_sites)
    assert_allclose(ev_excl.cohort_frequencies, ev_no_s1.cohort_frequencies, rtol=1e-9, atol=1e-10)
    assert_allclose(ev_excl.site_information, ev_no_s1.site_information, rtol=1e-9, atol=1e-10)

    # Explicit shape validation errors in site_information and DiscoveryPlan.
    with pytest.raises(ValueError, match="likelihoods must have shape"):
        shared_info.site_information(gl_dense[:-1], obs_dense, ev.cohort_frequencies)
    with pytest.raises(ValueError, match="discovery_sites must have shape"):
        shared_info.site_information(gl_dense, obs_dense, ev.cohort_frequencies, discovery_sites=np.ones(5, dtype=bool))
    with pytest.raises(ValueError, match="active_samples must have shape"):
        shared_info.site_information(gl_dense, obs_dense, ev.cohort_frequencies, active_samples=np.ones(5, dtype=bool))
    with pytest.raises(InvariantError, match="shape \\(B, 2\\)"):
        DiscoveryPlan(blocks=2, block_spans=np.array([0, 10, 10, 20], dtype=np.int64))
    with pytest.raises(InvariantError, match="shape \\(B, 2\\)"):
        DiscoveryPlan(blocks=1, block_spans=np.zeros((1, 3), dtype=np.int64))
    empty_plan = DiscoveryPlan(blocks=0, block_spans=np.zeros((0,), dtype=np.int64))
    assert empty_plan.block_spans.shape == (0, 2)

    # End-to-end prepare_contig under 0/1 REF/ALT swap agrees within float rounding and gives identical blocks.
    swapped_reads = replace(reads, counts=np.ascontiguousarray(counts[..., ::-1]))
    ev_sw = prepare_contig(swapped_reads, _ev_params()).evidence
    # Upstream cohort EM adds 1-2 ULP rounding (~2e-16); 1e-10 is far above float noise and far below 25 nats.
    assert_allclose(ev_sw.site_information, ev.site_information, rtol=1e-9, atol=1e-10)
    gmap = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=10.0)
    spans_orig = partition_blocks(ev.positions, gmap, ev.site_information, ev.discovery_sites)
    spans_swap = partition_blocks(ev_sw.positions, gmap, ev_sw.site_information, ev_sw.discovery_sites)
    assert_array_equal(spans_orig, spans_swap)


def test_h1_observation_pilot_counts_uses_selective_reads_and_configured_map(tmp_path, monkeypatch):
    """pilot_counts reads ONLY (schema, positions, discovery_sites, site_information) without
    materialising dense GLs/counts, reflects configured_map changes, and binds all analysed maps."""
    reads = {
        "c1": _synthetic_reads("c1", seed=101, n_samples=12, n_sites=120, spacing_bp=5_000),
        "c2": _synthetic_reads("c2", seed=102, n_samples=12, n_sites=120, spacing_bp=5_000),
    }
    maps_slow = GeneticMapSet(default_rate_cm_per_mb=0.5)
    maps_fast = GeneticMapSet(default_rate_cm_per_mb=10.0)
    disc = DiscoveryParameters(blocks=BlockPartitionParameters(min_information_nats=10.0, target_morgans=0.0025))
    store, manifest, _, _, _ = _init_store_and_manifest(tmp_path, reads, maps_slow, discovery=disc)
    obs = ObservationParameters(minimum_contig_blocks=1, minimum_run_blocks=2, maximum_run_blocks=100, pilot_share=0.5)

    requested_items: list[tuple[str, ...]] = []
    real_read_items = observation_tasks.read_items

    def spy_read_items(file, key, ident, items, *args, **kwargs):
        requested_items.append(tuple(items))
        return real_read_items(file, key, ident, items, *args, **kwargs)

    monkeypatch.setattr(observation_tasks, "read_items", spy_read_items)
    counts_slow = observation_tasks.pilot_counts(store, manifest, obs, maps_slow, discovery=disc)
    assert len(requested_items) == 2
    for items in requested_items:
        assert set(items) == {"schema", "positions", "discovery_sites", "site_information"}
        assert "likelihoods" not in items and "block_spans" not in items and "counts" not in items

    # Higher configured map rate produces more Morgan blocks -> higher pilot counts.
    counts_fast = observation_tasks.pilot_counts(store, manifest, obs, maps_fast, discovery=disc)
    assert counts_fast["c1"] > counts_slow["c1"]
    assert counts_fast["c2"] > counts_slow["c2"]

    # Changing ANY analysed contig's configured map invalidates observation_fits identities for all contigs.
    id_c1_before = observation_records.expected(store, manifest, product="fits", contig="c1").identity
    manifest_changed_c2 = dict(
        manifest,
        map_identities={**manifest["map_identities"], "c2": json_digest(maps_fast.identity("c2"))},
    )
    id_c1_after = observation_records.expected(store, manifest_changed_c2, product="fits", contig="c1").identity
    assert id_c1_before != id_c1_after


def test_h1_observation_configured_vs_discovery_working_map_adopt_resume_and_mismatch(tmp_path, monkeypatch):
    """End-to-end H1 flow under rate_estimate = 'adopt':
    1. observation_fits partitions blocks on configured_map (0.5 cM/Mb) before relatedness.
    2. relatedness adopts a 20x higher working rate (10.0 cM/Mb).
    3. discovery partitions blocks on working_maps (strictly more blocks!), stores DiscoveryPlan(schema=2,
       block_spans=...), and publishes all blocks.
    4. Downstream readers (result_reader, copy_mass) verify and decode discovery WITHOUT needing GeneticMapSet.
    5. Resume returns zero block tasks; partial scatter executes only missing blocks; changed map raises
       CheckpointMismatch; legacy schema=1 DiscoveryPlan is rejected.
    """
    reads = {
        "c1": _synthetic_reads("c1", seed=201, n_samples=12, n_sites=80, spacing_bp=5_000),
        "c2": _synthetic_reads("c2", seed=202, n_samples=12, n_sites=80, spacing_bp=5_000),
    }
    configured_maps = GeneticMapSet(default_rate_cm_per_mb=0.5)
    disc = DiscoveryParameters(blocks=BlockPartitionParameters(min_information_nats=8.0, target_morgans=0.0025))
    store, manifest, prepared, ev_params, disc_params = _init_store_and_manifest(
        tmp_path, reads, configured_maps, discovery=disc, rate_estimate="adopt"
    )
    resolved = SimpleNamespace(parameters=SimpleNamespace(evidence=ev_params, discovery=disc_params))
    ties = TieSettings()

    # Step 1: Run observation_fits on configured_maps (0.5 cM/Mb) for both contigs, then publish_observation.
    for c in ("c1", "c2"):
        exp = observation_tasks.run(str(tmp_path), "fits", c, resolved, configured_maps, ties, cores=2)
        assert isinstance(exp, Expansion)
        _execute_expansion(exp)
    observation_tasks.run(str(tmp_path), "observation", None, resolved, configured_maps, ties, cores=1)
    obs_record = observation_records.load(store, manifest)
    assert obs_record["cells"] > 0

    # Verify observation_fits partitioned blocks on configured_map (0.5 cM/Mb).
    ev_c1 = prepared["c1"].evidence
    conf_spans = partition_blocks(
        ev_c1.positions, configured_maps.for_contig("c1"), ev_c1.site_information, ev_c1.discovery_sites, disc.blocks
    )
    assert len(obs_record["blocks"]["c1"]) <= len(conf_spans)

    # Step 2: Relatedness adopts 10.0 cM/Mb -> strictly more Morgan blocks than configured 0.5 cM/Mb.
    adopted_rate = 10.0
    _publish_adopted_rate(store, manifest, adopted_rate, supplied_rate=0.5)
    working_map_c1 = configured_maps.with_fallback_rate(adopted_rate).for_contig("c1")
    work_spans = partition_blocks(
        ev_c1.positions, working_map_c1, ev_c1.site_information, ev_c1.discovery_sites, disc.blocks
    )
    assert len(work_spans) > len(conf_spans)

    # Step 3: Run discovery on c1 — partitions on working_maps (10.0 cM/Mb) and persists DiscoveryPlan(schema=2).
    disc_exp = discovery_tasks_mod.run(str(tmp_path), "c1", resolved, configured_maps, ties, cores=2)
    assert isinstance(disc_exp, Expansion)
    assert len(disc_exp.subtasks) == 1 + len(work_spans)  # 1 plan task + B working-map block tasks
    _execute_expansion(disc_exp)

    # Step 4: Downstream readers verify plan & blocks WITHOUT passing maps at all!
    reader = discovery_records.result_reader(store, manifest, product="discovery", contig="c1")
    assert reader is not None
    assert reader.blocks == len(work_spans)
    plan_rec = resume(store.contig("c1"), discovery_records.PLAN, reader.identity)
    assert plan_rec is not None
    plan = discovery_records.PlanAdapter().decode(plan_rec.payload)
    assert plan.schema == 2
    assert plan.blocks == len(work_spans)
    assert_array_equal(plan.block_spans, work_spans)

    decoded = reader.decode(plan_rec.payload)
    assert len(decoded) == len(work_spans)
    for idx, block in enumerate(decoded):
        assert block is not None
        assert block.block == idx
        assert block.site_start == int(work_spans[idx, 0])
        assert len(block.positions) == int(work_spans[idx, 1] - work_spans[idx, 0])

    cm = discovery_records.copy_mass(store, manifest, "c1")
    assert cm == UnexplainedCopyEstimate.of(decoded)

    # Step 5a: Resume when complete emits zero subtasks (does not re-load dense evidence GLs or recompute blocks).
    monkeypatch.setattr(
        discovery_tasks_mod, "discover_block", lambda *a, **kw: pytest.fail("completed discovery recomputed")
    )
    resumed_exp = discovery_tasks_mod.run(str(tmp_path), "c1", resolved, configured_maps, ties, cores=2)
    assert resumed_exp.subtasks == ()
    receipts = resumed_exp.gather.function(*resumed_exp.gather.args, **resumed_exp.gather.kwargs)
    assert len(receipts) == 1 + len(work_spans)
    monkeypatch.undo()

    # Step 5b: Partial/scatter resume on c2 (plan + block 0 written, remaining blocks missing).
    c2_exp = discovery_tasks_mod.run(str(tmp_path), "c2", resolved, configured_maps, ties, cores=2)
    assert len(c2_exp.subtasks) >= 3  # plan + >= 2 blocks
    plan_task, first_block_task = c2_exp.subtasks[0], c2_exp.subtasks[1]
    plan_task.function(*plan_task.args, **plan_task.kwargs)
    first_block_task.function(*first_block_task.args, **first_block_task.kwargs)
    # Domain is incomplete -> result_reader returns None.
    assert discovery_records.result_reader(store, manifest, product="discovery", contig="c2") is None
    # Re-entering runs only the remaining missing blocks (block 0 resumes without calling discover_block).
    called_blocks: list[int] = []
    real_discover = discovery_tasks_mod.discover_block

    def spy_discover(block_ev, *args, **kwargs):
        called_blocks.append(int(block_ev.block))
        return real_discover(block_ev, *args, **kwargs)

    monkeypatch.setattr(discovery_tasks_mod, "discover_block", spy_discover)
    c2_resume = discovery_tasks_mod.run(str(tmp_path), "c2", resolved, configured_maps, ties, cores=2)
    _execute_expansion(c2_resume)
    assert 0 not in called_blocks  # block 0 resumed from checkpoint
    assert len(called_blocks) == len(c2_exp.subtasks) - 2  # only missing blocks computed
    assert discovery_records.result_reader(store, manifest, product="discovery", contig="c2") is not None

    # Step 5c: Changed map triggers CheckpointMismatch on result_reader (stale plan refused).
    stale_manifest = dict(
        manifest,
        parameters={**manifest["parameters"], "relatedness": to_payload(FamilyParameters(rate_estimate="veto"))},
    )
    with pytest.raises(CheckpointMismatch):
        discovery_records.result_reader(store, stale_manifest, product="discovery", contig="c1")

    # Step 5d: Legacy DiscoveryPlan (schema=1, no block_spans) is rejected by PlanAdapter.
    with pytest.raises(InputError, match="schema 1"):
        discovery_records.PlanAdapter().decode({"schema": 1, "blocks": 2})


def test_h1_shared_information_kernel_catalog_dependencies_and_overloads():
    """science.shared.information is registered in STAGES kernel closures for evidence, observation_fits,
    discovery and sites, tracked by code_dependency_identity, and has zero undeclared Numba overloads."""
    target_mod = "haplotype_reconstruction.science.shared.information"

    for stage_name in ("evidence", "observation_fits", "discovery", "sites"):
        assert "shared.information" in STAGES[stage_name].kernels
        kmods = stage_kernel_modules(SimpleNamespace(key=TaskKey(stage_name, "contig", "c1")))
        assert target_mod in kmods, f"{target_mod} missing from stage_kernel_modules({stage_name!r})"

    for root in ("science.evidence.run", "stages.observation.tasks", "stages.discovery.tasks"):
        cid = code_dependency_identity((root,))
        assert target_mod in cid.modules, f"{target_mod} missing from code_dependency_identity({root!r})"

    # Exercise both writable/frozen and dense/coded paths, then verify zero undeclared overloads.
    reads = _synthetic_reads("c1", n_samples=10, n_sites=40)
    ev = prepare_contig(reads, _ev_params()).evidence
    gl = np.asarray(
        ev.likelihoods if isinstance(ev.likelihoods, np.ndarray) else ev.likelihoods.gather(slice(None), slice(None)),
        dtype=np.float64,
    )
    obs = np.asarray(ev.observed if isinstance(ev.observed, np.ndarray) else ev.observed.materialise(), dtype=np.bool_)
    shared_info.site_information(gl.copy(), obs.copy(), ev.cohort_frequencies.copy(), discovery_sites=ev.discovery_sites.copy())
    shared_info.site_information(ev.likelihoods, ev.observed, ev.cohort_frequencies, discovery_sites=ev.discovery_sites)

    undeclared = []
    for decl in declarations():
        if decl.module != target_mod:
            continue
        declared = set(decl.overloads)
        for sig in decl.dispatcher.signatures:
            if sig not in declared:
                undeclared.append((decl.module, decl.function, sig))
    assert not undeclared, f"Undeclared compiled Numba overloads: {undeclared}"


def test_qc_flag_boundary_preserves_continuous_founder_contributions(monkeypatch):
    from types import SimpleNamespace

    from haplotype_reconstruction.science.evidence import run as evidence_run

    reads = _synthetic_reads("c1", n_samples=12, n_sites=64)
    original = evidence_run.filter_sites
    delta = 0.0

    def filter_at_boundary(*args, **kwargs):
        site, _, sharing = original(*args, **kwargs)
        lrt = np.zeros(reads.n_samples)
        lrt[1] = 30.0 + delta
        return site, SimpleNamespace(applied=True, significance_threshold=30.0, lrt=lrt, flagged=lrt >= 30.0), sharing

    monkeypatch.setattr(evidence_run, "filter_sites", filter_at_boundary)
    results = []
    for delta in (-6.0, -1e-6, 1e-6, 6.0):
        prepared = prepare_contig(reads, _ev_params())
        ev = prepared.evidence
        assert prepared.decisions.sample_quality.flagged[1] == (delta >= 0)
        assert ev.founder_excluded[1] == (delta >= 6.0)
        results.append(ev)
    for name in ("site_information", "cohort_frequencies", "loo_frequencies"):
        full, below, above, absent = [getattr(ev, name) for ev in results]
        assert np.max(np.abs(full - absent)) > 1e-5
        # A 2e-6 LRT increment gives 2.5e-7 weight change. LOO storage is float32.
        assert_allclose(below, above, rtol=1e-6, atol=2e-7)
