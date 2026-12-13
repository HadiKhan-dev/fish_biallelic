"""P5a unit tests: shared run-level ``observation_counts`` stage (O(C) reads instead of O(C^2)).

Verifies:
1. Graph topology, catalog registration, ``ANALYSIS_STAGES``, workflow cuts (``relatedness`` and ``run``),
   and high execution priority for ``observation_counts``.
2. Multi-contig read count: running ``observation_counts`` followed by all ``C`` contig ``observation_fits``
   expansions performs strictly ``C`` selective evidence reads (not ``C^2``) and zero extra reads inside
   ``observation_fits``.
3. Direct ``run(..., "fits", c, ...)`` fallback publishes ``observation/counts`` once on the first contig
   and reuses it on every subsequent contig.
4. Configured-map invalidation: changing any analysed contig's configured map changes the identity of
   ``observation_counts``, every ``observation_fits(c)``, and ``observation``, and raises ``CheckpointMismatch``
   on stale ``observation/counts``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import GeneticMapSet
from haplotype_reconstruction.contracts.payload import to_payload
from haplotype_reconstruction.contracts.source import ContigReads
from haplotype_reconstruction.core.digest import json_digest
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.engine.graph import TaskKey
from haplotype_reconstruction.science.discovery.parameters import BlockPartitionParameters, DiscoveryParameters
from haplotype_reconstruction.science.evidence.parameters import EvidenceParameters
from haplotype_reconstruction.science.evidence.quality.parameters import SampleQualityParameters, SiteQualityParameters
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters
from haplotype_reconstruction.science.evidence.run import prepare_contig
from haplotype_reconstruction.science.observation.parameters import ObservationParameters
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.stages.analysis.records import ANALYSIS_STAGES
from haplotype_reconstruction.stages.catalog import STAGES
from haplotype_reconstruction.stages.evidence import records as evidence_records
from haplotype_reconstruction.stages.framework import Expansion
from haplotype_reconstruction.stages.graph import build_graph, execution_options, stage_kernel_modules, workflow_cut
from haplotype_reconstruction.stages.observation import records as observation_records
from haplotype_reconstruction.stages.observation import tasks as observation_tasks
from haplotype_reconstruction.store.container import CheckpointMismatch
from haplotype_reconstruction.store.protocol import NumericalPolicy, bind_payload_identity
from haplotype_reconstruction.store.store import CheckpointStore

pytestmark = pytest.mark.method_unit("ob01")


def _synthetic_reads(contig: str, seed: int, n_samples: int = 10, n_sites: int = 60) -> ContigReads:
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, 2, size=(3, n_sites), dtype=np.int8)
    for j in range(n_sites):
        truth[0, j] = 0
        truth[1, j] = 1
        truth[2, j] = j % 2
    counts = np.zeros((n_samples, n_sites, 2), dtype=np.int32)
    for s in range(n_samples):
        dosage = truth[s % 3].astype(np.int64) + truth[(s + 1) % 3].astype(np.int64)
        for j in range(n_sites):
            counts[s, j] = (8, 0) if dosage[j] == 0 else ((0, 8) if dosage[j] == 2 else (4, 4))
    positions = (np.arange(n_sites, dtype=np.int64) + 1) * 10_000
    return ContigReads(contig, tuple(f"s{i:02d}" for i in range(n_samples)), positions, counts)


def _setup_multi_contig_store(tmp_path, contigs: tuple[str, ...], maps: GeneticMapSet):
    ev_params = EvidenceParameters(
        read_model=ReadModelParameters(enabled=False),
        site_quality=SiteQualityParameters(enabled=False),
        sample_quality=SampleQualityParameters(enabled=False),
    )
    disc_params = DiscoveryParameters(blocks=BlockPartitionParameters(min_information_nats=8.0, target_morgans=0.0025))
    rel_params = FamilyParameters(rate_estimate="veto")
    reads_by_c = {c: _synthetic_reads(c, seed=44150 + idx) for idx, c in enumerate(contigs)}
    sample_ids = reads_by_c[contigs[0]].sample_ids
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
        numerical_policy=to_payload(NumericalPolicy.current()),
        map_identities={c: json_digest(maps.identity(c)) for c in contigs},
        map_documents={c: maps.identity(c) for c in contigs},
    )
    store = CheckpointStore(tmp_path)
    store.bind_run_manifest(manifest)
    for c, reads in reads_by_c.items():
        file = store.contig(c)
        pid = f"payload-{c}"
        bind_payload_identity(file, pid)
        derivation = evidence_records.expected(store, manifest, product="evidence", contig=c).identity
        evidence_records.write(file, prepare_contig(reads, ev_params), derivation, payload_identity=pid)
    resolved = SimpleNamespace(parameters=SimpleNamespace(evidence=ev_params, discovery=disc_params))
    return store, manifest, resolved, disc_params


def test_p5a_graph_catalog_analysis_and_priority_wiring():
    """observation_counts sits between all analysed evidence nodes and every observation_fits(c) node."""
    contigs = ("c1", "c2", "c3")
    graph = build_graph(contigs)
    counts_key = TaskKey("observation_counts", "run", "run")
    ev_keys = tuple(TaskKey("evidence", "contig", c) for c in contigs)

    counts_node = graph.node(counts_key)
    assert counts_node.dependencies == ev_keys
    assert counts_node.content_inputs == ("maps",)

    for c in contigs:
        fit_node = graph.node(TaskKey("observation_fits", "contig", c))
        assert fit_node.dependencies == (counts_key, TaskKey("evidence", "contig", c))

    obs_node = graph.node(TaskKey("observation", "run", "run"))
    assert obs_node.dependencies == tuple(TaskKey("observation_fits", "contig", c) for c in contigs)

    # Both relatedness cut and run cut include observation_counts with top pilot priority.
    rel_cut = workflow_cut(graph, "relatedness")
    assert counts_key in rel_cut.nodes
    run_cut = workflow_cut(graph, "run", stop_after="relatedness")
    assert counts_key in run_cut.nodes
    opts = execution_options(graph, run_cut)
    assert opts["priorities"][counts_key] == opts["priorities"][TaskKey("observation", "run", "run")]

    assert "observation_counts" in STAGES
    assert "observation_counts" in ANALYSIS_STAGES
    assert "observation_counts" in observation_tasks.STAGES
    assert STAGES["observation_counts"].product == "counts"
    assert STAGES["observation_counts"].steps == ("relatedness",)
    assert "haplotype_reconstruction.science.shared.information" in stage_kernel_modules(
        SimpleNamespace(key=counts_key)
    )


def test_p5a_shared_counts_reduces_reads_from_c_squared_to_c_and_preserves_counts(tmp_path, monkeypatch):
    """For C=6 contigs, publish_counts + C observation_fits expansions perform strictly 6 selective
    evidence reads (NOT 36) and produce identical block counts to direct pilot_counts."""
    contigs = tuple(f"c{i}" for i in range(1, 7))
    maps = GeneticMapSet(default_rate_cm_per_mb=2.0)
    store, manifest, resolved, disc_params = _setup_multi_contig_store(tmp_path, contigs, maps)
    obs_params = ObservationParameters()
    expected_counts = observation_tasks.pilot_counts(store, manifest, obs_params, maps, discovery=disc_params)

    read_calls: list[str] = []
    real_read_items = observation_tasks.read_items

    def spy_read_items(file, key, ident, items, *args, **kwargs):
        read_calls.append(f"{file.name}:{key}")
        return real_read_items(file, key, ident, items, *args, **kwargs)

    monkeypatch.setattr(observation_tasks, "read_items", spy_read_items)

    # 1. Run observation_counts once -> exactly C=6 selective evidence reads.
    counts_id = observation_tasks.run(str(tmp_path), "counts", None, resolved, maps, TieSettings(), cores=1)
    assert counts_id == observation_records.expected(store, manifest, product="counts").identity
    assert len(read_calls) == len(contigs)
    assert observation_records.result_reader(store, manifest, product="counts") is not None

    # 2. Expand all 6 observation_fits -> ZERO additional selective evidence reads!
    read_calls.clear()
    for c in contigs:
        exp = observation_tasks.run(str(tmp_path), "fits", c, resolved, maps, TieSettings(), cores=1)
        assert isinstance(exp, Expansion)
        assert len(exp.subtasks) == expected_counts[c]
    assert read_calls == []

    # 3. Direct fallback (without running observation_counts first) still reads only C times total.
    alt_root = tmp_path / "fallback"
    alt_root.mkdir()
    store2, manifest2, resolved2, _ = _setup_multi_contig_store(alt_root, contigs, maps)
    read_calls.clear()
    for c in contigs:
        exp = observation_tasks.run(str(alt_root), "fits", c, resolved2, maps, TieSettings(), cores=1)
        assert isinstance(exp, Expansion)
        assert len(exp.subtasks) == expected_counts[c]
    assert len(read_calls) == len(contigs)


def test_p5a_map_change_invalidates_counts_fits_and_observation(tmp_path):
    """Changing any analysed contig's configured map invalidates observation_counts, every
    observation_fits(c), and observation, and raises CheckpointMismatch on stale observation/counts."""
    contigs = ("c1", "c2", "c3")
    maps_a = GeneticMapSet(default_rate_cm_per_mb=1.0)
    maps_b = GeneticMapSet(default_rate_cm_per_mb=5.0)
    store, manifest, resolved, _ = _setup_multi_contig_store(tmp_path, contigs, maps_a)

    observation_tasks.publish_counts(str(tmp_path), maps_a)
    id_counts_a = observation_records.expected(store, manifest, product="counts").identity
    id_fit_c1_a = observation_records.expected(store, manifest, product="fits", contig="c1").identity
    id_obs_a = observation_records.expected(store, manifest, product="observation").identity

    manifest_changed = dict(
        manifest,
        map_identities={**manifest["map_identities"], "c3": json_digest(maps_b.identity("c3"))},
    )
    id_counts_b = observation_records.expected(store, manifest_changed, product="counts").identity
    id_fit_c1_b = observation_records.expected(store, manifest_changed, product="fits", contig="c1").identity
    id_obs_b = observation_records.expected(store, manifest_changed, product="observation").identity

    assert id_counts_b != id_counts_a
    assert id_fit_c1_b != id_fit_c1_a
    assert id_obs_b != id_obs_a

    with pytest.raises(CheckpointMismatch):
        observation_records.result_reader(store, manifest_changed, product="counts")
