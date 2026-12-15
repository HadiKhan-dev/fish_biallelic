"""Wave 2B tests: lean schema-10 pedigree/prepare (B-083, B-223) and clean identities (B-220)."""

from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.evidence import ContigEvidence
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap, GeneticMapSet
from haplotype_reconstruction.contracts.painting import (
    ComponentPainting,
    Painting,
    PaintingBins,
    PaintingStates,
    PaintingTransitions,
    TrackStatus,
)
from haplotype_reconstruction.contracts.payload import from_payload, to_payload
from haplotype_reconstruction.contracts.pedigree import PreparedChromosome, PreparedComponent
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.engine.graph import Expansion
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.pedigree import budget_release, prepare as science_prepare
from haplotype_reconstruction.science.pedigree.material_parameters import MaterialParameters
from haplotype_reconstruction.science.pedigree.parameters import PedigreeParameters, PreparationParameters
from haplotype_reconstruction.stages.pedigree import prepare as prepare_stage
from haplotype_reconstruction.stages.pedigree import records as pedigree_records
from haplotype_reconstruction.stages.pedigree import tasks as pedigree_tasks
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.identity import dependency_closure
from haplotype_reconstruction.store.protocol import NumericalPolicy, publish, resume
from haplotype_reconstruction.store.store import CheckpointStore

pytestmark = pytest.mark.method_unit("pd24", "pd27")


def _synthetic_painting_and_evidence(*, read_classes: int = 1, uniform_gl: bool = False):
    """Deterministic synthetic Painting + ContigEvidence matching the pre-4.43 schema-9 baseline fixture."""
    rng = np.random.default_rng(42)
    n_samples, n_sites, n_bins, n_states = 5, 30, 3, 4
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 1000
    if uniform_gl:
        gl = np.full((n_samples, n_sites, 3), 1.0 / 3.0, dtype=np.float64)
    else:
        gl = rng.uniform(0.05, 1.0, size=(n_samples, n_sites, 3))
        gl /= gl.max(axis=-1, keepdims=True)
    obs = np.ones((n_samples, n_sites), dtype=bool)
    loo = np.full((n_samples, n_sites, 2), 0.25, dtype=np.float32)
    evidence = ContigEvidence(
        contig="chr1",
        sample_ids=tuple(f"s{i}" for i in range(n_samples)),
        positions=positions,
        counts=np.ones((n_samples, n_sites, 2), dtype=np.int32),
        likelihoods=gl,
        observed=obs,
        discovery_sites=np.ones(n_sites, dtype=bool),
        founder_excluded=np.zeros(n_samples, dtype=bool),
        site_information=np.ones(n_sites, dtype=np.float64),
        cohort_frequencies=np.full((n_sites, 3), 1.0 / 3.0, dtype=np.float64),
        loo_frequencies=loo,
        payload_identity="test",
    )
    named_alleles = rng.integers(0, 2, size=(n_states - 1, n_sites), dtype=np.int8)
    states = PaintingStates(
        positions=positions,
        site_indices=np.arange(n_sites, dtype=np.int64),
        named_alleles=named_alleles,
        background_frequency=np.full(n_sites, 0.5, dtype=np.float64),
        classes=((0,), (1,), (2,)),
    )
    bins = PaintingBins(
        edges=np.array([1000, 11000, 21000, 31000], dtype=np.int64),
        centers=np.array([5500.0, 15500.0, 25500.0], dtype=np.float64),
        starts=np.array([0, 10, 20], dtype=np.int64),
        stops=np.array([10, 20, 30], dtype=np.int64),
        window_index=np.array([0, 1, 2], dtype=np.int64),
    )
    transitions = PaintingTransitions(
        n_states=n_states,
        reset=np.array([0.05, 0.05], dtype=np.float64),
        destination=np.full(n_states, 1.0 / n_states, dtype=np.float64),
        switch_rate=1.0,
        error_share=0.0,
        error_rate=0.0,
    )
    classes_arr = rng.integers(0, n_states - 1, size=(n_samples, 2, n_bins), dtype=np.int32)
    status_arr = np.full((n_samples, 2, n_bins), int(TrackStatus.SINGLETON_NAMED), dtype=np.uint8)
    status_arr[0, 0, 1] = int(TrackStatus.BACKGROUND)
    status_arr[1, 1, 2] = int(TrackStatus.UNANCHORED_TRAJECTORY)
    classes_arr[2, 0, 0] = -1
    status_arr[2, 0, 0] = int(TrackStatus.LOW_POSTERIOR_ABSTENTION)
    comp = ComponentPainting(
        states=states,
        bins=bins,
        transitions=transitions,
        local_keys=np.broadcast_to(np.arange(n_states, dtype=np.int32), (n_bins, n_states)).copy(),
        eligible=np.ones(n_samples, dtype=bool),
        labels=classes_arr.copy(),
        classes=classes_arr,
        status=status_arr,
        direct=np.ones((n_samples, 2, n_bins), dtype=bool),
        member_ids=np.zeros((n_samples, 2, n_bins), dtype=np.int32),
        member_sets=((0,),),
        switch_counts=np.zeros(n_samples, dtype=np.int64),
    )
    painting = Painting(
        contig="chr1",
        sample_ids=evidence.sample_ids,
        components=(comp,),
        label_continuity=(),
        parameters=PaintingParameters(read_classes=read_classes),
        robustness_epsilon=0.01,
        emission_divisor=1.0,
        path_divisor=1.0,
    )
    cmap = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=2.0)
    return painting, evidence, cmap


# --------------------------------------------------------------------------- B-083: Lean Schema-10 Prepare


def test_b083_prepared_component_is_lean_schema10_and_bit_identical_to_schema9_baseline():
    assert PreparedChromosome.schema == 10 == prepare_stage.PreparedAdapter.schema
    field_names = {f.name for f in fields(PreparedComponent)}
    assert field_names == {
        "named_alleles",
        "bin_sizes",
        "selector_switch_probability",
        "state_classes",
        "selector_fallback_bp",
    }

    # Verify deleted SourceLaws/ChildReads modules are absent from the package.
    pkg = Path(science_prepare.__file__).parent
    for dead in (
        "child_reads.py",
        "projection.py",
        "read_gaps.py",
        "read_source_kernels.py",
        "read_sources.py",
        "sources.py",
        "kernels/preparation.py",
        "kernels/read_layout.py",
        "kernels/read_transfer.py",
    ):
        assert not (pkg / dead).exists(), f"deleted module still present: {dead}"

    # Expected schema-10 (state_classes, bin_sizes, named_alleles) and budget_release.class_data under B-222
    # endpoint-anchored mirror-symmetric selected_markers ([0, 3, 6, 9, 10, 13, 16, 19, 20, 23, 26, 29]).
    expected_bin_sizes = np.array([4, 4, 4], dtype=np.int64)
    expected_named_alleles = np.array(
        [
            [0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1],
            [1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0],
        ],
        dtype=np.int8,
    )
    expected_state_classes = np.array(
        [
            [[0, 1], [-1, 0], [2, 1]],
            [[1, 0], [1, 1], [2, -1]],
            [[-1, 1], [0, 1], [0, 2]],
            [[1, 0], [2, 0], [1, 2]],
            [[0, 0], [2, 0], [0, 1]],
        ],
        dtype=np.int16,
    )
    expected_pooled = expected_state_classes.copy()
    expected_theta = np.array([0.00019996000533280004, 0.00019996000533280004], dtype=np.float64)
    expected_fallback = np.array([10000.0, 10000.0], dtype=np.float64)

    # Works identically for both read_classes == 1 and read_classes > 1 without any read_builder.
    for rc in (1, 3):
        painting, evidence, cmap = _synthetic_painting_and_evidence(read_classes=rc)
        comp0 = painting.components[0]
        chosen, counts = science_prepare.selected_markers(comp0.states.positions, comp0.bins.edges, 4)
        assert_array_equal(chosen, [0, 3, 6, 9, 10, 13, 16, 19, 20, 23, 26, 29])
        assert_array_equal(counts, expected_bin_sizes)
        # Exact mirror symmetry across the chromosome (each bin has 10 sites, selecting 4 symmetric positions).
        assert_array_equal(chosen, (comp0.states.n_sites - 1) - chosen[::-1])

        prepared = science_prepare.prepare_chromosome(
            painting, evidence, cmap, PreparationParameters(markers_per_bin=4)
        )
        assert prepared.schema == 10
        assert prepared.omitted_reason is None
        assert len(prepared.components) == 1
        comp = prepared.components[0]
        assert comp.n_bins == 3 and comp.informative_markers == 12 and comp.n_states == 4
        assert_array_equal(comp.bin_sizes, expected_bin_sizes)
        assert_array_equal(comp.named_alleles, expected_named_alleles)
        assert_array_equal(comp.state_classes, expected_state_classes)
        # Continuous Haldane switch probability and Morgan span compared well above ULP drift.
        assert_allclose(comp.selector_switch_probability, expected_theta, rtol=1e-9, atol=1e-10)
        assert_allclose(comp.selector_fallback_bp, expected_fallback, rtol=1e-9, atol=1e-10)
        assert_allclose(prepared.configured_morgans, 0.0006, rtol=1e-9, atol=1e-10)

        cd = budget_release.class_data(prepared)
        assert len(cd) == 1
        assert_array_equal(cd[0][0], expected_pooled)
        assert_array_equal(cd[0][1], expected_state_classes)

    # Uniform GL component is omitted identically to schema 9.
    painting_u, evidence_u, cmap_u = _synthetic_painting_and_evidence(uniform_gl=True)
    omitted = science_prepare.prepare_chromosome(
        painting_u, evidence_u, cmap_u, PreparationParameters(markers_per_bin=4)
    )
    assert omitted.components == ()
    assert omitted.omitted_reason == science_prepare.OMITTED


def test_b083_prepared_adapter_roundtrip_and_legacy_schema9_decode():
    painting, evidence, cmap = _synthetic_painting_and_evidence()
    prepared = science_prepare.prepare_chromosome(
        painting, evidence, cmap, PreparationParameters(markers_per_bin=4)
    )
    adapter = prepare_stage.PreparedAdapter()
    encoded = adapter.encode(prepared)
    assert encoded["schema"] == 10
    assert len(encoded["layout"]) == 1
    assert encoded["layout"][0]["bins"] == 3 and encoded["layout"][0]["markers"] == 12

    decoded = adapter.decode(encoded)
    assert decoded.schema == 10
    assert len(decoded.components) == 1
    assert_array_equal(decoded.components[0].state_classes, prepared.components[0].state_classes)
    assert_array_equal(decoded.components[0].bin_sizes, prepared.components[0].bin_sizes)
    assert_array_equal(decoded.components[0].named_alleles, prepared.components[0].named_alleles)
    assert not decoded.components[0].state_classes.flags.writeable

    # Layout header decodes cleanly without component arrays.
    header = {k: encoded[k] for k in prepare_stage.LAYOUT_ITEMS}
    layout, summary = prepare_stage.layout_summary(header)
    assert layout.contig == "chr1" and len(layout.selectors) == 1
    assert summary.informative_markers == 12 and summary.scored_component_count == 1

    # Legacy schema-9 payloads carrying dropped fields decode cleanly into schema-10 PreparedChromosome.
    legacy_comp = dict(
        encoded["components"][0],
        component_index=0,
        anchored_states=np.array([True, True, True, False]),
        transition={"reset": np.array([0.05, 0.05]), "destination": np.full(4, 0.25)},
        sources={"pair_mass": np.zeros((5, 3, 10))},
        robustness_epsilon=0.01,
        genotype_likelihoods=np.zeros((5, 12, 3)),
        observed=np.ones((5, 12), dtype=bool),
        label_error=None,
        child_reads=None,
        background_frequency=np.full(12, 0.5),
        panel_error_share=0.0,
        panel_error_edges=None,
    )
    legacy_payload = {**encoded, "schema": 9, "components": [legacy_comp]}
    from_legacy = adapter.decode(legacy_payload)
    assert from_legacy.schema == 10
    assert_array_equal(from_legacy.components[0].state_classes, prepared.components[0].state_classes)
    assert_array_equal(from_legacy.components[0].named_alleles, prepared.components[0].named_alleles)

    # Unsupported schema 8 is refused by both PreparedAdapter and from_payload.
    with pytest.raises(InputError, match="schema 8"):
        adapter.decode({**encoded, "schema": 8})
    with pytest.raises(InputError, match="schema 8"):
        from_payload(PreparedChromosome, {**to_payload(prepared), "schema": 8})


# --------------------------------------------------------------------------- B-223: Closure, No Round-trip, No Cache Load


def test_b223_prepare_closure_excludes_decision_budget_and_dead_helpers():
    assert not hasattr(prepare_stage, "placements")
    assert not hasattr(prepare_stage, "read_state_builder")
    assert not hasattr(prepare_stage, "pipeline_start")
    assert not hasattr(prepare_stage, "_after_prepared")
    assert callable(pedigree_tasks.pipeline_start)
    assert callable(pedigree_tasks._after_prepared)

    closure = set(dependency_closure(("stages.pedigree.prepare",)))
    forbidden_substrings = (
        "stages.pedigree.decision",
        "stages.pedigree.records",
        "science.pedigree.budget",
        "science.pedigree.budget_release",
        "science.pedigree.run",
        "science.pedigree.child_reads",
        "science.pedigree.projection",
        "science.pedigree.read_sources",
        "science.pedigree.read_gaps",
        "science.pedigree.sources",
    )
    leaked = [m for m in sorted(closure) if any(sub in m for sub in forbidden_substrings)]
    assert leaked == [], f"unexpected modules in stages.pedigree.prepare closure: {leaked}"


def test_b223_prepare_run_avoids_redundant_encode_decode_roundtrip(tmp_path, monkeypatch):
    painting, evidence, cmap = _synthetic_painting_and_evidence()
    file = CheckpointFile(tmp_path / "chr1.ckpt", kind="contig")
    decode_calls = []
    orig_decode = prepare_stage.PreparedAdapter.decode

    def spy_decode(self, payload):
        decode_calls.append(payload.get("schema"))
        return orig_decode(self, payload)

    monkeypatch.setattr(prepare_stage.PreparedAdapter, "decode", spy_decode)
    result = prepare_stage.run(
        painting, evidence, cmap, PreparationParameters(markers_per_bin=4), file=file, identity="id-1"
    )
    assert decode_calls == [], "run() should return the already-frozen product instead of re-decoding after publish"
    assert result.schema == 10
    assert not result.components[0].state_classes.flags.writeable
    assert resume(file, prepare_stage.KEY, "id-1") is not None


def test_b223_prepare_stored_never_loads_packed_emissions_when_read_classes_is_1(tmp_path, monkeypatch):
    painting, evidence, cmap = _synthetic_painting_and_evidence(read_classes=1)
    store = CheckpointStore(tmp_path / "checkpoints")
    store.bind_layout()
    manifest = {
        "sample_ids": list(evidence.sample_ids),
        "contigs": ["chr1"],
        "analysis_contigs": {"included": ["chr1"], "excluded": []},
        "map_identities": {"chr1": "map-id-1"},
    }
    store.bind_manifest("run", manifest)

    reader_calls: list[dict] = []

    class _FakeReader:
        def __init__(self, key, identity, value, schema=1):
            self.key = key
            self.identity = identity
            self.value = value
            self.schema = schema
            self.items = None

        def decode(self, payload):
            return self.value

    from haplotype_reconstruction.stages.evidence import records as evidence_records
    from haplotype_reconstruction.stages.painting import contamination as contamination_stage
    from haplotype_reconstruction.stages.painting import repaint_records as painting_records
    from haplotype_reconstruction.stages.refit import records as refit_records

    def spy_repaint_reader(s, m, *, product, contig=None, panels=True, emissions=True):
        reader_calls.append(dict(product=product, contig=contig, panels=panels, emissions=emissions))
        return _FakeReader("painting/refit_reference", "paint-id", painting, schema=painting.schema)

    file = store.contig("chr1")
    publish(file, "painting/refit_reference", "paint-id", {"schema": painting.schema})
    publish(file, "evidence", "ev-id", {"schema": evidence_records.SCHEMA})

    monkeypatch.setattr(painting_records, "result_reader", spy_repaint_reader)
    monkeypatch.setattr(
        evidence_records,
        "result_reader",
        lambda *a, **k: _FakeReader("evidence", "ev-id", evidence, schema=evidence_records.SCHEMA),
    )
    monkeypatch.setattr(prepare_stage, "map_identity", lambda *a, **k: "map-id-1")
    monkeypatch.setattr(
        contamination_stage,
        "corrected_evidence_with_rows",
        lambda *a, **k: (evidence, ()),
    )
    monkeypatch.setattr(refit_records, "missed_evidence", lambda *a, **k: evidence)

    ref = prepare_stage.prepare_stored(
        str(tmp_path / "checkpoints"),
        manifest,
        cmap,
        PedigreeParameters(),
        NumericalPolicy.current(),
    )
    assert ref.contig == "chr1" and ref.omitted_reason is None
    assert reader_calls == [dict(product="refit_reference", contig="chr1", panels=False, emissions=False)]


# --------------------------------------------------------------------------- B-220: Clean Identities & Parallel Wiring


def test_b220_live_pedigree_parameters_bind_identity_and_legacy_groups_retired():
    base = PedigreeParameters()
    # Retired pre-4.42 parameter groups and map_scale must not exist on PedigreeParameters.
    for retired in (
        "map_scale",
        "exposure",
        "direction",
        "order",
        "selection",
        "resampling",
        "release",
        "exclusion",
        "relationship",
        "family_transmission",
        "scoring",
        "panel",
    ):
        assert not hasattr(base, retired)

    ids = ("s0", "s1", "s2", "s3")
    deps = pedigree_records.PedigreeDependencies(
        "elig", (("chr1", "prep1"),), (("chr1", "ev1"),), pedigree_records.fitted_assets()
    )
    rec_base = pedigree_records.expected(base, ids, ("chr1",), ("chr1",), deps)

    # Live parameter changes (preparation, material, reverse_conventions) MUST alter identity.
    for live_override in (
        dict(preparation=PreparationParameters(markers_per_bin=6)),
        dict(material=MaterialParameters(unit_morgans=2.0)),
        dict(reverse_conventions=True),
    ):
        changed = replace(base, **live_override)
        assert pedigree_records.expected(changed, ids, ("chr1",), ("chr1",), deps) != rec_base


def test_b220_pipeline_start_schedules_prepare_tasks_and_decision_gather(tmp_path, monkeypatch):
    store = CheckpointStore(tmp_path / "checkpoints")
    store.bind_layout()
    cmap = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=2.0)
    maps = GeneticMapSet({"chr1": cmap}, default_rate_cm_per_mb=2.0)
    manifest = {
        "sample_ids": ["s0", "s1", "s2", "s3"],
        "contigs": ["chr1"],
        "analysis_contigs": {"included": ["chr1"], "excluded": []},
        "numerical_policy": to_payload(NumericalPolicy.current()),
        "ties": {"reverse": False},
        "parameters": {
            "pedigree": to_payload(PedigreeParameters()),
            "painting": to_payload(PaintingParameters()),
        },
        "map_identities": {},
    }
    store.bind_manifest("run", manifest)

    from haplotype_reconstruction.core.digest import json_digest

    monkeypatch.setattr(pedigree_tasks, "working_maps", lambda s, m, ms: ms)
    monkeypatch.setattr(pedigree_tasks, "map_identity", lambda s, m, c: json_digest(maps.identity(c)))

    result = pedigree_tasks.pipeline_start(str(tmp_path / "checkpoints"), maps, manifest, maximum_cores=2)
    assert isinstance(result, Expansion)
    keys = {t.key for t in result.subtasks}
    assert all(k.unit != "map_scale" for k in keys)
    assert any(k.unit == "prepare" and k.scope == "chr1" for k in keys)
    for t in result.subtasks:
        assert not (set(t.depends_on) & keys)
    assert result.gather.key.unit == "decision"
    assert set(result.gather.depends_on) == keys


def test_w2_review_schema9_prepared_reads_across_all_checkpoint_paths(tmp_path, monkeypatch):
    """Schema-9 pedigree/prepared records stored in a CheckpointFile must decode cleanly across all read paths."""
    painting, evidence, cmap = _synthetic_painting_and_evidence()
    params = PedigreeParameters(preparation=PreparationParameters(markers_per_bin=4))
    prepared = science_prepare.prepare_chromosome(painting, evidence, cmap, params.preparation)
    encoded = prepare_stage.PreparedAdapter().encode(prepared)
    legacy_comp = dict(
        encoded["components"][0],
        component_index=0,
        anchored_states=np.array([True, True, True, False]),
        sources={"pair_mass": np.zeros((5, 3, 10))},
        child_reads=None,
    )
    legacy_payload = {**encoded, "schema": 9, "components": [legacy_comp]}

    store = CheckpointStore(tmp_path / "checkpoints")
    store.bind_layout()
    contig_file = store.contig("chr1")
    policy = NumericalPolicy.current()
    causes = ("paint-id", "ev-id", "map-id")
    prep_id = prepare_stage.derivation(
        params.preparation,
        dict(painting=causes[0], evidence=causes[1], genetic_map=causes[2]),
        reverse=params.reverse_conventions,
        numerical_policy=policy,
    )
    publish(contig_file, prepare_stage.KEY, prep_id, legacy_payload)

    # 1. prepare.run() via load_product()
    from_run = prepare_stage.run(painting, evidence, cmap, params.preparation, file=contig_file, identity=prep_id)
    assert from_run.schema == 10
    assert_array_equal(from_run.components[0].state_classes, prepared.components[0].state_classes)

    # 2. prepare.prepared_reference() and prepare._required_prepared()
    ref = prepare_stage.prepared_reference(store, "chr1", params, policy, causes)
    assert ref.contig == "chr1" and ref.identity == prep_id and ref.omitted_reason is None
    loaded = prepare_stage._required_prepared(store, ref)
    assert loaded.schema == 10
    assert_array_equal(loaded.components[0].named_alleles, prepared.components[0].named_alleles)

    # 3. prepare.prepare_stored() cache hit
    manifest = {
        "sample_ids": list(evidence.sample_ids),
        "contigs": ["chr1"],
        "analysis_contigs": {"included": ["chr1"], "excluded": []},
        "numerical_policy": to_payload(policy),
        "parameters": {"pedigree": to_payload(params)},
    }
    from haplotype_reconstruction.stages.evidence import records as evidence_records
    from haplotype_reconstruction.stages.painting import repaint_records

    monkeypatch.setattr(repaint_records, "result_reader", lambda *a, **k: SimpleNamespace(identity=causes[0]))
    monkeypatch.setattr(evidence_records, "result_reader", lambda *a, **k: SimpleNamespace(identity=causes[1]))
    monkeypatch.setattr(prepare_stage, "map_identity", lambda *a, **k: causes[2])
    stored_ref = prepare_stage.prepare_stored(str(store.root), manifest, cmap, params, policy)
    assert stored_ref == ref

    # 4. records.bound_inputs() header validation
    publish(contig_file, evidence_records.EVIDENCE, causes[1], {"schema": evidence_records.SCHEMA})
    publish(contig_file, repaint_records.REFIT_REFERENCE, causes[0], {"schema": repaint_records.SCHEMA})
    monkeypatch.setattr(pedigree_records, "run_parameters", lambda _m: params)
    bound = pedigree_records.bound_inputs(store, manifest, causes={"chr1": causes})
    assert bound.dependencies.prepared == (("chr1", prep_id),)
    assert len(bound.summary) == 1


def test_w2_review_budget_release_class_data_rejects_oob_state_classes():
    """budget_release.class_data must reject out-of-bounds state_classes cleanly before entering Numba."""
    painting, evidence, cmap = _synthetic_painting_and_evidence()
    prepared = science_prepare.prepare_chromosome(painting, evidence, cmap, PreparationParameters(markers_per_bin=4))
    comp = prepared.components[0]
    bad_states = comp.state_classes.copy()
    bad_states[0, 0, 0] = comp.named_alleles.shape[0]
    bad_prepared = replace(prepared, components=(replace(comp, state_classes=bad_states),))
    with pytest.raises(InputError, match="outside named_alleles"):
        budget_release.class_data(bad_prepared)
