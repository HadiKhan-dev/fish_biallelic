"""Assembly publication, level reporting and join derivations."""

from dataclasses import asdict, replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.assembly import CompletionProduct, JoinedLevel, JoinRecord, LevelRecord, RefinedLevel
from haplotype_reconstruction.contracts.panels import FounderComponent
from haplotype_reconstruction.contracts.payload import to_payload
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.assembly.parameters import AssemblyParameters
from haplotype_reconstruction.stages.assembly import records
from haplotype_reconstruction.store.container import CheckpointMismatch
from haplotype_reconstruction.store.identity import PACKAGE_ROOT, _call_snapshot
from haplotype_reconstruction.store.protocol import NumericalPolicy, read_items
from haplotype_reconstruction.store.store import CheckpointStore
from tests.methods.assembly_aj.test_aj12_aj28_search import make_search
from tests.methods.assembly_u._builders import identity_components, join_task, prepared_chain


def prepared_alphabet():
    return prepared_chain([[[0, 0], [1, 1], [1, 0]], [[0, 0], [1, 1], [1, 0]]])


@pytest.mark.method_unit("u15")
def test_stage_panels_prefer_refined_records_and_verify_the_upstream_closure(tmp_path):
    store = CheckpointStore(tmp_path / "store")
    manifest = {
        "contigs": ["c1"],
        "ties": {"reverse": False, "keep": []},
        # read_classes = 1: read-sharing correction is off, so this record test needs no painting parameters or
        # evidence identities of other contigs in its manifest (stages.assembly.read_memory.source_identity)
        "parameters": {"assembly": to_payload(AssemblyParameters(read_classes=1))},
        "numerical_policy": asdict(NumericalPolicy.current()),
    }
    upstream = dict(panels="selected-a", evidence="evidence-a", payload="source-a", map="map-a")
    prepared = prepared_alphabet()
    before = (FounderComponent(0, 1, np.array([[0], [1]], dtype=np.int32)),
              FounderComponent(1, 2, np.array([[0], [1]], dtype=np.int32)))
    after = (before[0], FounderComponent(1, 2, np.array([[0], [2]], dtype=np.int32)))
    level = LevelRecord(1, 2, 2, 2, None, ((0, 1, None), (1, 2, None)), (), (), 0, ())
    # All reads use one installed code version. Share its source snapshot while deriving independent identities.
    with _call_snapshot(PACKAGE_ROOT):
        scope = records.expected(store, manifest, contig="c1", upstream=upstream)
        scope.save(records.COMPLETION, records.encode_completion(CompletionProduct(prepared, {})))
        scope.save(records.level_key(1), records.encode_joined(JoinedLevel(before, level, ())))
        scope.save(records.refined_key(1), records.encode_refined(RefinedLevel(after, {}, ())))
        reader = records.result_reader(
            store, manifest, product="stage_panels", contig="c1", stage="assembly_l1", upstream=upstream
        )
        with pytest.raises(CheckpointMismatch):
            records.result_reader(
                store, manifest, product="stage_panels", contig="c1", stage="assembly_l1",
                upstream={**upstream, "map": "map-b"},
            )

    assert reader.key == scope.key(records.refined_key(1))
    decoded = reader.decode(scope.load(records.refined_key(1)))
    assert_array_equal(decoded[1].rows, after[1].rows)
    assert_array_equal(decoded[1].released, [[0, 0], [1, 0]])


@pytest.mark.method_unit("u15")
def test_join_reports_count_the_actual_search_once_across_a_pass_through_level(tmp_path):
    prepared = prepared_alphabet()
    component = FounderComponent(0, 2, np.array([[0, 0], [1, 1]], dtype=np.int32))
    file = CheckpointStore(tmp_path / "store").contig("c1")
    scope = records.RecordCapability(file, "assembly", "synthetic-operation")
    scope.save(records.COMPLETION, records.encode_completion(CompletionProduct(prepared, {})))
    summary = make_search().run().summary
    level = LevelRecord(1, 2, 2, 1, None, ((0, 2, "joined"),), (summary,), (summary.final_likelihood,), 0, ())
    scope.save(records.level_key(1), records.encode_joined(JoinedLevel((component,), level, ())))
    pass_through = LevelRecord(2, 2, 1, 1, "single_component", ((0, 1, None),), (), (), 0, ())
    scope.save(records.level_key(2), records.encode_joined(JoinedLevel((component,), pass_through, ())))
    report = records.context_join_searches(scope)
    assert len(report) == 1
    assert report[0][:3] == (1, int(prepared[0].positions[0]), int(prepared[-1].positions[-1]))
    assert report[0][3].selected_initial_anchor == summary.selected_initial_anchor


@pytest.mark.method_unit("aj36")
def test_join_key_binds_scoring_and_parameters_and_reuses_across_batch_indices(tmp_path):
    prepared = prepared_alphabet()
    task = join_task(identity_components(prepared), prepared, [0, 2])
    scoring = np.ones((3, 4, 3), dtype=np.float32)
    code = records.join_code()

    def derivation(batch, data=scoring, evidence="evidence-a"):
        return records.join_derivation(batch, data, evidence_identity=evidence, code=code).identity

    identity = derivation(task)
    assert identity == derivation(replace(task, index=17))
    assert identity != derivation(task, evidence="evidence-b")
    altered = scoring.copy()
    altered[2, 3] = [0.25, 0.75, 2.0]
    assert identity != derivation(task, altered)
    altered[2, 3] = 1
    altered[1, 3] = [0.25, 0.75, 2.0]  # sample 1 is outside the join domain.
    assert identity == derivation(task, altered)
    reverse = replace(task, settings=replace(task.settings, reverse=True))
    assert identity != derivation(reverse)

    file = CheckpointStore(tmp_path / "store").contig("c1")
    found = JoinRecord(0, np.array([[0, 0], [1, 1]], dtype=np.int32), 7.25, None)
    records.save_join(file, identity, found)
    key = records.JOINS + identity
    assert read_items(file, key, identity, ("schema",)).payload["schema"] == records.SCHEMA
    resumed = records.load_join(file, identity, index=17)
    assert resumed.index == 17
    assert_array_equal(resumed.rows, found.rows)
    assert resumed.log_likelihood == 7.25  # exact by serialization
    assert records.load_join(file, derivation(reverse), index=17) is None
    with pytest.raises(InputError, match="schema"):
        records.decode_join({**records.encode_join(found), "schema": 0}, index=17)


def test_tail_exchange_modules_retired_and_read_memory_intact():
    import importlib

    from haplotype_reconstruction.core.errors import InvariantError
    from haplotype_reconstruction.stages.assembly import read_memory

    for retired in (
        "haplotype_reconstruction.science.assembly.tail_exchange",
        "haplotype_reconstruction.stages.assembly.tail_exchange",
        "haplotype_reconstruction.science.painting.read_pairs",
    ):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(retired)

    for symbol in ("ReadMemorySource", "objective_sites", "open_builder", "open_read_memory", "source_identity"):
        assert hasattr(read_memory, symbol)

    upstream = dict(panels="p", evidence="e", payload="s", map="m")
    params = AssemblyParameters(read_classes=3)
    id_plain = records.assembly_identity(params, upstream, role="final", levels=None)
    id_mem = records.assembly_identity(params, {**upstream, "read_memory": "rm-1"}, role="final", levels=None)
    assert id_plain != id_mem
    with pytest.raises(InvariantError):
        records.assembly_identity(params, {**upstream, "tail_exchange": "te-1"}, role="final", levels=None)
