"""v4.47.0 I47-10b regression & complexity-guard tests for owned stages/ modules."""

from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.assembly import JoinSettings, ReleaseFamily
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.contracts.pedigree import NO_PARENT, ParentEdges
from haplotype_reconstruction.contracts.phase import PhaseInputIdentities
from haplotype_reconstruction.core.digest import json_digest
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.engine.cpu import FixedBudget
from haplotype_reconstruction.engine.graph import ResultRef, TaskKey
from haplotype_reconstruction.science.assembly import orders as asm_orders
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from haplotype_reconstruction.science.selection.context_refit import ContextRefitTask
from haplotype_reconstruction.science.selection.parameters import ContextRefitParameters
from haplotype_reconstruction.science.shared.observation import MissedLikelihoods
from haplotype_reconstruction.store import identity as source_identity
from haplotype_reconstruction.store.protocol import bind_payload_identity, bound_payload_identity, publish
from haplotype_reconstruction.store.store import CheckpointStore


# ---------------------------------------------------------------------------
# ACT-29 (AUD-65): stages/pedigree/codec.py byte-indexed descendant mask
# ---------------------------------------------------------------------------
def test_act29_pedigree_codec_descendant_bytes_boundaries() -> None:
    from haplotype_reconstruction.stages.pedigree import codec as pedigree_codec

    def _run_complete(n: int, edges: list[tuple[int, int]], sps_rows: list[tuple[int, int, tuple[int, ...]]]) -> None:
        sample_ids = tuple(f"s{i}" for i in range(n))
        edges_sorted = sorted(edges, key=lambda pair: (pair[1], pair[0]))
        parents = np.array([p for p, _ in edges_sorted], dtype=np.int64)
        children = np.array([c for _, c in edges_sorted], dtype=np.int64)
        slots = np.zeros(len(edges_sorted), dtype=np.int64)
        lo = np.zeros(n, dtype=np.int64)
        hi = np.full(n, 2, dtype=np.int64)
        for _, c in edges_sorted:
            lo[c] += 1
        sps_map = {i: (a, cands) for i, a, cands in sps_rows}
        for i in sps_map:
            lo[i] += 1
        edge_obj = SimpleNamespace(
            sample_ids=sample_ids,
            parents=parents,
            children=children,
            slots=slots,
            observed_parent_minimum=lo,
            observed_parent_maximum=hi,
        )
        partials = [
            SimpleNamespace(
                sample=i,
                parent1=sps_map[i][0] if i in sps_map else NO_PARENT,
                parent2=NO_PARENT,
                exact_configuration_resolved=False,
            )
            for i in range(n)
        ]
        cand_sets = [
            SimpleNamespace(
                sample=i,
                parent2_candidates=sps_map[i][1] if i in sps_map else (),
                configuration_candidates=tuple((sps_map[i][0], c) for c in sps_map[i][1]) if i in sps_map else (),
                exact_configuration_resolved=False,
            )
            for i in range(n)
        ]
        named_cnt = [0] * n
        for _, c in edges_sorted:
            named_cnt[c] += 1
        budget = [
            SimpleNamespace(
                sample=i,
                assertion="second_set" if i in sps_map else ("partial" if named_cnt[i] == 1 else "unresolved"),
                set_size=len(sps_map[i][1]) if i in sps_map else 0,
                set_risk=0.01 if i in sps_map else None,
                estimated_error=0.01 if (i in sps_map or named_cnt[i] == 1) else None,
                release_error_budget=0.05,
            )
            for i in range(n)
        ]
        stub_rows = [SimpleNamespace(sample=i) for i in range(n)]
        views = SimpleNamespace(
            regime="budget",
            chromosome_summary=(),
            relationships=stub_rows,
            partial_relationships=partials,
            complete_relationships=stub_rows,
            candidate_sets=cand_sets,
            parent_state_calls=stub_rows,
            search_diagnostics=stub_rows,
            budget_assessment=budget,
        )
        calls = SimpleNamespace(
            state=np.full(n, -1, dtype=np.int64),
            parents=np.full((n, 2), NO_PARENT, dtype=np.int64),
            status=("unresolved",) * n,
        )
        sps = tuple(SimpleNamespace(sample=i, anchor=a, candidates=cands, set_risk=0.01) for i, a, cands in sps_rows)
        product = SimpleNamespace(
            reports_complete=True,
            regime="budget",
            contigs=(),
            sample_ids=sample_ids,
            edges=edge_obj,
            views=views,
            second_parent_sets=sps,
            calls=calls,
            complete=calls,
        )
        pedigree_codec._complete(product)

    # Check exact byte-boundary sample counts (7, 8, 9, 16, 65, 257).
    for n in (7, 8, 9, 16, 65, 257):
        anchor, child, leaf = 0, 1, n - 1
        # Chain 0 -> 1 -> (n - 1) so only leaf is a descendant of child.
        non_desc = tuple(i for i in range(2, n - 1))
        assert len(non_desc) >= 2
        _run_complete(n, [(anchor, child), (child, leaf)], [(child, anchor, non_desc)])
        with pytest.raises(InputError, match="descendant"):
            _run_complete(n, [(anchor, child), (child, leaf)], [(child, anchor, (*non_desc[:1], leaf))])


# ---------------------------------------------------------------------------
# ACT-47 (AUD-67, AUD-68, AUD-79, AUD-66): protocol, vcf, simulation, phase/export records
# ---------------------------------------------------------------------------
def test_act47_protocol_frozen_manifest_and_payload_id_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from haplotype_reconstruction.contracts.contigs import AnalysisContigs
    from haplotype_reconstruction.stages.inputs import protocol

    root = tmp_path / "ckpt"
    store = CheckpointStore(root)
    store.bind_layout()
    store.bind_manifest(
        "run",
        {
            "schema": 1,
            "contigs": ["c1", "c2", "c3"],
            "sample_ids": ["s0", "s1"],
            "analysis": {"excluded_contigs": ["c3"]},
        },
    )
    reads = [0]
    orig_manifest = CheckpointStore.manifest

    def spy_manifest(self, key: str):
        reads[0] += 1
        return orig_manifest(self, key)

    monkeypatch.setattr(CheckpointStore, "manifest", spy_manifest)
    p1 = protocol.ProductInputs(root)
    p2 = protocol.ProductInputs(root)
    assert reads[0] == 1
    assert p1.manifest is p2.manifest

    # analysis_contigs & analysis_namespace cache on frozen manifest (0 repeat builds).
    ac_calls = [0]
    orig_from_manifest = AnalysisContigs.from_manifest.__func__

    def spy_from_manifest(cls, mf):
        ac_calls[0] += 1
        return orig_from_manifest(cls, mf)

    monkeypatch.setattr(AnalysisContigs, "from_manifest", classmethod(spy_from_manifest))
    ac1 = protocol.analysis_contigs(p1.manifest)
    ac2 = protocol.analysis_contigs(p2.manifest)
    assert ac1 is ac2 and ac_calls[0] == 1
    assert ac1.included == ("c1", "c2")
    ns1 = protocol.analysis_namespace(p1.manifest, ac1)
    ns2 = protocol.analysis_namespace(p2.manifest, ac2)
    assert ns1 == ns2 and ns1 != ""

    # Replacing run.ckpt with a new container invalidates _MANIFEST_CACHE.
    root_alt = tmp_path / "ckpt_alt"
    store_alt = CheckpointStore(root_alt)
    store_alt.bind_layout()
    store_alt.bind_manifest("run", {"schema": 1, "contigs": ["c1", "c9"], "sample_ids": ["s0", "s1"]})
    os.replace(store_alt.run.path, store.run.path)
    p3 = protocol.ProductInputs(root)
    assert reads[0] == 2
    assert p3.contigs == ("c1", "c9")

    # cached_bound_payload_identity hits cache on repeated calls and invalidates on replace.
    cf = store.contig("c1")
    bind_payload_identity(cf, "p" * 64)
    pid_calls = [0]

    def spy_bpi(f):
        pid_calls[0] += 1
        return bound_payload_identity(f)

    monkeypatch.setattr(protocol, "bound_payload_identity", spy_bpi)
    assert protocol.cached_bound_payload_identity(cf) == "p" * 64
    assert protocol.cached_bound_payload_identity(cf) == "p" * 64
    assert pid_calls[0] == 1

    cf_new = store_alt.contig("c1")
    bind_payload_identity(cf_new, "q" * 64)
    os.replace(cf_new.path, cf.path)
    assert protocol.cached_bound_payload_identity(cf) == "q" * 64
    assert pid_calls[0] == 2


def test_act47_vcf_reuses_header_and_contig_set(monkeypatch: pytest.MonkeyPatch) -> None:
    from haplotype_reconstruction.stages.inputs import vcf as stage_vcf
    from haplotype_reconstruction.stages.inputs import vcf_alleles

    inspect_calls = [0]
    header = stage_vcf.VcfHeader(
        sample_ids=("s0", "s1", "s2"),
        contigs=tuple(f"c{i}" for i in range(50)),
        lengths={f"c{i}": 1000 for i in range(50)},
        has_allele_depths=True,
    )
    assert "c25" in header.contig_set
    assert "missing" not in header.contig_set

    def fake_inspect(_path):
        inspect_calls[0] += 1
        return header

    monkeypatch.setattr(stage_vcf, "inspect", fake_inspect)
    monkeypatch.setattr(stage_vcf, "_windows", lambda _l, _w: [(1, 1000)])
    monkeypatch.setattr(
        stage_vcf,
        "_decode_window",
        lambda _p, _c, _a, _b, _s, wp: (
            np.array([10], np.int64),
            [np.zeros((1, 3, 2), np.int32)],
            (np.array(["A"], "<U1"), np.array(["C"], "<U1"), np.array([True]), []) if wp else None,
            0,
            0,
            0,
        ),
    )
    src = stage_vcf.VcfSource("dummy.vcf.gz", ("c0", "c1", "c2"))
    assert inspect_calls[0] == 1
    for c in ("c0", "c1", "c2"):
        src.reads(c)
        src.read_with_payload(c)
    assert inspect_calls[0] == 1

    # Fallback GT accumulation with compact accumulator matches exact totals.
    payload = SimpleNamespace(
        contig="c0",
        sample_ids=("s0", "s1"),
        positions=np.array([10, 20, 30], dtype=np.int64),
        counts=np.array([[[2, 1], [0, 0], [3, 0]], [[1, 4], [0, 0], [0, 5]]], dtype=np.int32),
        ad_usable=np.array([True, False, True]),
        gt_types=np.array([[0, 1, 0], [0, 3, 0]], dtype=np.int8),
    )
    ref, alt, src_kind = vcf_alleles._allele_totals(payload, np.array([10, 20, 30], dtype=np.int64), ("s0", "s1"))
    assert ref.tolist() == [3, 1, 3]
    assert alt.tolist() == [5, 3, 5]
    assert src_kind.tolist() == [1, 2, 1]


def test_act47_simulation_payload_identity_parity_and_single_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from haplotype_reconstruction.stages.inputs import simulation as sim_stage

    # Streamed SHA-256 matches read_bytes().
    blob = tmp_path / "blob.bin"
    blob.write_bytes(b"xyz123" * 2000)
    assert sim_stage._file_sha256(blob) == hashlib.sha256(blob.read_bytes()).hexdigest()

    # payload_identity matches json_digest(dict(source_digest=json_digest(ident), contig=c)) (O(C) SHA-256 bytes).
    src = object.__new__(sim_stage.SimulationSource)
    src.config = SimpleNamespace(contigs=("c1", "c2", "c3"))
    src._contig_set = frozenset(src.config.contigs)
    src._seed = 42
    src._identity = {"stage": "simulation", "schema": 2, "contigs": ["c1", "c2", "c3"], "seed": 42}
    src._identity_suffix = None
    src._payload_identities = {}
    src_digest = json_digest(src._identity)
    for c in ("c1", "c2", "c3"):
        got = src.payload_identity(c)
        want = json_digest(dict(source_digest=src_digest, contig=c))
        assert got == want
    assert src.payload_identity("c1") == json_digest(dict(source_digest=src_digest, contig="c1"))
    with pytest.raises(InputError):
        src.payload_identity("nope")

    # _generate_contig accepts a single ChromosomeGeneticMap and wraps it as {index: map}.
    cmap = ChromosomeGeneticMap("c2", np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), 1e-8)
    seen_maps = []
    monkeypatch.setattr(sim_stage, "is_complete", lambda *_a, **_kw: False)
    monkeypatch.setattr(
        sim_stage,
        "prepare_contig",
        lambda cfg, seed, idx, maps, *rest: seen_maps.append((idx, maps[idx], len(maps))),
    )
    cfg = SimpleNamespace(contigs=("c1", "c2"), source=SimpleNamespace(kind="coalescent"))
    sim_stage._generate_contig(str(tmp_path / "r"), cfg, 7, 1, cmap, None, (), (), "id")
    assert seen_maps == [(1, cmap, 1)]


def test_act47_phase_derivation_included_contigs_digest() -> None:
    from haplotype_reconstruction.stages.phase import records as phase_records

    ids = PhaseInputIdentities("ev", "pt", "rf", "pd", "mp")
    params = PhaseParameters()
    d_plain = phase_records.derivation("c1", ("s0", "s1"), ids, params)
    assert "included_contigs" not in d_plain.parameters and "included_contigs_digest" not in d_plain.parameters

    inc = ("c1", "c2")
    ns = json_digest(dict(included_contigs=inc))
    d_tuple = phase_records.derivation("c1", ("s0", "s1"), ids, params, included_contigs=inc)
    d_dig = phase_records.derivation("c1", ("s0", "s1"), ids, params, included_contigs_digest=ns)
    assert d_tuple.identity == d_dig.identity
    assert d_dig.parameters["included_contigs_digest"] == ns
    assert d_dig.identity != d_plain.identity


# ---------------------------------------------------------------------------
# ACT-44 (AUD-63, AUD-69): read_memory.source_identity caching & selection/assembly
# ---------------------------------------------------------------------------
def test_act44_read_memory_source_identity_cached_and_adopt_invalidated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from haplotype_reconstruction.contracts.payload import to_payload
    from haplotype_reconstruction.science.painting.parameters import PaintingParameters
    from haplotype_reconstruction.stages.assembly import read_memory
    from haplotype_reconstruction.stages.evidence import records as ev_records
    from haplotype_reconstruction.stages.observation import records as obs_records

    root = tmp_path / "run"
    store = CheckpointStore(root)
    store.bind_layout()
    store.bind_manifest("run", {"schema": 1, "contigs": ["c1", "c2", "cX"], "sample_ids": ["s0", "s1"]})
    manifest = {
        "schema": 1,
        "contigs": ["c1", "c2", "cX"],
        "analysis": {"excluded_contigs": ["cX"]},
        "parameters": {"painting": to_payload(PaintingParameters()), "relatedness": {"rate_estimate": "adopt"}},
    }
    store.contig("cX").put("marker", {"v": 1})
    ev_calls = [0]
    monkeypatch.setattr(source_identity, "_SOURCES_FIXED", True)
    monkeypatch.setattr(
        ev_records,
        "expected",
        lambda st, mf, *, product, contig: (ev_calls.__setitem__(0, ev_calls[0] + 1), SimpleNamespace(identity=f"e_{contig}"))[1],
    )
    monkeypatch.setattr(obs_records, "expected", lambda st, mf: SimpleNamespace(identity="obs_1"))
    read_memory._SOURCE_IDENTITY_CACHE.clear()

    d1 = read_memory.source_identity(store, manifest)
    d2 = read_memory.source_identity(store, manifest)
    assert d1 == d2
    assert ev_calls[0] == 2  # c1 and c2 once only

    # Replacing excluded contig cX invalidates under rate_estimate = "adopt".
    alt_cx = CheckpointStore(tmp_path / "run_alt").contig("cX")
    alt_cx.put("marker", {"v": 2})
    os.replace(alt_cx.path, store.contig("cX").path)
    monkeypatch.setattr(obs_records, "expected", lambda st, mf: SimpleNamespace(identity="obs_2"))
    d3 = read_memory.source_identity(store, manifest)
    assert d3 != d1


def test_act44_selection_hoists_read_memory_across_context_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from haplotype_reconstruction.contracts.payload import to_payload
    from haplotype_reconstruction.science.assembly.parameters import AssemblyParameters
    from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
    from haplotype_reconstruction.science.painting.parameters import PaintingParameters
    from haplotype_reconstruction.science.selection.parameters import SelectionParameters
    from haplotype_reconstruction.stages.assembly import read_memory
    from haplotype_reconstruction.stages.relatedness import working_map
    from haplotype_reconstruction.stages.selection import records as sel_records

    root = tmp_path / "run"
    store = CheckpointStore(root)
    bind_payload_identity(store.contig("c1"), "a" * 64)
    manifest = {
        "contigs": ["c1"],
        "sample_ids": ["s0", "s1"],
        "numerical_policy": {"python": "3.14", "numpy": "2.0", "scipy": "1.14", "numba": "0.60", "llvmlite": "0.43"},
        "ties": {"reverse": False, "keep": []},
        "parameters": {
            "local_selection": to_payload(SelectionParameters()),
            "discovery": to_payload(DiscoveryParameters()),
            "assembly": to_payload(AssemblyParameters()),
            "painting": to_payload(PaintingParameters()),
        },
    }
    rm_calls = [0]
    monkeypatch.setattr(source_identity, "_SOURCES_FIXED", False)
    monkeypatch.setattr(working_map, "map_identity", lambda *a, **kw: "map_1")
    monkeypatch.setattr(
        read_memory,
        "source_identity",
        lambda st, mf: (rm_calls.__setitem__(0, rm_calls[0] + 1), "rm_1")[1],
    )
    sel_records.expected(store, manifest, product="selected", contig="c1", upstream={"evidence": "e", "discovery": "d"})
    assert rm_calls[0] == 1  # hoisted once across both l1 and l2 context assembly calls


# ---------------------------------------------------------------------------
# ACT-46 (AUD-75, AUD-78): export checked contamination, write_manifest reuse, recombination/phase
# ---------------------------------------------------------------------------
def test_act46_export_task_and_write_manifest_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from haplotype_reconstruction.outputs.export import run as export_run
    from haplotype_reconstruction.outputs.export.records import SCHEMA as EXPORT_SCHEMA
    from haplotype_reconstruction.stages.export import records as export_records
    from haplotype_reconstruction.stages.export import tasks as export_tasks
    from haplotype_reconstruction.store.protocol import publish_output

    root = tmp_path / "ckpt"
    out = tmp_path / "out"
    store = CheckpointStore(root)
    for c in ("c1", "c2"):
        publish_output(store.contig(c), export_records.KEY, f"exp-{c}", {"schema": EXPORT_SCHEMA, "identity": f"exp-{c}", "entry": {"contig": c}})
        publish(store.contig(c), "release", f"rel-{c}", {"schema": 1, "identity_flags": []})
    ctx = SimpleNamespace(root=str(root), output=str(out), cores=4)
    t = export_tasks.task(TaskKey("export", "contig", "c1"), ctx)
    contam_key = TaskKey("contamination", "run", "run")
    assert contam_key in t.depends_on
    checked_arg = t.args[4]
    assert checked_arg["contamination"] == ResultRef(contam_key)

    open_calls = [0]
    contam_calls = [0]

    class _FakeReader:
        manifest = {"contigs": ["c1", "c2"], "source": {}}
        synthetic = False
        analysis = SimpleNamespace(excluded=())

        def product_identity(self, name: str, contig: str | None = None):
            if name == "contamination":
                contam_calls[0] += 1
                return "contam-1"
            return f"rel-{contig}"

    fake_reader = _FakeReader()
    def _fake_export_expected(_r, contig, _cfg, checked=None):
        assert checked is not None and checked.get("contamination") == "contam-1"
        return f"exp-{contig}"

    monkeypatch.setattr(export_tasks, "_open_run", lambda _o, _r: (open_calls.__setitem__(0, open_calls[0] + 1), (fake_reader, store))[1])
    monkeypatch.setattr(export_records, "expected", _fake_export_expected)
    monkeypatch.setattr(export_run, "write_founder_identity", lambda *a, **kw: None)
    monkeypatch.setattr(export_run, "write_manifest", lambda *a, **kw: None)
    export_tasks.write_manifest(str(root), str(out), ("c1", "c2"), False)
    assert open_calls[0] == 1
    assert contam_calls[0] == 1


def test_act46_recombination_expected_with_inputs_reuses_phase_and_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from haplotype_reconstruction.science.recombination.parameters import RecombinationParameters
    from haplotype_reconstruction.stages.phase import records as phase_records
    from haplotype_reconstruction.stages.recombination import records as rec_records
    from haplotype_reconstruction.stages.recombination import tasks as rec_tasks
    from haplotype_reconstruction.stages.relatedness import working_map

    root = tmp_path / "ckpt"
    store = CheckpointStore(root)
    edges = ParentEdges(
        sample_ids=("s0", "s1"),
        parents=np.empty(0, dtype=np.int64),
        children=np.empty(0, dtype=np.int64),
        slots=np.empty(0, dtype=np.int64),
        observed_parent_minimum=np.zeros(2, dtype=np.int64),
        observed_parent_maximum=np.full(2, 2, dtype=np.int64),
    )
    publish(store.contig("c1"), phase_records.KEY, "ph-id", {"schema": 1, "edges_identity": edges.identity})
    manifest = {
        "contigs": ["c1"],
        "sample_ids": ["s0", "s1"],
        "numerical_policy": {"python": "3.14", "numpy": "2.0", "scipy": "1.14", "numba": "0.60", "llvmlite": "0.43"},
        "ties": {"reverse": False, "keep": []},
    }
    monkeypatch.setattr(
        phase_records,
        "expected_with_inputs",
        lambda *a, **kw: (SimpleNamespace(identity="ph-id"), {"edges": edges, "pedigree_identity": "ped-id"}),
    )
    monkeypatch.setattr(working_map, "map_identity", lambda *a, **kw: "map-id")
    deriv, bound = rec_records.expected_with_inputs(
        store, manifest, product="recombination", contig="c1", parameters=RecombinationParameters()
    )
    assert deriv.inputs["phase"] == "ph-id"
    assert bound["edges"] is edges
    assert bound["phase_identity"] == "ph-id"
    assert bound["pedigree_identity"] == "ped-id"

    # _load_phase_chains skips reader.request when phase_identity is passed.
    req_calls = [0]
    bad_reader = SimpleNamespace(request=lambda *a, **kw: req_calls.__setitem__(0, req_calls[0] + 1))
    monkeypatch.setattr(
        rec_tasks,
        "read_matching_header",
        lambda *a, **kw: {
            "contig": "c1",
            "sample_ids": ["s0", "s1"],
            "positions": np.empty(0, dtype=np.int64),
            "component_ids": np.empty(0, dtype=np.int64),
            "bin_edges": np.empty(0, dtype=np.int64),
            "bin_edge_offsets": np.zeros(1, dtype=np.int64),
            "bin_centers": np.empty(0, dtype=np.float64),
            "edges_identity": edges.identity,
            "diagnostics": {
                "history_steps": [],
                "converged": True,
                "objective": [],
                "junction_candidates": [],
                "withheld_joins": 0,
                "tie_breaks": 0,
                "called_alleles": 0,
                "phased_heterozygotes": 0,
                "unphased_heterozygotes": 0,
                "phase_sets": 0,
            },
        },
    )
    monkeypatch.setattr(rec_tasks, "from_payload", lambda _cls, val: val)
    loaded = rec_tasks._load_phase_chains(bad_reader, store.contig("c1"), "c1", phase_identity="ph-id")  # type: ignore[arg-type]
    assert req_calls[0] == 0 and loaded.edges_identity == edges.identity


# ---------------------------------------------------------------------------
# ACT-54 (AUD-80, AUD-81): exchange._family_rows_changed, exchange_components, phase override_mask
# ---------------------------------------------------------------------------
def test_act54_family_rows_changed_exact_lcp_sweep_parity() -> None:
    from haplotype_reconstruction.stages.assembly.exchange import _family_rows_changed

    rng = np.random.default_rng(123)
    k, b = 8, 25
    before = rng.integers(0, 3, size=(k, b), dtype=np.int32)
    comp = FounderComponent(10, 10 + b, before)
    # Generate many overlapping spans so sum(hi - lo) >> 4 * b (forces LCP sweep branch).
    spans = [(lo, hi) for lo in range(b) for hi in range(lo + 1, b + 1) if (hi - lo) >= 5]
    assert sum(hi - lo for lo, hi in spans) > 4 * b
    fams = [ReleaseFamily.from_mapping({"start": 10 + lo, "stop": 10 + hi, "panels": (np.zeros((1, hi - lo), np.int32),)}) for lo, hi in spans]

    # 1. Pure row permutation -> unchanged on every span.
    perm = rng.permutation(k)
    assert not _family_rows_changed(fams, comp, before, before[perm])

    # 2. Global permutation + single-cell edit at column b - 1 -> unchanged on spans ending before b - 1, changed on spans covering b - 1.
    after_edit = before[perm].copy()
    after_edit[0, b - 1] = (after_edit[0, b - 1] + 1) % 3
    prefix_fams = [f for f in fams if int(f["stop"]) <= 10 + b - 1]
    assert not _family_rows_changed(prefix_fams, comp, before, after_edit)
    assert _family_rows_changed(fams, comp, before, after_edit)

    # 3. Column-wise multiset preserved via swap at a single column (breaks row paths!) -> detected as changed.
    after_swap = before[perm].copy()
    # Swap two distinct entries at column b // 2 without changing column multiset.
    mid = b // 2
    diff_rows = np.flatnonzero(after_swap[:, mid] != after_swap[0, mid])
    if len(diff_rows):
        r2 = int(diff_rows[0])
        after_swap[0, mid], after_swap[r2, mid] = after_swap[r2, mid], after_swap[0, mid]
        cover_mid = [f for f in fams if int(f["start"]) <= 10 + mid - 2 and int(f["stop"]) >= 10 + mid + 3]
        want = any(
            asm_orders.panel_key(before[:, int(f["start"]) - 10 : int(f["stop"]) - 10])
            != asm_orders.panel_key(after_swap[:, int(f["start"]) - 10 : int(f["stop"]) - 10])
            for f in cover_mid
        )
        assert _family_rows_changed(cover_mid, comp, before, after_swap) is want


def test_act54_exchange_components_unsorted_and_overlapping_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    from haplotype_reconstruction.stages.assembly import exchange as ex_stage

    n_blocks = 12
    prepared = tuple(
        PreparedPanel(
            block=i,
            site_start=i,
            positions=np.array([i * 10 + 1], dtype=np.int64),
            kept=np.array([True]),
            released=np.array([[0], [1]], dtype=np.int8),
            inference=np.array([[0], [1]], dtype=np.int8),
            alt_probability=np.array([[0.1], [0.9]], dtype=np.float64),
            support=np.array([[10.0], [10.0]], dtype=np.float64),
        )
        for i in range(n_blocks)
    )
    scoring = np.zeros((2, n_blocks, 3), dtype=np.float32)

    def _ref(components, families, commit_set):
        rem = list(families)
        for num, comp in enumerate(components):
            own = [f for f in rem if int(f["start"]) >= comp.start and int(f["stop"]) <= comp.stop]
            if num in commit_set:
                new_f = ReleaseFamily.from_mapping({"start": comp.start, "stop": comp.stop, "reason": f"new-{num}"})
                own_ids = {id(g) for g in own}
                pos = next((i for i, f in enumerate(rem) if id(f) in own_ids), len(rem))
                rem = [f for f in rem if id(f) not in own_ids]
                rem[pos:pos] = [new_f]
        return [f["reason"] for f in rem]

    def _run_case(components, families, commit_set):
        def fake_ec(num, comp, _panels, _ev, _ctx, _settings, own, _team, *, scratch=None):
            if num in commit_set:
                new_f = ReleaseFamily.from_mapping({"start": comp.start, "stop": comp.stop, "reason": f"new-{num}"})
                return comp, [], (new_f,), {"component": num, "commitments": 1}
            return comp, [], tuple(own), {"component": num, "commitments": 0}

        monkeypatch.setattr(ex_stage, "has_candidates", lambda _c, _p: True)
        monkeypatch.setattr(ex_stage, "component_evidence", lambda _s, _p: None)
        monkeypatch.setattr(ex_stage, "exchange_component", fake_ec)
        _, _, rem = ex_stage.exchange_components(
            components, prepared, scoring, [None] * len(components), None, families, SimpleNamespace()  # type: ignore[arg-type]
        )
        return [f["reason"] for f in rem]

    def _mk_comp(a: int, b: int) -> FounderComponent:
        return FounderComponent(a, b, np.zeros((2, b - a), dtype=np.int32))

    # Unsorted disjoint components.
    comps_unsorted = (_mk_comp(6, 10), _mk_comp(0, 4), _mk_comp(10, 12), _mk_comp(4, 6))
    fams = [
        ReleaseFamily.from_mapping({"start": 0, "stop": 2, "reason": "f0"}),
        ReleaseFamily.from_mapping({"start": 7, "stop": 9, "reason": "f1"}),
        ReleaseFamily.from_mapping({"start": 2, "stop": 4, "reason": "f2"}),
        ReleaseFamily.from_mapping({"start": 0, "stop": 12, "reason": "f_span"}),
    ]
    assert _run_case(comps_unsorted, fams, {0, 1, 2}) == _ref(comps_unsorted, fams, {0, 1, 2})

    # Overlapping components.
    comps_overlap = (_mk_comp(0, 4), _mk_comp(2, 6), _mk_comp(0, 6), _mk_comp(5, 10), _mk_comp(8, 12))
    fams_ov = [
        ReleaseFamily.from_mapping({"start": 0, "stop": 1, "reason": "a"}),
        ReleaseFamily.from_mapping({"start": 2, "stop": 3, "reason": "b"}),
        ReleaseFamily.from_mapping({"start": 3, "stop": 5, "reason": "c"}),
        ReleaseFamily.from_mapping({"start": 6, "stop": 7, "reason": "d"}),
        ReleaseFamily.from_mapping({"start": 9, "stop": 10, "reason": "e"}),
    ]
    assert _run_case(comps_overlap, fams_ov, {0, 2, 3, 4}) == _ref(comps_overlap, fams_ov, {0, 2, 3, 4})


def test_act54_overlapping_family_index_tag_relabel_stress() -> None:
    from haplotype_reconstruction.stages.assembly.exchange import _OverlappingFamilyIndex

    init = [ReleaseFamily.from_mapping({"start": 0, "stop": 1, "reason": "f0"})]
    idx = _OverlappingFamilyIndex(init, max_block=4)
    # Repeatedly replace the front node with 2 new nodes to trigger tag-space exhaustion and relabeling.
    expected = ["f0"]
    for step in range(200):
        nodes = idx.query(0, 1)
        assert [n.family["reason"] for n in nodes] == expected
        first = nodes[:1]
        repl = [
            ReleaseFamily.from_mapping({"start": 0, "stop": 1, "reason": f"l{step}"}),
            ReleaseFamily.from_mapping({"start": 0, "stop": 1, "reason": f"r{step}"}),
        ]
        idx.replace(first, repl)
        expected = [f"l{step}", f"r{step}", *expected[1:]]
        # Tags strictly increase along the doubly-linked list.
        cur = idx._head
        while cur.nxt is not None and cur is not idx._tail:
            assert cur.tag < cur.nxt.tag
            cur = cur.nxt
    assert [f["reason"] for f in idx.to_list()] == expected


def test_act54_phase_override_mask_unsorted_and_out_of_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    from haplotype_reconstruction.science.phase import component as phase_component
    from haplotype_reconstruction.science.phase import site_error as phase_site_error
    from haplotype_reconstruction.science.shared import cohort as shared_cohort
    from haplotype_reconstruction.science.shared import yield_loss
    from haplotype_reconstruction.stages.phase import records as phase_records
    from haplotype_reconstruction.stages.phase import tasks as phase_tasks

    n_samples, n_sites = 2, 10
    raw = np.full((n_samples, n_sites, 3), 1.0 / 3.0, dtype=np.float32)
    # Unsorted override_sites with duplicates and out-of-bounds entries (-1, n_sites)
    # assigned directly after construction (MissedLikelihoods.__init__ enforces strict sorting).
    overrides = np.array([7, -1, 2, 7, 10, 5], dtype=np.int64)
    wrapped = MissedLikelihoods(raw, rates=None)
    wrapped.override_sites = overrides
    evidence = SimpleNamespace(
        contig="c1",
        sample_ids=("s0", "s1"),
        positions=np.arange(n_sites, dtype=np.int64) * 10 + 1,
        likelihoods=wrapped,
        observed=np.ones((n_samples, n_sites), dtype=np.bool_),
        counts=np.ones((n_samples, n_sites, 2), dtype=np.int32),
        loo_frequencies=np.full(n_sites, 0.5, dtype=np.float64),
        founder_excluded=np.zeros(n_samples, dtype=np.bool_),
    )
    painting = SimpleNamespace(components=(SimpleNamespace(states=SimpleNamespace(classes=np.array([0]), n_states=1)),))
    refit = SimpleNamespace(
        components=(
            SimpleNamespace(
                inference=np.zeros((2, n_sites), dtype=np.int8),
                yield_sites=np.array([0, 1, 2, 3, 4], dtype=np.int64),
                yield_rho=np.full(5, 0.1, dtype=np.float64),
            ),
        )
    )
    read_model = SimpleNamespace(
        error_and_heterozygote=lambda: (np.full(n_samples, 0.01), np.full(n_samples, 0.5)),
        heterozygote_inverse_concentration=10.0,
    )
    seen_masks: list[np.ndarray] = []
    monkeypatch.setattr(phase_tasks, "use_windows", lambda *a, **kw: False)
    monkeypatch.setattr(shared_cohort, "painting_cohort", lambda *a, **kw: None)
    monkeypatch.setattr(phase_tasks, "chromosome_prior_counts", lambda *a, **kw: None)
    monkeypatch.setattr(phase_records, "canonical_component_inputs", lambda *a, **kw: None)
    monkeypatch.setattr(phase_site_error, "fit_site_error", lambda *a, **kw: None)
    monkeypatch.setattr(
        yield_loss,
        "build_state_yield_table",
        lambda *_a, exclude_mask=None, **_kw: (seen_masks.append(exclude_mask.copy()), None)[1],
    )
    monkeypatch.setattr(np, "isin", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("np.isin fallback used")))

    def fake_phase_contig(*_a, **_kw):
        ws = _a[6]
        assert ws.prepare_yield is not None
        obs = SimpleNamespace(absolute_site_indices=np.array([1, 2, 3, 5, 7, 9], dtype=np.int64))
        ws.prepare_yield(0, obs, np.array([0, 1, 2, 3, 4, 5], dtype=np.int64), np.arange(6, dtype=np.int64))
        return "done"

    monkeypatch.setattr(phase_component, "phase_contig", fake_phase_contig)
    out = phase_tasks.execute_contig(
        evidence, painting, refit, SimpleNamespace(), SimpleNamespace(), PhaseParameters(), PhaseInputIdentities("e", "p", "r", "d", "m"),  # type: ignore[arg-type]
        read_model=read_model, validated=True,  # type: ignore[arg-type]
    )
    assert out == "done"
    assert len(seen_masks) == 1
    assert seen_masks[0].tolist() == [False, True, False, True, True, False]


# ---------------------------------------------------------------------------
# ACT-58 (L-13, AUD-82d): _ExchangeBuilder incremental leaf overrides & commit
# ---------------------------------------------------------------------------
def test_act58_exchange_builder_incremental_no_typed_list_rebuild() -> None:
    from haplotype_reconstruction.stages.assembly.exchange import _ExchangeBuilder
    from haplotype_reconstruction.stages.assembly.team import RefinementTeam

    rng = np.random.default_rng(7)
    n_samples, n_blocks, sites_per = 4, 6, 3
    n_sites = n_blocks * sites_per
    panels = []
    for b in range(n_blocks):
        alleles = rng.integers(0, 2, size=(2, sites_per), dtype=np.int8)
        panels.append(
            PreparedPanel(
                block=b,
                site_start=b * sites_per,
                positions=np.arange(b * sites_per, (b + 1) * sites_per, dtype=np.int64) * 100 + 1,
                kept=np.ones(sites_per, dtype=np.bool_),
                released=alleles.copy(),
                inference=alleles.copy(),
                alt_probability=np.where(alleles == 1, 0.99, 0.01),
                support=np.full((2, sites_per), 10.0),
            )
        )
    latent = [None] * n_blocks
    evidence = np.ascontiguousarray(rng.uniform(0.1, 1.0, size=(n_samples, n_sites, 3)), dtype=np.float32)
    kept = np.ones(n_sites, dtype=np.bool_)
    offsets = np.arange(0, n_sites + 1, sites_per, dtype=np.int64)
    hazards = np.full(max(0, n_sites - 1), 1e-4, dtype=np.float64)
    team = RefinementTeam(1, FixedBudget(1))
    builder = _ExchangeBuilder(panels, latent, evidence, kept, offsets, hazards, lambda k, _b: 0.0, team)
    orig_typed_list = builder._base_typed_leaves

    base_rows = np.tile(np.arange(2, dtype=np.int64)[:, None], (1, n_blocks))
    s_base = builder(panels, latent, changed_blocks=())
    assert s_base._leaves is orig_typed_list

    # Trial modifies block 2 only (adds a 3rd row) -> reuses the same typed List object via swap/restore.
    b2 = panels[2]
    new_row = (1 - b2.inference[0:1]).astype(np.int8)
    b2_trial = replace(
        b2,
        released=np.vstack([b2.released, new_row]),
        inference=np.vstack([b2.inference, new_row]),
        alt_probability=np.vstack([b2.alt_probability, np.full((1, sites_per), 0.5)]),
        support=np.vstack([b2.support, np.zeros((1, sites_per))]),
    )
    trial_panels = list(panels)
    trial_panels[2] = b2_trial
    trial_rows = base_rows.copy()
    trial_rows[0, 2] = 2

    s_trial = builder(trial_panels, latent, changed_blocks=(2,))
    assert s_trial._leaves is orig_typed_list
    a_base_before = s_base._materialize_alleles(base_rows)
    a_trial = s_trial._materialize_alleles(trial_rows)
    a_base_after = s_base._materialize_alleles(base_rows)
    assert np.array_equal(a_base_before, a_base_after)
    assert np.array_equal(a_trial[0, 2 * sites_per : 3 * sites_per], new_row[0])

    # Commit updates typed List in place (no rebuild) and an earlier scorer still evaluates its pre-commit snapshot!
    builder.commit(trial_panels, latent, changed_blocks=(2,))
    assert builder._base_typed_leaves is orig_typed_list
    s_base_stale = s_base._materialize_alleles(base_rows)
    assert np.array_equal(s_base_stale, a_base_before)
    assert np.array_equal(builder(trial_panels, latent, changed_blocks=())._materialize_alleles(trial_rows), a_trial)
    builder.close()


# ---------------------------------------------------------------------------
# ACT-61 (AUD-82e, H_lvl) & join_records / storage secondary wins
# ---------------------------------------------------------------------------
def test_act61_expand_level_clamps_min_informative_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    from haplotype_reconstruction.engine import records as engine_records
    from haplotype_reconstruction.science.assembly.evidence import AssemblyEvidence
    from haplotype_reconstruction.science.assembly.parameters import (
        CountRuleParameters,
        JoinParameters,
        LinkerParameters,
    )
    from haplotype_reconstruction.stages.assembly import levels

    n_blocks = 8
    prepared = tuple(
        PreparedPanel(
            block=b,
            site_start=b,
            positions=np.array([b * 100 + 1], dtype=np.int64),
            kept=np.array([True]),
            released=np.array([[0], [1]], dtype=np.int8),
            inference=np.array([[0], [1]], dtype=np.int8),
            alt_probability=np.array([[0.1], [0.9]], dtype=np.float64),
            support=np.array([[10.0], [10.0]], dtype=np.float64),
        )
        for b in range(n_blocks)
    )
    comps = tuple(FounderComponent(b, b + 1, np.array([[0], [1]], dtype=np.int32)) for b in range(n_blocks))
    # Only (0, 1) and (6, 7) share an informative sample; all interior boundaries have 0 overlap.
    neutral = np.ones((2, n_blocks, 3), dtype=np.float32)
    neutral[0, 0] = [0.9, 0.1, 0.0]
    neutral[0, 1] = [0.9, 0.1, 0.0]
    neutral[1, 6] = [0.0, 0.1, 0.9]
    neutral[1, 7] = [0.0, 0.1, 0.9]
    ev = AssemblyEvidence(
        positions=np.arange(n_blocks, dtype=np.int64),
        neutral=neutral,
        scoring=neutral,
        observed=np.ones((2, n_blocks), dtype=np.bool_),
        kept=np.ones(n_blocks, dtype=np.bool_),
        identity="ev",
    )
    cmap = ChromosomeGeneticMap("c1", np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), 1e-8)
    settings = JoinSettings(
        LinkerParameters(), JoinParameters(), CountRuleParameters(), 0.01, True, cmap
    )
    diags: list[str] = []
    monkeypatch.setattr(engine_records, "record_diagnostic", diags.append)
    exp = levels.expand_level(
        comps,
        prepared,
        ev,
        settings,
        batch_size=4,
        min_informative=0,
        records=None,
        release_alternatives=(),
        parent=TaskKey("assembly", "level1", "c1"),
        callback=lambda out: out,
    )
    # Zero-overlap boundaries are broken (clamped to 1), so both (0,1) and (6,7) emit join tasks in one level.
    assert len(exp.subtasks) == 2
    assert any("clamped to 1" in msg for msg in diags)


def test_join_records_local_scoring_identity_vectorized_parity() -> None:
    from haplotype_reconstruction.stages.assembly.join_records import local_scoring_identity

    rng = np.random.default_rng(99)
    n, length = 6, 5000  # spans > 1 chunk of 4096
    scoring = rng.uniform(0.1, 1.0, size=(n, length, 3)).astype(np.float32)
    neutral = np.ones((n, length, 3), dtype=np.float32)
    neutral[0, 123] = [0.8, 0.1, 0.1]
    neutral[0, 4800] = [0.2, 0.5, 0.3]
    neutral[1, 4500] = [0.1, 0.1, 0.8]  # only in second chunk
    neutral[2, 50] = [0.0, 0.0, 0.0]  # sum == 0 -> uninformative
    neutral[3, :] = 2.0  # all uniform -> uninformative
    neutral[4, 4095] = [0.9, 0.05, 0.05]  # chunk boundary
    neutral[4, 4096] = [0.05, 0.05, 0.9]
    obj = np.ones(length, dtype=np.bool_)
    samples = np.arange(n, dtype=np.int64)

    # Independent reference reproducing the exact pre-4.47 scalar scan.
    from haplotype_reconstruction.core.digest import array_digest

    bounds_idx = np.full((n, 2), -1, dtype=np.int64)
    bounds_val = np.zeros((n, 2, 3), dtype=np.float32)
    for s in range(n):
        hits = [
            j
            for j in range(10, 4950)
            if (float(neutral[s, j, 0]) + float(neutral[s, j, 1]) + float(neutral[s, j, 2])) > 0.0
            and not (float(neutral[s, j, 0]) == float(neutral[s, j, 1]) == float(neutral[s, j, 2]))
        ]
        if hits:
            bounds_idx[s, 0] = hits[0] - 10
            bounds_idx[s, 1] = hits[-1] - 10
            bounds_val[s, 0] = scoring[s, hits[0]]
            bounds_val[s, 1] = scoring[s, hits[-1]]
    want = json_digest(
        dict(
            base="base",
            objective=array_digest(obj[10:4950]),
            boundary_sites=array_digest(bounds_idx),
            boundary_values=array_digest(bounds_val),
        )
    )
    got = local_scoring_identity("base", obj, scoring, neutral, samples, 10, 4950)
    assert got == want


# ---------------------------------------------------------------------------
# T2-10: discovery/records.py RecordInfo.identity keying
# ---------------------------------------------------------------------------
def test_t2_10_discovery_checked_key_requires_identity_and_handles_none_path(tmp_path: Path) -> None:
    from haplotype_reconstruction.stages.discovery import records as disc_records

    p = tmp_path / "c1.ckpt"
    p.write_bytes(b"data")
    assert disc_records._checked_key(p, "plan-1") is None
    assert disc_records._checked_key(p, "plan-1", None) is None
    assert disc_records._checked_key(p, "plan-1", "") is None
    assert disc_records._checked_key(None, "plan-1", "a" * 32) is None
    k1 = disc_records._checked_key(p, "plan-1", "a" * 32)
    k2 = disc_records._checked_key(p, "plan-1", "b" * 32)
    assert k1 is not None and k2 is not None and k1 != k2


# ---------------------------------------------------------------------------
# T2-12: gap_refit.py skipped_panel_cap diagnostic & counter
# ---------------------------------------------------------------------------
def test_t2_12_gap_refit_skipped_panel_cap_counter_and_diagnostic(monkeypatch: pytest.MonkeyPatch) -> None:
    from haplotype_reconstruction.stages.assembly import gap_refit

    old_rows = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32)
    new_rows = np.array([[0, 2, 0], [1, 1, 1]], dtype=np.int32)
    comp = FounderComponent(0, 3, old_rows)
    cap = gap_refit._rebind_panel_cap(2)
    over_panels = tuple(old_rows.copy() for _ in range(cap + 1))

    fam_bio = ReleaseFamily.from_mapping(
        {"start": 0, "stop": 3, "reason": "same_k_equal_F", "status": "", "unresolved_search": False, "panels": over_panels}
    )
    fam_unres = ReleaseFamily.from_mapping(
        {"start": 0, "stop": 3, "reason": "same_k_equal_F", "status": "", "unresolved_search": True, "panels": over_panels}
    )
    fam_disjoint = ReleaseFamily.from_mapping(
        {"start": 0, "stop": 1, "reason": "same_k_equal_F", "status": "", "unresolved_search": False, "panels": over_panels}
    )
    diags: list[str] = []
    monkeypatch.setattr(gap_refit, "record_diagnostic", diags.append)
    skips = [0]
    out = gap_refit._rebind_release_alternatives(
        (fam_bio, fam_unres, fam_disjoint), comp, old_rows, new_rows, None, skipped_panel_cap=skips
    )
    assert out == (fam_bio, fam_unres, fam_disjoint)
    assert skips == [1]  # only the overlapping resolved biological family counts
    assert len(diags) == 1 and "exceed cap" in diags[0]


# ---------------------------------------------------------------------------
# T2-13: selection/tasks.py _shares_likelihood_memory for LikelihoodView
# ---------------------------------------------------------------------------
def test_t2_13_shares_likelihood_memory_unwraps_missed_likelihoods(monkeypatch: pytest.MonkeyPatch) -> None:
    from haplotype_reconstruction.stages.selection import tasks as sel_tasks

    raw = np.array([[[0.1, 0.2, 0.7], [0.8, 0.1, 0.1]]], dtype=np.float64)
    raw_before = raw.copy()
    wrapped = MissedLikelihoods(raw, rates=None)
    assert sel_tasks._shares_likelihood_memory(raw, wrapped) is True

    nested = MissedLikelihoods(wrapped, rates=None)
    assert sel_tasks._shares_likelihood_memory(raw, nested) is True

    # Unknown custom wrapper conservatively returns True.
    class _OpaqueView:
        def __init__(self, arr):
            self._arr = arr

    assert sel_tasks._shares_likelihood_memory(raw, _OpaqueView(raw)) is True
    assert sel_tasks._shares_likelihood_memory(raw.copy(), wrapped) is False

    # End-to-end _run_refit check with slice columns and search_alleles_reversed=True does not mutate raw.
    seen_gl = []
    monkeypatch.setattr(sel_tasks, "gather_likelihoods", lambda _src, _cols: raw)
    monkeypatch.setattr(sel_tasks, "mix_likelihoods", lambda gl, bg, o, m: (seen_gl.append(gl.copy()), gl)[1])
    monkeypatch.setattr(sel_tasks, "refit_component", lambda *a, **kw: "ok")
    monkeypatch.setattr(sel_tasks, "finish_component", lambda t, o, s: o)
    task = ContextRefitTask(
        index=0,
        members=(0,),
        h=np.zeros((1, 2), dtype=np.int8),
        columns=slice(0, 2),  # type: ignore[arg-type]
        starts=np.array([0], dtype=np.int64),
        stops=np.array([2], dtype=np.int64),
        intervals_morgans=np.empty(0, dtype=np.float64),
        rate=0.01,
        config=ContextRefitParameters(),
        unknown_mass=0.0,
        census_key=None,
        template=np.zeros(2, dtype=np.int8),
        block_ids=(0,),
        carriers=np.ones((1, 1), dtype=np.bool_),
        search_alleles_reversed=True,
    )
    sel_tasks._run_refit(
        task,
        wrapped,  # type: ignore[arg-type]
        np.ones((1, 2), dtype=np.bool_),
        np.full((1, 2, 2), 0.25, dtype=np.float64),
        outlier_rate=0.0,
        reverse=False,
    )
    # Exact check: raw must be completely untouched; reversed gl swapped homozygotes [0] <-> [2].
    assert np.array_equal(raw, raw_before)
    assert np.array_equal(seen_gl[0], raw_before[..., ::-1])


def test_storage_sample_slices_includes_partial_bytes_and_caches_caps() -> None:
    from haplotype_reconstruction.science.assembly.refinement.window import (
        PARTIAL_SITE_BYTES,
        WINDOW_BYTES,
        WINDOW_SITE_BYTES,
    )
    from haplotype_reconstruction.stages.assembly.storage import Windows

    ev = np.zeros((100, 1000, 3), dtype=np.float32)
    kept = np.ones(1000, dtype=np.bool_)
    partial = np.ones(1000, dtype=np.bool_)
    hazards = np.zeros(999, dtype=np.float64)
    win = Windows(ev, kept, partial, hazards, resident=False, capacity=500)
    assert win._partial_count == 1000
    assert win.sample_slices(0, 100) == [(0, 100)]
    # Force a tight budget by monkeypatching sites count.
    win.sites = WINDOW_BYTES // (WINDOW_SITE_BYTES + PARTIAL_SITE_BYTES)
    win._partial_count = win.sites
    slices = win.sample_slices(0, 4)
    assert slices == [(0, 1), (1, 2), (2, 3), (3, 4)]


# ---------------------------------------------------------------------------
# ADV47-09-01 & ADV47-09-02: assembly.records._EXPECTED_CACHE sibling payload & parameters
# ---------------------------------------------------------------------------
def test_adv47_09_01_02_assembly_expected_cache_sibling_obs_and_parameters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from haplotype_reconstruction.contracts.payload import to_payload
    from haplotype_reconstruction.science.assembly.parameters import AssemblyParameters
    from haplotype_reconstruction.science.selection.parameters import SelectionParameters
    from haplotype_reconstruction.stages.assembly import records as asm_records
    from haplotype_reconstruction.stages.evidence import records as ev_records
    from haplotype_reconstruction.stages.relatedness import working_map
    from haplotype_reconstruction.stages.selection import records as sel_records

    root = tmp_path / "run"
    store = CheckpointStore(root)
    bind_payload_identity(store.contig("c1"), "a" * 64)
    bind_payload_identity(store.contig("c2"), "b" * 64)
    ev_id = "e" * 64
    sel_id = "s" * 64
    publish(store.contig("c1"), ev_records.EVIDENCE, ev_id, {"schema": ev_records.SCHEMA})
    sel_key = "selection/selected/c1/l2"
    publish(store.contig("c1"), sel_key, sel_id, {"schema": 1})

    asm_params = AssemblyParameters(read_classes=1)
    manifest = {
        "contigs": ["c1", "c2"],
        "sample_ids": ["s0", "s1"],
        "numerical_policy": {"python": "3.14", "numpy": "2.0", "scipy": "1.14", "numba": "0.60", "llvmlite": "0.43"},
        "ties": {"reverse": False, "keep": []},
        "parameters": {
            "local_selection": to_payload(SelectionParameters()),
            "assembly": to_payload(asm_params),
            "relatedness": {"rate_estimate": "fixed"},
        },
    }
    asm_records._EXPECTED_CACHE.clear()
    monkeypatch.setattr(source_identity, "_SOURCES_FIXED", True)
    monkeypatch.setattr(working_map, "map_identity", lambda *a, **kw: "map_1")
    monkeypatch.setattr(
        ev_records,
        "result_reader",
        lambda *a, **kw: SimpleNamespace(key=ev_records.EVIDENCE, identity=ev_id),
    )
    sel_calls = [0]

    def fake_sel_reader(*a, **kw):
        sel_calls[0] += 1
        return SimpleNamespace(key=sel_key, identity=sel_id)

    monkeypatch.setattr(sel_records, "result_reader", fake_sel_reader)

    r1 = asm_records.expected(store, manifest, contig="c1")
    assert sel_calls[0] == 1
    # Identical call hits cache.
    r1_hit = asm_records.expected(store, manifest, contig="c1")
    assert sel_calls[0] == 1 and r1_hit.identity == r1.identity
    # Explicit parameters equal to manifest shares cache entry.
    r1_same_p = asm_records.expected(store, manifest, contig="c1", parameters=asm_params)
    assert sel_calls[0] == 1 and r1_same_p.identity == r1.identity

    # ADV47-09-01: rewriting sibling contig c2's input/payload invalidates c1's cache when rm_id is None.
    store.contig("c2").put("input/payload", {"schema": 1, "identity": "c" * 64})
    r1_after_c2 = asm_records.expected(store, manifest, contig="c1")
    assert sel_calls[0] == 2 and r1_after_c2.identity == r1.identity

    # ADV47-09-02: distinct parameters override misses cache and does not poison parameters=None (both branches).
    custom_params = replace(asm_params, batch_size=asm_params.batch_size + 1)
    r_custom = asm_records.expected(store, manifest, contig="c1", parameters=custom_params)
    assert sel_calls[0] == 3 and r_custom.identity != r1.identity
    r_default_again = asm_records.expected(store, manifest, contig="c1")
    assert sel_calls[0] == 3 and r_default_again.identity == r1.identity

    # Also test custom called FIRST on upstream is not None branch (no poisoning).
    up = {"panels": sel_id, "evidence": ev_id, "payload": "a" * 64, "map": "map_1"}
    up_custom = asm_records.expected(store, manifest, contig="c1", upstream=up, parameters=custom_params)
    up_default = asm_records.expected(store, manifest, contig="c1", upstream=up)
    assert up_custom.identity != up_default.identity
    assert up_default.identity == r1.identity and up_custom.identity == r_custom.identity


# ---------------------------------------------------------------------------
# ADV47-09-03: _panel_digest domain separation between 2D and ragged branches
# ---------------------------------------------------------------------------
def test_adv47_09_03_panel_digest_domain_separation() -> None:
    from haplotype_reconstruction.stages.assembly.exchange import _panel_digest

    ragged = [(0, 1), (1,)]
    rect = np.array([[0, 1], [1, 1]], dtype=np.int64)
    assert _panel_digest(ragged) != _panel_digest(rect)
    assert _panel_digest([(0, 1), (1, 1)]) == _panel_digest(rect)


# ---------------------------------------------------------------------------
# ADV47-09-04: _ExchangeBuilder / _ExchangeScorer locking & lease keying
# ---------------------------------------------------------------------------
def test_adv47_09_04_exchange_locking_and_lease_keying(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    from haplotype_reconstruction.stages.assembly import exchange as ex_mod
    from haplotype_reconstruction.stages.assembly.team import RefinementTeam

    rng = np.random.default_rng(4470904)
    n_samples, n_blocks, sites_per = 4, 3, 2
    n_sites = n_blocks * sites_per
    panels = []
    for b in range(n_blocks):
        alleles = rng.integers(0, 2, size=(2, sites_per), dtype=np.int8)
        panels.append(
            PreparedPanel(
                block=b,
                site_start=b * sites_per,
                positions=np.arange(b * sites_per, (b + 1) * sites_per, dtype=np.int64) * 100 + 1,
                kept=np.ones(sites_per, dtype=np.bool_),
                released=alleles.copy(),
                inference=alleles.copy(),
                alt_probability=np.where(alleles == 1, 0.99, 0.01),
                support=np.full((2, sites_per), 10.0),
            )
        )
    latent = [None] * n_blocks
    evidence = np.ascontiguousarray(rng.uniform(0.1, 1.0, size=(n_samples, n_sites, 3)), dtype=np.float32)
    kept = np.ones(n_sites, dtype=np.bool_)
    offsets = np.arange(0, n_sites + 1, sites_per, dtype=np.int64)
    hazards = np.full(n_sites - 1, 1e-4, dtype=np.float64)
    team = RefinementTeam(1, FixedBudget(1))

    # Force streaming (resident=False) Windows and stub score_panel to avoid cold Numba compile in lock test.
    monkeypatch.setattr(
        ex_mod,
        "_windows",
        lambda ev, kp, part, haz: ex_mod.Windows(ev, kp, part, haz, resident=False, capacity=n_sites),
    )
    monkeypatch.setattr(ex_mod, "score_panel", lambda *a, **kw: np.zeros(n_samples, dtype=np.float64))
    builder = ex_mod._ExchangeBuilder(panels, latent, evidence, kept, offsets, hazards, lambda k, _b: 0.0, team)
    win1 = builder._base_windows
    assert not win1.resident
    base_rows = np.tile(np.arange(2, dtype=np.int64)[:, None], (1, n_blocks))

    # 1. T2 acquires a lease on win1; T1 commits a partial update (win2); T2 acquires a lease on win2.
    s1 = builder(panels, latent)
    t2_id: list[int] = []
    t2_ready = threading.Event()
    t1_done = threading.Event()
    t2_done = threading.Event()
    t2_errors: list[BaseException] = []

    def worker() -> None:
        try:
            t2_id.append(threading.get_ident())
            s1.per_sample(base_rows, team)
            t2_ready.set()
            assert t1_done.wait(timeout=5.0)
            s2 = builder(builder._base_panels, builder._base_latent)
            s2.per_sample(base_rows, team)
            t2_done.set()
        except BaseException as exc:
            t2_errors.append(exc)
            t2_ready.set()
            t2_done.set()

    th = threading.Thread(target=worker)
    th.start()
    assert t2_ready.wait(timeout=5.0)
    assert not t2_errors
    assert (t2_id[0], id(win1), 2) in builder._leases

    # Introduce a partial allele (-1) on block 0 to trigger partial_updates -> new _base_windows.
    inf0 = panels[0].inference.copy()
    inf0[0, 0] = -1
    p0_part = replace(panels[0], inference=inf0, released=inf0.copy())
    panels2 = [p0_part, panels[1], panels[2]]
    builder.commit(panels2, latent, changed_blocks=(0,))
    win2 = builder._base_windows
    assert win2 is not win1 and not win2.resident
    t1_done.set()
    assert t2_done.wait(timeout=5.0)
    th.join(timeout=5.0)
    assert not t2_errors
    assert (t2_id[0], id(win2), 2) in builder._leases
    assert (t2_id[0], id(win1), 2) not in builder._leases

    # 2. Clearing scorer._owner concurrently during _materialize_alleles does not raise AttributeError in per_sample.
    s_race = builder(panels2, latent)
    orig_mat = s_race._materialize_alleles

    def mat_and_detach(panel_i64):
        res = orig_mat(panel_i64)
        with builder._leaves_lock:
            s_race._owner = None
        return res

    monkeypatch.setattr(s_race, "_materialize_alleles", mat_and_detach)
    s_race.per_sample(base_rows, team)

    # 3. Concurrent commit during _build_windows retries __call__ so scorer._version matches the latest commit.
    inf1 = panels2[1].inference.copy()
    inf1[0, 0] = -1
    panels3 = [panels2[0], replace(panels2[1], inference=inf1, released=inf1.copy()), panels2[2]]
    inf2 = panels2[2].inference.copy()
    inf2[1, 0] = 1 - inf2[1, 0]
    panels_interleaved = [panels2[0], panels2[1], replace(panels2[2], inference=inf2, released=inf2.copy())]
    orig_build_win = builder._build_windows
    interleaved = {"done": False}
    build_calls = [0]

    def build_win_with_commit(*args, **kwargs):
        build_calls[0] += 1
        if not interleaved["done"]:
            interleaved["done"] = True
            builder.commit(panels_interleaved, latent, changed_blocks=(2,))
        return orig_build_win(*args, **kwargs)

    monkeypatch.setattr(builder, "_build_windows", build_win_with_commit)
    v_before = builder._version
    s_retried = builder(panels3, latent)
    assert build_calls[0] == 2
    assert s_retried._version == v_before + 1
    assert builder._version == v_before + 1
    builder.close()


# ---------------------------------------------------------------------------
# ADV47-09-05: gap_refit._shares_likelihood_memory descends into LikelihoodSlice.source
# ---------------------------------------------------------------------------
def test_adv47_09_05_gap_refit_shares_memory_traverses_likelihood_slice() -> None:
    from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods, LikelihoodSlice
    from haplotype_reconstruction.stages.assembly import gap_refit

    raw = np.array([[[0.1, 0.2, 0.7], [0.8, 0.1, 0.1]]], dtype=np.float64)
    sliced = LikelihoodSlice(MissedLikelihoods(raw, rates=None), 0, 2)
    assert gap_refit._shares_likelihood_memory(raw, sliced) is True
    priv = gap_refit._ensure_private_gl(raw, sliced)
    assert priv is not raw and not np.shares_memory(priv, raw)
    assert gap_refit._shares_likelihood_memory(raw.copy(), sliced) is False

    coded = CodedLikelihoods(
        sites=2,
        widths=np.array([0], dtype=np.uint8),
        rows=np.array([0], dtype=np.int64),
        offsets=np.array([0, 0], dtype=np.int64),
        pairs=np.empty((0, 2), dtype=np.int32),
        values=np.empty((0, 3), dtype=np.float64),
        codes8=np.empty((0, 2), dtype=np.uint8),
        codes16=np.empty((0, 2), dtype=np.uint16),
        codes32=np.empty((0, 2), dtype=np.uint32),
        dense=raw.copy(),
    )
    assert gap_refit._shares_likelihood_memory(raw, LikelihoodSlice(coded, 0, 2)) is False


# ---------------------------------------------------------------------------
# ADV47-09-06: DerivationCache.get_or_compute releases locks before compute() on generation mismatch
# ---------------------------------------------------------------------------
def test_adv47_09_06_derivation_cache_reentrant_compute_after_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from haplotype_reconstruction.stages import record_support

    store = CheckpointStore(tmp_path / "run")
    manifest = {"contigs": ["c1"], "sample_ids": ["s0"]}
    cache: record_support.DerivationCache[str] = record_support.DerivationCache(require_fixed=False)

    # Path 1: clear() runs between gen capture and acquiring _guard (inside store_binding).
    orig_binding = record_support.store_binding
    triggered = {"done": False}

    def binding_then_clear(*args, **kwargs):
        res = orig_binding(*args, **kwargs)
        if not triggered["done"]:
            triggered["done"] = True
            cache.clear()
        return res

    monkeypatch.setattr(record_support, "store_binding", binding_then_clear)

    def reentrant_compute() -> str:
        # Must not deadlock on cache._guard!
        return cache.get_or_compute(store, manifest, ("inner",), lambda: "ok1") or ""

    out1: list[str] = []
    th1 = threading.Thread(target=lambda: out1.append(cache.get_or_compute(store, manifest, ("outer",), reentrant_compute) or ""))
    th1.start()
    th1.join(timeout=5.0)
    assert not th1.is_alive(), "deadlock in DerivationCache on first generation-mismatch branch"
    assert out1 == ["ok1"]

    # Path 2: clear() runs while thread T2 waits on entry[0] held by T1; T2's compute() re-enters cache.
    monkeypatch.setattr(record_support, "store_binding", orig_binding)
    cache.clear()
    t1_in_compute = threading.Event()
    t1_release = threading.Event()

    def t1_compute() -> str:
        t1_in_compute.set()
        assert t1_release.wait(timeout=5.0)
        cache.clear()
        return "from_t1"

    def t2_compute() -> str:
        # Must hold neither _guard nor entry[0].
        return cache.get_or_compute(store, manifest, ("same",), lambda: "from_t2_reentrant") or ""

    out2: list[str] = []
    th_a = threading.Thread(target=lambda: cache.get_or_compute(store, manifest, ("same",), t1_compute))
    th_a.start()
    assert t1_in_compute.wait(timeout=5.0)
    th_b = threading.Thread(target=lambda: out2.append(cache.get_or_compute(store, manifest, ("same",), t2_compute) or ""))
    th_b.start()
    # Wait until th_b increments entry[1] to 2 before releasing th_a.
    deadline = __import__("time").monotonic() + 5.0
    while __import__("time").monotonic() < deadline:
        with cache._guard:
            if any(entry[1] >= 2 for entry in cache._locks.values()):
                break
    t1_release.set()
    th_a.join(timeout=5.0)
    th_b.join(timeout=5.0)
    assert not th_b.is_alive(), "deadlock in DerivationCache on second generation-mismatch branch"
    assert out2 == ["from_t2_reentrant"]
    assert not cache._locks


# ---------------------------------------------------------------------------
# ADV47-01 cross-shard note #1: Windows._fresh guards _partial_caps with _lock
# ---------------------------------------------------------------------------
def test_adv47_01_storage_partial_caps_locked(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    from haplotype_reconstruction.stages.assembly.storage import Windows

    ev = np.zeros((2, 200, 3), dtype=np.float32)
    kept = np.ones(200, dtype=np.bool_)
    partial = np.zeros(200, dtype=np.bool_)
    partial[::3] = True
    hazards = np.zeros(199, dtype=np.float64)
    win = Windows(ev, kept, partial, hazards, resident=False, capacity=200)

    # Concurrent calls on distinct sizes respect the 64-entry cap without races.
    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def many_sizes(offset: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            for sz in range(1 + offset * 12, 1 + (offset + 1) * 12):
                win._fresh(2, capacity=sz)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=many_sizes, args=(i,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=5.0)
    assert not errors
    assert len(win._partial_caps) <= 64

    # Concurrent calls on the same uncached size compute np.cumsum only once (serialized by self._lock).
    win2 = Windows(ev, kept, partial, hazards, resident=False, capacity=200)
    orig_cumsum = np.cumsum
    calls = [0]
    first_entered = threading.Event()

    def slow_cumsum(*args, **kwargs):
        calls[0] += 1
        first_entered.set()
        __import__("time").sleep(0.05)
        return orig_cumsum(*args, **kwargs)

    monkeypatch.setattr(np, "cumsum", slow_cumsum)
    t_a = threading.Thread(target=lambda: win2._fresh(2, capacity=77))
    t_b = threading.Thread(target=lambda: (first_entered.wait(timeout=5.0), win2._fresh(2, capacity=77)))
    t_a.start()
    t_b.start()
    t_a.join(timeout=5.0)
    t_b.join(timeout=5.0)
    assert calls[0] == 1
