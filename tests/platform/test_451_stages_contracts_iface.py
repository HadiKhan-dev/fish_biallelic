"""Regression tests for v4.51.0 BugHunt-08 & BugHunt-09 fixes (BH08-01..03, 05..07; BH09-01..08)."""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.contigs import AnalysisContigs
from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods, gather_likelihoods
from haplotype_reconstruction.contracts.observations import PairArray, gather_observed
from haplotype_reconstruction.contracts.pedigree import ParentEligibility
from haplotype_reconstruction.engine.graph import Task, TaskKey
from haplotype_reconstruction.interface import copy_run, reuse, run as interface_run
from haplotype_reconstruction.interface.settings.load import load_settings, write_settings
from haplotype_reconstruction.outputs.reports.ties import _Ambiguity
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.discovery.run import BlockEvidence
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.shared.observation import MissedLikelihoods
from haplotype_reconstruction.stages import framework
from haplotype_reconstruction.stages.analysis.records import DEFINITION, output_directory
from haplotype_reconstruction.stages.discovery import tasks as discovery_tasks
from haplotype_reconstruction.stages.painting import (
    compute as painting_compute,
    contamination as painting_contamination,
    evidence_windows,
    repaint,
)
from haplotype_reconstruction.stages.pedigree import prepare as pedigree_prepare, tasks as pedigree_tasks
from haplotype_reconstruction.stages.phase import records as phase_records, tasks as phase_tasks
from haplotype_reconstruction.store.container import CheckpointFile, _INDEXES
from haplotype_reconstruction.store.protocol import ClaimBusy, claim, publish
from haplotype_reconstruction.store.store import CheckpointStore


# ---------------------------------------------------------------------------
# BH08-01: discovery.execute_block_batch uses ClaimedBatch
# ---------------------------------------------------------------------------


def test_bh08_01_execute_block_batch_uses_claimed_batch_and_raises_busy(tmp_path, monkeypatch):
    file = CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")

    def _ev(block_idx: int) -> BlockEvidence:
        return BlockEvidence(
            block=block_idx,
            site_start=block_idx * 4,
            positions=np.arange(block_idx * 4, block_idx * 4 + 4, dtype=np.int64),
            kept=np.ones(4, dtype=np.bool_),
            likelihoods=np.full((2, 4, 3), 1.0 / 3.0, dtype=np.float64),
            observed=np.ones((2, 4), dtype=np.bool_),
            cohort=np.full(4, 0.5, dtype=np.float64),
        )

    computed: list[int] = []

    def fake_discover(evidence, key, identity, *_a, **_kw):
        computed.append(evidence.block)
        return None, (
            (discovery_tasks.diagnostic_key(evidence.block), identity, {"schema": 1}),
            (key, identity, {"schema": 1, "block": evidence.block, "kind": "uninformative", "result": None}),
        )

    monkeypatch.setattr(discovery_tasks, "_discover_block_entries", fake_discover)
    ev0, ev1 = _ev(0), _ev(1)
    id0, id1 = "id-block-0", "id-block-1"
    key0 = discovery_tasks.block_key(0)
    key1 = discovery_tasks.block_key(1)

    # Hold the claim for block 0 externally; execute_block_batch must skip block 0 (never compute it),
    # complete and publish block 1, and then raise ClaimBusy.
    with claim(file, key0, id0, blocking=False) as needed:
        assert needed is True
        with pytest.raises(ClaimBusy):
            discovery_tasks.execute_block_batch(
                file,
                (id0, id1),
                (ev0, ev1),
                DiscoveryParameters(),
                outlier_rate=0.0,
                bin_resets=(0.01, 0.01),
                intervals=(np.full(3, 1e-4), np.full(3, 1e-4)),
                return_results=False,
            )

    assert computed == [1]
    assert not file.has(key0)
    assert file.has(key1)


# ---------------------------------------------------------------------------
# BH08-02: PhaseMemo identity-scoping, forget_index + .lock cleanup, and publish_contig claim
# ---------------------------------------------------------------------------


def test_bh08_02_phase_memo_identity_scoped_and_remove_cleans_index_and_lock(tmp_path):
    ckpt = CheckpointFile(tmp_path / "chr1.ckpt", kind="contig", name="chr1")
    id_a = "aaaa1111bbbb2222cccc3333"
    id_b = "dddd4444eeee5555ffff6666"
    memo_a = phase_records.PhaseMemo(ckpt, SimpleNamespace(identity=id_a))
    memo_b = phase_records.PhaseMemo(ckpt, SimpleNamespace(identity=id_b))

    path_a = Path(memo_a.file.path)
    path_b = Path(memo_b.file.path)
    assert path_a.name == f"chr1.ckpt.phase.{id_a[:16]}.partial"
    assert path_b.name == f"chr1.ckpt.phase.{id_b[:16]}.partial"
    assert path_a != path_b

    # Populate both partial containers + companion .lock files.
    publish(memo_a.file, "unit/a", id_a, {"ok": 1})
    publish(memo_b.file, "unit/b", id_b, {"ok": 2})
    lock_a = path_a.with_name(path_a.name + ".lock")
    lock_a.write_bytes(b"")
    assert str(path_a) in _INDEXES

    # Removing memo_a must clean path_a, lock_a, and _INDEXES[path_a] without touching memo_b.
    memo_a.remove()
    assert not path_a.exists()
    assert not lock_a.exists()
    assert str(path_a) not in _INDEXES
    assert path_b.exists()
    memo_b.remove()
    assert not path_b.exists()


def test_bh08_02_publish_contig_claims_key_and_rejects_busy(tmp_path, monkeypatch):
    ckpt = CheckpointFile(tmp_path / "chr1.ckpt", kind="contig", name="chr1")
    expected_id = "1234567890abcdef1234567890abcdef"
    expected = SimpleNamespace(
        identity=expected_id,
        tie_reverse=False,
        code={},
        numerical_policy={},
        parameters={},
    )
    monkeypatch.setattr(phase_records, "validate_canonical_inputs", lambda *_a, **_kw: None)
    monkeypatch.setattr(phase_records, "derivation", lambda *_a, **_kw: SimpleNamespace(identity=expected_id))
    called = [0]
    monkeypatch.setattr(phase_tasks, "execute_contig", lambda *_a, **_kw: called.__setitem__(0, called[0] + 1))

    ev = SimpleNamespace(contig="chr1", sample_ids=("s0", "s1"))
    painting = SimpleNamespace(components=(SimpleNamespace(),))
    with claim(ckpt, phase_records.KEY, expected_id, blocking=False) as needed:
        assert needed is True
        with pytest.raises(ClaimBusy):
            phase_tasks.publish_contig(
                ckpt, ev, painting, None, None, None, None, None, expected
            )
    assert called[0] == 0


# ---------------------------------------------------------------------------
# BH08-03: _Progress identity-scoping, forget_index + .lock cleanup, safe removal
# ---------------------------------------------------------------------------


def test_bh08_03_painting_progress_identity_scoped_and_cleans_cache_and_lock(tmp_path):
    ckpt = CheckpointFile(tmp_path / "chr1.ckpt", kind="contig", name="chr1")
    id_a = "1111aaaa2222bbbb3333"
    id_b = "4444cccc5555dddd6666"
    pa = evidence_windows._Progress(ckpt, id_a, tag="repaint")
    pb = evidence_windows._Progress(ckpt, id_b, tag="repaint")

    path_a = Path(pa.file.path)
    path_b = Path(pb.file.path)
    assert path_a.name == f"chr1.ckpt.repaint.{id_a[:16]}.partial"
    assert path_b.name == f"chr1.ckpt.repaint.{id_b[:16]}.partial"

    pa.save("c0/model", {"v": 1})
    pb.save("c0/model", {"v": 2})
    lock_a = path_a.with_name(path_a.name + ".lock")
    lock_a.write_bytes(b"")
    assert str(path_a) in _INDEXES

    pa.remove()
    assert not path_a.exists()
    assert not lock_a.exists()
    assert str(path_a) not in _INDEXES
    assert path_b.exists()
    assert pb.load("c0/model") == {"v": 2}
    pb.remove()
    assert not path_b.exists()


# ---------------------------------------------------------------------------
# BH08-05: working_set_probe forwarded in gather_expansion, phase, repaint, pedigree
# ---------------------------------------------------------------------------


def test_bh08_05_working_set_probe_forwarded_and_reprices_after_upstream(tmp_path):
    # 1. gather_expansion forwards working_set_probe cleanly.
    sub = Task(TaskKey("t", "u", "c1"), int, (1,))

    def probe_fn() -> int:
        return 42

    exp = framework.gather_expansion((sub,), TaskKey("t", "gather"), int, working_set_probe=probe_fn)
    assert exp.gather.working_set_probe is probe_fn

    # 2. phase.task attaches a picklable working_set_probe that increases once upstream records exist.
    store = CheckpointStore(tmp_path / "ckpt")
    manifest = {"sample_ids": ["s0", "s1", "s2", "s3"], "contigs": ["c1"]}
    ctx = SimpleNamespace(
        root=str(store.root),
        manifest=manifest,
        cores=2,
        resolved=SimpleNamespace(sample_ids=("s0", "s1", "s2", "s3"), parameters=SimpleNamespace(painting=SimpleNamespace(read_classes=1))),
        maps=None,
        scratch=None,
        ties=None,
    )
    phase_t = phase_tasks.task(TaskKey("phase", "contig", "c1"), ctx)
    assert phase_t.working_set_probe is not None
    # Picklable across worker/coordinator boundary.
    probe_rt = pickle.loads(pickle.dumps(phase_t.working_set_probe))
    cold_phase = probe_rt()
    assert phase_t.resources.working_set_bytes == cold_phase
    # Write large upstream records -> probe reprices higher!
    big = np.zeros(8 << 20, dtype=np.uint8)
    store.contig("c1").put("evidence", {"blob": big})
    store.contig("c1").put("painting", {"blob": big})
    store.contig("c1").put("founder_refit", {"blob": big})
    warm_phase = probe_rt()
    assert warm_phase > cold_phase

    # 3. repaint.task attaches working_set_probe that increases once large upstream records exist.
    repaint_t = repaint.task(TaskKey("repaint", "contig", "c1"), ctx)
    assert repaint_t.working_set_probe is not None
    cold_repaint = repaint_t.resources.working_set_bytes
    huge = np.zeros(96 << 20, dtype=np.uint8)
    store.contig("c1").put("assembly/final", {"blob": huge})
    assert repaint_t.working_set_probe() > cold_repaint

    # 4. pedigree probe helper is picklable and increases once prepared contig records exist.
    ped_probe = pickle.loads(
        pickle.dumps(
            pedigree_tasks.partial(
                pedigree_tasks._probe_decision_working_set_bytes, str(store.root), manifest, ("c1",), 2
            )
        )
    )
    cold_ped = ped_probe()
    store.contig("c1").put(pedigree_prepare.KEY, {"blob": big})
    warm_ped = ped_probe()
    assert warm_ped > cold_ped


# ---------------------------------------------------------------------------
# BH08-06: CorrectedLikelihoods non-slice samples + resident/pin_tables forwarding
# ---------------------------------------------------------------------------


def _make_coded(gl: np.ndarray, counts: np.ndarray) -> CodedLikelihoods:
    """Build a valid resident CodedLikelihoods with coded rows (width=1) and optional dense rows."""
    n, sites, _ = gl.shape
    widths = np.ones(n, dtype=np.uint8)
    rows = np.arange(n, dtype=np.int64)
    offsets = np.arange(0, (n + 1) * sites, sites, dtype=np.int64)
    pairs = counts.reshape(n * sites, 2).astype(np.int32)
    values = gl.reshape(n * sites, 3).astype(np.float64)
    codes8 = np.broadcast_to(np.arange(sites, dtype=np.uint8)[None, :], (n, sites)).copy()
    return CodedLikelihoods(
        sites=sites,
        widths=widths,
        rows=rows,
        offsets=offsets,
        pairs=pairs,
        values=values,
        codes8=codes8,
        codes16=np.empty((0, sites), dtype=np.uint16),
        codes32=np.empty((0, sites), dtype=np.uint32),
        dense=np.empty((0, sites, 3), dtype=np.float64),
    )


def test_bh08_06_corrected_likelihoods_array_samples_and_resident_forwarding():
    rng = np.random.default_rng(45106)
    gl = rng.uniform(0.05, 1.0, size=(5, 12, 3))
    gl /= gl.sum(axis=-1, keepdims=True)
    counts = np.ones((5, 12, 2), dtype=np.int32)
    coded = _make_coded(gl, counts)

    class _WindowLikeSource:
        """Minimal CodedWindow-like adapter exposing resident_bytes, resident_columns, pin_tables, table_bytes, sample_tiles."""

        def __init__(self, inner: CodedLikelihoods):
            self._inner = inner
            self.shape = inner.shape
            self.pinned = 0

        def gather(self, samples, columns):
            return self._inner.gather(samples, columns)

        def sample_tiles(self, samples, maximum):
            start, stop, _ = samples.indices(self.shape[0])
            return [slice(i, min(stop, i + max(1, maximum))) for i in range(start, stop, max(1, maximum))]

        def table_bytes(self):
            return 256

        @contextmanager
        def pin_tables(self):
            self.pinned += 1
            yield

        def resident_bytes(self, n_columns, samples=slice(None)):
            return int(n_columns) * 16

        def resident_columns(self, columns, samples=slice(None)):
            s_idx = np.arange(*samples.indices(self.shape[0]), dtype=np.int64) if isinstance(samples, slice) else np.asarray(samples, dtype=np.int64)
            c_idx = np.asarray(columns, dtype=np.int64)
            return _make_coded(self._inner.gather(s_idx, c_idx), counts[np.ix_(s_idx, c_idx)])

    window_src = _WindowLikeSource(coded)
    flagged = np.array([1, 3], dtype=np.int64)
    repl = rng.uniform(0.1, 0.9, size=(2, 12, 3))
    repl /= repl.sum(axis=-1, keepdims=True)

    corrected = painting_contamination.CorrectedLikelihoods(window_src, flagged, repl)
    expected_full = gl.copy()
    expected_full[1] = repl[0]
    expected_full[3] = repl[1]

    # Non-slice sample selections: 1D int array, negative indices, duplicates, bool mask, scalar int.
    cols = np.array([0, 3, 7, 11], dtype=np.int64)
    for sel in (
        np.array([3, 0, 1], dtype=np.int64),
        np.array([-2, -1, 1], dtype=np.int64),
        np.array([1, 1, 2], dtype=np.int64),
        np.array([False, True, False, True, True], dtype=np.bool_),
        3,
    ):
        got = gather_likelihoods(corrected, cols, sel)
        ref = gather_likelihoods(expected_full, cols, sel)
        assert got.shape == ref.shape
        # Float tolerance >= 1e-9 per AGENTS.md §2.6 (coded dictionary round-trip).
        assert np.allclose(got, ref, rtol=1e-9, atol=1e-10)

    # Forwarding resident_bytes, resident_columns, pin_tables, table_bytes, sample_tiles.
    assert hasattr(corrected, "resident_bytes") and hasattr(corrected, "resident_columns")
    assert hasattr(corrected, "pin_tables") and hasattr(corrected, "table_bytes") and hasattr(corrected, "sample_tiles")
    assert corrected.table_bytes() == 256
    with corrected.pin_tables():
        assert window_src.pinned == 1
    assert corrected.sample_tiles(slice(0, 5), 2) == [slice(0, 2), slice(2, 4), slice(4, 5)]
    assert corrected.resident_bytes(4) > window_src.resident_bytes(4)
    sub = corrected.resident_columns(cols, np.array([2, 3, 1], dtype=np.int64))
    assert sub.shape == (3, 4, 3)
    assert np.allclose(sub.materialise(), expected_full[np.ix_([2, 3, 1], cols)], rtol=1e-9, atol=1e-10)

    # Plain ndarray source has no resident_columns / pin_tables / sample_tiles -> hasattr is False.
    dense_corr = painting_contamination.CorrectedLikelihoods(gl, flagged, repl)
    assert not hasattr(dense_corr, "resident_columns")
    assert not hasattr(dense_corr, "pin_tables")
    assert not hasattr(dense_corr, "sample_tiles")

    # Nested MissedLikelihoods(CorrectedLikelihoods(window_src)) unwraps cleanly in compute/evidence_windows.
    rates = np.full(12, 0.05, dtype=np.float64)
    nested = MissedLikelihoods(corrected, rates, 1.0)
    assert painting_compute._unwrap_likelihoods(nested) is window_src
    assert evidence_windows._unwrap_likelihoods(nested) is window_src
    sub_nested = nested.resident_columns(cols)
    unwrapped = painting_compute._unwrap_likelihoods(sub_nested)
    assert isinstance(unwrapped, CodedLikelihoods)
    sub_obs = PairArray(unwrapped, np.empty((0, len(cols)), dtype=np.bool_), "observed")
    assert sub_obs.shape == (5, 4)
    assert np.all(gather_observed(sub_obs, slice(None), slice(None)))


# ---------------------------------------------------------------------------
# BH08-07: _component_sources accounts for pinned_table_bytes in local budget
# ---------------------------------------------------------------------------


def test_bh08_07_component_sources_subtracts_pinned_table_bytes(monkeypatch):
    class _StubLik:
        shape = (4, 10, 3)

        def resident_bytes(self, n_cols):
            return 100

        def resident_columns(self, sites):
            return self

    class _StubObs:
        shape = (4, 10)

        def resident_bytes(self, n_cols):
            return 50

        def resident_columns(self, sites, _src):
            return self

    panel = SimpleNamespace(
        positions=np.arange(10, dtype=np.int64) * 100,
        inference=np.zeros((2, 10), dtype=np.float64),
        kept=np.ones(10, dtype=np.bool_),
        cohort_alt=np.full(10, 0.5, dtype=np.float64),
    )
    monkeypatch.setattr(painting_compute, "build_states", lambda *_a: SimpleNamespace(positions=panel.positions, n_states=3))
    monkeypatch.setattr(painting_compute, "build_bins", lambda *_a: SimpleNamespace(n_bins=2))

    # budget=1000, copy_bytes=150, pinned=300 -> remaining budget must be 1000 - 300 - 150 = 550 (not 850!).
    (_, _, _, cols), remaining = painting_compute._component_sources(
        panel,
        _StubLik(),
        _StubObs(),
        np.arange(10, dtype=np.int64),
        PaintingParameters(),
        None,
        1000,
        on_resident=lambda: 300,
    )
    assert cols is not None
    assert remaining == 550

    # Oversized pin clamps cleanly to 0 rather than going negative.
    _, remaining_clamped = painting_compute._component_sources(
        panel,
        _StubLik(),
        _StubObs(),
        np.arange(10, dtype=np.int64),
        PaintingParameters(),
        None,
        1000,
        on_resident=lambda: 950,
    )
    assert remaining_clamped == 0

    # _CodedWindow-style source whose unpinned resident_bytes includes table_bytes and drops after pin
    # must NOT double-charge table_bytes: 1000 - 100 (pinned) - 4 (post-pin codes) = 896.
    class _PinAwareLik:
        shape = (4, 10, 3)
        pinned = False

        def resident_bytes(self, n_cols):
            return (0 if self.pinned else 100) + 4

        def resident_columns(self, sites):
            return self

    pin_lik = _PinAwareLik()

    def _pin():
        pin_lik.pinned = True
        return 100

    _, remaining_coded = painting_compute._component_sources(
        panel,
        pin_lik,
        SimpleNamespace(shape=(4, 10), resident_bytes=lambda _n: 0, resident_columns=lambda _s, _c: None),
        np.arange(10, dtype=np.int64),
        PaintingParameters(),
        None,
        1000,
        on_resident=_pin,
    )
    assert remaining_coded == 896


# ---------------------------------------------------------------------------
# BH09-01 & BH09-02: init records reuse ledger; reuse_records stripped from config.toml & reset on load
# ---------------------------------------------------------------------------


def _write_indexed_vcf(path: Path, body: str) -> Path:
    raw = path.with_suffix("") if path.suffix == ".gz" else path
    raw.write_text(body)
    bin_dir = Path(sys.executable).parent
    subprocess.run([str(bin_dir / "bgzip"), "-f", str(raw)], check=True)
    gz = raw.with_name(raw.name + ".gz")
    subprocess.run([str(bin_dir / "tabix"), "-p", "vcf", str(gz)], check=True)
    return gz


def test_bh09_01_and_02_init_records_ledger_and_strips_reuse_records(tmp_path):
    vcf = _write_indexed_vcf(
        tmp_path / "tiny.vcf",
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=c1,length=1000>\n"
        "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n"
        "##FORMAT=<ID=AD,Number=R,Type=Integer,Description=\"Allelic depths\">\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0\ts1\ts2\n"
        "c1\t100\t.\tA\tG\t.\tPASS\t.\tGT:AD\t0/0:10,0\t0/1:5,5\t1/1:0,10\n"
        "c1\t200\t.\tC\tT\t.\tPASS\t.\tGT:AD\t0/1:5,5\t1/1:0,10\t0/0:10,0\n",
    )
    run_dir = tmp_path / "run"
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(
        'version = 4\npreset = "generic"\n'
        f'[input]\nvcf = "{vcf}"\ncontigs = ["c1"]\nsource_populations = 2\n'
        f'[run]\noutput = "{run_dir}"\n'
        '[execution]\ncores = 1\nreuse_records = ["none"]\n'
    )
    settings = load_settings(cfg, cwd=tmp_path)
    assert settings.execution.reuse_records == ("none",)

    res = interface_run.execute(settings, command="init", in_process=True)
    assert res.state == "complete" and res.stopped_after == "init"

    # BH09-01: init recorded in checkpoints/code/ledger.json.
    ledger = reuse.state(run_dir / "checkpoints")
    assert "init" in ledger["stages"]

    # BH09-02: RUN/config.toml has reuse_records stripped (not ["none"]).
    recorded_raw = load_settings(run_dir / "config.toml", check_files=False)
    assert recorded_raw.execution.reuse_records == ()

    # BH09-02: Even if an older RUN/config.toml contains reuse_records = ["none"], _load_recorded_settings resets it.
    poisoned = replace(recorded_raw, execution=replace(recorded_raw.execution, reuse_records=("none",)))
    write_settings(poisoned, run_dir / "config.toml")
    reloaded = interface_run._load_recorded_settings(run_dir, cores=1)
    assert reloaded.execution.reuse_records == ()
    # Explicit CLI override still takes precedence.
    overridden = interface_run._load_recorded_settings(
        run_dir, cores=1, options={"execution": {"reuse_records": ["init"]}}
    )
    assert overridden.execution.reuse_records == ("init",)


# ---------------------------------------------------------------------------
# BH09-03, BH09-04, BH09-05: copy_run per-analysis config, moved source, same_code, analysis filtering
# ---------------------------------------------------------------------------


def test_bh09_03_copy_rewrites_analysis_config_and_handles_moved_source(tmp_path):
    old_source = tmp_path / "old_run"
    source = tmp_path / "moved_run"
    destination = tmp_path / "copy_dst"
    target = tmp_path / ".copy_dst.copying"
    known = ("c1", "c2", "c3")
    excluded = ("c3",)
    analysis = AnalysisContigs(known, excluded)

    base_toml = tmp_path / "base.toml"
    base_toml.write_text(
        'version = 4\npreset = "generic"\n'
        '[input]\nvcf = "reads.bcf"\ncontigs = ["c1", "c2", "c3"]\nsource_populations = 2\n'
        f'[run]\noutput = "{old_source}"\nexclude_contigs = ["c3"]\n'
        '[execution]\ncores = 1\n'
    )
    base_settings = load_settings(base_toml, cwd=tmp_path, check_files=False)
    write_settings(base_settings, source / "config.toml")

    ns_dir = source / "analyses" / analysis.namespace
    ns_dir.mkdir(parents=True)
    doc = analysis.document()
    (ns_dir / "analysis_contigs.json").write_text(json.dumps(doc))
    # Per-analysis config.toml (e.g. from rerun_recombination) with stop_after, scratch inside source, reuse_records.
    ns_settings = replace(
        base_settings,
        run=replace(base_settings.run, output=old_source, stop_after="painting"),
        execution=replace(base_settings.execution, scratch=source / "scratch", reuse_records=("all",)),
    )
    write_settings(ns_settings, ns_dir / "config.toml")

    # Simulate moved source: analysis_selection.json still points to old_source/analyses/<ns>.
    stale_out = output_directory(old_source, analysis)
    (source / "analysis_selection.json").write_text(json.dumps(dict(doc, output_directory=str(stale_out))))

    target.mkdir()
    analysed = copy_run._write_settings(source, destination, target, known, ("c1", "c2"))
    assert analysed == ["c1", "c2"]

    # Per-analysis config.toml was copied and sanitized.
    copied_ns_cfg = target / "analyses" / analysis.namespace / "config.toml"
    assert copied_ns_cfg.is_file()
    loaded_ns = load_settings(copied_ns_cfg, check_files=False)
    assert loaded_ns.run.output == destination
    assert loaded_ns.run.checkpoints is None
    assert loaded_ns.run.stop_after == ""
    assert loaded_ns.execution.scratch is None
    assert loaded_ns.execution.reuse_records == ()

    # analysis_selection.json output_directory points inside destination, never ../old_run/...
    sel = json.loads((target / "analysis_selection.json").read_text())
    expected_out = str(output_directory(destination, analysis))
    assert sel["output_directory"] == expected_out
    assert ".." not in sel["output_directory"]


def test_bh09_04_and_05_copy_run_same_code_missing_digest_and_unrelated_analysis_filtered(tmp_path):
    vcf = _write_indexed_vcf(
        tmp_path / "tiny.vcf",
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=c1,length=1000>\n"
        "##contig=<ID=c2,length=1000>\n"
        "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n"
        "##FORMAT=<ID=AD,Number=R,Type=Integer,Description=\"Allelic depths\">\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0\ts1\ts2\n"
        "c1\t100\t.\tA\tG\t.\tPASS\t.\tGT:AD\t0/0:10,0\t0/1:5,5\t1/1:0,10\n"
        "c2\t100\t.\tA\tG\t.\tPASS\t.\tGT:AD\t0/0:10,0\t0/1:5,5\t1/1:0,10\n",
    )
    src_dir = tmp_path / "src_run"
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(
        'version = 4\npreset = "generic"\n'
        f'[input]\nvcf = "{vcf}"\ncontigs = ["c1", "c2"]\nsource_populations = 2\n'
        f'[run]\noutput = "{src_dir}"\n[execution]\ncores = 1\n'
    )
    settings = load_settings(cfg, cwd=tmp_path)
    interface_run.execute(settings, command="init", in_process=True)

    # Declare an excluded-contig analysis excluding c2 (so included = ["c1"]) and put a scoped run record under it.
    store = CheckpointStore(src_dir / "checkpoints")
    excl_c2 = AnalysisContigs(("c1", "c2"), ("c2",))
    store.run.put_once(DEFINITION + excl_c2.namespace, excl_c2.document())
    scoped_key = f"analysis/{excl_c2.namespace}/observation"
    publish(store.run, scoped_key, "obs-id-1", {"schema": 1})

    # BH09-05: copying only --contigs c2 must NOT copy the unrelated exclude_contigs=["c2"] analysis records!
    dst1 = tmp_path / "copy_c2"
    rec1 = copy_run.copy_run(src_dir, dst1, through="init", contigs=["c2"], cores=1)
    assert rec1["same_code"] is True  # BH09-01 + BH09-04: init was recorded and matches source_digest()
    copied_store = CheckpointStore(dst1 / "checkpoints")
    assert not copied_store.run.has(scoped_key)
    assert not copied_store.run.has(DEFINITION + excl_c2.namespace)

    # BH09-04: when source ledger is wiped/empty, copied packages lack remembered digests -> same_code MUST be False.
    ledger_path = src_dir / "checkpoints" / "code" / "ledger.json"
    ledger_doc = json.loads(ledger_path.read_text())
    ledger_doc["stages"] = {}
    ledger_path.write_text(json.dumps(ledger_doc))
    dst2 = tmp_path / "copy_no_ledger"
    rec2 = copy_run.copy_run(src_dir, dst2, through="init", cores=1)
    assert rec2["same_code"] is False


# ---------------------------------------------------------------------------
# BH09-06: ParentEligibility negative-index normalization
# ---------------------------------------------------------------------------


def test_bh09_06_parent_eligibility_normalizes_negative_indices():
    samples = ("s0", "s1", "s2", "s3")
    unrestricted = ParentEligibility.unrestricted(samples)
    parents = np.ones((4, 4), dtype=np.bool_)
    np.fill_diagonal(parents, False)
    restricted = ParentEligibility(samples, np.ones(4, dtype=np.bool_), parents)

    for elig in (unrestricted, restricted):
        # -1 and 3 denote the same parent -> pair_allowed / pair_mask must be False.
        assert elig.pair_allowed(0, -1, 3) is False
        assert elig.pair_allowed(0, 3, -1) is False
        assert elig.pair_allowed(0, -2, 3) is True
        mask = elig.pair_mask(0, np.array([-1, 3, -2, 1]), np.array([3, -1, 3, 2]))
        assert np.array_equal(mask, np.array([False, False, True, True]))
        mask_arr_child = elig.pair_mask(np.array([-4, 0]), np.array([-1, -2]), np.array([3, 3]))
        assert np.array_equal(mask_arr_child, np.array([False, True]))


# ---------------------------------------------------------------------------
# BH09-07: outputs/reports/ties.py standard median for even counts
# ---------------------------------------------------------------------------


def test_bh09_07_ties_ambiguity_score_margin_standard_median():
    even = _Ambiguity()
    even.margins.extend([10.0, 1.0, 4.0, 2.0])
    # Exact arithmetic mean of middle two (2.0 + 4.0) / 2 = 3.0.
    assert even.record()["discovery"]["score_margin"]["median"] == pytest.approx(3.0, rel=1e-9, abs=1e-10)

    odd = _Ambiguity()
    odd.margins.extend([10.0, 1.0, 2.0])
    assert odd.record()["discovery"]["score_margin"]["median"] == pytest.approx(2.0, rel=1e-9, abs=1e-10)

    empty = _Ambiguity()
    assert empty.record()["discovery"]["score_margin"]["median"] is None


# ---------------------------------------------------------------------------
# BH09-08: gather_likelihoods / gather_observed scalar-index rank parity
# ---------------------------------------------------------------------------


def test_bh09_08_gather_likelihoods_and_observed_rank_parity_on_scalar_indices():
    rng = np.random.default_rng(45108)
    gl = rng.uniform(0.1, 0.9, size=(4, 7, 3))
    gl /= gl.sum(axis=-1, keepdims=True)
    counts = np.zeros((4, 7, 2), dtype=np.int32)
    counts[0, 1, 0] = 3
    counts[2, 4, 1] = 2
    obs = (counts[..., 0] != 0) | (counts[..., 1] != 0)
    coded = _make_coded(gl, counts)
    pair_obs = PairArray(coded, np.empty((0, 7), dtype=np.bool_), "observed")

    cases = [
        (slice(None), 0),
        (slice(None), np.int64(2)),
        (slice(None), np.array(1, dtype=np.int64)),
        (3, slice(None)),
        (np.int64(4), slice(None)),
        (np.array(5, dtype=np.int64), slice(None)),
        (2, 1),
        (-1, -2),
    ]
    for cols, samples in cases:
        gl_dense = gather_likelihoods(gl, cols, samples)
        gl_coded = gather_likelihoods(coded, cols, samples)
        assert gl_dense.ndim == 3 and gl_dense.shape == gl_coded.shape
        # Float tolerance >= 1e-9 per AGENTS.md §2.6 (coded dictionary round-trip).
        assert np.allclose(gl_dense, gl_coded, rtol=1e-9, atol=1e-10)

        obs_dense = gather_observed(obs, cols, samples)
        obs_coded = gather_observed(pair_obs, cols, samples)
        assert obs_dense.ndim == 2 and obs_dense.shape == obs_coded.shape
        assert np.array_equal(obs_dense, obs_coded)
