"""v4.56 W3 regression & equivalence tests for stage restart, dynamic widening, inputs, reports, export, and evaluation."""

from __future__ import annotations

import csv
import gzip
import importlib.util
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

from haplotype_reconstruction.evaluation import identity as eval_identity
from haplotype_reconstruction.evaluation import tasks as eval_tasks
from haplotype_reconstruction.outputs.export import founders as export_founders
from haplotype_reconstruction.outputs.export.founders import SiteTable
from haplotype_reconstruction.outputs.reports import painting as report_painting
from haplotype_reconstruction.outputs.reports import tables as report_tables
from haplotype_reconstruction.results import read_sharing as results_read_sharing
from haplotype_reconstruction.simulation.truth import TruthPainting
from haplotype_reconstruction.stages.assembly import team as asm_team
from haplotype_reconstruction.stages.discovery import records as disc_records
from haplotype_reconstruction.stages.inputs import sources as input_sources
from haplotype_reconstruction.stages.inputs import vcf as input_vcf
from haplotype_reconstruction.stages.inputs import vcf_alleles
from haplotype_reconstruction.store import container, progress

pytestmark = pytest.mark.method_unit("eng-08")


def test_f241_progress_two_slot_backup_recovers_after_truncation(tmp_path: Path) -> None:
    """Truncating or corrupting the newest progress file restores the prior valid snapshot instead of restarting."""
    ckpt = tmp_path / "disc.ckpt"
    prog = progress.UnitProgress(ckpt, "discovery/blocks/0", "ident-1", interval=0.0)
    prog.save({"state": {"round": 1, "arr": np.arange(8, dtype=np.int64)}})
    prog.save({"state": {"round": 2, "arr": np.arange(8, 16, dtype=np.int64)}})
    assert Path(prog.state_path).is_file() and Path(prog.backup_path).is_file()
    # Truncate newest snapshot in half.
    raw = Path(prog.state_path).read_bytes()
    Path(prog.state_path).write_bytes(raw[: len(raw) // 2])
    prog2 = progress.UnitProgress(ckpt, "discovery/blocks/0", "ident-1", interval=0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        restored = prog2.take("state")
    assert restored is not None and restored["round"] == 1
    np.testing.assert_array_equal(restored["arr"], np.arange(8, dtype=np.int64))
    assert any("prior snapshot" in str(w.message) for w in caught)
    prog2.clear()
    assert not Path(prog.state_path).exists() and not Path(prog.backup_path).exists()


def test_f213_assembly_team_widens_live_grant_and_keeps_serial_zero_threads(monkeypatch) -> None:
    """Live RefinementTeam dynamically scales up when grant grows from 1 -> 4; non-live team spawns 0 threads."""
    monkeypatch.setattr(asm_team, "_numba_cap", lambda: 4)
    # Non-live 1-core team keeps zero-thread serial path.
    serial = asm_team.RefinementTeam(1)
    assert serial.live is False
    assert serial.map(lambda x: x * 2, [1, 2, 3]) == [2, 4, 6]

    # Live grant starting at 1 and widening to 4 mid-map must achieve concurrency > 1.
    class _GrowingBudget:
        live = True

        def __init__(self) -> None:
            self.n = 1

        def allowance(self, holding: int = 0) -> int:
            return self.n

    budget = _GrowingBudget()
    team = asm_team.RefinementTeam(4, budget=budget)
    assert team.live is True
    active = 0
    peak = 0
    lock = threading.Lock()

    def work(i: int) -> int:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        if i == 0:
            budget.n = 4
        time.sleep(0.03)
        with lock:
            active -= 1
        return i * 3

    out = team.map(work, list(range(8)))
    assert out == [i * 3 for i in range(8)]
    assert peak >= 2


def test_f209_discovery_identities_prefix_hash_and_metadata_reader(tmp_path: Path) -> None:
    """Pre-hashed prefix identities match uncached derivation and read_items(..., metadata_only=True) skips arrays."""
    from haplotype_reconstruction.core.ties import TieSettings
    from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
    from haplotype_reconstruction.store.protocol import NumericalPolicy, publish, read_items

    p = tmp_path / "disc.ckpt"
    cf = container.CheckpointFile(p, kind="contig", name="c1", nthreads=1)
    params = DiscoveryParameters()
    policy = NumericalPolicy.current()
    ties_cfg = TieSettings()
    ids_a = disc_records.identities(
        params,
        contig="c1",
        blocks=12,
        evidence_identity="ev-id",
        observation_identity="obs-id",
        map_identity="map-id",
        numerical_policy=policy,
        ties=ties_cfg,
    )
    ids_b = disc_records.identities(
        params,
        contig="c1",
        blocks=12,
        evidence_identity="ev-id",
        observation_identity="obs-id",
        map_identity="map-id",
        numerical_policy=policy,
        ties=ties_cfg,
    )
    assert ids_a == ids_b and len(ids_a) == 13  # plan + 12 blocks
    b0_key = disc_records.block_key(0)
    publish(
        cf,
        b0_key,
        ids_a[b0_key],
        {"schema": 2, "block": 0, "kind": "result", "payload": np.arange(4096, dtype=np.int64)},
    )
    with cf.batch() as reader:
        meta = read_items(cf, b0_key, ids_a[b0_key], ("schema", "block", "kind"), reader=reader, metadata_only=True)
        missing = read_items(
            cf, disc_records.block_key(1), ids_a[disc_records.block_key(1)], ("schema", "block", "kind"), reader=reader, metadata_only=True
        )
    assert meta is not None and meta.payload == {"schema": 2, "block": 0, "kind": "result"}
    assert missing is None
    container.forget_index(p)


def test_f203_f204_vcf_gt_fallback_and_cached_payload_stamp(tmp_path: Path) -> None:
    """F204 vectorized GT fallback matches vcf_alleles across all genotype encodings; F203 stamp cache invalidates on change."""
    from cyvcf2 import VCF

    vcf_path = tmp_path / "test.vcf"
    vcf_path.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=c1,length=1000>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="GT">\n'
        '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="AD">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0\ts1\ts2\ts3\ts4\ts5\ts6\n"
        "c1\t10\t.\tA\tC\t.\tPASS\t.\tGT:AD\t0/0:.\t0/1:.\t./.:.\t1/1:.\t0/.:.\t./1:.\t0|1:.\n"
    )
    reader = VCF(str(vcf_path), lazy=True)
    try:
        rec = next(reader)
        got = input_vcf._fast_fallback_gt_types(rec)
        ref = vcf_alleles.fallback_gt_types(rec.genotypes)
        np.testing.assert_array_equal(got, ref)
    finally:
        reader.close()

    # F203: verify_cached_payload caches verified stamp and invalidates if VCF changes.
    ckpt_path = tmp_path / "c1.ckpt"
    cf = container.CheckpointFile(ckpt_path, kind="contig", name="c1", nthreads=1)
    src = input_sources.CanonicalOrderSource(input_vcf.VcfSource(vcf_path, ("c1",)))
    from haplotype_reconstruction.store.protocol import _PAYLOAD_SCHEMA

    st = vcf_path.stat()
    cf.put(
        "input/payload-cache",
        {
            "payload_schema": _PAYLOAD_SCHEMA,
            "identity": "id-1",
            "source": {
                "path": str(vcf_path.resolve()),
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "ino": st.st_ino,
                "ctime_ns": st.st_ctime_ns,
            },
        },
    )
    assert src.verify_cached_payload(cf, "c1", "id-1") is True
    assert src.verify_cached_payload(cf, "c1", "id-1") is True  # in-process cache hit
    assert src.verify_cached_payload(cf, "c1", "wrong-id") is False
    # Modify file -> must return False!
    vcf_path.write_text(vcf_path.read_text() + "c1\t20\t.\tG\tT\t.\tPASS\t.\tGT:AD\t0/0:.\t0/0:.\t0/0:.\t0/0:.\t0/0:.\t0/0:.\t0/0:.\n")
    assert src.verify_cached_payload(cf, "c1", "id-1") is False
    container.forget_index(ckpt_path)


def test_f248_shared_sign_finalization_matches_individual() -> None:
    """F248 _finalize_many_sharing_scans matches independent _finalize_sharing_scan bit-for-bit."""
    rng = np.random.default_rng(45610)
    n, j = 40, 12
    sids = tuple(f"s{i}" for i in range(n))
    grid = np.linspace(500.0, 6000.0, j)
    memberships = [tuple(range(n)), tuple(range(0, 20)), tuple(range(20, 40))]
    entries = []
    expected = []
    for m in memberships:
        acc = results_read_sharing._LibraryAccumulator(len(m), 1)
        acc.grid = grid
        acc.score = rng.normal(0.0, 1.0, j)
        acc.contributions = rng.normal(0.0, 0.2, (len(m), j))
        acc.active = np.ones(len(m), dtype=bool)
        acc.used_mask = [True]
        acc.used_count = 1
        entries.append((m, ["c1"], acc, {"c1": None}))
        expected.append(
            results_read_sharing._finalize_sharing_scan(
                tuple(sids[i] for i in m),
                421,
                used_contigs=["c1"],
                grid=acc.grid,
                score=acc.score,
                contributions=acc.contributions,
                active=acc.active,
                leave_one_out={"c1": None},
            )
        )
    got = results_read_sharing._finalize_many_sharing_scans(sids, 421, entries)
    for g, e in zip(got, expected, strict=True):
        assert g["approximate_conditional_p"] == e["approximate_conditional_p"]
        assert g["winning_length_bp"] == e["winning_length_bp"]
        assert g["active_samples"] == e["active_samples"]


def test_f250_f251_f254_f255_f256_f262_reports_export_eval(tmp_path: Path) -> None:
    """Verify F250 founder VCF/BCF, F251 vcf_digest, F254 CSV concat, F255 search tables, F256 identity, F262 painting slice."""
    rng = np.random.default_rng(45611)

    # F250: disjoint + overlapping founder VCF & BCF export.
    pos = np.arange(1, 41, dtype=np.int64) * 10
    sites = SiteTable(
        contig="c1",
        positions=pos,
        ref=np.full(40, "A", dtype="<U1"),
        alt=np.full(40, "C", dtype="<U1"),
        contig_length=500,
        removed_bits=np.zeros(40, dtype=np.uint8),
        kept=np.ones(40, dtype=np.bool_),
        common=np.zeros(40, dtype=np.int8),
        full_length=False,
    )
    c_a = rng.integers(-1, 2, size=(3, 20), dtype=np.int8)
    c_b = rng.integers(-1, 2, size=(2, 20), dtype=np.int8)
    vcf_out = tmp_path / "f.vcf.gz"
    bcf_out = tmp_path / "f.bcf"
    export_founders.write_founder_vcf(vcf_out, sites, [(pos[:20], c_a), (pos[20:], c_b)], "final", synthetic=True, file_format="vcf")
    export_founders.write_founder_vcf(bcf_out, sites, [(pos[:20], c_a), (pos[20:], c_b)], "final", synthetic=True, file_format="bcf")
    with gzip.open(vcf_out, "rt") as fh:
        data_lines = [ln.rstrip("\n").split("\t") for ln in fh if not ln.startswith("#")]
    assert len(data_lines) == 40
    # First 20 rows have cols 0..2 from c_a and cols 3..4 as '.'
    assert data_lines[0][12:14] == [".", "."]
    assert data_lines[25][9:12] == [".", ".", "."]

    # F251: vcf_digest matches canonical file after column permutation.
    repo_root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location("figure_data_w3", repo_root / "paper/tools/figure_data.py")
    assert spec is not None and spec.loader is not None
    fd_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fd_mod)
    v_a = tmp_path / "a.vcf.gz"
    v_b = tmp_path / "b.vcf.gz"
    hdr_a = b"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0\ts1\ts2\n"
    hdr_b = b"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts2\ts0\ts1\n"
    with gzip.open(v_a, "wb") as fh:
        fh.write(b"##fileformat=VCFv4.2\n" + hdr_a + b"c1\t10\t.\tA\tC\t.\tPASS\t.\tGT\t0\t1\t.\n")
    with gzip.open(v_b, "wb") as fh:
        fh.write(b"##fileformat=VCFv4.2\n" + hdr_b + b"c1\t10\t.\tA\tC\t.\tPASS\t.\tGT\t.\t0\t1\n")
    assert fd_mod.vcf_digest(v_a, hdr_a) == fd_mod.vcf_digest(v_b, hdr_a)

    # F254: write_contig_tables merges identical, prefix, reordered, and quoted parts identically to DictReader.
    p0 = tmp_path / "p0" / "t.csv"; p0.parent.mkdir()
    p1 = tmp_path / "p1" / "t.csv"; p1.parent.mkdir()
    p2 = tmp_path / "p2" / "t.csv"; p2.parent.mkdir()
    p3 = tmp_path / "p3" / "t.csv"; p3.parent.mkdir()
    p0.write_text("contig,a,b\nc0,1,2\n")
    p1.write_text("contig,a,b,c\nc1,3,4,5\n")
    p2.write_text("contig,b,a,c\nc2,7,6,8\n")
    p3.write_text('contig,c,a\nc3,"hello,world",9\n')
    out_dir = tmp_path / "merged"
    report_tables.write_contig_tables(out_dir, "fam", [("c0", {"t": p0}), ("c1", {"t": p1}), ("c2", {"t": p2}), ("c3", {"t": p3})])
    with (out_dir / "fam" / "t.csv").open(newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows == [
        ["contig", "a", "b", "c"],
        ["c0", "1", "2", ""],
        ["c1", "3", "4", "5"],
        ["c2", "6", "7", "8"],
        ["c3", "9", "", "hello,world"],
    ]

    # F255: assembly_search_tables exact output with repeated panels and scalars.
    panel = [[0, 1], [1, 0]]
    parents, alts, items = report_painting.assembly_search_tables(
        [
            {
                "Level": 2,
                "FirstVariant1Based": 10,
                "LastVariant1Based": 50,
                "shadow_alternatives": [{"x": 1}],
                "panels": [panel, panel],
                "values": [0, True, None],
            }
        ]
    )
    assert parents[0]["shadow_alternatives"] == 1
    assert parents[0]["panels"] == {"items": 2}
    assert alts == [{"assembly_search_row": 0, "Level": 2, "FirstVariant1Based": 10, "LastVariant1Based": 50, "alternative": 0, "value": {"x": 1}}]
    assert [it["value"] for it in items] == ["[[0, 1], [1, 0]]", "[[0, 1], [1, 0]]", "0", "true", "null"]

    # F256: fragmented small components & non-binary calls match contiguous reference.
    L = 3000
    pos_id = np.arange(1, L + 1, dtype=np.int64) * 10
    haps = rng.integers(0, 2, size=(6, L), dtype=np.int8)
    cnts = np.full((6, L), 2, dtype=np.int32)
    prep = eval_identity.prepare_identity_truth({"positions": pos_id, "haplotypes": haps}, cnts)
    s_big, set_big = eval_identity.evaluate_identity_stage([(pos_id, haps.copy())], prep)
    s_frag, set_frag = eval_identity.evaluate_identity_stage(
        [(pos_id[i * 300 : (i + 1) * 300], haps[:, i * 300 : (i + 1) * 300].copy()) for i in range(10)], prep
    )
    assert s_big["labelled_cells"] == s_frag["labelled_cells"]
    assert set_big["labelled_cells"] == set_frag["labelled_cells"]

    # F262: contiguous and non-contiguous _slice_truth_painting exactness.
    tp = TruthPainting(
        offsets=np.array([0, 2, 3, 6], dtype=np.int64),
        start=np.array([0, 5, 0, 0, 3, 7], dtype=np.int64),
        end=np.array([5, 10, 10, 3, 7, 10], dtype=np.int64),
        hap1=np.array([0, 1, 2, 0, 1, 2], dtype=np.int32),
        hap2=np.array([1, 0, 3, 3, 2, 1], dtype=np.int32),
    )
    sub_c = eval_tasks._slice_truth_painting(tp, np.array([1, 2], dtype=np.int64))
    np.testing.assert_array_equal(sub_c.offsets, np.array([0, 1, 4], dtype=np.int64))
    np.testing.assert_array_equal(sub_c.start, np.array([0, 0, 3, 7], dtype=np.int64))
    sub_nc = eval_tasks._slice_truth_painting(tp, np.array([2, 0], dtype=np.int64))
    np.testing.assert_array_equal(sub_nc.offsets, np.array([0, 3, 5], dtype=np.int64))
    np.testing.assert_array_equal(sub_nc.start, np.array([0, 3, 7, 0, 5], dtype=np.int64))


def test_w3_high8_csv_concat_single_column_blank_lines_and_extra_columns(tmp_path: Path) -> None:
    """HIGH-8: 1-column CSV does not split chars or raise TypeError; blank lines skipped; extra cols not misrouted."""
    # 1. Single-column CSV with quoted header forces _concat_csv_columns fallback with len(col_indices) == 1
    #    (previously split "hello" -> h,e,l,l,o via scalar itemgetter) and skips blank lines.
    q0 = tmp_path / "q0" / "one.csv"; q0.parent.mkdir()
    q1 = tmp_path / "q1" / "one.csv"; q1.parent.mkdir()
    q2 = tmp_path / "q2" / "one.csv"; q2.parent.mkdir()
    q0.write_text('"col"\nhello\n')
    q1.write_text('col\n"a,b"\n')
    q2.write_text('"col"\n\nworld\n')
    out1 = tmp_path / "out1"
    report_tables.write_contig_tables(out1, "fam", [("c0", {"one": q0}), ("c1", {"one": q1}), ("c2", {"one": q2})])
    with (out1 / "fam" / "one.csv").open(newline="") as fh:
        assert list(csv.reader(fh)) == [["col"], ["hello"], ["a,b"], ["world"]]

    # 2. Direct _row_getter and 0-column empty-header merge must never raise TypeError.
    assert report_tables._row_getter(())(["x"]) == ()
    assert report_tables._row_getter((0,))(["hello", ""]) == ("hello",)
    e0 = tmp_path / "e0" / "e.csv"; e0.parent.mkdir()
    e1 = tmp_path / "e1" / "e.csv"; e1.parent.mkdir()
    e0.write_text("")
    e1.write_text("")
    out_empty = tmp_path / "out_empty"
    report_tables.write_contig_tables(out_empty, "fam", [("c0", {"e": e0}), ("c1", {"e": e1})])
    assert (out_empty / "fam" / "e.csv").is_file()

    # 3. Extra column in a ragged row (rlen > n_src) must NOT leak into missing union columns; blank lines skipped.
    r0 = tmp_path / "r0" / "r.csv"; r0.parent.mkdir()
    r1 = tmp_path / "r1" / "r.csv"; r1.parent.mkdir()
    r2 = tmp_path / "r2" / "r.csv"; r2.parent.mkdir()
    r0.write_text("a,b\n1,2,EXTRA\n\n")
    r1.write_text("a,b,c\n3,4,5\n")
    r2.write_text("b,a\n7,6\n\n9,8\n")
    out3 = tmp_path / "out3"
    report_tables.write_contig_tables(out3, "fam", [("c0", {"r": r0}), ("c1", {"r": r1}), ("c2", {"r": r2})])
    with (out3 / "fam" / "r.csv").open(newline="") as fh:
        assert list(csv.reader(fh)) == [
            ["a", "b", "c"],
            ["1", "2", ""],
            ["3", "4", "5"],
            ["6", "7", ""],
            ["8", "9", ""],
        ]


def test_f208_discovery_batch_flushes_completed_blocks_on_interrupt(tmp_path: Path, monkeypatch) -> None:
    """F208 + M-P05: fast chunks batch into one publish_many, while interrupts flush already-completed blocks."""
    from types import SimpleNamespace
    from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
    from haplotype_reconstruction.stages.discovery import tasks as disc_tasks

    p = tmp_path / "f208.ckpt"
    cf = container.CheckpointFile(p, kind="contig", name="c1", nthreads=1)
    evidences = [SimpleNamespace(block=i) for i in range(4)]
    identities = [f"id-{i}" for i in range(4)]
    calls: list[int] = []

    def _fake_discover(evidence, key, identity, *args, **kwargs):
        calls.append(evidence.block)
        if evidence.block == 2 and len(calls) == 3:
            raise KeyboardInterrupt("simulated interrupt at block 2")
        return None, ((disc_records.diagnostic_key(evidence.block), identity, {"schema": 1}), (key, identity, {"schema": 2, "block": evidence.block, "kind": "uninformative"}))

    monkeypatch.setattr(disc_tasks, "_discover_block_entries", _fake_discover)
    with pytest.raises(KeyboardInterrupt, match="simulated interrupt"):
        disc_tasks.execute_block_batch(
            cf,
            identities,
            evidences,  # type: ignore[arg-type]
            DiscoveryParameters(),
            outlier_rate=0.0,
            bin_resets=[0.01] * 4,
            intervals=[np.zeros(1)] * 4,
            return_results=False,
        )
    # Blocks 0 and 1 must already be durably published before unwind; block 2 & 3 not yet.
    assert cf.has(disc_records.block_key(0)) and cf.has(disc_records.block_key(1))
    assert not cf.has(disc_records.block_key(2)) and not cf.has(disc_records.block_key(3))
    # Resume only computes blocks 2 and 3 (0 and 1 resumed without recomputing).
    calls.clear()
    disc_tasks.execute_block_batch(
        cf,
        identities,
        evidences,  # type: ignore[arg-type]
        DiscoveryParameters(),
        outlier_rate=0.0,
        bin_resets=[0.01] * 4,
        intervals=[np.zeros(1)] * 4,
        return_results=False,
    )
    assert calls == [2, 3]
    container.forget_index(p)
