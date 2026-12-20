"""Regression tests for v4.47.0 Stages A (I47-10a): ACT-20, 40-46, 60-61, T2-08..11, T2-14."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap, GeneticMapSet
from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods
from haplotype_reconstruction.contracts.payload import to_payload
from haplotype_reconstruction.core.errors import InputError, SettingsError
from haplotype_reconstruction.engine.graph import Task, TaskKey, dependency_order
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.evidence.parameters import EvidenceParameters
from haplotype_reconstruction.science.observation.parameters import ObservationParameters
from haplotype_reconstruction.science.painting.parameters import PaintingParameters, ReadStateParameters
from haplotype_reconstruction.science.refit.parameters import RefitParameters
from haplotype_reconstruction.science.shared.observation import missed_view
from haplotype_reconstruction.stages import graph as stage_graph
from haplotype_reconstruction.stages import record_support as rs
from haplotype_reconstruction.stages.catalog import STAGES
from haplotype_reconstruction.stages.evidence import records as evidence_records
from haplotype_reconstruction.stages.observation import records as obs_records
from haplotype_reconstruction.stages.observation import tasks as obs_tasks
from haplotype_reconstruction.stages.painting import calibration_records as cal_records
from haplotype_reconstruction.stages.painting import calibration_tasks as cal_tasks
from haplotype_reconstruction.stages.painting import contamination as contam_stage
from haplotype_reconstruction.stages.painting import contamination_records as contam_records
from haplotype_reconstruction.stages.painting import read_state
from haplotype_reconstruction.stages.painting import records as painting_records
from haplotype_reconstruction.stages.painting import repaint_records
from haplotype_reconstruction.stages.painting import tasks as painting_tasks
from haplotype_reconstruction.stages.refit import records as refit_records
from haplotype_reconstruction.stages.refit import tasks as refit_tasks
from haplotype_reconstruction.stages.relatedness import working_map
from haplotype_reconstruction.store import identity as store_identity
from haplotype_reconstruction.store.container import CheckpointFile, forget_index
from haplotype_reconstruction.store.namespace import StoreLocation
from haplotype_reconstruction.store.protocol import NumericalPolicy, bind_payload_identity, publish, resume
from haplotype_reconstruction.store.store import CheckpointStore


# Tolerance well above float64 ULP/FMA/reduction-order drift and well below scientific decision scales.
RTOL = 1e-9
ATOL = 1e-10


class _FrozenManifest(dict):
    """Minimal frozen manifest stub matching store.store._FrozenDict attribute conventions."""

    _is_frozen_manifest = True


def _base_manifest(
    contigs: tuple[str, ...] = ("c1", "c2"),
    *,
    excluded: tuple[str, ...] = (),
    rate_estimate: str = "veto",
    frozen: bool = False,
) -> dict:
    tuple(c for c in contigs if c not in excluded)
    data = {
        "contigs": contigs,
        "analysis": {"excluded_contigs": list(excluded)},
        "sample_ids": ("s0", "s1", "s2"),
        "map_identities": {c: f"map-{c}" for c in contigs},
        "map_documents": {
            c: {"format": "piecewise_linear_cm_v1", "contig": c, "default_rate_cm_per_mb": 5.0, "knots": 0, "map_sha256": None}
            for c in contigs
        },
        "numerical_policy": to_payload(NumericalPolicy.current()),
        "ties": {"reverse": False, "keep": ()},
        "parameters": {
            "evidence": to_payload(EvidenceParameters()),
            "discovery": to_payload(DiscoveryParameters()),
            "painting": to_payload(PaintingParameters()),
            "founder_refit": to_payload(RefitParameters()),
            "relatedness": {"rate_estimate": rate_estimate},
        },
    }
    return _FrozenManifest(data) if frozen else data


def _bind_contigs(store: CheckpointStore, contigs: tuple[str, ...], tag: str = "v1") -> None:
    store.run.put("meta", {"tag": tag})
    for c in contigs:
        bind_payload_identity(store.contig(c), f"payload-{c}-{tag}")


# ---------------------------------------------------------------------------
# ACT-43 / T2-14: record_support.py
# ---------------------------------------------------------------------------


def test_act43_store_binding_digest_and_key_tokens(tmp_path: Path):
    store = CheckpointStore(tmp_path / "run")
    contigs = tuple(f"chr{i}" for i in range(60))
    _bind_contigs(store, contigs[:4])
    b_full = rs.store_binding(store, "chr0", contigs=contigs)
    assert isinstance(b_full[5], bytes) and len(b_full[5]) == 32
    assert rs.store_binding(store, "chr0", contigs=())[5] == b""

    # immutable=True ignores append-only size/mtime churn while still changing on inode replacement.
    b_imm_1 = rs.store_binding(store, "chr0", immutable=True)
    store.contig("chr0").put("unrelated", {"x": "a" * 2048})
    b_imm_2 = rs.store_binding(store, "chr0", immutable=True)
    assert b_imm_1 == b_imm_2
    # Create replacement container before replacing so ext4 cannot reuse the unlinked inode immediately.
    alt = CheckpointFile(str(tmp_path / "chr0_replacement.ckpt"), kind="contig", name="chr0")
    alt.put("input/payload", {"x": 1})
    os.replace(alt.path, store.contig("chr0").path)
    forget_index(store.contig("chr0").path)
    b_imm_3 = rs.store_binding(store, "chr0", immutable=True)
    assert b_imm_3 != b_imm_2

    # run_keys / contig_keys ignore unrelated appends and invalidate on target key rewrite (same inode).
    bind_payload_identity(store.contig("chr4"), "p4-a")
    ino = rs.path_inode(store.contig("chr4").path)
    k1 = rs.store_binding(
        store,
        "chr4",
        contigs=("chr4",),
        run_keys=("observation",),
        contig_keys=("input/payload", "evidence"),
    )
    store.run.put("downstream/foo", {"blob": "y" * 1024})
    store.contig("chr4").put("downstream/bar", {"blob": "z" * 1024})
    k2 = rs.store_binding(
        store,
        "chr4",
        contigs=("chr4",),
        run_keys=("observation",),
        contig_keys=("input/payload", "evidence"),
    )
    assert k1 == k2
    store.contig("chr4").put("evidence", {"v": 2})
    assert rs.path_inode(store.contig("chr4").path) == ino
    k3 = rs.store_binding(
        store,
        "chr4",
        contigs=("chr4",),
        run_keys=("observation",),
        contig_keys=("input/payload", "evidence"),
    )
    assert k3 != k2
    store.run.put("observation", {"v": 9})
    k4 = rs.store_binding(
        store,
        "chr4",
        contigs=("chr4",),
        run_keys=("observation",),
        contig_keys=("input/payload", "evidence"),
    )
    assert k4 != k3

    # include_run=False works even when store.run is absent.
    runless = SimpleNamespace(root=store.root, contig=store.contig)
    b_runless = rs.store_binding(runless, "chr1", include_run=False, contig_keys=("input/payload",))
    assert b_runless[2] is None and b_runless[3] is None


def test_act43_derivation_cache_locks_do_not_leak(tmp_path: Path):
    store = CheckpointStore(tmp_path / "run")
    store.run.put("meta", {"v": 1})
    manifest = _base_manifest(("c1",), frozen=True)
    cache: rs.DerivationCache[int] = rs.DerivationCache(require_fixed=False, maxsize=2)

    # None return, exception, and LRU eviction all leave _locks empty.
    assert cache.get_or_compute(store, manifest, ("none",), lambda: None) is None
    assert len(cache._locks) == 0

    with pytest.raises(RuntimeError, match="boom"):
        cache.get_or_compute(store, manifest, ("err",), lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert len(cache._locks) == 0

    for i in range(10):
        assert cache.get_or_compute(store, manifest, ("k", i), lambda i=i: i) == i
    assert len(cache._values) == 2
    assert len(cache._locks) == 0

    # Concurrent waiters + clear() + held-lock eviction leave _locks empty.
    entered = threading.Event()
    release = threading.Event()

    def slow() -> int:
        entered.set()
        release.wait(timeout=5.0)
        return 42

    t = threading.Thread(target=lambda: cache.get_or_compute(store, manifest, ("slow",), slow))
    t.start()
    assert entered.wait(timeout=5.0)
    cache.clear()
    # Another thread creates a fresh entry for the same scope while t still holds the old lock.
    assert cache.get_or_compute(store, manifest, ("slow",), lambda: 99) == 99
    release.set()
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert len(cache._locks) == 0


def test_t2_14_has_contig_and_validated_contig_use_set():
    class _CountingSeq(tuple):
        calls = 0

        def __contains__(self, item: object) -> bool:
            type(self).calls += 1
            return super().__contains__(item)

    class _Manifest(dict):
        _is_frozen_manifest = True

    seq = _CountingSeq(("c1", "c2", "c3"))
    mf = _Manifest(contigs=seq)
    for _ in range(20):
        assert rs.has_contig(mf, "c2")
        assert rs.validated_contig(mf, "c3", "refit") == "c3"
        assert not rs.has_contig(mf, "missing")
    assert _CountingSeq.calls == 0
    with pytest.raises(InputError, match="refit reader requires a bound contig"):
        rs.validated_contig(mf, "missing", "refit")


# ---------------------------------------------------------------------------
# ACT-44: evidence/records.py
# ---------------------------------------------------------------------------


def test_act44_evidence_expected_cache_and_invalidation(tmp_path: Path, monkeypatch):
    store = CheckpointStore(tmp_path / "run")
    _bind_contigs(store, ("c1", "c2"))
    mf = _base_manifest(("c1", "c2"), frozen=True)
    calls = 0
    orig_bpi = evidence_records.bound_payload_identity

    def spy_bpi(file):
        nonlocal calls
        calls += 1
        return orig_bpi(file)

    monkeypatch.setattr(evidence_records, "bound_payload_identity", spy_bpi)
    evidence_records._EXPECTED.clear()
    try:
        r1 = evidence_records.expected(store, mf, product="evidence", contig="c1")
        r2 = evidence_records.expected(store, mf, product="summary", contig="c1", counts=True)
        r3 = evidence_records.expected(store, mf, product="diagnostics", contig="c1")
        assert r1 is not None and r2 is not None and r3 is not None
        assert r1.identity == r2.identity == r3.identity
        assert calls == 1

        # Unrelated append does not invalidate evidence expected cache.
        store.contig("c1").put("painting", {"v": 1})
        r4 = evidence_records.expected(store, mf, product="evidence", contig="c1")
        assert r4 is not None and r4.identity == r1.identity
        assert calls == 1

        # Rewriting input/payload invalidates even on same root/inode.
        os.unlink(store.contig("c1").path)
        forget_index(store.contig("c1").path)
        bind_payload_identity(store.contig("c1"), "payload-c1-v2")
        r5 = evidence_records.expected(store, mf, product="evidence", contig="c1")
        assert r5 is not None and r5.identity != r1.identity
        assert calls == 2

        # Namespace separation via StoreLocation.
        ns_store = CheckpointStore(StoreLocation(store.root, "sub", keys=("input/payload",), manifest_fields={}))
        bind_payload_identity(ns_store.contig("c1"), "payload-c1-ns")
        r_ns = evidence_records.expected(ns_store, mf, product="evidence", contig="c1")
        assert r_ns is not None and r_ns.identity != r5.identity
        assert calls == 3

        # Unbound contig raises exact InputError message.
        with pytest.raises(InputError, match="contig is absent from the bound run manifest"):
            evidence_records.expected(store, mf, product="evidence", contig="nope")
    finally:
        evidence_records._EXPECTED.clear()


# ---------------------------------------------------------------------------
# ACT-20: LikelihoodWindows.pin_tables & compute.paint_chromosome
# ---------------------------------------------------------------------------


def _write_coded_evidence(file: CheckpointFile, ev_id: str) -> CodedLikelihoods:
    rng = np.random.default_rng(44720)
    _n, sites = 3, 24
    # 2 coded8 samples + 1 dense sample
    pairs = rng.integers(0, 10, size=(12, 2), dtype=np.int32)
    values = rng.random((12, 3), dtype=np.float64)
    values /= values.sum(axis=1, keepdims=True)
    offsets = np.array([0, 6, 12, 12], dtype=np.int64)
    widths = np.array([1, 1, 0], dtype=np.uint8)
    rows = np.array([0, 1, 0], dtype=np.int64)
    codes8 = rng.integers(0, 6, size=(2, sites), dtype=np.uint8)
    codes16 = np.zeros((0, sites), dtype=np.uint16)
    codes32 = np.zeros((0, sites), dtype=np.uint32)
    dense = rng.random((1, sites, 3), dtype=np.float64)
    dense /= dense.sum(axis=2, keepdims=True)
    coded = CodedLikelihoods(sites, widths, rows, offsets, pairs, values, codes8, codes16, codes32, dense)
    payload = {
        "schema": evidence_records.SCHEMA,
        "gl_encoding": "paired",
        "contig": "c1",
        "payload_identity": "p1",
        "sample_ids": ["s0", "s1", "s2"],
        "positions": np.arange(1, sites + 1, dtype=np.int64) * 100,
        "counts_dense": np.zeros((1, sites, 2), dtype=np.int32),
        "observed_dense": np.ones((1, sites), dtype=np.bool_),
        **{f"gl_{f}": getattr(coded, f) for f in evidence_records.GL_FIELDS},
    }
    publish(file, evidence_records.EVIDENCE, ev_id, payload)
    return coded


def test_act20_likelihood_windows_pin_tables_and_missed_view(tmp_path: Path, monkeypatch):
    store = CheckpointStore(tmp_path / "run")
    ev_file = store.contig("c1")
    coded = _write_coded_evidence(ev_file, "ev-act20")

    with evidence_records.open_arrays(ev_file, ("likelihoods",), expected_identity="ev-act20") as arrays:
        win = arrays["likelihoods"]
        assert isinstance(win, evidence_records.LikelihoodWindows)
        full_tbytes = win.table_bytes()
        assert full_tbytes == 32 * 12
        unpinned_bytes = win.resident_bytes(8)

        reads = {"pairs": 0, "values": 0}
        orig_pairs = win.pairs.read_span
        orig_values = win.values.read_span

        def spy_pairs(lo, hi):
            reads["pairs"] += 1
            return orig_pairs(lo, hi)

        def spy_values(lo, hi):
            reads["values"] += 1
            return orig_values(lo, hi)

        monkeypatch.setattr(win.pairs, "read_span", spy_pairs)
        monkeypatch.setattr(win.values, "read_span", spy_values)

        cols_a = np.arange(0, 8, dtype=np.int64)
        cols_b = np.arange(8, 16, dtype=np.int64)
        cols_c = np.arange(16, 24, dtype=np.int64)
        wrapped = missed_view(win, np.full(24, 0.05, dtype=np.float64), 0.1)

        with win.pin_tables() as (p_tbl, v_tbl):
            assert not p_tbl.flags.writeable and not v_tbl.flags.writeable
            assert win.resident_bytes(8) == unpinned_bytes - full_tbytes
            assert wrapped.resident_bytes(8) == unpinned_bytes - full_tbytes
            ra = win.resident_columns(cols_a)
            rb = win.resident_columns(cols_b)
            rc = wrapped.resident_columns(cols_c)
            # Only the single pin_tables read happened across all 3 components (including MissedLikelihoods).
            assert reads == {"pairs": 1, "values": 1}
            assert_allclose(ra.values, coded.values, rtol=RTOL, atol=ATOL)
            assert_allclose(rb.values, coded.values, rtol=RTOL, atol=ATOL)
            assert_array_equal(ra.pairs, coded.pairs)
            assert_allclose(rc.source.values, coded.values, rtol=RTOL, atol=ATOL)
            # Sub-slice sample range reuses pinned view without extra read.
            r_sub = win.resident_columns(cols_a, slice(1, 2))
            assert reads == {"pairs": 1, "values": 1}
            assert_allclose(r_sub.values, coded.values[6:12], rtol=RTOL, atol=ATOL)

        # Restored on exit (and on exception).
        assert win._cached_tables is None
        assert win.resident_bytes(8) == unpinned_bytes
        with pytest.raises(ValueError, match="must be supplied together"):
            win.resident_columns(cols_a, pairs=coded.pairs)
        with pytest.raises(ValueError, match="length 12"):
            win.resident_columns(cols_a, pairs=coded.pairs[:2], values=coded.values[:2])

        # Explicit preloaded pairs/values also avoid disk read.
        r_exp = win.resident_columns(cols_a, pairs=coded.pairs, values=coded.values)
        assert reads == {"pairs": 1, "values": 1}
        assert_allclose(r_exp.values, coded.values, rtol=RTOL, atol=ATOL)

        # Exception inside pin_tables restores _cached_tables.
        with pytest.raises(RuntimeError, match="abort"):
            with win.pin_tables():
                assert win._cached_tables is not None
                raise RuntimeError("abort")
        assert win._cached_tables is None


def test_act20_paint_chromosome_pins_tables_lazily(monkeypatch):
    """paint_chromosome pins tables once across multiple components when resident, and skips when budget is tiny."""
    from contextlib import contextmanager
    from haplotype_reconstruction.stages.painting import compute as painting_compute

    events: list[str] = []

    class _FakeLikelihoods:
        shape = (3, 12, 3)

        def __init__(self) -> None:
            self.pinned = False

        def table_bytes(self) -> int:
            return 100

        def resident_bytes(self, n_cols: int, samples: slice = slice(None)) -> int:
            return (0 if self.pinned else 100) + n_cols

        def resident_columns(self, cols, samples: slice = slice(None)):
            events.append(f"res:{len(cols)}:{self.pinned}")
            return SimpleNamespace(source="coded", shape=(3, len(cols), 3))

        @contextmanager
        def pin_tables(self, samples: slice = slice(None)):
            events.append("pin_enter")
            self.pinned = True
            try:
                yield (None, None)
            finally:
                self.pinned = False
                events.append("pin_exit")

    class _FakeObserved:
        shape = (3, 12)

        def resident_bytes(self, n_cols: int, samples: slice = slice(None)) -> int:
            return 0

        def resident_columns(self, cols, source, samples: slice = slice(None)):
            return "obs_copy"

    def _fake_panel(start: int):
        idx = np.arange(start, start + 4, dtype=np.int64)
        return SimpleNamespace(
            positions=idx * 100,
            inference=np.zeros((2, 4), dtype=np.float64),
            kept=np.ones(4, dtype=np.bool_),
            cohort_alt=np.full(4, 0.5, dtype=np.float64),
            site_indices=lambda idx=idx: idx,
        )

    budgets: list[int] = []
    monkeypatch.setattr(painting_compute, "with_cohort", lambda panels, loo: panels)
    monkeypatch.setattr(painting_compute, "coded_source", lambda x: getattr(x, "source", x))
    monkeypatch.setattr(painting_compute, "build_states", lambda *a, **k: SimpleNamespace(positions=np.arange(4), n_states=2))
    monkeypatch.setattr(painting_compute, "build_bins", lambda *a, **k: SimpleNamespace(n_bins=1))
    monkeypatch.setattr(painting_compute, "decoding_grid", lambda *a, **k: (SimpleNamespace(site_indices=np.arange(4), n_states=2), SimpleNamespace(n_bins=0)))
    monkeypatch.setattr(painting_compute, "component_model", lambda *a, **k: None)
    monkeypatch.setattr(painting_compute, "decoding_model", lambda *a, **k: None)
    monkeypatch.setattr(painting_compute, "relabel_component", lambda *a, **k: (a[0], SimpleNamespace(accepted=False)))

    def _fake_decode(*a, emission_cache_bytes, **k):
        budgets.append(emission_cache_bytes)
        return SimpleNamespace(packed_emissions=None)

    monkeypatch.setattr(painting_compute, "decode_component", _fake_decode)
    monkeypatch.setattr(painting_compute, "release_component", lambda *a, **k: "released")

    lh = _FakeLikelihoods()
    ev = SimpleNamespace(
        contig="c1",
        sample_ids=("s0", "s1", "s2"),
        likelihoods=lh,
        observed=_FakeObserved(),
        loo_frequencies=np.full((3, 12, 2), 0.5, dtype=np.float32),
    )
    gmap = ChromosomeGeneticMap("c1")
    cfg = PaintingParameters()
    panels = (_fake_panel(0), _fake_panel(4), _fake_panel(8))

    out = painting_compute.paint_chromosome(
        panels, ev, cfg, gmap, reverse=False, emission_cache_bytes=1000,
        robustness_epsilon=0.01, site_correlation=0.1, copy_mass=0.01,
    )
    assert len(out.components) == 3
    assert events == ["pin_enter", "res:4:True", "res:4:True", "res:4:True", "pin_exit"]
    assert not lh.pinned
    # Budget deducts table_bytes (100) + component codes (4) on every component without double-charging tables.
    assert budgets == [896, 896, 896]

    # Single component does not pin.
    events.clear()
    budgets.clear()
    painting_compute.paint_chromosome(
        (panels[0],), ev, cfg, gmap, reverse=False, emission_cache_bytes=1000,
        robustness_epsilon=0.01, site_correlation=0.1, copy_mass=0.01,
    )
    assert events == ["res:4:False"]

    # Budget too small for tables never pins.
    events.clear()
    painting_compute.paint_chromosome(
        panels, ev, cfg, gmap, reverse=False, emission_cache_bytes=50,
        robustness_epsilon=0.01, site_correlation=0.1, copy_mass=0.01,
    )
    assert events == []


# ---------------------------------------------------------------------------
# ACT-42: observation/records.py
# ---------------------------------------------------------------------------


def test_act42_observation_identities_schema_and_hoisting(tmp_path: Path, monkeypatch):
    assert obs_records.SCHEMA == 7
    store = CheckpointStore(tmp_path / "run")
    contigs = ("c1", "c2", "c3")
    _bind_contigs(store, contigs)
    mf = _base_manifest(contigs, frozen=False)

    to_payload_calls = 0
    orig_tp = obs_records.to_payload

    def spy_tp(obj):
        nonlocal to_payload_calls
        to_payload_calls += 1
        return orig_tp(obj)

    monkeypatch.setattr(obs_records, "to_payload", spy_tp)
    obs_records._CACHE.clear()
    try:
        ids1 = obs_records.identities(store, mf)
        assert to_payload_calls == 2  # once for discovery, once for observation (hoisted across 3 contigs)
        assert len(ids1) == 5  # counts + 3 fits + observation

        # Downstream append preserves _CACHE.
        store.run.put("unrelated", {"v": 1})
        store.contig("c1").put("evidence", {"v": 1})
        ids2 = obs_records.identities(store, mf)
        assert ids2 is ids1
        assert to_payload_calls == 2

        # Changing c2's map invalidates c1's fit via counts_id.
        mf_map = _base_manifest(contigs, frozen=False)
        mf_map["map_identities"]["c2"] = "map-c2-changed"
        ids_map = obs_records.identities(store, mf_map)
        assert ids_map[("counts", None)] != ids1[("counts", None)]
        assert ids_map[("fits", "c1")] != ids1[("fits", "c1")]
        assert ids_map[(obs_records.OBSERVATION, None)] != ids1[(obs_records.OBSERVATION, None)]

        # Rewriting c2's input/payload invalidates _CACHE.
        os.unlink(store.contig("c2").path)
        forget_index(store.contig("c2").path)
        bind_payload_identity(store.contig("c2"), "payload-c2-v2")
        ids3 = obs_records.identities(store, mf)
        assert ids3[("counts", None)] != ids1[("counts", None)]
        assert ids3[("fits", "c1")] != ids1[("fits", "c1")]
    finally:
        obs_records._CACHE.clear()


# ---------------------------------------------------------------------------
# ACT-40: painting/calibration_records.py single bundle cache
# ---------------------------------------------------------------------------


def test_act40_calibration_single_bundle_cache_and_adopt(tmp_path: Path, monkeypatch):
    assert cal_records._EXPECTED._maxsize == 16
    store = CheckpointStore(tmp_path / "run")
    contigs = ("c1", "c2", "cX")
    _bind_contigs(store, contigs)
    mf = _base_manifest(contigs, excluded=("cX",), rate_estimate="adopt", frozen=True)
    monkeypatch.setattr(store_identity, "_SOURCES_FIXED", True)

    bound_calls = 0
    ver = [1]

    def fake_bound(st, m, c):
        nonlocal bound_calls
        bound_calls += 1
        return ("assembly/final", f"a-{c}-{ver[0]}", "evidence", f"e-{c}-{ver[0]}", f"m-{c}-{ver[0]}")

    monkeypatch.setattr(painting_records, "bound_upstream", fake_bound)
    cal_records._EXPECTED.clear()
    try:
        # Upfront validation happens before touching bound_upstream.
        with pytest.raises(InputError):
            cal_records.expected(store, mf, product="read_setup", contig="cX")
        with pytest.raises(InputError):
            cal_records.expected(store, mf, product="reference_fold", contig="c1")
        with pytest.raises(InputError):
            cal_records.expected(store, mf, product="calibration", contig="c1")
        assert bound_calls == 0

        r_setup = cal_records.expected(store, mf, product="read_setup", contig="c1")
        r_div = cal_records.expected(store, mf, product="divisor", contig="c2")
        r_ref = cal_records.expected(store, mf, product="reference", contig="c1")
        r_out = cal_records.expected(store, mf, product="outlier")
        r_cal = cal_records.expected(store, mf, product="calibration")
        b_asm = cal_records.barrier_identity(store, mf, "assemblies")
        b_set = cal_records.barrier_identity(store, mf, "setups")
        b_div = cal_records.barrier_identity(store, mf, "divisors")
        assert len({r_setup.identity, r_div.identity, r_ref.identity, r_out.identity, r_cal.identity, b_asm, b_set, b_div}) == 8
        assert bound_calls == 2  # only 2 included contigs, once total
        assert len(cal_records._EXPECTED._values) == 1

        # Downstream append hits the single cached bundle.
        store.contig("c1").put("painting/calibration/read_setup", {"v": 1})
        store.run.put("painting/calibration/barrier/assemblies", {"v": 1})
        assert cal_records.expected(store, mf, product="calibration").identity == r_cal.identity
        assert bound_calls == 2

        # Modifying excluded cX under adopt invalidates the bundle.
        ver[0] = 2
        store.contig("cX").put("evidence", {"v": 2})
        r_cal_2 = cal_records.expected(store, mf, product="calibration")
        assert r_cal_2.identity != r_cal.identity
        assert bound_calls == 4
    finally:
        cal_records._EXPECTED.clear()


# ---------------------------------------------------------------------------
# T2-09: painting/records, contamination_records, working_map under adopt
# ---------------------------------------------------------------------------


def test_t2_09_excluded_contig_invalidation_under_adopt(tmp_path: Path, monkeypatch):
    store = CheckpointStore(tmp_path / "run")
    contigs = ("c1", "c2", "cX")
    _bind_contigs(store, contigs)
    mf = _base_manifest(contigs, excluded=("cX",), rate_estimate="adopt", frozen=True)
    monkeypatch.setattr(store_identity, "_SOURCES_FIXED", True)

    rate_val = [2.0]
    monkeypatch.setattr(
        working_map,
        "_read_rate_decision",
        lambda st, m: SimpleNamespace(decision="adopted", working_rate_cm_per_mb=rate_val[0]),
    )
    working_map._RATE_CACHE.clear()
    painting_records._UPSTREAM.clear()
    painting_records._EXPECTED.clear()
    contam_records._EXPECTED.clear()
    try:
        from haplotype_reconstruction.stages.assembly import records as asm_records

        asm_ver = [1]
        monkeypatch.setattr(
            asm_records,
            "result_reader",
            lambda st, m, *, product, contig: SimpleNamespace(key="assembly/final", identity=f"a-{contig}-{asm_ver[0]}"),
        )
        monkeypatch.setattr(
            evidence_records,
            "result_reader",
            lambda st, m, *, product, contig: SimpleNamespace(key="evidence", identity=f"e-{contig}"),
        )
        pt_ver = [1]
        monkeypatch.setattr(
            painting_records,
            "_derive_expected",
            lambda st, m, *, product, contig=None, calibration_identity=None: painting_records.Reader(
                f"pt-{contig}-{pt_ver[0]}", product
            ),
        )
        ct_ver = [1]
        monkeypatch.setattr(
            contam_records,
            "_derive_expected",
            lambda st, m, *, product, contig=None: contam_records.Reader(f"ct-{product}-{ct_ver[0]}", product, "k"),
        )

        assert working_map.rate_decision(store, mf).working_rate_cm_per_mb == 2.0  # exact stored value
        u1 = painting_records.bound_upstream(store, mf, "c1")
        p1 = painting_records.expected(store, mf, product="painting", contig="c1")
        c1 = contam_records.expected(store, mf, product="cells", contig="c1")
        assert u1 is not None and p1 is not None

        # Downstream append does NOT invalidate.
        rate_val[0] = 3.0
        asm_ver[0] = 2
        pt_ver[0] = 2
        ct_ver[0] = 2
        store.contig("cX").put("downstream", {"x": 1})
        assert working_map.rate_decision(store, mf).working_rate_cm_per_mb == 2.0  # exact stored value
        assert painting_records.bound_upstream(store, mf, "c1") == u1
        assert painting_records.expected(store, mf, product="painting", contig="c1").identity == p1.identity
        assert contam_records.expected(store, mf, product="cells", contig="c1").identity == c1.identity

        # Modifying excluded cX's evidence under adopt invalidates all four caches.
        store.contig("cX").put("evidence", {"v": 9})
        assert working_map.rate_decision(store, mf).working_rate_cm_per_mb == 3.0  # exact stored value
        assert painting_records.bound_upstream(store, mf, "c1") != u1
        assert painting_records.expected(store, mf, product="painting", contig="c1").identity == "pt-c1-2"
        assert contam_records.expected(store, mf, product="cells", contig="c1").identity == "ct-cells-2"

        # Sibling c2 change also invalidates bound_upstream(c1).
        asm_ver[0] = 3
        store.contig("c2").put("assembly/final", {"v": 3})
        u3 = painting_records.bound_upstream(store, mf, "c1")
        assert u3 is not None and u3[1] == "a-c1-3"
    finally:
        working_map._RATE_CACHE.clear()
        painting_records._UPSTREAM.clear()
        painting_records._EXPECTED.clear()
        contam_records._EXPECTED.clear()


# ---------------------------------------------------------------------------
# ACT-41 & T2-08: refit/records.py
# ---------------------------------------------------------------------------


def test_act41_and_t2_08_refit_hoist_and_cross_contig_invalidation(tmp_path: Path, monkeypatch):
    store = CheckpointStore(tmp_path / "run")
    contigs = ("c1", "c2", "c3", "cX")
    _bind_contigs(store, contigs)
    mf = _base_manifest(contigs, excluded=("cX",), rate_estimate="adopt", frozen=True)

    ver = [1]
    up_calls = 0

    def fake_checked(st, m, c):
        nonlocal up_calls
        up_calls += 1
        return (f"pt-{c}-{ver[0]}", f"ev-{c}-{ver[0]}", f"pl-{c}-{ver[0]}")

    monkeypatch.setattr(refit_records, "_checked_upstream", fake_checked)
    monkeypatch.setattr(
        contam_records,
        "expected",
        lambda st, m, *, product, contig=None: contam_records.Reader("ct-id", product, "k"),
    )
    refit_records._BINDINGS.clear()
    try:
        # _SOURCES_FIXED = False: expected("refit", "c1") calls _checked_upstream 1 + 3 = 4 times (not 1 + 9 = 10).
        monkeypatch.setattr(store_identity, "_SOURCES_FIXED", False)
        r_unfixed = refit_records.expected(store, mf, product="refit", contig="c1")
        assert up_calls == 4

        # _SOURCES_FIXED = True: _derive_priors calls _miss_identity once and _checked_upstream 3 times total.
        up_calls = 0
        monkeypatch.setattr(store_identity, "_SOURCES_FIXED", True)
        miss_calls = 0
        orig_miss = refit_records._miss_identity

        def spy_miss(st, m):
            nonlocal miss_calls
            miss_calls += 1
            return orig_miss(st, m)

        monkeypatch.setattr(refit_records, "_miss_identity", spy_miss)
        p_id = refit_records._derive_priors(store, mf)
        assert miss_calls == 1
        assert up_calls == 3
        r_fixed = refit_records.expected(store, mf, product="refit", contig="c1")
        assert r_fixed.identity == r_unfixed.identity
        assert up_calls == 3

        # Unrelated downstream append does not invalidate _BINDINGS.
        ver[0] = 2
        store.contig("c2").put("founder_refit/scratch", {"v": 1})
        assert refit_records._upstream(store, mf, "c1") == ("pt-c1-1", "ev-c1-1", "pl-c1-1")
        assert refit_records.expected(store, mf, product="priors").identity == p_id

        # Sibling c2 upstream change invalidates _upstream(c1) and priors.
        store.contig("c2").put("painting", {"v": 2})
        assert refit_records._upstream(store, mf, "c1") == ("pt-c1-2", "ev-c1-2", "pl-c1-2")
        assert refit_records.expected(store, mf, product="priors").identity != p_id

        # Excluded cX upstream change under adopt invalidates _upstream(c1).
        ver[0] = 3
        store.contig("cX").put("evidence", {"v": 3})
        assert refit_records._upstream(store, mf, "c1") == ("pt-c1-3", "ev-c1-3", "pl-c1-3")

        # T2-08 lock-ordering check: _included_stamps is called while contig lock is held.
        bound = refit_records._bindings(store, mf)
        assert bound is not None
        lock = bound.contig_locks["c1"]
        held: list[bool] = []
        orig_stamps = refit_records._included_stamps

        def spy_stamps(*a, **kw):
            held.append(lock.locked())
            return orig_stamps(*a, **kw)

        monkeypatch.setattr(refit_records, "_included_stamps", spy_stamps)
        refit_records._upstream(store, mf, "c1")
        assert held == [True]
    finally:
        refit_records._BINDINGS.clear()


# ---------------------------------------------------------------------------
# ACT-61 & T2-10: split miss_fit shards & site_miss cache identity
# ---------------------------------------------------------------------------


def test_act61_miss_fit_split_roundtrip_and_selective_read(tmp_path: Path, monkeypatch):
    store = CheckpointStore(tmp_path / "run")
    mf = _base_manifest(("c1", "c2", "c3"), frozen=True)
    ident = "miss-fit-id-1"
    monkeypatch.setattr(
        refit_records,
        "expected",
        lambda st, m, *, product, contig=None: refit_records.Reader(ident, product, key=refit_records.MISS_FIT, _run_file=st.run),
    )

    conv_grid = np.array([0.05, 0.10], dtype=np.float64)
    misfit_grid = np.array([0.20], dtype=np.float64)
    width = 1 + 2 * len(conv_grid) + len(misfit_grid)
    rates = {
        "c1": {
            "sites": np.array([3, 7], dtype=np.int64),
            "rates": np.array([0.15, -0.25], dtype=np.float64),
            "positions": np.array([300, 700], dtype=np.int64),
            "weight": np.array([0.9, 0.8], dtype=np.float64),
            "class_sites": np.array([5], dtype=np.int64),
            "class_weights": np.full((1, width), 1.0 / width, dtype=np.float64),
        },
        "c2": {
            "sites": np.empty(0, dtype=np.int64),
            "rates": np.empty(0, dtype=np.float64),
            "positions": np.empty(0, dtype=np.int64),
            "weight": np.empty(0, dtype=np.float64),
            "class_sites": np.empty(0, dtype=np.int64),
            "class_weights": np.empty((0, width), dtype=np.float64),
        },
        "c3": {
            "sites": np.array([1], dtype=np.int64),
            "rates": np.array([0.30], dtype=np.float64),
            "positions": np.array([100], dtype=np.int64),
            "weight": np.array([0.95], dtype=np.float64),
            "class_sites": np.empty(0, dtype=np.int64),
            "class_weights": np.empty((0, width), dtype=np.float64),
        },
    }
    summary = {
        "schema": refit_records.SCHEMA,
        "homozygote_factor": 0.12,
        "classes": ("ordinary",),
        "loss_grid": np.array([0.15, 0.25, 0.30], dtype=np.float64),
        "conversion_grid": conv_grid,
        "misfit_grid": misfit_grid,
        "balance_grid": np.zeros(0, dtype=np.float64),
        "contigs_split": True,
        "contig_order": ("c1", "c2", "c3"),
        "nonempty_contigs": ("c1", "c3"),
    }
    refit_tasks._write_miss_fit(store.run, refit_records.MISS_FIT, ident, (summary, rates))

    # Only non-empty shards exist on disk; header omits "contigs".
    assert store.run.has(refit_records.miss_fit_contig_key("c1"))
    assert not store.run.has(refit_records.miss_fit_contig_key("c2"))
    assert store.run.has(refit_records.miss_fit_contig_key("c3"))
    raw_header = resume(store.run, refit_records.MISS_FIT, ident).payload
    assert "contigs" not in raw_header and raw_header["contigs_split"] is True

    # Reader.decode reconstructs full dict including clean c2 with exact empty shapes and strips split metadata.
    reader = refit_records.Reader(ident, "miss_fit", key=refit_records.MISS_FIT, _run_file=store.run)
    decoded = reader.decode(raw_header)
    assert "contigs_split" not in decoded and "contig_order" not in decoded and "nonempty_contigs" not in decoded
    assert tuple(decoded["contigs"].keys()) == ("c1", "c2", "c3")
    assert decoded["contigs"]["c2"]["class_weights"].shape == (0, width)
    assert_allclose(decoded["contigs"]["c1"]["rates"], rates["c1"]["rates"], rtol=RTOL, atol=ATOL)
    assert_array_equal(decoded["contigs"]["c3"]["sites"], rates["c3"]["sites"])

    # site_miss reads only the requested shard (0 shards for clean c2; never reads c3 for c1).
    resumed_keys: list[str] = []
    orig_resume = refit_records.resume

    def spy_resume(file, key, expected_id, **kw):
        resumed_keys.append(key)
        return orig_resume(file, key, expected_id, **kw)

    monkeypatch.setattr(refit_records, "resume", spy_resume)
    refit_records._MISS_FIT_CACHE.clear()
    refit_records._MISS_FIT_CONTIG_CACHE.clear()
    try:
        assert refit_records.site_miss(store, mf, "c2") is None
        assert resumed_keys == [refit_records.MISS_FIT]
        resumed_keys.clear()
        sm1 = refit_records.site_miss(store, mf, "c1")
        assert sm1 is not None and sm1.has_classes
        assert resumed_keys == [refit_records.miss_fit_contig_key("c1")]
        assert refit_records.miss_fit_contig_key("c3") not in resumed_keys
    finally:
        refit_records._MISS_FIT_CACHE.clear()
        refit_records._MISS_FIT_CONTIG_CACHE.clear()


def test_t2_10_site_miss_cache_uses_record_identity_and_rechecks(tmp_path: Path, monkeypatch):
    store = CheckpointStore(tmp_path / "run")
    run_path = Path(store.run.path)
    run_path.parent.mkdir(parents=True, exist_ok=True)
    run_path.write_bytes(b"placeholder")
    mf = _base_manifest(("c1",), frozen=True)
    ident = "mf-t210"
    monkeypatch.setattr(
        refit_records,
        "expected",
        lambda st, m, *, product, contig=None: refit_records.Reader(ident, product, key=refit_records.MISS_FIT, _run_file=st.run),
    )

    state = {"rec_id": "rec-a", "rate": 0.1, "flip_on_read": False, "reads": 0}

    def fake_info(key):
        if state["rec_id"] is None:
            return None
        return SimpleNamespace(seq=0, identity=state["rec_id"])

    def fake_resume(file, key, expected_id, **kw):
        state["reads"] += 1
        val = state["rate"]
        if state["flip_on_read"]:
            state["rec_id"] = "rec-flipped"
        return SimpleNamespace(
            payload={
                "schema": refit_records.SCHEMA,
                "homozygote_factor": 0.1,
                "contigs": {
                    "c1": {
                        "sites": np.array([1], dtype=np.int64),
                        "rates": np.array([val], dtype=np.float64),
                    }
                },
            }
        )

    fake_run = SimpleNamespace(path=str(run_path), info=fake_info)
    fake_store = SimpleNamespace(run=fake_run)
    monkeypatch.setattr(refit_records, "resume", fake_resume)
    refit_records._MISS_FIT_CACHE.clear()
    try:
        # Cached when info.identity stays "rec-a".
        assert_allclose(refit_records.site_miss(fake_store, mf, "c1").rates, [0.1], rtol=RTOL, atol=ATOL)
        assert_allclose(refit_records.site_miss(fake_store, mf, "c1").rates, [0.1], rtol=RTOL, atol=ATOL)
        assert state["reads"] == 1

        # Same seq=0 and same inode, different RecordInfo.identity -> invalidates.
        state["rec_id"] = "rec-b"
        state["rate"] = 0.25
        assert_allclose(refit_records.site_miss(fake_store, mf, "c1").rates, [0.25], rtol=RTOL, atol=ATOL)
        assert state["reads"] == 2

        # Concurrent identity change between pre- and post-read -> NOT cached.
        state["rec_id"] = "rec-c"
        state["rate"] = 0.35
        state["flip_on_read"] = True
        assert_allclose(refit_records.site_miss(fake_store, mf, "c1").rates, [0.35], rtol=RTOL, atol=ATOL)
        assert state["reads"] == 3
        state["flip_on_read"] = False
        state["rate"] = 0.45
        assert_allclose(refit_records.site_miss(fake_store, mf, "c1").rates, [0.45], rtol=RTOL, atol=ATOL)
        assert state["reads"] == 4

        # info is None -> skipped caching.
        state["rec_id"] = None
        state["rate"] = 0.55
        refit_records.site_miss(fake_store, mf, "c1")
        refit_records.site_miss(fake_store, mf, "c1")
        assert state["reads"] == 6

        # store.run.path = None (TypeError in os.fspath) -> skipped caching without error.
        fake_run.path = None
        state["rec_id"] = "rec-d"
        refit_records.site_miss(fake_store, mf, "c1")
        assert state["reads"] == 7
    finally:
        refit_records._MISS_FIT_CACHE.clear()


# ---------------------------------------------------------------------------
# ACT-45: run_detection, pooled divisor strengths, _pooled_cells hoisting
# ---------------------------------------------------------------------------


def test_act45_run_detection_persists_only_when_complete(tmp_path: Path, monkeypatch):
    store = CheckpointStore(tmp_path / "run")
    contigs = ("c1", "c2")
    _bind_contigs(store, contigs)
    mf = _base_manifest(contigs, frozen=True)
    settings = ReadStateParameters()

    available = {"c1": True, "c2": False}
    loads = 0

    def fake_load(file, ev_id):
        nonlocal loads
        loads += 1
        if not available[file.name]:
            return None
        return SimpleNamespace(samples=12, bins=3)

    monkeypatch.setattr(evidence_records, "load_read_sharing", fake_load)
    monkeypatch.setattr(read_state.reads, "structural_bins", lambda s: s.bins)
    read_state._DETECTION_CACHE.clear()
    try:
        # Missing c2 read_sharing -> must NOT persist record in store.run.
        store.contig("c1").put(evidence_records.READ_SHARING, {"v": 1})
        d_partial = read_state.run_detection(store, mf, settings)
        assert not [k for k in store.run.keys() if k.startswith("painting/read_detection/")]
        assert loads == 2

        # Once c2 read_sharing arrives, cache invalidates, computes, and persists once.
        available["c2"] = True
        store.contig("c2").put(evidence_records.READ_SHARING, {"v": 1})
        d_full = read_state.run_detection(store, mf, settings)
        assert d_full["tests"] >= d_partial["tests"]
        persisted = [k for k in store.run.keys() if k.startswith("painting/read_detection/")]
        assert len(persisted) == 1
        assert loads == 4

        # Fresh store + cleared in-process cache resumes from store.run without calling load_read_sharing.
        read_state._DETECTION_CACHE.clear()
        fresh = CheckpointStore(store.root)
        d_resumed = read_state.run_detection(fresh, mf, settings)
        assert d_resumed == d_full
        assert loads == 4
    finally:
        read_state._DETECTION_CACHE.clear()


def test_act45_strengths_and_divisor_pooling_and_pooled_cells(tmp_path: Path, monkeypatch):
    cfg = PaintingParameters(read_classes=1, divisor_grid=(1.0, 2.0, 4.0))
    contigs = ("c1", "c2", "c3")
    rows_by_c = {
        "c1": {"rows": ((1.0, 0, -10.5, 5, -2.0), (2.0, 0, -9.0, 5, -1.5), (4.0, 0, -12.0, 5, -3.0))},
        "c2": {"rows": ((1.0, 0, -8.0, 4, -1.0), (2.0, 0, -9.5, 4, -2.0), (4.0, 0, -7.0, 4, -0.5))},
        "c3": {"rows": ((1.0, 0, -5.0, 3, -1.0), (2.0, 0, -4.0, 3, -0.2), (4.0, 0, -6.0, 3, -0.5))},
    }
    conf, path, pooled = cal_tasks._strengths(cfg, False, [rows_by_c[c] for c in contigs])
    assert 1.0 < conf < 4.0 and 1.0 < path < 4.0  # D08-05 smooth_divisor continuous optimum near grid peak 2.0
    assert pooled[1][2] == 12

    # Persisted pooling reads each contig divisor record once across C calls and fresh stores.
    store = CheckpointStore(tmp_path / "run")
    _bind_contigs(store, contigs)
    mf = _base_manifest(contigs, frozen=True)
    mf["parameters"]["painting"] = to_payload(cfg)
    monkeypatch.setattr(cal_records, "divisor_pooled_identity", lambda st, m: "pool-id-1")
    stored_calls = 0

    def fake_stored(st, m, product, contig=None, *, fold=None, fields=None):
        nonlocal stored_calls
        stored_calls += 1
        assert product == "divisor"
        return rows_by_c[contig]

    monkeypatch.setattr(cal_tasks, "_stored", fake_stored)
    cal_tasks._DIVISOR_POOLED_CACHE.clear()
    try:
        for _ in range(3):
            assert cal_tasks._load_or_publish_divisor_strengths(store, mf, cfg, contigs) == (conf, path, pooled)
        assert stored_calls == 3
        cal_tasks._DIVISOR_POOLED_CACHE.clear()
        fresh = CheckpointStore(store.root)
        assert cal_tasks._load_or_publish_divisor_strengths(fresh, mf, cfg, contigs) == (conf, path, pooled)
        assert stored_calls == 3
    finally:
        cal_tasks._DIVISOR_POOLED_CACHE.clear()

    # _pooled_cells hoists expected() outside streaming callbacks when _stored is default.
    monkeypatch.setattr(cal_tasks, "_stored", cal_tasks._DEFAULT_STORED)
    exp_calls = {"ref": 0, "ev": 0}
    orig_ev_exp = evidence_records.expected
    for c in contigs[:2]:
        ev_req = orig_ev_exp(store, mf, product="evidence", contig=c)
        publish(
            store.contig(c),
            evidence_records.EVIDENCE,
            ev_req.identity,
            {"schema": evidence_records.SCHEMA, "gl_encoding": "dense", "positions": np.array([10, 20], dtype=np.int64)},
        )
        publish(
            store.contig(c),
            cal_records.KEYS["reference"],
            f"ref-{c}",
            {
                "schema": 1,
                "offsets": np.array([0, 2], dtype=np.int64),
                "coefficients": np.ones((2, 4), dtype=np.float64),
                "markers": np.array([0, 1], dtype=np.int32),
                "fold_seconds": (),
                "seconds": 0.1,
                "cpu_seconds": 0.1,
            },
        )

    def spy_cal_exp(st, m, *, product="calibration", contig=None, fold=None, divisor=None):
        if product == "reference":
            exp_calls["ref"] += 1
            return cal_records.Reader(f"ref-{contig}", cal_records.KEYS["reference"])
        raise AssertionError(product)

    def spy_ev_exp(st, m, *, product, contig=None, counts=False):
        exp_calls["ev"] += 1
        return orig_ev_exp(st, m, product=product, contig=contig, counts=counts)

    monkeypatch.setattr(cal_records, "expected", spy_cal_exp)
    monkeypatch.setattr(evidence_records, "expected", spy_ev_exp)
    streamed, headers = cal_tasks._pooled_cells(store, mf, contigs[:2], stream_threshold_bytes=1)
    assert len(headers) == 2
    assert exp_calls == {"ref": 2, "ev": 2}
    # Repeated streaming callbacks must trigger zero additional expected() calls.
    for _ in range(3):
        for i in range(streamed.n_contigs):
            streamed.load_coefficients(i)
            streamed.load_blocks(i)
    assert exp_calls == {"ref": 2, "ev": 2}


# ---------------------------------------------------------------------------
# ACT-46: repaint_records, load_calibration_scalars, working_map, pilot_task
# ---------------------------------------------------------------------------


def test_act46_repaint_cache_scalars_working_map_and_pilot(tmp_path: Path, monkeypatch):
    store = CheckpointStore(tmp_path / "run")
    _bind_contigs(store, ("c1", "c2"))
    mf = _base_manifest(("c1", "c2"), rate_estimate="adopt", frozen=True)

    # load_calibration_scalars reads only requested scalar items (never decodes heavy fields).
    publish(
        store.run,
        cal_records.KEYS["calibration"],
        "cal-id",
        {
            "schema": 1,
            "robustness_epsilon": 0.01,
            "allele_misread": 0.002,
            "path_correlation": 0.1,
            "confidence_correlation": 0.2,
            "read_detection": {"alpha": 0.05, "tests": 4, "z": 2.5},
            "sample_rates": np.zeros(1000, dtype=np.float64),
            "divisor_contigs": [{"big": [1, 2, 3]}],
        },
    )
    fake_reader = SimpleNamespace(
        request=lambda mod, prod, contig: cal_records.Reader("cal-id", cal_records.KEYS["calibration"])
    )
    req1, pay1 = painting_tasks.load_calibration_scalars(fake_reader, store, read_classes=1)
    assert req1.identity == "cal-id"
    assert "sample_rates" not in pay1 and "divisor_contigs" not in pay1 and "read_detection" not in pay1
    assert pay1["robustness_epsilon"] == 0.01  # exact stored value
    _, pay2 = painting_tasks.load_calibration_scalars(fake_reader, store, read_classes=5)
    assert "read_detection" in pay2 and "sample_rates" not in pay2

    missing_reader = SimpleNamespace(request=lambda mod, prod, contig: None)
    with pytest.raises(SettingsError, match="required publication is missing"):
        painting_tasks.load_calibration_scalars(missing_reader, store, read_classes=1)

    # working_map avoids copying sibling maps; working_maps reuses WeakKeyDictionary entry.
    monkeypatch.setattr(
        working_map,
        "_read_rate_decision",
        lambda st, m: SimpleNamespace(decision="adopted", working_rate_cm_per_mb=1.5),
    )
    maps = GeneticMapSet(
        {
            "c1": ChromosomeGeneticMap("c1", np.array([0.0, 1e6]), np.array([0.0, 2.0])),
            "c2": ChromosomeGeneticMap("c2", np.array([0.0, 1e6]), np.array([0.0, 3.0])),
        }
    )
    copy_calls = 0
    orig_wfr = GeneticMapSet.with_fallback_rate

    def spy_wfr(self, rate):
        nonlocal copy_calls
        copy_calls += 1
        return orig_wfr(self, rate)

    monkeypatch.setattr(GeneticMapSet, "with_fallback_rate", spy_wfr)
    working_map._RATE_CACHE.clear()
    try:
        m1 = working_map.working_map(store, mf, maps, "c1")
        assert m1.default_rate_cm_per_mb == 1.5  # exact stored fallback rate
        assert copy_calls == 0
        ws1 = working_map.working_maps(store, mf, maps)
        ws2 = working_map.working_maps(store, mf, maps)
        assert ws1 is ws2
        assert copy_calls == 1
    finally:
        working_map._RATE_CACHE.clear()

    # repaint_records.expected caches under _SOURCES_FIXED=True.
    monkeypatch.setattr(store_identity, "_SOURCES_FIXED", True)
    rep_calls = 0

    def fake_rep(st, m, *, product, contig=None):
        nonlocal rep_calls
        rep_calls += 1
        return painting_records.Reader(f"rep-{contig}-{rep_calls}", product, key=repaint_records.REFIT_REFERENCE)

    monkeypatch.setattr(repaint_records, "_derive_expected", fake_rep)
    repaint_records._EXPECTED.clear()
    try:
        assert repaint_records.expected(store, mf, product="refit_reference", contig="c1").identity == "rep-c1-1"
        assert repaint_records.expected(store, mf, product="refit_reference", contig="c1").identity == "rep-c1-1"
        assert rep_calls == 1
    finally:
        repaint_records._EXPECTED.clear()

    # pilot_task skips task_inputs when discovery, observation, reverse, keep are supplied.
    monkeypatch.setattr(obs_tasks, "task_inputs", lambda root: (_ for _ in ()).throw(AssertionError("called task_inputs")))
    monkeypatch.setattr(obs_tasks, "pilot_fit", lambda *a, **kw: SimpleNamespace(block=0))
    fit, sec = obs_tasks.pilot_task(
        str(store.root),
        "c1",
        object(),
        0.01,
        np.zeros(0),
        reverse=False,
        keep=(),
        discovery=DiscoveryParameters(),
        observation=ObservationParameters(),
    )
    assert fit.block == 0 and sec >= 0.0


# ---------------------------------------------------------------------------
# ACT-60: graph.py linear calibration barrier hubs
# ---------------------------------------------------------------------------


def test_act60_calibration_barrier_hubs_and_scattered_cuts(tmp_path: Path, monkeypatch):
    contigs = tuple(f"chr{i}" for i in range(50))
    graph = stage_graph.build_graph(contigs)
    assert all(node.key.stage in STAGES for node in graph.nodes)
    # Exact linearity in C (no 4 C^2 complete-bipartite calibration edges).
    e10 = len(stage_graph.build_graph(contigs[:10]).edges)
    e20 = len(stage_graph.build_graph(contigs[:20]).edges)
    e50 = len(graph.edges)
    assert (e50 - e10) == 4 * (e20 - e10)

    assemblies = {TaskKey("assembly", "contig", c) for c in contigs}
    setups = {TaskKey("calibration_read_setup", "contig", c) for c in contigs}
    divisors = {TaskKey("calibration_divisor", "contig", c) for c in contigs}
    references = {TaskKey("calibration_reference", "contig", c) for c in contigs}
    obs = TaskKey("observation", "run")

    # Scattered calibration cuts expand barrier hubs back to exact non-barrier prerequisites.
    for stage, contig, expected_prereqs in (
        ("read_setup", "chr0", assemblies),
        ("divisor", "chr0", assemblies | setups | {obs}),
        ("reference", "chr0", assemblies | divisors | {obs}),
        ("outlier", None, assemblies | setups | references),
    ):
        cut = stage_graph.workflow_cut(graph, "calibrate", contig=contig, calibration_stage=stage)
        assert all(p.unit != "barrier" for p in cut.prerequisites)
        assert set(cut.prerequisites) == expected_prereqs
        completed = {p: "done" for p in cut.prerequisites}
        actions = {k: Task(k, lambda: "ok") for k in cut.nodes}
        bound = stage_graph.bind_tasks(graph, cut, actions, completed=completed)
        bound_keys = {t.key for t in bound}
        assert all(set(t.depends_on) <= completed.keys() | bound_keys for t in bound)
        stub_prereqs = [Task(p, lambda: "done") for p in completed]
        assert set(dependency_order([*stub_prereqs, *bound])) == completed.keys() | bound_keys

    # Full calibrate cut includes the 3 barrier hubs and requires assemblies + observation.
    full_cal = stage_graph.workflow_cut(graph, "calibrate")
    barriers = {k for k in full_cal.nodes if k.unit == "barrier"}
    assert barriers == {
        TaskKey("calibration", "barrier", "run", "assemblies"),
        TaskKey("calibration", "barrier", "run", "setups"),
        TaskKey("calibration", "barrier", "run", "divisors"),
    }
    assert set(full_cal.prerequisites) == assemblies | {obs}

    # Barrier tasks need no kernel warmup or modules.
    store = CheckpointStore(tmp_path / "run")
    _bind_contigs(store, ("c1", "c2"))
    mf = _base_manifest(("c1", "c2"), frozen=True)
    ctx = SimpleNamespace(
        root=store.root,
        resolved=SimpleNamespace(parameters=SimpleNamespace(painting=PaintingParameters(read_classes=1))),
    )
    b_key = TaskKey("calibration", "barrier", "run", "assemblies")
    b_task = cal_tasks.task(b_key, ctx)
    assert stage_graph.stage_modules(b_task) == ()
    assert stage_graph.stage_kernel_modules(b_task) == ()
    assert stage_graph._needs_kernel_warmup(b_task) is False

    # Barrier publishes and resumes cleanly in store.run.
    monkeypatch.setattr(cal_tasks, "task_inputs", lambda root: (SimpleNamespace(manifest=mf), store))
    monkeypatch.setattr(cal_records, "barrier_identity", lambda st, m, name: f"bid-{name}")
    out_id = b_task.function(*b_task.args)
    assert out_id == "bid-assemblies"
    assert store.run.has(cal_records.barrier_key("assemblies"))
    assert b_task.function(*b_task.args) == "bid-assemblies"

    # with_kernel_tasks memoizes stage_kernel_modules by (stage, unit, round).
    km_calls = 0
    orig_skm = stage_graph.stage_kernel_modules

    def spy_skm(task):
        nonlocal km_calls
        km_calls += 1
        return orig_skm(task)

    monkeypatch.setattr(stage_graph, "stage_kernel_modules", spy_skm)
    sample_tasks = tuple(Task(TaskKey("painting", "contig", f"c{i}"), lambda: None) for i in range(10))
    state = SimpleNamespace(missing={("haplotype_reconstruction.mod", "fn"): ["sig"]}, seconds={}, required={})
    stage_graph.with_kernel_tasks(sample_tasks, {"priorities": {}}, state)
    assert km_calls == 1


# ---------------------------------------------------------------------------
# T2-11: mixed dense/pooled contamination.run & corrected_evidence header read
# ---------------------------------------------------------------------------


def test_t2_11_mixed_dense_pooled_contamination_and_header_read(tmp_path: Path, monkeypatch):
    from haplotype_reconstruction.science.painting import contamination as contam_sci
    from haplotype_reconstruction.stages.painting import records as pt_records
    from tests.methods.painting.test_w5_painting_refit_scientific import _build_two_contig_store

    rng = np.random.default_rng(44711)
    n, length = 8, 500
    named = rng.integers(0, 2, size=(4, length), dtype=np.int8)
    pairs = [(i % 4, (i + 1) % 4) for i in range(n)]
    ps = np.zeros((n, 1, 4, 2), dtype=np.uint8)
    pm = np.zeros((n, 1, 4), dtype=np.float32)
    for i, (a, b) in enumerate(pairs):
        ps[i, 0, 0] = [a, b]
        pm[i, 0, 0] = 1.0
    dos = np.array([named[a] + named[b] for a, b in pairs], dtype=np.float64)
    p = np.where(dos == 0, 0.002, np.where(dos == 1, 0.5, 0.998))
    # Strongly contaminate sample 0 with donor 2 (25% mixture) so sample 0 is flagged.
    donor_p = np.where(dos[2] == 0, 0.002, np.where(dos[2] == 1, 0.5, 0.998))
    p[0] = 0.75 * p[0] + 0.25 * donor_p
    depth = rng.integers(12, 20, size=(n, length))
    alt = rng.binomial(depth, p)
    counts = np.stack((depth - alt, alt), axis=-1).astype(np.int32)

    def _run_mode(subdir: str, mixed: bool):
        store_dir, store, manifest, ev_ids, pt_ids, _ = _build_two_contig_store(
            tmp_path / subdir,
            counts=counts,
            named_alleles=named,
            pair_states=ps,
            pair_masses=pm,
            heterozygote=np.full(n, 0.5),
            error=np.full(n, 0.002),
            c2_reversed=False,
            swap_all_alleles=False,
        )
        monkeypatch.setattr(
            evidence_records, "expected", lambda _s, _m, *, product, contig, **_kw: evidence_records.Reader(ev_ids[contig], product)
        )
        monkeypatch.setattr(
            evidence_records, "result_reader", lambda _s, _m, *, product, contig, **_kw: evidence_records.Reader(ev_ids[contig], product)
        )
        monkeypatch.setattr(
            pt_records, "expected", lambda _s, _m, *, product, contig, **_kw: pt_records.Reader(pt_ids[contig], product)
        )
        monkeypatch.setattr(
            pt_records, "result_reader", lambda _s, _m, *, product, contig, **_kw: pt_records.Reader(pt_ids[contig], product)
        )
        contam_records._EXPECTED.clear()

        id1 = contam_stage.cells_run(str(store_dir), "c1", resolved=None)
        contam_stage.cells_run(str(store_dir), "c2", resolved=None)

        if mixed:
            # Replace c1's CELLS payload with legacy dense donor_alt/donor_ref; keep c2 pooled.
            c1_pay = dict(resume(store.contig("c1"), contam_records.CELLS, id1).payload)
            c1_pay.pop("pooled_donor_alt")
            c1_pay.pop("pooled_donor_ref")
            ev = evidence_records.load(store.contig("c1"), counts=True, expected_identity=ev_ids["c1"])
            painting = pt_records.load(store.contig("c1"), pt_ids["c1"], emissions=False)
            laws = contam_sci.painted_genotype_laws(painting, np.asarray(ev.positions), search_alleles_reversed=False)
            comps = contam_sci.law_components(laws)
            c_arr = np.asarray(ev.counts)
            d_alt, d_ref = contam_sci.donor_cell_rows(
                c_arr[:, :, 1].astype(np.int32), c_arr.sum(axis=2, dtype=np.int32), comps, 0, n
            )
            c1_pay["donor_alt"] = d_alt
            c1_pay["donor_ref"] = d_ref
            store.contig("c1").put(
                contam_records.CELLS,
                {"publication_schema": 1, "derivation": id1, "payload": c1_pay},
            )
            # Guard that dense c1's painting/counts are NOT re-read during run().
            reloaded: list[str] = []
            orig_open = evidence_records.open_arrays

            def spy_open(file, names, *, expected_identity):
                reloaded.append(file.name)
                return orig_open(file, names, expected_identity=expected_identity)

            monkeypatch.setattr(evidence_records, "open_arrays", spy_open)
            dec_id = contam_stage.run(str(store_dir), resolved=None)
            assert "c1" not in reloaded
        else:
            dec_id = contam_stage.run(str(store_dir), resolved=None)
        dec = resume(store.run, contam_records.CONTAMINATION, dec_id).payload
        return store, manifest, ev_ids, dec

    try:
        _, _, _, ref_dec = _run_mode("pooled", mixed=False)
        store_m, mf_m, ev_ids_m, mix_dec = _run_mode("mixed", mixed=True)
        assert bool(ref_dec["flagged"][0])
        assert_array_equal(mix_dec["flagged"], ref_dec["flagged"])
        assert_array_equal(mix_dec["donor"], ref_dec["donor"])
        assert_allclose(mix_dec["donor_alpha"], ref_dec["donor_alpha"], rtol=RTOL, atol=ATOL)
        assert_allclose(mix_dec["same_homozygote_baseline"], ref_dec["same_homozygote_baseline"], rtol=RTOL, atol=ATOL)

        # corrected_evidence_with_rows reads only (schema, fraction_sum, observed_count) from CELLS (never soft_*).
        seen_items: list[tuple[str, ...]] = []

        orig_rmh = contam_stage.read_matching_header

        def spy_rmh(file, key, identity, names=(), *, schemas):
            if key == contam_records.CELLS:
                seen_items.append(tuple(names))
            return orig_rmh(file, key, identity, names, schemas=schemas)

        monkeypatch.setattr(contam_stage, "read_matching_header", spy_rmh)
        ev_c2 = evidence_records.load(store_m.contig("c2"), counts=True, expected_identity=ev_ids_m["c2"])
        _, rows = contam_stage.corrected_evidence_with_rows(
            store_m, mf_m, "c2", ev_c2, evidence_identity=ev_ids_m["c2"]
        )
        assert rows == (0,)
        assert seen_items == [("fraction_sum", "observed_count")]
    finally:
        contam_records._EXPECTED.clear()
