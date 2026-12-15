"""Regression, bit-identity, and K=30 RAM tests for v4.45.0 GAP-2 fixes.

Covers:
1. M-P06 (A20-06 / A35-07): persisted contig read_setup in stages/assembly/read_memory.py
   (1 _library_laws call across l1 + l2 + final instead of 3, bit-identical operators & views).
2. A36-14(b): dynamic DEPTH_ROWS headroom sizing in science/assembly/evidence.py
   (bit-identical views across batch sizes, bounded burst RAM at L=330k..1M).
3. A36-15: checkpointed GL-route fidelity._viterbi_kernel (uint16 + sqrt(B) checkpoints,
   ~40x smaller K=30 traceback, bit-identical paths across direct/multi-checkpoint/ties/NaN/K=30,
   undeclared == set() on all Numba overloads) + run.py int16 paths for n_states > 127.
4. A36-16: batch_memory_bytes (FORWARDS_KEPT + certify per-thread scratch) and realistic
   256 MiB worker baseline in discovery/observation tasks.
5. A34-P04: parallel apply_artefacts inside simulation _read_block workers (100% deterministic
   and bit-identical across cores=1 vs cores=4 and serial contig_result).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from haplotype_reconstruction.contracts.assembly import JoinSettings, JoinTask
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.assembly.evidence import (
    DEFAULT_DEPTH_BUDGET_BYTES,
    DEFAULT_PILOT_WIDTH,
    DEPTH_ROWS,
    AssemblyEvidence,
    ReadMemory,
    depth_batch_rows,
)
from haplotype_reconstruction.science.assembly.hierarchy.costs import batch_memory_bytes
from haplotype_reconstruction.science.assembly.parameters import (
    CountRuleParameters,
    JoinParameters,
    LinkerParameters,
)
from haplotype_reconstruction.science.painting import fidelity
from haplotype_reconstruction.science.painting import run as painting_run
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.painting.states import PaintingStates


def assert_array_equal(a, b) -> None:
    arr_a = np.asarray(a)
    arr_b = np.asarray(b)
    assert arr_a.shape == arr_b.shape, f"shape mismatch: {arr_a.shape} != {arr_b.shape}"
    max_diff = float(np.max(np.abs(arr_a.astype(float) - arr_b.astype(float)))) if arr_a.size else 0.0
    assert np.array_equal(arr_a, arr_b), f"arrays differ (max abs diff {max_diff})"


# --------------------------------------------------------------------------- 1. M-P06: read_setup persistence


def _make_read_setup_fixture(tmp_path: Path):
    """Build a minimal valid checkpoint store with a real prepared evidence contig for open_builder."""
    from haplotype_reconstruction.contracts.payload import to_payload
    from haplotype_reconstruction.contracts.source import ContigReads
    from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
    from haplotype_reconstruction.science.evidence.parameters import EvidenceParameters
    from haplotype_reconstruction.science.evidence.run import prepare_contig as prepare_evidence_contig
    from haplotype_reconstruction.science.observation.parameters import ObservationParameters
    from haplotype_reconstruction.stages.evidence import records as evidence_records
    from haplotype_reconstruction.store.protocol import NumericalPolicy, bind_payload_identity
    from haplotype_reconstruction.store.store import LAYOUT, LAYOUT_KEY, CheckpointStore

    rng = np.random.default_rng(44501)
    n_samples, n_sites = 12, 80
    contig = "c1"
    positions = np.cumsum(rng.integers(20, 120, size=n_sites, dtype=np.int64))
    counts = rng.integers(0, 4, size=(n_samples, n_sites, 2), dtype=np.int32)
    counts[:, ::3, 0] += 1
    counts[:, 1::3, 1] += 1
    sample_ids = tuple(f"S{i}" for i in range(n_samples))

    ev_params = EvidenceParameters()
    prepared = prepare_evidence_contig(ContigReads(contig, sample_ids, positions, counts), ev_params)

    root = tmp_path / "run"
    store = CheckpointStore(str(root))
    cfile = store.contig(contig)
    bind_payload_identity(cfile, "payload-id-c1")

    painting_params = PaintingParameters(read_classes=3)
    manifest = {
        "schema": 1,
        "contigs": [contig],
        "sample_ids": list(sample_ids),
        "numerical_policy": to_payload(NumericalPolicy.current()),
        "ties": {"reverse": False, "keep": []},
        "parameters": {
            "evidence": to_payload(ev_params),
            "painting": to_payload(painting_params),
            "discovery": to_payload(DiscoveryParameters()),
            "observation": to_payload(ObservationParameters()),
        },
        "maps": {contig: {"kind": "rate", "rate": 1.0}},
    }
    store.run.put(LAYOUT_KEY, LAYOUT)
    store.run.put("manifest/run", manifest)

    ev_req = evidence_records.expected(store, manifest, product="evidence", contig=contig)
    evidence_records.write(cfile, prepared, ev_req.identity, payload_identity="payload-id-c1")
    if prepared.read_sharing is not None:
        evidence_records.write_read_sharing(cfile, prepared.read_sharing, ev_req.identity)

    loaded = evidence_records.load(cfile, counts=True, expected_identity=ev_req.identity)
    return str(root), contig, store, ev_req.identity, painting_params, loaded


def test_m_p06_assembly_read_setup_computed_once_and_bit_identical(tmp_path: Path, monkeypatch):
    """open_builder / open_read_memory computes _library_laws ONCE across l1 + l2 + final and is bit-identical."""
    from haplotype_reconstruction.stages.assembly import read_memory as rm
    from haplotype_reconstruction.stages.painting import read_state

    root, contig, store, ev_id, painting_params, ev = _make_read_setup_fixture(tmp_path)
    calls = {"n": 0}
    orig_library_laws = read_state._library_laws

    def spy_library_laws(*args, **kwargs):
        calls["n"] += 1
        return orig_library_laws(*args, **kwargs)

    monkeypatch.setattr(read_state, "_library_laws", spy_library_laws)

    n_sites = len(ev.positions)
    panel = PreparedPanel(
        block=0,
        site_start=0,
        positions=ev.positions,
        kept=np.ones(n_sites, dtype=np.bool_),
        released=np.zeros((2, n_sites), dtype=np.int8),
        inference=np.vstack([np.zeros(n_sites, dtype=np.int8), np.ones(n_sites, dtype=np.int8)]),
        alt_probability=np.full((2, n_sites), 0.5),
        support=np.ones((2, n_sites)),
    )

    # Simulate the 3 assembly rounds: context l1, context l2, final.
    mems = [
        rm.open_read_memory(root, contig, painting_params, (panel,), n_sites, evidence=ev, label=lbl)
        for lbl in (" context l1", " context l2", "")
    ]
    assert calls["n"] == 1, f"Expected 1 _library_laws call across 3 assembly rounds, got {calls['n']}"

    # Persisted key must exist in the contig checkpoint store.
    cfile = store.contig(contig)
    persisted = [k for k in cfile.keys(rm._READ_SETUP_PREFIX)]
    assert len(persisted) == 1

    # Compare operators and resulting AssemblyEvidence against uncached stage_builder(..., read_setup=None).
    det = read_state.run_detection(store, store.run.get("manifest/run"), painting_params.read_state)
    p_eff = read_state.with_detection(replace(painting_params, read_classes=3, foreign_read_share=0.0), det)
    ref_builder = read_state.stage_builder(
        None, cfile, ev_id, ev.cohort_frequencies, None, p_eff, unit_batches=True, read_setup=None
    )
    cols = np.arange(n_sites, dtype=np.int64)
    ref_deep, ref_ops, ref_laws = ref_builder.site_operators(cols, slice(0, ev.counts.shape[0]), laws=True)

    for mem in mems:
        got_deep, got_ops, got_laws = mem.operators(0, ev.counts.shape[0])
        assert_array_equal(got_deep, ref_deep)
        assert_array_equal(got_ops, ref_ops)
        assert_array_equal(got_laws, ref_laws)

    ref_mem = ReadMemory(
        mems[0].objective,
        lambda a, b: ref_builder.site_operators(cols, slice(a, b), laws=True),
    )
    ref_view = AssemblyEvidence.from_likelihoods(
        ev.positions, ev.likelihoods, ev.observed, np.ones(n_sites, dtype=np.bool_), "ev",
        loo=ev.loo_frequencies, outlier_rate=0.01, memory=ref_mem,
    )
    cached_view = AssemblyEvidence.from_likelihoods(
        ev.positions, ev.likelihoods, ev.observed, np.ones(n_sites, dtype=np.bool_), "ev",
        loo=ev.loo_frequencies, outlier_rate=0.01, memory=mems[2],
    )
    assert_array_equal(cached_view.scoring, ref_view.scoring)
    assert_array_equal(cached_view.neutral, ref_view.neutral)
    assert cached_view.corrected == ref_view.corrected

    # Changing a read_state setting must derive a fresh key without CheckpointMismatch and refit once.
    calls["n"] = 0
    alt_params = replace(painting_params, read_state=replace(painting_params.read_state, offsets=12))
    rm.open_read_memory(root, contig, alt_params, (panel,), n_sites, evidence=ev, label=" alt")
    assert calls["n"] == 1
    assert len(list(cfile.keys(rm._READ_SETUP_PREFIX))) == 2


# --------------------------------------------------------------------------- 2. A36-14(b): dynamic DEPTH_ROWS


def test_a36_14b_depth_batch_rows_sizing_and_bit_identical_views():
    """depth_batch_rows scales with headroom/sites/pilot_width and produces bit-identical AssemblyEvidence."""
    from haplotype_reconstruction.science.evidence.compact import encode_likelihoods

    # Sizing checks matching formula max(1, min(32, budget // max(1, 3 * L * pilot_width * 8)))
    assert depth_batch_rows(0, budget_bytes=1024) == DEPTH_ROWS
    assert depth_batch_rows(330_000, pilot_width=33, budget_bytes=DEFAULT_DEPTH_BUDGET_BYTES) == 8
    assert depth_batch_rows(1_000_000, pilot_width=33, budget_bytes=DEFAULT_DEPTH_BUDGET_BYTES) == 2
    assert depth_batch_rows(10_000, pilot_width=33, budget_bytes=DEFAULT_DEPTH_BUDGET_BYTES) == DEPTH_ROWS
    assert depth_batch_rows(330_000, pilot_width=33, budget_bytes=1024) == 1
    assert (
        depth_batch_rows(330_000, pilot_width=33, budget_bytes=DEFAULT_DEPTH_BUDGET_BYTES, read_memory=False)
        == DEPTH_ROWS
    )
    assert depth_batch_rows(100_000, pilot_width=17, budget_bytes=100 << 20) == max(
        1, min(DEPTH_ROWS, (100 << 20) // (3 * 100_000 * 17 * 8))
    )

    # Bit-identity across forced small/medium/full batch sizes on both dense and CodedLikelihoods.
    rng = np.random.default_rng(44502)
    n_samples, n_sites = 19, 120
    counts = rng.integers(0, 3, size=(n_samples, n_sites, 2), dtype=np.int32)
    table = rng.dirichlet([1.0, 1.0, 1.0], size=(3, 3))
    dense = table[counts[..., 0], counts[..., 1]]
    coded = encode_likelihoods(counts, lambda rows, out, cols: out.__setitem__(Ellipsis, dense[rows][:, cols]))
    observed = counts.sum(axis=2) > 0
    kept = rng.random(n_sites) < 0.9
    loo = rng.dirichlet([2.0, 2.0, 2.0], size=(n_samples, n_sites))[:, :, [0, 2]].astype(np.float32)
    positions = np.arange(n_sites, dtype=np.int64) * 50

    raw_ops = rng.dirichlet([2.0, 2.0, 2.0], size=(n_sites, n_samples, 3)).astype(np.float64)
    raw_laws = rng.dirichlet([2.0, 2.0, 2.0], size=(n_sites, n_samples)).astype(np.float64)
    deep = np.zeros(n_samples, dtype=np.bool_)
    deep[0] = True

    def make_memory(seen_batches: list[int]) -> ReadMemory:
        def operators(first: int, stop: int):
            seen_batches.append(stop - first)
            return deep[first:stop], raw_ops[:, first:stop], raw_laws[:, first:stop]

        return ReadMemory(kept, operators, pilot_width=DEFAULT_PILOT_WIDTH)

    ref_batches: list[int] = []
    ref = AssemblyEvidence.from_likelihoods(
        positions, dense, observed, kept, "id", loo=loo, outlier_rate=0.01,
        memory=make_memory(ref_batches), budget_bytes=1 << 30,
    )
    assert ref_batches == [n_samples]

    # Force batch_rows == 1 and batch_rows == 5 via budget_bytes.
    per_row = 3 * n_sites * DEFAULT_PILOT_WIDTH * 8
    for target_rows in (1, 5):
        for source in (dense, coded):
            batches: list[int] = []
            got = AssemblyEvidence.from_likelihoods(
                positions, source, observed, kept, "id", loo=loo, outlier_rate=0.01,
                memory=make_memory(batches), budget_bytes=target_rows * per_row,
            )
            assert max(batches) == target_rows
            assert sum(batches) == n_samples
            assert_array_equal(got.scoring, ref.scoring)
            assert_array_equal(got.neutral, ref.neutral)
            assert_array_equal(got.observed, ref.observed)
            assert got.corrected == ref.corrected


# --------------------------------------------------------------------------- 3. A36-15: GL Viterbi & int16 paths


def _make_fidelity_model(rng, n_labels: int, n_bins: int, *, anchored: np.ndarray | None = None):
    capable = np.ones(n_labels, dtype=np.int64) if anchored is None else anchored.copy()
    capable[-1] = 0
    morgans = rng.uniform(1e-4, 5e-3, size=max(0, n_bins - 1))
    edge_bp = rng.uniform(500.0, 5000.0, size=max(0, n_bins - 1))
    return capable, fidelity.model_for(
        morgans, n_labels, rate=2.5, share=0.04, error_rate=1e-4,
        site_correlation=0.0, edge_bp=edge_bp, mass=0.06,
    )


def test_a36_15_viterbi_checkpoint_stride_ram_and_k30_savings():
    """Checkpointed GL-route Viterbi achieves ~40x traceback RAM reduction at K=30, B=10,233."""
    # K=6 (n_labels=7, n_track=13, n_pairs=169) stays stride=1 (zero replay, 2x smaller uint16 vs int32).
    assert fidelity.viterbi_checkpoint_stride(10_233, 13 * 13) == 1
    assert fidelity.viterbi_working_set_bytes(13, 10_233) < 4 << 20

    # K=30 (n_labels=31, n_track=61, n_pairs=3721, B=10,233): legacy int32 = 145.3 MiB/thr -> ~3.6 MiB/thr (~40x).
    n_track_k30 = 61
    n_bins = 10_233
    legacy_bytes = n_bins * (n_track_k30**2) * 4
    stride = fidelity.viterbi_checkpoint_stride(n_bins, n_track_k30**2)
    assert stride == 102
    new_bytes = fidelity.viterbi_working_set_bytes(n_track_k30, n_bins)
    assert legacy_bytes / new_bytes > 35.0
    # 32-core savings > 4.3 GiB; 76-core savings > 10.3 GiB.
    assert 32 * (legacy_bytes - new_bytes) > 4.3 * (1 << 30)
    assert 76 * (legacy_bytes - new_bytes) > 10.3 * (1 << 30)


@pytest.mark.parametrize("n_bins", [0, 1, 2, 3, 4, 5, 6, 17, 50])
def test_a36_15_viterbi_checkpointed_bit_identical_across_edge_lengths_ties_and_compact(n_bins: int):
    """Checkpointed GL-route _viterbi_kernel matches direct stride=1 bit-for-bit across all regimes."""
    rng = np.random.default_rng(44510 + n_bins)
    n_samples, n_labels = 5, 5
    capable, model = _make_fidelity_model(rng, n_labels, n_bins)
    tracks = fidelity.track_states(capable)
    raw = rng.normal(0.0, 2.0, size=(n_samples, n_labels * n_labels, n_bins))
    # Inject exact ties on sample 1, NaN on sample 2, and all -inf on sample 3.
    if n_bins >= 3:
        raw[1, :, 1] = -3.5
        raw[1, 0, :] = raw[1, 1, :]
        raw[2, :, n_bins // 2] = np.nan
        raw[3, :, min(2, n_bins - 1)] = -np.inf
    expanded = fidelity.structured_emissions(raw, tracks) if n_bins > 0 else np.empty((n_samples, tracks.n_track**2, 0))

    for em in (raw, expanded):
        for rev in (False, True):
            t_arr = model.transition[::-1] if rev else model.transition
            f_arr = model.fidelity[::-1] if rev else model.fidelity
            trans = np.require(t_arr, dtype=np.float64, requirements=("C", "W"))
            fid_e = np.require(f_arr, dtype=np.float64, requirements=("C", "W"))
            init = fidelity.initial_log(tracks, capable, model.share, model.destination)
            ref = fidelity._viterbi_kernel(
                em, tracks.labels, tracks.fidelity, tracks.error_of, capable,
                init, trans, fid_e, float(model.share), float(fidelity.VITERBI_TIE), rev, rev, np.int64(1),
            )
            # Auto-stride call (checkpoint_stride=0) matches direct stride=1.
            got_default = fidelity._viterbi_kernel(
                em, tracks.labels, tracks.fidelity, tracks.error_of, capable,
                init, trans, fid_e, float(model.share), float(fidelity.VITERBI_TIE), rev, rev, np.int64(0),
            )
            assert_array_equal(got_default, ref)
            # Multi-checkpoint strides match ref bit-for-bit.
            for stride in (2, 3, 5, 7):
                got = fidelity._viterbi_kernel(
                    em, tracks.labels, tracks.fidelity, tracks.error_of, capable,
                    init, trans, fid_e, float(model.share), float(fidelity.VITERBI_TIE), rev, rev, np.int64(stride),
                )
                assert_array_equal(got, ref)
                if n_bins > 0:
                    assert int(got.min()) >= 0 and int(got.max()) < tracks.n_track


def test_a36_15_viterbi_checkpointed_k30_bit_identical_and_overloads_clean():
    """At K=30 (61 tracks, 3721 pairs), checkpointed label_paths matches stride=1 with 0 undeclared overloads."""
    rng = np.random.default_rng(44530)
    n_samples, n_labels, n_bins = 2, 31, 25
    capable, model = _make_fidelity_model(rng, n_labels, n_bins)
    raw = rng.normal(0.0, 1.5, size=(n_samples, n_labels * n_labels, n_bins))
    for rev in (False, True):
        ref = fidelity.label_paths(raw, model, capable, reverse=rev, checkpoint_stride=1)
        got = fidelity.label_paths(raw, model, capable, reverse=rev, checkpoint_stride=4)
        assert_array_equal(got, ref)
        assert int(got.min()) >= 0 and int(got.max()) < n_labels

    # Guard uint16 overflow cleanly (> 65535 pairs, i.e., n_track >= 256).
    huge_cap = np.zeros(256, dtype=np.int64)
    huge_tracks = fidelity.track_states(huge_cap)
    with pytest.raises(ValueError, match="65535"):
        fidelity.viterbi_track_states(
            np.zeros((1, 256 * 256, 2), dtype=np.float64),
            huge_tracks,
            huge_cap,
            np.ones((1, 2, 256), dtype=np.float64),
            np.ones((1, 2, 2), dtype=np.float64),
            0.01,
            np.full(256, 1.0 / 256.0, dtype=np.float64),
        )

    # Verify zero undeclared Numba overloads across science.painting.fidelity.
    declared_by_fn = {
        d.function: set(d.overloads)
        for d in declarations()
        if d.module == "haplotype_reconstruction.science.painting.fidelity"
    }
    assert "_viterbi_kernel" in declared_by_fn and "_viterbi_step" in declared_by_fn
    for name, declared in declared_by_fn.items():
        disp = getattr(fidelity, name)
        undeclared = set(disp.signatures) - declared
        assert not undeclared, f"Undeclared overloads compiled on fidelity.{name}: {undeclared}"


def test_a36_15_run_release_component_widens_paths_to_int16_above_127_states():
    """release_component widens paths to int16 when n_states > 127 (avoiding int8 wrap) and keeps int8 otherwise."""
    from haplotype_reconstruction.contracts.panels import ComponentPanel
    from haplotype_reconstruction.science.painting.states import build_bins
    from haplotype_reconstruction.science.painting.transitions import copying_transitions

    gm = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=1.0)
    params = PaintingParameters()
    for n_classes, expected_dtype in ((4, np.int8), (129, np.int16)):
        n_states = n_classes + 1
        positions = np.array([100, 200], dtype=np.int64)
        named_alleles = np.zeros((n_classes, 2), dtype=np.int8)
        states = PaintingStates(
            site_indices=np.array([0, 1], dtype=np.int64),
            positions=positions,
            named_alleles=named_alleles,
            classes=tuple((i,) for i in range(n_classes)),
            background_frequency=np.full(2, 0.5, dtype=np.float64),
        )
        bins = build_bins(positions, gm, params)
        n_bins = bins.n_bins
        trans = copying_transitions(
            np.full(max(0, n_bins - 1), 1e-3, dtype=np.float64),
            n_states,
            1.0,
            mass=0.05,
        )
        high_state = n_states - 1
        paths = np.zeros((2, 2, n_bins), dtype=np.int32)
        paths[0, 0, 0] = high_state
        local_keys = np.tile(np.arange(n_states, dtype=np.int32), (n_bins, 1))
        decoding = painting_run.ComponentDecoding(
            states=states,
            bins=bins,
            transitions=trans,
            local_keys=local_keys,
            eligible=np.array([True, False], dtype=np.bool_),
            paths=paths,
            masks=np.zeros((2, 2, n_bins), dtype=np.int64),
            switch_counts=np.array([1, 0], dtype=np.int64),
            support=np.ones((2, 2, n_bins), dtype=np.bool_),
            packed_emissions=None,
            batch_size=2,
            working_memory_bytes=1024,
            qf=np.full((2, n_bins), 0.99, dtype=np.float64),
            qaf=np.full((2, n_bins), 0.99, dtype=np.float64),
            model=None,
        )
        panel = ComponentPanel(
            index=0,
            start=0,
            stop=1,
            positions=positions,
            released=named_alleles,
            inference=named_alleles,
            kept=np.ones(2, dtype=np.bool_),
            alt_probability=np.full((n_classes, 2), 0.5, dtype=np.float64),
            support=np.ones((n_classes, 2), dtype=np.float64),
            atomic_offsets=np.array([0], dtype=np.int64),
            atomic_site_starts=np.array([0], dtype=np.int64),
            rows=np.arange(n_classes, dtype=np.int32)[:, None],
            cohort_alt=np.full(2, 0.5, dtype=np.float64),
        )
        released = painting_run.release_component(panel, decoding, params)
        assert released.paths.dtype == expected_dtype
        assert int(released.paths[0, 0, 0]) == high_state
        assert int(released.paths[1, 0, 0]) == -1


# --------------------------------------------------------------------------- 4. A36-16: estimator calibration


def test_a36_16_batch_memory_bytes_includes_forwards_kept_and_certify_scratch():
    """batch_memory_bytes includes FORWARDS_KEPT=3 and certify per-thread scratch, fixing tromau L3 underestimate."""
    from haplotype_reconstruction.science.assembly.join.search import FORWARDS_KEPT

    # Tromau-like L3 geometry: N=116, K=12, 10 blocks, ~166k sites, ~1.5 M (~3000 bins).
    gm = ChromosomeGeneticMap("chr7", default_rate_cm_per_mb=5.0)
    sites_per_block = 16_600
    bp_per_block = 3_000_000
    prepared = tuple(
        PreparedPanel(
            b,
            b * sites_per_block,
            np.linspace(b * bp_per_block, (b + 1) * bp_per_block - 100, sites_per_block, dtype=np.int64),
            np.ones(sites_per_block, dtype=bool),
            np.zeros((1, sites_per_block), dtype=np.int8),
            np.zeros((1, sites_per_block), dtype=np.int8),
            np.full((1, sites_per_block), 0.5, dtype=np.float64),
            np.ones((1, sites_per_block), dtype=np.float64),
        )
        for b in range(10)
    )
    components = tuple(FounderComponent(b, b + 1, np.zeros((12, 1), dtype=np.int32)) for b in range(10))
    settings = JoinSettings(LinkerParameters(), JoinParameters(), CountRuleParameters(), 0.5, False, gm)
    task = JoinTask(0, components, prepared, np.arange(116, dtype=np.int64), settings)

    est_32 = batch_memory_bytes(task, max_cores=32)
    est_8 = batch_memory_bytes(task, max_cores=8)
    est_unbounded = batch_memory_bytes(task)

    assert FORWARDS_KEPT == 3
    assert est_8 < est_32 <= est_unbounded
    # Covers tromau chr7 L3 measured 1,161.4 MiB peak without underestimating.
    assert est_32 > 1_161.4 * (1 << 20)


def test_a36_16_discovery_and_observation_use_realistic_256_mib_base():
    """discovery and observation tasks use realistic 256 MiB worker baseline instead of inflated 1280 MiB."""
    from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
    from haplotype_reconstruction.science.discovery.run import BlockEvidence
    from haplotype_reconstruction.stages.discovery import tasks as discovery_tasks
    from haplotype_reconstruction.stages.observation import tasks as observation_tasks

    assert discovery_tasks._TASK_BASE_BYTES == 256 << 20
    assert observation_tasks._PILOT_TASK_BASE_BYTES == 256 << 20

    ev = BlockEvidence(
        block=0,
        site_start=0,
        positions=np.arange(100, dtype=np.int64) * 100,
        likelihoods=np.ones((32, 100, 3), dtype=np.float64),
        observed=np.ones((32, 100), dtype=np.bool_),
        kept=np.ones(100, dtype=np.bool_),
        cohort=np.full((32, 100, 2), 0.25, dtype=np.float64),
    )
    cfg = DiscoveryParameters()
    d_bytes = discovery_tasks.block_task_bytes(ev, cfg, founders=8, threads=1)
    p_bytes = observation_tasks._pilot_task_bytes(ev, cfg, founders=8, threads=1)
    assert d_bytes == p_bytes
    assert (256 << 20) <= d_bytes < (512 << 20)


# --------------------------------------------------------------------------- 5. A34-P04: parallel simulation artefacts


def test_a34_p04_parallel_simulation_artefacts_bit_identical(tmp_path: Path):
    """apply_artefacts in _read_block workers is bit-identical across block partitions and serial contig_result."""
    from haplotype_reconstruction.engine.graph import Task, TaskKey
    from haplotype_reconstruction.engine.scheduler import TaskSession
    from haplotype_reconstruction.simulation.design import (
        ArtefactModel,
        PopulationSpec,
        ReadModel,
        SimulationConfig,
        SimulationDesign,
        SiteSpec,
        SourceSpec,
        StockSpec,
        StructureModel,
    )
    from haplotype_reconstruction.simulation.reads import read_rows
    from haplotype_reconstruction.simulation.source import (
        contig_read_inputs,
        contig_result,
        prepare_contig,
        prepare_stocks,
    )
    from haplotype_reconstruction.stages.inputs.simulation import (
        SimulationSource,
        _contig_reads,
        load_reads,
        load_truth,
    )
    from haplotype_reconstruction.store.store import CheckpointStore

    cfg = SimulationConfig(
        ("c1",),
        source=SourceSpec(
            kind="coalescent",
            populations=(PopulationSpec("P0", 1000),),
        ),
        stocks=(StockSpec("S0", "P0", founders=2, size=8, generations=1),),
        founders=(("S0", 2),),
        length_bp=200_000,
        sites=SiteSpec(count=200),
        cohorts=(12,),
        design=SimulationDesign(),
        depth=8.0,
        reads=ReadModel(error_rate=0.01, library_error_sigma=0.25),
        artefacts=ArtefactModel.preset(),
        structure=StructureModel(enabled=True, deletion_rate_per_mb=10.0, deletion_mean_bp=2_000.0),
        seed=44504,
    )

    # Run 1: SimulationSource.materialise(cores=1) -> 4 _read_block subtasks via TaskSession(1, in_process=True).
    st1 = CheckpointStore(str(tmp_path / "sim_c1"))
    src1 = SimulationSource(cfg)
    src1.materialise(st1, cores=1)
    contig = cfg.contigs[0]
    ident = src1.payload_identity(contig)

    r1 = load_reads(st1.contig(contig), ident)
    t1 = load_truth(st1.contig(contig), ident)
    assert t1.missed is not None and bool(np.any(t1.missed))
    assert t1.systematic_site is not None

    # Run 2: _contig_reads(..., cores=4) -> 16 single-sample _read_block subtasks with shared counts + missed segments.
    rows, maps, _, _ = src1._preflight
    records, order = prepare_stocks(cfg, cfg.seed, rows)
    task = prepare_contig(cfg, cfg.seed, 0, maps, rows, records, order, None)
    st4 = CheckpointStore(str(tmp_path / "sim_c4_blocks"))
    with TaskSession(1, in_process=True) as session:
        session.run(
            (
                Task(
                    TaskKey("simulation", "reads", scope=contig),
                    _contig_reads,
                    args=(str(st4.root), task, ident, 4),
                    affinity=contig,
                ),
            )
        )
    r4 = load_reads(st4.contig(contig), ident)
    t4 = load_truth(st4.contig(contig), ident)

    assert_array_equal(r1["counts"], r4["counts"])
    assert_array_equal(t1.missed, t4.missed)
    assert_array_equal(t1.systematic_site, t4.systematic_site)

    # Run 3: pure serial contig_result(task, inputs, raw_counts).
    inputs = contig_read_inputs(task)
    raw = read_rows(inputs, 0, len(task.sample_ids))
    serial_reads, serial_truth = contig_result(task, inputs, raw)

    assert_array_equal(r4["counts"], serial_reads.counts)
    assert_array_equal(t4.missed, serial_truth.missed)
    assert_array_equal(t4.systematic_site, serial_truth.systematic_site)
