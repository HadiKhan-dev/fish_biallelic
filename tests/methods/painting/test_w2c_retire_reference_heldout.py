"""Wave 2C regression tests (B-066, B-067, B-207, B-287).

Verifies:
1. B-067 / B-207: ``painting/reference`` is retired — never scheduled by ``stages.painting.tasks.task``,
   never written by ``run_contig``, not required by ``records.result_reader``, while compatibility aliases
   keep ``records.reference_key`` and ``records.expected(..., product="reference")`` aligned with ``painting``
   and ``repaint.expected``.
2. B-066: ``science/painting/held_out.py`` is deleted with zero imports in ``painting``; fine painting
   produces identical released calls/posteriors with ``held_out_cells is None``, ``held_out_rows is None``,
   ``held_out_routes is None``; schema-6 checkpoints round-trip cleanly; ``ReadEmissions`` drops ``held_out_at``.
3. B-287: dead fidelity kernels and ``robustness_choice`` are removed; every ``science.painting.fidelity``
   kernel compiles strictly within its deduplicated single-overload declaration set (zero undeclared overloads,
   including 1-bin components); ``windowed_emissions`` detects ``MissedLikelihoods`` wrapping a ``WindowArray``;
   ``stages.painting.read_state.stage_builder`` respects custom ``fixed_error`` via explicit kwarg and sibling
   run manifest.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.evidence import EvidenceDecisions, ReadModelDecision, SiteQualityDecision
from haplotype_reconstruction.contracts.painting import (
    PAINTING_SCHEMA,
    painting_from_payload,
    painting_to_payload,
)
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.contracts.payload import to_payload
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.painting import fidelity, read_decode, run as painting_run
from haplotype_reconstruction.science.painting.diagnostics import summarise
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.pedigree.parameters import PedigreeParameters
from haplotype_reconstruction.science.shared.observation import MissedLikelihoods
from haplotype_reconstruction.stages.framework import RecordKey, TaskKey
from haplotype_reconstruction.stages.painting import compute as painting_compute
from haplotype_reconstruction.stages.painting import read_state as painting_read_state
from haplotype_reconstruction.stages.painting import records as painting_records
from haplotype_reconstruction.stages.painting import repaint as painting_repaint
from haplotype_reconstruction.stages.painting import tasks as painting_tasks
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.protocol import NumericalPolicy, open_windows, publish
from haplotype_reconstruction.store.slices import WindowArray
from haplotype_reconstruction.store.store import CheckpointStore
from tests.methods.painting import _builders as pb

pytestmark = pytest.mark.method_unit("pr19")

ROOT = Path(__file__).resolve().parents[3]


def _sample_panel_and_evidence(n_samples: int = 8, n_sites: int = 40):
    alleles = np.tile([[0, 0, 1, 1, 0], [1, 1, 0, 0, 1]], (1, n_sites // 5)).astype(np.int8)
    carrier = np.arange(n_samples) % 2
    dosage = 2 * alleles[carrier]
    dosage[::3, 5:15] = 1
    gl = np.full((*dosage.shape, 3), 0.0005, dtype=np.float64)
    np.put_along_axis(gl, dosage[..., None], 0.999, axis=2)
    seen = np.ones_like(dosage, dtype=bool)
    positions = 50_000 * np.arange(1, n_sites + 1, dtype=np.int64)
    panel = pb.make_panel(alleles, positions=positions, offsets=(0,))
    evidence = pb.evidence(gl, seen, pb.flat_cohort(*dosage.shape))
    params = pb.config(
        max_bin_morgans=1.0,
        max_bin_sites=5,
        reference_window_morgans=1.0,
        reference_window_max_bp=10_000_000,
        reference_window_max_sites=10,
        reference_window_min_sites=1,
        reference_window_merge_max_morgans=2.0,
    )
    return panel, evidence, params


def _prepared_assembly(panel):
    prepared = PreparedPanel(
        block=0,
        site_start=0,
        positions=panel.positions,
        kept=panel.kept,
        released=panel.released,
        inference=panel.inference,
        alt_probability=panel.inference.astype(np.float64),
        support=np.ones_like(panel.inference, dtype=np.float64),
    )
    component = FounderComponent(start=0, stop=1, rows=panel.rows)
    return (prepared,), (component,)


# --------------------------------------------------------------------------- B-066: retire held_out


def test_held_out_module_is_deleted_and_unreferenced_in_painting():
    assert importlib.util.find_spec("haplotype_reconstruction.science.painting.held_out") is None

    for folder in ("haplotype_reconstruction/science/painting", "haplotype_reconstruction/stages/painting"):
        for path in sorted((ROOT / folder).glob("*.py")):
            tree = ast.parse(path.read_text(), str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "held_out" not in alias.name, f"{path}: imports {alias.name}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert "held_out" not in mod, f"{path}: imports from {mod}"
                    for alias in node.names:
                        assert "held_out" not in alias.name, f"{path}: imports {alias.name}"

    assert "held_out" not in inspect.signature(painting_compute.paint_chromosome).parameters
    assert "held_out" not in inspect.signature(painting_compute.decode_component).parameters
    assert "held_out" not in inspect.signature(painting_run.decode_batch).parameters
    assert "held_out" not in inspect.signature(fidelity.release_posteriors).parameters
    assert "held_out" not in inspect.signature(read_decode.release_posteriors).parameters
    assert not hasattr(read_decode.ReadEmissions, "held_out_at")
    assert not hasattr(read_decode.ReadEmissions, "held_out_inputs")


def test_fine_painting_leaves_held_out_none_and_preserves_calls_and_checkpoint_compat(tmp_path):
    panel, evidence, params = _sample_panel_and_evidence(n_samples=20, n_sites=40)
    file = CheckpointFile(tmp_path / "c1.ckpt", name="c1", kind="contig")
    progress = painting_tasks._Progress(file, "w2c-fine-id")

    whole = painting_compute.paint_chromosome(
        (panel,),
        evidence,
        params,
        pb.genetic_map(),
        batch_samples=6,
        reverse=False,
        robustness_epsilon=0.001,
        site_correlation=0.0,
        copy_mass=pb.COPY_MASS,
        progress=progress,
    )
    fresh = painting_compute.paint_chromosome(
        (panel,),
        evidence,
        params,
        pb.genetic_map(),
        batch_samples=4,
        reverse=False,
        robustness_epsilon=0.001,
        site_correlation=0.0,
        copy_mass=pb.COPY_MASS,
    )

    comp = whole.components[0]
    fresh_comp = fresh.components[0]
    assert comp.held_out_cells is None
    assert comp.held_out_rows is None
    assert comp.held_out_routes is None
    assert_array_equal(comp.labels, fresh_comp.labels)
    assert_array_equal(comp.classes, fresh_comp.classes)
    assert_array_equal(comp.status, fresh_comp.status)
    assert_array_equal(comp.paths, fresh_comp.paths)
    assert_array_equal(comp.pair_states, fresh_comp.pair_states)
    assert_allclose(comp.pair_masses, fresh_comp.pair_masses, rtol=1e-6, atol=1e-7)

    # Progress record contains no dead held_* arrays.
    block0 = progress.load("c0/decode/0")
    assert block0 is not None
    assert not any(k.startswith("held_") for k in block0)

    # Backward-compatible decoding of schema-6 payloads both with None and with legacy held_out_* arrays.
    payload = painting_to_payload(whole)
    decoded_none = painting_from_payload(payload)
    assert decoded_none.schema == PAINTING_SCHEMA
    assert decoded_none.components[0].held_out_cells is None
    payload["components"][0]["held_out_cells"] = np.array([[0, 1]], dtype=np.int32)
    payload["components"][0]["held_out_rows"] = np.array([[-1, -1]], dtype=np.int16)
    payload["components"][0]["held_out_routes"] = np.array([10, 5, 1], dtype=np.int64)
    decoded_legacy = painting_from_payload(payload)
    assert_array_equal(decoded_legacy.components[0].held_out_cells, [[0, 1]])
    assert_array_equal(decoded_legacy.components[0].held_out_rows, [[-1, -1]])


# --------------------------------------------------------------------------- B-067 / B-207: retire painting/reference


def test_no_painting_reference_task_scheduled_or_written(tmp_path):
    assert not hasattr(painting_records, "REFERENCE")
    assert not hasattr(painting_records, "reference_derivation")
    assert not hasattr(painting_records, "reference_key")
    params = PaintingParameters()
    assert params.reference_grid is False

    context = SimpleNamespace(
        root=str(tmp_path),
        resolved=SimpleNamespace(parameters=SimpleNamespace(painting=params)),
        maps=None,
        ties=TieSettings(),
        cores=4,
    )
    declared = painting_tasks.task(TaskKey("painting", "contig", "c1"), context)
    assert declared.outputs == (
        RecordKey("c1", painting_records.PAINTING),
        RecordKey("c1", painting_records.SUMMARY),
        RecordKey("c1", painting_records.IDENTITY),
    )
    assert all("reference" not in rec.key for rec in declared.outputs)

    # run_contig publishes only painting (never painting/reference).
    panel, evidence, cfg = _sample_panel_and_evidence(n_samples=6, n_sites=30)
    evidence.payload_identity = "pay-id"
    assembly = _prepared_assembly(panel)
    file = CheckpointFile(tmp_path / "c1.ckpt", name="c1", kind="contig")
    result = painting_tasks.run_contig(
        file,
        "w2c-painting-id",
        assembly,
        pb.genetic_map(),
        replace(cfg, read_classes=1),
        evidence_identity="ev-id",
        payload_identity=evidence.payload_identity,
        robustness_epsilon=0.001,
        site_correlation=0.0,
        evidence=evidence,
        threads=1,
        copy_mass=pb.COPY_MASS,
    )
    assert result.components[0].held_out_cells is None
    assert file.has(painting_records.PAINTING)
    assert file.has(painting_records.SUMMARY)
    assert file.has(painting_records.IDENTITY)
    assert not file.has("painting/reference")
    assert not file.has("painting/reference/summary")
    assert not file.has("identity/painting/reference")


def test_records_reference_alias_matches_fine_painting_and_repaint(monkeypatch, tmp_path):
    store = CheckpointStore(tmp_path)
    contig = "c1"
    file = store.contig(contig)
    publish(file, "assembly", "asm-id", {"schema": 1})
    publish(file, "evidence", "ev-id", {"schema": 5})
    publish(file, "payload", "pay-id", {"schema": 1})
    manifest = {
        "contigs": [contig],
        "sample_ids": ["s0", "s1"],
        "parameters": {"painting": to_payload(PaintingParameters()), "pedigree": to_payload(PedigreeParameters())},
        "ties": {"reverse": False, "keep": []},
        "numerical_policy": to_payload(NumericalPolicy.current()),
    }

    monkeypatch.setattr(
        painting_records,
        "bound_upstream",
        lambda _s, _m, _c: ("assembly", "asm-id", "evidence", "ev-id", "map-id"),
    )
    monkeypatch.setattr(painting_records, "bound_payload_identity", lambda _f: "pay-id")

    from haplotype_reconstruction.stages.painting import calibration_records, contamination_records
    from haplotype_reconstruction.stages.refit import records as refit_records

    monkeypatch.setattr(
        calibration_records, "result_reader", lambda _s, _m: SimpleNamespace(identity="cal-id")
    )
    monkeypatch.setattr(
        refit_records, "expected", lambda _s, _m, *, product, contig: SimpleNamespace(identity="refit-id")
    )
    monkeypatch.setattr(
        contamination_records, "expected", lambda _s, _m, *, product: SimpleNamespace(identity="cont-id")
    )

    fine = painting_records.expected(store, manifest, product="painting", contig=contig)
    ref_alias = painting_records.expected(store, manifest, product="reference", contig=contig)
    assert ref_alias.key == painting_records.PAINTING
    assert ref_alias.identity == fine.identity

    # repaint.expected and stages/pedigree/records's repaint.derivation(reference.identity, ...) agree exactly.
    rep = painting_repaint.expected(store, manifest, product="refit_reference", contig=contig)
    via_alias = painting_repaint.derivation(
        ref_alias.identity,
        "refit-id",
        "cont-id",
        markers_per_bin=PedigreeParameters().preparation.markers_per_bin,
        numerical_policy=NumericalPolicy(**manifest["numerical_policy"]),
    )
    assert rep.identity == via_alias
    # Marker subsampling can change whether a component is informative.
    altered = painting_repaint.derivation(
        fine.identity, "refit-id", "cont-id", markers_per_bin=1,
        numerical_policy=NumericalPolicy(**manifest["numerical_policy"]),
    )
    assert rep.identity != altered

    # result_reader returns the fine painting without requiring any painting/reference record on disk.
    panel, evidence, cfg = _sample_panel_and_evidence(n_samples=2, n_sites=20)
    painted = painting_compute.paint_chromosome(
        (panel,),
        evidence,
        cfg,
        pb.genetic_map(),
        reverse=False,
        robustness_epsilon=0.001,
        site_correlation=0.0,
        copy_mass=pb.COPY_MASS,
    )
    painting_records.write(file, fine.identity, painted, summarise(painted), evidence_identity="ev-id")
    assert not file.has("painting/reference")
    reader = painting_records.result_reader(store, manifest, product="painting", contig=contig, panels=False, emissions=False)
    assert reader is not None and reader.identity == fine.identity and reader.key == painting_records.PAINTING


# --------------------------------------------------------------------------- B-287: dead code, overloads, MissedLikelihoods, fixed_error


def test_dead_fidelity_kernels_and_robustness_choice_removed_and_zero_undeclared_overloads():
    assert not hasattr(fidelity, "_legacy_fidelity_probabilities")
    assert not hasattr(fidelity, "_sum_stage")
    assert not hasattr(fidelity, "_transposed_parts")
    assert "_sum_stage" not in fidelity._OVERLOADS
    assert "_transposed_parts" not in fidelity._OVERLOADS
    assert not hasattr(painting_run, "robustness_choice")

    for name, sigs in fidelity._OVERLOADS.items():
        assert len(sigs) == 1, f"{name} still has {len(sigs)} redundant overloads"

    rng = np.random.default_rng(44301)
    capable = np.array([1, 0, 1, 0], dtype=np.int64)
    fidelity.track_states(capable)
    n_labels = len(capable)

    # Exercise both multi-bin and 1-bin (0-edge) components, forward and reversed, frozen ChainModel transitions.
    for n_bins in (6, 1):
        raw = rng.normal(0.0, 2.0, size=(3, n_labels * n_labels, n_bins))
        raw = 0.5 * (raw + raw.reshape(3, n_labels, n_labels, n_bins).swapaxes(1, 2).reshape(raw.shape))
        morgans = np.full(max(n_bins - 1, 0), 0.02, dtype=np.float64)
        edge_bp = np.full(max(n_bins - 1, 0), 10_000.0, dtype=np.float64)
        model = fidelity.model_for(morgans, n_labels, 2.0, 0.02, 1e-5, 0.0, edge_bp=edge_bp, mass=pb.COPY_MASS)
        assert not model.transition.flags.writeable
        assert not model.fidelity.flags.writeable

        fwd = fidelity.label_paths(raw, model, capable, reverse=False)
        rev = fidelity.label_paths(raw, model, capable, reverse=True)
        local_keys = np.broadcast_to(np.arange(n_labels, dtype=np.int32), (n_bins, n_labels)).copy()
        public_ids = np.arange(n_labels, dtype=np.int32)
        out = fidelity.release_posteriors(
            raw, model, capable, fwd, rev, public_ids, local_keys, errors=True, pairs=4
        )
        assert len(out) == 6
        assert np.all(np.isfinite(out[0])) and np.all(np.isfinite(out[1]))

    mod = "haplotype_reconstruction.science.painting.fidelity"
    declared_by_fn = {d.function: set(d.overloads) for d in declarations() if d.module == mod}
    assert set(declared_by_fn) == set(fidelity._OVERLOADS)
    for name, declared in declared_by_fn.items():
        disp = getattr(fidelity, name)
        compiled = set(disp.signatures)
        extra = compiled - declared
        assert not extra, f"Undeclared overloads compiled on fidelity.{name}: {extra}"


def test_windowed_emissions_uses_window_array_route_through_missed_likelihoods(tmp_path):
    rng = np.random.default_rng(44302)
    n_samples, n_sites, n_classes = 5, 24, 3
    gl = rng.dirichlet(np.ones(3), size=(n_samples, n_sites)).astype(np.float64)
    obs = rng.random((n_samples, n_sites)) < 0.85
    cohort = pb.flat_cohort(n_samples, n_sites)
    alt = rng.integers(0, 2, size=(n_classes, n_sites)).astype(np.float64)
    bg = np.full(n_sites, 0.5, dtype=np.float64)
    rates = np.zeros(n_sites, dtype=np.float64)
    rates[3] = 0.6
    rates[17] = -0.5
    bin_starts = np.array([0, 8, 16], dtype=np.int64)
    bin_stops = np.array([8, 16, 24], dtype=np.int64)
    win_idx = np.array([0, 1, 2], dtype=np.int64)
    sites = np.arange(n_sites, dtype=np.int64)
    cfg = PaintingParameters()

    file = CheckpointFile(tmp_path / "ev.ckpt", name="c1", kind="contig")
    publish(file, "dense", "win-id", {"gl": gl, "obs": obs})
    with open_windows(file, "dense", "win-id", ("gl", "obs")) as wins:
        assert wins is not None
        gl_win, obs_win = wins["gl"], wins["obs"]
        assert isinstance(gl_win, WindowArray)
        missed_win = MissedLikelihoods(gl_win, rates)
        missed_dense = MissedLikelihoods(gl, rates)

        gather_calls = []
        tile_calls = []
        orig_gather = missed_win.gather
        orig_tiles = missed_win.sample_tiles

        def tracked_gather(samples, cols):
            gather_calls.append((samples, len(cols)))
            return orig_gather(samples, cols)

        def tracked_tiles(samples, maximum):
            tile_calls.append((samples, maximum))
            return orig_tiles(samples, maximum)

        missed_win.gather = tracked_gather
        missed_win.sample_tiles = tracked_tiles

        raw_w, flags_w, inf_w = painting_tasks.windowed_emissions(
            missed_win,
            obs_win,
            sites,
            slice(0, n_samples),
            alt,
            bg,
            bin_starts,
            bin_stops,
            cfg,
            cohort=cohort,
            robustness_epsilon=0.01,
            site_correlation=0.05,
            sample_tile=2,
            window_index=win_idx,
        )
        raw_d, flags_d, inf_d = painting_tasks.windowed_emissions(
            missed_dense,
            obs,
            sites,
            slice(0, n_samples),
            alt,
            bg,
            bin_starts,
            bin_stops,
            cfg,
            cohort=cohort,
            robustness_epsilon=0.01,
            site_correlation=0.05,
            sample_tile=2,
            window_index=win_idx,
        )

    assert len(tile_calls) == 1, "MissedLikelihoods(WindowArray) did not enter the WindowArray sample_tiles route"
    assert len(gather_calls) > 0, "MissedLikelihoods(WindowArray) did not enter the WindowArray gather route"
    assert_array_equal(flags_w, flags_d)
    assert_array_equal(inf_w, inf_d)
    # Windowed vs dense emission arithmetic: rtol=1e-9, atol=1e-10 well above float64 ULP drift.
    assert_allclose(raw_w, raw_d, rtol=1e-9, atol=1e-10)


def test_read_state_stage_builder_respects_custom_fixed_error(tmp_path):
    store = CheckpointStore(tmp_path)
    contig = "c1"
    file = store.contig(contig)
    n_samples, n_sites = 4, 20
    counts = np.full((n_samples, n_sites, 2), 2, dtype=np.int32)
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 1000
    decisions = EvidenceDecisions(
        contig=contig,
        input_positions=positions,
        dropped={},
        site_quality=SiteQualityDecision(
            enabled=False, applied=False, reason="disabled", kept=np.ones(n_sites, dtype=bool)
        ),
        sample_quality=None,
        read_model=ReadModelDecision(
            applied=False,
            selected=None,
            fallback_reason="disabled",
            fold_observations=(0, 0),
            observations_used=0,
            high_depth_excluded=0,
        ),
    )
    ev_id = "ev-fixed-error-id"
    publish(
        file,
        "evidence",
        ev_id,
        {
            "schema": 5,
            "gl_encoding": "dense",
            "contig": contig,
            "sample_ids": [f"s{i}" for i in range(n_samples)],
            "positions": positions,
            "counts": counts,
            "decisions": to_payload(decisions),
        },
    )
    params = PaintingParameters(read_classes=5)
    params = replace(params, read_state=replace(params.read_state, detection_z=4.0))
    cohort = pb.flat_cohort(n_samples, n_sites)
    base = lambda *a, **k: None

    # 1. Without manifest or explicit fixed_error, falls back to settings.fallback_error (0.02).
    b_default = painting_read_state.stage_builder(base, file, ev_id, cohort, None, params)
    # Exact by construction: stored float constant broadcast without arithmetic.
    assert_array_equal(b_default.error_rate, np.full(n_samples, params.read_state.fallback_error))

    # 2. With sibling run.ckpt manifest specifying custom fixed_error = 0.055, reads it automatically.
    store.bind_manifest(
        "run",
        {"schema": 1, "parameters": {"evidence": {"read_model": {"fixed_error": 0.055}}}},
    )
    b_manifest = painting_read_state.stage_builder(base, file, ev_id, cohort, None, params)
    assert_array_equal(b_manifest.error_rate, np.full(n_samples, 0.055))

    # 3. Explicit fixed_error kwarg overrides both manifest and fallback_error.
    b_explicit = painting_read_state.stage_builder(base, file, ev_id, cohort, None, params, fixed_error=0.075)
    assert_array_equal(b_explicit.error_rate, np.full(n_samples, 0.075))
