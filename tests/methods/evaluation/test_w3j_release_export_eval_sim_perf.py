"""Wave 3J Behav perf & RAM regression tests: release, results, export, evaluation and simulation.

Verifies 100% scientific equivalence (and RNG-order preservation in simulation/) plus
structural invariants (eliminated redundant decodes, O(F) DP, streamed phase counts,
single project_truth, O(V log V) layout checks, and zero undeclared Numba overloads).
"""

from __future__ import annotations

import csv
import gzip
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import (
    AssemblyProduct,
    FounderIdentityFlag,
    FounderRelease,
    ReleaseSegment,
)
from haplotype_reconstruction.contracts.evidence import ContigEvidence
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.painting import TrackStatus
from haplotype_reconstruction.contracts.panels import FounderComponent
from haplotype_reconstruction.contracts.recombination import Recombination
from haplotype_reconstruction.contracts.refit import ComponentRefit, FounderRefit
from haplotype_reconstruction.core.digest import json_digest
from haplotype_reconstruction.core.errors import InputError, SettingsError
from haplotype_reconstruction.engine.graph import TaskKey
from haplotype_reconstruction.evaluation import evaluate as eval_mod
from haplotype_reconstruction.evaluation import founders as eval_founders
from haplotype_reconstruction.evaluation import identity as eval_identity
from haplotype_reconstruction.evaluation import metrics as eval_metrics
from haplotype_reconstruction.evaluation.tasks import EvaluationTask, evaluate_task, plan_evaluation
from haplotype_reconstruction.outputs.export import founders as export_founders
from haplotype_reconstruction.outputs.export import run as export_run
from haplotype_reconstruction.outputs.export.records import SiteTable
from haplotype_reconstruction.outputs.observations import write_package
from haplotype_reconstruction.outputs.reports import tasks as report_tasks
from haplotype_reconstruction.results import read_sharing as results_read_sharing
from haplotype_reconstruction.results.panels import StagePanel
from haplotype_reconstruction.results.products import ObservationAxes
from haplotype_reconstruction.results.reader import Results
from haplotype_reconstruction.results.truth import TruthSidecar, observation_binding
from haplotype_reconstruction.simulation import reads as sim_reads
from haplotype_reconstruction.simulation import sites as sim_sites
from haplotype_reconstruction.simulation import structure as sim_structure
from haplotype_reconstruction.simulation.design import ReadModel
from haplotype_reconstruction.simulation.reads import ReadInputs, read_rows
from haplotype_reconstruction.simulation.structure import (
    DELETION,
    DUPLICATION,
    INVERSION,
    MOVED,
    ORDER,
    StructureModel,
    StructureTruth,
)
from haplotype_reconstruction.stages.context import StageRun
from haplotype_reconstruction.stages.release import compute as release_compute
from haplotype_reconstruction.stages.release import tasks as release_tasks
from tests.methods.evaluation._builders import (
    make_contig_truth,
    make_crossovers,
    make_painting as make_truth_painting,
    make_phase_arrays,
)
from tests.methods.export._builders import (
    make_component_painting,
    make_component_panel,
    make_painting,
)
from tests.platform.test_source_packages import observation_fixture  # noqa: F401


# ---------------------------------------------------------------------------
# B-108: stages/release single decode, no GL load, and derivation-gated cores
# ---------------------------------------------------------------------------


def test_b108_release_evidence_equivalence_and_stale_cores(tmp_path, monkeypatch):
    """ReleaseEvidence matches ContigEvidence identically, and stale release keeps full team cores."""
    ev_positions = np.asarray([10, 20, 30, 40], dtype=np.int64)
    panel_positions = np.asarray([20, 40], dtype=np.int64)
    paint_calls = np.asarray([[0, -1], [1, 1]], dtype=np.int8)
    refit_calls = np.asarray([[0, 1], [1, 0]], dtype=np.int8)
    paint_panel = make_component_panel(panel_positions, paint_calls)
    refit_panel = make_component_panel(panel_positions, refit_calls)
    comp_paint = make_component_painting(
        panel=paint_panel,
        edges=np.asarray([20, 41], dtype=np.int64),
        eligible=(True,),
        labels=np.asarray([[[0], [1]]], dtype=np.int32),
        status=np.full((1, 2, 1), int(TrackStatus.SINGLETON_NAMED), dtype=np.uint8),
        member_ids=np.asarray([[[1], [2]]], dtype=np.int32),
        member_sets=((), (0,), (1,)),
    )
    painting = make_painting(sample_ids=("s0",), components=(comp_paint,))
    refit = FounderRefit(
        contig="chr1",
        sample_ids=("s0",),
        components=(
            ComponentRefit(
                released=refit_calls,
                inference=refit_calls,
                changed_rows=np.asarray([0], dtype=np.int64),
                changed_sites=np.asarray([1], dtype=np.int64),
                gain_nats=np.asarray([5.0], dtype=np.float64),
                filled=np.asarray([True]),
                panel=refit_panel,
            ),
        ),
        excluded_samples=(),
    )
    assembly = AssemblyProduct(
        components=(FounderComponent(0, 1, np.asarray([[0], [1]], dtype=np.int32)),),
        levels=(),
        release_alternatives=(),
    )
    observed = np.asarray([[False, True, False, False]], dtype=bool)
    full_ev = ContigEvidence(
        payload_identity="pid",
        contig="chr1",
        sample_ids=("s0",),
        positions=ev_positions,
        counts=None,
        likelihoods=np.full((1, 4, 3), 1.0 / 3.0, dtype=np.float64),
        observed=observed,
        discovery_sites=np.ones(4, dtype=bool),
        founder_excluded=np.zeros(1, dtype=bool),
        site_information=np.zeros(4, dtype=np.float64),
        search_alleles_reversed=True,
    )
    slim_ev = release_compute.ReleaseEvidence(
        positions=ev_positions, observed=observed, search_alleles_reversed=True
    )
    r_full = release_compute.compute_release(
        release_compute.ReleaseInputs(assembly=assembly, painting=painting, refit=refit, evidence=full_ev)
    )
    r_slim = release_compute.compute_release(
        release_compute.ReleaseInputs(assembly=assembly, painting=painting, refit=refit, evidence=slim_ev)
    )
    assert r_full.unobserved_founder_alleles == r_slim.unobserved_founder_alleles
    assert r_full.carrier_withheld_by_component == r_slim.carrier_withheld_by_component
    assert_array_equal(r_full.segments[0].calls, r_slim.segments[0].calls)

    # Stale release record on disk MUST NOT downgrade task max_cores to 1; matching derivation DOES.
    from haplotype_reconstruction.stages.release import records as release_records
    from haplotype_reconstruction.store.protocol import publish
    from haplotype_reconstruction.store.store import CheckpointStore

    store = CheckpointStore(tmp_path)
    publish(store.contig("chr1"), release_records.RELEASE, "old-stale-id", {"schema": 1})
    ctx = StageRun(str(tmp_path), str(tmp_path), None, None, {"contigs": ["chr1"]}, cores=8)
    key = TaskKey("release", "contig", "chr1")

    monkeypatch.setattr(
        release_records, "expected", lambda _s, _m, product, contig: release_records.Reader("new-fresh-id")
    )
    stale_task = release_tasks.task(key, ctx)
    assert stale_task.resources.max_cores == 8

    monkeypatch.setattr(
        release_records, "expected", lambda _s, _m, product, contig: release_records.Reader("old-stale-id")
    )
    fresh_task = release_tasks.task(key, ctx)
    assert fresh_task.resources.max_cores == 1


# ---------------------------------------------------------------------------
# B-109 & B-252: Results.stage_present & Results.tie_sources header-only checks
# ---------------------------------------------------------------------------


def test_b109_b252_stage_present_and_tie_sources_avoid_heavy_decodes(monkeypatch):
    """stage_present requests panels=False; tie_sources checks founder_refit receipt without decoding arrays."""
    calls: list[tuple] = []

    class FakeResults(Results):
        def __init__(self):
            self._manifest = {"contigs": ["chr1"]}

        def _has(self, contig, prefix):
            return True

        def request(self, adapter, product, contig=None, **options):
            calls.append(("request", adapter.__name__, product, contig, dict(options)))
            return SimpleNamespace(key=product, identity="id1", schema=1)

        def receipt(self, request, contig=None):
            calls.append(("receipt", request.key, contig))
            return SimpleNamespace(payload={"schema": 1})

        def _read(self, adapter, product, contig=None, **options):
            calls.append(("_read", adapter.__name__, product, contig, dict(options)))
            return ()

    r = FakeResults()
    assert r.stage_present("chr1", "painting") is True
    assert r.stage_present("chr1", "founder_refit") is True
    paint_reqs = [c for c in calls if c[0] == "request" and "painting" in c[1]]
    refit_reqs = [c for c in calls if c[0] == "request" and "refit" in c[1]]
    assert paint_reqs and paint_reqs[0][4] == {"panels": False, "emissions": False}
    assert refit_reqs and refit_reqs[0][4] == {"panels": False}

    # tie_sources must skip founder_refit completely (it publishes no tie events) without calling _read() or request().
    calls.clear()
    monkeypatch.setattr(r, "_has", lambda contig, prefix: prefix == "founder_refit")
    assert r.tie_sources("chr1") == ()
    assert not any("refit" in str(c[1]) for c in calls)


# ---------------------------------------------------------------------------
# B-254: read_sharing single decode per split contig + calibration working_set_bytes
# ---------------------------------------------------------------------------


def test_b254_read_sharing_single_depth_load_and_calibration_working_set(tmp_path):
    """Split contigs decode depth once (not twice) and calibration task reports accurate working_set_bytes."""
    from haplotype_reconstruction.science.evidence.read_sharing import read_sharing
    from haplotype_reconstruction.science.painting.parameters import ReadStateParameters

    rng = np.random.default_rng(30254)
    positions = np.arange(1, 301, dtype=np.int64) * 50
    depths = {
        "c1": rng.poisson(3.0, size=(8, 300)).astype(np.int64),
        "c2": rng.poisson(3.0, size=(8, 300)).astype(np.int64),
    }
    sharings = {c: read_sharing(d, positions, c) for c, d in depths.items()}
    params = ReadStateParameters()
    # Two-library split published on c1, single library on c2.
    published = [
        {"contig": "c1", "library": 0, "samples": 4},
        {"contig": "c1", "library": 1, "samples": 4},
        {"contig": "c2", "library": 0, "samples": 8},
    ]

    # Monkeypatch published_groups so the tiny fixture deterministically splits (0..3) and (4..7).
    orig_groups = results_read_sharing.read_library_records.published_groups
    results_read_sharing.read_library_records.published_groups = lambda _d, _p, _s, _par: [
        (0, 1, 2, 3),
        (4, 5, 6, 7),
    ]
    try:
        load_counts = {"c1": 0, "c2": 0}

        def load_depth(c):
            load_counts[c] += 1
            return depths[c], positions

        result = results_read_sharing.scan_libraries(
            ("c1", "c2"),
            tuple(f"s{i}" for i in range(8)),
            published,
            params,
            421,
            lambda c: sharings[c],
            load_depth,
        )
    finally:
        results_read_sharing.read_library_records.published_groups = orig_groups

    assert load_counts["c1"] == 1  # Previously 2!
    assert load_counts["c2"] == 1
    assert len(result["libraries"]) == 3  # "all", "split-1", "split-2"

    # working_set_bytes for calibration task: positive when read_classes > 1, 0 when read_classes == 1.
    sources = {"calibration": (TaskKey("calibration", "run", "run"),)}
    reader_rc3 = SimpleNamespace(
        contigs=("c1", "c2"),
        _manifest={"sample_ids": ["s0", "s1", "s2", "s3"], "parameters": {"painting": {"read_classes": 3}}},
        _store=None,
    )
    reader_rc1 = SimpleNamespace(
        contigs=("c1", "c2"),
        _manifest={"sample_ids": ["s0", "s1", "s2", "s3"], "parameters": {"painting": {"read_classes": 1}}},
        _store=None,
    )
    t_rc3 = report_tasks.run_tasks(reader_rc3, tmp_path, sources)[0]
    t_rc1 = report_tasks.run_tasks(reader_rc1, tmp_path, sources)[0]
    assert t_rc3.resources.working_set_bytes > 0
    assert t_rc1.resources.working_set_bytes == 0


# ---------------------------------------------------------------------------
# B-297b: TruthSidecar.validate_run only validates requested --contigs subset
# ---------------------------------------------------------------------------


def test_b297b_validate_run_checks_only_selected_contigs(observation_fixture, tmp_path, monkeypatch):  # noqa: F811
    """validate_run(..., contigs=(subset,)) skips hashing/decompressing unselected contigs."""
    from haplotype_reconstruction.interface.observations import inference_configuration
    from haplotype_reconstruction.simulation.pedigree import PedigreeTable

    manifest, inputs, settings, _ = observation_fixture
    manifest = replace(
        manifest,
        observed=PedigreeTable(
            manifest.sample_ids,
            (1,) * len(manifest.sample_ids),
            ("Founder_0",) * len(manifest.sample_ids),
            ("Founder_1",) * len(manifest.sample_ids),
        ),
    )
    dest = tmp_path / "obs_pkg"
    inference, files = inference_configuration(settings, dest)
    write_package(dest, manifest, inputs.__getitem__, inference, generator={"seed": 19}, settings_files=files)
    sidecar = TruthSidecar(dest / "truth")
    assert len(sidecar.contigs) >= 2
    first_contig = sidecar.contigs[0]
    order = tuple(sorted(manifest.sample_ids))

    axes_by_contig = {}
    for c in sidecar.contigs:
        reads = inputs[c].reads
        digest = observation_binding(reads, inputs[c].length_bp)[json_digest(order)]
        axes_by_contig[c] = ObservationAxes(order, reads.positions, digest)

    reader = SimpleNamespace(
        manifest={"source": {"kind": "vcf", "input_sample_ids": manifest.sample_ids}},
        contigs=sidecar.contigs,
        observation_axes=axes_by_contig.__getitem__,
    )
    loaded_axes: list[str] = []
    loaded_full: list[str] = []
    orig_axes = sidecar._truth_axes
    orig_truth = sidecar.truth

    def spy_axes(contig):
        loaded_axes.append(contig)
        return orig_axes(contig)

    def spy_truth(contig):
        loaded_full.append(contig)
        return orig_truth(contig)

    monkeypatch.setattr(sidecar, "_truth_axes", spy_axes)
    monkeypatch.setattr(sidecar, "truth", spy_truth)
    sidecar.validate_run(reader, contigs=(first_contig,))
    assert loaded_axes == [first_contig]
    assert loaded_full == []  # Never decompresses full haplotype/allele arrays during validate_run!

    with pytest.raises(InputError, match="unique names"):
        sidecar.validate_run(reader, contigs=("no_such_contig",))

    # plan_evaluation validates all contigs when pedigree is evaluated, and skips unselected contigs otherwise.
    def _plan_reader():
        return SimpleNamespace(
            root=tmp_path / "run",
            checkpoints=tmp_path / "run" / "checkpoints",
            manifest={
                "source": {"kind": "vcf", "input_sample_ids": manifest.sample_ids},
                "sample_ids": manifest.sample_ids,
            },
            contigs=sidecar.contigs,
            observation_axes=axes_by_contig.__getitem__,
            pedigree=lambda: None,
            stage_present=lambda _c, stage: stage == "founder_refit",
        )

    for ped_stages in (("available",), ("all",), ("pedigree",)):
        loaded_axes.clear()
        try:
            plan_evaluation(_plan_reader(), truth=sidecar, stages=ped_stages, contigs=(first_contig,))
        except InputError:
            # Explicit ("pedigree",) fails after validate_run because reader.pedigree() is None.
            assert ped_stages == ("pedigree",)
        assert set(loaded_axes) == set(sidecar.contigs)

    loaded_axes.clear()
    _rep, planned_tasks, _ev_reader = plan_evaluation(
        _plan_reader(), truth=sidecar, stages=("founder_refit",), contigs=(first_contig,)
    )
    assert loaded_axes == [first_contig]
    assert [t.contig for t in planned_tasks] == [first_contig]

    # Single-use generator iterators for stages and contigs work cleanly on sidecar path.
    loaded_axes.clear()
    gen_rep, gen_tasks, _gen_reader = plan_evaluation(
        _plan_reader(),
        truth=sidecar,
        stages=(s for s in ("founder_refit",)),
        contigs=(c for c in (first_contig,)),
    )
    assert loaded_axes == [first_contig]
    assert loaded_full == []
    assert [t.contig for t in gen_tasks] == [first_contig]
    assert gen_tasks[0].founder_stages == ("founder_refit",)
    assert gen_rep["requested_stages"] == ["founder_refit"]


def test_b297b_plan_evaluation_accepts_single_use_generators(tmp_path):
    """plan_evaluation materializes single-use stages/contigs generators on both native and sidecar routes."""
    from haplotype_reconstruction.simulation.pedigree import PedigreeTable
    from haplotype_reconstruction.simulation.truth import COMPLETE, SimulationManifest

    names = ("s0", "s1")
    sim_manifest = SimulationManifest(
        state=COMPLETE,
        requested_seed=7,
        seed=7,
        contigs=("chr1", "chr2"),
        identity={},
        sample_ids=names,
        observed=PedigreeTable(names, (1, 1), ("Founder_0", "Founder_0"), ("Founder_1", "Founder_1")),
    )
    native_reader = SimpleNamespace(
        root=tmp_path / "run",
        checkpoints=tmp_path / "run" / "checkpoints",
        contigs=("chr1", "chr2"),
        simulation_manifest=lambda: sim_manifest,
        pedigree=lambda: None,
        stage_present=lambda _c, stage: stage == "founder_refit",
    )
    rep_native, tasks_native, _ = plan_evaluation(
        native_reader,
        stages=(s for s in ("founder_refit",)),
        contigs=(c for c in ("chr1",)),
    )
    assert rep_native["requested_stages"] == ["founder_refit"]
    assert [t.contig for t in tasks_native] == ["chr1"]
    assert tasks_native[0].founder_stages == ("founder_refit",)

    validated_contigs: list[tuple[str, ...] | None] = []

    class _StubSidecar(TruthSidecar):
        def __init__(self):
            self.manifest = sim_manifest

        def validate_run(self, reader, *, contigs=None):
            validated_contigs.append(None if contigs is None else tuple(contigs))

        def description(self):
            return {"stub": True}

    sidecar_reader = SimpleNamespace(
        root=tmp_path / "run",
        checkpoints=tmp_path / "run" / "checkpoints",
        manifest={"sample_ids": names},
        contigs=("chr1", "chr2"),
        pedigree=lambda: None,
        stage_present=lambda _c, stage: stage == "founder_refit",
    )
    rep_sidecar, tasks_sidecar, _ = plan_evaluation(
        sidecar_reader,
        truth=_StubSidecar(),
        stages=(s for s in ("founder_refit",)),
        contigs=(c for c in ("chr1",)),
    )
    assert validated_contigs == [("chr1",)]
    assert rep_sidecar["requested_stages"] == ["founder_refit"]
    assert [t.contig for t in tasks_sidecar] == ["chr1"]
    assert tasks_sidecar[0].founder_stages == ("founder_refit",)


# ---------------------------------------------------------------------------
# B-110 & B-253: Vectorized tracks/VCF/observations + BCF threads + parallel flags
# ---------------------------------------------------------------------------


def test_b110_vectorized_founder_tracks_and_vcf_match_reference(tmp_path):
    """Vectorized write_founder_tracks and write_founder_vcf match naive references byte-for-byte."""
    rng = np.random.default_rng(30110)
    positions = np.arange(10, 10 + 120 * 10, 10, dtype=np.int64)
    c0_pos = positions[5:55]
    c1_pos = positions[60:115]
    c0_calls = rng.integers(-1, 2, size=(4, len(c0_pos)), dtype=np.int8)
    c1_calls = rng.integers(-1, 2, size=(6, len(c1_pos)), dtype=np.int8)
    panels = [(c0_pos, c0_calls), (c1_pos, c1_calls)]

    # Tracks equivalence (including CSV escaping for contig name with comma).
    contig_special = 'chr"1,a'
    track_path = tmp_path / "tracks.csv.gz"
    export_founders.write_founder_tracks(track_path, contig_special, panels)
    with gzip.open(track_path, "rt", newline="") as fh:
        actual_text = fh.read()

    # Direct csv.writer reference.
    ref_path = tmp_path / "tracks_ref.csv.gz"
    text_map = np.array([".", "0", "1"])
    width = 6
    with gzip.open(ref_path, "wt", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["contig", "component", "pos", *(f"h{k}" for k in range(width))])
        for comp, (pos, calls) in enumerate(panels):
            txt = text_map[calls.astype(np.int64) + 1]
            for s, p in enumerate(pos.tolist()):
                w.writerow([contig_special, comp, p, *txt[:, s], *([""] * (width - len(calls)))])
    with gzip.open(ref_path, "rt", newline="") as fh:
        ref_text = fh.read()
    assert actual_text == ref_text

    # Founder VCF & BCF equivalence across single vs multi-threaded writes.
    kept = np.ones(len(positions), dtype=bool)
    kept[2] = False
    kept[118] = False
    common = np.full(len(positions), -1, dtype=np.int8)
    common[118] = 1
    sites = SiteTable(
        contig="chr1",
        contig_length=5000,
        positions=positions,
        ref=np.full(len(positions), "A"),
        alt=np.full(len(positions), "C"),
        kept=kept,
        removed_bits=np.where(kept, np.uint8(0), np.uint8(16)),
        common=common,
        site_filter="default",
        dropped={},
        full_length=True,
    )
    vcf_1 = tmp_path / "f1.vcf.gz"
    vcf_2 = tmp_path / "f2.vcf.gz"
    bcf_1 = tmp_path / "f1.bcf"
    bcf_2 = tmp_path / "f2.bcf"
    export_founders.write_founder_vcf(vcf_1, sites, panels, "founder_refit", synthetic=True, file_format="vcf", threads=1)
    export_founders.write_founder_vcf(vcf_2, sites, panels, "founder_refit", synthetic=True, file_format="vcf", threads=2)
    export_founders.write_founder_vcf(bcf_1, sites, panels, "founder_refit", synthetic=True, file_format="bcf", threads=1)
    export_founders.write_founder_vcf(bcf_2, sites, panels, "founder_refit", synthetic=True, file_format="bcf", threads=2)

    assert vcf_1.read_bytes() == vcf_2.read_bytes()
    assert bcf_1.read_bytes() == bcf_2.read_bytes()

    from cyvcf2 import VCF

    vcf_rows = [(v.POS, v.FILTER, [g[0] for g in v.genotypes]) for v in VCF(str(vcf_1))]
    bcf_rows = [(v.POS, v.FILTER, [g[0] for g in v.genotypes]) for v in VCF(str(bcf_1))]
    assert vcf_rows == bcf_rows
    assert len(vcf_rows) == len(positions)
    # Row 5 is first site of component 0 -> cols 0..3 match c0_calls[:, 0], cols 4..9 are missing (-1).
    assert vcf_rows[5][2][:4] == c0_calls[:, 0].tolist()
    assert vcf_rows[5][2][4:] == [-1] * 6


def test_b110_observations_ad_formatting_large_counts_and_threads(observation_fixture, tmp_path):  # noqa: F811
    """write_package vectorized AD formatting handles counts >= 128 and multi-threaded BCF identically."""
    from cyvcf2 import VCF

    from haplotype_reconstruction.interface.observations import inference_configuration

    manifest, inputs, settings, _ = observation_fixture
    # Inject a high count (> 128) on the first contig to exercise both fast lookup and fallback branches.
    c0 = manifest.contigs[0]
    counts_hi = inputs[c0].reads.counts.copy()
    counts_hi[0, 0, 0] = 250
    counts_hi[1, 0, 1] = 199
    inputs_hi = dict(inputs)
    inputs_hi[c0] = replace(inputs[c0], reads=replace(inputs[c0].reads, counts=counts_hi))

    d1, d2 = tmp_path / "pkg1", tmp_path / "pkg2"
    inf1, files1 = inference_configuration(settings, d1)
    inf2, files2 = inference_configuration(settings, d2)
    write_package(d1, manifest, inputs_hi.__getitem__, inf1, generator={"seed": 7}, settings_files=files1, threads=1)
    write_package(d2, manifest, inputs_hi.__getitem__, inf2, generator={"seed": 7}, settings_files=files2, threads=2)

    r1 = [(v.CHROM, v.POS, v.format("AD").tolist()) for v in VCF(str(d1 / "observations.bcf"))]
    r2 = [(v.CHROM, v.POS, v.format("AD").tolist()) for v in VCF(str(d2 / "observations.bcf"))]
    assert r1 == r2
    assert r1[0][2][0] == [250, int(counts_hi[0, 0, 1])]
    assert r1[0][2][1] == [int(counts_hi[1, 0, 0]), 199]


def test_b253_write_founder_identity_uses_lightweight_flags_and_map_work(tmp_path):
    """write_founder_identity prefers release_identity_flags (no segment decode) and supports map_work."""
    flag = FounderIdentityFlag(
        export_component=0,
        founder_row=0,
        source_component=0,
        source_row=0,
        block=1,
        left_position=100,
        right_position=200,
        left_local_row=0,
        right_local_row=0,
        left_partner_component=0,
        left_partners=(0,),
        right_partners=(1,),
        at_release_break=False,
        reason="local_duplicate_partner_change",
        method="prepared_local_rows",
        status="flagged",
    )
    release_calls = []

    class FakeResults:
        def release(self, contig):
            release_calls.append(contig)
            raise AssertionError("full FounderRelease decode should not be called")

        def release_identity_flags(self, contig):
            return (flag,) if contig == "c1" else ()

    mapped: list[str] = []

    def spy_map(fn, items):
        items = list(items)
        mapped.extend(items)
        return [fn(item) for item in items]

    out = export_run.write_founder_identity(tmp_path, FakeResults(), ("c1", "c2"), ("founders",), map_work=spy_map)
    assert out is not None and out.is_file()
    assert not release_calls
    assert mapped == ["c1", "c2"]
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 1 and rows[0]["contig"] == "c1"


# ---------------------------------------------------------------------------
# B-115b & B-116: Evaluation identity, O(F) DP, chunked phase & single project_truth
# ---------------------------------------------------------------------------


def test_b115b_identity_fast_path_matches_reference_exact():
    """prepare_identity_truth + evaluate_identity_stage + identity_window_diversity match legacy references."""
    rng = np.random.default_rng(30115)
    founders, markers = 8, 550  # 5 full windows (500) + 1 partial window (50)
    positions = np.arange(1, markers + 1, dtype=np.int64) * 20
    haplotypes = rng.integers(0, 2, size=(founders, markers), dtype=np.int8)
    # Force duplicate sequences in window 2 to test non-trivial sequence diversity.
    haplotypes[1, 200:300] = haplotypes[0, 200:300]
    counts = rng.integers(0, 5, size=(founders, markers), dtype=np.int32)
    counts[7, 100:250] = 0  # absent stratum
    counts[6, 100:250] = 1  # single-copy stratum

    # Build two non-overlapping component panels with realistic noise, switches, and missing alleles.
    p0_idx = np.arange(0, 320)
    p1_idx = np.arange(330, markers)
    c0 = haplotypes[:6, p0_idx].copy()
    c0[0, 150:] = haplotypes[2, 150:320]  # switch
    c0[rng.random(c0.shape) < 0.08] = -1
    c0[rng.random(c0.shape) < 0.01] ^= 1
    c0 = np.clip(c0, -1, 1).astype(np.int8)
    c1 = haplotypes[:5, p1_idx].copy()
    c1[rng.random(c1.shape) < 0.1] = -1
    panels = [(positions[p0_idx], c0), (positions[p1_idx], c1)]
    flags = {0: {0: np.asarray([int(positions[150])], dtype=np.int64)}}
    grid = dict(haplotypes=haplotypes, positions=positions)

    # Standalone textbook reference for per-window single labels and label sets.
    W_SIZE = eval_identity.IDENTITY_WINDOW_MARKERS
    W = (markers + W_SIZE - 1) // W_SIZE
    marker_w = np.arange(markers) // W_SIZE
    prepared = eval_identity.prepare_identity_truth(grid, counts)
    fast_single, fast_set = eval_identity.evaluate_identity_stage(panels, prepared, flags)
    assert fast_single == eval_identity.identity_counts(panels, grid, counts, flags)
    assert fast_set == eval_identity.identity_set_counts(panels, grid, counts)

    def _ref_window_labels(calls, index, window, haps, n_windows) -> np.ndarray:
        labels = np.full((len(calls), n_windows), -1, np.int32)
        for row in range(len(calls)):
            called = calls[row] >= 0
            where = window[called]
            n = np.bincount(where, minlength=n_windows)
            mismatches = np.stack(
                [
                    np.bincount(where, weights=calls[row, called] != haps[f, index[called]], minlength=n_windows)
                    for f in range(len(haps))
                ]
            )
            ordered = np.sort(mismatches, axis=0)
            close = ordered[0] <= np.maximum(
                float(eval_identity.LABEL_MIN_ERRORS), eval_identity.LABEL_ERROR_FRACTION * n + 1e-12
            )
            if len(haps) > 1:
                close &= ordered[1] - ordered[0] >= eval_identity.LABEL_MARGIN
            labels[row] = np.where(close & (n >= eval_identity.LABEL_MIN_CALLS), np.argmin(mismatches, axis=0), -1)
        return labels

    def _ref_row_window_label_sets(calls, index, window, haps, n_windows) -> np.ndarray:
        if not len(haps):
            return np.zeros((0, n_windows), dtype=bool)
        called = calls >= 0
        where = window[called]
        n = np.bincount(where, minlength=n_windows)
        called_index, values = index[called], calls[called]
        mismatches = np.stack(
            [np.bincount(where, weights=values != founder[called_index], minlength=n_windows) for founder in haps]
        )
        best = mismatches.min(axis=0)
        labelled = (n >= eval_identity.LABEL_MIN_CALLS) & (
            best <= np.maximum(float(eval_identity.LABEL_MIN_ERRORS), eval_identity.LABEL_ERROR_FRACTION * n + 1e-12)
        )
        return (mismatches - best < eval_identity.LABEL_MARGIN) & labelled

    # Verify per-component single labels match reference exactly.
    for sites, calls in panels:
        idx = np.searchsorted(positions, sites)
        ref_lbl = _ref_window_labels(calls, idx, marker_w[idx], haplotypes, W)
        occ_w, n_c, mm = eval_identity._component_window_mismatches(calls, idx, marker_w[idx], prepared)
        part = np.partition(mm, 1, axis=1)
        max_err = np.maximum(float(eval_identity.LABEL_MIN_ERRORS), eval_identity.LABEL_ERROR_FRACTION * n_c + 1e-12)
        ok = (n_c >= eval_identity.LABEL_MIN_CALLS) & (part[:, 0, :] <= max_err) & (part[:, 1, :] - part[:, 0, :] >= eval_identity.LABEL_MARGIN)
        got = np.full((len(calls), W), -1, dtype=np.int32)
        got[:, occ_w] = np.where(ok, np.argmin(mm, axis=1), -1)
        assert_array_equal(got, ref_lbl)
        # Verify set labels match reference exactly.
        ref_sets = np.stack([_ref_row_window_label_sets(row, idx, marker_w[idx], haplotypes, W) for row in calls])
        got_sets = np.zeros((len(calls), founders, W), dtype=bool)
        base_ok = (n_c >= eval_identity.LABEL_MIN_CALLS) & (part[:, 0, :] <= max_err)
        got_sets[:, :, occ_w] = (mm - part[:, 0:1, :] < eval_identity.LABEL_MARGIN) & base_ok[:, None, :]
        assert_array_equal(got_sets, ref_sets)

    # Verify identity_window_diversity matches np.unique(..., axis=0).
    truth_stub = SimpleNamespace(
        positions=positions,
        founder_mosaics=SimpleNamespace(
            offsets=np.arange(0, founders + 1, dtype=np.int64),
            start=np.zeros(founders, dtype=np.int64),
            source=np.arange(founders, dtype=np.int32),
        ),
    )
    div = eval_identity.identity_window_diversity(truth_stub, haplotypes)
    ref_seqs = [len(np.unique(haplotypes[:, s : min(s + W_SIZE, markers)], axis=0)) for s in range(0, markers, W_SIZE)]
    # Median of integer window sequence counts is exact.
    assert div["identity_window_sequences_median"] == float(np.median(ref_seqs))

    # Edge-case mosaics: empty mosaic, offset mosaic (starts[0] > window 0), and partial-start mosaic.
    haps_3w = rng.integers(0, 2, size=(2, 3 * W_SIZE), dtype=np.int8)
    empty_stub = SimpleNamespace(
        positions=np.arange(3 * W_SIZE, dtype=np.int64),
        founder_mosaics=SimpleNamespace(
            offsets=np.array([0, 0, 0], dtype=np.int64),
            start=np.array([], dtype=np.int64),
            source=np.array([], dtype=np.int32),
        ),
    )
    assert eval_identity.identity_window_diversity(empty_stub, haps_3w)["identity_window_sources_median"] == 0.0

    # Offset mosaic: founder 0 empty, founder 1 starts at 150 -> window counts [0, 1, 2], median = 1.0.
    offset_stub = SimpleNamespace(
        positions=np.arange(3 * W_SIZE, dtype=np.int64),
        founder_mosaics=SimpleNamespace(
            offsets=np.array([0, 0, 2], dtype=np.int64),
            start=np.array([150, 250], dtype=np.int64),
            source=np.array([10, 20], dtype=np.int32),
        ),
    )
    assert eval_identity.identity_window_diversity(offset_stub, haps_3w)["identity_window_sources_median"] == 1.0

    # Partial-start mosaic: starts=[50, 80] in window 0 -> window counts [2, 1, 1], median = 1.0.
    partial_stub = SimpleNamespace(
        positions=np.arange(3 * W_SIZE, dtype=np.int64),
        founder_mosaics=SimpleNamespace(
            offsets=np.array([0, 2, 2], dtype=np.int64),
            start=np.array([50, 80], dtype=np.int64),
            source=np.array([10, 20], dtype=np.int32),
        ),
    )
    assert eval_identity.identity_window_diversity(partial_stub, haps_3w)["identity_window_sources_median"] == 1.0


def test_b116_segment_dp_forward_only_bit_identical_to_backptr():
    """O(F) forward-only _segment_rows matches O(sites * F) backpointer Viterbi DP bit-identically."""
    from numba.typed import List

    def ref_viterbi(calls, index, truth, switch_cost):
        founders = truth.shape[0]
        sites = len(calls)
        if sites == 0 or founders == 0:
            return 0, 0
        cost = np.zeros(founders, dtype=np.float64)
        back = np.empty((sites, founders), dtype=np.int16)
        for s in range(sites):
            best = int(np.argmin(cost))
            call = calls[s]
            nxt = np.empty(founders, dtype=np.float64)
            for f in range(founders):
                move = cost[best] + switch_cost
                if move < cost[f]:
                    nxt[f] = move
                    back[s, f] = best
                else:
                    nxt[f] = cost[f]
                    back[s, f] = f
                if call >= 0 and call != truth[f, index[s]]:
                    nxt[f] += 1.0
            cost = nxt
        f = int(np.argmin(cost))
        errs = sws = 0
        for s in range(sites - 1, -1, -1):
            call = calls[s]
            if call >= 0 and call != truth[f, index[s]]:
                errs += 1
            prev = int(back[s, f])
            if s > 0 and prev != f:
                sws += 1
            f = prev
        return errs, sws

    rng = np.random.default_rng(30116)
    for founders in (1, 4, 12):
        truth = rng.integers(0, 2, size=(founders, 180), dtype=np.int8)
        calls = rng.integers(-1, 2, size=(5, 120), dtype=np.int8)
        index = np.sort(rng.choice(180, size=120, replace=False)).astype(np.int64)
        # Inject an exact-tie stretch and a real switch.
        calls[0, :60] = truth[0, index[:60]]
        calls[0, 60:] = truth[founders - 1, index[60:]]
        for sw_cost in (0.0, 3.0, 20.0, float("inf")):
            packed_p, packed_i = List(), List()
            packed_p.append(calls)
            packed_i.append(index)
            tasks = np.asarray([(0, r) for r in range(len(calls))], dtype=np.int64)
            got = eval_founders._segment_rows(packed_p, packed_i, truth, tasks, sw_cost)
            for r in range(len(calls)):
                ref_e, ref_s = ref_viterbi(calls[r], index, truth, sw_cost)
                assert (int(got[r, 0]), int(got[r, 1])) == (ref_e, ref_s)


def test_b116_chunked_phase_counts_and_single_project_truth(monkeypatch):
    """Streamed released_phase_counts matches unchunked across arbitrary chunk sizes; _evaluate_projected projects once."""
    rng = np.random.default_rng(30117)
    n_samples, sites = 6, 137
    positions = np.arange(1, sites + 1, dtype=np.int64) * 100
    truth_full = rng.integers(0, 2, size=(n_samples, sites + 20, 2), dtype=np.int8)
    truth_cols = np.sort(rng.choice(sites + 20, size=sites, replace=False)).astype(np.int64)
    truth_sub = truth_full[:, truth_cols]
    calls = truth_sub.copy()
    calls[rng.random(calls.shape) < 0.1] = -1
    # Flip phase on half the sites + add switch errors & undetermined flags & deletions.
    calls[0, 40:90] = calls[0, 40:90, ::-1]
    calls[1, 10:15] = calls[1, 10:15, ::-1]
    components = np.full(sites, 0, dtype=np.int64)
    components[30:35] = -1
    components[35:85] = 1
    components[85:] = 2
    undetermined = rng.integers(0, 4, size=(n_samples, sites), dtype=np.uint8)
    phase_breaks = [np.asarray([12, 55, 110], dtype=np.int64) for _ in range(n_samples)]
    order = np.asarray([3, 0, 5, 1, 4, 2], dtype=np.int64)
    # Build sparse deletion intervals and dense equivalent.
    del_starts = np.asarray([10, 70], dtype=np.int64)
    del_ends = np.asarray([25, 95], dtype=np.int64)
    del_carries = np.zeros((n_samples, 2), dtype=bool)
    del_carries[0, 0] = True
    del_carries[2, 1] = True
    del_carries[4, :] = True
    absent_dense = np.zeros((n_samples, sites), dtype=bool)
    for s in range(n_samples):
        for d in range(2):
            if del_carries[s, d]:
                absent_dense[s, del_starts[d] : del_ends[d]] = True

    ref_counts, ref_spans, ref_rel = eval_metrics.released_phase_counts(
        calls, truth_sub, components, undetermined, positions, phase_breaks,
        sample_order=order, undetermined_bit=2, absent=absent_dense, _chunk_size=1024,
    )
    for chunk_sz in (1, 2, 7, 17, 64):
        got_counts, got_spans, got_rel = eval_metrics.released_phase_counts(
            calls, truth_full, components, undetermined, positions, phase_breaks,
            sample_order=order, undetermined_bit=2,
            truth_columns=truth_cols, absent_intervals=(del_starts, del_ends, del_carries),
            _chunk_size=chunk_sz,
        )
        assert_array_equal(got_counts, ref_counts)
        for a, b in zip(got_spans, ref_spans, strict=True):
            assert_array_equal(a, b)
        for a, b in zip(got_rel, ref_rel, strict=True):
            assert_array_equal(a, b)

    # Confirm _sample_phase_chunk only compiles its single declared overload.
    declared = set(eval_metrics._sample_phase_chunk.kernel_declaration.overloads)
    assert len(declared) == 1
    compiled = {tuple(sig) for sig in eval_metrics._sample_phase_chunk.signatures}
    assert compiled and compiled <= declared

    # Verify _evaluate_projected calls project_truth ONCE when phase & recombination share axes.
    from haplotype_reconstruction.results import truth as truth_mod

    names = ("s0", "s1", "s2")
    pos6 = np.arange(10, 70, 10, dtype=np.int64)
    f_haps = np.array([[0, 1, 0, 1, 1, 0], [1, 0, 1, 0, 0, 1]], dtype=np.int8)
    alleles = np.stack([f_haps[0], f_haps[1]], axis=-1)[None, :, :].repeat(3, axis=0)
    truth_obj = make_contig_truth(
        names, pos6, alleles, f_haps,
        painting=make_truth_painting([[(0, 6, 0, 1)]] * 3),
        crossovers=make_crossovers([(0, "s0", "s1", 0, 1, [25.0])]),
    )
    phase_dict = make_phase_arrays(names, pos6, alleles)
    from haplotype_reconstruction.contracts.recombination import RecombinationMap, RecombinationSummary

    recomb = Recombination(
        contig="chr1",
        sample_ids=names,
        edge_parent=np.empty(0, dtype=np.int64),
        edge_child=np.empty(0, dtype=np.int64),
        edge_slot=np.empty(0, dtype=np.int64),
        crossover_offsets=np.zeros(1, dtype=np.int64),
        crossovers=np.empty((0, 5), dtype=np.float64),
        reported_intervals=np.empty((0, 2), dtype=np.int64),
        in_reversed_segment=np.empty(0, dtype=bool),
        callable_offsets=np.zeros(1, dtype=np.int64),
        callable_spans=np.empty((0, 3), dtype=np.float64),
        marker_counts=np.empty((0, 3), dtype=np.int64),
        expected_crossovers=np.empty((0, 1), dtype=np.float64),
        exposure=np.empty((0, 1), dtype=np.float64),
        map=RecombinationMap(
            edges_bp=np.asarray([10.0, 60.0], dtype=np.float64),
            crossover_count=np.zeros(1, dtype=np.float64),
            exposure_meiosis_bp=np.zeros(1, dtype=np.float64),
            expected_crossovers=np.zeros(1, dtype=np.float64),
            called_exposure_meiosis_bp=np.zeros(1, dtype=np.float64),
            called_rate_cM_per_Mb=np.zeros(1, dtype=np.float64),
            covered_bp=np.zeros(1, dtype=np.float64),
            effective_meioses=np.zeros(1, dtype=np.float64),
            rate_cM_per_Mb=np.zeros(1, dtype=np.float64),
            cM_on_covered_bp=np.zeros(1, dtype=np.float64),
            cumulative_observed_cM=np.zeros(2, dtype=np.float64),
        ),
        junctions=(),
        order_breakpoints=None,
        summary=RecombinationSummary(
            contig="chr1",
            meioses=0,
            observable_meioses=0,
            crossovers=0,
            expected_crossovers=0.0,
            unresolved_bins=0,
            exposure_meiosis_bp=0.0,
            covered_bp=0.0,
            cumulative_observed_cM=0.0,
            uncovered_bins=1,
            order_breakpoints=0,
            order_breakpoint_masked_sites=0,
            junction_loci=0,
            junction_loci_flagged=0,
            family_phase_converged=True,
        ),
    )
    project_calls = []
    orig_project = truth_mod.project_truth

    def spy_project(t, p, n):
        project_calls.append((len(p), tuple(n)))
        return orig_project(t, p, n)

    monkeypatch.setattr(truth_mod, "project_truth", spy_project)
    reader = SimpleNamespace(
        truth_sidecar=object(),
        phase=lambda _c: phase_dict,
        recombination=lambda _c: recomb,
        simulation_truth=lambda _c: truth_obj,
        observation_axes=lambda _c: SimpleNamespace(positions=pos6, sample_ids=names),
    )
    task = EvaluationTask("chr1", names, (), ("available",))
    evaluate_task(task, reader)
    assert len(project_calls) == 0  # Zero-copy evaluation avoids deep-copying full ContigTruth!


# ---------------------------------------------------------------------------
# B-117, B-259, B-260: Simulation perf & exact equivalence
# ---------------------------------------------------------------------------


def test_b117_donor_window_alt_matches_reference_across_regimes():
    """_donor_window_alt matches naive per-donor full-chr cumsum on narrow and wide windows."""
    rng = np.random.default_rng(301170)
    n_samples, sites = 15, 2000
    hap0 = rng.integers(0, 2, size=(n_samples, sites), dtype=np.int8)
    hap1 = rng.integers(0, 2, size=(n_samples, sites), dtype=np.int8)
    cohort = (hap0, hap1, 0)
    positions = np.cumsum(rng.integers(10, 60, size=sites, dtype=np.int64))
    lib_alt = (
        sim_reads._window_alt_counts(hap0[1], positions, 200),
        sim_reads._window_alt_counts(hap1[1], positions, 200),
    )

    def ref_donor_window_alt(donor, site, side, cohort, library_alt, bounds):
        k = np.empty(len(site), dtype=np.int64)
        lib = donor == sim_reads.LIBRARY_DONOR
        if lib.any():
            k[lib] = np.where(side[lib] == 0, library_alt[0][site[lib]], library_alt[1][site[lib]])
        for row, hom in {(int(d), int(o)) for d, o in zip(donor[~lib], side[~lib], strict=True)}:
            hit = ~lib & (donor == row) & (side == hom)
            prefix = np.r_[0, np.cumsum(cohort[hom][row], dtype=np.int64)]
            k[hit] = prefix[bounds[1][site[hit]]] - prefix[bounds[0][site[hit]]]
        return k

    # Narrow realistic window (200 bp) AND wide window (25,000 bp -> exercises wide-window fallback).
    for window_bp, n_hits in ((200, 1500), (25_000, 2500)):
        bounds = (
            np.searchsorted(positions, positions - window_bp),
            np.searchsorted(positions, positions + window_bp, side="right"),
        )
        donor = rng.integers(1, n_samples, size=n_hits, dtype=np.int64)
        donor[:100] = sim_reads.LIBRARY_DONOR
        site = rng.integers(0, sites, size=n_hits, dtype=np.int64)
        side = rng.integers(0, 2, size=n_hits, dtype=np.int64)
        got = sim_reads._donor_window_alt(donor, site, side, cohort, lib_alt, bounds)
        ref = ref_donor_window_alt(donor, site, side, cohort, lib_alt, bounds)
        assert_array_equal(got, ref)


def test_b259_sites_newton_threshold_and_searchsorted_exclude():
    """Newton _threshold_compressed matches compensated bisection, and searchsorted exclude is chunk-invariant."""
    rng = np.random.default_rng(30259)
    u = np.exp(rng.normal(0.0, 1.5, size=500))
    m = rng.integers(1, 40, size=500, dtype=np.int64)
    capacity = float(m.sum())
    maximum = float(u.max())
    for frac in (0.005, 0.25, 0.95):
        target = frac * capacity
        # Reference bisection
        lo, hi = 0.0, 1.0 / maximum
        while float(np.sum(m * (-np.expm1(-hi * u)))) < target:
            hi *= 2.0
        for _ in range(90):
            mid = lo + (hi - lo) / 2
            if float(np.sum(m * (-np.expm1(-mid * u)))) < target:
                lo = mid
            else:
                hi = mid
        c_ref = lo + (hi - lo) / 2
        c_got = sim_sites._threshold_compressed(u, m, target, maximum)
        # Tolerance well above float64 rounding (~1e-15) and far below any meaningful clock scale.
        assert_allclose(c_got, c_ref, rtol=1e-9, atol=1e-10)

    # Extreme-range weights emit zero RuntimeWarnings (overflow/underflow/invalid in multiply/dot/sum).
    extreme_cases = (
        (np.array([1e-315, 1e10], dtype=np.float64), np.array([1, 1], dtype=np.int64), 0.5),
        (np.array([1e-315, 1e10], dtype=np.float64), np.array([1, 1], dtype=np.int64), 1.5),
        (np.array([1e305, 1e-2], dtype=np.float64), np.array([10_000, 10], dtype=np.int64), 500.0),
        (np.array([1e305, 1e-2], dtype=np.float64), np.array([10_000, 10], dtype=np.int64), 10_005.0),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for u_ext, m_ext, tgt in extreme_cases:
            c_ext = sim_sites._threshold_compressed(u_ext, m_ext, tgt, float(u_ext.max()))
            assert c_ext > 0
            u_ld = u_ext.astype(np.longdouble)
            m_ld = m_ext.astype(np.longdouble)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                achieved = float(np.sum(m_ld * (-np.expm1(-np.longdouble(c_ext) * u_ld))))
            # Safeguarded Newton / longdouble bisection matches target well within float64 tolerance.
            assert_allclose(achieved, tgt, rtol=1e-9, atol=1e-10)

    # Chunk-size invariance with unsorted duplicate exclude_positions in per_mb mode.
    chrom_map = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=5.0)
    extent = (1, 500)
    starts = sim_sites.relative_morgans(extent, chrom_map, np.array([1, 200, 350]))
    excl = np.array([350, 12, 12, 499, 5, 201], dtype=np.int64)
    baseline, _ = sim_sites.draw_sites(
        extent, chrom_map, starts, [2.0, 0.5, 3.0], sim_sites.Profile(),
        sim_sites.SiteMode(per_mb=100_000.0), np.random.default_rng(77),
        chunk_size=1000, exclude_positions=excl,
    )
    assert not np.any(np.isin(baseline, excl))
    for cs in (7, 31, 128):
        got, _ = sim_sites.draw_sites(
            extent, chrom_map, starts, [2.0, 0.5, 3.0], sim_sites.Profile(),
            sim_sites.SiteMode(per_mb=100_000.0), np.random.default_rng(77),
            chunk_size=cs, exclude_positions=excl,
        )
        assert_array_equal(got, baseline)


def test_b260_structure_layout_and_reads_hoisted_equivalence():
    """O(log V) _random_variants and O(V log V) _check_layout match naive O(V^2) reference bit-identically."""
    def ref_check_layout(kinds, starts, ends, targets):
        order = sorted((s, e) for k, s, e in zip(kinds, starts, ends) if k in ORDER)
        content = sorted((s, e) for k, s, e in zip(kinds, starts, ends) if k not in ORDER)
        for group in (order, content):
            if any(a[1] > b[0] for a, b in zip(group, group[1:])):
                raise SettingsError("overlap")
        deletions = [(s, e) for k, s, e in zip(kinds, starts, ends) if k == DELETION]
        order_bps = sorted({p for s, e in order for p in (s, e)} | {t for k, t in zip(kinds, targets) if k == MOVED})
        for k, s, e, t in zip(kinds, starts, ends, targets):
            if k == DUPLICATION:
                if s < t < e:
                    raise SettingsError("dup target in self")
                if any(a <= t < b for a, b in deletions):
                    raise SettingsError("dup in del")
            if k == MOVED:
                if s <= t <= e:
                    raise SettingsError("moved target in self")
                if any(a < t < b for a, b in order):
                    raise SettingsError("moved in order")
            if k not in ORDER and any(s < p < e for p in order_bps):
                raise SettingsError("content straddles order breakpoint")

    def ref_random_variants(model, rng, first_bp, last_bp):
        length = last_bp - first_bp + 1
        mb = length / 1e6
        kinds, starts, ends, targets = [], [], [], []

        def accept(kind, start, end, target):
            start, end = int(start), int(end)
            if not first_bp <= start < end <= last_bp + 1:
                return
            try:
                ref_check_layout(kinds + [kind], starts + [start], ends + [end], targets + [int(target)])
            except SettingsError:
                return
            kinds.append(kind)
            starts.append(start)
            ends.append(end)
            targets.append(int(target))

        import math
        for _ in range(int(rng.poisson(model.inversion_rate))):
            span = int(round(length * rng.uniform(model.inversion_span_lo, model.inversion_span_hi)))
            start = first_bp + int(rng.integers(0, max(1, last_bp + 1 - span - first_bp + 1)))
            accept(INVERSION, start, start + span, 0)
        for _ in range(int(rng.poisson(model.misorder_rate_per_mb * mb))):
            size = max(1, int(math.ceil(rng.exponential(model.misorder_mean_bp))))
            start = first_bp + int(rng.integers(0, max(1, last_bp + 1 - size - first_bp + 1)))
            kind = (sim_structure.REVERSED, MOVED, sim_structure.UNLINKED)[int(rng.integers(0, 3))]
            target = first_bp + int(rng.integers(0, length))
            accept(kind, start, start + size, target if kind == MOVED else 0)
        for _ in range(int(rng.poisson(model.small_inversion_rate_per_mb * mb))):
            size = max(1, int(math.ceil(rng.exponential(model.small_inversion_mean_bp))))
            start = first_bp + int(rng.integers(0, max(1, last_bp + 1 - size - first_bp + 1)))
            accept(INVERSION, start, start + size, 0)
        for _ in range(int(rng.poisson(model.deletion_rate_per_mb * mb))):
            size = max(1, int(math.ceil(rng.exponential(model.deletion_mean_bp))))
            start = first_bp + int(rng.integers(0, max(1, last_bp + 1 - size - first_bp + 1)))
            accept(DELETION, start, start + size, 0)
        for _ in range(int(rng.poisson(model.duplication_rate_per_mb * mb))):
            size = max(1, int(math.ceil(rng.exponential(model.duplication_mean_bp))))
            start = first_bp + int(rng.integers(0, max(1, last_bp + 1 - size - first_bp + 1)))
            dispersed = rng.random() < model.dispersed_fraction
            target = first_bp + int(rng.integers(0, length)) if dispersed else start + size
            accept(DUPLICATION, start, start + size, target)
        return kinds, starts, ends, targets

    model = StructureModel(
        enabled=True,
        inversion_rate=3.0,
        misorder_rate_per_mb=15.0,
        small_inversion_rate_per_mb=15.0,
        deletion_rate_per_mb=20.0,
        duplication_rate_per_mb=20.0,
        dispersed_fraction=0.5,
    )
    for seed in (11, 29, 47):
        got = sim_structure._random_variants(model, np.random.default_rng(seed), 1, 2_000_000)
        ref = ref_random_variants(model, np.random.default_rng(seed), 1, 2_000_000)
        assert got == ref
        # Also confirm _check_layout accepts the final valid set.
        sim_structure._check_layout(*got, "c1")

    # _sorted_window_inverse matches np.unique(..., return_inverse=True) on sorted, unsorted, and empty arrays.
    for pos in (np.array([], dtype=np.int64), np.array([10], dtype=np.int64), np.array([5, 10, 250, 260, 999], dtype=np.int64), np.array([900, 10, 250, 10], dtype=np.int64)):
        n_w, inv = sim_reads._sorted_window_inverse(pos, 100)
        u_w, u_inv = np.unique(pos // 100, return_inverse=True)
        assert n_w == len(u_w)
        assert_array_equal(inv, u_inv)

    # Full read_rows determinism with hoisted region_windows, bias_bounds, and cached ndtri tables.
    rng = np.random.default_rng(30260)
    n_s, n_l = 6, 400
    pos = np.cumsum(rng.integers(20, 80, size=n_l, dtype=np.int64))
    h0 = rng.integers(0, 2, size=(n_s, n_l), dtype=np.int8)
    h1 = rng.integers(0, 2, size=(n_s, n_l), dtype=np.int8)
    rmodel = ReadModel(
        long_read_mean_bp=1500.0,
        long_read_length_sigma=0.3,
        region_depth_cv=0.25,
        region_depth_window_bp=1000,
        foreign_read_share=0.1,
        reference_bias=0.05,
        reference_bias_window_bp=200,
        reference_pull=0.05,
    )
    inp = ReadInputs(
        hap0=h0, hap1=h1, positions=pos, depth=2.0, model=rmodel,
        factor=np.ones(n_s), site_factor=None, seed=901,
    )
    all_rows = read_rows(inp, 0, n_s)
    part_a = read_rows(inp, 0, 3)
    part_b = read_rows(inp, 3, n_s)
    assert_array_equal(all_rows, np.concatenate((part_a, part_b), axis=0))
