"""Wave 5 W5-10 regression tests for B-272, B-279, B-269, and residual B-120 cleanup."""

from __future__ import annotations

import dataclasses
import inspect

import numpy as np
import pytest

from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.discovery import api as discovery_api
from haplotype_reconstruction.science.discovery import parameters as discovery_parameters
from haplotype_reconstruction.science.discovery import search as discovery_search
from haplotype_reconstruction.science.evidence import parameters as evidence_parameters
from haplotype_reconstruction.science.evidence import read_sharing, read_sharing_tail
from haplotype_reconstruction.science.evidence.read_model import calibrate as read_model_calibrate
from haplotype_reconstruction.science.painting import contamination as painting_contamination
from haplotype_reconstruction.science.painting import observation_fit
from haplotype_reconstruction.science.painting import parameters as painting_parameters
from haplotype_reconstruction.science.shared import calibration as shared_calibration
from haplotype_reconstruction.science.shared import parameters as shared_parameters
from haplotype_reconstruction.simulation.design import ReadModel, SimulationConfig, SimulationDesign, SourceSpec
from haplotype_reconstruction.stages.evidence import records as evidence_records
from haplotype_reconstruction.stages.inputs.simulation import SimulationSource
from haplotype_reconstruction.store.store import CheckpointStore
from tests.methods.simulation._builders import template


# ---------------------------------------------------------------------------
# B-272: evidence cleanup (load_arrays nthreads, materialise contigs, calibrate)
# ---------------------------------------------------------------------------


def test_b272_load_arrays_drops_dead_nthreads_parameter():
    sig = inspect.signature(evidence_records.load_arrays)
    assert "nthreads" not in sig.parameters
    assert set(sig.parameters) == {"file", "names", "expected_identity", "out"}


def test_b272_calibrate_cleanup_in_place():
    assert not hasattr(read_model_calibrate, "maximum_depth")
    assert "maximum_depth" not in read_model_calibrate.__all__
    gain, err, z, accepted = read_model_calibrate._step(
        np.array([-1.5, -1.5], dtype=np.float64),
        evidence_parameters.EvidenceParameters().read_model,
    )
    assert gain == -3.0
    assert err == 0.0
    assert z == float("-inf")
    assert accepted is False


def test_b272_simulation_materialise_rejects_unknown_and_partial_contigs(tmp_path):
    tpl_dir = tmp_path / "templates"
    tpl_dir.mkdir()
    for i, contig in enumerate(("c1", "c2")):
        tpl = template(10 + i, haplotypes=4, sites=30)
        np.savez(tpl_dir / f"{contig}.npz", positions=tpl.positions, alleles=tpl.alleles)

    cfg = SimulationConfig(
        ("c1", "c2"),
        seed=17,
        cohorts=(4,),
        depth=3.0,
        reads=ReadModel(),
        design=SimulationDesign(),
        source=SourceSpec(file=tpl_dir),
    )
    source = SimulationSource(cfg)
    store = CheckpointStore(tmp_path / "store")

    with pytest.raises(InputError, match="not in the simulation"):
        source.materialise(store, contigs=("c1", "missing"))

    with pytest.raises(InputError, match="missing"):
        source.materialise(store, contigs=("c1",))


# ---------------------------------------------------------------------------
# B-279: discovery cleanup (SIGMOID_SATURATION, SearchSummary, contextual_omissions)
# ---------------------------------------------------------------------------


def test_b279_dead_sigmoid_saturation_removed_and_live_exports_preserved():
    assert not hasattr(discovery_parameters, "SIGMOID_SATURATION")
    assert "SIGMOID_SATURATION" not in discovery_parameters.__all__
    # Live exports retained intact (api.py & production callers).
    assert hasattr(discovery_parameters, "SET_COUNT_ROUNDING_FLOOR")
    assert "log_haplotype_set_count" in discovery_api.__all__
    assert "block_bin_reset" in discovery_api.__all__


def test_b279_search_summary_drops_unpopulated_fields():
    field_names = {f.name for f in dataclasses.fields(discovery_search.SearchSummary)}
    for dead in ("escalated", "conventions", "wall_seconds", "cpu_seconds", "phase_seconds"):
        assert dead not in field_names, dead


def test_b279_contextual_omissions_annotates_residual_group_and_landmark_without_mutating():
    cached_residual = {
        "kind": "tie_class_at_budget",
        "cause": "residual_group_tie_class_at_budget",
        "count": 3,
        "scope": "residual component alternative size classes",
        "count_kind": "exact",
    }
    cached_ranked = {
        "kind": "ranked_truncation",
        "cause": "residual_group_ranked_truncation",
        "count": 2,
        "scope": "residual component alternative size classes",
        "count_kind": "exact",
    }
    cached_landmark = {
        "kind": "tie_class_at_budget",
        "cause": "residual_landmark_tie_class_at_budget",
        "count": 4,
        "scope": "global residuals; A=16; admitted=12",
        "count_kind": "exact",
    }
    other = {
        "kind": "tie_class_at_budget",
        "cause": "proposal_tie_class_at_budget",
        "count": 1,
        "scope": "K=2 ordinary moves",
        "count_kind": "exact",
    }
    items = [cached_residual, cached_ranked, cached_landmark, other]
    out = discovery_search.contextual_omissions(items, 3, "residual")

    assert out[0] is not cached_residual
    assert out[1] is not cached_ranked
    assert out[2] is not cached_landmark
    assert out[3] is other
    assert out[0]["scope"].endswith("; generating K=3 phase=residual")
    assert out[1]["scope"].endswith("; generating K=3 phase=residual")
    assert out[2]["scope"].endswith("; generating K=3 phase=residual")
    assert out[3]["scope"] == "K=2 ordinary moves"
    # Cached generator dicts must remain unmodified.
    assert cached_residual["scope"] == "residual component alternative size classes"
    assert cached_ranked["scope"] == "residual component alternative size classes"
    assert cached_landmark["scope"] == "global residuals; A=16; admitted=12"


# ---------------------------------------------------------------------------
# B-269: centralized single-source constants across parameters modules
# ---------------------------------------------------------------------------


def test_b269_painting_contamination_and_observation_fit_constants_centralized():
    # Active contamination refinement steps preserved at 40, distinct from copying-rate GOLDEN_STEPS = 60.
    assert painting_parameters.GOLDEN_STEPS == 60
    assert painting_parameters.CONTAMINATION_GOLDEN_STEPS == 40
    assert painting_contamination.CONTAMINATION_GOLDEN_STEPS == 40
    assert not hasattr(painting_contamination, "GOLDEN_STEPS")

    assert painting_contamination.ALPHA_GRID is painting_parameters.CONTAMINATION_ALPHA_GRID
    assert painting_contamination.ERROR_GRID is painting_parameters.CONTAMINATION_ERROR_GRID
    assert painting_contamination.Q_BINS == painting_parameters.CONTAMINATION_Q_BINS == 257
    assert painting_contamination._PROBABILITY_FLOOR == painting_parameters.CONTAMINATION_PROBABILITY_FLOOR == 1e-12
    assert painting_contamination._NORMAL_MAD_SCALE == painting_parameters.CONTAMINATION_NORMAL_MAD_SCALE == 1.4826

    for name in (
        "RATE_LIMIT",
        "RATE_FLOOR",
        "MISREAD_STARTS",
        "SANDWICH_WINDOWS_BP",
        "RATE_SCORE_TOLERANCE",
        "MATERIAL_RATE_DIFFERENCE",
        "PROFILE_NLL_RISE",
    ):
        assert name in painting_parameters.__all__
        assert getattr(observation_fit, name) == getattr(painting_parameters, name)


def test_b269_shared_calibration_constants_centralized():
    pairs = (
        ("_FLOOR", "CALIBRATION_LIKELIHOOD_FLOOR", 1e-300),
        ("_FAILURE_START", "CALIBRATION_FAILURE_START", 1e-3),
        ("_FAILURE_ITERATIONS", "CALIBRATION_FAILURE_ITERATIONS", 52),  # bounded bisection
        ("_FAILURE_TOLERANCE", "CALIBRATION_FAILURE_TOLERANCE", 1e-14),
        ("_FAILURE_BOUNDS", "CALIBRATION_FAILURE_BOUNDS", (1e-12, 0.5)),
        ("_PAVA_BISECTION_STEPS", "CALIBRATION_PAVA_BISECTION_STEPS", 52),
        ("_DEFAULT_MAX_BIN_MORGANS", "CALIBRATION_MAX_BIN_MORGANS", 0.00025),
    )
    for local_name, param_name, expected in pairs:
        assert param_name in shared_parameters.__all__
        assert getattr(shared_parameters, param_name) == expected
        assert getattr(shared_calibration, local_name) == getattr(shared_parameters, param_name)


def test_b269_evidence_read_sharing_constants_centralized():
    pairs = (
        (read_sharing, "FINE_EDGES_BP", "FINE_EDGES_BP"),
        (read_sharing, "UPPER_Z", "UPPER_Z"),
        (read_sharing, "_TILE_SITES", "READ_SHARING_TILE_SITES"),
        (read_sharing, "_RANK_TOLERANCE", "READ_SHARING_RANK_TOLERANCE"),
        (read_sharing, "_CONDITION_LIMIT", "READ_SHARING_CONDITION_LIMIT"),
        (read_sharing, "_RISK_VARIANCE_TERMS", "READ_SHARING_RISK_VARIANCE_TERMS"),
        (read_sharing_tail, "_ANCHOR_TARGET", "READ_SHARING_TAIL_ANCHOR_TARGET"),
        (read_sharing_tail, "_BLOCK_BP", "READ_SHARING_TAIL_BLOCK_BP"),
        (read_sharing_tail, "_ALPHA", "READ_SHARING_TAIL_ALPHA"),
    )
    for mod, local_name, param_name in pairs:
        assert param_name in evidence_parameters.__all__
        assert getattr(mod, local_name) == getattr(evidence_parameters, param_name)
