"""Wave 2E regression tests: orphans, dead kernels, relict fields, and scattered constants cleanup.

Covers:
- B-269: science/painting/contamination.py CONTAMINATION_GOLDEN_STEPS = 40 distinct from painting/parameters.py GOLDEN_STEPS = 60
- B-270: stages/painting/contamination.py exports both corrected_evidence and corrected_evidence_with_rows in __all__
- B-271: outputs/reports/painting.py reuses contracts/painting.py segment_rows and drops orphaned docstring
- B-275: science/shared/copying_model.py imports shared kernel constants from science/shared/parameters.py (no upward selection import)
- B-279 / B-282 / B-283 / B-286: orphan module deletion, dead kernel deletion, Ahead 5-field cleanup, WindowWorkState dead method deletion & None safety, final.py unreachable branch removal
- B-292: science/phase/inputs.py dead dbp removal, site_error.py deduplicated hom_log_likelihood, PhaseParameters site_error_* validation
- B-297: outputs/reports/pedigree.py dead DroppedMembers and COLLECTION_COLUMNS['sibling_guard'] branch removal
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numba import types as nb_types

from haplotype_reconstruction.contracts.assembly import AssemblyProduct, JoinedLevel, LevelRecord
from haplotype_reconstruction.contracts.painting import segment_rows as contracts_segment_rows
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.engine.graph import TaskKey
from haplotype_reconstruction.outputs.reports import painting as painting_report
from haplotype_reconstruction.outputs.reports import pedigree as pedigree_report
from haplotype_reconstruction.science.assembly.parameters import AssemblyParameters
from haplotype_reconstruction.science.assembly.refinement import acceptance, checkpoints, messages
from haplotype_reconstruction.science.assembly.refinement.work_limit import WindowWorkLimit, WindowWorkState
from haplotype_reconstruction.science.assembly.run import Role
from haplotype_reconstruction.science.discovery.fixed_k import assign as fixed_k_assign
from haplotype_reconstruction.science.evidence.read_model import calibrate as read_model_calibrate
from haplotype_reconstruction.science.painting import contamination as painting_contamination
from haplotype_reconstruction.science.painting import parameters as painting_parameters
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from haplotype_reconstruction.science.selection import parameters as selection_parameters
from haplotype_reconstruction.science.shared import copying_model
from haplotype_reconstruction.science.shared import parameters as shared_parameters
from haplotype_reconstruction.simulation import genealogy
from haplotype_reconstruction.stages.assembly import final as assembly_final
from haplotype_reconstruction.stages.painting import contamination as contamination_stage

REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# Orphan modules & dead kernels removed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "relpath, modname",
    [
        ("haplotype_reconstruction/simulation/example.py", "haplotype_reconstruction.simulation.example"),
        ("haplotype_reconstruction/science/evidence/blocks.py", "haplotype_reconstruction.science.evidence.blocks"),
        (
            "haplotype_reconstruction/science/assembly/join/inputs.py",
            "haplotype_reconstruction.science.assembly.join.inputs",
        ),
    ],
)
def test_orphan_modules_deleted(relpath: str, modname: str):
    assert not (REPO_ROOT / relpath).exists()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(modname)


def test_dead_kernels_removed_from_genealogy_assign_and_calibrate():
    assert not hasattr(genealogy, "_separating_masses")
    assert not hasattr(genealogy, "_reattach")
    assert not hasattr(fixed_k_assign, "haplotype_patterns")
    assert "haplotype_patterns" not in fixed_k_assign.__all__
    assert not hasattr(read_model_calibrate, "maximum_depth")
    assert "maximum_depth" not in read_model_calibrate.__all__


# ---------------------------------------------------------------------------
# B-269 & B-270: contamination constants & __all__
# ---------------------------------------------------------------------------


def test_b269_contamination_golden_steps_distinct_from_painting_parameters():
    assert painting_contamination.CONTAMINATION_GOLDEN_STEPS == 40
    assert not hasattr(painting_contamination, "GOLDEN_STEPS")
    assert painting_parameters.GOLDEN_STEPS == 60


def test_b270_stages_painting_contamination_exports_both_correction_helpers():
    assert "corrected_evidence" in contamination_stage.__all__
    assert "corrected_evidence_with_rows" in contamination_stage.__all__
    for name in contamination_stage.__all__:
        assert hasattr(contamination_stage, name), name


# ---------------------------------------------------------------------------
# B-275: copying_model layer cleanliness (no upward science.selection import)
# ---------------------------------------------------------------------------


def test_b275_copying_model_has_no_upward_selection_import():
    path = REPO_ROOT / "haplotype_reconstruction/science/shared/copying_model.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "selection" not in alias.name, alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "selection" not in mod, mod

    constants = (
        "CHAIN_LOW",
        "CHAIN_HIGH",
        "LOG_RATIO_NEAR",
        "LANE_WIDTH",
        "LANE_ALIGN",
        "LANE_MIN_WIDTH",
        "RELEASE_SAMPLE_BATCH",
        "COMBINE_TILE",
    )
    for name in constants:
        assert name in shared_parameters.__all__
        assert getattr(shared_parameters, name) == getattr(selection_parameters, name)
        assert getattr(copying_model, name) == getattr(shared_parameters, name)


# ---------------------------------------------------------------------------
# B-292: PhaseParameters site_error_* validation & site_error / inputs cleanup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"site_error_rates": ()},
        {"site_error_rates": (0.0,)},
        {"site_error_rates": (-1e-3,)},
        {"site_error_rates": (0.5,)},
        {"site_error_rates": (0.75,)},
        {"site_error_rates": (float("nan"),)},
        {"site_error_rates": (float("inf"),)},
        {"site_error_rates": (0.01, 0.5)},
        {"site_error_bic_penalty": -0.1},
        {"site_error_bic_penalty": float("nan")},
        {"site_error_bic_penalty": float("inf")},
        {"site_error_direction_posterior": 0.49},
        {"site_error_direction_posterior": 0.0},
        {"site_error_direction_posterior": 1.0},
        {"site_error_direction_posterior": 1.5},
        {"site_error_direction_posterior": float("nan")},
        {"site_error_direction_posterior": float("inf")},
    ],
)
def test_b292_phase_parameters_rejects_invalid_site_error_settings(kwargs):
    with pytest.raises(SettingsError):
        PhaseParameters(**kwargs)


def test_b292_phase_parameters_accepts_valid_site_error_boundaries():
    default = PhaseParameters()
    assert default.site_error_direction_posterior == 0.5
    custom = PhaseParameters(
        site_error_rates=(1e-4, 0.25),
        site_error_bic_penalty=0.0,
        site_error_direction_posterior=0.5,
    )
    assert custom.site_error_bic_penalty == 0.0
    assert PhaseParameters(site_error_direction_posterior=0.95).site_error_direction_posterior == 0.95


# ---------------------------------------------------------------------------
# work_limit.py dead methods removed & None safety
# ---------------------------------------------------------------------------


def test_work_limit_dead_methods_removed_and_none_safe():
    state = WindowWorkState(source_start=4)
    for removed in ("finish", "physical_snapshot", "receipt_snapshot", "attach"):
        assert not hasattr(state, removed), removed

    # None-safe when _bound is None: empty, with planned+reused receipts, and after abort().
    state.check(None)
    domains, counters = state.snapshot()
    assert domains == ()
    assert counters.window_work_limits == 0
    assert state.stop_record() is None

    ordinals = state.bind((0, 0, 0), [0])
    state.check(ordinals[0])
    state.reused(ordinals[0])
    domains, counters = state.snapshot()
    assert domains == () and counters.window_work_calls == 0
    assert state.stop_record() is None

    # finish_bound with ordinal=None on a stopped template sets _bound and yields a clean WindowStop.
    panel = np.zeros((2, 2), dtype=np.int64)
    diag = {
        "status": "work_limit",
        "account_scope": "template",
        "work_limit": True,
        "work_phase": 0,
        "work_retries": 0,
        "work_discarded": 1,
        "work_budget": 10,
        "work_used": 10,
        "phase_work": (10,),
        "work_quantum": 1,
        "work_used_units": 10,
        "phase_work_units": (10,),
        "work_coefficient": 1,
        "work_shape": {"samples": 4, "units": 2, "bins": 2, "founders": 2, "alphabet": 2, "height": 1},
    }
    solved = [(0, None, diag), (1, None, diag)]
    with pytest.raises(WindowWorkLimit):
        state.finish_bound(None, solved, panel, "fine", [(0, 1), (1, 2)], [2, 2], None, False)

    stop = state.stop_record()
    assert stop is not None
    assert stop.first is not None
    assert stop.work.window_work_limits == 1

    # After abort(), check(None) fails fast with WindowWorkLimit rather than TypeError.
    aborted = WindowWorkState()
    aborted.abort()
    with pytest.raises(WindowWorkLimit):
        aborted.check(None)
    assert aborted.stop_record() is None


# ---------------------------------------------------------------------------
# Refinement Ahead 5-field cleanup & messages forward_boundaries / forward_boundaries_lex
# ---------------------------------------------------------------------------


def test_refinement_ahead_has_five_fields_and_matching_overloads():
    assert acceptance.Ahead._fields == ("ok", "start", "valid", "values", "counts")
    for name in ("_forward_to", "_truncate_ahead", "_score_items", "_uncredited_switches", "pass_chunk"):
        fn = getattr(acceptance, name)
        overloads = fn.kernel_declaration.overloads
        assert overloads, name
        for sig in overloads:
            for arg in sig:
                if isinstance(arg, nb_types.NamedTuple) and arg.instance_class is acceptance.Ahead:
                    assert len(arg.types) == 5 and len(arg.fields) == 5, (name, arg)
    assert "forward_boundaries" in messages.__all__
    assert "forward_boundaries_lex" in messages.__all__
    assert not hasattr(messages, "forward_chain")
    assert hasattr(checkpoints, "read")


# ---------------------------------------------------------------------------
# B-271 & B-297: report deduplication & dead pedigree collection branches
# ---------------------------------------------------------------------------


def test_b271_painting_report_reuses_contracts_segment_rows_and_drops_orphan_docstring():
    assert painting_report.segment_rows is contracts_segment_rows
    src = (REPO_ROOT / "haplotype_reconstruction/outputs/reports/painting.py").read_text()
    assert "robustness_epsilon: candidate genotype-outlier mass" not in src


def test_b297_pedigree_report_removes_dead_dropped_members_and_collection_guard_branches():
    sentinel = [(0, "reason")]
    # DroppedMembers branch was removed; unknown column passes through unchanged.
    assert pedigree_report._value("DroppedMembers", sentinel, ("s0",), "sibling_guard") is sentinel
    assert "sibling_guard" not in pedigree_report.COLLECTION_COLUMNS
    # Live sibling_guard table rendering columns remain intact.
    assert "sibling_guard" in pedigree_report.COLUMNS


# ---------------------------------------------------------------------------
# stages/assembly/final.py context stop return & clean imports
# ---------------------------------------------------------------------------


def test_assembly_final_context_stop_returns_product_directly():
    session = assembly_final.AssemblySession(
        inputs=SimpleNamespace(),
        parameters=AssemblyParameters(),
        role=Role.CONTEXT,
        levels=1,
        records=None,
        ties=TieSettings(),
        parent=TaskKey("assembly", "l1", "chr1"),
        max_cores=1,
    )
    state = assembly_final.HierarchyState(prepared=("p0",), components=("c0",), level=1)
    level_rec = LevelRecord(
        level=1,
        batch_size=4,
        components_before=1,
        components_after=1,
        stop_reason="context_level_cap",
        plan=(),
        joins=(),
        log_likelihoods=(),
        reused_joins=0,
        boundary_joint=(),
    )
    joined = JoinedLevel(components=("c0",), record=level_rec, release_alternatives=())
    product = assembly_final.finish_level(session, state, joined, None)
    assert isinstance(product, AssemblyProduct)
    assert product.components == ("c0",)
    assert product.levels == (level_rec,)


def test_all_w2e_modules_import_cleanly():
    for module in (
        "haplotype_reconstruction.simulation.genealogy",
        "haplotype_reconstruction.science.discovery.fixed_k.assign",
        "haplotype_reconstruction.science.evidence.read_model.calibrate",
        "haplotype_reconstruction.science.assembly.refinement.messages",
        "haplotype_reconstruction.science.assembly.refinement.acceptance",
        "haplotype_reconstruction.science.assembly.refinement.work_limit",
        "haplotype_reconstruction.stages.assembly.final",
        "haplotype_reconstruction.science.painting.contamination",
        "haplotype_reconstruction.science.shared.parameters",
        "haplotype_reconstruction.science.shared.copying_model",
        "haplotype_reconstruction.science.phase.inputs",
        "haplotype_reconstruction.science.phase.site_error",
        "haplotype_reconstruction.science.phase.parameters",
        "haplotype_reconstruction.outputs.reports.painting",
        "haplotype_reconstruction.outputs.reports.pedigree",
        "haplotype_reconstruction.stages.painting.contamination",
    ):
        assert importlib.import_module(module) is not None
