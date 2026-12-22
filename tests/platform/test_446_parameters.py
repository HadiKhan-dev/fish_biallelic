"""Regression tests for v4.46.0 A38-B10 shared parameter helpers and 19 science parameter modules.

Covers:
- Pure-leaf isolation of ``core.parameters`` (stdlib + ``core.errors`` only; no NumPy or higher-layer
  imports; zero rows emitted by ``docs/generate_references.parameter_catalog``).
- Exact contracts of ``state_meta``, ``state_float``, ``state_int``, ``state_bool``, ``is_finite_real``,
  ``is_int_value``, ``require_positive``, ``require_nonneg``, ``require_bounds``, ``require_int``, and
  ``require_choice`` across Python scalars, NumPy scalars, booleans, ``np.bool_``, NaN, Inf, and huge ints.
- Runtime structural parity across all 19 ``science/**/*parameters*.py`` modules (37 dataclasses, 367 fields,
  zero missing ``provenance`` or ``units``, exact ``state_meta`` fields, plain Python/NumPy scalar types on
  module-level ``UPPER_CASE`` globals for Numba, ``MODEL_SCHEMA_VERSION == 4``, payload roundtrips, and
  ``SitePosteriorParameters.vector``).
- ``__post_init__`` validation across all 15 validating parameter dataclasses (exact exception types
  ``SettingsError`` vs ``ValueError``, boundary acceptance, and rejection of invalid/NaN/bool inputs).
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import sys
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from haplotype_reconstruction.contracts.payload import from_payload, to_payload
from haplotype_reconstruction.core import parameters as cp
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.science.assembly.alleles.parameters import SitePosteriorParameters
from haplotype_reconstruction.science.assembly.parameters import (
    AssemblyParameters,
    GapRefitParameters,
    JoinParameters,
    LinkerParameters,
)
from haplotype_reconstruction.science.assembly.refinement.parameters import RefinementParameters
from haplotype_reconstruction.science.discovery.parameters import FixedKModelParameters, SearchParameters
from haplotype_reconstruction.science.observation.parameters import ObservationParameters
from haplotype_reconstruction.science.painting.parameters import PaintingParameters, ReadStateParameters
from haplotype_reconstruction.science.pedigree.budget import parameters as budget_parameters
from haplotype_reconstruction.science.pedigree.material_parameters import MaterialParameters
from haplotype_reconstruction.science.pedigree.parameters import PreparationParameters
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from haplotype_reconstruction.science.recombination.parameters import JunctionParameters, RecombinationParameters
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.shared.parameters import RELEASE_POSTERIOR
from haplotype_reconstruction.stages.assembly.join_records import JOIN_CODE_ROOTS
from haplotype_reconstruction.store.identity import dependency_closure

ROOT = Path(__file__).resolve().parents[2]
SCIENCE = ROOT / "haplotype_reconstruction/science"

# (dataclasses, fields, fields_with_provenance, fields_with_units, fields_with_role_meta)
EXPECTED_COUNTS: dict[str, tuple[int, int, int, int, int]] = {
    "science.assembly.alleles.parameters": (1, 13, 13, 13, 0),
    "science.assembly.count_rule.parameters": (1, 2, 2, 2, 2),
    "science.assembly.parameters": (4, 47, 47, 47, 20),
    "science.assembly.refinement.parameters": (1, 11, 11, 2, 2),
    "science.discovery.parameters": (6, 49, 49, 44, 0),
    "science.evidence.parameters": (2, 5, 5, 0, 0),
    "science.evidence.quality.parameters": (2, 19, 19, 9, 9),
    "science.evidence.read_model.parameters": (1, 9, 9, 0, 0),
    "science.observation.parameters": (1, 11, 11, 11, 0),
    "science.painting.parameters": (2, 66, 66, 66, 66),
    "science.pedigree.budget.parameters": (1, 22, 22, 22, 0),
    "science.pedigree.material_parameters": (1, 3, 3, 3, 0),
    "science.pedigree.parameters": (2, 4, 4, 0, 0),
    "science.phase.parameters": (1, 19, 19, 19, 0),
    "science.recombination.parameters": (2, 6, 6, 6, 0),
    "science.refit.parameters": (1, 2, 2, 2, 2),
    "science.relatedness.parameters": (2, 51, 51, 0, 0),
    "science.selection.parameters": (6, 28, 28, 28, 0),
    "science.shared.parameters": (0, 0, 0, 0, 0),
}


def test_core_parameters_is_pure_stdlib_leaf_and_excluded_from_catalog():
    path = ROOT / "haplotype_reconstruction/core/parameters.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                imports.add(node.module.split(".")[0])
            else:
                imports.add("." * node.level + (node.module or ""))
    assert imports <= {"__future__", "math", "collections", "numbers", "types", "typing", ".errors"}
    assert set(dependency_closure(("core.parameters",))) == {
        "haplotype_reconstruction",
        "haplotype_reconstruction.core",
        "haplotype_reconstruction.core.parameters",
        "haplotype_reconstruction.core.errors",
    }

    docs_dir = str(ROOT / "docs")
    if docs_dir not in sys.path:
        sys.path.insert(0, docs_dir)
    import generate_references

    catalog_modules = {row["module"] for row in generate_references.parameter_catalog()}
    assert "core.parameters" not in catalog_modules


def test_state_metadata_templates_are_immutable_and_exact():
    assert isinstance(cp.state_float, MappingProxyType)
    assert isinstance(cp.state_int, MappingProxyType)
    assert isinstance(cp.state_bool, MappingProxyType)
    assert dict(cp.state_float) == {"role": "state", "axes": (), "dtype": "float64", "stored": True}
    assert dict(cp.state_int) == {"role": "state", "axes": (), "dtype": "int64", "stored": True}
    assert dict(cp.state_bool) == {"role": "state", "axes": (), "dtype": "bool", "stored": True}
    assert cp.state_meta("int64", role="diagnostic", axes=("lag",), stored=False) == {
        "role": "diagnostic",
        "axes": ("lag",),
        "dtype": "int64",
        "stored": False,
    }
    with pytest.raises(TypeError):
        cp.state_float["dtype"] = "int32"  # type: ignore[index]


@pytest.mark.parametrize(
    ("value", "finite", "int_loose", "int_exact"),
    [
        (0, True, True, True),
        (-5, True, True, True),
        (10**400, True, True, True),
        (np.int64(7), True, True, True),
        (np.int32(-2), True, True, True),
        (3.0, True, True, False),
        (np.float64(4.0), True, True, False),
        (1.5, True, False, False),
        (np.float32(0.25), True, False, False),
        (True, False, False, False),
        (False, False, False, False),
        (np.bool_(True), False, False, False),
        (np.bool_(False), False, False, False),
        (float("nan"), False, False, False),
        (float("inf"), False, False, False),
        (float("-inf"), False, False, False),
        (np.nan, False, False, False),
        (1 + 0j, False, False, False),
        ("1", False, False, False),
        (None, False, False, False),
    ],
)
def test_scalar_predicates(value, finite, int_loose, int_exact):
    assert cp.is_finite_real(value) is finite
    assert cp.is_int_value(value) is int_loose
    assert cp.is_int_value(value, exact=True) is int_exact


def test_require_validators_accept_valid_and_reject_invalid():
    cp.require_positive(1e-9, "x")
    cp.require_positive(np.int64(2), "x")
    for bad in (0, 0.0, -1.0, True, np.bool_(True), float("nan"), float("inf"), "1"):
        with pytest.raises(SettingsError, match="alpha"):
            cp.require_positive(bad, "alpha")
    with pytest.raises(ValueError, match="beta") as exc_info:
        cp.require_positive(0.0, "beta", error=ValueError)
    assert type(exc_info.value) is ValueError

    cp.require_nonneg(0.0, "x")
    cp.require_nonneg(np.float64(0.0), "x")
    for bad in (-1e-12, False, float("nan"), float("-inf")):
        with pytest.raises(SettingsError, match="gamma"):
            cp.require_nonneg(bad, "gamma")

    cp.require_bounds(0.0, "p", low=0.0, high=1.0, high_inclusive=False)
    with pytest.raises(SettingsError, match="p"):
        cp.require_bounds(1.0, "p", low=0.0, high=1.0, high_inclusive=False)
    with pytest.raises(SettingsError, match="p"):
        cp.require_bounds(0.0, "p", low=0.0, high=1.0, low_inclusive=False)
    with pytest.raises(SettingsError, match="p"):
        cp.require_bounds(float("nan"), "p", low=0.0, high=1.0)

    cp.require_int(3.0, "k", low=1, high=5)
    with pytest.raises(SettingsError, match="k"):
        cp.require_int(3.0, "k", low=1, high=5, exact=True)
    with pytest.raises(SettingsError, match="k"):
        cp.require_int(True, "k", low=1)
    with pytest.raises(SettingsError, match="k"):
        cp.require_int(6, "k", low=1, high=5)
    with pytest.raises(SettingsError, match="k"):
        cp.require_int(0, "k", low=1, high=5)

    cp.require_choice(5, "c", (1, 3, 5))
    cp.require_choice(np.int64(3), "c", (1, 3, 5))
    cp.require_choice(True, "flag", (True, False))
    for bad in (2, True, np.bool_(True), "5"):
        with pytest.raises(SettingsError, match="c"):
            cp.require_choice(bad, "c", (1, 3, 5))


def test_all_19_science_parameter_modules_metadata_types_and_roundtrips():
    discovered = sorted(
        ".".join(p.relative_to(ROOT / "haplotype_reconstruction").with_suffix("").parts)
        for p in SCIENCE.rglob("*parameters*.py")
    )
    assert discovered == sorted(EXPECTED_COUNTS)

    allowed_const_types = (int, float, bool, str, tuple, dict, np.ndarray, np.floating, np.integer)
    total_dc = 0
    total_fields = 0

    for short_name, (want_dc, want_f, want_prov, want_units, want_role) in EXPECTED_COUNTS.items():
        mod_name = f"haplotype_reconstruction.{short_name}"
        mod = importlib.import_module(mod_name)
        if hasattr(mod, "__all__"):
            assert len(mod.__all__) == len(set(mod.__all__)), f"duplicate in {mod_name}.__all__"
            for sym in mod.__all__:
                assert hasattr(mod, sym), f"{mod_name}.__all__ missing {sym}"

        # All module-level UPPER_CASE constants remain plain values (never proxy objects) for Numba.
        for name, val in vars(mod).items():
            if not name.startswith("_") and name.isupper():
                assert not isinstance(val, MappingProxyType), f"{mod_name}.{name} must not be a proxy"
                assert isinstance(val, allowed_const_types) or dataclasses.is_dataclass(val), (
                    f"{mod_name}.{name} has unexpected type {type(val)}"
                )

        dcs = [
            v
            for v in vars(mod).values()
            if isinstance(v, type) and dataclasses.is_dataclass(v) and v.__module__ == mod_name
        ]
        assert len(dcs) == want_dc, f"{short_name}: dataclass count {len(dcs)} != {want_dc}"
        total_dc += len(dcs)

        got_f = got_prov = got_units = got_role = 0
        for cls in dcs:
            assert cls.__dataclass_params__.frozen is True
            for f in dataclasses.fields(cls):
                got_f += 1
                md = dict(f.metadata)
                assert isinstance(md.get("provenance"), str) and md["provenance"].strip(), (
                    f"{short_name}.{cls.__name__}.{f.name} missing provenance"
                )
                got_prov += 1
                if "units" in md:
                    assert isinstance(md["units"], str) and md["units"].strip()
                    got_units += 1
                if "role" in md:
                    assert {"role", "axes", "dtype", "stored", "units", "provenance"} <= set(md)
                    got_role += 1
            inst = cls()
            assert from_payload(cls, to_payload(inst)) == inst

        assert (got_f, got_prov, got_units, got_role) == (want_f, want_prov, want_units, want_role), short_name
        total_fields += got_f

    assert (total_dc, total_fields) == (37, 367)
    # The compact pedigree predictors use the schema-4 asset layout.
    assert budget_parameters.MODEL_SCHEMA_VERSION == 4
    assert type(budget_parameters.MODEL_SCHEMA_VERSION) is int
    # Exact Python scalar types for Numba-mirrored budget constants.
    assert type(budget_parameters.H_SCALE) is float and budget_parameters.H_SCALE == 10.0  # exact: stored constant
    assert type(budget_parameters.X_WIDTH) is int and budget_parameters.X_WIDTH == 118

    # SitePosteriorParameters.vector returns fresh float64[14] respecting reverse flag (exact: stored/binary values).
    vec_f = SitePosteriorParameters().vector(False)
    vec_t = SitePosteriorParameters().vector(True)
    assert vec_f.shape == (14,) and vec_f.dtype == np.float64
    assert vec_f[12] == 0.0 and vec_t[12] == 1.0  # exact by construction
    np.testing.assert_array_equal(vec_f[:12], vec_t[:12])  # exact: unchanged fields


def test_post_init_validation_preserves_exact_error_types_and_guards():
    # SettingsError-raising parameter records
    settings_cases = [
        (LinkerParameters, {"max_sites": 0}),
        (LinkerParameters, {"max_sites": True}),
        (LinkerParameters, {"endpoint_anchors": -1}),
        (LinkerParameters, {"error_fraction": 1.0}),
        (LinkerParameters, {"error_fraction": float("nan")}),
        (LinkerParameters, {"error_tract_bp": 0.0}),
        (LinkerParameters, {"min_log_probability": 0.1}),
        (LinkerParameters, {"pseudo_count": -0.1}),
        (LinkerParameters, {"uniform_mix": 1.1}),
        (LinkerParameters, {"learning_rate_decay": 0.0}),
        (JoinParameters, {"paths_per_endpoint": 0}),
        (JoinParameters, {"max_bin_morgans": float("inf")}),
        (AssemblyParameters, {"batch_size": 2}),
        (AssemblyParameters, {"read_classes": 2}),
        (AssemblyParameters, {"read_classes": True}),
        (AssemblyParameters, {"recombination_tolerance": -1.0}),
        (GapRefitParameters, {"rescue_flank_excess": 0.0}),
        (GapRefitParameters, {"rescue_flank_excess": float("nan")}),
        (ObservationParameters, {"allele_misread": 0.5}),
        (ObservationParameters, {"minimum_unit_cells": 0}),
        (ReadStateParameters, {"offsets": 0}),
        (ReadStateParameters, {"survival_step": 1.0}),
        (ReadStateParameters, {"maximum_loss": 1.0}),
        (ReadStateParameters, {"library_seed_lag_bp": 999}),
        (ReadStateParameters, {"loss_pilot_minimum_offsets": 40, "loss_pilot_maximum_offsets": 33}),
        (PaintingParameters, {"divisor_grid": ()}),
        (PaintingParameters, {"divisor_grid": (0.5,)}),
        (PaintingParameters, {"calibration_folds": 1.5}),
        (PaintingParameters, {"read_classes": np.bool_(True)}),
        (PaintingParameters, {"minimum_release_posterior": RELEASE_POSTERIOR + 1e-4}),
        (PaintingParameters, {"max_bin_morgans": 0.01, "reference_window_morgans": 0.002}),
        (PaintingParameters, {"foreign_read_share": 1.0}),
        (PreparationParameters, {"markers_per_bin": 2.0}),
        (PreparationParameters, {"markers_per_bin": True}),
        (PreparationParameters, {"markers_per_bin": 0}),
        (MaterialParameters, {"unit_morgans": 0.0}),
        (MaterialParameters, {"tail_morgans": 2.0, "unit_morgans": 1.0}),
        (MaterialParameters, {"switch_clip": 0.5}),
        (PhaseParameters, {"failure_rate": float("nan")}),
        (PhaseParameters, {"max_sweeps": True}),
        (PhaseParameters, {"tie_quantum": -1e-9}),
        (PhaseParameters, {"set_posterior": 0.6, "phase_posterior": 0.8}),
        (PhaseParameters, {"site_error_rates": ()}),
        (PhaseParameters, {"site_error_rates": (0.5,)}),
        (PhaseParameters, {"prior_bounds": (0.5, 0.5)}),
        (PhaseParameters, {"protected_intervals": (("chr1", 10, 5),)}),
        (PhaseParameters, {"protected_intervals": (("chr1", 1.5, 5),)}),
        (FamilyParameters, {"source_switch_rate": np.bool_(True)}),
        (FamilyParameters, {"source_switch_rate": 0.0}),
        (FamilyParameters, {"source_switch_rate": float("inf")}),
    ]
    for cls, kwargs in settings_cases:
        with pytest.raises(SettingsError):
            cls(**kwargs)

    # Plain ValueError-raising parameter records (must remain ValueError, not tightened to SettingsError)
    value_cases = [
        (RefinementParameters, {"surrogate_one_bin_morgans": 0.0}),
        (RefinementParameters, {"surrogate_one_bin_morgans": float("inf")}),
        (RefinementParameters, {"surrogate_max_bins_per_block": 0}),
        (FixedKModelParameters, {"pattern_chunk_sites": 0}),
        (FixedKModelParameters, {"pattern_chunk_sites": 9}),
        (FixedKModelParameters, {"max_bin_morgans": -1e-6}),
        (FixedKModelParameters, {"max_iterations": -1}),
        (SearchParameters, {"seed_min_cluster_size": 1}),
        (JunctionParameters, {"minimum_parents": 1}),
        (JunctionParameters, {"hotspot_switch_probability": 0.5}),
        (JunctionParameters, {"flag_log_likelihood_ratio": 0.0}),
        (RecombinationParameters, {"bin_bp": 0}),
    ]
    for cls, kwargs in value_cases:
        with pytest.raises(ValueError) as exc_info:
            cls(**kwargs)
        assert type(exc_info.value) is ValueError

    # Valid boundary checks that must remain accepted
    assert FixedKModelParameters(max_bin_morgans=0.0, max_iterations=0).max_iterations == 0
    assert GapRefitParameters(max_iterations=None).max_iterations is None
    assert PreparationParameters(markers_per_bin=np.int64(4)).markers_per_bin == 4
    assert PhaseParameters(protected_intervals=(("chr1", 5, 5),)).protected_for("chr1") == [(5, 5)]
    assert FamilyParameters(source_switch_rate=np.float64(2.5)).source_switch_rate == 2.5  # exact: dyadic stored value
    assert PaintingParameters(calibration_folds=2.0).calibration_folds == 2.0  # type: ignore[arg-type]


def test_join_and_release_closures_stay_bounded():
    join_closure = set(dependency_closure(JOIN_CODE_ROOTS))
    assert "haplotype_reconstruction.core.parameters" in join_closure
    assert not any(".painting." in m or ".pedigree." in m for m in join_closure)
    assert not any(".refinement." in str(r) for r in JOIN_CODE_ROOTS)
    release_closure = set(dependency_closure(("stages.release.compute",)))
    assert len(release_closure) <= 60
