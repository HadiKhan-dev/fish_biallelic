"""Load the numerical coefficients and calibration curves bound into the pedigree derivation."""

from __future__ import annotations

import functools
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from ...core.errors import InputError
from ...science.pedigree.budget import (
    DIRECTIONAL_NAMES,
    EDGE_NAMES,
    JOINT_NAMES,
    MODEL_SCHEMA_VERSION,
    PAIR_NAMES,
    SECONDARY_COLUMNS,
    SIB_NAMES,
    TRANSMIT_NAMES,
)
from ...store.identity import PACKAGED_ASSET_NAMES

ASSET_PACKAGE = "haplotype_reconstruction.science.pedigree.budget"
DIRECTORY = Path(__file__).resolve().parents[2] / "science" / "pedigree" / "budget"
_DEFAULT_DIRECTORY = DIRECTORY

CURVE_NAMES: tuple[str, ...] = ("npair", "nnone", "nsingle", "partial", "other", "sibship", "combined", "set")
REQUIRED_ASSETS: tuple[str, ...] = PACKAGED_ASSET_NAMES

_MODEL_SCHEMAS: dict[str, tuple[str, int, tuple[str, ...]]] = {
    "joint.npz": ("nodes", len(JOINT_NAMES), tuple(JOINT_NAMES)),
    "j_pair.npz": ("trees", len(PAIR_NAMES), tuple(PAIR_NAMES)),
    "h_models.npz": ("nodes", len(SECONDARY_COLUMNS), tuple(SECONDARY_COLUMNS)),
    "transmit.npz": ("nodes", len(TRANSMIT_NAMES), tuple(TRANSMIT_NAMES)),
    "edge.npz": ("nodes", len(EDGE_NAMES), tuple(EDGE_NAMES)),
    "directional.npz": ("trees", len(DIRECTIONAL_NAMES), tuple(DIRECTIONAL_NAMES)),
    "sib.npz": ("nodes", len(SIB_NAMES), tuple(SIB_NAMES)),
}


def _check_trees_acyclic(name: str, tree_arr: np.ndarray) -> None:
    """Reject cyclic decision trees that would hang inside @njit evaluators."""
    n_nodes = tree_arr.shape[-2]
    flat = tree_arr.reshape(-1, n_nodes, 5)
    feat = flat[..., 0]
    internal = feat >= 0.0
    if not np.any(internal):
        return
    node_idx = np.arange(n_nodes, dtype=np.float64)[None, :]
    if np.all(flat[..., 2][internal] > np.broadcast_to(node_idx, feat.shape)[internal]) and np.all(
        flat[..., 3][internal] > np.broadcast_to(node_idx, feat.shape)[internal]
    ):
        return
    # Exact 3-color iterative DFS for any non-topologically numbered tree.
    for tree in flat:
        color = [0] * n_nodes  # 0=unvisited, 1=visiting, 2=done
        for start in range(n_nodes):
            if color[start] != 0 or tree[start, 0] < 0.0:
                continue
            stack: list[tuple[int, bool]] = [(start, False)]
            while stack:
                node, expanded = stack.pop()
                if expanded:
                    color[node] = 2
                    continue
                if color[node] == 2:
                    continue
                if color[node] == 1:
                    raise InputError(f"{name}: tree contains a cycle")
                color[node] = 1
                stack.append((node, True))
                if tree[node, 0] >= 0.0:
                    for child in (int(tree[node, 2]), int(tree[node, 3])):
                        if color[child] == 1:
                            raise InputError(f"{name}: tree contains a cycle")
                        if color[child] == 0:
                            stack.append((child, False))


def _require_int_scalar(name: str, key: str, raw: Any) -> int:
    arr = np.asarray(raw)
    if arr.size != 1 or arr.ndim > 1:
        raise InputError(f"{name}: malformed model schema metadata '{key}'")
    if arr.dtype.kind not in "iu":
        raise InputError(f"{name}: model schema metadata '{key}' must be an integer")
    return int(arr.item())


def _validate_npz(name: str, fp: Any, *, strict_schema: bool = True) -> None:
    """Validate structure, finiteness, tree indices, acyclicity, and (when present or strict) v4 feature schema."""
    if name not in _MODEL_SCHEMAS:
        raise InputError(f"unknown fitted pedigree model asset: {name}")
    tree_key, expected_n, expected_names = _MODEL_SCHEMAS[name]
    base_key = "intercept" if name in ("h_models.npz", "transmit.npz") else "base"
    if base_key not in fp:
        raise InputError(f"{name}: missing required array '{base_key}'")
    if tree_key not in fp:
        raise InputError(f"{name}: missing required array '{tree_key}'")
    try:
        base_arr = np.asarray(fp[base_key], dtype=np.float64)
        tree_arr = np.asarray(fp[tree_key], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{name}: malformed numeric model array") from exc
    if not np.all(np.isfinite(base_arr)):
        raise InputError(f"{name}: '{base_key}' contains non-finite values")
    if name == "h_models.npz":
        if base_arr.shape != (2,):
            raise InputError(f"{name}: 'intercept' must have shape (2,), got {base_arr.shape}")
        if (
            tree_arr.ndim != 4
            or tree_arr.shape[0] != 2
            or tree_arr.shape[1] < 1
            or tree_arr.shape[2] < 1
            or tree_arr.shape[3] != 5
        ):
            raise InputError(f"{name}: '{tree_key}' must have shape (2, T, N, 5), got {tree_arr.shape}")
    elif name == "joint.npz":
        # All replicates use the same training prevalence and hence the same intercept.
        if base_arr.size != 1 or base_arr.ndim > 1:
            raise InputError(f"{name}: 'base' must be scalar or length-1, got {base_arr.shape}")
        if tree_arr.ndim != 4 or min(tree_arr.shape[:3]) < 1 or tree_arr.shape[-1] != 5:
            raise InputError(f"{name}: '{tree_key}' must have shape (replicates, T, N, 5), got {tree_arr.shape}")
    elif name == "transmit.npz":
        if base_arr.size != 1 or base_arr.ndim > 1:
            raise InputError(f"{name}: 'intercept' must be scalar or length-1, got {base_arr.shape}")
        if tree_arr.ndim != 3 or tree_arr.shape[0] < 1 or tree_arr.shape[1] < 1 or tree_arr.shape[2] != 5:
            raise InputError(f"{name}: '{tree_key}' must have shape (T, N, 5), got {tree_arr.shape}")
    else:
        if base_arr.size != 1 or base_arr.ndim > 1:
            raise InputError(f"{name}: 'base' must be scalar or length-1, got {base_arr.shape}")
        if tree_arr.ndim != 3 or tree_arr.shape[0] < 1 or tree_arr.shape[1] < 1 or tree_arr.shape[2] != 5:
            raise InputError(f"{name}: '{tree_key}' must have shape (T, N, 5), got {tree_arr.shape}")
    if not np.all(np.isfinite(tree_arr)):
        raise InputError(f"{name}: '{tree_key}' contains non-finite values")
    feat = tree_arr[..., 0]
    internal = feat >= 0.0
    if np.any(internal):
        f_int = feat[internal]
        if not np.all(f_int == np.floor(f_int)) or not np.all((f_int >= 0.0) & (f_int < expected_n)):
            raise InputError(f"{name}: split feature indices must be integers in [0, {expected_n - 1}]")
        lower = tree_arr[..., 1][internal]
        upper = tree_arr[..., 4][internal]
        if not np.all(lower < upper) or not np.all(np.isfinite(upper - lower)):
            raise InputError(f"{name}: each fitted split must have a finite, positive interval width")
        n_nodes = tree_arr.shape[-2]
        left = tree_arr[..., 2][internal]
        right = tree_arr[..., 3][internal]
        if (
            not np.all(left == np.floor(left))
            or not np.all(right == np.floor(right))
            or not np.all((left >= 0.0) & (left < n_nodes))
            or not np.all((right >= 0.0) & (right < n_nodes))
        ):
            raise InputError(f"{name}: tree child indices must be integers in [0, {n_nodes - 1}]")
        _check_trees_acyclic(name, tree_arr)
    schema_keys = ("schema_version", "n_features", "feature_names")
    present = [k for k in schema_keys if k in fp]
    if strict_schema or present:
        missing_meta = [k for k in schema_keys if k not in fp]
        if missing_meta:
            raise InputError(f"{name}: missing model schema metadata: {', '.join(missing_meta)}")
        version = _require_int_scalar(name, "schema_version", fp["schema_version"])
        n_feat = _require_int_scalar(name, "n_features", fp["n_features"])
        names_raw = np.asarray(fp["feature_names"])
        if version != MODEL_SCHEMA_VERSION:
            raise InputError(f"{name}: model schema_version {version} != expected {MODEL_SCHEMA_VERSION}")
        if n_feat != expected_n:
            raise InputError(f"{name}: model n_features {n_feat} != expected {expected_n}")
        if names_raw.ndim != 1:
            raise InputError(f"{name}: feature_names must be 1D, got {names_raw.shape}")
        actual_names = tuple(
            item.decode("utf-8") if isinstance(item, (bytes, np.bytes_)) else str(item)
            for item in names_raw.tolist()
        )
        if actual_names != expected_names:
            raise InputError(f"{name}: model feature_names do not match expected schema")


def _validate_knots(filename: str, knots: np.ndarray) -> None:
    if knots.ndim != 2 or knots.shape[0] < 1 or knots.shape[1] != 2:
        raise InputError(f"{filename}: calibration table must have shape (M, 2) with M >= 1, got {knots.shape}")
    if not np.all(np.isfinite(knots)):
        raise InputError(f"{filename}: calibration table contains non-finite values")
    if knots.shape[0] > 1 and np.any(np.diff(knots[:, 0]) < 0.0):
        raise InputError(f"{filename}: calibration knots must be non-decreasing")
    if np.any((knots[:, 1] <= 0.0) | (knots[:, 1] > 1.0)):
        raise InputError(f"{filename}: calibration risk values must satisfy 0.0 < y <= 1.0")


def _frozen_f64(array: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(array, dtype=np.float64)
    out.setflags(write=False)
    return out


def _writable_f64(array: np.ndarray) -> np.ndarray:
    return np.array(array, dtype=np.float64, order="C", copy=True)


def _use_packaged(folder: Path | None) -> bool:
    target = DIRECTORY if folder is None else Path(folder)
    return target == _DEFAULT_DIRECTORY


def _asset_root(folder: Path | None = None) -> Any:
    if _use_packaged(folder):
        root = resources.files(ASSET_PACKAGE)
        if not root.is_dir():
            raise InputError("missing fitted pedigree model data directory")
        return root
    directory = DIRECTORY if folder is None else Path(folder)
    if not directory.is_dir():
        raise InputError(f"missing fitted pedigree model data directory: {directory}")
    return directory


def read_asset_bytes(folder: Path | None = None) -> dict[str, bytes]:
    """Read the required pedigree model assets, raising InputError if the directory or any asset is missing."""
    root = _asset_root(folder)
    missing = [name for name in REQUIRED_ASSETS if not root.joinpath(name).is_file()]
    if missing:
        raise InputError(f"missing fitted pedigree model data: {', '.join(missing)}")
    return {name: root.joinpath(name).read_bytes() for name in REQUIRED_ASSETS}


def _load_pair_table(root: Any) -> tuple[float, np.ndarray]:
    asset = root.joinpath("j_pair.npz")
    if not asset.is_file():
        raise InputError("missing fitted pedigree model data: j_pair.npz")
    with asset.open("rb") as handle, np.load(handle, allow_pickle=False) as fp:
        _validate_npz("j_pair.npz", fp)
        return float(np.asarray(fp["base"]).item()), _frozen_f64(fp["trees"])


def _load_forests(root: Any) -> tuple[np.ndarray, np.ndarray]:
    asset = root.joinpath("h_models.npz")
    if not asset.is_file():
        raise InputError("missing fitted pedigree model data: h_models.npz")
    with asset.open("rb") as handle, np.load(handle, allow_pickle=False) as fp:
        _validate_npz("h_models.npz", fp)
        return _frozen_f64(fp["intercept"]), _frozen_f64(fp["nodes"])


def _load_models(
    root: Any,
) -> tuple[
    tuple[float, np.ndarray, np.ndarray, np.ndarray],
    float,
    np.ndarray,
    tuple[float, np.ndarray, float, np.ndarray, float, np.ndarray, float, np.ndarray],
]:
    extras: list[Any] = []
    for name in ("edge.npz", "directional.npz", "sib.npz", "joint.npz"):
        asset = root.joinpath(name)
        if not asset.is_file():
            raise InputError(f"missing fitted pedigree model data: {name}")
        with asset.open("rb") as handle, np.load(handle, allow_pickle=False) as fp:
            _validate_npz(name, fp)
            key = "trees" if name == "directional.npz" else "nodes"
            extras.extend((float(np.asarray(fp["base"]).item()), _frozen_f64(fp[key])))
    transmit = root.joinpath("transmit.npz")
    if not transmit.is_file():
        raise InputError("missing fitted pedigree model data: transmit.npz")
    with transmit.open("rb") as handle, np.load(handle, allow_pickle=False) as fp:
        _validate_npz("transmit.npz", fp)
        intercept = float(np.asarray(fp["intercept"]).item())
        nodes = _frozen_f64(fp["nodes"])
    pair_base, pair_trees = _load_pair_table(root)
    forest_intercept, forest_nodes = _load_forests(root)
    additional: tuple[float, np.ndarray, float, np.ndarray, float, np.ndarray, float, np.ndarray] = (
        extras[0],
        extras[1],
        extras[2],
        extras[3],
        extras[4],
        extras[5],
        extras[6],
        extras[7],
    )
    return (pair_base, pair_trees, forest_intercept, forest_nodes), intercept, nodes, additional


def _load_tables(root: Any) -> np.ndarray:
    arrays: list[np.ndarray] = []
    for name in CURVE_NAMES:
        filename = name + ".csv"
        asset = root.joinpath(filename)
        if not asset.is_file():
            raise InputError(f"missing fitted pedigree model data: {filename}")
        with asset.open("rb") as handle:
            try:
                knots = np.loadtxt(handle, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
            except ValueError as exc:
                raise InputError(f"{filename}: malformed calibration table") from exc
        _validate_knots(filename, knots)
        arrays.append(knots)
    try:
        stacked = np.stack(arrays)
    except ValueError as exc:
        raise InputError(f"calibration tables must have matching shapes: {exc}") from exc
    return _frozen_f64(stacked)


@functools.cache
def _cached_models() -> tuple[
    tuple[float, np.ndarray, np.ndarray, np.ndarray],
    float,
    np.ndarray,
    tuple[float, np.ndarray, float, np.ndarray, float, np.ndarray, float, np.ndarray],
]:
    return _load_models(_asset_root())


@functools.cache
def _cached_tables() -> np.ndarray:
    return _load_tables(_asset_root())


def models(
    folder: Path | None = None,
) -> tuple[
    tuple[float, np.ndarray, np.ndarray, np.ndarray],
    float,
    np.ndarray,
    tuple[float, np.ndarray, float, np.ndarray, float, np.ndarray, float, np.ndarray],
]:
    up, intercept, nodes, additional = _cached_models() if _use_packaged(folder) else _load_models(_asset_root(folder))
    up_copy = (up[0], _writable_f64(up[1]), _writable_f64(up[2]), _writable_f64(up[3]))
    add_copy = (
        additional[0],
        _writable_f64(additional[1]),
        additional[2],
        _writable_f64(additional[3]),
        additional[4],
        _writable_f64(additional[5]),
        additional[6],
        _writable_f64(additional[7]),
    )
    return up_copy, intercept, _writable_f64(nodes), add_copy


def tables(folder: Path | None = None) -> np.ndarray:
    stacked = _cached_tables() if _use_packaged(folder) else _load_tables(_asset_root(folder))
    return _writable_f64(stacked)
