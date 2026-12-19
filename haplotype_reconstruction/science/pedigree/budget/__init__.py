"""Calibrated pedigree release from bin-local classes and component trajectories."""

import numpy as np

from ....core.kernels import bounded_team
from .cluster import EDGE_NAMES as EDGE_NAMES  # re-exported for stages.pedigree.model_data
from .cluster import NAMES as SIB_NAMES  # noqa: F401
from .cluster import signatures
from .directional import NAMES as DIRECTIONAL_NAMES  # noqa: F401
from .directional import error_rates
from .graph_release import RELEASE_ERROR, decide, exposure_from_tables, paths
from .nonpair_scoring import COLUMNS as SECONDARY_COLUMNS  # noqa: F401
from .nonpair_scoring import PREDICTOR_NAMES as TRANSMIT_NAMES  # noqa: F401
from .pair_scoring import NAMES as PAIR_NAMES  # noqa: F401
from .parameters import ER_COVERAGE, KIND_UNRESOLVED, TRIO_SCAN_CANDIDATE_CAP, X_SINGLE_DONOR
from .parameters import MODEL_SCHEMA_VERSION as MODEL_SCHEMA_VERSION
from .preprocessing import occupancy, reduced
from .scan import BOUNDS, TYPES, Claims, observed
from .scan import scan as _scan_panel
from .second_set import release as release_sets

__all__ = ["BOUNDS", "TYPES", "Claims", "predict", "RELEASE_ERROR"]


def predict(local, raw, sizes, n_contigs, *, curves, model):
    """Calibrated pedigree assertion release from bin-local classes and component trajectories.

    Precondition: ``local`` must be a per-bin function (coarsening) of ``raw`` — at any bin,
    identical observed ``raw`` labels must map to the same ``local`` label (guaranteed by
    ``budget_release.class_data``; direct callers violating this receive ``ValueError``).
    A nonempty ``second_set`` on a partial confirms two parents; its risk covers the whole assertion.
    """
    local = np.asarray(local)
    raw = np.asarray(raw)
    if local.ndim != 3 or raw.ndim != 3 or local.shape != raw.shape or local.shape[-1] != 2:
        raise ValueError("local labels and raw trajectories must be matching [N, B, 2] arrays")
    if local.dtype.kind not in "iu" or raw.dtype.kind not in "iu":
        raise ValueError("local labels and raw trajectories must be integer arrays")
    n, b, _ = local.shape
    n_contigs = int(n_contigs)
    if n_contigs < 0:
        raise ValueError("n_contigs must be non-negative")
    sizes_arr = np.asarray(sizes, dtype=np.int64)
    if sizes_arr.ndim != 1 or int(sizes_arr.sum()) != b or (len(sizes_arr) and int(sizes_arr.min()) < 0):
        raise ValueError("local labels, raw trajectories and component partition must agree")
    if not np.array_equal(local < 0, raw < 0):
        raise ValueError("local labels and raw trajectories must have matching missingness")
    if b == 0 or n < 4 or n_contigs == 0:
        return Claims(
            np.full(n, KIND_UNRESOLVED, np.int32),
            np.full((n, 2), -1, np.int32),
            np.zeros((n, 4)),
            np.ones((n, 4)),
            np.zeros((n, 8)),
            np.zeros((n, n), np.bool_),
            np.ones(n),
            bins=b,
        )
    if local.dtype != np.int16 and (int(local.min()) < -32768 or int(local.max()) > 32767):
        raise ValueError("local labels exceed int16 range")
    if raw.dtype != np.int16 and (int(raw.min()) < -32768 or int(raw.max()) > 32767):
        raise ValueError("raw trajectories exceed int16 range")
    local = np.require(local, dtype=np.int16, requirements=("C", "W", "A"))
    raw = np.require(raw, dtype=np.int16, requirements=("C", "W", "A"))
    hemi = (raw[:, :, 0] < 0) != (raw[:, :, 1] < 0)
    if np.any(hemi):
        local = local.copy()
        raw = raw.copy()
        local[hemi] = -1
        raw[hemi] = -1
    sizes_arr = np.ascontiguousarray(sizes_arr[sizes_arr > 0], dtype=np.int64)
    local, raw, sizes = reduced(local, raw, sizes_arr)
    b = local.shape[1]
    ends = np.cumsum(sizes, dtype=np.int64)
    with bounded_team(max(1, n)):
        flat, reuse = occupancy(raw, ends)
    counts = np.zeros((n, 3), dtype=np.int64)
    stats = _scan_panel(local, raw, ends, TRIO_SCAN_CANDIDATE_CAP, counts)
    with bounded_team(max(1, n)):
        er = error_rates(raw, ends)
        x = observed(*stats[:7], b, n_contigs, np.ascontiguousarray(er[:, ER_COVERAGE]))
    row = np.arange(n)
    donor = x[:, X_SINGLE_DONOR].astype(int)
    co = np.column_stack([a[row, donor] for a in stats[7:]]) / b
    co[donor < 0] = 0.0
    with bounded_team(max(1, min(16, max(1, b // 16)))):
        sig = signatures(raw)
    lp = paths(x, stats[0])
    exp = exposure_from_tables(x, stats[0], stats[1], b, lp, er, sig)
    result = decide(
        x, stats[0], stats[1], n_contigs, b, flat, reuse, co, raw, ends, curves, model, (lp, er, sig, exp)
    )
    second, risk = release_sets(
        x, stats[0], stats[1], b, raw, ends, result[0], result[1], curves[7], exp
    )
    return Claims(*result, second, risk, bins=b, search_counts=counts)
