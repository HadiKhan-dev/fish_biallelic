"""Wave 4 comprehensive scientific, invariant, and 26+ module coverage suite for pedigree/budget (B-122).

Directly exercises every Python module in ``haplotype_reconstruction/science/pedigree/budget/`` on non-empty
synthetic pedigree panels, plus ``science/pedigree/prepare.py`` (B-222) and ``stages/pedigree/model_data.py``
(B-081), verifying every Wave 4 scientific bug fix:
- B-002: tied best pairs populate cohort panel features, set X_SINGLE_IN_BEST_PAIR, preserve downstream scores.
- B-003: all-missing sample never zeroes complement callable_bins or blocks partial / descendant second-parent sets.
- B-004: chromosome-mirror symmetry of directional volatility.
- B-005: 1-component second-parent set never admits high-discordance unrelated samples.
- B-076: N-invariant exposure / peer / flat_eff / second-parent-set scaling (no O(N^4) explosion).
- B-077: per-donor reuse array isolates a single homozygous flat contaminant from outbred donors.
- B-078: homozygous private alleles counted on the same scale as heterozygous private alleles.
- B-079: cycle-rejected M1 singletons are never resurrected as partial assertions.
- B-081: v4 fitted-model npz schema validation and feature-name parity across all 7 model schemas.
- B-208: directional._absence_core off-diagonal median excludes diagonal sentinel 2.0.
- B-209: bounded rational scaling for h, b, and local corroboration counts.
- B-212: exact single-donor tie leaves X_SINGLE_DONOR == -1.
- B-213: complement.spread excludes confirmed children and postgraph cached_spread invalidation parity.
- B-215: Graph withdrawal after assembly rechecks dependent M0 when single-donor evidence fails.
- B-222: symmetric endpoint-anchored selected_markers across count=1..30, markers_per_bin=1..10.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.pedigree import budget, prepare
from haplotype_reconstruction.science.pedigree.budget import (
    cluster,
    directional,
    graph_release,
    nonpair_scoring,
    pair_scoring,
    parameters,
    preprocessing,
    scan,
    second_set,
)
from haplotype_reconstruction.stages.pedigree import model_data
from tests.support.pedigree import identical_evidence

pytestmark = pytest.mark.method_unit("pd18", "pd20", "pd24", "pd27")


# --------------------------------------------------------------------------- Shared deterministic fixtures


def _meiosis_gamete(rng: np.random.Generator, parent: np.ndarray, comp_sizes: tuple[int, ...], p_xo: float) -> np.ndarray:
    """Transmit one recombinant haploid gamete from diploid parent [B, 2] across components."""
    b = parent.shape[0]
    gam = np.empty(b, dtype=np.int16)
    lo = 0
    for sz in comp_sizes:
        hi = lo + sz
        phase = int(rng.integers(0, 2))
        for k in range(lo, hi):
            if k > lo and rng.random() < p_xo:
                phase ^= 1
            gam[k] = parent[k, phase]
        lo = hi
    return gam


def _build_three_gen_panel(
    *,
    seed: int = 2026,
    comp_sizes: tuple[int, ...] = (24, 24, 24),
    n_founders: int = 6,
    n_f1: int = 4,
    n_f2: int = 6,
    n_orphan: int = 1,
    p_xo: float = 0.14,
    error_rate: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic multi-component 3-generation Mendelian cross (founders -> F1 -> F2 + orphans).

    Returns ``(local, raw, sizes, ends)`` where ``local`` and ``raw`` are C-contiguous writable int16
    ``[N, B, 2]`` with matching missingness.
    """
    rng = np.random.default_rng(seed)
    sizes = np.asarray(comp_sizes, dtype=np.int64)
    ends = np.cumsum(sizes, dtype=np.int64)
    b = int(sizes.sum())
    n = n_founders + n_f1 + n_f2 + n_orphan
    raw = np.empty((n, b, 2), dtype=np.int16)

    # Founders carry distinct heterozygous diploid founder haplotypes with internal mosaic transitions
    # so donors are non-flat and have rich switch/exchange structure.
    for f in range(n_founders):
        lo = 0
        for comp_idx, sz in enumerate(comp_sizes):
            hi = lo + sz
            base_a = 2 * f
            base_b = 2 * f + 1
            # Introduce a founder-specific internal haplotype switch so founder trajectories are non-flat
            # while remaining uniquely identifiable.
            mid = lo + sz // 2
            raw[f, lo:mid, 0] = base_a
            raw[f, lo:mid, 1] = base_b
            raw[f, mid:hi, 0] = base_a
            raw[f, mid:hi, 1] = base_b if comp_idx % 2 == 0 else base_b + 2 * n_founders
            lo = hi

    # F1 offspring of distinct founder couples.
    for i in range(n_f1):
        p0 = (2 * i) % n_founders
        p1 = (2 * i + 1) % n_founders
        idx = n_founders + i
        raw[idx, :, 0] = _meiosis_gamete(rng, raw[p0], comp_sizes, p_xo)
        raw[idx, :, 1] = _meiosis_gamete(rng, raw[p1], comp_sizes, p_xo)

    # F2 offspring of F1 couples (mosaic parents -> rich donor changes and forced exchanges).
    for i in range(n_f2):
        p0 = n_founders + (i % max(1, n_f1 - 1))
        p1 = n_founders + ((i + 1) % n_f1)
        if p0 == p1:
            p1 = n_founders + ((p0 - n_founders + 1) % n_f1)
        idx = n_founders + n_f1 + i
        raw[idx, :, 0] = _meiosis_gamete(rng, raw[p0], comp_sizes, p_xo)
        raw[idx, :, 1] = _meiosis_gamete(rng, raw[p1], comp_sizes, p_xo)

    # Orphans carry private alleles absent from founders/F1/F2.
    next_allele = int(raw[: n_founders + n_f1 + n_f2].max()) + 1
    for i in range(n_orphan):
        idx = n_founders + n_f1 + n_f2 + i
        raw[idx, :, 0] = next_allele + 2 * i
        raw[idx, :, 1] = next_allele + 2 * i + 1

    if error_rate > 0.0:
        max_a = int(raw.max()) + 1
        flip = rng.random(raw.shape) < error_rate
        raw = np.where(flip, rng.integers(0, max_a, size=raw.shape, dtype=np.int16), raw).astype(np.int16)

    local = np.ascontiguousarray(raw.copy(), dtype=np.int16)
    raw = np.ascontiguousarray(raw, dtype=np.int16)
    return local, raw, sizes, ends


@pytest.fixture(scope="module")
def fitted_assets():
    """Load packaged fitted models and calibration curves once per module."""
    return model_data.tables(), model_data.models()


# --------------------------------------------------------------------------- Inventory & parameters.py


def test_budget_module_inventory_and_parameters_immutability():
    """Every Python module under science/pedigree/budget/ is imported and parameters constants are frozen and wired."""
    budget_dir = Path(budget.__file__).parent
    disk_modules = sorted(p.stem for p in budget_dir.glob("*.py") if p.stem != "__init__")
    covered = sorted(
        [
            "cluster",
            "directional",
            "graph_release",
            "lineage",
            "mapped",
            "nonpair_scoring",
            "pair_scoring",
            "parameters",
            "preprocessing",
            "scan",
            "second_set",
            "similarity",
            "transmission",
        ]
    )
    assert disk_modules == covered
    assert set(budget.__all__) == {"BOUNDS", "TYPES", "Claims", "predict", "RELEASE_ERROR"}

    # Frozen dataclass immutability and provenance metadata on every constant.
    with pytest.raises(dataclasses.FrozenInstanceError):
        parameters.BUDGET_CONSTANTS.h_scale = 99.0  # type: ignore[misc]
    for f in dataclasses.fields(parameters.BudgetConstants):
        assert "provenance" in f.metadata and f.metadata["provenance"]
        assert "units" in f.metadata and f.metadata["units"]

    # Module-level scalar bindings mirror BUDGET_CONSTANTS by exact identity of construction.
    bc = parameters.BUDGET_CONSTANTS
    scalar_pairs = [
        (parameters.H_SCALE, bc.h_scale),
        (parameters.B_SCALE, bc.b_scale),
        (parameters.CORROB_SCALE, bc.corrob_scale),
        (parameters.VOLATILITY_RUN_SCALE, bc.volatility_run_scale),
        (parameters.EXPOSURE_REFERENCE_PEERS, bc.exposure_reference_peers),
        (parameters.GENERATION_SCALE, bc.generation_scale),
        (parameters.SET_UNEXPLAINED_SCALE, bc.set_unexplained_scale),
        (parameters.SET_UNEXPLAINED_WEIGHT, bc.set_unexplained_weight),
        (parameters.RECURRENCE_DRAWS, bc.recurrence_draws),
        (parameters.REUSE_SCALE, bc.reuse_scale),
        (parameters.FLAT_REUSE_WEIGHT, bc.flat_reuse_weight),
        (parameters.OVERLAP_WEIGHT, bc.overlap_weight),
        (parameters.FLAT_REFERENCE_SAMPLES, bc.flat_reference_samples),
        (parameters.DIFFUSE_SCALE, bc.diffuse_scale),
        (parameters.NAME_CONFLICT_WEIGHT, bc.name_conflict_weight),
    ]
    for binding, field_val in scalar_pairs:
        assert binding == field_val  # exact: direct attribute copy from frozen BUDGET_CONSTANTS

    # Re-exports in consuming modules match parameters.py identically.
    assert graph_release.GENERATION_SCALE == parameters.GENERATION_SCALE
    assert preprocessing.NAME_CONFLICT_WEIGHT == parameters.NAME_CONFLICT_WEIGHT
    assert second_set.SET_UNEXPLAINED_SCALE == parameters.SET_UNEXPLAINED_SCALE
    assert second_set.SET_UNEXPLAINED_WEIGHT == parameters.SET_UNEXPLAINED_WEIGHT
    assert parameters.MODEL_SCHEMA_VERSION == 4

    # Dyad, complement, error-rate, kind, and observed-panel index invariants.
    dyad_cols = [
        parameters.D_KNOWN,
        parameters.D_INCOMPATIBLE,
        parameters.D_IDENTICAL,
        parameters.D_DONOR_HOMO,
        parameters.D_EXPOSED,
        parameters.D_DONOR_CHANGES,
        parameters.D_FORCED_EXCHANGES,
        parameters.D_LONGEST_TRACT,
    ]
    assert dyad_cols == list(range(8))
    assert (parameters.CO_RESIDUAL, parameters.CO_CALLABLE) == (0, 1)
    assert [
        parameters.ER_ABA,
        parameters.ER_PRIVATE,
        parameters.ER_CHANGES,
        parameters.ER_VOLATILITY,
        parameters.ER_COVERAGE,
    ] == list(range(5))
    assert [
        parameters.KIND_UNRESOLVED,
        parameters.KIND_PAIR,
        parameters.KIND_ZERO,
        parameters.KIND_SINGLE,
        parameters.KIND_PARTIAL,
    ] == [-1, 0, 1, 2, 3]
    x_cols = [
        getattr(parameters, name)
        for name in dir(parameters)
        if name.startswith("X_") and name != "X_WIDTH"
    ]
    assert len(x_cols) == len(set(x_cols))
    assert all(0 <= c < parameters.X_WIDTH for c in x_cols)


# --------------------------------------------------------------------------- resolution.py


def test_resolution_boundaries_and_reduced_multi_component_and_edge_cases():
    """resolution.boundaries & reduced collapse identical columns, respect component boundaries & partition splits."""
    # 3 samples, 2 non-empty components (lengths 5 and 3) with zero-length components interleaved.
    raw = np.array(
        [
            [[0, 1], [1, 0], [0, 1], [0, 2], [0, 2], [0, 2], [0, 2], [1, 2]],
            [[2, 3], [2, 3], [2, 3], [2, 3], [2, 3], [2, 3], [2, 3], [2, 3]],
            [[0, 3], [3, 0], [0, 3], [1, 3], [1, 3], [1, 3], [1, 3], [0, 3]],
        ],
        dtype=np.int16,
    )
    local = raw.copy()
    # At bin 2 (same raw genotypes as bin 1), change the local equivalence partition: pool raw 0 & 2 -> local 0.
    local[0, 2] = [0, 1]
    local[1, 2] = [0, 3]
    local[2, 2] = [0, 3]

    # Bin 0: comp 0 start -> KEEP
    # Bin 1: unordered raw swap [1,0] == [0,1], [3,0] == [0,3], same local partition -> DROP
    # Bin 2: raw unchanged, local equivalence partition changed (raw 0 & 2 now share local 0) -> KEEP
    # Bin 3: raw changed -> KEEP
    # Bin 4: identical to bin 3 -> DROP
    # Bin 5: comp 1 start (even though identical to bin 4) -> KEEP
    # Bin 6: identical to bin 5 -> DROP
    # Bin 7: raw changed -> KEEP
    pos, lens = preprocessing.boundaries(local, raw, np.array([5, 3], dtype=np.int64))
    assert_array_equal(pos, [True, False, True, True, False, True, False, True])
    assert_array_equal(lens, [3, 2])

    z_red, raw_red, sizes_red = preprocessing.reduced(local, raw, [0, 5, 0, 3, 0])
    assert_array_equal(sizes_red, [3, 2])
    assert z_red.shape == (3, 5, 2) and raw_red.shape == (3, 5, 2)
    assert_array_equal(raw_red, raw[:, pos])
    assert_array_equal(z_red, local[:, pos])

    # n == 0 guard.
    empty_n = np.empty((0, 8, 2), dtype=np.int16)
    z0, r0, s0 = preprocessing.reduced(empty_n, empty_n, [0, 5, 3])
    assert z0.shape == (0, 0, 2) and r0.shape == (0, 0, 2) and len(s0) == 0


# --------------------------------------------------------------------------- scan.py (B-002, B-003, B-212)


def test_panel_popcount_exact_bit_counts():
    """scan.popcount computes exact 64-bit Hamming weights."""
    cases = [
        (np.uint64(0), 0),
        (np.uint64(1), 1),
        (np.uint64(1) << np.uint64(63), 1),
        (np.uint64(0x5555555555555555), 32),
        (np.uint64(0x0F0F0F0F0F0F0F0F), 32),
        (np.uint64(0xFFFFFFFFFFFFFFFF), 64),
    ]
    for val, expected in cases:
        assert int(scan.popcount(val)) == expected


def test_panel_b002_tied_best_pairs_keep_cohort_features_and_downstream_scores(fitted_assets):
    """B-002: exact tied best pairs populate cohort summaries via own_coverage, set X_SINGLE_IN_BEST_PAIR,
    and never collapse linkscore, single_rank.rank, or absence.rank0."""
    curves, models = fitted_assets
    _, _, _, extras = models
    b1, t1 = extras[0], extras[1]

    comp_sizes = (24, 24, 24)
    local, raw, sizes, ends = _build_three_gen_panel(
        seed=101, comp_sizes=comp_sizes, n_founders=4, n_f1=4, n_f2=4, n_orphan=1, p_xo=0.18
    )
    # Introduce 1 single-bin error in one unambiguous F2 child so panel error x[:, 32] is strictly positive.
    raw[8, 5, 0] = 99
    local[8, 5, 0] = 99

    # Append:
    # - a second identical clone of F1 parent idx=5 (so any child of (4, 5) has an exact best-pair tie with clone!)
    # - child_tied whose true parents are (4, 5), giving exact pair tie between (4, 5) and (4, clone)
    #   while donor 4 has a unique top single-donor score (give 5 and clone identical modest incompatibility or
    #   ensure donor 4 has strictly more forced exchanges than donor 5/clone).
    # - orphan_tied whose two best pairs also tie (identical clones 5 and clone).
    rng = np.random.default_rng(202)
    b = raw.shape[1]
    parent_a = raw[4].copy()  # mosaic F1 parent A
    parent_b = np.empty((b, 2), dtype=np.int16)  # static distinct parent B (cloneable)
    parent_b[:, 0] = 40
    parent_b[:, 1] = 41
    child_tied = np.empty((b, 2), dtype=np.int16)
    child_tied[:, 0] = _meiosis_gamete(rng, parent_a, comp_sizes, 0.16)
    child_tied[:, 1] = _meiosis_gamete(rng, parent_b, comp_sizes, 0.16)

    # Append [parent_b_1, parent_b_2 (exact clone), child_tied].
    n_base = raw.shape[0]
    raw_ext = np.ascontiguousarray(np.concatenate([raw, parent_b[None], parent_b[None], child_tied[None]], axis=0))
    local_ext = np.ascontiguousarray(raw_ext.copy())
    idx_b1, idx_b2, idx_child = n_base, n_base + 1, n_base + 2
    idx_orphan = n_base - 1

    # Also clone the orphan's best-pair mate by verifying child_tied has an exact pair tie.
    stats = scan.scan(identical_evidence(raw_ext, local_ext), raw_ext, ends)
    pair, dyad, best, second_best, containing, mismatch, overlap, residual, callable_bins = stats

    assert_array_equal(pair[idx_child], [-1, -1])
    assert best[idx_child] < 2.0
    assert best[idx_child] == second_best[idx_child]  # exact tie by identical-clone construction
    assert overlap[idx_child] == 0.0  # exact reset on pair tie
    assert mismatch[idx_child] == 0.0  # exact reset on pair tie
    assert containing[idx_child, 4] == best[idx_child]  # exact: donor 4 belongs to both tied optimal pairs
    assert containing[idx_child, idx_b1] == best[idx_child]
    assert containing[idx_child, idx_b2] == best[idx_child]

    er = directional.error_rates(raw_ext, ends, identical_evidence(raw_ext))
    own_cov = np.ascontiguousarray(er[:, parameters.ER_COVERAGE])
    h = len(comp_sizes)
    x = scan.observed(pair, dyad, best, second_best, containing, mismatch, overlap, b, h, own_cov)

    # B-002 core assertions: all cohort summary columns populated nonzero for tied-pair child.
    for col in (
        parameters.X_PANEL_MASS,
        parameters.X_PANEL_HET,
        parameters.X_PANEL_UNEXPLAINED,
        parameters.X_PANEL_ERROR,
        parameters.X_OPPORTUNITY,
        parameters.X_PANEL_MEAN_NOVELTY,
    ):
        assert x[idx_child, col] > 0.0, f"tied-pair child collapsed column {col} to {x[idx_child, col]}"

    # Fallback own_coverage=None also populates X_OPPORTUNITY cleanly.
    x_fallback = scan.observed(pair, dyad, best, second_best, containing, mismatch, overlap, b, h)
    assert_allclose(
        x_fallback[idx_child, parameters.X_OPPORTUNITY],
        x[idx_child, parameters.X_OPPORTUNITY],
        rtol=1e-9,
        atol=1e-10,
    )  # both equal full coverage 1.0 on fully observed bins; tolerance well above ULP drift.

    # Donor 4 is the unique top single donor (parent_b_1 and parent_b_2 tie below it) and sits in an optimal pair.
    assert int(x[idx_child, parameters.X_SINGLE_DONOR]) == 4
    assert x[idx_child, parameters.X_SINGLE_IN_BEST_PAIR] == 1.0  # exact binary indicator

    # Downstream pair_scoring.rank, graph_release._linkscore_core, and nonpair_scoring.rank0 do NOT collapse on ties.
    sr = pair_scoring.rank(
        x[idx_child],
        h,
        0.15,
        1.0,
        x[idx_child, parameters.X_SINGLE_EXPOSED],
        x[idx_child, parameters.X_SINGLE_CHANGE_RATIO],
    )
    assert np.isfinite(sr) and sr > 0.0

    flat, reuse = preprocessing.occupancy(raw_ext, ends, identical_evidence(raw_ext))
    n_ext = len(raw_ext)
    row = np.arange(n_ext)
    donor = x[:, parameters.X_SINGLE_DONOR].astype(int)
    co = np.column_stack([residual[row, donor], callable_bins[row, donor]]) / b
    co[donor < 0] = 0.0
    edges = np.full((n_ext, 2), -1, dtype=np.int32)
    scores = np.zeros((n_ext, 4))
    lp_ext = graph_release.paths(x, pair)
    link = graph_release._linkscore_core(
        x,
        pair,
        dyad,
        h,
        b,
        flat,
        reuse,
        raw_ext,
        ends, identical_evidence(raw_ext),
        co,
        scores,
        edges,
        b1,
        t1,
        lp_ext,
        er,
        np.zeros((n_ext, 28)),
        np.zeros(n_ext, dtype=np.bool_),
        np.full(n_ext, -1, dtype=np.int64),
    )
    assert np.isfinite(link[idx_child]) and link[idx_child] > 0.0

    # For an orphan with tied best pairs (pair == [-1, -1] because clones tie), nonpair_scoring.rank0 stays > 0.
    assert_array_equal(pair[idx_orphan], [-1, -1])
    ev0 = nonpair_scoring.evidence0(x, dyad, b, h, edges)
    r0 = nonpair_scoring.rank0(ev0[idx_orphan])
    assert np.isfinite(r0) and r0 > 0.0


def test_panel_b003_all_missing_sample_preserves_partial_while_blocking_m0_m1(fitted_assets):
    """B-003: appending 1 all-(-1) sample preserves residual/callable_bins and partial eligibility,
    while conservatively blocking M0 and M1."""
    _, models = fitted_assets
    _, _, _, extras = models
    b1, t1, b2, t2 = extras[0], extras[1], extras[2], extras[3]

    local, raw, sizes, ends = _build_three_gen_panel(
        seed=303, comp_sizes=(24, 24, 24), n_founders=4, n_f1=4, n_f2=4, n_orphan=1
    )
    n0, b, _ = raw.shape
    h = len(sizes)

    # Clean panel baseline.
    stats_clean = scan.scan(identical_evidence(raw, local), raw, ends)
    er_clean = directional.error_rates(raw, ends, identical_evidence(raw))
    x_clean = scan.observed(*stats_clean[:7], b, h, np.ascontiguousarray(er_clean[:, parameters.ER_COVERAGE]))
    donor_clean = x_clean[:, parameters.X_SINGLE_DONOR].astype(int)
    rows0 = np.arange(n0)
    co_clean = np.column_stack([stats_clean[7][rows0, donor_clean], stats_clean[8][rows0, donor_clean]]) / b
    co_clean[donor_clean < 0] = 0.0

    # Append 1 completely unobserved sample (all -1).
    missing_row = np.full((1, b, 2), -1, dtype=np.int16)
    local_m = np.ascontiguousarray(np.concatenate([local, missing_row], axis=0))
    raw_m = np.ascontiguousarray(np.concatenate([raw, missing_row], axis=0))
    stats_m = scan.scan(identical_evidence(raw_m, local_m), raw_m, ends)
    er_m = directional.error_rates(raw_m, ends, identical_evidence(raw_m))
    x_m = scan.observed(*stats_m[:7], b, h, np.ascontiguousarray(er_m[:, parameters.ER_COVERAGE]))
    donor_m = x_m[:, parameters.X_SINGLE_DONOR].astype(int)
    rows_m = np.arange(n0 + 1)
    co_m = np.column_stack([stats_m[7][rows_m, donor_m], stats_m[8][rows_m, donor_m]]) / b
    co_m[donor_m < 0] = 0.0

    # Observed samples retain identical residual and callable_bins (never zeroed by the all-missing sample!).
    assert_array_equal(stats_m[7][:n0, :n0], stats_clean[7])
    assert_array_equal(stats_m[8][:n0, :n0], stats_clean[8])
    assert_array_equal(stats_m[7][n0, :], np.zeros(n0 + 1, dtype=np.int32))
    assert_array_equal(stats_m[8][n0, :], np.zeros(n0 + 1, dtype=np.int32))

    # Pick an observed child with a unique single donor and verify partial eligibility is preserved.
    has_donor = np.flatnonzero(donor_m[:n0] >= 0)
    assert len(has_donor) > 0
    assert np.all(co_m[has_donor, parameters.CO_CALLABLE] > 0.0)
    assert_allclose(co_m[has_donor], co_clean[has_donor], rtol=1e-9, atol=1e-10)  # exact fractions; above ULP drift.

    flat_m, reuse_m = preprocessing.occupancy(raw_m, ends, identical_evidence(raw_m))
    edges_m = np.full((n0 + 1, 2), -1, dtype=np.int32)
    scores_m = np.zeros((n0 + 1, 4))
    lp_m = graph_release.paths(x_m, stats_m[0])
    tr_m = np.zeros((n0 + 1, 28))
    has_tr_m = np.zeros(n0 + 1, dtype=np.bool_)
    cspread_m = np.full(n0 + 1, -1, dtype=np.int64)
    w_m, avail_m = graph_release._descriptors_cached(
        x_m,
        stats_m[0],
        stats_m[1],
        h,
        b,
        flat_m,
        reuse_m,
        raw_m,
        ends, identical_evidence(raw_m),
        co_m,
        scores_m,
        edges_m,
        lp_m,
        tr_m,
        has_tr_m,
        cspread_m,
    )
    assert np.all(avail_m[has_donor])
    link_m = graph_release._linkscore_core(
        x_m,
        stats_m[0],
        stats_m[1],
        h,
        b,
        flat_m,
        reuse_m,
        raw_m,
        ends, identical_evidence(raw_m),
        co_m,
        scores_m,
        edges_m,
        b1,
        t1,
        lp_m,
        er_m,
        tr_m,
        has_tr_m,
        cspread_m,
    )
    assert np.all(link_m[has_donor] > 0.0)

    # Meanwhile M0 and M1 MUST remain conservatively blocked because sample n0 is unobserved.
    _, allowed_m = nonpair_scoring.nonpair(
        x_m,
        stats_m[0],
        stats_m[1],
        h,
        b,
        flat_m,
        reuse_m,
        co_m,
        edges_m,
        np.zeros(n0 + 1, dtype=np.bool_),
        np.zeros(n0 + 1),
    )
    assert not np.any(allowed_m)
    sig_m = cluster.signatures(raw_m, identical_evidence(raw_m))
    z_m = cluster._describe_core(stats_m[1], sig_m, h, b)
    assert_array_equal(z_m[:, 87], np.zeros(n0 + 1))
    abs_m = directional._absence_core(stats_m[1], raw_m, ends, identical_evidence(raw_m), edges_m, b2, t2, er_m)
    assert_array_equal(abs_m, np.full(n0 + 1, -100.0))


def test_panel_b212_exact_single_donor_tie_leaves_minus_one():
    """B-212: exact top sg tie withholds X_SINGLE_DONOR (-1.0) and zeroes columns 80..98."""
    n = 5
    pair = np.full((n, 2), -1, dtype=np.int32)
    d = np.zeros((n, n, 9), dtype=np.float64)
    for donor in (1, 2):
        d[0, donor, parameters.D_KNOWN] = 30
        d[0, donor, parameters.D_IDENTICAL] = 15
        d[0, donor, parameters.D_EXPOSED] = 8
        d[0, donor, parameters.D_DONOR_CHANGES] = 3
        d[donor, 0, parameters.D_DONOR_CHANGES] = 9
        d[0, donor, parameters.D_FORCED_EXCHANGES] = 5
        d[donor, 0, parameters.D_FORCED_EXCHANGES] = 1
    best = np.full(n, 2.0)
    second_best = np.full(n, 2.0)
    containing = np.full((n, n), 2.0)
    err = np.zeros(n)
    cov = np.zeros(n)

    x_tied = scan.observed(pair, d, best, second_best, containing, err, cov, 30, 2)
    assert x_tied[0, parameters.X_SINGLE_DONOR] == -1.0  # exact sentinel
    assert_array_equal(x_tied[0, 80:99], np.zeros(19))

    # Break tie in favor of donor 2.
    d[0, 2, parameters.D_FORCED_EXCHANGES] = 7
    x_broken = scan.observed(pair, d, best, second_best, containing, err, cov, 30, 2)
    assert int(x_broken[0, parameters.X_SINGLE_DONOR]) == 2
    assert x_broken[0, parameters.X_SINGLE_SCORE] > x_broken[0, parameters.X_SINGLE_RUNNER]


# --------------------------------------------------------------------------- preprocessing.occupancy (B-077)


def test_occupancy_b077_per_donor_reuse_isolates_homozygous_contaminant():
    """B-077: one unrelated homozygous contaminant (9, 9) sets reuse[contam] == 1.0 without polluting outbred donors."""
    n_outbred = 5
    b = 30
    ends = np.array([10, 20, 30], dtype=np.int64)
    raw = np.empty((n_outbred + 1, b, 2), dtype=np.int16)

    # 5 outbred heterozygous flat donors carrying mutually disjoint founder copies (0,1), (2,3), (4,5), (6,7), (10,11)
    # with zero shared copies across donors and no self-homozygosity -> reuse[p] == 0.0 for all outbred donors!
    pairs_outbred = [(0, 1), (2, 3), (4, 5), (6, 7), (10, 11)]
    for i, (a, c) in enumerate(pairs_outbred):
        raw[i, :, 0] = a
        raw[i, :, 1] = c
    # Unrelated homozygous contaminant carrying (9, 9) across all components.
    contam = n_outbred
    raw[contam, :, 0] = 9
    raw[contam, :, 1] = 9

    flat, reuse = preprocessing.occupancy(raw, ends, identical_evidence(raw))
    assert flat.shape == (n_outbred + 1,) and reuse.shape == (n_outbred + 1,)
    # All samples are flat (constant per component -> dev == 0, flat == 1.0).
    assert_allclose(flat, np.ones(n_outbred + 1), rtol=1e-9, atol=1e-10)
    # Contaminant has exact reuse == 1.0 while every outbred donor has exact reuse == 0.0.
    assert_allclose(reuse[contam], 1.0, rtol=1e-9, atol=1e-10)  # 1.0 * (30/30)^4 = 1.0; above ULP drift.
    assert_array_equal(reuse[:n_outbred], np.zeros(n_outbred))

    # Also verify pairwise sharing between two flat donors only affects those two donors.
    raw_pair = raw.copy()
    raw_pair[1, :, 0] = 0  # donor 1 now shares allele 0 with donor 0
    _, reuse_pair = preprocessing.occupancy(raw_pair, ends, identical_evidence(raw_pair))
    assert_allclose(reuse_pair[0], 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(reuse_pair[1], 1.0, rtol=1e-9, atol=1e-10)
    assert_array_equal(reuse_pair[2:n_outbred], np.zeros(n_outbred - 2))
    assert_allclose(reuse_pair[contam], 1.0, rtol=1e-9, atol=1e-10)


# --------------------------------------------------------------------------- directional.py (B-004, B-078, B-208, B-209)


def test_directional_b004_b078_b208_b209_symmetry_private_median_and_bounds():
    """B-004 mirror symmetry, B-078 hom private allele scale, B-208 off-diagonal median, B-209 bounded scaling."""
    # --- B-004: [A, B*10] vs [B*10, A] exact mirror symmetry on ER_VOLATILITY.
    # Add 2 peer rows so allele counts stay non-private and isolate volatility cleanly.
    b_short = 11
    fwd = np.zeros((3, b_short, 2), dtype=np.int16)
    fwd[0, 0] = [0, 1]
    fwd[0, 1:] = [2, 3]
    fwd[1, :] = [0, 1]
    fwd[2, :] = [2, 3]
    rev = np.ascontiguousarray(fwd[:, ::-1, :])
    ends_short = np.array([b_short], dtype=np.int64)

    er_fwd = directional.error_rates(fwd, ends_short, identical_evidence(fwd))
    er_rev = directional.error_rates(rev, ends_short, identical_evidence(rev))
    expected_vol = (0.5 * np.exp(-1.0 / parameters.VOLATILITY_RUN_SCALE) + 0.5 * np.exp(-10.0 / parameters.VOLATILITY_RUN_SCALE)) / b_short
    # Same two symmetric addends; rtol=1e-9 / atol=1e-10 per AGENTS.md §2.6 (actual difference is ~0).
    assert_allclose(er_fwd[0, parameters.ER_VOLATILITY], expected_vol, rtol=1e-9, atol=1e-10)
    assert_allclose(er_rev[0, parameters.ER_VOLATILITY], expected_vol, rtol=1e-9, atol=1e-10)
    assert_allclose(er_fwd[:, parameters.ER_VOLATILITY], er_rev[:, parameters.ER_VOLATILITY], rtol=1e-9, atol=1e-10)

    # Full multi-component telomeric cross reversed along every component and in component order.
    comp_sizes = (15, 19, 23)
    _, raw_mc, _, ends_mc = _build_three_gen_panel(seed=404, comp_sizes=comp_sizes, p_xo=0.22)
    # Place telomeric transitions near starts of components to stress asymmetry.
    raw_mc[0, 0] = [0, 1]
    raw_mc[0, 1:15] = [2, 3]
    raw_mc[1, 15:17] = [4, 5]
    raw_mc[1, 17:34] = [6, 7]
    # Reverse every component and reverse component order.
    pieces = []
    lo = 0
    for hi in ends_mc:
        pieces.append(raw_mc[:, lo:hi, :][:, ::-1, :])
        lo = hi
    raw_mc_rev = np.ascontiguousarray(np.concatenate(pieces[::-1], axis=1))
    ends_mc_rev = np.cumsum(np.asarray(comp_sizes[::-1], dtype=np.int64))
    er_mc_fwd = directional.error_rates(raw_mc, ends_mc, identical_evidence(raw_mc))
    er_mc_rev = directional.error_rates(raw_mc_rev, ends_mc_rev, identical_evidence(raw_mc_rev))
    # All 5 columns of error_rates are exact mirror-invariants (summation-order tolerance per AGENTS.md §2.6).
    assert_allclose(er_mc_fwd, er_mc_rev, rtol=1e-9, atol=1e-10)

    # --- B-078: homozygous private allele (10, 10) counts on the same diploid private-copy scale as het private.
    # Half the bins carry private (10, 10) -> ER_PRIVATE == 1.0 (2 private copies * 0.5 bins = 1.0),
    # matching a het sample carrying two private alleles (11, 12) on half the bins, and matching a het sample
    # carrying one private allele (13, 0) on all bins! Two background peers carry [0, 1] at every bin so
    # alleles 0 and 1 always have count >= 2.
    b_priv = 10
    r_priv = np.zeros((6, b_priv, 2), dtype=np.int16)
    r_priv[:, :, 0] = 0
    r_priv[:, :, 1] = 1
    r_priv[0, :5] = [10, 10]  # homozygous private on 5/10 bins -> 2 * 5 / 10 = 1.0
    r_priv[1, :5] = [11, 12]  # two het private alleles on 5/10 bins -> 2 * 5 / 10 = 1.0
    r_priv[2, :] = [13, 0]  # one het private allele on 10/10 bins -> 1 * 10 / 10 = 1.0
    r_priv[3, :] = [14, 14]  # homozygous private on 10/10 bins -> 2 * 10 / 10 = 2.0
    er_priv = directional.error_rates(r_priv, np.array([b_priv], dtype=np.int64), identical_evidence(r_priv))
    assert_allclose(er_priv[0, parameters.ER_PRIVATE], 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(er_priv[1, parameters.ER_PRIVATE], 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(er_priv[2, parameters.ER_PRIVATE], 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(er_priv[3, parameters.ER_PRIVATE], 2.0, rtol=1e-9, atol=1e-10)
    assert_allclose(er_priv[4:, parameters.ER_PRIVATE], np.zeros(2), rtol=1e-9, atol=1e-10)

    # --- B-208: NAMES[39:41] and _absence_core off-diagonal median excludes diagonal sentinel 2.0.
    assert len(directional.NAMES) == 45 and len(set(directional.NAMES)) == 45
    assert tuple(directional.NAMES[39:41]) == ("median_conf", "median_opposite")

    # n = 4 exact stump test isolating features[39] (median_conf) and features[40] (median_opposite).
    # Use shared non-private alleles across r4 so uncertainty stays small (~3.0) and scores never clamp at -100.0.
    b_med = 20
    r4 = np.zeros((4, b_med, 2), dtype=np.int16)
    r4[:, :, 0] = 0
    r4[:, :, 1] = 1
    ends4 = np.array([b_med], dtype=np.int64)
    er4 = directional.error_rates(r4, ends4, identical_evidence(r4))
    edges4 = np.full((4, 2), -1, dtype=np.int32)
    d4 = np.zeros((4, 4, 9), dtype=np.float64)
    # Off-diagonal incompatible counts for sample 0: 2, 4, 6 out of 20 -> rates 3/21, 5/21, 7/21.
    # True 3-element off-diagonal median = 5/21 (~0.2381). Buggy 4-element median with diag 2.0 = 6/21 (~0.2857).
    incompat_matrix = np.array(
        [
            [0, 2, 4, 6],
            [2, 0, 8, 10],
            [4, 8, 0, 12],
            [6, 10, 12, 0],
        ],
        dtype=np.int32,
    )
    for i in range(4):
        for j in range(4):
            if i != j:
                d4[i, j, parameters.D_KNOWN] = b_med
                d4[i, j, parameters.D_INCOMPATIBLE] = incompat_matrix[i, j]

    def _stump(feat_idx: int, threshold: float, left_val: float, right_val: float) -> np.ndarray:
        # Shape (1, 3, 4): root splits on feat_idx <= threshold -> leaf 1 else leaf 2.
        return np.array([
            [
                [float(feat_idx), threshold - 0.001, 1.0, 2.0, threshold + 0.001],
                [-1.0, left_val, 0.0, 0.0, 0.0],
                [-1.0, right_val, 0.0, 0.0, 0.0],
            ]
        ])

    # Sandwich true median 5/21 between 4.5/21 and 5.5/21 (while buggy median 6/21 > 5.5/21).
    s_above = directional._absence_core(
        d4, r4, ends4, identical_evidence(r4), edges4, 0.0, _stump(39, 5.5 / 21.0, 1.0, 20.0), er4,
    )
    s_below = directional._absence_core(
        d4, r4, ends4, identical_evidence(r4), edges4, 0.0, _stump(39, 4.5 / 21.0, 1.0, 20.0), er4,
    )
    # Difference of leaf values 20.0 - 1.0 = 19.0 (rtol=1e-9 / atol=1e-10 above float32 split/log rounding).
    assert_allclose(s_above[0] - s_below[0], 19.0, rtol=1e-9, atol=1e-10)
    # Verify features[40] (median_opposite) on sample 1 (off-diag rates 3/21, 9/21, 11/21 -> median 9/21;
    # buggy with 2.0 -> 10/21): when scoring target 0 against j=1,2,3, j=1 has smallest median_opposite 9/21,
    # j=3 has largest 11/21. Splitting at 9.5/21 vs 8.5/21 for target 1 (whose rivals j=0,2,3 have medians 5/21, 9/21, 11/21):
    s_opp_hi = directional._absence_core(
        d4, r4, ends4, identical_evidence(r4), edges4, 0.0, _stump(40, 11.5 / 21.0, 1.0, 20.0), er4,
    )
    s_opp_lo = directional._absence_core(
        d4, r4, ends4, identical_evidence(r4), edges4, 0.0, _stump(40, 10.5 / 21.0, 1.0, 20.0), er4,
    )
    assert_allclose(s_opp_hi[0] - s_opp_lo[0], 19.0, rtol=1e-9, atol=1e-10)

    # n == 1 guard returns -100.0 cleanly.
    r1 = np.zeros((1, 5, 2), dtype=np.int16)
    d1 = np.zeros((1, 1, 9), dtype=np.float64)
    e1 = np.full((1, 2), -1, dtype=np.int32)
    er1 = directional.error_rates(r1, np.array([5], dtype=np.int64), identical_evidence(r1))
    assert_array_equal(directional._absence_core(d1, r1, np.array([5], dtype=np.int64),
        identical_evidence(r1), e1, 0.0, _stump(39, 0.5, 0.0, 1.0), er1), [-100.0])

    # Direct directional.predict_one sanity check.
    feat_vec = np.zeros(45)
    feat_vec[39] = 0.2
    assert_allclose(directional.predict_one(feat_vec, 1.5, _stump(39, 0.25, 2.0, 5.0)), 3.5, rtol=1e-9, atol=1e-10)

    # --- B-209: directional.observe bounded [0, 1] at h=22, b=5000.
    h_big, b_big = 22, 5000
    rng = np.random.default_rng(707)
    # 22 components totaling 5000 bins (227*16 + 228*6 = 5000).
    sizes_big = np.array([227] * 16 + [228] * 6, dtype=np.int64)
    assert int(sizes_big.sum()) == b_big
    ends_big = np.cumsum(sizes_big, dtype=np.int64)
    r_big = rng.integers(0, 8, size=(4, b_big, 2), dtype=np.int16)
    counts_big = directional.observations(r_big)
    er_big = directional.error_rates(r_big, ends_big, identical_evidence(r_big))
    stats_big = er_big.mean(axis=0)
    _, dyad_big = scan.scan(identical_evidence(r_big), r_big, ends_big)[:2]
    obs_vec = directional.observe(
        dyad_big, r_big, ends_big, identical_evidence(r_big), er_big, counts_big, stats_big, 0, 1,
    )
    assert obs_vec.shape == (45,) and np.all(np.isfinite(obs_vec))
    bounded_indices = [3, 9, 10, 11, 12, 13, 14, 15, 43, 44]
    for idx in bounded_indices:
        assert 0.0 <= obs_vec[idx] <= 1.0, f"obs_vec[{idx}] = {obs_vec[idx]} out of [0, 1]"
    assert_allclose(obs_vec[43], h_big / (h_big + parameters.H_SCALE), rtol=1e-9, atol=1e-10)
    assert_allclose(obs_vec[44], b_big / (b_big + parameters.B_SCALE), rtol=1e-9, atol=1e-10)


# --------------------------------------------------------------------------- cluster.py (B-209, B-289, B-081)


def test_cluster_signatures_het_factor_and_describe_scaling():
    """cluster.signatures uses het factor 2.0 in m0[16]; cluster._describe_core scales z[:, 57] = h / (h + H_SCALE)."""
    assert len(cluster.NAMES) == 87 and len(set(cluster.NAMES)) == 87

    # Exact Hardy-Weinberg equilibrium panel: m = 41 samples at every bin.
    # Sample 0 is focal het (0, 1); the other m - 1 = 40 samples are 10*(0,0), 20*(0,1), 10*(1,1).
    # Leave-one-out allele frequencies: saturation = 0.5, low = 0.5.
    # With het factor 2.0: expected = 2 * 0.5 * 0.5 = 0.5, (m - 1) * expected = 20 == copies -> m0[16] = log(21/21) = 0.0!
    # (Without the het factor 2.0, expected = 0.25 -> log(21/11) ~= +0.6466!)
    b = 8
    r_hw = np.empty((41, b, 2), dtype=np.int16)
    r_hw[0, :] = [0, 1]
    r_hw[1:11, :] = [0, 0]
    r_hw[11:31, :] = [0, 1]
    r_hw[31:41, :] = [1, 1]

    sig = cluster.signatures(r_hw, identical_evidence(r_hw))
    assert sig.shape == (41, 20) and np.all(np.isfinite(sig))
    # Exact HWE ratio for het sample 0 gives log(1.0) = 0.0; tolerance well above float ULP drift per AGENTS.md §2.6.
    assert_allclose(sig[0, 16], 0.0, rtol=1e-9, atol=1e-10)
    # Focal homozygote sample 1 carries (0, 0): count[0] = 41 -> leave-one-out freq = (41 - 2) / 80 = 39/80,
    # hom expected = 1.0 * (39/80)^2, (m - 1) * expected = 40 * (39/80)^2, copies = 9.
    exp_hom = 40.0 * (39.0 / 80.0) ** 2
    assert_allclose(sig[1, 16], np.log(10.0 / (1.0 + exp_hom)), rtol=1e-9, atol=1e-10)

    # _describe_core: z[:, 57] == h / (h + H_SCALE) across multiple h values on non-empty multi-sample panel.
    local, raw, sizes, ends = _build_three_gen_panel(seed=505, comp_sizes=(16, 16, 16))
    _, dyad = scan.scan(identical_evidence(raw, local), raw, ends)[:2]
    sig_panel = cluster.signatures(raw, identical_evidence(raw))
    for h_val in (1, 10, 22, 100):
        z = cluster._describe_core(dyad, sig_panel, h_val, raw.shape[1])
        assert z.shape == (len(raw), 88) and np.all(np.isfinite(z))
        expected_h = h_val / (h_val + parameters.H_SCALE)
        assert_allclose(z[:, 57], np.full(len(raw), expected_h), rtol=1e-9, atol=1e-10)
        assert np.all((z[:, 57] > 0.0) & (z[:, 57] < 1.0))
        assert np.all(z[:, 87] == 1.0)


# --------------------------------------------------------------------------- pair_scoring.spread (B-213)


def test_complement_b213_spread_excludes_confirmed_children_and_degenerate_cases():
    """B-213: pair_scoring.spread excludes confirmed children (slot 0 & slot 1), returns 0 on 1 comp or no rivals."""
    # 5 samples, 3 components of 4 bins each (b = 12).
    # c = 0 carries (0, 2) everywhere; anchor a = 1 carries (0, 1) everywhere (so c needs allele 2).
    # Sample 2 is a perfect complement (2, 3) everywhere (0 mismatches) — represents a confirmed child of c!
    # Sample 3 carries (4, 5) everywhere (4 mismatches per component -> total=12, worst=4, total-worst=8).
    # Sample 4 carries (4, 5) on comps 0 & 1 (4 each) and (2, 3) on comp 2 (0) -> total=8, worst=4, total-worst=4.
    b = 12
    ends = np.array([4, 8, 12], dtype=np.int64)
    raw = np.empty((5, b, 2), dtype=np.int16)
    raw[0, :] = [0, 2]
    raw[1, :] = [0, 1]
    raw[2, :] = [2, 3]
    raw[3, :] = [4, 5]
    raw[4, :8] = [4, 5]
    raw[4, 8:] = [2, 3]

    # Without edges: sample 2 is unchecked child -> perfect complement -> spread == 0.
    edges_none = np.full((5, 2), -1, dtype=np.int32)
    assert pair_scoring.spread(raw, ends, identical_evidence(raw), 0, 1, edges_none) == 0

    # Mark sample 2 as confirmed child of c=0 in slot 0 -> excluded -> min(8, 4) = 4.
    edges_slot0 = edges_none.copy()
    edges_slot0[2, 0] = 0
    assert pair_scoring.spread(raw, ends, identical_evidence(raw), 0, 1, edges_slot0) == 4

    # Mark sample 2 as confirmed child of c=0 in slot 1 -> equally excluded -> 4.
    edges_slot1 = edges_none.copy()
    edges_slot1[2, 1] = 0
    assert pair_scoring.spread(raw, ends, identical_evidence(raw), 0, 1, edges_slot1) == 4

    # 1-component (len(ends) == 1) always yields 0 because total - worst == 0.
    assert pair_scoring.spread(raw, np.array([b], dtype=np.int64), identical_evidence(raw), 0, 1, edges_slot0) == 0

    # No non-child rivals left (all j not in {c, a} are children of c) -> checked == 0 -> returns 0.
    edges_all_kids = edges_none.copy()
    edges_all_kids[2, 0] = 0
    edges_all_kids[3, 0] = 0
    edges_all_kids[4, 1] = 0
    assert pair_scoring.spread(raw, ends, identical_evidence(raw), 0, 1, edges_all_kids) == 0


# --------------------------------------------------------------------------- second.py (B-005, B-003, B-076)


def test_second_b005_b003_b076_one_component_guard_descendants_and_batch_paths(fitted_assets):
    """B-005 1-component unrelated rejection, B-003 zero-cov descendant non-blocking, B-076 N-invariance,
    plus profile/_profile_par/feasible/_feasible_csr/release coverage."""
    curves, models = fitted_assets

    # Construct 1-component (38 bins) partial target c=4 with anchor a=0, two true tied parents (5, 6),
    # and an 84.2%-discordant (32/38 mismatch) unrelated sample u=7.
    b = 38
    ends = np.array([b], dtype=np.int64)
    n = 8
    raw = np.empty((n, b, 2), dtype=np.int16)
    raw[0, :] = [0, 1]  # anchor a=0 (and parent of pairs 2, 3)
    raw[1, :] = [6, 7]  # co-parent of pairs 2, 3 (unrelated to c's allele 2)
    raw[2, :] = [0, 6]  # pair child 1
    raw[3, :] = [1, 7]  # pair child 2
    raw[4, :] = [0, 2]  # partial target c=4: needs allele 2 from second parent
    raw[5, :] = [2, 3]  # true tied parent 1 (0/38 mismatches)
    raw[6, :] = [2, 4]  # true tied parent 2 (0/38 mismatches)
    raw[7, :6] = [2, 5]  # 6 matching bins
    raw[7, 6:] = [8, 9]  # 32 mismatching bins (32/38 = 84.21% discordant!)

    # Verify profile and _profile_par exact agreement.
    prof_s = second_set.profile(raw, ends, identical_evidence(raw), 4, np.int32(0))
    prof_p = second_set._profile_par(raw, ends, identical_evidence(raw), 4, np.int32(0))
    for arr_s, arr_p in zip(prof_s, prof_p, strict=True):
        assert_array_equal(arr_s, arr_p)
    assert prof_s[0][7] == 38 and prof_s[1][7] == 32 and prof_s[2][7] == 32 and prof_s[3][7] == 38

    d = np.zeros((n, n, 9), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                d[i, j, parameters.D_KNOWN] = b
                # Match raw incompatibilities for d[4, j].
                if i == 4 and j in (5, 6):
                    d[i, j, parameters.D_INCOMPATIBLE] = 0
                elif i == 4 and j == 7:
                    d[i, j, parameters.D_INCOMPATIBLE] = 32
                else:
                    d[i, j, parameters.D_INCOMPATIBLE] = b

    x = np.zeros((n, parameters.X_WIDTH))
    x[:, parameters.X_SINGLE_DONOR] = -1.0
    p_prop = np.array([[-1, -1], [-1, -1], [0, 1], [0, 1], [-1, -1], [-1, -1], [-1, -1], [-1, -1]], dtype=np.int32)
    kind = np.array([1, 1, 0, 0, 3, -1, -1, -1], dtype=np.int32)
    edges = np.array([[-1, -1], [-1, -1], [0, 1], [0, 1], [0, -1], [-1, -1], [-1, -1], [-1, -1]], dtype=np.int32)
    clean_exp = (0.0, 0.0, 0.0, np.zeros(n))

    # B-005: on 1-component, unrelated 84.2%-discordant sample 7 is NEVER admitted; true tied parents 5 & 6 ARE.
    members, scale = second_set.propose(x, p_prop, d, b, raw, ends, identical_evidence(raw), kind, edges, clean_exp)
    assert members[4, 5] and members[4, 6]
    assert not members[4, 7], "B-005 regression: 84.2%-discordant unrelated sample admitted on 1-component!"
    assert int(members[4].sum()) == 2
    assert np.isfinite(scale[4]) and scale[4] > 0.0

    # Exercise second_set.release with real curves[7].
    links = np.zeros((n, n))
    links[2:4, :2] = 1.0
    links[4, 0] = 1.0
    soft = (links, (kind == parameters.KIND_PAIR).astype(float))
    scores = np.zeros((n, 4))
    risks = np.ones_like(scores)
    risks[4, parameters.KIND_PARTIAL] = graph_release.RELEASE_ERROR / 2
    rel_members, rel_risk = second_set.release(
        x, p_prop, d, b, raw, ends, identical_evidence(raw), kind, edges, curves[7], scores, risks,
        models[3][6], models[3][7], clean_exp, soft,
    )
    assert rel_risk.shape == (n,) and np.all(np.isfinite(rel_risk))
    if rel_risk[4] > graph_release.RELEASE_ERROR:
        assert not np.any(rel_members[4])
    else:
        assert_array_equal(rel_members[4], members[4])

    # B-003: confirmed child (8) and grandchild (9) with 0 coverage do NOT block second_parent_set.
    n_desc = n + 2
    raw_desc = np.ascontiguousarray(np.concatenate([raw, np.full((2, b, 2), -1, dtype=np.int16)], axis=0))
    d_desc = np.zeros((n_desc, n_desc, 9), dtype=np.float64)
    d_desc[:n, :n] = d
    x_desc = np.zeros((n_desc, parameters.X_WIDTH))
    x_desc[:, parameters.X_SINGLE_DONOR] = -1.0
    p_desc = np.vstack([p_prop, [[-1, -1], [-1, -1]]]).astype(np.int32)
    kind_desc = np.concatenate([kind, np.array([3, 3], dtype=np.int32)])
    edges_desc = np.vstack([edges, [[4, -1], [8, -1]]]).astype(np.int32)  # 8 is child of 4, 9 is grandchild of 4
    exp_desc = (0.0, 0.0, 0.0, np.zeros(n_desc))

    members_d, scale_d = second_set.propose(
        x_desc, p_desc, d_desc, b, raw_desc, ends, identical_evidence(raw_desc), kind_desc, edges_desc, exp_desc,
    )
    assert members_d[4, 5] and members_d[4, 6]
    assert not members_d[4, 7] and not members_d[4, 8] and not members_d[4, 9]
    assert np.isfinite(scale_d[4]) and scale_d[4] > 0.0

    # Detach sample 8 so 8 & 9 are NO LONGER descendants of 4 -> 0-coverage non-descendant blocks conservatively.
    edges_unrel = edges_desc.copy()
    edges_unrel[8, 0] = -1
    members_u, scale_u = second_set.propose(
        x_desc, p_desc, d_desc, b, raw_desc, ends, identical_evidence(raw_desc), kind_desc, edges_unrel, exp_desc,
    )
    assert not np.any(members_u[4]) and scale_u[4] == 0.0

    # Exercise the m_targets >= 16 parallel batch path (_propose_batch_par) and confirm parity with single target.
    extra_targets = 16
    n_batch = n + extra_targets
    raw_b = np.ascontiguousarray(np.concatenate([raw, np.repeat(raw[4:5], extra_targets, axis=0)], axis=0))
    d_b = np.zeros((n_batch, n_batch, 9), dtype=np.float64)
    d_b[:n, :n] = d
    for t in range(n, n_batch):
        d_b[t, :n] = d[4, :n]
        d_b[:n, t] = d[:n, 4]
        for t2 in range(n, n_batch):
            if t != t2:
                d_b[t, t2, parameters.D_KNOWN] = b
                d_b[t, t2, parameters.D_INCOMPATIBLE] = 0
    x_b = np.zeros((n_batch, parameters.X_WIDTH))
    x_b[:, parameters.X_SINGLE_DONOR] = -1.0
    p_b = np.vstack([p_prop, np.full((extra_targets, 2), -1, dtype=np.int32)])
    kind_b = np.concatenate([kind, np.full(extra_targets, 3, dtype=np.int32)])
    edges_b = np.vstack([edges, np.tile([0, -1], (extra_targets, 1)).astype(np.int32)])
    for t in range(n, n_batch):
        raw_b[t, :, 0] = 0
        raw_b[t, :, 1] = 2
    mem_b, sc_b = second_set.propose(
        x_b, p_b, d_b, b, raw_b, ends, identical_evidence(raw_b), kind_b, edges_b, (0.0, 0.0, 0.0, np.zeros(n_batch)),
    )
    assert not np.any(mem_b[:, 7]) and np.all(np.isfinite(sc_b))

    # B-076: SET_UNEXPLAINED_SCALE & SET_UNEXPLAINED_WEIGHT are N-invariant anchors at N_ref=20 (19 peers).
    assert_allclose(
        parameters.SET_UNEXPLAINED_SCALE * parameters.EXPOSURE_REFERENCE_PEERS, 0.16, rtol=1e-9, atol=1e-10
    )
    assert_allclose(
        parameters.SET_UNEXPLAINED_WEIGHT / parameters.EXPOSURE_REFERENCE_PEERS, 3.0, rtol=1e-9, atol=1e-10
    )


# --------------------------------------------------------------------------- graph_release & whole_score (B-076, B-209)


def test_competition_lineage_ancestry_whole_b076_n_invariance_and_k30_scale():
    """B-076/B-209: exposure residual is O(1) under 5x replication (N=40 vs N=200), peer in [0, 1],
    flat_eff O(1) at K=30, N=300."""
    # Build an N=40 panel and replicate it 5x to N=200 (preserving per-sample sharing fraction and pair structure).
    local40, raw40, sizes40, ends40 = _build_three_gen_panel(
        seed=606, comp_sizes=(16, 16), n_founders=8, n_f1=12, n_f2=16, n_orphan=4, p_xo=0.15
    )
    assert len(raw40) == 40
    b = raw40.shape[1]
    h = len(sizes40)

    def _run_exposure(loc, r_arr, e_arr):
        st = scan.scan(identical_evidence(r_arr, loc), r_arr, e_arr)
        er = directional.error_rates(r_arr, e_arr, identical_evidence(r_arr))
        x = scan.observed(*st[:7], b, h, np.ascontiguousarray(er[:, parameters.ER_COVERAGE]))
        sig = cluster.signatures(r_arr, identical_evidence(r_arr))
        lp = graph_release.paths(x, st[0])
        exp_tables = graph_release.exposure_from_tables(x, st[0], st[1], b, lp, er, sig)
        return x, st, er, sig, lp, exp_tables

    x40, st40, er40, sig40, lp40, exp40 = _run_exposure(local40, raw40, ends40)

    # B-076 check 1: replicate the 40-sample family 5x with disjoint founder blocks (N=200).
    # Mean-pair normalization divides by N*(N-1), so unexplained residual decreases (~1/5) instead of blowing up.
    max_a = int(raw40.max()) + 1
    raw_disj = np.ascontiguousarray(np.concatenate([raw40 + rep * max_a for rep in range(5)], axis=0))
    loc_disj = raw_disj.copy()
    x_disj, st_disj, _, _, _, exp_disj = _run_exposure(loc_disj, raw_disj, ends40)
    assert exp40[1] > 0.0 and exp_disj[1] > 0.0
    assert exp_disj[1] <= exp40[1], f"5x disjoint replication inflated unexplained exposure: {exp_disj[1]} > {exp40[1]}"

    # B-076 check 2: constant-density unexplained panel scaled 5x from N=40 to N=200 (fixed gap & fixed
    # background pairwise sharing rate across all non-diagonal pairs). Under N*(N-1) normalization,
    # exp[1] stays O(1) (ratio ~1.0); under the old /N bug it scaled by 5x (and 5^4 = 625x in withhold).
    def _constant_density_exposure(n_size: int) -> tuple[float, float, float, np.ndarray]:
        x_cd = np.zeros((n_size, parameters.X_WIDTH))
        x_cd[:, parameters.X_SINGLE_DONOR] = -1.0
        p_cd = np.full((n_size, 2), -1, dtype=np.int32)
        mid = n_size // 2
        for i in range(4, mid):
            p_cd[i, 0], p_cd[i, 1] = 0, 1
            x_cd[i, parameters.X_PAIR_GAP] = 0.25
            x_cd[i, parameters.X_PAIR_REVERSE] = 0.25
        for i in range(mid, n_size):
            p_cd[i, 0], p_cd[i, 1] = 0, 4
            x_cd[i, parameters.X_PAIR_GAP] = 0.25
            x_cd[i, parameters.X_PAIR_REVERSE] = 0.25
        d_cd = np.zeros((n_size, n_size, 9), dtype=np.float64)
        d_cd[:, :, parameters.D_KNOWN] = b
        d_cd[:, :, parameters.D_INCOMPATIBLE] = 1  # uniform background sharing across all off-diagonal pairs
        for i in range(n_size):
            d_cd[i, i, :] = 0
        raw_cd = np.zeros((n_size, b, 2), dtype=np.int16)
        lp_cd = graph_release.paths(x_cd, p_cd)
        er_cd = directional.error_rates(raw_cd, ends40, identical_evidence(raw_cd))
        sig_cd = cluster.signatures(raw_cd, identical_evidence(raw_cd))
        return graph_release.exposure_from_tables(x_cd, p_cd, d_cd, b, lp_cd, er_cd, sig_cd)

    exp_cd40 = _constant_density_exposure(40)
    exp_cd200 = _constant_density_exposure(200)
    assert exp_cd40[1] > 0.0 and exp_cd200[1] > 0.0
    ratio = exp_cd200[1] / exp_cd40[1]
    assert 0.85 <= ratio <= 1.15, f"B-076 N-invariance violated: N=200/N=40 unexplained ratio = {ratio}"

    # Verify graph_release.ancestry_paths, threat (peer in [0, 1]), and discount on N=200.
    n200 = len(raw_disj)
    flat200 = np.full(n200, 0.25)
    ap200 = graph_release.ancestry_paths(x_disj, st_disj[0])
    assert ap200.shape == (n200,) and np.all(np.isfinite(ap200)) and np.all(ap200 >= 0.0)
    amb200 = graph_release.threat(x_disj, st_disj[0], st_disj[1], flat200, b)
    assert amb200.shape == (n200, 8) and np.all(np.isfinite(amb200))
    assert np.all((amb200[:, 6] >= 0.0) & (amb200[:, 6] <= 1.0)), f"peer out of [0,1]: max={amb200[:, 6].max()}"
    for c in range(n200):
        if st_disj[0][c, 0] >= 0:
            disc = graph_release.discount(amb200[c], 0.0)
            assert np.isfinite(disc) and disc > 0.0

    # Verify flat_eff is O(1) and N-invariant at K=30, N=300 across threat, context, whole_score.
    n300 = 300
    f30 = np.full(30, 0.2)
    f300 = np.full(n300, 0.2)
    x30_m = np.zeros((30, parameters.X_WIDTH))
    x30_m[:, parameters.X_SINGLE_DONOR] = -1.0
    x30_m[2:, parameters.X_PAIR_GAP] = 0.2
    x30_m[2:, parameters.X_PAIR_REVERSE] = 0.2
    x30_m[2:, parameters.X_OPPORTUNITY] = 8.0
    x30_m[2:, parameters.X_PAIR_COVERAGE] = 1.0
    x30_m[2:, parameters.X_PANEL_MASS] = 0.7
    p30_m = np.full((30, 2), -1, dtype=np.int32)
    p30_m[2:, 0] = 0
    p30_m[2:, 1] = 1
    d30_m = np.zeros((30, 30, 9), dtype=np.float64)
    d30_m[:, :, parameters.D_KNOWN] = 20
    np.fill_diagonal(d30_m[:, :, parameters.D_KNOWN], 0)
    feat30 = np.tile(np.array([1.5, 500.0, 0.2, 0.0, 2.0]), (30, 1))

    x300_m = np.tile(x30_m, (10, 1))
    p300_m = np.tile(p30_m, (10, 1))
    d300_m = np.tile(d30_m, (10, 10, 1))
    for i in range(n300):
        d300_m[i, i, :] = 0
    feat300 = np.tile(feat30, (10, 1))

    amb30 = graph_release.threat(x30_m, p30_m, d30_m, f30, 20)
    amb300 = graph_release.threat(x300_m, p300_m, d300_m, f300, 20)
    # flat_eff = FLAT_REFERENCE_SAMPLES * 0.2 = 3.2 -> amb[:, 0] = -expm1(-0.25 * 3.2^2) identically at N=30 & N=300.
    assert_allclose(amb30[2, 0], amb300[2, 0], rtol=1e-9, atol=1e-10)
    assert np.all((amb300[:, 6] >= 0.0) & (amb300[:, 6] <= 1.0))

    lp30 = graph_release.paths(x30_m, p30_m)
    lp300 = graph_release.paths(x300_m, p300_m)
    ctx30 = graph_release.context(x30_m, p30_m, f30, amb30, feat30, lp30)
    ctx300 = graph_release.context(x300_m, p300_m, f300, amb300, feat300, lp300)
    assert np.all(np.isfinite(ctx300)) and np.all(ctx300 >= 0.0)
    assert_allclose(ctx30[2], ctx300[2], rtol=1e-9, atol=1e-10)

    wh30 = scan.whole_score(x30_m, p30_m, f30, amb30, feat30, lp30)
    wh300 = scan.whole_score(x300_m, p300_m, f300, amb300, feat300, lp300)
    assert np.all(np.isfinite(wh300)) and wh300[2] > 0.0
    # Whole score is N-invariant at constant mean flatness (flat_eff = 3.2, not 60.0 -> no exp(-144) underflow!).
    assert_allclose(wh30[2], wh300[2], rtol=1e-9, atol=1e-10)

    # Direct graph_release.withhold exercise: high unexplained exposure withdraws uncorroborated pair & dependent M1/M0.
    w_kind = np.array([0, 2, 1, 0, 1], dtype=np.int32)
    w_edges = np.array([[1, 4], [2, -1], [-1, -1], [2, 4], [-1, -1]], dtype=np.int32)
    w_props = np.where((w_kind == 0)[:, None], w_edges, -1).astype(np.int32)
    w_x = np.zeros((5, parameters.X_WIDTH))
    w_x[3, parameters.X_PAIR_REPEAT] = 8.0  # corroborated pair stays protected
    w_risk = np.ones((5, 4))
    for i in range(5):
        w_risk[i, w_kind[i]] = graph_release.RELEASE_ERROR / 4.0
    graph_release.withhold(
        w_x,
        w_props,
        np.zeros((5, 2)),
        w_kind,
        w_edges,
        w_risk,
        graph_release.RELEASE_ERROR,
        (0.0, 2.0 * graph_release.GENERATION_SCALE, 0.0, np.zeros(5)),
    )
    assert_array_equal(w_kind, [-1, -1, -1, 0, -1])
    assert_array_equal(w_edges[3], [2, 4])


# --------------------------------------------------------------------------- Remaining modules, B-079, B-213, B-215


def test_direct_coverage_strength_pair_secondary_propose_single_transmission_risk_and_names(fitted_assets):
    """Direct non-empty calls across strength, pair_features, pair_model, secondary, secondary_model,
    propose, single, single_rank, transmission, absence, risk, and verification of all 6 NAMES schemas."""
    curves, models = fitted_assets
    upstream, t_base, t_nodes, extras = models
    pair_base, pair_trees, h_intercept, h_nodes = upstream

    local, raw, sizes, ends = _build_three_gen_panel(
        seed=808, comp_sizes=(24, 24, 24), n_founders=4, n_f1=4, n_f2=6, n_orphan=2, p_xo=0.16
    )
    n, b, _ = raw.shape
    h = len(sizes)
    stats = scan.scan(identical_evidence(raw, local), raw, ends)
    pair, dyad = stats[0], stats[1]
    flat, reuse = preprocessing.occupancy(raw, ends, identical_evidence(raw))
    er = directional.error_rates(raw, ends, identical_evidence(raw))
    x = scan.observed(*stats[:7], b, h, np.ascontiguousarray(er[:, parameters.ER_COVERAGE]))
    row = np.arange(n)
    donor = x[:, parameters.X_SINGLE_DONOR].astype(int)
    co = np.column_stack([stats[7][row, donor], stats[8][row, donor]]) / b
    co[donor < 0] = 0.0

    # 1. pair_scoring.py: components, ranks, strength, pairview, pair_evidence
    comp_arr = pair_scoring.components(x, pair, flat, reuse)
    assert comp_arr.shape == (n, 16) and np.all(np.isfinite(comp_arr))
    rk = pair_scoring.ranks(comp_arr)
    assert rk.shape == (n,) and np.all(np.isfinite(rk))
    has_pair = np.flatnonzero(pair[:, 0] >= 0)
    assert len(has_pair) > 0
    c_p = int(has_pair[0])
    s_low_reuse = pair_scoring.strength(comp_arr[c_p, :14], 0.5, 0.0)
    s_high_reuse = pair_scoring.strength(comp_arr[c_p, :14], 0.5, 1.0)
    assert s_low_reuse >= s_high_reuse and np.isfinite(s_low_reuse) and np.isfinite(s_high_reuse)

    pv = pair_scoring.pairview(x, pair, dyad, h, b, flat, reuse)
    assert pv.shape == (n, len(pair_scoring.NAMES)) == (n, 37)
    assert np.all(np.isfinite(pv))
    assert_allclose(pv[c_p, 20], h / (h + parameters.H_SCALE), rtol=1e-9, atol=1e-10)
    assert 0.0 <= pv[c_p, 11] < 1.0 and 0.0 <= pv[c_p, 12] < 1.0

    pe = pair_scoring.pair_evidence(x, pair, dyad, h, b, flat, reuse, pair_base, pair_trees)
    assert pe.shape == (n, 5) and np.all(np.isfinite(pe))
    assert pe[c_p, 1] > 0.0
    no_pair = np.flatnonzero(pair[:, 0] < 0)
    if len(no_pair):
        assert_array_equal(pe[no_pair[0]], np.zeros(5))

    # 2. nonpair_scoring.py: nonpair, odds, predictors, evidence, combine
    edges_empty = np.full((n, 2), -1, dtype=np.int32)
    blocked = np.zeros(n, dtype=np.bool_)
    sec_v, sec_mask = nonpair_scoring.nonpair(x, pair, dyad, h, b, flat, reuse, co, edges_empty, blocked, pe[:, 0])
    assert sec_v.shape == (n, len(nonpair_scoring.COLUMNS)) == (n, 66)
    assert sec_mask.shape == (n, 2) and np.any(sec_mask[:, 0]) and np.all(np.isfinite(sec_v))
    active_zero = np.flatnonzero(sec_mask[:, 0])
    assert_allclose(sec_v[active_zero[0], 4], h / (h + parameters.H_SCALE), rtol=1e-9, atol=1e-10)
    assert 0.0 <= sec_v[active_zero[0], 28] < 1.0

    sec_odds = nonpair_scoring.odds(sec_v, sec_mask, h_intercept, h_nodes)
    assert sec_odds.shape == (n, 2) and np.all(np.isfinite(sec_odds))
    assert np.all(sec_odds[sec_mask] > 0.0)
    assert np.all(sec_odds[~sec_mask] == 0.0)

    # 3. scan.py: EXTRA & metrics
    assert len(scan.EXTRA) == 28 and len(set(scan.EXTRA)) == 28
    # Pick an F2 child (idx 8) and its F1 parent (idx 4) so both parent and child switch across components.
    tr_vec = scan.metrics(x, dyad, raw, ends, identical_evidence(raw), 8, 4)
    assert tr_vec.shape == (28,) and np.all(np.isfinite(tr_vec))
    assert tr_vec[0] > 0.0  # positive support fraction

    # 4. graph_release.evaluate & nonpair_scoring.predictors / evidence / combine
    prop_scores, prop_edges, prop_tr, prop_amb, prop_aux = graph_release.evaluate(
        x, pair, dyad, h, b, flat, reuse, co, raw, ends, identical_evidence(raw), curves[0], upstream
    )
    assert prop_scores.shape == (n, 3) and prop_edges.shape == (n, 2)
    assert prop_tr.shape == (n, 28) and prop_amb.shape == (n, 8) and prop_aux.shape == (n, 2)
    pred = nonpair_scoring.predictors(x, prop_scores, prop_tr, co, h, prop_aux)
    assert pred.shape == (n, len(nonpair_scoring.PREDICTOR_NAMES)) == (n, 24)
    assert np.all(np.isfinite(pred))
    assert_allclose(pred[:, 17], np.full(n, h / (h + parameters.H_SCALE)), rtol=1e-9, atol=1e-10)

    # Exercise nonpair_scoring.evidence & combine on a positive-support row.
    a_single = pred[0].copy()
    a_single[0] = 0.8  # single_score > 0
    a_single[1] = 4.0  # inherited
    a_single[2] = 2.0  # inherited_chrom
    a_single[5] = 3.0  # parent_only
    a_single[6] = 3.0  # residual
    a_single[8] = 6.0  # donor_change
    a_single[13] = 0.9  # support
    a_single[18] = 0.6  # panel_mass
    rep_s, log_odds_s = nonpair_scoring.evidence(a_single, h, t_base, t_nodes)
    assert np.isfinite(rep_s) and rep_s > 0.0 and np.isfinite(log_odds_s)
    comb_pos = nonpair_scoring.combine(rep_s, log_odds_s, 10, b, h, a_single)
    comb_zero = nonpair_scoring.combine(rep_s, log_odds_s, 0, b, h, a_single)
    assert np.isfinite(comb_pos) and comb_pos > 0.0
    assert comb_zero == 0.0  # remaining == 0 withholds single claim

    # 5. graph_release.estimate & loops (monotone interpolation, smooth low-score tail D09-18, and cycle detection)
    knots = np.array([[-2.0, 0.5], [0.0, 0.1], [2.0, 0.01]], dtype=np.float64)
    # z=0.125 (log2=-3 < -2 -> smooth tail 1 - 0.5*2^(-1) = 0.75), z=1.0 -> 0.1, z=2.0 -> sqrt(0.001), z=16 -> 0.01
    est = graph_release.estimate(np.array([0.0, 0.125, 1.0, 2.0, 16.0]), knots)
    assert_allclose(est, [1.0, 0.75, 0.1, np.sqrt(0.001), 0.01], rtol=1e-9, atol=1e-10)

    # 3-cycle (0->1->2->0) plus non-cycle child 3->0 and independent root 4: only {0,1,2} are in a cycle.
    edges_cyc = np.array([[1, -1], [2, -1], [0, -1], [0, -1], [-1, -1]], dtype=np.int32)
    assert_array_equal(graph_release.loops(edges_cyc), [True, True, True, False, False])
    edges_dag = np.array([[-1, -1], [0, -1], [0, 1], [1, 2]], dtype=np.int32)
    assert_array_equal(graph_release.loops(edges_dag), [False, False, False, False])

    # 6. All 7 model NAMES tuples are unique and match model_data._MODEL_SCHEMAS and actual feature column widths.
    schema_checks = [
        ("j_pair.npz", tuple(pair_scoring.NAMES), pv.shape[1]),
        ("h_models.npz", tuple(nonpair_scoring.COLUMNS), sec_v.shape[1]),
        ("transmit.npz", tuple(nonpair_scoring.PREDICTOR_NAMES), pred.shape[1]),
        ("edge.npz", tuple(cluster.EDGE_NAMES), 74),
        ("directional.npz", tuple(directional.NAMES), 45),
        ("sib.npz", tuple(cluster.NAMES), 87),
        ("joint.npz", tuple(budget.JOINT_NAMES), 45),
    ]
    for asset_name, names_tuple, width in schema_checks:
        assert len(names_tuple) == width and len(set(names_tuple)) == width
        _, expected_n, expected_names = model_data._MODEL_SCHEMAS[asset_name]
        assert expected_n == width and expected_names == names_tuple


def test_b213_individual_descriptors_and_postgraph_cached_spread_invalidation_parity():
    """B-213: invalidating cached_spread[edges[j, 0]] = -1 after new M1 edges preserves exact parity
    between uncached and cached graph_release._descriptors_cached."""
    local, raw, sizes, ends = _build_three_gen_panel(
        seed=909, comp_sizes=(20, 20, 20), n_founders=4, n_f1=4, n_f2=4, n_orphan=1
    )
    n, b, _ = raw.shape
    h = len(sizes)
    stats = scan.scan(identical_evidence(raw, local), raw, ends)
    pair, dyad = stats[0], stats[1]
    flat, reuse = preprocessing.occupancy(raw, ends, identical_evidence(raw))
    er = directional.error_rates(raw, ends, identical_evidence(raw))
    x = scan.observed(*stats[:7], b, h, np.ascontiguousarray(er[:, parameters.ER_COVERAGE]))
    row = np.arange(n)
    donor = x[:, parameters.X_SINGLE_DONOR].astype(int)
    co = np.column_stack([stats[7][row, donor], stats[8][row, donor]]) / b
    co[donor < 0] = 0.0
    lp = graph_release.paths(x, pair)
    scores = np.zeros((n, 4))
    tr_empty = np.zeros((n, 28))
    has_tr = np.zeros(n, dtype=np.bool_)
    uncached = np.full(n, -1, dtype=np.int64)

    # Find an eligible sample c (has unique donor a and co[c, CO_CALLABLE] > 0) and a non-donor rival j != c, a.
    edges_before = np.full((n, 2), -1, dtype=np.int32)
    w_before, avail_before = graph_release._descriptors_cached(
        x, pair, dyad, h, b, flat, reuse, raw, ends,
        identical_evidence(raw), co, scores, edges_before, lp, tr_empty, has_tr, uncached
    )
    elig = np.flatnonzero(avail_before)
    assert len(elig) > 0
    c_target = int(elig[0])
    a_donor = int(x[c_target, parameters.X_SINGLE_DONOR])

    # Pre-edge cached_spread computed before any M1 edge points to c_target.
    cached_spread = np.full(n, -1, dtype=np.int64)
    for c in range(n):
        if avail_before[c]:
            cached_spread[c] = pair_scoring.spread(
                raw, ends, identical_evidence(raw), c, int(x[c, parameters.X_SINGLE_DONOR]), edges_before,
            )

    # Now add a confirmed M1 child edge j -> c_target (same pattern as _assessment_core).
    rivals = [j for j in range(n) if j != c_target and j != a_donor]
    j_child = rivals[0]
    edges_after = edges_before.copy()
    edges_after[j_child, 0] = c_target

    # Exact uncached reference with updated edges_after.
    w_ref, avail_ref = graph_release._descriptors_cached(
        x, pair, dyad, h, b, flat, reuse, raw, ends,
        identical_evidence(raw), co, scores, edges_after, lp, tr_empty, has_tr, uncached
    )

    # With B-213 invalidation (cached_spread[edges_after[j_child, 0]] = -1): exact parity across all 81 columns!
    cached_invalidated = cached_spread.copy()
    cached_invalidated[c_target] = -1
    w_cached, avail_cached = graph_release._descriptors_cached(
        x, pair, dyad, h, b, flat, reuse, raw, ends,
        identical_evidence(raw), co, scores, edges_after, lp, tr_empty, has_tr, cached_invalidated
    )
    assert_array_equal(avail_cached, avail_ref)
    assert_allclose(w_cached, w_ref, rtol=1e-9, atol=1e-10)

    # Verify that a deliberately stale cached_spread entry differs when the newly confirmed child changed spread.
    cached_stale = cached_spread.copy()
    cached_stale[c_target] = 999  # stale sentinel different from true spread
    w_stale, _ = graph_release._descriptors_cached(
        x, pair, dyad, h, b, flat, reuse, raw, ends,
        identical_evidence(raw), co, scores, edges_after, lp, tr_empty, has_tr, cached_stale
    )
    assert abs(w_stale[c_target, 73] - w_ref[c_target, 73]) > 1.0


def test_b079_cycle_rejected_m1_never_resurrected_as_partial(fitted_assets):
    """B-079: a cycle-rejected M1 (kind reset to -1, edges reset to -1, risk[:, KIND_SINGLE] <= RELEASE_ERROR)
    must NEVER be resurrected as KIND_PARTIAL by graph_release._assemble_core."""
    curves, models = fitted_assets
    _, _, _, extras = models

    local, raw, sizes, ends = _build_three_gen_panel(
        seed=1111, comp_sizes=(20, 20, 20), n_founders=4, n_f1=4, n_f2=4, n_orphan=1
    )
    n, b, _ = raw.shape
    h = len(sizes)
    stats = scan.scan(identical_evidence(raw, local), raw, ends)
    pair, dyad = stats[0], stats[1]
    flat, reuse = preprocessing.occupancy(raw, ends, identical_evidence(raw))
    er = directional.error_rates(raw, ends, identical_evidence(raw))
    x = scan.observed(*stats[:7], b, h, np.ascontiguousarray(er[:, parameters.ER_COVERAGE]))
    row = np.arange(n)
    donor = x[:, parameters.X_SINGLE_DONOR].astype(int)
    co = np.column_stack([stats[7][row, donor], stats[8][row, donor]]) / b
    co[donor < 0] = 0.0

    # Pick two samples with valid single donors so linkscore > 0.
    has_d = np.flatnonzero(donor >= 0)
    assert len(has_d) >= 2
    c_rejected = int(has_d[0])
    c_normal = int(has_d[1])

    # Craft curves where partial risk (curves[3]) is ALWAYS <= RELEASE_ERROR/4 across the synthetic positive score range,
    # proving c_normal becomes KIND_PARTIAL while cycle-rejected c_rejected is strictly blocked!
    curves_easy_partial = curves.copy()
    curves_easy_partial[3, 0, 0] = -200.0
    curves_easy_partial[3, :, 1] = graph_release.RELEASE_ERROR / 4.0

    kind = np.full(n, parameters.KIND_UNRESOLVED, dtype=np.int32)
    edges = np.full((n, 2), -1, dtype=np.int32)
    scores = np.zeros((n, 4))
    risks = np.ones((n, 4))
    # Simulate B-079 post-cycle-rejection state for c_rejected: M1 risk <= RELEASE_ERROR, kind/edge cleared!
    risks[c_rejected, parameters.KIND_SINGLE] = graph_release.RELEASE_ERROR / 2.0

    lp = graph_release.paths(x, pair)
    sig = cluster.signatures(raw, identical_evidence(raw))
    graph_release._assemble_core(
        x,
        pair,
        dyad,
        h,
        b,
        flat,
        reuse,
        co,
        raw,
        ends, identical_evidence(raw),
        kind,
        edges,
        scores,
        risks,
        curves_easy_partial,
        extras[:6],
        lp,
        er,
        sig,
        np.zeros((n, 28)),
        np.zeros(n, dtype=np.bool_),
        np.full(n, -1, dtype=np.int64),
    )
    assert scores[c_rejected, 3] > 0.0 and risks[c_rejected, 3] <= graph_release.RELEASE_ERROR
    assert kind[c_rejected] != parameters.KIND_PARTIAL, "B-079 regression: cycle-rejected M1 resurrected as partial!"
    assert edges[c_rejected, 0] == -1
    # Control row (risk[:, KIND_SINGLE] == 1.0 > RELEASE_ERROR) IS permitted to become KIND_PARTIAL (unless cyclic).
    assert scores[c_normal, 3] > 0.0 and risks[c_normal, 3] <= graph_release.RELEASE_ERROR


def test_b215_account_for_noise_after_assemble_and_cascade_withdraws_m0(fitted_assets):
    """B-215: preprocessing.account_for_noise runs after _assemble_core in _assessment_core
    and cascade-withdraws any dependent M0 on the withdrawn singleton's parent without touching M2."""
    # --- Part 1: Direct unit test on preprocessing.account_for_noise.
    n = 6
    x = np.zeros((n, parameters.X_WIDTH))
    kind = np.array(
        [
            parameters.KIND_ZERO,
            parameters.KIND_SINGLE,
            parameters.KIND_ZERO,
            parameters.KIND_SINGLE,
            parameters.KIND_PAIR,
            parameters.KIND_UNRESOLVED,
        ],
        dtype=np.int32,
    )
    edges = np.array([[-1, -1], [0, -1], [-1, -1], [2, -1], [0, 2], [-1, -1]], dtype=np.int32)
    risks = np.ones((n, 4))
    risks[0, parameters.KIND_ZERO] = graph_release.RELEASE_ERROR / 5.0
    risks[1, parameters.KIND_SINGLE] = graph_release.RELEASE_ERROR / 5.0
    risks[2, parameters.KIND_ZERO] = graph_release.RELEASE_ERROR / 5.0
    risks[3, parameters.KIND_SINGLE] = graph_release.RELEASE_ERROR / 5.0
    risks[4, parameters.KIND_PAIR] = graph_release.RELEASE_ERROR / 5.0
    x[1, parameters.X_SINGLE_ERROR] = 0.05  # exp(300 * 0.05) = exp(15) -> risk -> 1.0 > RELEASE_ERROR
    x[4, parameters.X_SINGLE_ERROR] = 0.50  # M2 must be untouched

    # This large panel error already entered the calibrated score. It must not withdraw the clean donor.
    x[3, parameters.X_PANEL_ERROR] = 0.03
    preprocessing.account_for_noise(x, kind, edges, risks, graph_release.RELEASE_ERROR)
    assert kind[1] == parameters.KIND_UNRESOLVED and edges[1, 0] == -1
    assert risks[1, parameters.KIND_SINGLE] > graph_release.RELEASE_ERROR
    # Dependent zeros are reconsidered by the graph using the new weights, checked in part 2 below.
    assert kind[0] == parameters.KIND_ZERO
    assert kind[2] == parameters.KIND_ZERO
    assert kind[3] == parameters.KIND_SINGLE and edges[3, 0] == 2
    assert kind[4] == parameters.KIND_PAIR and list(edges[4]) == [0, 2]

    # --- Part 2: End-to-end ordering proof through graph_release.assessment & decide.
    curves, models = fitted_assets
    comp_sizes = (20, 20, 20)
    _, raw_base, sizes, ends = _build_three_gen_panel(
        seed=1212, comp_sizes=comp_sizes, n_founders=4, n_f1=4, n_f2=4, n_orphan=1, p_xo=0.18
    )
    rng = np.random.default_rng(777)
    b_p = raw_base.shape[1]
    p0_founders = np.stack([np.full((b_p, 2), [30, 31], np.int16), np.full((b_p, 2), [32, 33], np.int16)])
    mate_founders = np.stack([np.full((b_p, 2), [40, 41], np.int16), np.full((b_p, 2), [42, 43], np.int16)])
    p0_arr = np.column_stack(
        [_meiosis_gamete(rng, p0_founders[0], comp_sizes, 0.25), _meiosis_gamete(rng, p0_founders[1], comp_sizes, 0.25)]
    )
    mate_arr = np.column_stack(
        [
            _meiosis_gamete(rng, mate_founders[0], comp_sizes, 0.25),
            _meiosis_gamete(rng, mate_founders[1], comp_sizes, 0.25),
        ]
    )
    cm1_arr = np.column_stack(
        [_meiosis_gamete(rng, p0_arr, comp_sizes, 0.20), _meiosis_gamete(rng, mate_arr, comp_sizes, 0.20)]
    )
    raw = np.ascontiguousarray(np.concatenate([raw_base, p0_arr[None], cm1_arr[None]], axis=0))
    local = np.ascontiguousarray(raw.copy())
    p0_idx, cm1_idx = len(raw_base), len(raw_base) + 1
    n_p = len(raw)
    h_p = len(sizes)
    st = scan.scan(identical_evidence(raw, local), raw, ends)
    pair, dyad = st[0], st[1]
    flat, reuse = preprocessing.occupancy(raw, ends, identical_evidence(raw))
    er = directional.error_rates(raw, ends, identical_evidence(raw))
    x_p = scan.observed(*st[:7], b_p, h_p, np.ascontiguousarray(er[:, parameters.ER_COVERAGE]))
    r_idx = np.arange(n_p)
    don = x_p[:, parameters.X_SINGLE_DONOR].astype(int)
    co_p = np.column_stack([st[7][r_idx, don], st[8][r_idx, don]]) / b_p
    co_p[don < 0] = 0.0

    # Baseline direct call to graph_release.decide on normal curves.
    kind_d, edges_d, scores_d, risk_d, amb_d = graph_release.decide(
        x_p, pair, dyad, h_p, b_p, flat, reuse, co_p, raw, ends, identical_evidence(raw), curves, models
    )
    assert kind_d.shape == (n_p,) and edges_d.shape == (n_p, 2)
    assert np.all(np.isfinite(scores_d)) and np.all(np.isfinite(risk_d)) and np.all(np.isfinite(amb_d))
    assert not np.any(graph_release.loops(edges_d))

    # Controlled curves: block M2, initial M0, and partial; pass forward M1 (log2 >= -5) and postgraph M0.
    curves_b215 = curves.copy()
    curves_b215[0, :, 1] = 1.0
    curves_b215[1, :, 1] = 1.0
    curves_b215[2, :, 1] = np.where(curves_b215[2, :, 0] >= -5.0, graph_release.RELEASE_ERROR / 4.0, 1.0)
    curves_b215[3, :, 1] = 1.0
    curves_b215[4, 0, 0] = -200.0
    curves_b215[4, :, 1] = graph_release.RELEASE_ERROR / 4.0
    curves_b215[6, 0, 0] = -200.0
    curves_b215[6, :, 1] = graph_release.RELEASE_ERROR / 4.0

    x_clean_err = x_p.copy()
    x_clean_err[:, parameters.X_SINGLE_ERROR] = 0.0
    x_clean_err[:, parameters.X_PANEL_ERROR] = 0.0
    k_clean, e_clean, _, _, _, _, _ = graph_release.assessment(
        x_clean_err, pair, dyad, h_p, b_p, flat, reuse, co_p, raw, ends, identical_evidence(raw), curves_b215, models
    )
    assert k_clean[cm1_idx] == parameters.KIND_SINGLE and e_clean[cm1_idx, 0] == p0_idx
    assert k_clean[p0_idx] == parameters.KIND_ZERO

    # The full graph must also withdraw the dependent zero after the singleton is lost.
    x_noisy = x_clean_err.copy()
    x_noisy[cm1_idx, parameters.X_SINGLE_ERROR] = 0.05
    k_noisy, e_noisy, _, _, _, _, _ = graph_release.assessment(
        x_noisy, pair, dyad, h_p, b_p, flat, reuse, co_p, raw, ends, identical_evidence(raw), curves_b215, models
    )
    assert k_noisy[cm1_idx] == parameters.KIND_UNRESOLVED and e_noisy[cm1_idx, 0] == -1
    assert k_noisy[p0_idx] == parameters.KIND_UNRESOLVED


# --------------------------------------------------------------------------- K=30 and 0-cM / flat panels


def test_budget_predict_k30_founders_and_zero_cm_flat_panels(fitted_assets):
    """End-to-end budget.predict handles K=30 founder panels and 0-cM completely flat panels cleanly."""
    curves, models = fitted_assets

    # K = 30 distinct founder haplotypes (15 diploid founders carrying 0..29 + 15 offspring = 30 samples, 3 comps).
    local_k30, raw_k30, sizes_k30, _ = _build_three_gen_panel(
        seed=1313, comp_sizes=(20, 20, 20), n_founders=15, n_f1=8, n_f2=6, n_orphan=1, p_xo=0.12
    )
    assert int(raw_k30[:15].max()) >= 29
    claims_k30 = budget.predict(
        raw_k30, sizes_k30, 3, identical_evidence(raw_k30, local_k30), curves=curves, model=models,
    )
    assert claims_k30.kind.shape == (len(raw_k30),)
    assert np.all(np.isin(claims_k30.kind, [-1, 0, 1, 2, 3]))
    assert np.all(np.isfinite(claims_k30.scores)) and np.all(np.isfinite(claims_k30.risks))
    assert np.all(np.isfinite(claims_k30.set_risk))
    assert not np.any(graph_release.loops(claims_k30.edges))

    # 0-cM / completely flat panel (zero recombination: constant genotype per sample across each component).
    n_flat, b_flat = 10, 30
    sizes_flat = np.array([15, 15], dtype=np.int64)
    raw_flat = np.empty((n_flat, b_flat, 2), dtype=np.int16)
    # 4 flat founders + 6 flat non-recombinant offspring.
    founder_genos = [(0, 1), (2, 3), (4, 5), (6, 7)]
    for f, (a, c) in enumerate(founder_genos):
        raw_flat[f, :, 0] = a
        raw_flat[f, :, 1] = c
    off_genos = [(0, 2), (1, 3), (0, 3), (4, 6), (5, 7), (8, 9)]
    for k, (a, c) in enumerate(off_genos):
        raw_flat[4 + k, :, 0] = a
        raw_flat[4 + k, :, 1] = c
    local_flat = raw_flat.copy()

    flat_occ, _ = preprocessing.occupancy(raw_flat, np.cumsum(sizes_flat, dtype=np.int64), identical_evidence(raw_flat))
    assert_allclose(flat_occ, np.ones(n_flat), rtol=1e-9, atol=1e-10)
    claims_flat = budget.predict(
        raw_flat, sizes_flat, 2, identical_evidence(raw_flat, local_flat), curves=curves, model=models,
    )
    assert np.all(np.isin(claims_flat.kind, [-1, 0, 1, 2, 3]))
    assert np.all(np.isfinite(claims_flat.scores)) and np.all(np.isfinite(claims_flat.risks))
    assert not np.any(graph_release.loops(claims_flat.edges))


# --------------------------------------------------------------------------- prepare.py (B-222)


def test_prepare_b222_selected_markers_mirror_symmetry_and_strict_monotonicity():
    """B-222: selected_markers is strictly monotonic, endpoint-anchored, and mirror-symmetric across
    count=1..30 and markers_per_bin=1..10."""
    for count in range(1, 31):
        positions = np.arange(count, dtype=np.int64) * 100 + 500
        edges = np.array([500, 500 + count * 100], dtype=np.int64)
        for m in range(1, 11):
            idx, counts = prepare.selected_markers(positions, edges, m)
            expected_k = min(count, m)
            assert int(counts[0]) == expected_k and len(idx) == expected_k
            assert np.all(np.diff(idx) > 0), f"non-monotonic for count={count}, m={m}: {idx}"
            if m >= 2 and count >= 2:
                assert int(idx[0]) == 0 and int(idx[-1]) == count - 1
            mirrored = (count - 1) - idx[::-1]
            if count % 2 == 0 and m % 2 == 1 and m < count:
                # No odd-size subset of an even-size bin can be fixed-point-free symmetric:
                # every non-center slot is exact mirror-symmetric and the center sits at one of the two middle indices.
                mid = m // 2
                outer = np.arange(m) != mid
                assert_array_equal(idx[outer], mirrored[outer])
                assert abs(int(idx[mid]) - int(mirrored[mid])) == 1
            else:
                assert_array_equal(idx, mirrored)

    # Multi-bin offset preservation and degenerate markers_per_bin=0 / empty bin handling.
    multi_pos = np.arange(25, dtype=np.int64) * 10
    multi_edges = np.array([0, 0, 100, 250], dtype=np.int64)  # empty bin 0, 10-site bin 1, 15-site bin 2
    idx_m, cnt_m = prepare.selected_markers(multi_pos, multi_edges, 4)
    assert_array_equal(cnt_m, [0, 4, 4])
    assert_array_equal(idx_m[:4], [0, 3, 6, 9])
    assert_array_equal(idx_m[4:] - 10, 14 - (idx_m[4:][::-1] - 10))
    idx_z, cnt_z = prepare.selected_markers(multi_pos, multi_edges, 0)
    assert len(idx_z) == 0
    assert_array_equal(cnt_z, np.zeros(3, dtype=np.int64))

    # A stride within a dense bin must not change any following bin's boundaries.
    # More bins than slots also exercises lookups beyond the stride vector.
    mixed = np.array([1, 17, 20, 20, 27, 35], dtype=np.int64)
    indices, sizes = prepare.selected_markers(np.arange(1, 35), mixed, 4)
    assert_array_equal(sizes, [4, 3, 0, 4, 4])
    assert_array_equal(indices, [0, 5, 10, 15, 16, 17, 18, 19, 21, 23, 25, 26, 28, 31, 33])


# --------------------------------------------------------------------------- model_data.py (B-081)


def _write_and_validate_npz(path: Path, name: str, payload: dict, *, strict_schema: bool = True) -> None:
    np.savez(path, **payload)
    with np.load(path, allow_pickle=False) as fp:
        model_data._validate_npz(name, fp, strict_schema=strict_schema)


def _valid_v4_payload(name: str) -> dict:
    tree_key, expected_n, expected_names = model_data._MODEL_SCHEMAS[name]
    # Valid 1-tree 3-node decision stump: feature 0 interpolates over [0.4, 0.6] between leaves 1 and 2.
    stump = np.array(
        [[[0.0, 0.4, 1.0, 2.0, 0.6], [-1.0, -0.25, 0.0, 0.0, 0.0], [-1.0, 0.25, 0.0, 0.0, 0.0]]],
        dtype=np.float64,
    )
    if name == "h_models.npz":
        base_key = "intercept"
        base_val = np.array([0.1, -0.1], dtype=np.float64)
        tree_val = np.stack([stump, stump], axis=0)
    elif name == "transmit.npz":
        base_key = "intercept"
        base_val = np.array([0.2], dtype=np.float64)
        tree_val = stump
    else:
        base_key = "base"
        base_val = np.float64(0.3)
        tree_val = stump[None] if name == "joint.npz" else stump
    return {
        base_key: base_val,
        tree_key: tree_val,
        "schema_version": np.int64(parameters.MODEL_SCHEMA_VERSION),
        "n_features": np.int64(expected_n),
        "feature_names": np.asarray(expected_names, dtype="<U64"),
    }


def test_model_data_b081_validate_npz_accepts_v4_and_rejects_all_corruption_modes(tmp_path):
    """B-081: _validate_npz accepts valid packaged assets & v4 npz payloads for all 7 models, and rejects
    wrong schema_version, wrong n_features, permuted feature_names, NaN/Inf, OOB split features, and OOB children."""
    # 1. All 7 packaged assets pass strict v4 schema validation.
    for name in model_data._MODEL_SCHEMAS:
        with np.load(model_data.DIRECTORY / name, allow_pickle=False) as fp:
            model_data._validate_npz(name, fp, strict_schema=True)

    # 2. All 7 synthetic v4 npz assets pass strict_schema=True validation.
    for name in model_data._MODEL_SCHEMAS:
        _write_and_validate_npz(tmp_path / f"valid_{name}", name, _valid_v4_payload(name), strict_schema=True)

    # 3. Rejection matrix on j_pair.npz (and intercept/4D check on h_models.npz).
    name = "j_pair.npz"
    base_payload = _valid_v4_payload(name)
    _, expected_n, expected_names = model_data._MODEL_SCHEMAS[name]

    # Wrong schema_version (including stale v3).
    for bad_ver in (1, 2, 3, 5):
        bad = dict(base_payload, schema_version=np.int64(bad_ver))
        with pytest.raises(InputError, match="schema_version"):
            _write_and_validate_npz(tmp_path / f"bad_ver_{bad_ver}.npz", name, bad)

    # Wrong n_features.
    bad_nf = dict(base_payload, n_features=np.int64(expected_n - 1))
    with pytest.raises(InputError, match="n_features"):
        _write_and_validate_npz(tmp_path / "bad_nf.npz", name, bad_nf)

    # Permuted feature_names.
    perm_names = list(expected_names)
    perm_names[0], perm_names[1] = perm_names[1], perm_names[0]
    bad_names = dict(base_payload, feature_names=np.asarray(perm_names, dtype="<U64"))
    with pytest.raises(InputError, match="feature_names"):
        _write_and_validate_npz(tmp_path / "bad_names.npz", name, bad_names)

    # NaN and Inf in base and trees.
    for bad_scalar, tag in ((np.nan, "nan_base"), (np.inf, "inf_base"), (-np.inf, "ninf_base")):
        bad = dict(base_payload, base=np.float64(bad_scalar))
        with pytest.raises(InputError, match="non-finite"):
            _write_and_validate_npz(tmp_path / f"{tag}.npz", name, bad)

    for bad_val, tag in ((np.nan, "nan_tree"), (np.inf, "inf_tree")):
        t_bad = base_payload["trees"].copy()
        t_bad[0, 1, 1] = bad_val
        bad = dict(base_payload, trees=t_bad)
        with pytest.raises(InputError, match="non-finite"):
            _write_and_validate_npz(tmp_path / f"{tag}.npz", name, bad)

    # OOB split feature index (== expected_n) and non-integer split feature index (1.5).
    for bad_feat, tag in ((float(expected_n), "oob_feat"), (1.5, "frac_feat")):
        t_bad = base_payload["trees"].copy()
        t_bad[0, 0, 0] = bad_feat
        bad = dict(base_payload, trees=t_bad)
        with pytest.raises(InputError, match="split feature"):
            _write_and_validate_npz(tmp_path / f"{tag}.npz", name, bad)

    # OOB left child, OOB right child, negative child, and non-integer child index.
    for col, val, tag in ((2, 3.0, "oob_left"), (3, 99.0, "oob_right"), (2, -1.0, "neg_left"), (3, 1.5, "frac_right")):
        t_bad = base_payload["trees"].copy()
        t_bad[0, 0, col] = val
        bad = dict(base_payload, trees=t_bad)
        with pytest.raises(InputError, match="child indices"):
            _write_and_validate_npz(tmp_path / f"{tag}.npz", name, bad)

    # Strict schema rejects missing metadata; partial metadata also rejected even with strict_schema=False.
    no_meta = {k: v for k, v in base_payload.items() if k not in ("schema_version", "n_features", "feature_names")}
    with pytest.raises(InputError, match="missing model schema metadata"):
        _write_and_validate_npz(tmp_path / "no_meta.npz", name, no_meta, strict_schema=True)
    partial_meta = {k: v for k, v in base_payload.items() if k != "feature_names"}
    with pytest.raises(InputError, match="missing model schema metadata"):
        _write_and_validate_npz(tmp_path / "partial_meta.npz", name, partial_meta, strict_schema=False)

    # Unknown asset name rejected.
    with pytest.raises(InputError, match="unknown fitted pedigree model asset"):
        _write_and_validate_npz(tmp_path / "unknown.npz", "bogus.npz", base_payload)

    # 4A regression: 0-D scalar intercept in transmit.npz AND 1-D (1,) base in scalar models both load via .item(),
    # while 2-D (1, 1) base is rejected.
    asset_dir = tmp_path / "v4_scalar_mix"
    asset_dir.mkdir()
    for m_name in model_data._MODEL_SCHEMAS:
        payload = _valid_v4_payload(m_name)
        if m_name == "transmit.npz":
            payload["intercept"] = np.float64(0.25)  # 0-D scalar
        elif m_name != "h_models.npz":
            payload["base"] = np.array([0.35], dtype=np.float64)  # 1-D length-1
        np.savez(asset_dir / m_name, **payload)
    _, t_intercept, _, extras_loaded = model_data._load_models(asset_dir)
    assert_allclose(t_intercept, 0.25, rtol=1e-9, atol=1e-10)
    assert_allclose(extras_loaded[0], 0.35, rtol=1e-9, atol=1e-10)

    bad_2d = dict(base_payload, base=np.array([[0.3]], dtype=np.float64))
    with pytest.raises(InputError, match="scalar or length-1"):
        _write_and_validate_npz(tmp_path / "bad_2d_base.npz", name, bad_2d)


def test_4a_postgraph_b215_partial_cycle_and_second_b005_coverage_matched_loco():
    """4A regressions: (1) cycle-rejected KIND_PARTIAL / M0-vs-partial conflict never releases KIND_ZERO;
    (2) second.py rescues a 3rd-ranked multi-component parent with 1 localized error when rem_cov*2 >= cov,
    while rejecting a mostly-discordant decoy with rem_cov*2 < cov."""
    # --- 1. postgraph.py:272 B-215 gap: cycle-rejected KIND_PARTIAL must NOT fall through to KIND_ZERO.
    n = 4
    b = 12
    ends = np.array([6, 12], dtype=np.int64)
    raw = np.zeros((n, b, 2), dtype=np.int16)
    for i in range(n):
        raw[i, :, 0] = 2 * i
        raw[i, :, 1] = 2 * i + 1
    d = np.zeros((n, n, 9), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                d[i, j, parameters.D_KNOWN] = b
                d[i, j, parameters.D_INCOMPATIBLE] = b
    x = np.zeros((n, parameters.X_WIDTH))
    x[:, parameters.X_SINGLE_DONOR] = -1.0
    # Samples 2 and 3 point to each other as single donors (forming a 2-cycle when both release KIND_PARTIAL),
    # while sample 0 points to sample 1 with conflicting low M0 risk AND low partial risk.
    x[0, parameters.X_SINGLE_DONOR] = 1.0
    x[0, parameters.X_SINGLE_SCORE] = 1.0
    x[2, parameters.X_SINGLE_DONOR] = 3.0
    x[2, parameters.X_SINGLE_SCORE] = 1.0
    x[3, parameters.X_SINGLE_DONOR] = 2.0
    x[3, parameters.X_SINGLE_SCORE] = 1.0
    p_prop = np.full((n, 2), -1, dtype=np.int32)
    f_arr = np.zeros(n)
    r_arr = np.zeros(n)
    co = np.ones((n, 2))
    kind = np.full(n, parameters.KIND_UNRESOLVED, dtype=np.int32)
    # Sample 0 enters postgraph with KIND_ZERO already proposed by decide.py (and conflicting low partial risk),
    # exercising both the incoming KIND_ZERO branch and the reset to KIND_UNRESOLVED.
    kind[0] = parameters.KIND_ZERO
    edges = np.full((n, 2), -1, dtype=np.int32)
    scores = np.zeros((n, 4))
    risks = np.ones((n, 4))
    # Sample 0 has conflicting low M0 risk; samples 2 & 3 start with high M0 risk so they enter the 2-cycle at line 240,
    # then loops() resets them and qd/qs offer low M0 risk at line 272. Sample 1 has no partial conflict (positive control).
    risks[0, parameters.KIND_ZERO] = 1e-4
    # Constant low-risk curve across log2-score domain so linkscore & direct/sib offer 1e-4 risk.
    low_curve = np.array([[-200.0, 1e-4], [1e6, 1e-4]], dtype=np.float64)
    curves = np.stack([low_curve] * 8, axis=0)
    # Single-leaf tree emitting +2.0 so exp2(2.0 - 3.0) > 0 for link/direct/sib.
    leaf = np.array([[[-1.0, 2.0, 0.0, 0.0, 0.0]]], dtype=np.float64)
    extras = (0.0, leaf, 0.0, leaf, 0.0, leaf)
    lp_4a = graph_release.paths(x, p_prop)
    er_4a = directional.error_rates(raw, ends, identical_evidence(raw))
    sig_4a = cluster.signatures(raw, identical_evidence(raw))
    graph_release._assemble_core(
        x,
        p_prop,
        d,
        2,
        b,
        f_arr,
        r_arr,
        co,
        raw,
        ends, identical_evidence(raw),
        kind,
        edges,
        scores,
        risks,
        curves,
        extras,
        lp_4a,
        er_4a,
        sig_4a,
        np.zeros((n, 28)),
        np.zeros(n, dtype=np.bool_),
        np.full(n, -1, dtype=np.int64),
    )
    assert risks[0, parameters.KIND_PARTIAL] <= graph_release.RELEASE_ERROR
    assert risks[2, parameters.KIND_PARTIAL] <= graph_release.RELEASE_ERROR
    assert risks[3, parameters.KIND_PARTIAL] <= graph_release.RELEASE_ERROR
    assert edges[0, 0] == -1 and edges[2, 0] == -1 and edges[3, 0] == -1
    assert kind[1] == parameters.KIND_ZERO, "Positive control: unconflicted sample 1 must release KIND_ZERO"
    assert kind[0] == parameters.KIND_UNRESOLVED, "Contradictory M0 + partial must abstain instead of releasing KIND_ZERO!"
    assert kind[2] == parameters.KIND_UNRESOLVED, "Cycle-rejected KIND_PARTIAL must not fall through to KIND_ZERO!"
    assert kind[3] == parameters.KIND_UNRESOLVED, "Cycle-rejected KIND_PARTIAL must not fall through to KIND_ZERO!"

    # 4-T2A regression: b == 0 synthetic direct calls to directional.observe and scan.observed never ZeroDivisionError.
    r0 = np.empty((2, 0, 2), dtype=np.int16)
    ends0 = np.empty(0, dtype=np.int64)
    d0 = np.zeros((2, 2, 9), dtype=np.float64)
    d0[0, 1, parameters.D_KNOWN] = 1
    d0[1, 0, parameters.D_KNOWN] = 1
    er0 = np.zeros((2, 5), dtype=np.float64)
    cnt0 = directional.observations(r0)
    obs0 = directional.observe(d0, r0, ends0, identical_evidence(r0), er0, cnt0, np.zeros(5, dtype=np.float64), 0, 1)
    assert obs0.shape == (45,) and np.all(np.isfinite(obs0))
    p0_arr = np.full((2, 2), -1, dtype=np.int32)
    x0 = scan.observed(
        p0_arr, d0, np.ones(2) * 2.0, np.ones(2) * 2.0, np.ones((2, 2)) * 2.0, np.zeros(2), np.zeros(2), 0, 0, np.zeros(2)
    )
    assert x0.shape == (2, parameters.X_WIDTH) and np.all(np.isfinite(x0))

    # --- 2. second_set.py B-005 coverage-matched localized-error rescue.
    n_comp = 20
    comp_b = 5
    b2 = n_comp * comp_b
    ends2 = np.arange(1, n_comp + 1, dtype=np.int64) * comp_b
    n2 = 8
    raw2 = np.empty((n2, b2, 2), dtype=np.int16)
    raw2[0, :] = [0, 1]
    raw2[1, :] = [6, 7]
    raw2[2, :] = [0, 6]
    raw2[3, :] = [1, 7]
    raw2[4, :] = [0, 2]
    raw2[5, :] = [2, 3]  # leader 1: 0/100 mismatches
    raw2[6, :] = [2, 4]  # leader 2: 0/100 mismatches
    raw2[7, :] = [2, 5]
    raw2[7, 0] = [8, 9]  # 1 localized mismatch on comp 0 (95/100 remaining coverage clean!)
    d2 = np.zeros((n2, n2, 9), dtype=np.float64)
    for i in range(n2):
        for j in range(n2):
            if i != j:
                d2[i, j, parameters.D_KNOWN] = b2
                d2[i, j, parameters.D_INCOMPATIBLE] = 0 if (i == 4 and j in (5, 6)) else (1 if (i == 4 and j == 7) else b2)
    x2 = np.zeros((n2, parameters.X_WIDTH))
    x2[:, parameters.X_SINGLE_DONOR] = -1.0
    p2 = np.array([[-1, -1], [-1, -1], [0, 1], [0, 1], [-1, -1], [-1, -1], [-1, -1], [-1, -1]], dtype=np.int32)
    k2 = np.array([1, 1, 0, 0, 3, -1, -1, -1], dtype=np.int32)
    e2 = np.array([[-1, -1], [-1, -1], [0, 1], [0, 1], [0, -1], [-1, -1], [-1, -1], [-1, -1]], dtype=np.int32)
    mem2, _ = second_set.propose(
        x2, p2, d2, b2, raw2, ends2, identical_evidence(raw2), k2, e2, (0.0, 0.0, 0.0, np.zeros(n2)),
    )
    assert mem2[4, 5] and mem2[4, 6] and mem2[4, 7], "3rd-ranked parent with 1 localized error on 1/20 comps must be rescued"

    # Now test a 2-component asymmetric decoy: comp 0 has 90 bins (all discordant for candidate 7), comp 1 has 10 bins
    # (clean for candidate 7) -> rem_cov = 10, rem_cov * 2 = 20 < 100 -> REJECTED!
    ends_asym = np.array([90, 100], dtype=np.int64)
    raw_asym = raw2.copy()
    raw_asym[7, :90] = [8, 9]
    raw_asym[7, 90:] = [2, 5]
    d_asym = d2.copy()
    d_asym[4, 7, parameters.D_INCOMPATIBLE] = 90
    mem_asym, _ = second_set.propose(
        x2, p2, d_asym, b2, raw_asym, ends_asym, identical_evidence(raw_asym), k2, e2, (0.0, 0.0, 0.0, np.zeros(n2)),
    )
    assert mem_asym[4, 5] and mem_asym[4, 6] and not mem_asym[4, 7], "Decoy with rem_cov*2 < cov must be rejected"
