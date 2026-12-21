"""Wave 1E contract tests: pedigree assets, codec invariants, input safety, degenerate guards and release checks."""

from __future__ import annotations

import shutil
import zipfile
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pedigree_pd_builders as builders
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.pedigree import (
    ChromosomeSummaryView,
    ParentEdges,
    PedigreeCalls,
    SecondParentSet,
)
from haplotype_reconstruction.core.errors import InputError, SettingsError
from haplotype_reconstruction.interface import reuse
from haplotype_reconstruction.science.pedigree import budget, budget_release
from haplotype_reconstruction.science.pedigree.budget import (
    cluster,
    directional,
    graph_release,
    nonpair_scoring,
    pair_scoring,
    preprocessing,
    scan,
    second_set,
)
from haplotype_reconstruction.science.pedigree.regimes import MaterialAxis
from haplotype_reconstruction.stages.pedigree import decision, model_data, records
from haplotype_reconstruction.stages.pedigree.codec import PedigreeAdapter
from haplotype_reconstruction.store import identity
from tests.support.pedigree import identical_evidence

pytestmark = pytest.mark.method_unit("pd24", "pd27")


def _copy_assets(dst):
    dst.mkdir(parents=True, exist_ok=True)
    for name in model_data.REQUIRED_ASSETS:
        shutil.copy2(model_data.DIRECTORY / name, dst / name)
    return dst


def _synthetic_panel(seed=7, n=6, bins=16):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 4, size=(n, bins, 2), dtype=np.int16)
    local = (raw % 3).astype(np.int16)
    missing = rng.random((n, bins, 2)) < 0.1
    raw[missing] = -1
    local[missing] = -1
    return local, raw


# --------------------------------------------------------------------------- B-081: assets, identity & reuse


def test_b081_required_assets_loading_is_cached_writable_f64_and_isolated():
    assert len(model_data.REQUIRED_ASSETS) == 15
    assert model_data.REQUIRED_ASSETS == identity.PACKAGED_ASSET_NAMES

    first_models = model_data.models()
    second_models = model_data.models()
    first_tables = model_data.tables()
    second_tables = model_data.tables()

    def _walk(obj):
        if isinstance(obj, tuple):
            for item in obj:
                yield from _walk(item)
        elif isinstance(obj, np.ndarray):
            yield obj

    for arr in (*_walk(first_models), first_tables):
        assert arr.dtype == np.float64
        assert arr.flags["C_CONTIGUOUS"]
        assert arr.flags["WRITEABLE"]
        assert arr.flags["ALIGNED"]

    # Mutating returned copies must never corrupt cached master arrays.
    orig_table_val = float(first_tables[0, 0, 0])
    first_tables[0, 0, 0] = -999.0
    assert model_data.tables()[0, 0, 0] == orig_table_val  # exact: unchanged cached copy

    orig_node_val = float(first_models[2][0, 0, 0])
    first_models[2][0, 0, 0] = -999.0
    assert model_data.models()[2][0, 0, 0] == orig_node_val  # exact: unchanged cached copy

    assert_array_equal(second_tables, model_data.tables())  # exact: unchanged cached copy
    for a, b in zip(_walk(second_models), _walk(model_data.models()), strict=True):
        assert_array_equal(a, b)  # exact: unchanged cached copy


def test_b081_fitted_assets_validates_all_15_files_ignores_strays_and_memoizes_when_fixed(tmp_path, monkeypatch):
    baseline = records.fitted_assets()

    # Missing directory -> InputError.
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(InputError, match="missing fitted pedigree model data"):
        records.fitted_assets(missing_dir)

    # All 15 files copied -> identical digest; stray files ignored.
    asset_dir = _copy_assets(tmp_path / "assets")
    assert records.fitted_assets(asset_dir) == baseline
    (asset_dir / "stray.csv").write_text("x,y\n1,2\n")
    (asset_dir / "stray.npz").write_bytes(b"not-a-model")
    (asset_dir / "notes.txt").write_text("unrelated")
    assert records.fitted_assets(asset_dir) == baseline

    # Partial asset set (missing 1 of 15) -> InputError naming missing asset.
    (asset_dir / "npair.csv").unlink()
    with pytest.raises(InputError, match="npair.csv"):
        records.fitted_assets(asset_dir)

    # Monkeypatched DIRECTORY also validates and bypasses fixed cache even when _SOURCES_FIXED is True.
    monkeypatch.setattr(identity, "_SOURCES_FIXED", True)
    monkeypatch.setattr(records, "_FITTED_ASSETS_FIXED", {})
    assert records.fitted_assets() == baseline
    assert len(records._FITTED_ASSETS_FIXED) == 1

    monkeypatch.setattr(model_data, "DIRECTORY", asset_dir)
    with pytest.raises(InputError, match="npair.csv"):
        records.fitted_assets()


def test_b081_source_digest_and_reuse_pin_packaged_assets(tmp_path, monkeypatch):
    root = tmp_path / "haplotype_reconstruction"
    (root / "__init__.py").parent.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    ped_mod = root / "stages/pedigree/logic.py"
    ped_mod.parent.mkdir(parents=True)
    ped_mod.write_text("VALUE = 1\n")
    budget_dir = _copy_assets(root / "science/pedigree/budget")
    (budget_dir / "__init__.py").write_text("from . import helper\n")
    (budget_dir / "helper.py").write_text("X = 1\n")

    package_sources = identity.package_sources
    monkeypatch.setattr(identity, "PACKAGE_ROOT", root)
    monkeypatch.setattr(identity, "package_sources", lambda: package_sources(root))
    monkeypatch.setattr(identity, "_PINNED", {})
    monkeypatch.setattr(identity, "_PIN_GENERATION", 0)
    monkeypatch.setattr(identity, "_SOURCES_FIXED", False)
    monkeypatch.setattr(model_data, "DIRECTORY", budget_dir)
    monkeypatch.setattr(records, "_FITTED_ASSETS_FIXED", {})

    sources = identity.package_sources()
    for name in model_data.REQUIRED_ASSETS:
        assert f"science/pedigree/budget/{name}" in sources

    digest_before = identity.source_digest()
    assets_before = records.fitted_assets()
    closure_before = identity.code_identity("haplotype_reconstruction.science.pedigree.budget", package_root=root)

    checkpoints = tmp_path / "checkpoints"
    reuse.record(checkpoints, ("pedigree",), ())
    assert reuse.state(checkpoints)["stages"]["pedigree"] == digest_before

    # Modify one packaged asset byte -> both source_digest and fitted_assets change.
    target = budget_dir / "npair.csv"
    target.write_bytes(target.read_bytes() + b"\n")
    digest_after = identity.source_digest()
    assets_after = records.fitted_assets()
    assert digest_after != digest_before
    assert assets_after != assets_before

    # Activating --reuse-records pedigree pins both Python code and all 15 assets cleanly.
    pinned = reuse.install(checkpoints, reuse.requested(("pedigree",)), "run")
    assert pinned == {"pedigree": digest_before}
    assert records.fitted_assets() == assets_before
    # Non-.py assets in _PINNED must not pollute Python dependency closures.
    pinned_closure = identity.code_identity("haplotype_reconstruction.science.pedigree.budget", package_root=root)
    assert pinned_closure == closure_before

    # --reuse-records all also pins pedigree assets.
    reuse.install(checkpoints, reuse.requested(("none",)), "run")
    assert records.fitted_assets() == assets_after
    assert reuse.install(checkpoints, reuse.requested(("all",)), "run") == {"pedigree": digest_before}
    assert records.fitted_assets() == assets_before

    # Corrupt archive missing 1 of 15 assets is refused with SettingsError.
    archive = checkpoints / reuse.DIRECTORY / f"{digest_before}.zip"
    corrupt = tmp_path / "corrupt.zip"
    with zipfile.ZipFile(archive, "r") as zin, zipfile.ZipFile(corrupt, "w") as zout:
        for item in zin.infolist():
            if item.filename != "science/pedigree/budget/set.csv":
                zout.writestr(item, zin.read(item.filename))
    shutil.move(corrupt, archive)
    reuse.install(checkpoints, reuse.requested(("none",)), "run")
    with pytest.raises(SettingsError, match="set.csv"):
        reuse.install(checkpoints, reuse.requested(("pedigree",)), "run")


# --------------------------------------------------------------------------- B-218: PedigreeAdapter._complete()


def test_b218_codec_enforces_all_six_schema15_invariants():
    adapter = PedigreeAdapter()
    base = builders.published_budget()
    with_set = builders.published_budget(second=(2, 0))
    # Baseline valid products encode cleanly.
    adapter.encode(base)
    adapter.encode(with_set)

    # 1. Reject 1-member SecondParentSet.
    one_member = SecondParentSet(4, 1, (0,), budget.RELEASE_ERROR / 2)
    cand_one = replace(
        with_set.views.candidate_sets[4], parent2_candidates=(0,), configuration_candidates=((1, 0),)
    )
    ass_one = replace(with_set.views.budget_assessment[4], set_size=1)
    bad_one_member = replace(
        with_set,
        views=replace(
            with_set.views,
            second_parent_sets=(one_member,),
            candidate_sets=(*with_set.views.candidate_sets[:4], cand_one),
            budget_assessment=(*with_set.views.budget_assessment[:4], ass_one),
        ),
    )
    with pytest.raises(InputError, match="anchor, candidate set or risk"):
        adapter.encode(bad_one_member)

    # 2. Reject anchor == -1 slot-1 bypass and anchor == sample.
    slot1_edges = ParentEdges(
        with_set.sample_ids,
        with_set.edges.parents.copy(),
        with_set.edges.children.copy(),
        np.array([0, 1, 0, 1], dtype=np.int64),  # sample 4 moved to slot 1!
        with_set.edges.observed_parent_minimum.copy(),
        with_set.edges.observed_parent_maximum.copy(),
    )
    bypass_group = SecondParentSet(4, -1, (0, 2), budget.RELEASE_ERROR / 2)
    bad_anchor = replace(
        with_set,
        edges=slot1_edges,
        views=replace(with_set.views, second_parent_sets=(bypass_group,)),
    )
    with pytest.raises(InputError):
        adapter.encode(bad_anchor)

    self_anchor_group = SecondParentSet(4, 4, (0, 2), budget.RELEASE_ERROR / 2)
    bad_self_anchor = replace(with_set, views=replace(with_set.views, second_parent_sets=(self_anchor_group,)))
    with pytest.raises(InputError, match="anchor, candidate set or risk"):
        adapter.encode(bad_self_anchor)

    # 3. Reject calls.parents mismatch & product.complete mismatch.
    wrong_parents = base.calls.parents.copy()
    wrong_parents[2] = [0, 1]  # reversed vs edges [1, 0]
    bad_calls_parents = replace(base, calls=PedigreeCalls(base.calls.state, wrong_parents, base.calls.status))
    with pytest.raises(InputError, match="calls.parents"):
        adapter.encode(bad_calls_parents)

    bad_complete = replace(
        base,
        complete=PedigreeCalls(np.full(5, -1, dtype=np.int8), np.full((5, 2), -1, dtype=np.int64), base.calls.status),
    )
    with pytest.raises(InputError, match="complete calls disagree"):
        adapter.encode(bad_complete)

    # 4. Reject invalid observed_parent_minimum / observed_parent_maximum (lo > hi or hi > 2).
    bad_hi = replace(
        base,
        edges=replace(base.edges, observed_parent_maximum=np.array([0, 3, 2, 1, 2], dtype=np.int64)),
    )
    with pytest.raises(InputError, match="0 <= min <= max <= 2"):
        adapter.encode(bad_hi)

    bad_lo_gt_hi = replace(
        base,
        edges=replace(base.edges, observed_parent_maximum=np.array([0, 2, 1, 1, 2], dtype=np.int64)),
    )
    with pytest.raises(InputError, match="0 <= min <= max <= 2"):
        adapter.encode(bad_lo_gt_hi)

    # 5. Reject bad budget_assessment on non-second_set rows.
    bad_assertion = replace(
        base,
        views=replace(
            base.views,
            budget_assessment=(
                replace(base.views.budget_assessment[0], assertion="bogus"),
                *base.views.budget_assessment[1:],
            ),
        ),
    )
    with pytest.raises(InputError, match="invalid assertion"):
        adapter.encode(bad_assertion)

    bad_error_over_budget = replace(
        base,
        views=replace(
            base.views,
            budget_assessment=(
                replace(base.views.budget_assessment[0], estimated_error=budget.RELEASE_ERROR * 2.0),
                *base.views.budget_assessment[1:],
            ),
        ),
    )
    with pytest.raises(InputError, match="release error budget"):
        adapter.encode(bad_error_over_budget)

    bad_nonset_size = replace(
        base,
        views=replace(
            base.views,
            budget_assessment=(
                replace(base.views.budget_assessment[0], set_size=2),
                *base.views.budget_assessment[1:],
            ),
        ),
    )
    with pytest.raises(InputError, match="set_size == 0"):
        adapter.encode(bad_nonset_size)

    bad_nonset_risk = replace(
        base,
        views=replace(
            base.views,
            budget_assessment=(
                replace(base.views.budget_assessment[0], set_risk=0.0001),
                *base.views.budget_assessment[1:],
            ),
        ),
    )
    with pytest.raises(InputError, match="set_risk is None"):
        adapter.encode(bad_nonset_risk)

    # 6. Reject out-of-range parent index, self-edge, and cycle in edges.
    oob_edges = replace(base.edges, parents=np.array([1, 9, 0, 1], dtype=np.int64))
    with pytest.raises(InputError, match="outside the sample axis"):
        adapter.encode(replace(base, edges=oob_edges))

    self_edges = replace(base.edges, parents=np.array([1, 2, 0, 1], dtype=np.int64))
    with pytest.raises(InputError, match="self-edges"):
        adapter.encode(replace(base, edges=self_edges))

    # 2-cycle: 0 -> 1 and 1 -> 0 (both single parents).
    ids = ("a", "b", "c", "d")
    cyc_edges = ParentEdges(
        ids,
        np.array([1, 0], dtype=np.int64),
        np.array([0, 1], dtype=np.int64),
        np.array([0, 0], dtype=np.int64),
        np.array([1, 1, 0, 0], dtype=np.int64),
        np.array([1, 1, 2, 2], dtype=np.int64),
    )
    cyc_base = builders.published_budget()
    # Build a 5-sample cycle: 3 -> 4 and 4 -> 3 (replacing sample 3's parent 0 with 4, sample 4's parent 1 with 3).
    cyc_parents = np.array([1, 0, 4, 3], dtype=np.int64)
    cyc_calls_parents = cyc_base.calls.parents.copy()
    cyc_calls_parents[3, 0] = 4
    bad_cycle = replace(
        cyc_base,
        edges=replace(cyc_base.edges, parents=cyc_parents),
        calls=PedigreeCalls(cyc_base.calls.state, cyc_calls_parents, cyc_base.calls.status),
        complete=PedigreeCalls(cyc_base.calls.state, cyc_calls_parents, cyc_base.calls.status),
    )
    with pytest.raises(InputError, match="directed acyclic graph"):
        adapter.encode(bad_cycle)
    assert cyc_edges.parents.tolist() == [1, 0]


# --------------------------------------------------------------------------- B-210, B-212, B-289


def test_b210_b289_panel_predict_validation_coercion_zero_sizes_and_types():
    assert scan.TYPES == ("pair", "zero", "single", "partial", "unresolved")
    assert scan.TYPES == budget_release._ASSERTIONS

    curves = model_data.tables()
    models = model_data.models()
    local, raw = _synthetic_panel(seed=11, n=6, bins=16)

    channel = identical_evidence(raw, local)
    with pytest.raises(ValueError, match="shape"):
        budget.predict(raw[:, :, 0], [16], 1, channel, curves=curves, model=models)

    with pytest.raises(ValueError, match="n_contigs"):
        budget.predict(raw, [16], -1, channel, curves=curves, model=models)

    bad_raw = raw.copy()
    bad_raw[0, 0, 0] = channel[1][0]
    with pytest.raises(ValueError, match="outside"):
        budget.predict(bad_raw, [16], 1, channel, curves=curves, model=models)

    # 0-length entries in sizes are stripped and match the clean partition identically.
    clean = budget.predict(raw, [8, 8], 1, identical_evidence(raw, local), curves=curves, model=models)
    with_zeros = budget.predict(raw, [0, 8, 0, 8, 0], 1, identical_evidence(raw, local), curves=curves, model=models)
    assert_array_equal(clean.kind, with_zeros.kind)
    assert_array_equal(clean.edges, with_zeros.edges)
    # Tolerances well above float ULP drift and well below any decision scale (AGENTS.md §2.6).
    assert_allclose(clean.scores, with_zeros.scores, rtol=1e-9, atol=1e-10)
    assert_allclose(clean.risks, with_zeros.risks, rtol=1e-9, atol=1e-10)

    # Non-contiguous / read-only / int64 inputs coerce cleanly to int16 C-contiguous without JIT errors.
    local_i64 = np.asfortranarray(local.astype(np.int64))
    raw_i64 = np.asfortranarray(raw.astype(np.int64))
    local_i64.setflags(write=False)
    raw_i64.setflags(write=False)
    coerced = budget.predict(raw_i64, [8, 8], 1, identical_evidence(raw_i64, local_i64), curves=curves, model=models)
    assert_array_equal(clean.kind, coerced.kind)
    assert_array_equal(clean.edges, coerced.edges)
    assert_allclose(clean.scores, coerced.scores, rtol=1e-9, atol=1e-10)


def test_b212_observed_skips_tied_top_single_donor():
    # Construct symmetric dyads for child 0 with donors 1 and 2 so sg[0, 1] == sg[0, 2] > 0.
    n = 4
    pair = np.full((n, 2), -1, dtype=np.int32)
    d = np.zeros((n, n, 9), dtype=np.float64)
    for donor in (1, 2):
        d[0, donor, 0] = 20
        d[0, donor, 1] = 0
        d[0, donor, 2] = 10
        d[0, donor, 4] = 5
        d[0, donor, 5] = 2
        d[donor, 0, 5] = 6
        d[0, donor, 6] = 4
        d[donor, 0, 6] = 1
    best = np.full(n, 2.0)
    second_best = np.full(n, 2.0)
    containing = np.full((n, n), 2.0)
    err = np.zeros(n)
    cov = np.zeros(n)

    x_tied = scan.observed(pair, d, best, second_best, containing, err, cov, 20, 1)
    assert x_tied[0, 78] == -1.0  # exact sentinel: tied top single donor is withheld
    assert_array_equal(x_tied[0, 80:99], np.zeros(19))

    # Break the tie in favor of donor 1 -> donor 1 is selected.
    d[0, 1, 6] = 8
    x_unique = scan.observed(pair, d, best, second_best, containing, err, cov, 20, 1)
    assert x_unique[0, 78] == 1.0
    assert x_unique[0, 93] > x_unique[0, 96]


# ------------------------------------------------------------------------- B-211 & B-216: degenerate / NaN / inf guards


def test_b211_b216_degenerate_zero_empty_nan_and_inf_guards():
    empty_b = np.empty((4, 0, 2), dtype=np.int16)
    empty_n = np.empty((0, 5, 2), dtype=np.int16)
    empty_ends = np.empty(0, dtype=np.int64)
    ends_5 = np.array([5], dtype=np.int64)

    # occupancy
    flat, reuse_risk = preprocessing.occupancy(empty_b, empty_ends, identical_evidence(empty_b))
    assert_array_equal(flat, np.zeros(4))
    assert_array_equal(reuse_risk, np.zeros(4))
    flat0, reuse_risk0 = preprocessing.occupancy(empty_n, ends_5, identical_evidence(empty_n))
    assert flat0.shape == (0,) and reuse_risk0.shape == (0,)

    # cluster.signatures & cluster._describe_core
    sig_b = cluster.signatures(empty_b, identical_evidence(empty_b))
    assert_array_equal(sig_b, np.zeros((4, 20)))
    sig_n = cluster.signatures(empty_n, identical_evidence(empty_n))
    assert sig_n.shape == (0, 20)
    d4 = np.zeros((4, 4, 9), dtype=np.float64)
    assert_array_equal(cluster._describe_core(d4, sig_b, 1, 0), np.zeros((4, 88)))
    assert cluster._describe_core(np.zeros((0, 0, 9), np.float64), sig_n, 1, 5).shape == (0, 88)

    # directional.error_rates & observations
    assert_array_equal(directional.error_rates(empty_b, empty_ends, identical_evidence(empty_b)), np.zeros((4, 5)))
    assert directional.error_rates(empty_n, ends_5, identical_evidence(empty_n)).shape == (0, 5)
    assert directional.observations(empty_b).shape == (0, 1)
    assert directional.observations(empty_n).shape == (5, 1)

    # preprocessing.boundaries & reduced
    pos, lens = preprocessing.boundaries(empty_n, empty_n, np.array([5], dtype=np.int64))
    assert pos.shape == (5,) and not np.any(pos)
    assert_array_equal(lens, [0])
    z_red, raw_red, sizes_red = preprocessing.reduced(empty_n, empty_n, [3, 0, 2])
    assert z_red.shape == (0, 0, 2) and raw_red.shape == (0, 0, 2) and len(sizes_red) == 0

    # nonpair_scoring.rank0: negative mass or NaN must return 0.0, never NaN.
    for bad_v in (
        np.array([0.5, -1.0, 0.0, 0.0, 10.0]),
        np.array([0.5, 0.0, 0.0, 0.0, 10.0]),
        np.array([0.5, np.nan, 0.0, 0.0, 10.0]),
        np.array([0.0, 1.0, 0.0, 0.0, 10.0]),
    ):
        assert nonpair_scoring.rank0(bad_v) == 0.0

    # graph_release.threat & pair_scoring.pairview with zero d[c, i, 0]
    x = np.zeros((4, 118))
    p = np.array([[1, 2], [-1, -1], [-1, -1], [-1, -1]], dtype=np.int32)
    f = np.ones(4)
    threat_out = graph_release.threat(x, p, d4, f, 10)
    assert np.all(np.isfinite(threat_out))
    pv_out = pair_scoring.pairview(x, p, d4, 1, 10, f, np.zeros(4))
    assert np.all(np.isfinite(pv_out))

    # graph_release.estimate: +inf, -inf, NaN, <=0 all return maximum risk 1.0.
    knots = model_data.tables()[0]
    est = graph_release.estimate(np.array([np.inf, -np.inf, np.nan, 0.0, -5.0]), knots)
    assert_array_equal(est, np.ones(5))

    # graph_release.loops: slot-1-only cycle is detected.
    slot1_cycle = np.array([[-1, 1], [-1, 0], [-1, -1]], dtype=np.int32)
    assert_array_equal(graph_release.loops(slot1_cycle), [True, True, False])

    # second_set.propose: unobserved d[c, j, 0] == 0 treats local error as 1.0 (not 0.0).
    raw_s = np.zeros((5, 8, 2), dtype=np.int16)
    ends_s = np.array([8], dtype=np.int64)
    x_s = np.zeros((5, 118))
    p_s = np.array([[1, 2], [-1, -1], [-1, -1], [-1, -1], [-1, -1]], dtype=np.int32)
    d_zero = np.zeros((5, 5, 9), dtype=np.float64)
    d_obs = np.zeros((5, 5, 9), dtype=np.float64)
    d_obs[:, :, 0] = 8
    kind_s = np.array([0, -1, -1, 3, -1], dtype=np.int32)
    edges_s = np.array([[1, 2], [-1, -1], [-1, -1], [0, -1], [-1, -1]], dtype=np.int32)
    _, scale_zero = second_set.propose(x_s, p_s, d_zero, 8, raw_s, ends_s, identical_evidence(raw_s), kind_s, edges_s)
    _, scale_obs = second_set.propose(x_s, p_s, d_obs, 8, raw_s, ends_s, identical_evidence(raw_s), kind_s, edges_s)
    assert np.isfinite(scale_zero[3]) and scale_zero[3] <= scale_obs[3]

    # nonpair_scoring.combine with h == 0 -> finite, no ZeroDivisionError.
    a_zero_h = np.zeros(24)
    a_zero_h[8] = 4.0
    a_zero_h[13] = 1.0
    a_zero_h[18] = 0.5
    assert np.isfinite(nonpair_scoring.combine(1.0, 0.0, 5, 10, 0, a_zero_h))

    # scan.metrics with b == 0 -> all zeros, no ZeroDivisionError.
    assert_array_equal(scan.metrics(x, d4, empty_b, empty_ends, identical_evidence(empty_b), 0, 1), np.zeros(28))

    # graph_release._assemble_core with u == 0.0 does not divide by zero or produce inf/NaN.
    curves_zero = model_data.tables().copy()
    curves_zero[4, :, 1] = 0.0  # force qd == 0.0 so u == 0.0
    raw5 = np.zeros((5, 8, 2), dtype=np.int16)
    d5 = np.zeros((5, 5, 9), dtype=np.float64)
    kind5 = np.full(5, -1, dtype=np.int32)
    edges5 = np.full((5, 2), -1, dtype=np.int32)
    scores5 = np.zeros((5, 4))
    risk5 = np.ones((5, 4))
    risk5[0, 1] = 0.0
    x5 = np.zeros((5, 118))
    p5 = np.full((5, 2), -1, dtype=np.int32)
    lp5 = graph_release.paths(x5, p5)
    er5 = directional.error_rates(raw5, ends_s, identical_evidence(raw5))
    sig5 = cluster.signatures(raw5, identical_evidence(raw5))
    graph_release._assemble_core(
        x5,
        p5,
        d5,
        1,
        8,
        np.zeros(5),
        np.zeros(5),
        np.zeros((5, 2)),
        raw5,
        ends_s, identical_evidence(raw5),
        kind5,
        edges5,
        scores5,
        risk5,
        curves_zero,
        model_data.models()[3][:6],
        lp5,
        er5,
        sig5,
        np.zeros((5, 28)),
        np.zeros(5, dtype=np.bool_),
        np.full(5, -1, dtype=np.int64),
    )
    assert np.all(np.isfinite(scores5)) and np.all(np.isfinite(risk5))


# --------------------------------------------------------------------------- B-214 & B-217: budget_release


def test_b214_budget_release_rejects_bad_kinds_and_sets_normalizes_ids_and_empty_searched():
    ids = ["a", "b", "x", "y", "z"]  # list, not tuple
    summary = (ChromosomeSummaryView("one", 1, 1, 6, None, 0.8),)
    axis = MaterialAxis(("one",), (0.0,), (0.8,), 0.8, 1)
    params = builders.fast_parameters()
    counts = np.array([[12, 15, 13, 10, 11]])

    def _claims(**overrides):
        base = dict(
            kind=np.array([1, -1, 0, 2, 3], dtype=np.int32),
            edges=np.array([[-1, -1], [-1, -1], [0, 1], [0, -1], [1, -1]], dtype=np.int32),
            risks=np.full((5, 4), budget.RELEASE_ERROR / 4),
            second_set=np.zeros((5, 5), dtype=np.bool_),
            undirected_pairs=(),
            set_risk=np.ones(5),
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    # List ids are normalized to tuple.
    product = budget_release.assemble(ids, summary, axis, params, _claims(), counts)
    assert product.sample_ids == tuple(ids) and isinstance(product.sample_ids, tuple)
    assert product.edges.sample_ids == tuple(ids) and isinstance(product.edges.sample_ids, tuple)
    assert product.reach.assessable is True

    # Invalid kind (-2, -5, 4) rejected with InputError (no negative-index wrap!).
    for bad_kind in (-2, -5, 4):
        kinds = np.array([bad_kind, -1, 0, 2, 3], dtype=np.int32)
        with pytest.raises(InputError, match="assertion kinds"):
            budget_release.assemble(ids, summary, axis, params, _claims(kind=kinds), counts)

    # Invalid second_set (1 member, self in set, anchor in set, missing anchor, risk > budget) rejected.
    for bad_members, bad_edge, bad_risk in (
        ((0,), [1, -1], budget.RELEASE_ERROR / 2),  # only 1 member
        ((0, 4), [1, -1], budget.RELEASE_ERROR / 2),  # self in set
        ((0, 1), [1, -1], budget.RELEASE_ERROR / 2),  # anchor in set
        ((0, 2), [-1, -1], budget.RELEASE_ERROR / 2),  # missing anchor
        ((0, 2), [1, -1], budget.RELEASE_ERROR * 2.0),  # risk exceeds budget
        ((0, 2), [1, -1], float("nan")),  # NaN risk
    ):
        ss = np.zeros((5, 5), dtype=np.bool_)
        ss[4, list(bad_members)] = True
        edges = np.array([[-1, -1], [-1, -1], [0, 1], [0, -1], bad_edge], dtype=np.int32)
        sr = np.ones(5)
        sr[4] = bad_risk
        with pytest.raises(InputError, match="second-parent set"):
            bad_claims = _claims(edges=edges, second_set=ss, set_risk=sr)
            budget_release.assemble(ids, summary, axis, params, bad_claims, counts)

    # b == 0 sets searched (reach.assessable) = False.
    empty_arrays = budget_release.collect([[], []], 5)
    empty_claims = budget.predict(*empty_arrays, curves=model_data.tables(), model=model_data.models())
    empty_product = budget_release.assemble(ids, summary, axis, params, empty_claims, ())
    assert empty_product.reach.assessable is False
    assert all(row.m2_panel_parents == 0 for row in empty_product.views.search_diagnostics)


def test_b217_component_offsets_and_calls_match_independent_snp_counts():
    from haplotype_reconstruction.science.pedigree.budget.similarity import validate_evidence

    rng = np.random.default_rng(123)
    components = []
    for n_states, n_bins in ((6, 20), (4, 15), (0, 5), (3, 0)):
        bin_sizes = np.full(n_bins, 3, dtype=np.int64)
        named_alleles = rng.integers(0, 2, size=(n_states, int(bin_sizes.sum())), dtype=np.int8)
        if n_states > 0 and n_bins > 0:
            raw = rng.integers(-1, n_states, size=(8, n_bins, 2), dtype=np.int16)
        else:
            raw = np.full((8, n_bins, 2), -1, dtype=np.int16)
        raw.setflags(write=False)  # matches frozen PreparedComponent.state_classes
        components.append(SimpleNamespace(state_classes=raw, bin_sizes=bin_sizes, named_alleles=named_alleles))

    prepared = SimpleNamespace(components=tuple(components))
    actual = budget_release.class_data(prepared)

    assert len(actual) == 3
    raw, sizes, contigs, evidence = budget_release.collect([actual[:1], [], actual[1:]], 8)
    validate_evidence(raw, evidence)
    offsets, widths, u, q = evidence
    assert contigs == 2
    assert raw.dtype == np.int16 and raw.flags.writeable
    assert_array_equal(raw, np.concatenate([c.state_classes for c in components], axis=1))
    assert_array_equal(sizes, [20, 15, 5])
    assert_array_equal(widths, [6] * 20 + [4] * 15 + [0] * 5)
    assert_array_equal(offsets, np.r_[0, np.cumsum(widths**2)])
    for k, c in enumerate(components[:2]):
        a = c.named_alleles.reshape(len(c.named_alleles), -1, 3).transpose(1, 0, 2)
        different = np.sum(a[:, :, None] != a[:, None, :], axis=-1)
        varying = np.sum(np.ptp(a, axis=1) > 0, axis=-1)
        lo, hi = sizes[:k].sum(), sizes[:k + 1].sum()
        index = slice(offsets[lo], offsets[hi])
        # The tolerance is far below the evidence of one additional distinguishing marker.
        assert_allclose(u[index], (1 - np.exp2(-different)).ravel(), rtol=1e-9, atol=1e-10)
        assert_allclose(q[index].reshape(different.shape),
                        np.broadcast_to((1 - np.exp2(-varying))[:, None, None], different.shape),
                        rtol=1e-9, atol=1e-10)
    bad = raw.copy()
    bad[0, 20, 0] = 4  # Valid in the first component, absent from the second.
    with pytest.raises(ValueError, match="trajectory"):
        validate_evidence(bad, evidence)
    with pytest.raises(ValueError, match="offsets"):
        validate_evidence(raw, (offsets, widths, u[:-1], q[:-1]))


# ------------------------------------------------------------------------- B-291: decision._observed_counts thread_team


def test_b291_observed_counts_runs_inside_thread_team(tmp_path, monkeypatch):
    from contextlib import contextmanager

    active_team: list[int] = []
    seen_during_counts: list[list[int]] = []

    @contextmanager
    def spy_thread_team(*, default: int = 1):
        active_team.append(default)
        try:
            yield
        finally:
            active_team.pop()

    def spy_observed_counts(readers, bound):
        seen_during_counts.append(list(active_team))
        return np.array([[12, 15, 13, 10, 11]])

    product = builders.published_budget()
    claims = SimpleNamespace(
        kind=np.array([1, -1, 0, 2, 3], dtype=np.int32),
        edges=np.array([[-1, -1], [-1, -1], [0, 1], [0, -1], [1, -1]], dtype=np.int32),
        risks=np.full((5, 4), budget.RELEASE_ERROR / 4),
        second_set=np.zeros((5, 5), dtype=np.bool_),
        undirected_pairs=(),
        set_risk=np.ones(5),
        bins=16,
    )
    bound = SimpleNamespace(
        identity="a" * 64,
        sample_ids=product.sample_ids,
        summary=product.views.chromosome_summary,
        axis=MaterialAxis(("one",), (0.0,), (0.8,), 0.8, 1),
        parameters=builders.fast_parameters(),
        dependencies=SimpleNamespace(prepared=(("one", "p"),), evidence=(("one", "e"),)),
    )

    from haplotype_reconstruction.store.store import CheckpointStore

    store = CheckpointStore(tmp_path / "checkpoints")
    store.bind_layout()
    store.bind_manifest("run", {"sample_ids": list(product.sample_ids)})

    monkeypatch.setattr(decision, "thread_team", spy_thread_team)
    monkeypatch.setattr(decision, "published_identity", lambda *a, **k: None)
    monkeypatch.setattr(decision, "bound_inputs", lambda *a, **k: bound)
    monkeypatch.setattr(decision, "_predict", lambda *a, **k: (claims, 16))
    monkeypatch.setattr(decision, "_observed_counts", spy_observed_counts)

    receipt = decision.run_stored(store.root, workers=3)
    assert seen_during_counts == [[3]]
    assert receipt[next(iter(receipt))] == "a" * 64
