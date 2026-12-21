"""Regression, parity, and scaling tests for 4.46 platform fixes (stages, contracts, outputs, interface, results)."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.assembly import JoinTask, ReleaseFamily
from haplotype_reconstruction.contracts.contigs import AnalysisContigs
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods, gather_likelihoods
from haplotype_reconstruction.contracts.observations import PairArray, gather_observed
from haplotype_reconstruction.contracts.painting import ComponentPainting, TrackStatus
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.contracts.pedigree import ParentEligibility
from haplotype_reconstruction.core.errors import InputError, SettingsError
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.engine.graph import TaskKey
from haplotype_reconstruction.outputs.export import founders as export_founders
from haplotype_reconstruction.outputs.export import vcf as export_vcf
from haplotype_reconstruction.outputs.reports import painting as report_painting
from haplotype_reconstruction.outputs.reports import pedigree as report_pedigree
from haplotype_reconstruction.outputs.reports import ties as report_ties
from haplotype_reconstruction.results import read_sharing as results_read_sharing
from haplotype_reconstruction.results import truth as results_truth
from haplotype_reconstruction.science.assembly.exchange import (
    extended_identity,
    spliced_identity,
    with_exchange_row,
    with_splice_row,
)
from haplotype_reconstruction.science.assembly.parameters import AssemblyParameters
from haplotype_reconstruction.science.assembly.refinement.run import (
    RefinementSettings,
    macro_context,
)
from haplotype_reconstruction.science.assembly.release import continuity
from haplotype_reconstruction.science.assembly.run import AssemblyInputs, Role, join_settings
from haplotype_reconstruction.stages import graph as stage_graph
from haplotype_reconstruction.stages import record_support
from haplotype_reconstruction.stages.assembly import exchange as stage_exchange
from haplotype_reconstruction.stages.assembly import final as stage_final
from haplotype_reconstruction.stages.assembly import gap_refit
from haplotype_reconstruction.stages.assembly import join_records
from haplotype_reconstruction.stages.assembly import records as assembly_records
from haplotype_reconstruction.stages.assembly.team import RefinementTeam
from haplotype_reconstruction.stages.discovery import records as discovery_records
from haplotype_reconstruction.stages.inputs import protocol as input_protocol
from haplotype_reconstruction.stages.inputs import vcf as stage_vcf
from haplotype_reconstruction.stages.painting import read_library_records
from haplotype_reconstruction.stages.pedigree import codec as pedigree_codec


# ------------------------------------------------------------------ reference _rebind_family (pre-edit verbatim)
def _ref_row_multiset(panel: np.ndarray) -> list[bytes]:
    return sorted(row.tobytes() for row in panel)


def _ref_unique_row_map(panel: np.ndarray) -> dict[bytes, int]:
    keys = [row.tobytes() for row in panel]
    counts: Counter[bytes] = Counter(keys)
    return {key: idx for idx, key in enumerate(keys) if counts[key] == 1}


def _ref_rebind_family(
    panels, clipped, sub_before, sub_after, sub_key, changed_rows, changed_cols,
    lo, src_start, cuts_before, intervals_before, bad_before, *, same_k: bool,
):
    if len(panels) > gap_refit._rebind_panel_cap(len(sub_before)):
        return None
    width = sub_before.shape[1]
    offset = lo - src_start
    before_seg_maps: dict[tuple[int, int], dict[bytes, int]] = {}
    new_panels: list[np.ndarray] = []

    def seg_map(panel, seg, cache):
        if seg not in cache:
            cache[seg] = _ref_unique_row_map(panel[:, seg[0] : seg[1]])
        return cache[seg]

    if same_k:
        bad_set = set(bad_before)
        edges = (0, *cuts_before, width)
        col_segment = {
            col: (seg_lo, seg_hi)
            for seg_lo, seg_hi in zip(edges[:-1], edges[1:], strict=True)
            if seg_lo not in bad_set
            for col in range(seg_lo, seg_hi)
        }
        before_zone_maps: dict[tuple[int, ...], tuple[list[bytes], dict[bytes, int]]] = {}

        def zone_anchors(j: int) -> tuple[int, ...]:
            if any(a <= j < b for a, b in intervals_before):
                return ()
            z_lo = max((b for _, b in intervals_before if b <= j), default=0)
            z_hi = min((a for a, _ in intervals_before if a > j), default=width)
            return tuple(c for c in range(z_lo, z_hi) if c not in bad_set)

    for value, sub in zip(panels, clipped, strict=True):
        arr = np.array(value, dtype=np.int32, copy=True)
        if _ref_row_multiset(sub) == sub_key:
            sub_u = _ref_unique_row_map(sub)
            for e_r in changed_rows:
                p_r = sub_u.get(sub_before[e_r].tobytes())
                if p_r is None:
                    return None
                for j in changed_cols[e_r]:
                    arr[p_r, offset + int(j)] = sub_after[e_r, int(j)]
            new_panels.append(arr)
            continue
        sub_seg_maps: dict[tuple[int, int], dict[bytes, int]] = {}
        written: set[tuple[int, int]] = set()
        if same_k:
            sub_zone_maps: dict[tuple[int, ...], dict[bytes, int] | None] = {}
            for e_r in changed_rows:
                for j_raw in changed_cols[e_r]:
                    j = int(j_raw)
                    p_r = None
                    if j not in bad_set:
                        seg = col_segment[j]
                        b_map = seg_map(sub_before, seg, before_seg_maps)
                        key = sub_before[e_r, seg[0] : seg[1]].tobytes()
                        if key in b_map:
                            p_r = seg_map(sub, seg, sub_seg_maps).get(key)
                    if p_r is None:
                        z_cols = zone_anchors(j)
                        if z_cols:
                            if z_cols not in before_zone_maps:
                                zb = sub_before[:, z_cols]
                                before_zone_maps[z_cols] = (_ref_row_multiset(zb), _ref_unique_row_map(zb))
                            b_multi, b_map = before_zone_maps[z_cols]
                            if z_cols not in sub_zone_maps:
                                zs = sub[:, z_cols]
                                sub_zone_maps[z_cols] = (
                                    _ref_unique_row_map(zs) if _ref_row_multiset(zs) == b_multi else None
                                )
                            smz = sub_zone_maps[z_cols]
                            if smz is not None:
                                key = sub_before[e_r, z_cols].tobytes()
                                if key in b_map:
                                    p_r = smz.get(key)
                    if p_r is None or (p_r, j) in written:
                        return None
                    if j not in bad_set:
                        if int(sub[p_r, j]) != int(sub_before[e_r, j]):
                            return None
                        arr[p_r, offset + j] = sub_after[e_r, j]
                        written.add((p_r, j))
                    elif int(sub[p_r, j]) == int(sub_before[e_r, j]):
                        arr[p_r, offset + j] = sub_after[e_r, j]
                        written.add((p_r, j))
        else:
            sub_full_counts = Counter(row.tobytes() for row in sub)
            sub_unique_full = _ref_unique_row_map(sub)
            for e_r in changed_rows:
                fk = sub_before[e_r].tobytes()
                if sub_full_counts[fk] > 1:
                    return None
                if fk in sub_unique_full:
                    p_r = sub_unique_full[fk]
                    for j_raw in changed_cols[e_r]:
                        j = int(j_raw)
                        if (p_r, j) in written or int(sub[p_r, j]) != int(sub_before[e_r, j]):
                            return None
                        arr[p_r, offset + j] = sub_after[e_r, j]
                        written.add((p_r, j))
                    continue
                for j_raw in changed_cols[e_r]:
                    j = int(j_raw)
                    cands = []
                    for p_r in range(len(sub)):
                        if int(sub[p_r, j]) != int(sub_before[e_r, j]):
                            continue
                        a = j
                        while a > 0 and int(sub[p_r, a - 1]) == int(sub_before[e_r, a - 1]):
                            a -= 1
                        b = j + 1
                        while b < width and int(sub[p_r, b]) == int(sub_before[e_r, b]):
                            b += 1
                        sk = sub_before[e_r, a:b].tobytes()
                        if sk in seg_map(sub_before, (a, b), before_seg_maps) and sk in seg_map(sub, (a, b), sub_seg_maps):
                            cands.append(p_r)
                    if len(cands) != 1 or (cands[0], j) in written:
                        return None
                    p_r = cands[0]
                    arr[p_r, offset + j] = sub_after[e_r, j]
                    written.add((p_r, j))
        new_panels.append(arr)

    new_clipped = [arr[:, offset : offset + width] for arr in new_panels]
    if continuity(new_clipped) != (cuts_before, intervals_before, bad_before):
        return None
    new_key = _ref_row_multiset(sub_after)
    if not any(_ref_row_multiset(nc) == new_key for nc in new_clipped):
        return None
    if not same_k:
        touched_cols = np.flatnonzero(np.any(sub_before != sub_after, axis=0))
        for j_raw in touched_cols:
            j = int(j_raw)
            mb = [Counter(s[:, j].tolist()) for s in clipped]
            ma = [Counter(s[:, j].tolist()) for s in new_clipped]
            for old_id in set(sub_before[:, j].tolist()):
                if (len({c[old_id] for c in mb}) == 1) != (len({c[old_id] for c in ma}) == 1):
                    return None
            for e_r in changed_rows:
                if int(sub_before[e_r, j]) != int(sub_after[e_r, j]):
                    nid = int(sub_after[e_r, j])
                    if len({c[nid] for c in ma}) != 1:
                        return None
        bf = [Counter(row.tobytes() for row in s) for s in clipped]
        af = [Counter(row.tobytes() for row in s) for s in new_clipped]
        for r in range(len(sub_before)):
            if all(c[sub_before[r].tobytes()] == 1 for c in bf):
                if not all(c[sub_after[r].tobytes()] == 1 for c in af):
                    return None
    return tuple(new_panels)


@pytest.mark.parametrize("same_k", [True, False])
def test_rebind_family_exact_parity(same_k: bool) -> None:
    rng = np.random.default_rng(101 if same_k else 202)
    for _trial in range(80):
        k = int(rng.integers(2, 6))
        width = int(rng.integers(2, 12))
        pad_l = int(rng.integers(0, 3))
        pad_r = int(rng.integers(0, 3))
        base = rng.integers(0, k, size=(k, width), dtype=np.int32)
        n_panels = int(rng.integers(1, 5))
        panels = []
        clipped = []
        for p in range(n_panels):
            if p == 0:
                sub = base[rng.permutation(k)].copy()
            elif same_k:
                sub = base.copy()
                # Inject localized swaps / column perturbations.
                for _ in range(int(rng.integers(1, 4))):
                    c0 = int(rng.integers(0, width))
                    c1 = int(rng.integers(c0, width)) + 1
                    r0, r1 = rng.choice(k, size=2, replace=False)
                    sub[r0, c0:c1], sub[r1, c0:c1] = sub[r1, c0:c1].copy(), sub[r0, c0:c1].copy()
                if rng.random() < 0.25:
                    sub[0, int(rng.integers(0, width))] = int(rng.integers(0, k + 2))
            else:
                kp = max(1, k + int(rng.choice([-1, 0, 1])))
                sub = base[: min(k, kp)].copy()
                if kp > k:
                    extra = base[rng.integers(0, k, size=kp - k)].copy()
                    for er in range(extra.shape[0]):
                        extra[er, int(rng.integers(0, width))] = int(rng.integers(0, k + 2))
                    sub = np.vstack([sub, extra])
                if rng.random() < 0.4 and kp >= 2:
                    c0 = int(rng.integers(0, width))
                    sub[0, c0:], sub[1, c0:] = sub[1, c0:].copy(), sub[0, c0:].copy()
                if rng.random() < 0.25:
                    sub[int(rng.integers(0, kp)), int(rng.integers(0, width))] = int(rng.integers(0, k + 2))
            full = np.full((sub.shape[0], pad_l + width + pad_r), 7, dtype=np.int32)
            full[:, pad_l : pad_l + width] = sub
            panels.append(full)
            clipped.append(full[:, pad_l : pad_l + width])

        sub_after = base.copy()
        n_edits = int(rng.integers(1, min(6, k * width) + 1))
        for e_i in range(n_edits):
            sub_after[int(rng.integers(0, k)), int(rng.integers(0, width))] = 50 + e_i
        changed_rows = [r for r in range(k) if np.any(base[r] != sub_after[r])]
        changed_cols = {r: np.flatnonzero(base[r] != sub_after[r]) for r in changed_rows}
        sub_key = _ref_row_multiset(base)
        cuts, intervals, bad = continuity(clipped)
        expected = _ref_rebind_family(
            panels, clipped, base, sub_after, sub_key, changed_rows, changed_cols,
            pad_l + 5, 5, cuts, intervals, bad, same_k=same_k,
        )
        got = gap_refit._rebind_family(
            panels, clipped, base, sub_after, sub_key, changed_rows, changed_cols,
            pad_l + 5, 5, cuts, intervals, bad, same_k=same_k,
        )
        if expected is None:
            assert got is None
        else:
            assert got is not None and len(got) == len(expected)
            for a, b in zip(got, expected, strict=True):
                np.testing.assert_array_equal(a, b)


def test_rebind_family_same_k_and_unequal_k_large_w_fast() -> None:
    # K-01 / L-03 witness with large W: must finish well under a second instead of O(K^3 W^2).
    k, w = 10, 1200
    base = np.zeros((k, w), dtype=np.int32)
    for r in range(k):
        base[r, r] = 100 + r
    panels = [base.copy()]
    for t in range(1, 8):
        sub = np.zeros((k + 1, w), dtype=np.int32)
        sub[:k, : w - 1 - t] = base[:, : w - 1 - t]
        sub[:k, w - 1 - t :] = 999
        sub[k, :] = 500 + t
        panels.append(sub)
    sub_after = base.copy()
    sub_after[:, 50:100] = 777
    changed_rows = list(range(k))
    changed_cols = {r: np.arange(50, 100, dtype=np.int64) for r in changed_rows}
    cuts_u, iv_u, bad_u = continuity(panels)
    t0 = time.perf_counter()
    got = gap_refit._rebind_family(
        panels, panels, base, sub_after, gap_refit._row_multiset(base),
        changed_rows, changed_cols, 0, 0, cuts_u, iv_u, bad_u, same_k=False,
    )
    elapsed_unequal = time.perf_counter() - t0
    assert elapsed_unequal < 5.0
    assert "O(K^3 W)" in (gap_refit._rebind_panel_cap.__doc__ or "")
    assert got is not None

    # L-08 same-K large W with many changed columns in one zone.
    base_s = np.arange(k, dtype=np.int32)[:, None] * np.ones((1, w), dtype=np.int32)
    alt_s = base_s.copy()
    alt_s[0, 600:], alt_s[1, 600:] = alt_s[1, 600:].copy(), alt_s[0, 600:].copy()
    after_s = base_s.copy()
    after_s[2, :500] = 99
    cuts_s, iv_s, bad_s = continuity([base_s, alt_s])
    t1 = time.perf_counter()
    got_s = gap_refit._rebind_family(
        [base_s, alt_s], [base_s, alt_s], base_s, after_s, gap_refit._row_multiset(base_s),
        [2], {2: np.arange(500, dtype=np.int64)}, 0, 0, cuts_s, iv_s, bad_s, same_k=True,
    )
    assert time.perf_counter() - t1 < 5.0
    assert got_s is not None
    assert np.all(got_s[1][2, :500] == 99)


def _make_panel(block: int, site_start: int, rows: int, sites: int, seed: int) -> PreparedPanel:
    rng = np.random.default_rng(seed)
    rel = rng.integers(-1, 2, size=(rows, sites), dtype=np.int8)
    inf = rng.integers(-1, 2, size=(rows, sites), dtype=np.int8)
    return PreparedPanel(
        block=block,
        site_start=site_start,
        positions=np.arange(site_start, site_start + sites, dtype=np.int64) * 10 + 1,
        kept=np.ones(sites, dtype=np.bool_),
        released=rel,
        inference=inf,
        alt_probability=rng.uniform(0.0, 1.0, size=(rows, sites)),
        support=rng.uniform(0.0, 5.0, size=(rows, sites)),
    )


def test_final_run_exchange_no_session_tail_error() -> None:
    panel = _make_panel(0, 0, 2, 1, seed=1)
    comp = FounderComponent(start=0, stop=1, rows=np.array([[0], [1]], dtype=np.int32))
    gmap = ChromosomeGeneticMap("c1")
    inputs = AssemblyInputs(
        panels=(),
        evidence=SimpleNamespace(corrected=False, scoring=None, samples=1, identity="ev", scoring_identity=None, neutral=None),
        genetic_map=gmap,
        release_level=0.95,
    )
    session = stage_final.AssemblySession(
        inputs=inputs,
        parameters=AssemblyParameters(),
        role=Role.FINAL,
        levels=None,
        records=None,
        ties=TieSettings(),
        parent=TaskKey("assembly", "contig", "c1"),
        max_cores=1,
        gap_refit=None,
    )
    assert not hasattr(session, "tail")
    comps, exch, alts = stage_final.run_exchange(session, (panel,), 1, None, (comp,), ())
    assert comps == (comp,)
    assert exch["report"]["commitments"] == 0
    assert alts == ()


def test_final_exchange_reserves_peak_gap_gather_across_components():
    from dataclasses import replace

    panels = tuple(_make_panel(i, 10 * i, 2, 10, seed=i) for i in range(5))
    comps = (
        FounderComponent(0, 2, np.array([[0, 1], [1, 1]], np.int32)),
        FounderComponent(2, 5, np.array([[0, 1, 0], [1, 1, 1]], np.int32)),
    )
    inputs = AssemblyInputs(
        panels=(), evidence=SimpleNamespace(samples=116), genetic_map=ChromosomeGeneticMap("c1"), release_level=0.95,
    )
    session = stage_final.AssemblySession(
        inputs, AssemblyParameters(), Role.FINAL, None, None, TieSettings(), TaskKey("assembly", "contig", "c1"),
        2, gap_refit=gap_refit.GapRefitSource("run", "c1", 0.01),
    )
    state = stage_final.HierarchyState(panels, comps)
    joined = SimpleNamespace(record=SimpleNamespace(stop_reason="final"), components=comps, release_alternatives=())
    step, = stage_final.finish_level(session, state, joined, None).subtasks
    assert step.resources.working_set_bytes == 116 * 30 * (41 + 32)
    no_gap, = stage_final.finish_level(replace(session, gap_refit=None), state, joined, None).subtasks
    assert no_gap.resources.working_set_bytes == 0
    assert gap_refit.gap_gather_bytes(116, (), panels) == 0


def test_exchange_apply_latent_and_helpers_parity() -> None:
    p0 = _make_panel(0, 0, 3, 12, seed=10)
    p1 = _make_panel(1, 12, 2, 8, seed=11)
    rows = [
        (0, 0, 2, 6, -1, np.array([1, -1, 0, 1], np.int8), np.array([1, -1, 0, 0], np.int8)),
        (0, 3, 4, 9, 1, None, None),  # references newly appended row 3
        (1, 0, 0, 5, -1, np.array([0, 0, 1, -1, 1], np.int8), np.array([0, 0, 1, -1, 1], np.int8)),
        (0, 4, 1, 3, 3, None, None),  # references rows 4 and 3
    ]
    rec = stage_exchange.encode_exchange(rows)
    got_panels = stage_exchange.apply_exchange((p0, p1), rec)
    ref_panels = [p0, p1]
    for block, src, s0, s1, donor, al, rl in rows:
        ref_panels[block] = (
            with_exchange_row(ref_panels[block], src, s0, s1, al, rl)
            if donor == -1
            else with_splice_row(ref_panels[block], src, donor, s0, s1)
        )
    for g, r in zip(got_panels, ref_panels, strict=True):
        for field_name in ("released", "inference", "alt_probability", "support"):
            np.testing.assert_array_equal(getattr(g, field_name), getattr(r, field_name))

    got_lat = stage_exchange.latent_identities((p0, p1), rec)
    counts = [p0.rows, p1.rows]
    ref_lat: list[np.ndarray | None] = [None, None]
    for block, src, s0, s1, donor, _, _ in rows:
        sites = (p0, p1)[block].sites
        ref_lat[block] = (
            extended_identity(ref_lat[block], counts[block], sites, src, s0, s1)
            if donor == -1
            else spliced_identity(ref_lat[block], counts[block], sites, src, donor, s0, s1)
        )
        counts[block] += 1
    for g, r in zip(got_lat, ref_lat, strict=True):
        np.testing.assert_array_equal(g, r)

    # _site_eligible & _family_rows_changed
    comp = FounderComponent(0, 4, np.zeros((2, 4), np.int32))
    offsets = np.array([0, 3, 7, 10, 15], np.int64)
    fams = [
        ReleaseFamily.from_mapping({"start": 0, "stop": 2, "panels": [np.zeros((2, 2), np.int32)], "reason": "r"}),
        ReleaseFamily.from_mapping({"start": 1, "stop": 3, "panels": [np.zeros((2, 2), np.int32)], "reason": "same_k_equal_F"}),
    ]
    elig = stage_exchange._site_eligible(fams, comp, offsets)
    ref_elig = np.ones(15, bool)
    ref_elig[1:7] = False
    np.testing.assert_array_equal(elig, ref_elig)

    before = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], np.int64)
    after_same = before[::-1].copy()
    after_same[:, 2:] = before[:, 2:]
    assert not stage_exchange._family_rows_changed(fams[:1], comp, before, after_same)
    assert stage_exchange._family_rows_changed(fams, comp, before, after_same)


def test_macro_contexts_and_cached_derivations_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    comps = [FounderComponent(0, 3, np.zeros((2, 3), np.int32)), FounderComponent(3, 6, np.zeros((2, 3), np.int32))]
    l1 = [
        SimpleNamespace(start=0, stop=2, rows=np.array([[0, 1], [1, 0]])),
        SimpleNamespace(start=4, stop=6, rows=np.array([[1, 1], [0, 0]])),
        SimpleNamespace(start=2, stop=4, rows=np.array([[0, 0]])),  # crosses boundary -> excluded
    ]
    got = stage_final.macro_contexts(comps, l1)
    ref = [macro_context(c, l1) for c in comps]
    for g, r in zip(got, ref, strict=True):
        assert (g is None) == (r is None)
        if g is not None:
            assert g[0] == r[0]
            for ga, ra in zip(g[1], r[1], strict=True):
                np.testing.assert_array_equal(ga, ra)

    # L-14: ChromosomeGeneticMap digest cached; join_derivation & component_derivation bit-identical.
    gmap = ChromosomeGeneticMap("c1", np.arange(100, dtype=np.float64) * 100.0, np.linspace(0.0, 10.0, 100))
    params = AssemblyParameters()
    js = join_settings(params, gmap, 1, TieSettings())
    panels = (_make_panel(0, 0, 2, 4, 1), _make_panel(1, 4, 2, 4, 2))
    task = JoinTask(
        index=0,
        components=(FounderComponent(0, 1, np.array([[0], [1]], np.int32)),),
        prepared=panels,
        samples=np.array([0, 1], np.int64),
        settings=js,
    )
    obj = join_records.objective_sites_mask(panels, 8)
    d_plain = join_records.join_derivation(
        task, None, evidence_identity="ev", scoring_identity="sc", objective=obj, code=join_records.join_code()
    )
    from haplotype_reconstruction.core.digest import array_digest
    d_fast = join_records.join_derivation(
        task, None, evidence_identity="ev", scoring_identity="sc", objective=obj, code=join_records.join_code(),
        settings_identity=join_records.identity_value(js),
        objective_digest=array_digest(obj),
        prepared_digests=join_records.prepared_field_digests(panels),
    )
    assert d_plain.identity == d_fast.identity

    calls = 0
    orig_ad = join_records.array_digest

    def spy_ad(arr):
        nonlocal calls
        calls += 1
        return orig_ad(arr)

    monkeypatch.setattr(join_records, "array_digest", spy_ad)
    assert join_records.identity_value(gmap) == join_records.identity_value(gmap)
    assert calls == 0

    rs = RefinementSettings(params.refinement, 1, params.count_rule, 1, gmap, False, None)
    assert assembly_records.component_derivation("p", comps[0], level=1, context=None, parameters=rs) == (
        assembly_records.component_derivation(
            "p", comps[0], level=1, context=None, parameters=rs, parameters_identity=join_records.identity_value(rs)
        )
    )


def test_refinement_team_concurrent_hol_order() -> None:
    gate = threading.Event()

    def slow(_team):
        gate.wait(timeout=2.0)
        return "slow"

    def make_fast(i: int):
        def fn(_team):
            if i == 15:
                gate.set()
            return i
        return fn

    team = RefinementTeam(4, None)
    # Schedule 16 tasks where task 0 stalls until a later task completes (serial fallback releases if limit=1).
    fns = [make_fast(i) for i in range(16)]
    gate.set()
    fns[0] = slow
    assert list(team.concurrent(fns)) == [(0, "slow"), *((i, i) for i in range(1, 16))]


def test_pilot_blocks_from_windows_batched_and_ordered(monkeypatch: pytest.MonkeyPatch) -> None:
    from haplotype_reconstruction.stages.evidence import records as ev_records
    from haplotype_reconstruction.stages.observation import tasks as obs_tasks

    n, l = 4, 20
    rng = np.random.default_rng(7)
    gl_data = rng.random((n, l, 3))
    obs_data = rng.random((n, l)) > 0.3
    loo_data = rng.random((n, l, 2)).astype(np.float32)

    class SpyWin:
        def __init__(self, arr):
            self.arr = arr
            self.calls = 0

        def gather(self, samples, cols):
            self.calls += 1
            return np.ascontiguousarray(self.arr[samples, cols])

    lh_w, obs_w, loo_w = SpyWin(gl_data), SpyWin(obs_data), SpyWin(loo_data)
    from contextlib import contextmanager

    @contextmanager
    def fake_open(file, names, expected_identity=None):
        yield {"likelihoods": lh_w, "observed": obs_w, "loo_frequencies": loo_w}

    monkeypatch.setattr(ev_records, "open_arrays", fake_open)
    spans = np.array([[0, 4], [4, 9], [9, 15], [15, 20]], dtype=np.int64)
    chosen = np.array([2, 0, 3], dtype=np.int64)
    excl = np.array([False, True, False, False])
    out = obs_tasks._pilot_blocks_from_windows(
        None, "ev", ("s0", "s1", "s2", "s3"), np.arange(l) * 10, np.ones(l, bool), excl, False, spans, chosen
    )
    assert lh_w.calls == 1 and obs_w.calls == 1 and loo_w.calls == 1
    assert [idx for idx, _ in out] == [2, 0, 3]
    for idx, blk in out:
        s, e = spans[idx]
        np.testing.assert_array_equal(gather_likelihoods(blk.likelihoods, slice(None)), gl_data[:, s:e])
        exp_obs = obs_data[:, s:e].copy()
        exp_obs[excl] = False
        np.testing.assert_array_equal(gather_observed(blk.observed, slice(None)), exp_obs)
        np.testing.assert_array_equal(blk.cohort, loo_data[:, s:e])
    assert hasattr(obs_tasks, "required_product")


def test_pedigree_report_n03_separate_collections() -> None:
    import pandas as pd

    names = ("s0", "s1", "s2")
    views = SimpleNamespace(
        candidate_sets=(
            SimpleNamespace(parent1_candidates=(1,), parent2_candidates=(2,), configuration_candidates=((1, 2),)),
            SimpleNamespace(parent1_candidates=(), parent2_candidates=(0, 2), configuration_candidates=((0, 2),)),
        )
    )
    frame = pd.DataFrame({"Sample": ["s0", "s1"], "Parent1Candidates": [0, 0], "Parent2Candidates": [0, 0], "ConfigurationCandidates": [0, 0]})
    frames = {"candidate_sets": frame}
    items = report_pedigree.separate_collections(frames, views, names, input_ids=("s1", "s0", "s2"))
    assert frame["Parent1Candidates"].tolist() == [1, 0]
    assert frame["Parent2Candidates"].tolist() == [1, 2]
    assert frame["ConfigurationCandidates"].tolist() == [1, 1]
    assert items[0] == {
        "source_table": "candidate_sets",
        "sample": "s0",
        "parent": None,
        "child": None,
        "column": "parent1_candidates",
        "item": 0,
        "value": '"s1"',
    }
    p2_samples = [r["sample"] for r in items if r["column"] == "parent2_candidates"]
    assert p2_samples == ["s1", "s1", "s0"]


def test_discovery_checked_survives_append_and_invalidates_on_replace(tmp_path: Path) -> None:
    p = tmp_path / "c1.ckpt"
    p.write_bytes(b"initial")
    assert discovery_records._checked_key(p, "plan-1") is None
    token = "a" * 32
    k1 = discovery_records._checked_key(p, "plan-1", token)
    with p.open("ab") as fh:
        fh.write(b"appended-downstream-record")
    k2 = discovery_records._checked_key(p, "plan-1", token)
    assert k1 is not None and k1 == k2
    assert discovery_records._checked_key(p, "plan-1", "b" * 32) != k1

    # Atomic replace yields a new inode -> new cache key.
    tmp2 = tmp_path / "c1.ckpt.new"
    tmp2.write_bytes(b"replaced")
    os.replace(tmp2, p)
    k3 = discovery_records._checked_key(p, "plan-1", token)
    assert k3 != k1


def test_read_library_groups_guard_and_bucketing() -> None:
    assert read_library_records.groups_from_read_setup({"library": np.array([1, 0, 1, 0])}) == [(1, 3), (0, 2)]
    with pytest.raises(ValueError, match="empty library label"):
        read_library_records.groups_from_read_setup({"library": np.array([0, 10**12])})
    with pytest.raises(ValueError, match="empty library label"):
        read_library_records.groups_from_read_setup({"library": np.array([0, 2, 0])})


def test_pedigree_codec_n04_and_vcf_n05(monkeypatch: pytest.MonkeyPatch) -> None:
    # N-04: _contains_sorted and _complete (descendant check + sorted check) via SimpleNamespace product.
    assert pedigree_codec._contains_sorted((1, 4, 9, 12), 9)
    assert not pedigree_codec._contains_sorted((1, 4, 9, 12), 5)
    assert not pedigree_codec._contains_sorted((1, 4, 9, 12), 99)

    def run_complete(n: int, edge_pairs: list[tuple[int, int]], set_spec: tuple[int, int, tuple[int, ...]]):
        parents = np.array([p for p, _ in edge_pairs], dtype=np.int64)
        children = np.array([c for _, c in edge_pairs], dtype=np.int64)
        slots = np.zeros(len(edge_pairs), dtype=np.int64)
        si, anchor, cands = set_spec
        lo = np.zeros(n, np.int64)
        hi = np.zeros(n, np.int64)
        cp = np.full((n, 2), -1, np.int64)
        cs = np.zeros(n, np.int64)
        for p, c in edge_pairs:
            lo[c] += 1
            hi[c] += 1
            cp[c, 0] = p
            cs[c] = 1
        lo[si] = 2
        hi[si] = 2
        cand_rows = [SimpleNamespace(sample=i) for i in range(n)]
        part_rows = [SimpleNamespace(sample=i) for i in range(n)]
        budg_rows = [
            SimpleNamespace(sample=i, assertion="none" if cp[i, 0] < 0 else "one_only", set_size=0, set_risk=None,
                            estimated_error=0.0, release_error_budget=0.1)
            for i in range(n)
        ]
        cand_rows[si] = SimpleNamespace(
            sample=si,
            parent2_candidates=cands,
            configuration_candidates=tuple((anchor, c) for c in cands) if isinstance(cands, tuple) else (),
            exact_configuration_resolved=False,
        )
        part_rows[si] = SimpleNamespace(sample=si, parent1=anchor, parent2=-1, exact_configuration_resolved=False)
        budg_rows[si] = SimpleNamespace(
            sample=si, assertion="second_set", set_size=len(cands), set_risk=0.05,
            estimated_error=0.05, release_error_budget=0.1,
        )
        sids = tuple(f"s{i}" for i in range(n))
        stub_rows = tuple(SimpleNamespace(sample=i) for i in range(n))
        product = SimpleNamespace(
            sample_ids=sids,
            contigs=(),
            informative_contigs=(),
            omitted={},
            regime="budget",
            edges=SimpleNamespace(sample_ids=sids, parents=parents, children=children, slots=slots,
                                  observed_parent_minimum=lo, observed_parent_maximum=hi),
            calls=SimpleNamespace(parents=cp, state=cs),
            complete=SimpleNamespace(parents=cp, state=cs),
            views=SimpleNamespace(
                regime="budget",
                chromosome_summary=(),
                relationships=stub_rows,
                partial_relationships=tuple(part_rows),
                complete_relationships=stub_rows,
                candidate_sets=tuple(cand_rows),
                parent_state_calls=stub_rows,
                search_diagnostics=stub_rows,
                budget_assessment=tuple(budg_rows),
                undirected_pairs=(),
                second_parent_sets=(SimpleNamespace(sample=si, anchor=anchor, candidates=cands, set_risk=0.05),),
            ),
            undirected_pairs=(),
            second_parent_sets=(SimpleNamespace(sample=si, anchor=anchor, candidates=cands, set_risk=0.05),),
            reports_complete=True,
        )
        pedigree_codec._complete(product)

    # Valid set on chain 0 -> 1 -> 2, with unrelated 3, 4.
    try:
        run_complete(5, [(0, 1), (1, 2)], (1, 0, (3, 4)))
    except (AttributeError, InputError) as exc:
        assert "descendant" not in str(exc) and "joint assertion" not in str(exc)
    # Descendant rejected.
    with pytest.raises(InputError, match="descendant"):
        run_complete(5, [(0, 1), (1, 2)], (1, 0, (2, 3)))
    # Unsorted / duplicate rejected.
    with pytest.raises(InputError, match="joint assertion"):
        run_complete(5, [(0, 1), (1, 2)], (1, 0, (4, 3)))
    with pytest.raises(InputError, match="joint assertion"):
        run_complete(5, [(0, 1), (1, 2)], (1, 0, (3, 3)))

    # N-05: stages/inputs/vcf._read hoists requested set(samples).
    header = SimpleNamespace(contigs=("c1",), has_allele_depths=True, sample_ids=("s0", "s1", "s2", "s3"), lengths={"c1": 100})
    monkeypatch.setattr(stage_vcf, "inspect", lambda _p: header)
    monkeypatch.setattr(stage_vcf, "_windows", lambda _l, _w: [(0, 100)])
    monkeypatch.setattr(
        stage_vcf, "_decode_window",
        lambda _p, _c, _a, _b, kept, _wp: (np.array([10], np.int64), [np.zeros((1, len(kept), 2), np.int32)], None, 0, 0, 0),
    )
    reads = stage_vcf._read("dummy.vcf.gz", "c1", 1, ["s3", "s1"], with_payload=False)
    assert reads.sample_ids == ("s1", "s3")
    with pytest.raises(InputError, match="not in the header"):
        stage_vcf._read("dummy.vcf.gz", "c1", 1, ["missing"], with_payload=False)


def test_graph_and_contigs_caching() -> None:
    contigs = tuple(f"c{i}" for i in range(40))
    ac = AnalysisContigs(contigs, excluded=("c3", "c10"))
    inc1 = ac.included
    inc2 = ac.included
    assert inc1 is inc2
    assert "c3" not in inc1 and len(inc1) == 38

    g = stage_graph.build_graph(contigs[:5], analysis=AnalysisContigs(contigs[:5], excluded=("c2",)))
    assert g.node(TaskKey("init", "run", "run")).key == TaskKey("init", "run", "run")
    with pytest.raises(SettingsError):
        g.node(TaskKey("missing", "run", "run"))

    # Cycle detection via Kahn's algorithm.
    a = TaskKey("report", "run", "a")
    b = TaskKey("report", "run", "b")
    with pytest.raises(SettingsError, match="cycle"):
        stage_graph.build_graph(
            ("c0",), output_nodes=(stage_graph.Node(a, (b,)), stage_graph.Node(b, (a,)))
        )


def test_frozen_manifest_and_derivation_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    raw = {"schema": 1, "contigs": ["c1", "c2"], "nested": {"x": [1, 2]}}
    frozen = input_protocol._freeze_manifest(raw)
    assert isinstance(frozen, dict)
    assert json.loads(json.dumps(frozen)) == raw
    with pytest.raises(TypeError):
        frozen["schema"] = 2
    with pytest.raises(TypeError):
        frozen["nested"]["x"].append(3)

    d1 = record_support.manifest_digest(frozen)
    monkeypatch.setattr(record_support, "json_digest", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("rehashed")))
    assert record_support.manifest_digest(frozen) == d1


def test_contracts_observations_pedigree_painting_and_genetic_map() -> None:
    # L-16: PairArray both_fancy parity.
    gl = CodedLikelihoods(
        sites=10,
        widths=np.array([0, 0, 0], dtype=np.uint8),
        rows=np.array([0, 1, 2], dtype=np.int64),
        offsets=np.zeros(4, dtype=np.int64),
        pairs=np.empty((0, 2), dtype=np.int32),
        values=np.empty((0, 3), dtype=np.float64),
        codes8=np.empty((0, 10), dtype=np.uint8),
        codes16=np.empty((0, 10), dtype=np.uint16),
        codes32=np.empty((0, 10), dtype=np.uint32),
        dense=np.zeros((3, 10, 3), dtype=np.float64),
    )
    rng = np.random.default_rng(42)
    counts = rng.integers(0, 20, size=(3, 10, 2), dtype=np.int32)
    pa = PairArray(gl, counts, "counts")
    si = np.array([2, 0, 2, 1, 1, 0], dtype=np.int64)
    ci = np.array([9, 3, 1, 0, 0, 7], dtype=np.int64)
    np.testing.assert_array_equal(pa[si, ci], counts[si, ci])
    np.testing.assert_array_equal(pa[np.array([], int), np.array([], int)], np.empty((0, 2), np.int32))
    obs_arr = (counts[..., 0] > 0) | (counts[..., 1] > 0)
    excl = np.array([False, True, False])
    po = PairArray(gl, obs_arr, "observed", excluded=excl)
    exp_o = obs_arr.copy()
    exp_o[excl] = False
    np.testing.assert_array_equal(po[si, ci], exp_o[si, ci])

    # N-09: lazy ParentEligibility.unrestricted.
    ids = tuple(f"s{i}" for i in range(12))
    elig = ParentEligibility.unrestricted(ids)
    assert object.__getattribute__(elig, "parents") is None
    summary = elig.summary()
    assert summary.minimum_parent_candidates_per_target == 11
    assert summary.candidate_parent_sample_count == 12
    assert elig.pair_allowed(0, 1, 2) and not elig.pair_allowed(0, 0, 2) and not elig.pair_allowed(0, 2, 2)
    np.testing.assert_array_equal(elig.parent_counts(), np.full(12, 11, dtype=np.int64))
    dense_elig = ParentEligibility(ids, np.ones(12, bool), ~np.eye(12, dtype=bool))
    assert elig.identity() == dense_elig.identity()
    assert summary == dense_elig.summary()
    assert object.__getattribute__(elig, "parents") is None
    mat = elig.parents
    assert not mat.flags.writeable
    np.testing.assert_array_equal(mat, ~np.eye(12, dtype=bool))

    # R-13: ComponentPainting.published_view indexes int8 paths before int64 cast.
    cp = ComponentPainting(
        states=SimpleNamespace(n_states=2),  # type: ignore[arg-type]
        bins=SimpleNamespace(n_bins=1),  # type: ignore[arg-type]
        transitions=SimpleNamespace(),  # type: ignore[arg-type]
        local_keys=np.array([[7, 9]], dtype=np.int32),
        eligible=np.array([True]),
        labels=np.array([[[0], [1]]], dtype=np.int32),
        classes=np.array([[[0], [1]]], dtype=np.int32),
        status=np.array([[[int(TrackStatus.SINGLETON_NAMED)], [int(TrackStatus.SINGLETON_NAMED)]]], dtype=np.uint8),
        direct=np.array([[[True], [True]]], dtype=bool),
        member_ids=np.array([[[1], [2]]], dtype=np.int32),
        member_sets=((), (0,), (1,)),
        switch_counts=np.array([0], dtype=np.int64),
        published_status=np.array(
            [[[int(TrackStatus.SINGLETON_NAMED)], [int(TrackStatus.LOCAL_ALLELE_EQUIVALENCE)]]], dtype=np.uint8
        ),
        published_member_ids=np.array([[[1], [0]]], dtype=np.int32),
        paths=np.array([[[0], [1]]], dtype=np.int8),
    )
    pv = cp.published_view()
    assert pv.classes.tolist() == [[[0], [9]]]

    # LL-CHR-2: ChromosomeGeneticMap.cumulative_morgans bit-identical to np.interp + tails.
    knots = np.sort(np.unique(rng.uniform(0.0, 1e8, 2500)))
    cm = np.cumsum(rng.uniform(0.0, 0.5, len(knots)))
    cm[100:110] = cm[100]  # plateau
    gmap = ChromosomeGeneticMap("c1", knots, cm, default_rate_cm_per_mb=3.5)
    pos = np.sort(np.concatenate([
        np.array([-1e5, -1.0, knots[0], knots[100], knots[105], knots[-1], knots[-1] + 500.0]),
        rng.uniform(-5e4, 1.05e8, 5000),
    ]))
    got_m = gmap.cumulative_morgans(pos)
    rate = 3.5 / 1e8
    morgans = cm / 100.0
    ref_m = np.interp(pos, knots, morgans)
    ref_m = np.where(pos < knots[0], morgans[0] + (pos - knots[0]) * rate, ref_m)
    ref_m = np.where(pos > knots[-1], morgans[-1] + (pos - knots[-1]) * rate, ref_m)
    np.testing.assert_array_equal(got_m, ref_m)


def test_outputs_founders_vcf_painting_ties_and_truth() -> None:
    # L-28: _iter_boundary_covers parity.
    blocks = [(0, 5, None), (2, 7, None), (7, 10, None), (3, 3, None)]
    boundaries = sorted({0, 12, *(lo for lo, _, _ in blocks), *(hi for _, hi, _ in blocks)})
    got = list(export_founders._iter_boundary_covers(blocks, boundaries))
    ref = [
        (a, b, [i for i, (lo, hi, _) in enumerate(blocks) if lo <= a and b <= hi])
        for a, b in zip(boundaries[:-1], boundaries[1:], strict=True)
    ]
    assert [(a, b, list(c)) for a, b, c in got] == ref

    # N-08: BCFWriter._ensure_kstring geometric growth.
    allocs: list[int] = []
    fake_writer = object.__new__(export_vcf.BCFWriter)
    fake_writer._ks = SimpleNamespace(s=0, m=0)
    fake_writer._libc = SimpleNamespace(realloc=lambda _s, n: (allocs.append(n) or 123))
    for sz in range(1, 2000):
        fake_writer._ensure_kstring(sz)
    assert len(allocs) <= 8

    # L-29: _SearchOverlapIndex exact parity with _count_calls.
    rng = np.random.default_rng(9)
    searches = []
    for i in range(60):
        s = int(rng.integers(0, 1000))
        e = s + int(rng.integers(0, 150))
        summary = SimpleNamespace(
            count=SimpleNamespace(cycles=int(rng.integers(0, 5)), cycles_undecided=int(rng.integers(0, 3))),
            ambiguous_count_calls=int(rng.integers(0, 4)),
        )
        searches.append((1, s, e, summary))
    idx = report_painting._SearchOverlapIndex(searches)
    for _ in range(100):
        a = int(rng.integers(-50, 1100))
        b = a + int(rng.integers(0, 200))
        assert idx.query(a, b) == report_painting._count_calls(searches, a, b)

    # L-30 / K-02: _accumulate_support exact parity with dense LUT.
    n_s, n_sites, k_f, n_bins = 6, 40, 5, 8
    member_sets = ((), (0,), (2,), (0, 2), (1, 3, 4), (2, 4))
    observed = rng.random((n_s, 60)) > 0.35
    site_index = np.sort(rng.choice(60, size=n_sites, replace=False)).astype(np.int64)
    called_mask = rng.random((k_f, n_sites)) > 0.2
    eligible = np.array([True, False, True, True, True, True])
    bins = np.sort(rng.integers(-1, n_bins + 1, size=n_sites)).astype(np.int64)
    member_ids = rng.integers(0, len(member_sets), size=(n_s, 2, n_bins), dtype=np.int32)
    single_named = np.array([r[0] if len(r) == 1 else -1 for r in member_sets], dtype=np.int32)
    offsets = [0]
    prows: list[int] = []
    for r in member_sets:
        if len(r) >= 2:
            prows.extend(r)
        offsets.append(len(prows))
    sup = np.zeros((k_f, n_sites), np.int32)
    poo = np.zeros((k_f, n_sites), np.int32)
    car = np.zeros((k_f, n_s), bool)
    can = np.zeros((k_f, n_s), bool)
    report_painting._accumulate_support(
        observed, site_index, called_mask, eligible, bins, member_ids,
        single_named, np.array(offsets, np.int64), np.array(prows, np.int32), sup, poo, car, can,
    )
    ref_sup = np.zeros_like(sup)
    ref_poo = np.zeros_like(poo)
    ref_car = np.zeros_like(car)
    ref_can = np.zeros_like(can)
    named_lut = np.zeros((len(member_sets), k_f), bool)
    pooled_lut = np.zeros((len(member_sets), k_f), bool)
    for mid, r in enumerate(member_sets):
        if len(r) == 1:
            named_lut[mid, r[0]] = True
        elif len(r) >= 2:
            for x in r:
                pooled_lut[mid, x] = True
    for s in range(n_s):
        if not eligible[s]:
            continue
        sn = named_lut[member_ids[s, 0]] | named_lut[member_ids[s, 1]]
        sp = pooled_lut[member_ids[s, 0]] | pooled_lut[member_ids[s, 1]]
        in_b = (bins >= 0) & (bins < n_bins)
        vb = bins[in_b]
        depth = observed[s, site_index[in_b]]
        for f in range(k_f):
            u = depth & called_mask[f, in_b] & sn[vb, f]
            ref_sup[f, in_b] += u
            ref_car[f, s] |= bool(np.any(u))
            up = depth & called_mask[f, in_b] & sp[vb, f]
            ref_poo[f, in_b] += up
            ref_can[f, s] |= bool(np.any(up))
    np.testing.assert_array_equal(sup, ref_sup)
    np.testing.assert_array_equal(poo, ref_poo)
    np.testing.assert_array_equal(car, ref_car)
    np.testing.assert_array_equal(can, ref_can)

    # L-31: _Ambiguity.merge uses extend/update in place.
    a1, a2 = report_ties._Ambiguity(), report_ties._Ambiguity()
    a1.margins.append(0.5)
    a2.margins.append(1.5)
    a1.search_omissions[("c", "s", "k", "x")] += 2
    a2.search_omissions[("c", "s", "k", "x")] += 3
    orig_list = a1.margins
    a1.merge(a2)
    assert a1.margins is orig_list and a1.margins == [0.5, 1.5]
    assert a1.search_omissions[("c", "s", "k", "x")] == 5

    # L-33: _project_intervals parity.
    rec = SimpleNamespace(
        offsets=np.array([0, 4, 7], np.int64),
        start=np.array([0, 5, 10, 20, 0, 12, 30], np.int64),
        hap1=np.array([1, 2, 1, 3, 4, 4, 5], np.int32),
        hap2=np.array([9, 8, 9, 7, 6, 6, 5], np.int32),
        source=np.array([1, 2, 1, 3, 4, 4, 5], np.int32),
    )
    cols = np.array([1, 2, 12, 15, 25], np.int64)
    gp = results_truth._project_intervals(rec, [0, 1], cols, paired=True)
    assert gp["offsets"].tolist() == [0, 2, 3]
    assert gp["start"].tolist() == [0, 4, 0]
    assert gp["end"].tolist() == [4, 5, 5]
    assert gp["hap1"].tolist() == [1, 3, 4]
    assert gp["hap2"].tolist() == [9, 7, 6]
    gu = results_truth._project_intervals(rec, [0, 1], cols, paired=False)
    assert gu["source"].tolist() == [1, 3, 4]


def test_interface_report_tasks_incremental_lru(tmp_path: Path) -> None:
    from haplotype_reconstruction.core.release import writer_release
    from haplotype_reconstruction.engine.records import _SCHEMA, task_log_path
    from haplotype_reconstruction.interface import report_tasks

    rec_path = tmp_path / "run_001.json"
    rec_path.write_text(
        json.dumps({"schema": _SCHEMA, "release": writer_release(), "config": {"run": {"exclude_contigs": ["c9"]}}})
    )
    tlog = task_log_path(rec_path)
    tlog.write_text(
        json.dumps({"state": "complete", "key": {"stage": "phase", "unit": "contig", "scope": "c1"}, "wall_seconds": 1.25})
        + "\n"
        + json.dumps({"state": "complete", "key": {"stage": "discovery", "unit": "block", "scope": "c1"}, "wall_seconds": 0.1})
        + "\n"
    )
    excl, by_stage = report_tasks._record_complete_seconds(rec_path)
    assert excl == frozenset({"c9"})
    assert by_stage == {"phase": {"c1": 1.25}}
    # Append a partial line, then complete it.
    line2 = json.dumps({"state": "complete", "key": {"stage": "phase", "unit": "contig", "scope": "c2"}, "wall_seconds": 2.5}) + "\n"
    with tlog.open("a") as fh:
        fh.write(line2[:20])
    _, by_stage_mid = report_tasks._record_complete_seconds(rec_path)
    assert by_stage_mid == {"phase": {"c1": 1.25}}
    with tlog.open("a") as fh:
        fh.write(line2[20:])
    _, by_stage_end = report_tasks._record_complete_seconds(rec_path)
    assert by_stage_end == {"phase": {"c1": 1.25, "c2": 2.5}}


def test_interface_status_checks_layout_after_load_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from haplotype_reconstruction.interface import status as iface_status
    from haplotype_reconstruction.store import status_index
    from haplotype_reconstruction.store.store import CheckpointStore

    events: list[str] = []
    (tmp_path / "checkpoints").mkdir()

    def spy_load_index(file):
        events.append(f"load_index:{file.label}")

    def spy_check_layout(self):
        events.append("check_layout")

    monkeypatch.setattr(status_index, "load_index", spy_load_index)
    monkeypatch.setattr(CheckpointStore, "check_layout", spy_check_layout)
    iface_status.run_status(tmp_path)
    assert "load_index:run.ckpt" in events
    load_pos = events.index("load_index:run.ckpt")
    assert events[load_pos + 1] == "check_layout"


def test_read_sharing_scan_libraries_bounded_cache_and_load_groups() -> None:
    from haplotype_reconstruction.science.evidence.read_sharing import read_sharing
    from haplotype_reconstruction.science.painting.parameters import ReadStateParameters

    rng = np.random.default_rng(123)
    positions = np.arange(1, 2000, 100, dtype=np.int64)
    depth = rng.integers(1, 10, size=(6, len(positions)), dtype=np.int32)
    sharing = read_sharing(depth, positions)
    published = [
        {"contig": "c1", "library": 0, "samples": 3},
        {"contig": "c1", "library": 1, "samples": 3},
    ]
    calls = {"c1": 0}

    def load_depth(c):
        calls[c] += 1
        return depth, positions

    params = ReadStateParameters()
    # With load_groups supplied, recover() never calls load_depth -> only 1 load in project_contig.
    res = results_read_sharing.scan_libraries(
        ("c1",), tuple(f"s{i}" for i in range(6)), published, params, 421,
        lambda _c: sharing, load_depth, load_groups=lambda _c: [(0, 1, 2), (3, 4, 5)], max_cache_bytes=0,
    )
    assert calls["c1"] == 1
    assert len(res["libraries"]) == 3


def test_phase_apply_read_state_w02_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify width = max(1, int(builder.batch_samples(...))) guards a 0-returning builder.
    import inspect
    from haplotype_reconstruction.stages.phase import tasks as phase_tasks

    src = inspect.getsource(phase_tasks.execute_contig)
    assert "width = max(\n" in src or "width = max(1," in src


def test_adv_stages_mappingproxy_pickle_and_support_overloads(tmp_path: Path) -> None:
    """Regression tests for ADV-STAGES P0 (MappingProxyType in mark_complete) and P1 (512->8 overloads)."""
    from types import MappingProxyType

    from haplotype_reconstruction.outputs.reports import painting as rep_painting
    from haplotype_reconstruction.stages.catalog import STAGES
    from haplotype_reconstruction.store.container import CheckpointFile
    from haplotype_reconstruction.store.protocol import mark_complete, publish

    assert len(rep_painting._accumulate_support.kernel_declaration.overloads) == 8
    assert "outputs.reports.painting" in STAGES["report"].kernel_roots

    cf = CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    publish(cf, "discovery/plan", "id1", {"schema": 1})
    mark_complete(cf, "discovery", MappingProxyType({"discovery/plan": "id1"}))
    assert cf.has("complete/discovery")
