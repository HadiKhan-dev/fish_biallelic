"""P6b WindowBeam cache-before-slice, absent-kind skip, lazy unit slicing and parity tests."""

from __future__ import annotations

import numpy as np
import pytest
from numba.typed import List
from numpy.testing import assert_allclose, assert_array_equal

pytestmark = pytest.mark.method_unit("rc22")

from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.refinement import beam as beam_mod
from haplotype_reconstruction.science.assembly.refinement.beam import (
    BEAM_WIDTH,
    WindowBeam,
    beam_template,
    potts_bin_messages,
)
from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs
from haplotype_reconstruction.science.assembly.refinement.parameters import (
    DEFAULT_RESET_RATE,
    MAP_PROBABILITY_FLOOR,
)
from haplotype_reconstruction.science.assembly.refinement.polish_cache import PolishStores
from tests.methods.refinement import _builders as B


def _eager_reference_generate(
    wb: WindowBeam,
    X: np.ndarray,
    budget,
    convention=None,
    focals=None,
    templates=None,
    width=None,
    stores=None,
):
    """Pre-P6b eager slice-all-units reference implementation for exact parity checks."""
    templates = wb.templates if templates is None else templates
    width = BEAM_WIDTH if width is None else int(width)
    X = np.ascontiguousarray(X, np.int64)
    focals = np.arange(len(X)) if focals is None else np.asarray(focals, np.int64)
    reverse = bool(convention)
    stats = dict(
        windows=0,
        certified=0,
        dp=0,
        fixing_dps=0,
        max_frontier=0,
        fallbacks=0,
        changed=0,
        templates_solved=0,
        templates_reused=0,
        beam_truncations=0,
        beam_fallbacks=0,
        beam_cut=0,
        beam_tie_cut=0,
        beam_binding=0,
        dominated=0,
        children=0,
        box_max_gap=0.0,
    )
    proposals = []
    if not len(templates) or not len(focals):
        return proposals, stats
    seen = set()
    first, second = unordered_pairs(len(X))
    states = len(first)
    quantum = float(tie_rules.quantum("refine_F", 0.0))
    haps = np.ascontiguousarray(np.repeat(X, wb.bin_counts, axis=1), np.int64)
    threads = max(1, int(budget.threads()))
    with budget.reserve(wb.scratch_bytes(len(X), threads, templates, width), label="ref beam"):
        with budget.scope(threads):
            ff, gg = potts_bin_messages(haps, wb.logs, wb.bin_offsets, wb.rho)
            for kind in ("fine", "coarse"):
                if kind == "coarse" and wb.coarse is None:
                    continue
                groups, alphabets = wb._units(X, kind)
                alphabets = [
                    p[
                        sorted(
                            range(len(p)),
                            key=lambda r: (
                                tuple(wb.leaf_content_keys[b][p[r, b - a]] for b in range(a, c)),
                                tuple(p[r]),
                            ),
                            reverse=reverse,
                        )
                    ]
                    for (a, c), p in zip(groups, alphabets, strict=False)
                ]
                cur = np.asarray(
                    [
                        [
                            next(r for r, path in enumerate(p) if np.array_equal(path, X[f, a:c]))
                            for f in range(len(X))
                        ]
                        for (a, c), p in zip(groups, alphabets, strict=False)
                    ],
                    np.int64,
                )
                logs = List()
                cc = List()
                cols = List()
                choices = List()
                for (a, c), p in zip(groups, alphabets, strict=False):
                    lo, hi = wb.bin_offsets[a], wb.bin_offsets[c]
                    logs.append(np.ascontiguousarray(wb.logs[:, lo:hi]))
                    cc.append(np.ascontiguousarray(wb.rho[:, lo:hi]))
                    cols.append(np.ascontiguousarray(haps[:, lo:hi]))
                    choices.append(
                        np.ascontiguousarray(
                            np.concatenate(
                                [
                                    np.repeat(p[:, b - a : b - a + 1], wb.bin_counts[b], axis=1)
                                    for b in range(a, c)
                                ],
                                axis=1,
                            ),
                            np.int64,
                        )
                    )
                groups_arr = np.asarray(groups, np.int64)
                tasks = np.asarray(
                    [(a, c, int(f)) for label, a, c in templates if label == kind for f in focals],
                    np.int64,
                )
                if not len(tasks):
                    continue
                results = [None] * len(tasks)
                problems = []
                per = len(focals)
                retained = stores is not None and np.array_equal(focals, np.arange(len(X)))
                if retained:
                    for j, (a, c) in enumerate((a, c) for label, a, c in templates if label == kind):
                        A, C = groups[a][0], groups[c - 1][1]
                        key, frame, position = stores.beam_problem(
                            kind, a, c, width, reverse, X[:, A:C], ff[A], gg[C]
                        )
                        slot = kind, int(a), int(c)
                        found = stores.lookup(stores.beam, slot, key)
                        problems.append((slot, key, frame))
                        if found is not None:
                            results[j * per : (j + 1) * per] = [found[position[f]] for f in focals]
                todo = [t for t in range(len(tasks)) if results[t] is None]
                unit_work = np.r_[
                    0,
                    np.cumsum(
                        [
                            len(p) * int(wb.bin_offsets[c] - wb.bin_offsets[a])
                            for (a, c), p in zip(groups, alphabets, strict=True)
                        ]
                    ),
                ]
                order = sorted(
                    todo,
                    key=lambda t: (-int(unit_work[tasks[t, 1]] - unit_work[tasks[t, 0]]), t),
                )

                def solve(t, problem=(tasks, logs, cc, cols, choices, groups_arr, cur)):
                    tasks, logs, cc, cols, choices, groups, current = problem
                    a, c, f = tasks[t]
                    return beam_template(
                        logs, cc, states, cols, choices, first, second, f, groups,
                        ff, gg, a, c, width, current, quantum,
                    )

                solved = budget.map(solve, order)
                for t, result in zip(order, solved, strict=True):
                    results[t] = result
                if retained:
                    for j in sorted({t // per for t in todo}):
                        slot, key, frame = problems[j]
                        block = results[j * per : (j + 1) * per]
                        stores.put(stores.beam, slot, key, [block[f] for f in frame])
                paths = [result[0] for result in results]
                values = np.asarray([result[1] for result in results])
                counts = np.asarray([result[2] for result in results])
                cert = np.asarray([result[3] for result in results])
                stats["max_frontier"] = max(stats["max_frontier"], int(counts[:, 0].max(initial=0)))
                stats["children"] += int(counts[:, 1].sum())
                stats["beam_cut"] += int(counts[:, 2].sum())
                stats["beam_tie_cut"] += int(counts[:, 3].sum())
                stats["dominated"] += int(counts[:, 4].sum())
                stats["beam_binding"] += int(np.count_nonzero(counts[:, 2]))
                stats["box_max_gap"] = max(stats["box_max_gap"], float(cert[:, 2].max(initial=0.0)))
                for t, (i, j, f) in enumerate(tasks):
                    a, c = groups[i][0], groups[j - 1][1]
                    stats["certified"] += int(cert[t, 2] <= quantum)
                    path = paths[t][: j - i]
                    if np.any(path < 0):
                        continue
                    if not values[t] > quantum:
                        continue
                    rows = np.concatenate([alphabets[u][path[u - i]] for u in range(i, j)])
                    if np.array_equal(rows, X[f, a:c]):
                        continue
                    key = kind, a, c, int(f), tuple(map(int, rows))
                    if key in seen:
                        continue
                    seen.add(key)
                    proposals.append((kind, a, c, int(f), rows))
                stats["windows"] += len(tasks)
                stats["dp"] += len(todo)
                stats["templates_solved"] += len(todo) // max(1, per)
                stats["templates_reused"] += (len(tasks) - len(todo)) // max(1, per)
    stats.update(changed=len(proposals))
    return proposals, stats


def _assert_beam_parity(p_got, s_got, p_ref, s_ref):
    assert set(s_got) == set(s_ref)
    for key in s_ref:
        if key == "box_max_gap":
            # Computed float gap; well above float64 rounding noise (AGENTS.md §2.6).
            assert_allclose(s_got[key], s_ref[key], rtol=1e-9, atol=1e-10)
        else:
            assert s_got[key] == s_ref[key], f"stat mismatch for {key}: {s_got[key]} != {s_ref[key]}"
    assert len(p_got) == len(p_ref)
    for got, ref in zip(p_got, p_ref, strict=True):
        assert got[:4] == ref[:4]
        assert_array_equal(got[4], ref[4])


def _make_beam_fixture(seed: int = 44162):
    """Build a 12-block component with 3 coarse units (4 blocks each) and a chimeric panel that produces real offers."""
    syn = B.make_component(
        seed,
        founders=4,
        blocks=12,
        sites=8,
        samples=20,
        switch_rate=0.05,
        error=0.01,
        extra_rows=1,
    )
    ws = B.workspace(syn)
    truth_X = np.tile(np.arange(4, dtype=np.int64)[:, None], (1, 12))
    # Replace founder 0 on blocks 4..7 with decoy row 4 so single-founder fine & coarse windows emit winning offers!
    chim_X = truth_X.copy()
    chim_X[0, 4:8] = 4
    coarse_groups = [(0, 4), (4, 8), (8, 12)]
    coarse_ctx = [truth_X[:, a:c].copy() for a, c in coarse_groups]
    wb = WindowBeam(ws, (coarse_groups, coarse_ctx), syn.genetic_map, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    return wb, truth_X, chim_X


def _install_logs_slice_spy(monkeypatch, wb: WindowBeam):
    """Record every np.ascontiguousarray call whose input shares memory with wb.logs."""
    orig = beam_mod.np.ascontiguousarray
    sliced: list[tuple[int, ...]] = []

    def spy(a, *args, **kwargs):
        if isinstance(a, np.ndarray) and a.ndim == 3 and np.shares_memory(a, wb.logs):
            sliced.append(a.shape)
        return orig(a, *args, **kwargs)

    monkeypatch.setattr(beam_mod.np, "ascontiguousarray", spy)
    return sliced


@pytest.mark.parametrize("convention", [False, True])
def test_p6b_cache_hit_partial_miss_and_fine_only_exact_parity_with_spy(monkeypatch, convention):
    """Verify exact parity vs eager reference AND zero wb.logs slicing on 100% cache hit and absent kind."""
    wb, truth_X, chim_X = _make_beam_fixture(44162 + int(convention))
    budget = B.team(1)

    fine_t = [("fine", 0, 4), ("fine", 4, 8), ("fine", 8, 12)]
    coarse_t = [("coarse", 0, 2), ("coarse", 1, 3)]
    all_t = fine_t + coarse_t

    stores_opt = PolishStores()
    stores_ref = PolishStores()
    sliced = _install_logs_slice_spy(monkeypatch, wb)

    # 1. Cold run on chimeric panel: must produce real proposals and match eager reference exactly.
    p_cold, s_cold = wb.generate(chim_X, budget, convention, templates=all_t, stores=stores_opt)
    p_ref0, s_ref0 = _eager_reference_generate(wb, chim_X, budget, convention, templates=all_t, stores=stores_ref)
    _assert_beam_parity(p_cold, s_cold, p_ref0, s_ref0)
    assert len(p_cold) > 0, "Fixture must exercise offer decoding!"
    assert s_cold["templates_solved"] == len(all_t)
    assert s_cold["templates_reused"] == 0

    # 2. 100% cache hit WITH non-empty winning proposals: ZERO wb.logs slicing, lazy get_alphabet decodes offers!
    sliced.clear()
    p_hit, s_hit = wb.generate(chim_X, budget, convention, templates=all_t, stores=stores_opt)
    opt_hit_slices = list(sliced)
    sliced.clear()
    p_ref1, s_ref1 = _eager_reference_generate(wb, chim_X, budget, convention, templates=all_t, stores=stores_ref)
    ref_hit_slices = list(sliced)
    _assert_beam_parity(p_hit, s_hit, p_ref1, s_ref1)
    assert s_hit["templates_solved"] == 0
    assert s_hit["templates_reused"] == len(all_t)
    assert len(p_hit) == len(p_cold) > 0
    assert opt_hit_slices == [], f"Expected zero wb.logs slicing on 100% cache hit, got {len(opt_hit_slices)} slices"
    assert len(ref_hit_slices) == 15, "Positive control: eager reference slices all 12 fine + 3 coarse units"

    # 3. Partial miss (flip 1 block in founder 2 inside [8, 12)): only affected units are sliced!
    X_part = chim_X.copy()
    X_part[2, 10] = 3
    sliced.clear()
    p_part, s_part = wb.generate(X_part, budget, convention, templates=all_t, stores=stores_opt)
    opt_part_slices = list(sliced)
    p_ref2, s_ref2 = _eager_reference_generate(wb, X_part, budget, convention, templates=all_t, stores=stores_ref)
    _assert_beam_parity(p_part, s_part, p_ref2, s_ref2)
    assert 0 < s_part["templates_solved"] < len(all_t)
    assert s_part["templates_reused"] > 0
    # Active units sliced must be strictly fewer than all 12 fine + 3 coarse = 15 units.
    assert 0 < len(opt_part_slices) < 15

    # 4. Fine-only templates (long_repair style) while wb.coarse is populated:
    #    - cold run slices ONLY the fine units inside long_t (never coarse units, never untouched fine units!)
    #    - cached run slices ZERO units!
    long_t = [("fine", 2, 10)]  # touches only 8 of 12 fine units and 0 of 3 coarse units
    stores_long_opt = PolishStores()
    stores_long_ref = PolishStores()
    sliced.clear()
    p_lc, s_lc = wb.generate(chim_X, budget, convention, templates=long_t, stores=stores_long_opt)
    opt_long_cold_slices = list(sliced)
    sliced.clear()
    p_lr, s_lr = _eager_reference_generate(wb, chim_X, budget, convention, templates=long_t, stores=stores_long_ref)
    ref_long_cold_slices = list(sliced)
    _assert_beam_parity(p_lc, s_lc, p_lr, s_lr)
    assert len(opt_long_cold_slices) == 8, (
        f"Expected exactly 8 fine unit slices (no absent coarse or untouched fine), got {len(opt_long_cold_slices)}"
    )
    assert len(ref_long_cold_slices) == 15, "Positive control: eager reference sliced absent coarse + untouched fine"

    sliced.clear()
    p_lh, s_lh = wb.generate(chim_X, budget, convention, templates=long_t, stores=stores_long_opt)
    opt_long_hit_slices = list(sliced)
    p_lhr, s_lhr = _eager_reference_generate(wb, chim_X, budget, convention, templates=long_t, stores=stores_long_ref)
    _assert_beam_parity(p_lh, s_lh, p_lhr, s_lhr)
    assert s_lh["templates_solved"] == 0 and s_lh["templates_reused"] == 1
    assert opt_long_hit_slices == [], f"Expected zero wb.logs slicing on cached fine-only long_repair, got {len(opt_long_hit_slices)}"


def test_p6b_empty_templates_empty_focals_and_absent_coarse_skip_potts_and_slicing(monkeypatch):
    """Empty templates, empty focals, or coarse-only templates without coarse context return immediately
    with zero potts_bin_messages calls and zero wb.logs slicing."""
    wb, truth_X, _ = _make_beam_fixture(44169)
    wb_no_coarse = WindowBeam(wb.ws, None, wb.ws.genetic_map, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    budget = B.team(1)

    potts_calls = 0
    orig_potts = beam_mod.potts_bin_messages

    def spy_potts(*args, **kwargs):
        nonlocal potts_calls
        potts_calls += 1
        return orig_potts(*args, **kwargs)

    monkeypatch.setattr(beam_mod, "potts_bin_messages", spy_potts)
    sliced = _install_logs_slice_spy(monkeypatch, wb)

    # Empty templates
    p1, s1 = wb.generate(truth_X, budget, False, templates=[])
    assert p1 == [] and s1["windows"] == 0 and s1["changed"] == 0
    assert potts_calls == 0 and sliced == []

    # Empty focals
    p2, s2 = wb.generate(truth_X, budget, False, focals=np.empty(0, dtype=np.int64))
    assert p2 == [] and s2["windows"] == 0 and s2["changed"] == 0
    assert potts_calls == 0 and sliced == []

    # Coarse-only templates on a WindowBeam with coarse=None
    p3, s3 = wb_no_coarse.generate(truth_X, budget, False, templates=[("coarse", 0, 2)])
    assert p3 == [] and s3["windows"] == 0 and s3["changed"] == 0
    assert potts_calls == 0 and sliced == []

    # scratch_bytes also tolerates empty templates cleanly.
    assert wb.scratch_bytes(len(truth_X), 1, templates=[]) > 0


def test_p6b_dummy_inactive_units_compile_zero_undeclared_overloads():
    """Shared zero-byte dummy arrays for inactive units preserve exact Numba typed-List signatures."""
    wb, _, chim_X = _make_beam_fixture(44171)
    budget = B.team(1)
    # Run partial-window template so inactive units populate the typed Lists with zero-byte dummies.
    wb.generate(chim_X, budget, False, templates=[("fine", 4, 8)])
    for dispatcher in (
        beam_mod.compose_bin_resets,
        beam_mod.rank_table,
        beam_mod.potts_bin_messages,
        beam_mod.beam_template,
    ):
        declared = set(dispatcher.kernel_declaration.overloads)
        compiled = set(dispatcher.overloads)
        assert compiled, f"{dispatcher.kernel_declaration.function} compiled no overloads"
        undeclared = compiled - declared
        assert not undeclared, f"{dispatcher.kernel_declaration.function} compiled undeclared overloads: {undeclared}"
