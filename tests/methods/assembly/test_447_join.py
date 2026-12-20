"""Focused regression tests for v4.47.0 science/assembly/join fixes (T2-49..56, ACT-10, ACT-30, ACT-52, ACT-55)."""

from __future__ import annotations

import ast
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.count_rule import criterion, geometry
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.join import (
    alternatives,
    certify,
    count_step,
    emissions,
    kernels,
    objective,
    pair_segments,
    proposals,
)
from haplotype_reconstruction.science.assembly.join import moves as join_moves
from haplotype_reconstruction.science.assembly.join import search as join_search
from haplotype_reconstruction.stages.assembly.join_records import JOIN_CODE_ROOTS
from haplotype_reconstruction.store.identity import dependency_closure
from tests.methods.assembly.test_446_k3_join import _make_counter, _reference_settle_pure_seq
from tests.methods.assembly_aj._builders import free_growth_test
from tests.methods.assembly_aj.test_aj12_aj28_search import make_search

# Continuous tolerance well above float64 ULP/reduction drift (~1e-13) and well below scientific scale (AGENTS.md §2.6).
FLOAT_TOL = dict(rtol=1e-9, atol=1e-10)
JOIN_DIR = Path(count_step.__file__).resolve().parent


def _make_11_path_t2_49_fixture():
    """Exact 11-path fixture from T2_ADV_ASM_JOIN.md #1 (-5.0-nat divergence before v4.47.0)."""
    haps = [4, 4, 5]
    panel = [
        (0, 0, 0),
        (1, 1, 1),
        (2, 2, 2),
        (3, 3, 3),  # 4 novel cores: c0..c3
        (3, 0, 2),
        (3, 1, 2),
        (0, 2, 2),  # 3 warmup pure paths: w0..w2
        (0, 1, 2),
        (0, 2, 4),
        (1, 2, 2),
        (1, 0, 4),  # d0, d1, d2, x
    ]
    lay = emissions.EmissionLayout(7, haps, [1, 1, 1])
    lay.flat[:] = -500.0
    # s0..s4: single homozygous target vs core backup (losses 0.1, 0.2, 0.3, 1.0, 10.0).
    for s, p, backup_row, loss in (
        (0, (3, 0, 2), 3, 0.1),
        (1, (3, 1, 2), 3, 0.2),
        (2, (0, 2, 2), 0, 0.3),
        (3, (0, 1, 2), 0, 1.0),
        (4, (0, 2, 4), 0, 10.0),
    ):
        lay.block(0)[s, emissions.pair_index(p[0], p[0]), 0] = 10.0
        lay.block(1)[s, emissions.pair_index(p[1], p[1]), 0] = 10.0
        lay.block(2)[s, emissions.pair_index(p[2], p[2]), 0] = 0.0
        lay.block(1)[s, emissions.pair_index(backup_row, backup_row), 0] = 10.0
        lay.block(2)[s, emissions.pair_index(backup_row, backup_row), 0] = -loss
    # s5: shared optimal het pair (d2=(1,2,2), x=(1,0,4)) = 20.0 vs backup (c1, c1) = 10.0.
    lay.block(0)[5, emissions.pair_index(1, 1), 0] = 10.0
    lay.block(1)[5, emissions.pair_index(0, 2), 0] = 10.0
    lay.block(2)[5, emissions.pair_index(2, 4), 0] = 0.0
    lay.block(1)[5, emissions.pair_index(1, 1), 0] = 0.0
    lay.block(2)[5, emissions.pair_index(1, 1), 0] = 0.0
    # s6: hom x=(1,0,4) = 20.0 vs backup (c1, c1) = 15.0.
    lay.block(0)[6, emissions.pair_index(1, 1), 0] = 10.0
    lay.block(1)[6, emissions.pair_index(0, 0), 0] = 10.0
    lay.block(2)[6, emissions.pair_index(4, 4), 0] = 0.0
    lay.block(1)[6, emissions.pair_index(1, 1), 0] = 5.0
    lay.block(2)[6, emissions.pair_index(1, 1), 0] = 0.0
    pen = emissions.as_penalties(1000.0, lay.total_bins)
    sc = objective.panel_scores(lay, np.asarray(panel, dtype=np.int64), pen)
    return lay, pen, haps, panel, sc


@pytest.mark.method_unit("aj21")
def test_t2_49_pure_drop_plan_defers_multi_member_tie_classes_and_fixes_11_path():
    """T2-49: _safe_pure_drop_plan breaks on len(still) >= 2; 11-path fixture keeps (0,2,4) at LL=123.4."""
    # Direct unit test of both `rest` (class 0) and `else` (class >= 1) branches.
    p = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (2, 0), (2, 2)]
    # Class 0 has 3 all-covered pure rows -> dropping index 0 leaves [1, 2] still pure -> must break at [0].
    drop_r, bnd_r = count_step._safe_pure_drop_plan(p, [0, 1, 2, 3], step=4, class_of={0: 0, 1: 0, 2: 0, 3: 1})
    assert drop_r == [0] and bnd_r == [1]
    # Class 0 is singleton [0], class 1 has [1, 2] still pure -> must break at [0].
    drop_e, bnd_e = count_step._safe_pure_drop_plan(p, [0, 1, 2, 3], step=4, class_of={0: 0, 1: 1, 2: 1, 3: 2})
    assert drop_e == [0] and bnd_e == [1]
    # Singleton class 1 is still committed when cover stays intact.
    drop_s, bnd_s = count_step._safe_pure_drop_plan(p, [0, 1], step=2, class_of={0: 0, 1: 1})
    assert drop_s == [0, 1] and bnd_s == [1, 2]
    # allow_approx (class_of=None) keeps singleton-group batching for O(log K) progress.
    drop_a, _ = count_step._safe_pure_drop_plan(p, [0, 1, 2, 3], step=4, class_of=None)
    assert len(drop_a) >= 2

    # 11-path exact-Viterbi repro with unique linkage winner (0,2,4) over (1,2,2).
    lay, pen, haps, panel, sc = _make_11_path_t2_49_fixture()
    geom = geometry.RowGeometry(tuple(tuple(np.zeros((h, 1), dtype=np.int8)) for h in haps))
    link_map = {(0, 2, 4): 100.0, (1, 2, 2): 0.0}
    cs_ref = count_step.CountStep(
        layout=lay,
        penalty=pen,
        code=criterion.founder_code(haps),
        samples=7,
        geometry=geom,
        config=CountRuleParameters(),
        score=lambda rows: objective.panel_scores(lay, np.asarray(rows, dtype=np.int64), pen),
        linkage=lambda path: link_map.get(tuple(path), 0.0),
    )
    ref_p, ref_sc, _ = _reference_settle_pure_seq(cs_ref, panel, sc)
    assert (0, 2, 4) in ref_p and (1, 0, 4) not in ref_p
    assert_allclose(float(ref_sc.sum()), 123.4, **FLOAT_TOL)

    for rev in (False, True):
        calls = [0]
        cs = count_step.CountStep(
            layout=lay,
            penalty=pen,
            code=criterion.founder_code(haps),
            samples=7,
            geometry=geom,
            config=CountRuleParameters(),
            score=lambda rows: objective.panel_scores(lay, np.asarray(rows, dtype=np.int64), pen),
            tie_settings=TieSettings(reverse=rev),
            linkage=lambda path: link_map.get(tuple(path), 0.0),
            choose_panel=lambda *_a, _c=calls: (_c.__setitem__(0, _c[0] + 1) or 0),
        )
        sp, ssc, _, _ = cs.settle(panel, sc)
        assert tie_rules.panel_key(sp) == tie_rules.panel_key(ref_p)
        assert_allclose(float(ssc.sum()), 123.4, **FLOAT_TOL)
        assert calls[0] == 0

    # Without linkage, choose_panel is invoked on the deferred {d1, d2} tie for both reverse=False and reverse=True.
    for rev in (False, True):
        calls = [0]

        def _prefer_keep_d1(_kind, panels, _scores, _src, _c=calls):
            _c[0] += 1
            for i, cand in enumerate(panels):
                if (0, 2, 4) in cand and (1, 2, 2) not in cand:
                    return i
            return 0

        cs = count_step.CountStep(
            layout=lay,
            penalty=pen,
            code=criterion.founder_code(haps),
            samples=7,
            geometry=geom,
            config=CountRuleParameters(),
            score=lambda rows: objective.panel_scores(lay, np.asarray(rows, dtype=np.int64), pen),
            tie_settings=TieSettings(reverse=rev),
            choose_panel=_prefer_keep_d1,
        )
        sp, ssc, _, _ = cs.settle(panel, sc)
        assert calls[0] >= 1
        assert (0, 2, 4) in sp and (1, 0, 4) not in sp
        assert_allclose(float(ssc.sum()), 123.4, **FLOAT_TOL)


@pytest.mark.method_unit("aj21", "aj23")
def test_act52_tie_census_is_strictly_observational(monkeypatch):
    """ACT-52 / T2-50 / K-02 / D06-18: census preserves lossless bound-driven settling, dedup, duplicate collapse, and all_uncond."""
    # 1. _run_seed_births: 20 distinct seeds, batch size 3; seed 2 survives at LL=96.0, pruning seeds 3..19 by exact upper bound.
    n_seeds = 20
    selected = [(i, 0) for i in range(n_seeds)]
    lls = [float(100 - 2 * i) for i in range(n_seeds)]
    fake_refits = [(selected + [(100 + i, 1)], np.array([lls[i], 0.0]), lls[i], []) for i in range(n_seeds)]
    monkeypatch.setattr(count_step, "refit_seeds", lambda *_a: fake_refits)

    def _run_seed_case(census_sink, label):
        settled: list[int] = []

        def fake_settle(panel, scores, key=None):
            sid = int(key.split("seed")[1])
            settled.append(sid)
            survives = sid in (2, 19)
            return list(panel), scores.copy(), dict(removed_pure=0, decided=None), survives

        s = SimpleNamespace(
            selected=selected,
            likelihood=0.0,
            baseline_scores=np.zeros(2),
            forwards_kept=3,
            count_steps=1,
            count={"seed_refits": 0},
            events=[],
            tie_lock=threading.Lock(),
            seed_families={},
            label=label,
            tie_settings=TieSettings(census=census_sink),
            counter=SimpleNamespace(settle=fake_settle, growth_test=free_growth_test, label=label),
            concurrent=lambda fn, items: [fn(i) for i in items],
            class_winner=lambda _k, cands, *_a, **_kw: cands[0],
            panel_link=lambda _p: 0.0,
        )
        best, cands = count_step._run_seed_births(s)
        pruned = [e["seed"] for e in s.events if e["stage"] == "count_seed" and e["settle"].get("pruned_by_bound")]
        best_key = None if best is None else (float(best[0]), list(best[1]))
        return settled, best_key, len(cands), pruned

    sink: list = []
    base = _run_seed_case(None, None)
    assert base[0] == [0, 1, 2] and base[1] is not None and base[1][0] == 96.0 and base[3] == list(range(3, 20))
    assert _run_seed_case(sink.append, None) == base
    assert _run_seed_case(sink.append, "b0") == base

    # 2. _run_seed_births with 20 identical converged seeds still settles once under census.
    same_p = selected + [(200, 1)]
    same_sc = np.array([50.0, 0.0])
    monkeypatch.setattr(count_step, "refit_seeds", lambda *_a: [(list(same_p), same_sc.copy(), 50.0, [])] * n_seeds)
    settled_same, _, _, pruned_same = _run_seed_case(sink.append, "b0")
    assert len(settled_same) == 1 and pruned_same == []
    monkeypatch.undo()

    # 3. settle() duplicate collapse + all_uncond bulk drop run identically under census without O(K) PanelForwards.
    haps = [4, 4, 4]
    lay = emissions.EmissionLayout(4, haps, [1, 1, 1])
    lay.flat[:] = -1.0
    pen = emissions.as_penalties(1.0, lay.total_bins)
    # core[0] privately owns (b1=0, b2=0); core[1..3] privately own (b0=1..3); mosaics are all unconditionally pure.
    core = [(i, i, i) for i in range(4)]
    mosaics = [(0, 1, 2), (0, 2, 1), (0, 1, 3), (0, 3, 1)]
    panel = core + mosaics + [(0, 0, 0)]
    sc = objective.panel_scores(lay, np.asarray(panel, dtype=np.int64), pen)

    def _run_settle(with_census: bool):
        pf_calls = [0]
        cs = _make_counter(lay, pen, haps, census=sink.append if with_census else None, label="s0" if with_census else None)

        def pf_fn(p, wanted=None):
            pf_calls[0] += 1
            return certify.PanelForwards(lay, np.asarray(p, dtype=np.int64), pen, lay.total_bins, wanted=wanted)

        sp, ssc, rec, surv = cs.settle(panel, sc, key="k", panel_forwards=pf_fn)
        return tie_rules.panel_key(sp), ssc, rec["removed_pure"], surv, pf_calls[0]

    s_off = _run_settle(False)
    s_on = _run_settle(True)
    assert s_off[0] == s_on[0] and s_off[2] == s_on[2] == 5 and s_off[3] == s_on[3]
    assert s_off[4] == s_on[4] == 1  # only the final non-pure death check builds PanelForwards
    assert_allclose(s_off[1], s_on[1], **FLOAT_TOL)

    # 4. deaths() all_uncond bulk drop builds PanelForwards once for pure rows under census.
    def _run_deaths(with_census: bool):
        pf_calls = [0]
        cs = _make_counter(lay, pen, haps, census=sink.append if with_census else None, label="d0" if with_census else None)
        p_init = core + mosaics
        sc_init = objective.panel_scores(lay, np.asarray(p_init, dtype=np.int64), pen)
        stub = SimpleNamespace(
            selected=tie_rules.sort_panel(p_init),
            baseline_scores=sc_init.copy(),
            likelihood=float(sc_init.sum()),
            counter=cs,
            count_steps=1,
            count=dict(decisions=0, deaths=0, pure_mosaic_deaths=0, ambiguous=0, cycles=0, cycles_undecided=0, state_revisits=0),
            events=[],
            born=set(),
            births_frozen=False,
            count_states=set(),
            sizes=[len(p_init)],
            cleanup_steps=set(),
        )
        stub.set_panel = lambda p, s, ll: (
            setattr(stub, "selected", tie_rules.sort_panel(p)),
            setattr(stub, "baseline_scores", s),
            setattr(stub, "likelihood", float(ll)),
        )

        def pf_fn(p, wanted=None):
            pf_calls[0] += 1
            return certify.PanelForwards(lay, np.asarray(p, dtype=np.int64), pen, lay.total_bins, wanted=wanted)

        stub.panel_forwards = pf_fn
        pf0 = pf_fn(stub.selected)
        count_step.deaths(stub, pf0)
        return tie_rules.panel_key(stub.selected), stub.count["pure_mosaic_deaths"], stub.likelihood, pf_calls[0]

    d_off = _run_deaths(False)
    d_on = _run_deaths(True)
    assert d_off[:2] == d_on[:2] and d_off[3] == d_on[3] == 2  # initial pf0 + final non-pure death check
    assert_allclose(d_off[2], d_on[2], **FLOAT_TOL)


@pytest.mark.method_unit("aj12", "aj21", "aj23")
def test_t2_51_refit_and_pure_drop_caps_clear_certified(monkeypatch):
    """T2-51: survivor_cap_reached, refit_limit_reached, and count_death.pure_drop_backstop set certified=False."""
    # 1. refit_seeds records survivor_cap_reached and refit_limit_reached (and leaves converged seeds clean).
    def _cert(panel, _cands, _off, _str, _cap, panel_ll=0.0, slots=None, refit_scores=None, key=None):
        sid = int(key.split("seed")[1].split("/")[0])
        if sid == 0:
            # Keeps improving past refit_limit=2.
            nxt = list(panel)
            nxt[-1] = (9, int(panel[-1][1]) + 1)
            return (
                (-2.0, (), 0, nxt, (panel_ll + 1.0, np.array([panel_ll + 1.0]))),
                dict(accepted="local", survivors=1, exact_scores=1, accepted_likelihood_change=1.0),
                None,
            )
        if sid == 1:
            return (
                None,
                dict(
                    accepted=None,
                    survivors=500,
                    exact_scores=256,
                    accepted_likelihood_change=None,
                    survivor_cap_reached=True,
                ),
                None,
            )
        return None, dict(accepted=None, survivors=0, exact_scores=0, accepted_likelihood_change=None), None

    stub = SimpleNamespace(
        selected=[(0, 0), (1, 0), (2, 0)],
        baseline_scores=np.array([0.0]),
        likelihood=0.0,
        candidates=[(0, 0), (1, 0), (2, 0), (9, 1)],
        count_steps=1,
        sweep_backstop=2,
        block_offsets=np.array([0, 1], dtype=np.int64),
        tie_lock=threading.Lock(),
        birth_sets=1,
        forwards_kept=3,
        tie_settings=TieSettings(),
        panel_forwards=lambda _p, wanted=None: SimpleNamespace(birth_values=lambda *a, **kw: None),
        rows=lambda p: np.asarray(p, dtype=np.int64),
        claim=lambda: 1,
        concurrent=lambda fn, items: [fn(i) for i in items],
        certify=_cert,
    )
    out = count_step.refit_seeds(stub, [0, 1, 2], {})
    assert out[0][3][-1].get("refit_limit_reached") is True
    assert not any(e.get("survivor_cap_reached") for e in out[0][3])
    assert out[1][3][0].get("survivor_cap_reached") is True
    assert not any(e.get("refit_limit_reached") for e in out[1][3])
    assert not any(e.get("refit_limit_reached") or e.get("survivor_cap_reached") for e in out[2][3])

    # 2. _run_seed_births forwards both flags to count_seed events.
    sr = SimpleNamespace(
        selected=stub.selected,
        likelihood=0.0,
        count_steps=1,
        count={"seed_refits": 0},
        events=[],
        tie_lock=threading.Lock(),
        seed_families={},
        tie_settings=TieSettings(),
        counter=SimpleNamespace(settle=lambda p, sc, key=None: (list(p), sc.copy(), dict(removed_pure=0, decided=None), False)),
        concurrent=lambda fn, items: [fn(i) for i in items],
        class_winner=lambda _k, cands, *_a, **_kw: cands[0],
        panel_link=lambda _p: 0.0,
    )
    monkeypatch.setattr(count_step, "refit_seeds", lambda *_a: out)
    count_step._run_seed_births(sr)
    by_seed = {e["seed"]: e for e in sr.events if e["stage"] == "count_seed"}
    assert by_seed[0].get("refit_limit_reached") is True
    assert by_seed[1].get("survivor_cap_reached") is True
    assert "refit_limit_reached" not in by_seed[2] and "survivor_cap_reached" not in by_seed[2]
    monkeypatch.undo()

    # 3. _saw_count_cap unit checks (including base_likelihood when likelihood improved).
    assert join_search._saw_count_cap([dict(stage="count_death", pure_drop_backstop=True)], 0, 10.0)
    assert join_search._saw_count_cap([dict(stage="count_seed", refit=[dict(survivor_cap_reached=True)])], 0, 10.0)
    assert join_search._saw_count_cap([dict(stage="count_seed", refit=[dict(refit_limit_reached=True)])], 0, 10.0)
    assert not join_search._saw_count_cap(
        [dict(stage="count_seed", likelihood_change=1.0, settle=dict(skipped_settle_cap=True))],
        0,
        likelihood=110.0,
        base_likelihood=100.0,
    )
    assert join_search._saw_count_cap(
        [dict(stage="count_seed", likelihood_change=15.0, settle=dict(skipped_settle_cap=True))],
        0,
        likelihood=110.0,
        base_likelihood=100.0,
    )

    # 4. PanelSearch.run() withholds certified across count_death continue, seed caps, and seed_step_backstop.
    def _run_mode(mode: str):
        srch = make_search(runner=lambda q, o: [((0, 0), 0.0), ((1, 1), 0.0), ((0, 1), 0.0), ((1, 0), 0.0)])
        srch.sweep_backstop = 50
        monkeypatch.setattr(srch, "_tier1_sweep", lambda *a, **kw: (None, dict(stage="t1")))
        monkeypatch.setattr(srch, "certify", lambda *a, **kw: (None, dict(stage="t2"), None))
        fired = [False]
        if mode == "death_backstop_continue":

            def _cs(s, *_a, **_kw):
                if not fired[0]:
                    fired[0] = True
                    s.events.append(dict(stage="count_death", pure_mosaic=True, pure_drop_backstop=True))
                    return True
                s.events.append(dict(stage="count_birth", traps_confirmed=0))
                return False

            monkeypatch.setattr(join_search, "count_step", _cs)
        else:
            monkeypatch.setattr(
                join_search,
                "count_step",
                lambda s, *_a, **_kw: s.events.append(dict(stage="count_birth", traps_confirmed=1)) or False,
            )
            if mode == "seed_survivor_cap":
                monkeypatch.setattr(
                    join_search,
                    "seed_step",
                    lambda s: s.events.append(
                        dict(stage="count_seed", refit=[dict(survivor_cap_reached=True)], settle={})
                    )
                    or False,
                )
            elif mode == "seed_refit_limit":
                monkeypatch.setattr(
                    join_search,
                    "seed_step",
                    lambda s: s.events.append(dict(stage="count_seed", refit_limit_reached=True, settle={})) or False,
                )
            elif mode == "seed_settle_backstop_continue":

                def _ss(s):
                    if not fired[0]:
                        fired[0] = True
                        s.events.append(dict(stage="count_seed", settle=dict(pure_drop_backstop=True)))
                        return True
                    return False

                monkeypatch.setattr(join_search, "seed_step", _ss)
            elif mode == "seed_step_backstop":
                monkeypatch.setattr(join_search, "seed_step", lambda _s: True)
        return srch.run().summary

    for mode in (
        "death_backstop_continue",
        "seed_survivor_cap",
        "seed_refit_limit",
        "seed_settle_backstop_continue",
        "seed_step_backstop",
    ):
        summary = _run_mode(mode)
        assert summary.backstop_reached and not summary.certified, mode
        if mode == "seed_step_backstop":
            assert any(e.get("stage") == "seed_step_backstop" for e in summary.events)


@pytest.mark.method_unit("aj12", "aj17")
def test_act30_admissible_before_signature_and_pool_prescreen(monkeypatch):
    """ACT-30 / K-01 / T2-52: admissible runs before signature; _materialize preserves identity; replace pre-screen is exact."""
    # 1. best_improvement never calls signature on inadmissible moves.
    sig_seen: list = []
    adm_seen: list = []
    bounds = np.array([-5.0, -4.0, -3.0], dtype=np.float64)
    canon = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 1], [0, 0, 0, 0, 2]], dtype=np.int64)
    panels = [[(0, 0)], [(1, 1)], [(2, 2)]]
    best, _, scored = join_moves.best_improvement(
        bounds,
        canon,
        lambda m: panels[m],
        lambda p, m: (-1004.0, None),
        -1000.0,
        signature=lambda p: (sig_seen.append(p) or tuple(p)),
        admissible=lambda p: (adm_seen.append(p), p != [(0, 0)])[1],
    )
    assert scored == 1 and best[2] == 1
    assert adm_seen == [[(0, 0)], [(1, 1)]]
    assert sig_seen == [[(1, 1)]]

    # 2. _materialize preserves tuple identity for unchanged rows; checker supports changed= indices.
    base = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
    cands = [(0, 0, 0)]
    for desc, mod_slots in (
        (("replace", 1, 0), {1}),
        (("local", 0, 2, 3), {0}),
        (("onesided", 2, 0, 1), {2}),
        (("splice", 0, 2, 2), {0, 2}),
        (("cycle", 1, (1, 0, 2)), {0, 1}),
    ):
        mat = join_search._materialize(desc, base, cands)
        for i in range(len(base)):
            if i not in mod_slots:
                assert mat[i] is base[i]
        chk = join_search._AdmissibilityChecker(base)
        assert chk.check(mat, changed=mod_slots) is join_search._admissible(base, mat)

    # 3. Differential check of _certify_moves pool replace(f, c) pre-screening (base_dups = 0, 1, 2; births True/False).
    rng = np.random.default_rng(447030)
    srch = make_search()
    orig_bi = join_search.best_improvement
    for base_dups in (0, 1, 2):
        for with_births in (False, True):
            k = 4
            blocks = 2
            lay = emissions.EmissionLayout(4, [4, 4], [2, 2])
            lay.flat[:] = rng.normal(-1.0, 1.0, size=lay.flat.shape)
            srch.layout = lay
            srch.total_bins = lay.total_bins
            srch.block_offsets = np.ascontiguousarray(lay.offsets[:-1], dtype=np.int64)
            srch.block_sizes = [4, 4]
            srch.blocks = blocks
            srch.penalty = emissions.as_penalties(1.0, lay.total_bins)
            srch.forwards_cache.clear()
            srch.births_by_set.clear()
            if base_dups == 0:
                panel = [(0, 0), (1, 1), (0, 2), (2, 0)]
            elif base_dups == 1:
                panel = [(0, 0), (0, 0), (1, 1), (2, 2)]
            else:
                panel = [(0, 0), (0, 0), (1, 1), (1, 1)]
            pool = [(a, b) for a in range(4) for b in range(4) if (a, b) not in set(panel)]
            srch.candidates = list(panel) + pool
            srch.capacity = k + (2 if with_births else 0)
            monkeypatch.setattr(
                join_search,
                "lower_bounds",
                lambda mv, *_a, **_kw: (
                    np.where(mv.size_change == 0, -50.0, np.inf).astype(np.float64),
                    {},
                ),
            )
            captured = []

            def spy_bi(bnds, canon_arr, mat_fn, *_a, admissible=None, **_kw):
                captured.append((bnds.copy(), canon_arr.copy(), mat_fn, admissible))
                return None, 0, 0

            monkeypatch.setattr(join_search, "best_improvement", spy_bi)
            srch.certify(panel, srch.candidates, 0, False, srch.capacity, panel_ll=0.0)
            bnds, canon_arr, mat_fn, adm_fn = captured[0]
            for m in range(len(bnds)):
                if int(canon_arr[m, 0]) == join_moves.REPLACE:
                    assert bool(np.isfinite(bnds[m])) is bool(adm_fn(mat_fn(m))), (base_dups, with_births, m)
    monkeypatch.setattr(join_search, "best_improvement", orig_bi)


@pytest.mark.method_unit("aj15", "aj17", "aj23")
def test_act10_novelty_chunking_and_cache_budgets(monkeypatch):
    """ACT-10 / RAM-01 / RAM-02 / T2-56: chunked candidate_novelty, forwards byte budget, per-set birth cap & lock."""
    # 1. candidate_novelty chunked parity & max slice width.
    rng = np.random.default_rng(447010)
    samples = 7
    haps = [5, 5, 5]
    lay = emissions.EmissionLayout(samples, haps, [2, 2, 2])
    lay.flat[:] = rng.normal(-2.0, 2.0, size=lay.flat.shape)
    pen = emissions.as_penalties(1.0, lay.total_bins)
    local = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int64)
    cands = np.array(
        [[a, b, c] for a in range(5) for b in range(5) for c in range(2)],
        dtype=np.int64,
    )
    elig = np.ones(len(cands), dtype=np.bool_)
    base_sc = objective.panel_scores(lay, local, pen) - 5.0  # ensure many candidates are chosen
    ws = proposals.prepare_candidate_scores(lay, cands)
    ref_nov, ref_cnt = proposals.candidate_novelty(local, cands, pen, base_sc, elig, workspace=ws)
    assert ref_cnt > 10

    orig_ps = proposals.prefix_scores
    for max_cols in (1, 3, 7):
        seen_widths: list[int] = []

        def spy_ps(*args, _w=seen_widths):
            _w.append(int(args[6].shape[0]))
            return orig_ps(*args)

        monkeypatch.setattr(proposals, "_NOVELTY_CHUNK_BYTES", max_cols * 8 * samples)
        monkeypatch.setattr(proposals, "prefix_scores", spy_ps)
        got_nov, got_cnt = proposals.candidate_novelty(local, cands, pen, base_sc, elig, workspace=ws)
        assert got_cnt == ref_cnt
        assert seen_widths and max(seen_widths) <= max_cols and sum(seen_widths) == ref_cnt
        assert_allclose(got_nov, ref_nov, **FLOAT_TOL)
    monkeypatch.undo()

    # 2. forwards_cache byte budget evicts oldest entries even when forwards_kept is high (K + 1).
    pf_stub = SimpleNamespace(
        layout=lay,
        penalty=pen,
        total_bins=lay.total_bins,
        forwards_cache={},
        births_by_set={},
        birth_sets=4,
        forwards_kept=30,
        _cache_lock=threading.Lock(),
        claim=lambda: 1,
        rows=lambda p: np.asarray(p, dtype=np.int64),
    )
    p_a = [(0, 0, 0), (1, 1, 1), (2, 2, 2)]
    p_b = [(0, 0, 0), (1, 1, 1), (3, 3, 3)]
    p_c = [(0, 0, 0), (1, 1, 1), (4, 4, 4)]
    pf_a = join_search.PanelSearch.panel_forwards(pf_stub, p_a)
    one_bytes = certify.forwards_entry_bytes(pf_a)
    assert one_bytes > 0
    # Budget fits at most 2 full entries -> inserting 3rd evicts oldest (p_a).
    pf_stub.forwards_cache_bytes = 2 * one_bytes + 64
    join_search.PanelSearch.panel_forwards(pf_stub, p_b)
    join_search.PanelSearch.panel_forwards(pf_stub, p_c)
    assert len(pf_stub.forwards_cache) <= 2
    assert sum(certify.forwards_entry_bytes(v) for v in pf_stub.forwards_cache.values()) <= pf_stub.forwards_cache_bytes
    assert tuple(sorted(p_a)) not in pf_stub.forwards_cache

    # 3. births_by_set merge in panel_forwards bounds shared dict by remaining max_entries.
    key_c = tuple(sorted(p_c))
    pf_stub.birth_cache_bytes = 3 * 8 * samples
    pf_stub.births_by_set[key_c] = {b"k0": np.zeros(samples), b"k1": np.zeros(samples)}
    pf_stub.forwards_cache[key_c].births = {
        b"k1": np.zeros(samples),
        b"k2": np.zeros(samples),
        b"k3": np.zeros(samples),
        b"k4": np.zeros(samples),
    }
    res_c = join_search.PanelSearch.panel_forwards(pf_stub, p_c)
    assert len(res_c.births) == 3

    # 4. refit_seeds passes max_cache_bytes = _BIRTH_CACHE_BYTES // len(wanted_by_set) and locks finally trim.
    monkeypatch.setattr(count_step, "_BIRTH_CACHE_BYTES", 8 * 8 * samples)
    seen_budgets: list[int] = []
    lock_events: list[str] = []

    class _TrackedLock:
        def __init__(self):
            self.held = False

        def __enter__(self):
            self.held = True
            return self

        def __exit__(self, *_a):
            self.held = False
            return False

    tlock = _TrackedLock()

    class _LockCheckedDict(dict):
        def pop(self, *args, **kwargs):
            if len(self) > 2:
                lock_events.append("held" if tlock.held else "unheld")
            return super().pop(*args, **kwargs)

    pf_by_key: dict = {}

    def _get_pf(p, wanted=None):
        pk = tuple(sorted(map(tuple, p)))
        if pk not in pf_by_key:
            # Seed one pass-1 set with 6 entries (to verify trimming 6 -> 4) and the other with 0 (to verify warming cap).
            init_n = 6 if (10, 0) in pk else 0
            bdict = {f"old{i}".encode(): np.zeros(samples) for i in range(init_n)}

            def _bv(pts, _o, *, max_cache_bytes=None):
                seen_budgets.append(int(max_cache_bytes))
                return np.zeros((samples, len(pts)))

            pf_by_key[pk] = SimpleNamespace(births=bdict, _births_lock=tlock, birth_values=_bv)
        return pf_by_key[pk]

    def _cert_two(panel, *_a, panel_ll=0.0, key=None, **_kw):
        sid = int(key.split("seed")[1].split("/")[0])
        pidx = int(key.split("/p")[1])
        if pidx == 0:
            nxt = list(panel)
            nxt[-1] = (10 + sid, 0)
            return (
                (-2.0, (), 0, nxt, (panel_ll + 1.0, np.zeros(samples))),
                dict(accepted="r", survivors=1, exact_scores=1, accepted_likelihood_change=1.0),
                None,
            )
        return None, dict(accepted=None, survivors=0, exact_scores=0, accepted_likelihood_change=None), None

    fc = _LockCheckedDict({(((i, 0),),): object() for i in range(6)})
    stub_r = SimpleNamespace(
        selected=[(0, 0), (1, 0), (2, 0), (3, 0)],
        baseline_scores=np.zeros(samples),
        likelihood=0.0,
        candidates=[(0, 0), (1, 0), (2, 0), (3, 0), (20, 0)],
        count_steps=1,
        sweep_backstop=2,
        block_offsets=np.array([0, 1], dtype=np.int64),
        birth_sets=1,
        forwards_kept=2,
        forwards_cache=fc,
        births_by_set={},
        _cache_lock=tlock,
        tie_settings=TieSettings(),
        panel_forwards=_get_pf,
        rows=lambda p: np.asarray(p, dtype=np.int64),
        claim=lambda: 1,
        concurrent=lambda fn, items: [fn(i) for i in items],
        certify=_cert_two,
    )
    count_step.refit_seeds(stub_r, [0, 1], {})
    # Pass 0 has 1 distinct path_set (budget 8 entries); pass 1 has 2 distinct path_sets (budget 4 entries each).
    assert (4 * 8 * samples) in seen_budgets
    # Every existing oversized births dict on pass 1 was trimmed to <= 4 entries.
    assert all(len(pf.births) <= 4 for pk, pf in pf_by_key.items() if len(pk) == 5)
    assert len(stub_r.forwards_cache) <= 2 and stub_r.forwards_kept == 2
    assert lock_events and all(ev == "held" for ev in lock_events)
    assert not hasattr(stub_r, "birth_cache_bytes")

    # 5. _run_seed_births restores forwards_kept and drops unneeded entries under _cache_lock before settle().
    sel_b = [(i, 0) for i in range(10)]
    refit_panels = [sel_b + [(50 + i, 1)] for i in range(10)]
    fake_ref_b = [(refit_panels[i], np.array([float(100 - i), 0.0]), float(100 - i), []) for i in range(10)]
    lock_b = _TrackedLock()
    pop_states: list[bool] = []

    class _AnyPopDict(dict):
        def pop(self, *args, **kwargs):
            pop_states.append(lock_b.held)
            return super().pop(*args, **kwargs)

    seen_in_settle: list[tuple[int, set]] = []

    def _fake_refit_b(srch, _ch, _rs):
        srch.forwards_kept = 99
        for i in range(10):
            srch.forwards_cache[tuple(sorted(refit_panels[i]))] = object()
        srch.forwards_cache[(((999, 999),),)] = object()
        return fake_ref_b

    monkeypatch.setattr(count_step, "refit_seeds", _fake_refit_b)
    s_b = SimpleNamespace(
        selected=sel_b,
        likelihood=0.0,
        count_steps=1,
        count={"seed_refits": 0},
        events=[],
        tie_lock=threading.Lock(),
        seed_families={},
        tie_settings=TieSettings(),
        forwards_cache=_AnyPopDict(),
        forwards_kept=3,
        _cache_lock=lock_b,
        counter=SimpleNamespace(
            settle=lambda p, sc, key=None: (
                seen_in_settle.append((s_b.forwards_kept, set(s_b.forwards_cache.keys())))
                or (list(p), sc.copy(), dict(removed_pure=0, decided=None), False)
            )
        ),
        concurrent=lambda fn, items: [fn(i) for i in items],
        class_winner=lambda _k, cands, *_a, **_kw: cands[0],
        panel_link=lambda _p: 0.0,
    )
    count_step._run_seed_births(s_b)
    top_keys = {tuple(sorted(refit_panels[i])) for i in range(count_step._SETTLE_ENDPOINT_CAP)}
    assert seen_in_settle and all(kept == 3 and len(keys) <= 3 and keys <= top_keys for kept, keys in seen_in_settle)
    assert pop_states and all(pop_states)


@pytest.mark.method_unit("aj02", "aj19")
def test_act55_pair_segment_dp_unregistered_and_guarded():
    """ACT-55 / L-02: pair_segment_dp is removed from kernels.SIGNATURES, un-registered, and bin-guarded."""
    assert "join.pair_segments.pair_segment_dp" not in kernels.SIGNATURES
    assert kernels.overloads_for(pair_segments.__name__, "pair_segment_dp") == ()
    assert "pair_segment_dp" not in pair_segments.__all__
    for path in (Path(count_step.__file__).resolve().parents[3]).rglob("*.py"):
        if path.resolve() == Path(pair_segments.__file__).resolve():
            continue
        assert "pair_segment_dp" not in path.read_text(), str(path)

    rng = np.random.default_rng(447055)
    k, m = 5, 12
    first, second = objective.pair_lists(np.ones(k, dtype=np.bool_))
    qa = np.array([a for a in range(k) for b in range(a + 1, k)], dtype=np.int64)
    qb = np.array([b for a in range(k) for b in range(a + 1, k)], dtype=np.int64)
    for arr in (first, second, qa, qb):
        arr.setflags(write=False)  # verify read-only inputs never trigger undeclared interval_values overload
    em = rng.normal(size=(m, len(first)))
    pen = np.array([0.0] + [1.5] * (m - 1), dtype=np.float64)
    vp, _, _, _ = pair_segments.pair_segment_dp(em, first, second, qa, qb, pen, True)
    vu, _, _, _ = pair_segments.pair_segment_dp(em, first, second, qa, qb, pen, False)
    assert_allclose(vp, vu, **FLOAT_TOL)

    with pytest.raises(ValueError, match="max_bins|limited"):
        pair_segments.pair_segment_dp(em, first, second, qa, qb, pen, True, max_bins=m - 1)

    for decl in declarations():
        if decl.module == pair_segments.__name__:
            assert decl.function not in ("pair_segment_dp", "_grow_segments", "_segment_step", "_prune_segments")
            assert set(decl.dispatcher.signatures) <= set(decl.overloads)


@pytest.mark.method_unit("aj17", "aj29")
def test_t2_53_54_55_slots_validation_cap_family_and_replay_loop_doc():
    """T2-53..55: shared _normalise_slots, cap_family_record aux lists, ReplayLoop legacy field docs."""
    rows = np.array([[0, 0], [1, 1], [2, 2]], dtype=np.int64)
    pool = np.array([[0, 1]], dtype=np.int64)
    empty_pool = np.zeros((0, 2), dtype=np.int64)

    for bad_type in (np.array([True, False, False]), [True], (0, np.bool_(True)), [1.5], ["0"]):
        with pytest.raises(TypeError):
            join_moves.Moves(rows, 5).add_pool(pool, slots=bad_type)
        with pytest.raises(TypeError):
            join_moves.Moves(rows, 5).add_pool(empty_pool, slots=bad_type)
        with pytest.raises(TypeError):
            join_moves.Moves(rows, 5).add_structural([3, 3], slots=bad_type)
    for bad_idx in ([-1], [3], [0, 99]):
        with pytest.raises(IndexError):
            join_moves.Moves(rows, 5).add_pool(pool, slots=bad_idx)
        with pytest.raises(IndexError):
            join_moves.Moves(rows, 5).add_structural([3, 3], slots=bad_idx)
    assert join_moves._normalise_slots(3, (np.int32(2), 0, 2)).tolist() == [0, 2]

    # T2-54: cap_family_record caps oversized replay_panels & cycle_excluded_panels even when len(panels) <= cap.
    small = [((0, 0),), ((1, 1),)]
    big_list = [((i, 0),) for i in range(25)]
    big_tuple = tuple(((i, 1),) for i in range(25))
    sel = ((12, 0),)
    fam = dict(
        status="unresolved_search",
        panels=list(small),
        selected_panel=sel,
        replay_panels=list(big_list),
        cycle_excluded_panels=big_tuple,
    )
    capped = alternatives.cap_family_record(fam, cap=10)
    assert capped is not fam
    assert len(fam["replay_panels"]) == 25  # input unchanged
    assert capped["panels"] == small and capped["status"] == "unresolved_search"
    assert isinstance(capped["replay_panels"], list) and len(capped["replay_panels"]) <= 10
    assert sel in capped["replay_panels"]
    assert isinstance(capped["cycle_excluded_panels"], tuple) and len(capped["cycle_excluded_panels"]) <= 10
    # Empty panels + oversized replay_panels also capped cleanly.
    fam_empty = dict(panels=[], replay_panels=list(big_list))
    assert len(alternatives.cap_family_record(fam_empty, cap=8)["replay_panels"]) <= 8
    # Un-overflowing family returns exact same object.
    fam_ok = dict(panels=small, replay_panels=small, cycle_excluded_panels=())
    assert alternatives.cap_family_record(fam_ok, cap=8) is fam_ok

    # T2-55: ReplayLoop preserves legacy queued/visited attributes and documents them as legacy read-only compat.
    loop = alternatives.ReplayLoop()
    assert loop.queued == {()} and loop.visited == set()
    doc = (alternatives.ReplayLoop.__doc__ or "").lower()
    assert "legacy" in doc and "queued" in doc and "visited" in doc


@pytest.mark.method_unit("aj01", "aj02")
def test_447_join_code_roots_overloads_and_hygiene():
    """JOIN_CODE_ROOTS covers 89 modules with no forbidden imports/tokens or undeclared join overloads."""
    closure = dependency_closure(JOIN_CODE_ROOTS)
    assert len(closure) == 89
    assert "haplotype_reconstruction.stages.assembly.join_replay" in closure
    assert "haplotype_reconstruction.science.assembly.count_rule.interval" in closure
    assert "haplotype_reconstruction.science.assembly.prepared" in closure  # shared site informativity
    assert "haplotype_reconstruction.core.positions" in closure  # ChromosomeGeneticMap.inverse_morgans
    for py_file in sorted(JOIN_DIR.glob("*.py")):
        text = py_file.read_text()
        assert "types.Array(" not in text, py_file.name
        assert re.search(r"\bbic\b", text, re.IGNORECASE) is None, py_file.name
        assert (py_file.stat().st_mode & 0o777) != 0o600, py_file.name
        tree = ast.parse(text, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for bad in ("refinement", "exchange", "gap_refit"):
                    assert bad not in node.module, f"{py_file.name} imports {node.module}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in ("refinement", "exchange", "gap_refit"):
                        assert bad not in alias.name, f"{py_file.name} imports {alias.name}"


@pytest.mark.method_unit("aj21")
def test_adv47_03_02_settle_batching_and_hierarchy_costs(monkeypatch):
    """ADV47-03-02: _run_seed_births batches settle() within forwards budget; costs.py debits per-worker buffers."""
    from haplotype_reconstruction.contracts.assembly import JoinSettings, JoinTask
    from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
    from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
    from haplotype_reconstruction.science.assembly.hierarchy.costs import batch_memory_bytes
    from haplotype_reconstruction.science.assembly.parameters import JoinParameters, LinkerParameters

    n_seeds = 10
    selected = [(i, 0) for i in range(n_seeds)]
    # 10 distinct panels tied in LL so the cut tie class keeps all 10 (<= 2 * _SETTLE_ENDPOINT_CAP = 12).
    refit_panels = [selected + [(100 + i, 1)] for i in range(n_seeds)]
    fake_refits = [(refit_panels[i], np.array([50.0, 0.0], dtype=np.float64), 50.0, []) for i in range(n_seeds)]
    monkeypatch.setattr(count_step, "refit_seeds", lambda *_a: fake_refits)

    def _run_with(forwards_kept, *, cache_bytes=None, samples=0, total_bins=0):
        batch_sizes: list[int] = []
        settled_order: list[int] = []
        sel_key = tuple(sorted(selected))
        sel_present_in_settle: list[bool] = []
        cache: dict = {sel_key: object()}

        def fake_concurrent(fn, items):
            batch_sizes.append(len(items))
            return [fn(it) for it in items]

        def fake_settle(panel, scores, key=None):
            sid = int(key.split("seed")[1])
            settled_order.append(sid)
            sel_present_in_settle.append(sel_key in cache)
            survives = sid in (2, 7)
            return list(panel), scores.copy(), dict(removed_pure=0, decided=None, tag=sid), survives

        ns = dict(
            selected=selected,
            likelihood=0.0,
            baseline_scores=np.zeros(2),
            count_steps=1,
            count={"seed_refits": 0},
            events=[],
            tie_lock=threading.Lock(),
            seed_families={},
            tie_settings=TieSettings(),
            forwards_cache=cache,
            forwards_kept=forwards_kept,
            _cache_lock=threading.Lock(),
            counter=SimpleNamespace(settle=fake_settle, growth_test=free_growth_test),
            concurrent=fake_concurrent,
            class_winner=lambda _k, cands, *_a, **_kw: cands[0],
            panel_link=lambda _p: 0.0,
        )
        if samples:
            ns["samples"] = samples
            ns["total_bins"] = total_bins
            ns["block_sizes"] = (n_seeds, n_seeds)
        if cache_bytes is not None:
            ns["forwards_cache_bytes"] = cache_bytes
        s = SimpleNamespace(**ns)
        best, cands = count_step._run_seed_births(s)
        return batch_sizes, settled_order, sel_present_in_settle, best, len(cands)

    bs_3, ord_3, sel_3, best_3, nc_3 = _run_with(3)
    assert bs_3 == [3, 3, 3, 1]
    assert ord_3 == list(range(10))
    assert not any(sel_3)
    assert nc_3 == 2

    # Byte-budget override tighter than forwards_kept shrinks settle_batch while keeping identical order/result.
    k_born = n_seeds + 1
    one_bytes = 8 * 100 * 50 * (k_born + 1) + 100 * (8 + k_born * (18 + 2 * k_born))
    bs_2, ord_2, _, best_2, nc_2 = _run_with(6, cache_bytes=2 * one_bytes + 32, samples=100, total_bins=50)
    assert bs_2 == [2, 2, 2, 2, 2]
    assert ord_2 == ord_3 and nc_2 == nc_3 and best_2[1] == best_3[1]

    # Born panel (k_born = K + 1) exceeds nominal K metadata slightly, so 3 * full_entry_bytes > budget -> batch 2.
    bs_30, ord_30, _, _, _ = _run_with(3, samples=2500, total_bins=4000)
    assert bs_30 == [2, 2, 2, 2, 2] and ord_30 == ord_3

    # hierarchy/costs.py: multi-block batch_memory_bytes scales kept_bounds + structural chunk by refit_workers.
    gm = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=5.0)
    k, n_s, blocks, spb = 6, 256, 4, 200
    prep = tuple(
        PreparedPanel(
            b, b * spb, np.linspace(b * 1_000_000, (b + 1) * 1_000_000 - 10, spb, dtype=np.int64),
            np.ones(spb, dtype=bool), np.zeros((1, spb), dtype=np.int8), np.zeros((1, spb), dtype=np.int8),
            np.full((1, spb), 0.5, dtype=np.float64), np.ones((1, spb), dtype=np.float64),
        )
        for b in range(blocks)
    )
    comps = tuple(FounderComponent(b, b + 1, np.zeros((k, 1), dtype=np.int32)) for b in range(blocks))
    settings = JoinSettings(LinkerParameters(), JoinParameters(tensor_budget_mb=1), CountRuleParameters(), 0.5, False, gm)
    task = JoinTask(0, comps, prep, np.arange(n_s, dtype=np.int64), settings)
    m1 = batch_memory_bytes(task, max_cores=1)
    m2 = batch_memory_bytes(task, max_cores=2)
    min_worker_delta = 2 * certify._KEPT_BOUNDS_BYTES + 8 * n_s * join_moves.MOVES_PER_CHUNK
    assert m2 - m1 >= min_worker_delta
    # Single-block task stays compact (no multi-block 2 * _KEPT_BOUNDS_BYTES floor).
    t1 = JoinTask(0, comps[:1], prep[:1], np.arange(8, dtype=np.int64), settings)
    assert batch_memory_bytes(t1, max_cores=1) < (16 << 20)


@pytest.mark.method_unit("aj21")
def test_adv47_03_06_refit_seeds_prunes_and_trims_births_before_raising_birth_sets(monkeypatch):
    """ADV47-03-06: refit_seeds prunes stale births_by_set and trims retained dicts before raising birth_sets."""
    samples = 4
    entry_bytes = 8 * samples
    # Total budget = 12 entries across all active path sets.
    monkeypatch.setattr(count_step, "_BIRTH_CACHE_BYTES", 12 * entry_bytes)
    monkeypatch.setattr(count_step, "_BIRTH_CHUNK", 16)

    def _run_case(n_active: int, *, pass0_keep_active: bool):
        selected = [(i, 0) for i in range(max(2, n_active))]
        # Seed 0..n_active-1 start at distinct panels on pass 1 (or single shared panel on pass 0).
        active_pass0 = tuple(sorted(selected))
        stale_keys = [(((900 + i, 0),),) for i in range(count_step.BIRTH_SETS)]
        events: list[tuple[str, int, int]] = []
        lock = threading.Lock()
        births_by_set: dict = {sk: {f"s{j}".encode(): np.zeros(samples) for j in range(12)} for sk in stale_keys}
        if pass0_keep_active:
            births_by_set[active_pass0] = {f"a{j}".encode(): np.zeros(samples) for j in range(20)}

        class _SearchStub:
            pass

        s = _SearchStub()
        s.selected = selected
        s.baseline_scores = np.zeros(samples)
        s.likelihood = 0.0
        s.candidates = list(selected) + [(500 + i, 0) for i in range(16)]
        s.count_steps = 1
        s.sweep_backstop = 2
        s.block_offsets = np.array([0, 1], dtype=np.int64)
        s._birth_sets = count_step.BIRTH_SETS
        s.forwards_kept = 3
        s.forwards_cache = {}
        s.births_by_set = births_by_set
        s._cache_lock = lock
        s.tie_settings = TieSettings()
        s.rows = lambda p: np.asarray(p, dtype=np.int64)
        s.claim = lambda: 1
        s.concurrent = lambda fn, items: [fn(i) for i in items]

        def _total_entries():
            return sum(len(d) for d in s.births_by_set.values())

        def _set_birth_sets(val):
            # When raising birth_sets, births_by_set must already be pruned & trimmed within _BIRTH_CACHE_BYTES.
            assert lock.locked()
            if val > s._birth_sets:
                events.append(("raise", len(s.births_by_set), _total_entries()))
                assert _total_entries() <= 12
            s._birth_sets = val

        type(s).birth_sets = property(lambda self: self._birth_sets, lambda self, v: _set_birth_sets(v))

        def _panel_forwards(panel, wanted=None):
            pkey = tuple(sorted(set(map(tuple, panel))))
            bdict = s.births_by_set.setdefault(pkey, {})

            def _birth_values(pts, _offs, max_cache_bytes=None):
                cap = int(max_cache_bytes) // entry_bytes
                for r in pts:
                    if len(bdict) < cap:
                        bdict[r.tobytes()] = np.zeros(samples)
                assert _total_entries() <= 12, f"overshot during warmup: {_total_entries()} > 12"
                return np.zeros((samples, len(pts)))

            assert _total_entries() <= 12, f"overshot on panel_forwards: {_total_entries()} > 12"
            return SimpleNamespace(births=bdict, birth_values=_birth_values)

        def _certify(panel, *_a, panel_ll=0.0, key=None, **_kw):
            sid = int(key.split("seed")[1].split("/")[0])
            pidx = int(key.split("/p")[1])
            if pidx == 0 and n_active > 1:
                nxt = list(panel)
                nxt[-1] = (200 + sid, 1)
                return (
                    (-1.0, (), 0, nxt, (panel_ll + 1.0, np.zeros(samples))),
                    dict(accepted="r", survivors=1, exact_scores=1, accepted_likelihood_change=1.0),
                    None,
                )
            return None, dict(accepted=None, survivors=0, exact_scores=0, accepted_likelihood_change=None), None

        s.panel_forwards = _panel_forwards
        s.certify = _certify
        # Inject stale entries right before pass 1 (when n_active > 1) by hooking certify_pass via s.concurrent.
        orig_conc = s.concurrent
        conc_calls = [0]

        def _conc_with_stale(fn, items):
            out = orig_conc(fn, items)
            if conc_calls[0] == 0 and n_active > 1:
                for sk in stale_keys[:2]:
                    s.births_by_set[sk] = {f"x{j}".encode(): np.zeros(samples) for j in range(12)}
            conc_calls[0] += 1
            return out

        s.concurrent = _conc_with_stale
        count_step.refit_seeds(s, list(range(n_active)), {})
        for sk in stale_keys:
            if sk not in {active_pass0}:
                assert sk not in s.births_by_set or n_active == 0
        return events, s

    # Case 1: 1 active set with oversized retained dict (20 > 12) + 4 stale sets (4*12 = 48).
    _, s1 = _run_case(1, pass0_keep_active=True)
    # Case 2: 2 disjoint sets (< BIRTH_SETS = 4) + stale sets: stale pruned so total never exceeds 12.
    _, s2 = _run_case(2, pass0_keep_active=False)
    # Case 3: 6 disjoint sets (> BIRTH_SETS = 4) + stale sets: stale pruned before birth_sets raised to 6.
    ev6, s6 = _run_case(6, pass0_keep_active=True)
    assert ev6 and all(tot == 0 for _, _, tot in ev6)
    assert len(s1.births_by_set) <= count_step.BIRTH_SETS
    assert len(s2.births_by_set) <= count_step.BIRTH_SETS
    assert len(s6.births_by_set) <= count_step.BIRTH_SETS
