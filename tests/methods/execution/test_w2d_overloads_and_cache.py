"""Wave 2D regression tests: overload deduplication/slimming (B-058), zero-miss cache warm-up (B-099),
catalog kernel-root coverage (B-098), and sticky enable_caches() (B-119a)."""

from __future__ import annotations

import importlib
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest
from numba import types
from numba.typed import List

from haplotype_reconstruction.core import kernels as core_kernels
from haplotype_reconstruction.engine.graph import TaskKey
from haplotype_reconstruction.stages.catalog import STAGES
from haplotype_reconstruction.stages.graph import stage_kernel_modules
from tests.methods.execution._builders import fresh_python, result_of

pytestmark = pytest.mark.method_unit("eng-27")


# ---------------------------------------------------------------------------
# (a) B-058: Zero duplicate overloads & slimmed refinement/overloads.py
# ---------------------------------------------------------------------------


def test_kernel_decorator_deduplicates_overloads_preserving_order():
    sig_a = (types.int64, types.int64)
    sig_b = (types.float64, types.float64)
    sig_c = (types.int32, types.int32)

    @core_kernels.kernel(overloads=(sig_a, sig_b, sig_a, sig_c, sig_b, sig_a), cache=False)
    def _w2d_dedup_probe(x, y):
        return x + y

    try:
        assert _w2d_dedup_probe.kernel_declaration.overloads == (sig_a, sig_b, sig_c)
    finally:
        core_kernels._DECLARATIONS.pop((__name__, _w2d_dedup_probe.py_func.__qualname__), None)


def test_all_registered_kernels_have_zero_duplicate_overloads():
    # Import all refinement and exchange kernel modules so every refinement declaration is registered.
    for mod in (
        "haplotype_reconstruction.science.assembly.exchange",
        "haplotype_reconstruction.science.assembly.orders",
        "haplotype_reconstruction.science.assembly.refinement.acceptance",
        "haplotype_reconstruction.science.assembly.refinement.beam",
        "haplotype_reconstruction.science.assembly.refinement.checkpoints",
        "haplotype_reconstruction.science.assembly.refinement.component_workspace",
        "haplotype_reconstruction.science.assembly.refinement.count",
        "haplotype_reconstruction.science.assembly.refinement.gains",
        "haplotype_reconstruction.science.assembly.refinement.guard",
        "haplotype_reconstruction.science.assembly.refinement.messages",
        "haplotype_reconstruction.science.assembly.refinement.objective",
        "haplotype_reconstruction.science.assembly.refinement.proposals",
        "haplotype_reconstruction.science.assembly.refinement.seeded_search",
        "haplotype_reconstruction.science.assembly.refinement.window",
    ):
        importlib.import_module(mod)

    duplicates = [
        (d.module, d.function, len(d.overloads), len(set(d.overloads)))
        for d in core_kernels.declarations()
        if len(d.overloads) != len(set(d.overloads))
    ]
    assert duplicates == []


def test_refinement_overloads_pruned_dead_keys_and_collapsed_debit():
    from haplotype_reconstruction.science.assembly.refinement import overloads, proposals

    # Dead solve_focal_reference removed from proposals and overloads.
    assert not hasattr(proposals, "solve_focal_reference")
    assert overloads.overloads_for(proposals.__name__, "solve_focal_reference") == ()

    # Five unused emissions.* empty keys are absent.
    for fn in ("centred_likelihoods", "pair_code", "pair_index", "predictive_likelihood", "robust_log_likelihood"):
        assert overloads.overloads_for("haplotype_reconstruction.science.assembly.refinement.emissions", fn) == ()

    # _debit collapsed via inline wrapper + 1-overload _debit_core.
    assert proposals._debit.kernel_declaration.overloads == ()
    assert len(proposals._debit_core.kernel_declaration.overloads) == 1
    assert len(proposals._charge_window.kernel_declaration.overloads) == 1
    # KC-02b normalized emissions to list(f64[3]:ro) and wrapped unit0/FRONTIER literals in np.int64.
    assert len(proposals.window_dp.kernel_declaration.overloads) == 1
    assert len(proposals._canonical_restricted.kernel_declaration.overloads) == 1
    assert len(proposals._restricted_programme.kernel_declaration.overloads) == 1

    # Verify _debit / _debit_core arithmetic across empty budget, shift=0, shift>0, and overflow.
    empty = np.empty(0, dtype=np.int64)
    proposals._debit(empty, 3, 128, 10, 5)
    assert len(empty) == 0

    w0 = np.zeros(24, dtype=np.int64)
    w0[0] = 1_000_000
    proposals._debit(w0, 4, 128, 10, 5, 2)
    assert w0[0] == 1_000_000 - 12_800
    assert w0[1] == 12_800
    assert w0[4 + 4] == 12_800

    # shift=10 (quantum = 1024): ceil(128 * 17 / 1024) = ceil(2176 / 1024) = 3.
    ws = np.zeros(24, dtype=np.int64)
    ws[0] = 100
    ws[20] = 10
    proposals._debit(ws, 7, 128, 17)
    assert ws[0] == 97 and ws[1] == 3 and ws[4 + 7] == 3

    # Native overflow records the stop so Numba can free its buffers before Python raises.
    w_small = np.zeros(24, dtype=np.int64)
    w_small[0] = 100
    proposals._debit(w_small, 9, 128, 10)
    assert w_small[2] == proposals.WORK_LIMIT and w_small[3] == 9
    assert w_small[0] == 100 and w_small[1] == 0
    proposals._debit(w_small, 1, 1)
    assert w_small[0] == 100 and w_small[3] == 9
    with pytest.raises(RuntimeError, match="window work limit"):
        proposals._check_work(w_small)

    # Direct call exercises _debit_core's cached dispatcher (not only inlined via _debit) and confirms zero undeclared overloads.
    proposals._debit_core(w0, 4, 1, 1, 1, 1, 1, 1)
    assert set(proposals._debit_core.overloads) == set(proposals._debit_core.kernel_declaration.overloads)


# ---------------------------------------------------------------------------
# (b) B-099: Inline cache=True & zero-miss / zero-rewrite warm-up 2nd pass
# ---------------------------------------------------------------------------


def test_inline_refinement_and_exchange_kernels_declare_cache_true():
    from haplotype_reconstruction.science.assembly import exchange, pairs
    from haplotype_reconstruction.science.assembly.refinement import gains, objective

    for dispatcher in (
        exchange._site_terms,
        objective.pair_code7,
        pairs.transition,
        gains.dense_blocks,
        gains.dense_blocks_lex,
        gains.max_close,
        gains.lex_close,
    ):
        assert dispatcher.kernel_declaration.cache is True, f"{dispatcher} should declare cache=True"


def test_warmup_second_pass_has_zero_missing_and_zero_cache_tar_rewrite(tmp_path):
    """Cold warm-up publishes cache.tar once; 2nd pass (same cache dir) and 3rd pass (fresh cache dir seeded
    from cache.tar) both report 0 missing kernels and perform 0 cache.tar rewrite — even when cache=False
    non-empty-overload helpers and empty-overload inline helpers are registered."""
    code = """
        import json, os, time
        from pathlib import Path
        from numba import types
        from haplotype_reconstruction.engine import kernels as engine_kernels
        from haplotype_reconstruction.engine import runtime
        from haplotype_reconstruction.store.identity import code_dependency_identity

        root = Path.cwd()
        cache_dir = root / "cache1"
        cache_dir2 = root / "cache2"
        store_dir = root / "store"
        key = "w2d_b099_test"

        # core.numerics + core.ties includes regular cache=True kernels AND inline="always", cache=True helpers
        # (log_add, _fsum_row, max_range). Start runtime cleanly before warm_up (matching production CLI).
        roots = (
            "haplotype_reconstruction.core.numerics",
            "haplotype_reconstruction.core.ties",
        )
        settings = runtime.start(1, preload=roots, cache_directory=str(cache_dir))
        roots = settings.code_roots

        from haplotype_reconstruction.core.kernels import enable_caches, kernel

        # Register a cache=False kernel with non-empty overloads (exempt from check_closure)
        # to prove plan_warm_up skips it from disk-cache miss detection.
        @kernel(overloads=((types.int64,),), cache=False, inline="always")
        def _uncached_helper(x):
            return x + 1

        # Also test an empty-overload cache=True helper in plan_warm_up via explicit key_closure.
        @kernel(overloads=(), cache=True, inline="always")
        def _empty_overload_helper(x):
            return x + 2

        closure = set(settings.closure_modules) | {__name__}
        uncached_key = (__name__, "_uncached_helper")
        empty_key = (__name__, "_empty_overload_helper")

        # Verify plan_warm_up excludes both cache=False (non-empty) and cache=True (empty) declarations.
        plan0 = engine_kernels.plan_warm_up(
            roots, {}, cache=cache_dir, store=store_dir, key=key, key_closure=closure
        )
        uncached_skipped = uncached_key not in plan0.required and uncached_key not in plan0.missing
        empty_skipped = empty_key not in plan0.required and empty_key not in plan0.missing

        # Remove synthetic __main__ cache=True declaration before worker-backed warm_up so workers match preload.
        from haplotype_reconstruction.core import kernels as core_kernels
        core_kernels._DECLARATIONS.pop(empty_key, None)

        # Pass 1: cold compile + publish.
        s1 = engine_kernels.warm_up(roots, {}, cores=1, cache=cache_dir, store=store_dir, key=key)
        engine_kernels.publish(s1)
        snapshot = store_dir / key / engine_kernels._SNAPSHOT
        st_published = snapshot.stat()

        # Pass 2: warm pass on SAME cache_dir -> 0 missing, 0 compiled, 0 cache.tar rewrite.
        # Note: _seed() touches mtime via os.utime(snapshot) for LRU pruning, so check both
        # unchanged inode across passes and unchanged (inode, mtime_ns) across publish().
        time.sleep(0.02)
        s2 = engine_kernels.warm_up(roots, {}, cores=1, cache=cache_dir, store=store_dir, key=key)
        st2_before = snapshot.stat()
        time.sleep(0.02)
        engine_kernels.publish(s2)
        st2 = snapshot.stat()

        # Pass 3: warm pass on FRESH empty cache_dir2 seeded from cache.tar -> 0 missing, 0 rewrite.
        time.sleep(0.02)
        os.environ["NUMBA_CACHE_DIR"] = str(cache_dir2)
        enable_caches(cache_dir2)
        s3 = engine_kernels.warm_up(roots, {}, cores=1, cache=cache_dir2, store=store_dir, key=key)
        st3_before = snapshot.stat()
        time.sleep(0.02)
        engine_kernels.publish(s3)
        st3 = snapshot.stat()

        # Also verify the newly cache=True inline="always" refinement/exchange kernels write .nbi/.nbc cleanly.
        from haplotype_reconstruction.science.assembly import exchange, pairs
        from haplotype_reconstruction.science.assembly.refinement import objective
        inline_cache = root / "inline_cache"
        enable_caches(inline_cache)
        for disp in (
            exchange._site_terms,
            objective.pair_code7,
            pairs.transition,
        ):
            for sig in disp.kernel_declaration.overloads:
                disp.compile(sig)
        present_inline = engine_kernels._cached_overloads(inline_cache)

        out = {
            "pass1_stale": s1.stale,
            "uncached_skipped": uncached_skipped,
            "empty_skipped": empty_skipped,
            "pass2_missing": len(s2.missing),
            "pass2_requested": s2.requested,
            "pass2_compiled": s2.compiled,
            "pass2_stale": s2.stale,
            "pass2_tar_unchanged": (
                st2.st_ino == st_published.st_ino
                and st2.st_ino == st2_before.st_ino
                and st2.st_mtime_ns == st2_before.st_mtime_ns
            ),
            "pass3_missing": len(s3.missing),
            "pass3_requested": s3.requested,
            "pass3_compiled": s3.compiled,
            "pass3_stale": s3.stale,
            "pass3_seeded_positive": s3.seeded > 0,
            "pass3_tar_unchanged": (
                st3.st_ino == st_published.st_ino
                and st3.st_ino == st3_before.st_ino
                and st3.st_mtime_ns == st3_before.st_mtime_ns
            ),
            "site_terms_cached": (exchange.__name__, "_site_terms") in present_inline,
            "pair_code7_cached": (objective.__name__, "pair_code7") in present_inline,
            "transition_cached": (pairs.__name__, "transition") in present_inline,
        }
        print("RESULT " + json.dumps(out))
    """
    out = result_of(fresh_python(code, tmp_path, timeout=90))
    assert out == {
        "pass1_stale": False,
        "uncached_skipped": True,
        "empty_skipped": True,
        "pass2_missing": 0,
        "pass2_requested": 0,
        "pass2_compiled": 0,
        "pass2_stale": False,
        "pass2_tar_unchanged": True,
        "pass3_missing": 0,
        "pass3_requested": 0,
        "pass3_compiled": 0,
        "pass3_stale": False,
        "pass3_seeded_positive": True,
        "pass3_tar_unchanged": True,
        "site_terms_cached": True,
        "pair_code7_cached": True,
        "transition_cached": True,
    }


# ---------------------------------------------------------------------------
# (c) B-119a: Sticky enable_caches(directory) for lazily imported @kernel modules
# ---------------------------------------------------------------------------


def test_sticky_enable_caches_applies_to_lazy_imports_and_supports_switch_and_clear(tmp_path):
    """enable_caches(dir_a) sticks for later lazily imported @kernel(cache=True) modules,
    enable_caches(dir_b) switches both existing and new modules, and enable_caches(None) clears sticky mode."""
    code = """
        import importlib, json, sys
        from pathlib import Path
        from numba.core.caching import NullCache
        from haplotype_reconstruction.core import kernels as ck

        root = Path.cwd()
        mod_dir = root / "lazy_mods"
        mod_dir.mkdir()
        sys.path.insert(0, str(mod_dir))

        (mod_dir / "mod_early.py").write_text(
            "from numba import types\\n"
            "from haplotype_reconstruction.core.kernels import kernel\\n"
            "@kernel(overloads=((types.int64,),), cache=True)\\n"
            "def f_early(x):\\n"
            "    return x + 10\\n"
        )
        (mod_dir / "mod_lazy_a.py").write_text(
            "from numba import types\\n"
            "from haplotype_reconstruction.core.kernels import kernel\\n"
            "@kernel(overloads=((types.int64,),), cache=True)\\n"
            "def f_lazy_a(x):\\n"
            "    return x + 20\\n"
            "@kernel(overloads=((types.int64,),), cache=False)\\n"
            "def f_nocache_a(x):\\n"
            "    return x + 21\\n"
        )
        (mod_dir / "mod_lazy_b.py").write_text(
            "from numba import types\\n"
            "from haplotype_reconstruction.core.kernels import kernel\\n"
            "@kernel(overloads=((types.int64,),), cache=True)\\n"
            "def f_lazy_b(x):\\n"
            "    return x + 30\\n"
        )
        (mod_dir / "mod_after_clear.py").write_text(
            "from numba import types\\n"
            "from haplotype_reconstruction.core.kernels import kernel\\n"
            "@kernel(overloads=((types.int64,),), cache=True)\\n"
            "def f_after_clear(x):\\n"
            "    return x + 40\\n"
        )

        dir_a = root / "cache_a"
        dir_b = root / "cache_b"

        # 1. Before enable_caches: importing mod_early leaves cache disabled and creates no directory.
        mod_early = importlib.import_module("mod_early")
        early_before = isinstance(mod_early.f_early._cache, NullCache) and not dir_a.exists()

        # 2. Enable sticky cache on dir_a.
        failures_a = ck.enable_caches(dir_a)
        early_after_a = not isinstance(mod_early.f_early._cache, NullCache)

        # 3. Lazily import mod_lazy_a AFTER enable_caches(dir_a) without calling enable_caches() again.
        mod_lazy_a = importlib.import_module("mod_lazy_a")
        lazy_a_enabled = not isinstance(mod_lazy_a.f_lazy_a._cache, NullCache)
        nocache_a_still_null = isinstance(mod_lazy_a.f_nocache_a._cache, NullCache)
        assert mod_lazy_a.f_lazy_a(5) == 25
        nbi_in_a = [p.name for p in dir_a.rglob("*.nbi")]

        # 4. Switch sticky cache to dir_b.
        failures_b = ck.enable_caches(dir_b)
        mod_lazy_b = importlib.import_module("mod_lazy_b")
        assert mod_lazy_b.f_lazy_b(5) == 35
        assert mod_early.f_early(5) == 15
        nbi_in_b = [p.name for p in dir_b.rglob("*.nbi")]

        # 5. Clear sticky caching via enable_caches(None).
        failures_clear = ck.enable_caches(None)
        mod_after_clear = importlib.import_module("mod_after_clear")
        after_clear_null = isinstance(mod_after_clear.f_after_clear._cache, NullCache)

        out = {
            "early_before": early_before,
            "failures_a": list(failures_a),
            "early_after_a": early_after_a,
            "lazy_a_enabled": lazy_a_enabled,
            "nocache_a_still_null": nocache_a_still_null,
            "lazy_a_wrote_nbi_to_dir_a": any("f_lazy_a" in n for n in nbi_in_a),
            "failures_b": list(failures_b),
            "lazy_b_wrote_nbi_to_dir_b": any("f_lazy_b" in n for n in nbi_in_b),
            "early_switched_to_dir_b": any("f_early" in n for n in nbi_in_b),
            "failures_clear": list(failures_clear),
            "sticky_cleared": (not ck._CACHES_ENABLED and ck._ENABLED_CACHE_DIR is None),
            "after_clear_null": after_clear_null,
        }
        print("RESULT " + json.dumps(out))
    """
    out = result_of(fresh_python(code, tmp_path, timeout=60))
    assert out == {
        "early_before": True,
        "failures_a": [],
        "early_after_a": True,
        "lazy_a_enabled": True,
        "nocache_a_still_null": True,
        "lazy_a_wrote_nbi_to_dir_a": True,
        "failures_b": [],
        "lazy_b_wrote_nbi_to_dir_b": True,
        "early_switched_to_dir_b": True,
        "failures_clear": [],
        "sticky_cleared": True,
        "after_clear_null": True,
    }


# ---------------------------------------------------------------------------
# (d) B-098 / B-082 / B-066: stages/catalog.py kernel_roots & kernels coverage
# ---------------------------------------------------------------------------


def test_catalog_covers_shared_and_evidence_kernels_and_excludes_removed_roots():
    # Painting excludes removed science.painting.held_out.
    assert "science.painting.held_out" not in STAGES["painting"].kernel_roots
    painting_kmods = set(stage_kernel_modules(SimpleNamespace(key=TaskKey("painting", "contig", "c1"))))
    assert "haplotype_reconstruction.science.painting.held_out" not in painting_kmods
    assert "haplotype_reconstruction.science.shared.reads" in painting_kmods
    assert "haplotype_reconstruction.science.shared.cohort" in painting_kmods
    assert "haplotype_reconstruction.science.shared.observation" in painting_kmods
    # v4.45.0 (I06): science.evidence.likelihoods no longer imports read_model.emission, so painting's import closure
    # (hence its warm-up kernel set) holds likelihoods but not the read-model emission kernels it never calls.
    assert "haplotype_reconstruction.science.evidence.likelihoods" in painting_kmods
    assert "haplotype_reconstruction.science.evidence.read_model.emission" not in painting_kmods

    # Pedigree narrows away from wildcard science.pedigree to exact live modules.
    ped_roots = STAGES["pedigree"].kernel_roots
    assert "science.pedigree" not in ped_roots
    for live_root in (
        "science.pedigree.budget",
        "science.pedigree.junctions",
        "science.pedigree.prepare",
    ):
        assert live_root in ped_roots

    ped_kmods = set(stage_kernel_modules(SimpleNamespace(key=TaskKey("pedigree", "run"))))
    assert "haplotype_reconstruction.science.pedigree.budget.graph_release" in ped_kmods
    assert "haplotype_reconstruction.science.pedigree.prepare" in ped_kmods
    assert "haplotype_reconstruction.science.shared.reads" in ped_kmods
    assert "haplotype_reconstruction.science.shared.cohort" in ped_kmods
    for legacy in ("read_m2", "read_forward", "forward", "certificates", "family_fit", "relatives", "map_scale"):
        assert f"haplotype_reconstruction.science.pedigree.{legacy}" not in ped_kmods

    # Every live science.* @kernel module in the package is covered by at least one stage in STAGES.
    pkg_root = pathlib.Path("haplotype_reconstruction")
    science_kernel_mods = {
        "haplotype_reconstruction." + p.relative_to(pkg_root).with_suffix("").as_posix().replace("/", ".")
        for p in (pkg_root / "science").rglob("*.py")
        if "@kernel(" in p.read_text(errors="ignore")
    }
    covered: set[str] = set()
    for name in STAGES:
        covered |= set(stage_kernel_modules(SimpleNamespace(key=TaskKey(name, "contig", "c1"))))
    uncovered = sorted(science_kernel_mods - covered)
    assert uncovered == [], f"Uncovered science.* @kernel modules in catalog: {uncovered}"


# ---------------------------------------------------------------------------
# (e) Zero undeclared JIT dispatches in refinement proposals & objective
# ---------------------------------------------------------------------------


def test_refinement_proposals_and_objective_compile_zero_undeclared_overloads():
    """Exercising proposals (writable & read-only emissions, empty & active work account, stage1/stage2 &
    solve_template & solve_focal) and objective/gains compiles zero undeclared overloads."""
    from haplotype_reconstruction.science.assembly import pairs
    from haplotype_reconstruction.science.assembly.refinement import objective, proposals

    rng = np.random.default_rng(44301)
    samples, rows, bins, founders, units = 4, 3, 2, 3, 3
    states = founders * (founders + 1) // 2
    cols = np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2]], dtype=np.int64)
    sizes = np.full(units, rows, dtype=np.int64)
    focals = np.arange(founders, dtype=np.int64)
    start = np.zeros((samples, states), dtype=np.float64)
    end = np.zeros((samples, states), dtype=np.float64)
    penalty = 2.0

    for readonly in (False, True):
        emissions = List()
        for _ in range(units):
            arr = rng.normal(scale=0.5, size=(samples, rows * (rows + 1) // 2, bins)).astype(np.float64)
            if readonly:
                arr.flags.writeable = False
            emissions.append(arr)

        for work in (np.empty(0, dtype=np.int64), np.array([10**12] + [0] * 23, dtype=np.int64)):
            res = proposals.solve_template(emissions, cols, sizes, focals, penalty, start, end, 1024, False, work.copy())
            code, val, paths, f1 = proposals.solve_template_stage1(
                emissions, cols, sizes, focals, penalty, start, end, 1024, work.copy()
            )
            res2 = proposals.solve_template_stage2(
                emissions, cols, sizes, focals, penalty, start, end, 1024, False, work.copy(), code, val, paths, f1
            )
            assert np.array_equal(res[0], res2[0])
            assert np.array_equal(res[1], res2[1])

    # Exercise inline+cacheable objective helpers directly as well.
    assert int(objective.pair_code7(0, 1)) == 1
    row = np.zeros(states, dtype=np.float64)
    scratch = np.empty(founders, dtype=np.float64)
    pairs.transition(row, 1.5, scratch)

    # Every compiled overload across proposals and objective must be declared.
    for mod in (proposals, objective):
        for decl in core_kernels.declarations():
            if decl.module != mod.__name__ or not decl.overloads:
                continue
            compiled = set(decl.dispatcher.overloads)
            undeclared = compiled - set(decl.overloads)
            assert not undeclared, f"{decl.module}.{decl.function} compiled undeclared overloads: {undeclared}"


def test_w2b_review_seed_rejects_absolute_tar_members_and_warmup_excludes_inline_helpers(tmp_path):
    """_seed must reject absolute/dot tar paths, and plan_warm_up must exclude cache=True, overloads=() helpers."""
    import io
    import tarfile

    from haplotype_reconstruction.engine import kernels as engine_kernels
    from haplotype_reconstruction.science.assembly.refinement import proposals

    # 1. _seed ignores absolute tar paths like '/evil.nbi' and './evil.nbi'.
    snapshot = tmp_path / "cache.tar"
    with tarfile.open(snapshot, "w") as tar:
        for bad_name in ("/evil.nbi", "./evil.nbi", "../escape/evil.nbi"):
            info = tarfile.TarInfo(name=bad_name)
            data = b"malicious"
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    assert engine_kernels._seed(cache_dir, snapshot) == 0
    assert list(cache_dir.iterdir()) == []

    # 2. plan_warm_up excludes cache=True, overloads=() inline helpers even if supplied in requests.
    from haplotype_reconstruction.store.identity import CodeIdentity

    decl = proposals._debit.kernel_declaration
    assert decl.cache and decl.overloads == ()
    key = (decl.module, decl.function)
    closure = CodeIdentity("w2b-review-closure", tuple(sorted({d.module for d in core_kernels.declarations() if d.cache})))
    state = engine_kernels.plan_warm_up(
        (),
        {key: [(types.Array(types.int64, 1, "C", readonly=False), types.int64, types.int64, types.int64)]},
        cache=tmp_path / "warm_cache",
        store=tmp_path / "warm_store",
        key="w2b-review-inline-key",
        key_closure=closure,
    )
    assert key not in state.union
    assert key not in state.missing
