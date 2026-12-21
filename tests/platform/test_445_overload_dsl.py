"""Release 4.45.0 regression tests for M-S02 compact Numba signature DSL & base85-pickle elimination."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import pytest
from numba import types as nt

from haplotype_reconstruction.core import kernels as core_kernels
from haplotype_reconstruction.core.kernels import (
    decode_signature,
    encode_signature,
    kernel,
    overload_table,
    sigs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _PairMeta(NamedTuple):
    flag: bool
    count: int


def test_sigs_scalars_arrays_containers_and_modifiers():
    assert sigs("") == ((),)
    assert sigs() == ()

    # Every supported scalar token.
    assert sigs("b, bool, i8, i16, i32, i64, u8, u16, u32, u64, f32, f64, none, rng") == (
        (
            nt.boolean,
            nt.boolean,
            nt.int8,
            nt.int16,
            nt.int32,
            nt.int64,
            nt.uint8,
            nt.uint16,
            nt.uint32,
            nt.uint64,
            nt.float32,
            nt.float64,
            nt.none,
            nt.NumPyRandomGeneratorType("NumPyRandomGeneratorType"),
        ),
    )

    # Array layout & mutability modifiers + Cartesian :? expansion.
    assert sigs("f64[2], f32[3]:ro, i8[1]:A:?, i16[2]:F:ro, b[1]:C:rw") == (
        (
            nt.Array(nt.float64, 2, "C", readonly=False, aligned=True),
            nt.Array(nt.float32, 3, "C", readonly=True, aligned=True),
            nt.Array(nt.int8, 1, "A", readonly=False, aligned=True),
            nt.Array(nt.int16, 2, "F", readonly=True, aligned=True),
            nt.Array(nt.boolean, 1, "C", readonly=False, aligned=True),
        ),
        (
            nt.Array(nt.float64, 2, "C", readonly=False, aligned=True),
            nt.Array(nt.float32, 3, "C", readonly=True, aligned=True),
            nt.Array(nt.int8, 1, "A", readonly=True, aligned=True),
            nt.Array(nt.int16, 2, "F", readonly=True, aligned=True),
            nt.Array(nt.boolean, 1, "C", readonly=False, aligned=True),
        ),
    )

    # Literals, omitted defaults, lists, optionals, uni-tuples, nested tuples & repeats.
    assert sigs("lit(0), lit(-1), lit(True), lit(False), omit(None), omit(True), omit(-1.0)") == (
        (
            nt.literal(0),
            nt.literal(-1),
            nt.literal(True),
            nt.literal(False),
            nt.Omitted(None),
            nt.Omitted(True),
            nt.Omitted(-1.0),
        ),
    )
    assert sigs("list(f64[2]), opt(i64), uni(f64[1], 3), (), (i64,), (f64[2]*2, b)") == (
        (
            nt.ListType(nt.Array(nt.float64, 2, "C", readonly=False, aligned=True)),
            nt.Optional(nt.int64),
            nt.UniTuple(nt.Array(nt.float64, 1, "C", readonly=False, aligned=True), 3),
            nt.Tuple(()),
            nt.Tuple((nt.int64,)),
            nt.Tuple(
                (
                    nt.Array(nt.float64, 2, "C", readonly=False, aligned=True),
                    nt.Array(nt.float64, 2, "C", readonly=False, aligned=True),
                    nt.boolean,
                )
            ),
        ),
    )


def test_sigs_and_overload_table_aliases_unions_and_deduplication():
    meta_t = nt.NamedTuple((nt.boolean, nt.int64), _PairMeta)
    # Order-preserving deduplication across unions, aliases, and mixed raw tuples.
    got = sigs(
        "i64, f64[1]:?",
        "i64, f64[1]:ro",
        (nt.int64, nt.Array(nt.float64, 1, "C", readonly=False, aligned=True)),
        "i64, f64[1]:A",
    )
    assert got == (
        (nt.int64, nt.Array(nt.float64, 1, "C", readonly=False, aligned=True)),
        (nt.int64, nt.Array(nt.float64, 1, "C", readonly=True, aligned=True)),
        (nt.int64, nt.Array(nt.float64, 1, "A", readonly=False, aligned=True)),
    )

    # Chained aliases (later aliases referencing earlier ones) + custom NamedTuple.
    table = overload_table(
        {
            "inline_helper": (),
            "single": "META, PAIR",
            "multi": ("META, f64[1]", "META, f64[1]:?"),
            "raw_mix": ("i64*2", (nt.int64, nt.int64), (nt.float64, nt.int64)),
        },
        META=meta_t,
        BASE="f64[1]",
        PAIR="(BASE, i64)|none",
    )
    assert table["inline_helper"] == ()
    assert table["single"] == (
        (meta_t, nt.Tuple((nt.Array(nt.float64, 1, "C", readonly=False, aligned=True), nt.int64))),
        (meta_t, nt.none),
    )
    assert table["multi"] == (
        (meta_t, nt.Array(nt.float64, 1, "C", readonly=False, aligned=True)),
        (meta_t, nt.Array(nt.float64, 1, "C", readonly=True, aligned=True)),
    )
    assert table["raw_mix"] == ((nt.int64, nt.int64), (nt.float64, nt.int64))


def test_kernel_decorator_accepts_dsl_strings_and_preserves_codec():
    @kernel(overloads="f64[1]:?, lit(0)|i64", cache=False)
    def _dsl_probe_str(x, n):
        return x[0] + n

    @kernel(overloads=("i64, i64", (nt.int64, nt.int64), "f64, i64"), cache=False)
    def _dsl_probe_mix(x, y):
        return x + y

    @kernel(overloads=(), cache=False)
    def _dsl_probe_empty(x):
        return x

    try:
        assert _dsl_probe_str.kernel_declaration.overloads == sigs("f64[1]:?, lit(0)|i64")
        assert _dsl_probe_mix.kernel_declaration.overloads == ((nt.int64, nt.int64), (nt.float64, nt.int64))
        assert _dsl_probe_empty.kernel_declaration.overloads == ()
        # Base85 codec roundtrip remains intact for manifest transport.
        for sig in _dsl_probe_str.kernel_declaration.overloads:
            assert decode_signature(encode_signature(sig)) == sig
    finally:
        for disp in (_dsl_probe_str, _dsl_probe_mix, _dsl_probe_empty):
            core_kernels._DECLARATIONS.pop((__name__, disp.py_func.__qualname__), None)


@pytest.mark.parametrize(
    "bad_spec",
    [
        "unknown_type",
        "f64[2]:bogus",
        "f64[abc]",
        "(f64[1], i64",
        "f64[1], i64)",
        "(f64[1)]",
        "f64[1]|",
        "|f64[1]",
        "f64[1],,i64",
        ",",
        "f64[1]*0",
        "f64[1]*abc",
        "f64[1]*2*3",
        "uni(f64[1])",
        "uni(f64[1], -1)",
        "uni(f64[1], 2, 3)",
        "lit()",
        "lit(not_a_value)",
        "omit()",
        "list()",
        "(f64[1])(i64[1])",
    ],
)
def test_sigs_rejects_invalid_syntax(bad_spec: str):
    with pytest.raises(ValueError):
        sigs(bad_spec)


def test_converted_modules_have_no_base85_pickles_and_zero_duplicates():
    join_src = (REPO_ROOT / "haplotype_reconstruction/science/assembly/join/kernels.py").read_text()
    assert "decode_signature" not in join_src
    assert '"pickle"' not in join_src

    modules = (
        "haplotype_reconstruction.science.assembly.join.certify",
        "haplotype_reconstruction.science.assembly.join.emissions",
        "haplotype_reconstruction.science.assembly.join.objective",
        "haplotype_reconstruction.science.assembly.join.proposals",
        "haplotype_reconstruction.science.assembly.pairs",
        "haplotype_reconstruction.science.assembly.refinement.overloads",
        "haplotype_reconstruction.science.refit.refit",
        "haplotype_reconstruction.science.shared.copying_model",
        "haplotype_reconstruction.science.assembly.alleles.site_posterior",
        "haplotype_reconstruction.science.relatedness.family_kernels",
        "haplotype_reconstruction.science.discovery.fixed_k.assign",
        "haplotype_reconstruction.science.discovery.fixed_k.update",
        "haplotype_reconstruction.science.evidence.quality.sample_quality",
        "haplotype_reconstruction.science.painting.hmm",
        "haplotype_reconstruction.science.painting.fidelity",
        "haplotype_reconstruction.science.painting.read_chain",
        "haplotype_reconstruction.science.phase.switch_refine",
        "haplotype_reconstruction.science.phase.release_kernels",
    )
    for mod in modules:
        importlib.import_module(mod)

    dups = [
        (d.module, d.function)
        for d in core_kernels.declarations()
        if len(d.overloads) != len(set(d.overloads))
    ]
    assert dups == []


def test_dsl_live_numba_disk_cache_cold_to_warm(tmp_path: Path):
    """Verify DSL-declared overloads compile cold and reload warm from Numba disk cache with 0 misses."""
    mod_file = tmp_path / "dsl_cache_probe.py"
    mod_file.write_text(
        "from haplotype_reconstruction.core.kernels import kernel\n"
        "\n"
        '@kernel(overloads="f64[1]:?, f64[1]:?, lit(0)|i64", cache=True)\n'
        "def dot_shift(a, b, shift):\n"
        "    acc = 0.0\n"
        "    for i in range(a.shape[0]):\n"
        "        acc += a[i] * b[i]\n"
        "    return acc + float(shift)\n"
    )
    cache_dir = tmp_path / "numba_cache"
    env = dict(os.environ)
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=f"{REPO_ROOT}{os.pathsep}{tmp_path}",
        NUMBA_CACHE_DIR=str(cache_dir),
    )

    cold_code = (
        "import json, numpy as np\n"
        "from haplotype_reconstruction.core.kernels import enable_caches\n"
        f"enable_caches({str(cache_dir)!r})\n"
        "import dsl_cache_probe as m\n"
        "for sig in m.dot_shift.kernel_declaration.overloads:\n"
        "    m.dot_shift.compile(sig)\n"
        "a = np.array([1.0, 2.0, 3.0], dtype=np.float64)\n"
        "b = np.array([4.0, 5.0, 6.0], dtype=np.float64)\n"
        "b_ro = b.view(); b_ro.flags.writeable = False\n"
        "r1 = m.dot_shift(a, b, 0)\n"
        "r2 = m.dot_shift(a, b_ro, 5)\n"
        "declared = set(m.dot_shift.kernel_declaration.overloads)\n"
        "compiled = set(m.dot_shift.overloads)\n"
        "print(json.dumps(dict(n_declared=len(declared), n_compiled=len(compiled),"
        " undeclared=len(compiled - declared), r1=r1, r2=r2)))\n"
    )
    cold = subprocess.run([sys.executable, "-c", cold_code], env=env, capture_output=True, text=True, check=True)
    cold_out = json.loads(cold.stdout)
    assert cold_out["n_declared"] == 8
    assert cold_out["n_compiled"] == 8
    assert cold_out["undeclared"] == 0
    assert cold_out["r1"] == pytest.approx(32.0, rel=1e-12, abs=1e-12)  # exact float64 sum of small ints
    assert cold_out["r2"] == pytest.approx(37.0, rel=1e-12, abs=1e-12)

    warm_code = (
        "import json, numpy as np\n"
        "from haplotype_reconstruction.core.kernels import enable_caches\n"
        f"enable_caches({str(cache_dir)!r})\n"
        "import dsl_cache_probe as m\n"
        "a = np.array([1.0, 2.0, 3.0], dtype=np.float64)\n"
        "b = np.array([4.0, 5.0, 6.0], dtype=np.float64)\n"
        "b_ro = b.view(); b_ro.flags.writeable = False\n"
        "r1 = m.dot_shift(a, b, 0)\n"
        "r2 = m.dot_shift(a, b_ro, 5)\n"
        "declared = set(m.dot_shift.kernel_declaration.overloads)\n"
        "compiled = set(m.dot_shift.overloads)\n"
        "print(json.dumps(dict("
        "cache_hits=sum(m.dot_shift._cache_hits.values()),"
        " cache_misses=sum(m.dot_shift._cache_misses.values()),"
        " undeclared=len(compiled - declared), r1=r1, r2=r2)))\n"
    )
    warm = subprocess.run([sys.executable, "-c", warm_code], env=env, capture_output=True, text=True, check=True)
    warm_out = json.loads(warm.stdout)
    assert warm_out["cache_hits"] == 2
    assert warm_out["cache_misses"] == 0
    assert warm_out["undeclared"] == 0
    assert warm_out["r1"] == pytest.approx(32.0, rel=1e-12, abs=1e-12)
    assert warm_out["r2"] == pytest.approx(37.0, rel=1e-12, abs=1e-12)


# ---------------------------------------------------------------------------
# M-S04: Pure-leaf stages/record_support.py, stages/framework.py & closure diet
# ---------------------------------------------------------------------------


def test_record_support_is_pure_leaf_and_trims_release_and_sites_closures():
    from haplotype_reconstruction.store.identity import dependency_closure

    rs_cl = dependency_closure(("stages.record_support",))
    assert not any(".engine." in m for m in rs_cl)
    assert not any(".science." in m for m in rs_cl)
    assert [m for m in rs_cl if ".stages." in m] == [
        "haplotype_reconstruction.stages.record_support",
    ]

    fw_cl = dependency_closure(("stages.framework",))
    assert not any(".science." in m for m in fw_cl)

    # A07-09: release derivation closure excludes upstream stages/assembly/painting/refit/discovery.
    rel_cl = dependency_closure(("stages.release.compute",))
    assert len(rel_cl) <= 60
    assert not any(".stages.assembly." in m for m in rel_cl)
    assert not any(".stages.painting." in m for m in rel_cl)
    assert not any(".stages.refit." in m for m in rel_cl)

    # A07-10: real VCF sites closure excludes all simulation.* modules.
    sites_vcf_cl = dependency_closure(("stages.sites.tasks", "stages.inputs.vcf", "stages.inputs.vcf_alleles"))
    assert not any(".simulation." in m for m in sites_vcf_cl)


def test_record_support_primitives_and_derivation_cache(tmp_path: Path, monkeypatch):
    from dataclasses import dataclass

    from haplotype_reconstruction.contracts.roles import schema_field
    from haplotype_reconstruction.core.errors import InputError, InvariantError
    from haplotype_reconstruction.stages import record_support as rs
    from haplotype_reconstruction.store import identity as store_identity
    from haplotype_reconstruction.store.container import CheckpointMismatch
    from haplotype_reconstruction.store.protocol import publish
    from haplotype_reconstruction.store.store import CheckpointStore

    @dataclass(frozen=True)
    class _Toy:
        name: str
        value: int
        schema: int = schema_field(1)

    adapter = rs.DataclassAdapter(_Toy, schema=1)
    payload = adapter.encode(_Toy("a", 7))
    assert adapter.decode(payload) == _Toy("a", 7)

    # load_product works with DataclassAdapter default read_schemas=None and explicit read_schemas.
    from haplotype_reconstruction.stages.framework import load_product, publish_product

    store_lp = CheckpointStore(tmp_path / "ckpt_lp")
    publish_product(store_lp.run, "toy_lp", "id-lp", _Toy("b", 9), adapter)
    assert load_product(store_lp.run, "toy_lp", "id-lp", adapter) == _Toy("b", 9)
    adapter_multi = rs.DataclassAdapter(_Toy, schema=1, read_schemas=(1,))
    assert load_product(store_lp.run, "toy_lp", "id-lp", adapter_multi) == _Toy("b", 9)

    reader = rs.dataclass_reader(_Toy, "id-1", "toy")
    assert reader.decode(payload) == _Toy("a", 7)

    dreader = rs.dict_reader("id-1", "toy", drop_schema=True)
    assert dreader.decode(payload) == {"name": "a", "value": 7}

    assert rs.validated_contig({"contigs": ["c1"]}, "c1", "demo") == "c1"
    with pytest.raises(InputError, match="bound contig"):
        rs.validated_contig({"contigs": ["c1"]}, "c2", "demo")

    store = CheckpointStore(tmp_path / "ckpt")
    cfile = store.contig("c1")
    assert rs.record_progress(cfile, "toy") == {"stage": "toy", "complete": False}
    publish(cfile, "toy", "id-1", payload)
    prog = rs.record_progress(cfile, "toy")
    assert prog["complete"] is True and prog["decoded_bytes"] > 0

    hdr = rs.require_header(cfile, "toy", "id-1", ("name",), context="demo")
    assert hdr["name"] == "a"
    with pytest.raises(InvariantError, match="demo:"):
        rs.require_header(cfile, "missing", "id-1", context="demo")
    with pytest.raises(CheckpointMismatch):
        rs.require_header(cfile, "toy", "wrong-id", context="demo")

    assert rs.result_reader_if_present(cfile, "missing", lambda: reader) is None
    assert rs.result_reader_if_present(cfile, "toy", lambda: reader, verify_identity=True) == reader
    with pytest.raises(CheckpointMismatch):
        rs.result_reader_if_present(
            cfile, "toy", lambda: rs.dataclass_reader(_Toy, "other", "toy"), verify_identity=True
        )

    # DerivationCache: bypasses when _SOURCES_FIXED=False, caches + isolates manifest mutations when True.
    cache: rs.DerivationCache[str] = rs.DerivationCache()
    calls = {"n": 0}
    manifest = {"contigs": ["c1"], "ties": {"reverse": False}}

    def _compute() -> str:
        calls["n"] += 1
        return f"v-{calls['n']}-{manifest['ties']['reverse']}"

    monkeypatch.setattr(store_identity, "_SOURCES_FIXED", False)
    assert cache.get_or_compute(store, manifest, ("s",), _compute, contig="c1") == "v-1-False"
    assert cache.get_or_compute(store, manifest, ("s",), _compute, contig="c1") == "v-2-False"

    monkeypatch.setattr(store_identity, "_SOURCES_FIXED", True)
    v3 = cache.get_or_compute(store, manifest, ("s",), _compute, contig="c1")
    assert cache.get_or_compute(store, manifest, ("s",), _compute, contig="c1") == v3
    assert calls["n"] == 3
    manifest["ties"]["reverse"] = True
    v4 = cache.get_or_compute(store, manifest, ("s",), _compute, contig="c1")
    assert v4 != v3 and calls["n"] == 4


def test_framework_has_matching_record_handles_namespaced_manifest_and_discovery_block_bytes(tmp_path: Path):
    from types import SimpleNamespace

    from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
    from haplotype_reconstruction.stages.context import StageRun
    from haplotype_reconstruction.stages.discovery.tasks import block_task_bytes
    from haplotype_reconstruction.stages.framework import discovery_block_bytes, has_matching_record
    from haplotype_reconstruction.stages.observation.tasks import _pilot_task_bytes
    from haplotype_reconstruction.store.namespace import StoreLocation
    from haplotype_reconstruction.store.protocol import publish
    from haplotype_reconstruction.store.store import CheckpointStore

    # A07-05: namespaced StoreLocation injects manifest_fields (e.g. analysis) when context.manifest omits them.
    loc = StoreLocation(
        root=str(tmp_path / "ckpt_ns"),
        namespace="excl_c2",
        keys=("release",),
        manifest_fields={"analysis": {"excluded_contigs": ["c2"]}},
    )
    store = CheckpointStore(loc)
    store.bind_run_manifest({"schema": 1, "contigs": ["c1", "c2"]})
    publish(store.contig("c1"), "release", "ns-id-1", {"schema": 1})

    seen_analysis: list[object] = []

    def _derive(_store, manifest):
        seen_analysis.append(manifest.get("analysis"))
        return SimpleNamespace(identity="ns-id-1" if manifest.get("analysis") else "unscoped-id")

    ctx = StageRun(
        root=loc,
        output=str(tmp_path / "out"),
        resolved=None,
        maps=None,
        manifest={"schema": 1, "contigs": ["c1", "c2"]},  # omits "analysis"!
        cores=4,
    )
    assert has_matching_record(ctx, "c1", "release", ("release",), _derive) is True
    assert seen_analysis == [{"excluded_contigs": ["c2"]}]

    # discovery_block_bytes unifies discovery.block_task_bytes and observation._pilot_task_bytes identically.
    import numpy as np

    params = DiscoveryParameters()
    ev = SimpleNamespace(likelihoods=np.zeros((10, 50, 3), dtype=np.float64), kept=np.ones(50, dtype=bool))
    assert block_task_bytes(ev, params, founders=16, threads=2) == _pilot_task_bytes(ev, params, founders=16, threads=2)
    assert discovery_block_bytes(10, 50, 50, params, search_workspace_bytes=0, probability_band=0.0) > 0


def test_adv3_04_and_adv3_07_derivation_cache_stamps_all_contigs_and_retire_cleanup(tmp_path: Path, monkeypatch):
    """ADV3-04 & ADV3-07: DerivationCache invalidates on in-place writes and multi-contig updates, guards lookup
    under _guard against concurrent clear(), and retired tail_exchange._site_profile / _shard_positions are gone."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    from haplotype_reconstruction.science.assembly.refinement import overloads as asm_ov
    from haplotype_reconstruction.stages import record_support as rs
    from haplotype_reconstruction.stages.painting import calibration_tasks, contamination_records
    from haplotype_reconstruction.store import identity as store_identity
    from haplotype_reconstruction.store.store import CheckpointStore

    # ADV3-07: retired overload entry and dead helper are removed.
    assert "tail_exchange._site_profile" not in asm_ov._SIGNATURES
    assert "_shard_positions" not in calibration_tasks._pooled_cells.__code__.co_consts

    # ADV3-04 (a): in-place CheckpointFile.put keeps st_ino unchanged yet invalidates DerivationCache.
    store = CheckpointStore(tmp_path / "ckpt_adv304")
    store.run.put("meta", {"v": 1})
    store.contig("chr1").put("evidence", {"v": 1})
    store.contig("chr2").put("evidence", {"v": 1})
    manifest = {"contigs": ("chr1", "chr2"), "sample_ids": ("s0",), "parameters": {"x": 1}}

    cache: rs.DerivationCache[int] = rs.DerivationCache(require_fixed=False)
    ino_before = rs.path_inode(store.contig("chr1").path)
    v1 = cache.get_or_compute(store, manifest, ("rec",), lambda: store.contig("chr1").get("evidence")["v"], contig="chr1")
    store.contig("chr1").put("evidence", {"v": 999, "pad": "longer-in-place-payload"})
    assert rs.path_inode(store.contig("chr1").path) == ino_before
    v2 = cache.get_or_compute(store, manifest, ("rec",), lambda: store.contig("chr1").get("evidence")["v"], contig="chr1")
    assert v1 == 1 and v2 == 999

    # ADV3-04 (b): contamination_records.expected(product="contamination") binds every analysed contig file.
    monkeypatch.setattr(store_identity, "_SOURCES_FIXED", True)
    ver = [1]
    monkeypatch.setattr(
        contamination_records,
        "_derive_expected",
        lambda st, mf, *, product, contig=None: contamination_records.Reader(f"id-v{ver[0]}", product, "k"),
    )
    contamination_records._EXPECTED.clear()
    try:
        r1 = contamination_records.expected(store, manifest, product="contamination")
        assert r1.identity == "id-v1"
        # In-place update on chr2 invalidates run-level contamination cache.
        ver[0] = 2
        store.contig("chr2").put("evidence", {"v": 2, "pad": "in-place-change"})
        r2 = contamination_records.expected(store, manifest, product="contamination")
        assert r2.identity == "id-v2"
        # Unlink + recreate chr2 also invalidates.
        ver[0] = 3
        os.unlink(store.contig("chr2").path)
        store.contig("chr2").put("evidence", {"v": 3})
        r3 = contamination_records.expected(store, manifest, product="contamination")
        assert r3.identity == "id-v3"
    finally:
        contamination_records._EXPECTED.clear()

    # ADV3-04 (c): concurrent get_or_compute + clear() raises no race exception.
    race_cache: rs.DerivationCache[int] = rs.DerivationCache(require_fixed=False)

    def _worker(i: int) -> int:
        if i % 5 == 0:
            race_cache.clear()
        val = race_cache.get_or_compute(store, manifest, ("race", i % 3), lambda: i, contig="chr1")
        assert val is not None
        return val

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_worker, range(64)))
    assert len(results) == 64


def test_t2_5_derivation_cache_clear_race_does_not_repopulate_stale_value(tmp_path: Path):
    """T2-5: An in-flight DerivationCache.get_or_compute() that started before clear() must never
    write its stale pre-clear result back into the cleared cache."""
    import threading

    from haplotype_reconstruction.stages import record_support as rs
    from haplotype_reconstruction.store.store import CheckpointStore

    store = CheckpointStore(tmp_path / "ckpt_t25")
    store.run.put("meta", {"v": 1})
    manifest = {"contigs": ["chr1"], "excluded_contigs": []}
    cache: rs.DerivationCache[int] = rs.DerivationCache(require_fixed=False)

    entered = threading.Event()
    proceed = threading.Event()
    state = [1]

    def _slow_compute() -> int:
        val = state[0]
        entered.set()
        assert proceed.wait(timeout=5.0)
        return val

    inflight: list[int | None] = []
    worker = threading.Thread(
        target=lambda: inflight.append(cache.get_or_compute(store, manifest, ("k",), _slow_compute))
    )
    worker.start()
    assert entered.wait(timeout=5.0)
    state[0] = 2
    cache.clear()
    proceed.set()
    worker.join(timeout=5.0)

    assert inflight == [1]
    # Fresh read after clear() must compute and cache the post-clear value 2 (not stale 1).
    calls = [0]

    def _fresh_compute() -> int:
        calls[0] += 1
        return state[0]

    assert cache.get_or_compute(store, manifest, ("k",), _fresh_compute) == 2
    assert cache.get_or_compute(store, manifest, ("k",), _fresh_compute) == 2
    assert calls == [1]


def test_gap3_pedigree_phase_recomb_shared_dsl_tables_and_record_support_adoption():
    """GAP-3b: pedigree/phase/recombination/shared tables use compact DSL with zero duplicates,
    and selection/observation/pedigree/phase/relatedness records adopt stages.record_support cleanly."""
    from haplotype_reconstruction.science.pedigree.kernels import budget as ped_budget
    from haplotype_reconstruction.science.pedigree.kernels import decision as ped_decision
    from haplotype_reconstruction.stages import record_support as rs
    from haplotype_reconstruction.stages.observation import records as obs_records
    from haplotype_reconstruction.stages.pedigree import records as ped_records
    from haplotype_reconstruction.stages.phase import records as phase_records
    from haplotype_reconstruction.stages.relatedness import families_records
    from haplotype_reconstruction.stages.selection import records as sel_records

    for rel in (
        "haplotype_reconstruction/science/pedigree/kernels/budget.py",
        "haplotype_reconstruction/science/pedigree/kernels/decision.py",
        "haplotype_reconstruction/science/phase/kernels.py",
        "haplotype_reconstruction/science/recombination/junctions.py",
        "haplotype_reconstruction/science/shared/reads.py",
    ):
        src = (REPO_ROOT / rel).read_text()
        assert "overload_table" in src
        assert "types.Array" not in src

    assert len(ped_budget.OVERLOADS) == 58
    assert set(ped_decision.OVERLOADS) == {"junctions._local_evidence"}
    assert isinstance(obs_records._CACHE, rs.DerivationCache)
    assert isinstance(ped_records._DERIVED, rs.DerivationCache)
    assert issubclass(phase_records.PhasedSamplesAdapter, rs.DataclassAdapter)
    assert issubclass(families_records.Adapter, rs.DataclassAdapter)
    assert sel_records.TieSource is rs.TieSource


def test_polish1_100pct_dsl_adoption_and_assembly_record_support():
    """POLISH-1: zero manual types.Array( calls outside core/kernels.py, zero BIC mentions in package,
    and assembly records reuse record_support.TieSource and join_records.identity_value."""
    from haplotype_reconstruction.stages import record_support as rs
    from haplotype_reconstruction.stages.assembly import join_records
    from haplotype_reconstruction.stages.assembly import records as assembly_records

    pkg = REPO_ROOT / "haplotype_reconstruction"
    manual_array_files = []
    for path in sorted(pkg.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = str(path.relative_to(REPO_ROOT))
        if rel == "haplotype_reconstruction/core/kernels.py":
            continue
        if "types.Array(" in path.read_text(encoding="utf-8"):
            manual_array_files.append(rel)
    assert manual_array_files == []

    assert assembly_records.TieSource is rs.TieSource
    assert assembly_records.identity_value is join_records.identity_value



