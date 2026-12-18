"""`haplotypes copy` on finished runs: the original is only read, one contig's copy continues to the same founders,
and a refused or interrupted copy leaves nothing behind. (Continuing a whole copy to the end: test_equivalence.)"""

import json
import os
import subprocess
import sys

import pytest
from support import kernel_cache, runs
from support.compare import differences

from haplotype_reconstruction.interface import copy_run
from haplotype_reconstruction.interface.api import open_results
from haplotype_reconstruction.interface.status import format_status, run_status
from haplotype_reconstruction.stages import copying
from haplotype_reconstruction.store import copying as store_copying
from haplotype_reconstruction.store.store import CheckpointStore


def _run_cli(arguments, *, cwd, check=False):
    """One real `haplotypes` command in its own process, with the suite's numerical settings."""
    env = {key: value for key, value in os.environ.items() if key not in runs._THREAD_VARIABLES}
    env.update(PYTHONPATH=str(runs.ROOT), PYTHONDONTWRITEBYTECODE="1")
    env.setdefault("NUMBA_CACHE_DIR", str(kernel_cache.cache_dir_for_host()))
    command = [sys.executable, "-P", "-m", "haplotype_reconstruction", *map(str, arguments)]
    done = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=900)
    assert not check or done.returncode == 0, done.stderr[-3000:]
    return done


def _snapshot_tree(root):
    """{relative path: (size, modification time)} of every file under ``root``."""
    return {
        path.relative_to(root).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*")) if path.is_file()
    }


@pytest.mark.parametrize("design", ["core", "lowdepth", "longread", "structure", "equiv", "equiv_scatter", "equiv_copy"])
def test_every_stored_record_belongs_to_a_stage(run_path, design):
    store = CheckpointStore(run_path(design) / "run/checkpoints")
    for file in (store.run, *map(store.contig, store.contig_names())):
        assert file.keys()
        for key in file.keys():
            copying.record_stage(key)


@pytest.mark.cli_command("copy")
def test_one_contig_continues_from_its_copy_to_the_same_founders(run_path, tmp_path):
    source = run_path("equiv") / "run"
    before = _snapshot_tree(source)
    copy = tmp_path / "chr2"
    done = _run_cli(
        ["copy", source, copy, "--through", "discovery", "--contigs", "chr2", "--cores", 2], cwd=tmp_path, check=True
    )
    assert "Copied chr2 up to discovery" in done.stdout
    assert f"haplotypes reconstruct {copy / 'config.toml'} --contig chr2" in done.stdout
    assert "--reuse-records" not in done.stdout  # the same code made the run
    assert _snapshot_tree(source) == before

    store = CheckpointStore(copy / "checkpoints")
    assert not store.contig("chr1").keys("discovery") and store.contig("chr1").has("evidence")
    assert store.contig("chr2").has("complete/discovery") and not store.contig("chr2").keys("selection")
    report = run_status(copy)
    assert not report["errors"] and report["copied_from"]["source"] == str(source)
    assert f"copied from {source} up to discovery (chr2)" in format_status(report)

    _run_cli(["reconstruct", copy / "config.toml", "--contig", "chr2", "--cores", 2], cwd=tmp_path, check=True)
    left, right = (open_results(path).stage_panels("chr2", "assembly_l1") for path in (source, copy))
    assert left
    assert not differences(left, right, "assembly_l1[chr2]")
    left, right = (open_results(path).stage_panels("chr2", "founder_refinement") for path in (source, copy))
    assert left
    assert not differences(left, right, "founder_refinement[chr2]")
    assert _snapshot_tree(source) == before


@pytest.mark.cli_command("copy")
def test_a_refused_copy_writes_nothing(run_path, tmp_path):
    source = run_path("equiv") / "run"
    before = _snapshot_tree(source)
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "file").write_text("mine")
    for destination, options, message in (
        (taken, (), "new or empty directory"),
        (source / "inside", (), "cannot be inside its source run"),
        (tmp_path / "new", ("--contigs", "chr9"), "must be unique names from: chr1, chr2, chr3"),
    ):
        done = _run_cli(["copy", source, destination, *options], cwd=tmp_path)
        assert done.returncode == 2 and message in done.stderr, done.stderr
    done = _run_cli(["copy", tmp_path / "absent", tmp_path / "new"], cwd=tmp_path)
    assert done.returncode == 2 and "no such run directory" in done.stderr
    assert [path.name for path in tmp_path.iterdir()] == ["taken"] and (taken / "file").read_text() == "mine"
    assert _snapshot_tree(source) == before


def test_an_interrupted_copy_leaves_no_run_folder(run_path, tmp_path, monkeypatch):
    source = run_path("equiv") / "run"
    monkeypatch.setattr("haplotype_reconstruction.engine.runtime.configure_worker", lambda *_a, **_kw: None)
    real = store_copying.copy_records

    def fail_on_chr3(file, records, path):
        if file.name == "chr3":
            raise OSError("disk problem")
        real(file, records, path)

    monkeypatch.setattr(store_copying, "copy_records", fail_on_chr3)
    with pytest.raises(OSError, match="disk problem"):
        copy_run.copy_run(source, tmp_path / "new", through="evidence", cores=1)
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(store_copying, "copy_records", real)
    (tmp_path / "new").mkdir()  # an empty directory is accepted
    receipt = copy_run.copy_run(source, tmp_path / "new", through="evidence", cores=1)
    assert receipt == json.loads((tmp_path / "new/copied_from.json").read_text()) == copy_run.receipt(tmp_path / "new")
    assert receipt["all_contigs"] and receipt["same_code"] and receipt["unfinished"] == {}
    assert [path.name for path in tmp_path.iterdir()] == ["new"]
