"""Recover committed QC, family, discovery, and assembly records after real CLI interruptions."""

import fcntl
import json
import os
import signal
import subprocess
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import pytest

from haploom import local_stage, local_store, open_results, path_store, runs
from haploom.invocations import latest
from haploom.resources import NodeBudget

BASE = Path(__file__).resolve().parents[2]
SIMULATOR = BASE / "docs/examples/simulator.toml"


def _await_writer(child, target):
    # Our exclusive lock keeps the writer at publication until signalled.
    # Check its open file/directory descriptor instead of estimating startup time.
    resolved = Path(target).resolve()
    deadline = monotonic() + 60
    while child.poll() is None:
        for fd in Path(f"/proc/{child.pid}/fd").glob("*"):
            try:
                if fd.readlink() == resolved:
                    return
            except (FileNotFoundError, ProcessLookupError):
                continue  # The child closed an unrelated file.
        if monotonic() >= deadline:
            raise TimeoutError(f"writer never reached {resolved}")
        try:
            child.wait(timeout=.05)
        except subprocess.TimeoutExpired:
            continue
    _, error = child.communicate(timeout=5)
    raise AssertionError(f"early CLI exit {child.returncode} at {resolved}: {error}")


def _assert_unlocked(paths):
    """Verify no exclusive flock remains stuck after an interrupted CLI process exits."""
    for path in paths:
        if not path.exists():
            continue
        flags = os.O_RDONLY | os.O_DIRECTORY if path.is_dir() else os.O_RDWR
        fd = os.open(path, flags)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _assert_no_orphan_memmaps(*roots):
    for root in roots:
        if not root.exists():
            continue
        assert list(root.rglob("*.dat")) == []
        assert list(root.rglob("*mmap*")) == []


def _assert_discovery_parity(root_a, root_b, contigs):
    budget = NodeBudget.application(1, "2GiB")
    for contig in contigs:
        with local_stage.panels(root_a, contig, budget=budget) as pa:
            pass
        with local_stage.panels(root_b, contig, budget=budget) as pb:
            pass
        assert np.isclose(pa.mass, pb.mass, rtol=1e-9, atol=1e-10)
        assert len(pa.blocks) == len(pb.blocks)
        for ba, bb in zip(pa.blocks, pb.blocks, strict=True):
            np.testing.assert_array_equal(ba.indices, bb.indices)
            for stage_name in ("initial", "selected"):
                va, vb = getattr(ba, stage_name), getattr(bb, stage_name)
                assert (va is None) == (vb is None)
                if va is not None:
                    np.testing.assert_array_equal(va.calls, vb.calls)
                    np.testing.assert_allclose(va.alt_probability, vb.alt_probability, rtol=1e-9, atol=1e-10)
                    np.testing.assert_allclose(va.row_orientation, vb.row_orientation, rtol=1e-9, atol=1e-10)


def _assert_assembly_parity(root_a, root_b, contigs):
    budget = NodeBudget.application(2, "2GiB")
    left = open_results(root_a, budget=budget)
    right = open_results(root_b, budget=budget)
    # Recovered and uninterrupted fits use the same observations and map.
    # Allow reduction-order drift well below the support decision scale.
    tolerance = dict(rtol=1e-9, atol=1e-10, equal_nan=False)
    for contig in contigs:
        # The component and segment indices both address the retained QC axis.
        with left.quality(contig) as (qa, _), right.quality(contig) as (qb, _):
            np.testing.assert_array_equal(qa.positions_bp[qa.kept], qb.positions_bp[qb.kept])
        with left.assembly(contig) as a, right.assembly(contig) as b:
            assert len(a.components) == len(b.components)
            for ca, cb in zip(a.components, b.components, strict=True):
                for field in ("indices", "blocks", "starts", "paths", "calls", "withheld"):
                    np.testing.assert_array_equal(getattr(ca, field), getattr(cb, field))
                np.testing.assert_allclose(ca.alt_probability, cb.alt_probability, **tolerance)
                np.testing.assert_allclose(ca.frequency, cb.frequency, **tolerance)
                assert ca.breaks == cb.breaks
                assert ca.identity_flags == cb.identity_flags
                assert ca.verified == cb.verified
                for pa, pb in zip(ca.alternatives, cb.alternatives, strict=True):
                    np.testing.assert_array_equal(pa.paths, pb.paths)
                    np.testing.assert_allclose(pa.frequency, pb.frequency, **tolerance)
                    np.testing.assert_allclose(pa.score, pb.score, **tolerance)
            assert len(a.segments) == len(b.segments)
            for sa, sb in zip(a.segments, b.segments, strict=True):
                assert sa.component == sb.component
                np.testing.assert_array_equal(sa.indices, sb.indices)
                np.testing.assert_array_equal(sa.calls, sb.calls)


def _interrupt_and_resume(root, report, signum, records, *options):
    folder = report.parent
    stage = folder.name
    args = [BASE / "bin/haploom", stage, root, "--memory-limit", "2GiB", *options, "--cores"]
    folder.mkdir(parents=True)
    with runs._exclusive(folder, 5), subprocess.Popen(
        [*args, "2"], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as child:
        try:
            _await_writer(child, folder)
            active = latest(root)
            assert active["pid"] == child.pid and active["state"] == "running" and active["command"] == stage
            before = [runs._stamp(path) for path in records]
            child.send_signal(signum)
            out, err = child.communicate(timeout=10)
            assert child.returncode == 130 and not out and "Interrupted" in err, err
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
    stopped = latest(root)
    assert stopped["attempt"] == active["attempt"] and stopped["state"] == "interrupted"
    assert stopped["usage"]["claimed_cpus"] == 0 and not report.exists()
    # Publication already committed before the interrupted report.
    # Its code must be available to explicit reuse on the first retry.
    saved = runs.status(root)
    assert stage in saved["code"]
    assert saved["assessed"] == ["chr2", "chr1"]
    if stage == "relatedness":
        assert saved["relatedness"]["state"] == "complete"
    log = root / "logs" / stopped["log"]
    final = json.loads(log.read_text().splitlines()[-1])
    assert final["kind"] == "finish" and final["state"] == "interrupted"

    resumed = subprocess.run([*args, "1", "--reuse-records", stage], capture_output=True, text=True, timeout=60)
    assert resumed.returncode == 0, resumed.stderr
    assert latest(root)["state"] == "complete" and report.stat().st_size > 0
    assert [runs._stamp(path) for path in records] == before
    return json.loads(resumed.stdout)


def test_signals_preserve_assessments_and_families_before_report_publication(tmp_path):
    root = tmp_path.resolve() / "study"
    runs.run(BASE / "docs/examples/observed.toml", output=root, cores=2, stop_after="evidence")
    home = root / "checkpoints"
    state = runs._state(home)
    target = root / "results" / runs._key(state["contigs"])
    saved = [runs._quality_folder(runs._product(home, state, c)[0]) / "assessment" for c in state["contigs"]]
    quality = _interrupt_and_resume(root, target / "quality/flagged_libraries.tsv", signal.SIGTERM, saved)
    assert list(quality["contigs"]) == state["contigs"]
    assert all(row["reused"] for row in quality["contigs"].values())

    # The joint fit consumes both resumed assessments from this same run.
    family = _interrupt_and_resume(root, target / "relatedness/members.tsv", signal.SIGINT,
                                   [*saved, home / "relatedness/families"], "--outlier-rate", ".001")
    assert family["contigs"] == state["contigs"] and family["sites"] > 0
    assert family["reused"] and family["rendered"]


@pytest.fixture(scope="module")
def _m6_baseline(tmp_path_factory):
    """Build one shared 4-contig simulation baseline + uninterrupted discovery reference."""
    work = tmp_path_factory.mktemp("m6_m7_interrupt").resolve()
    contigs = ["c1", "c2", "c3", "c4"]
    config = work / "sim4.toml"
    text = (
        SIMULATOR.read_text(encoding="utf-8")
        .replace('contigs = ["x", "y"]', f"contigs = {json.dumps(contigs)}")
        .replace("count = 1000", "count = 48")
        .replace("[20, 30, 30]", "[4, 4, 4]")
        .replace("seed = 400", "seed = 411")
    )
    config.write_text(text, encoding="utf-8")

    budget = NodeBudget.application(2, "2GiB")
    rel_root = work / "base_rel"
    runs.run(config, output=rel_root, stop_after="relatedness", budget=budget)

    disc_root = work / "base_disc"
    runs.copy_run(rel_root, disc_root, through="relatedness", budget=budget)
    runs.run(disc_root, stop_after="discovery", budget=budget)

    return dict(work=work, contigs=contigs, rel=rel_root, disc=disc_root)


@pytest.fixture(scope="module")
def _m7_baseline(_m6_baseline):
    """Extend the shared 4-contig baseline with an uninterrupted assembly reference."""
    budget = NodeBudget.application(2, "2GiB")
    asm_root = _m6_baseline["work"] / "base_asm"
    runs.copy_run(_m6_baseline["disc"], asm_root, through="discovery", budget=budget)
    runs.run(asm_root, stop_after="assembly", budget=budget)
    return {**_m6_baseline, "asm": asm_root}


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_signals_interrupt_discovery_mid_stage_and_resume_on_one_cpu(tmp_path, _m6_baseline, signum):
    """Real SIGTERM/SIGINT mid-discovery preserves committed prefix, frees locks/CPUs, resumes on 1 CPU."""
    contigs = _m6_baseline["contigs"]
    root = tmp_path.resolve() / f"disc_{signum.name.lower()}"
    runs.copy_run(_m6_baseline["rel"], root, through="relatedness", budget=NodeBudget.application(2, "2GiB"))
    home = root / "checkpoints"
    state = runs._state(home)
    lock_dirs = [local_stage._path(home, state, c) for c in contigs]
    prefix_panels = [d / "panels" for d in lock_dirs[:-1]]
    lock_last = lock_dirs[-1]
    lock_last.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(BASE / "bin/haploom"), "discovery", str(root),
        "--memory-limit", "2GiB", "--cores", "2",
    ]
    with runs._exclusive(lock_last, 5), subprocess.Popen(
        cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as child:
        try:
            # G07 non-blocking deferral lets c1..c3 commit durably while c4 waits on lock_last.
            deadline = monotonic() + 60
            while not all(local_store.progress_info(p).complete for p in prefix_panels):
                if child.poll() is not None:
                    _, err_early = child.communicate(timeout=5)
                    raise AssertionError(f"early discovery exit {child.returncode}: {err_early}")
                if monotonic() >= deadline:
                    raise TimeoutError("prefix discovery checkpoints never committed")
                sleep(0.02)
            sleep(0.1)  # Ensure main loop is waiting on deferred c4 with prefix tables flushed.
            active = latest(root)
            assert active["pid"] == child.pid and active["state"] == "running" and active["command"] == "discovery"
            before_prefix = [runs._stamp(p) for p in prefix_panels]
            child.send_signal(signum)
            out, err = child.communicate(timeout=20)
            assert child.returncode == 130 and not out and "Interrupted" in err, err
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)

    stopped = latest(root)
    assert stopped["attempt"] == active["attempt"] and stopped["state"] == "interrupted"
    assert stopped["usage"]["claimed_cpus"] == 0
    final = json.loads((root / "logs" / stopped["log"]).read_text(encoding="utf-8").splitlines()[-1])
    assert final["kind"] == "finish" and final["state"] == "interrupted"

    _assert_unlocked([home, *lock_dirs])
    _assert_no_orphan_memmaps(root)

    st = runs.status(root)
    assert all(st["discovery"][c]["state"] == "complete" for c in contigs[:-1])
    assert [runs._stamp(p) for p in prefix_panels] == before_prefix
    assert st["discovery"][contigs[-1]]["state"] == "missing"

    resumed = subprocess.run(
        [str(BASE / "bin/haploom"), "discovery", str(root), "--memory-limit", "2GiB", "--cores", "1"],
        capture_output=True, text=True, timeout=120,
    )
    assert resumed.returncode == 0, resumed.stderr
    receipt = json.loads(resumed.stdout)
    assert latest(root)["state"] == "complete"
    assert all(receipt[c]["reused"] is True for c in contigs[:-1])
    assert [runs._stamp(p) for p in prefix_panels] == before_prefix
    assert receipt[contigs[-1]]["reused"] is False
    _assert_discovery_parity(root, _m6_baseline["disc"], contigs)


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_signals_interrupt_assembly_mid_stage_and_resume_on_one_cpu(tmp_path, _m7_baseline, signum):
    """Real interrupts preserve the committed chromosome prefix and release directory locks."""
    contigs = _m7_baseline["contigs"]
    root = tmp_path.resolve() / f"asm_mid_{signum.name.lower()}"
    scratch = tmp_path.resolve() / f"scratch_mid_{signum.name.lower()}"
    scratch.mkdir()
    runs.copy_run(_m7_baseline["disc"], root, through="discovery", budget=NodeBudget.application(2, "2GiB"))
    home = runs._location(root)
    state = runs._state(home)
    ckpts = [path_store.path(home, state, c) for c in contigs]
    prefix_ckpts, last_ckpt = ckpts[:-1], ckpts[-1]
    last_ckpt.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(BASE / "bin/haploom"), "assembly", str(root),
        "--memory-limit", "2GiB", "--scratch", str(scratch), "--cores", "2",
    ]
    with runs._exclusive(last_ckpt.parent, 5), subprocess.Popen(
        cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as child:
        try:
            # Defer c4 at the actual writer claim. The other chromosomes must commit independently.
            deadline = monotonic() + 90
            while not all(path_store.info(p).complete for p in prefix_ckpts):
                if child.poll() is not None:
                    _, err_early = child.communicate(timeout=5)
                    raise AssertionError(f"early assembly exit {child.returncode}: {err_early}")
                if monotonic() >= deadline:
                    raise TimeoutError("prefix assembly checkpoints never committed")
                sleep(0.02)
            assert not last_ckpt.exists()
            active = latest(root)
            assert active["pid"] == child.pid and active["state"] == "running" and active["command"] == "assembly"
            before_prefix = [runs._stamp(p) for p in prefix_ckpts]
            child.send_signal(signum)
            out, err = child.communicate(timeout=20)
            assert child.returncode == 130 and not out and "Interrupted" in err, err
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)

    stopped = latest(root)
    assert stopped["attempt"] == active["attempt"] and stopped["state"] == "interrupted"
    assert stopped["usage"]["claimed_cpus"] == 0
    final = json.loads((root / "logs" / stopped["log"]).read_text(encoding="utf-8").splitlines()[-1])
    assert final["kind"] == "finish" and final["state"] == "interrupted"

    _assert_unlocked([home, home / "layout.json", *(p.parent for p in ckpts)])
    _assert_no_orphan_memmaps(root, scratch)
    assert not any(scratch.iterdir())
    assert not (root / "assembly" / "assembly_summary.json").exists()

    st = runs.status(root)
    assert all(st["assembly"][c]["state"] == "complete" for c in contigs[:-1])
    assert [runs._stamp(p) for p in prefix_ckpts] == before_prefix
    assert st["assembly"][contigs[-1]]["state"] == "missing"

    resumed = subprocess.run(
        [
            str(BASE / "bin/haploom"), "assembly", str(root),
            "--memory-limit", "2GiB", "--scratch", str(scratch), "--cores", "1",
        ],
        capture_output=True, text=True, timeout=120,
    )
    assert resumed.returncode == 0, resumed.stderr
    receipt = json.loads(resumed.stdout)
    assert latest(root)["state"] == "complete"
    assert all(receipt[c]["reused"] is True for c in contigs[:-1])
    assert [runs._stamp(p) for p in prefix_ckpts] == before_prefix
    assert receipt[contigs[-1]]["reused"] is False
    assert (root / "assembly" / "assembly_summary.json").is_file()
    _assert_no_orphan_memmaps(root, scratch)
    assert not any(scratch.iterdir())
    _assert_assembly_parity(root, _m7_baseline["asm"], contigs)


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_signals_interrupt_assembly_before_table_publication_and_resume(tmp_path, _m7_baseline, signum):
    """Interrupt at report publication after every assembly checkpoint has committed."""
    contigs = _m7_baseline["contigs"]
    root = tmp_path.resolve() / f"asm_pub_{signum.name.lower()}"
    scratch = tmp_path.resolve() / f"scratch_pub_{signum.name.lower()}"
    scratch.mkdir()
    runs.copy_run(_m7_baseline["disc"], root, through="discovery", budget=NodeBudget.application(2, "2GiB"))
    home = runs._location(root)
    state = runs._state(home)
    asm_out = root / "assembly"
    asm_out.mkdir(exist_ok=True)
    ckpts = [path_store.path(home, state, c) for c in contigs]

    cmd = [
        str(BASE / "bin/haploom"), "assembly", str(root),
        "--memory-limit", "2GiB", "--scratch", str(scratch), "--cores", "2",
    ]
    with runs._exclusive(asm_out, 5), subprocess.Popen(
        cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as child:
        try:
            _await_writer(child, asm_out)
            assert all(path_store.info(p).complete for p in ckpts)
            active = latest(root)
            assert active["pid"] == child.pid and active["state"] == "running" and active["command"] == "assembly"
            before = [runs._stamp(p) for p in ckpts]
            child.send_signal(signum)
            out, err = child.communicate(timeout=15)
            assert child.returncode == 130 and not out and "Interrupted" in err, err
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)

    stopped = latest(root)
    assert stopped["attempt"] == active["attempt"] and stopped["state"] == "interrupted"
    assert stopped["usage"]["claimed_cpus"] == 0
    assert not (asm_out / "assembly_summary.json").exists()
    final = json.loads((root / "logs" / stopped["log"]).read_text(encoding="utf-8").splitlines()[-1])
    assert final["kind"] == "finish" and final["state"] == "interrupted"

    _assert_unlocked([home, home / "layout.json", asm_out, *(p.parent for p in ckpts)])
    _assert_no_orphan_memmaps(root, scratch)
    assert not any(scratch.iterdir())
    saved = runs.status(root)["assembly"]
    assert all(saved[c]["state"] == "complete" and not saved[c]["tables_current"] for c in contigs)

    resumed = subprocess.run(
        [
            str(BASE / "bin/haploom"), "assembly", str(root),
            "--memory-limit", "2GiB", "--scratch", str(scratch), "--cores", "1",
        ],
        capture_output=True, text=True, timeout=120,
    )
    assert resumed.returncode == 0, resumed.stderr
    receipt = json.loads(resumed.stdout)
    assert latest(root)["state"] == "complete"
    assert all(row["reused"] for row in receipt.values())
    assert [runs._stamp(p) for p in ckpts] == before
    assert (asm_out / "assembly_summary.json").is_file()
    assert not any(scratch.iterdir())
    _assert_assembly_parity(root, _m7_baseline["asm"], contigs)
