"""Reproductions from the integrated execution review."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Barrier, Event

import numpy as np
import pytest

from haploom import resources, runs, staging
from haploom.genetic_map import load_map
from haploom.observations import write_inference, write_observations
from haploom.records import observation_reader
from haploom.resources import NodeBudget, _workload
from haploom.simulation import Observations
from haploom.variants import read_variants

EX = Path(__file__).resolve().parents[2] / "docs/examples/simulator.toml"
MIB = 1 << 20


def package(path, names, *, missing=(), map_file=None):
    path.mkdir()
    samples = ("s",)
    data = []
    for name in names:
        bp = np.array([] if name in missing else [5, 48, 99], np.int64)
        data.append(Observations(name, samples, bp, np.ones((1, len(bp), 2), np.int32)))
    write_observations(path / "observations.bcf", samples, dict.fromkeys(names, 100), data)
    settings = {"input": {"contigs": names}}
    if map_file:
        settings["genetic_map"] = {"file": map_file}
    write_inference(path, settings)
    return path


def test_frozen_stale_index_cannot_erase_the_last_chromosome(tmp_path):
    real = package(tmp_path / "real", ["x", "y"])
    stale = package(tmp_path / "old", ["x", "y"], missing=["y"])
    copied = real / "observations.bcf.csi"
    copied.write_bytes((stale / copied.name).read_bytes())
    root = tmp_path / "job"
    runs.run(real, output=root, stop_after="evidence", cores=1)
    rows = runs.status(root)["contigs"]
    assert [r["sites"] for r in rows.values()] == [3, 3]
    home = root / "checkpoints"
    state = runs._state(home)
    seen = []
    working = load_map(None, fallback_cm_per_mb=5)
    for block in read_variants(real / "observations.bcf", genetic_map=working):
        with observation_reader(*runs._product(home, state, block.contig)) as reader:
            seen.append(reader.contig)
            np.testing.assert_array_equal(reader.read("ad"), block.ad)
            np.testing.assert_array_equal(reader.read("positions_bp"), block.positions_bp)
    assert seen == ["x", "y"]
    assert copied.read_bytes() == (stale / copied.name).read_bytes()


@pytest.mark.parametrize("count", [16, 64])
def test_one_lane_shares_index_and_readers(tmp_path, count, monkeypatch):
    names = [f"x{i}" for i in range(count)]
    data = package(tmp_path / "experiment", names)
    opened = []
    original = staging._Reader

    def open_one(*args):
        opened.append(1)
        return original(*args)

    monkeypatch.setattr(staging, "_Reader", open_one)
    root = tmp_path / "run"
    result = runs.run(data, output=root, lanes=1, cores=1, stop_after="evidence")
    assert list(result["written"]) == names
    assert sum(opened) == 1
    hashed = []
    digest = runs._hash

    def watch(path):
        if path.name == "observations.bcf":
            hashed.append(path.stat().st_size)
        return digest(path)

    monkeypatch.setattr(runs, "_hash", watch)
    runs.run(root, cores=1, contigs=[names[-1]], stop_after="evidence")
    assert not hashed


def test_one_cpu_restart_waits_for_a_real_slot(tmp_path):
    root = tmp_path / "saved"
    runs.run(EX, output=root, cores=1, stop_after="init")
    budget = NodeBudget.application(1, "1GiB")
    with _workload(budget, 1, budget.capacity, 2) as client, client.setup():
        with pytest.raises(TimeoutError):
            runs.run(root, budget=budget, stop_after="init", timeout_s=.05)
    assert runs.run(root, budget=budget, stop_after="init")["stage"] == "init"


def test_a_new_budget_counts_an_already_large_interpreter(monkeypatch):
    # A previous workload can leave arenas resident after its threads exit.
    # Another process ending cannot free the caller's own baseline.
    monkeypatch.setattr(resources, "_process_bytes", lambda pid: 803*MIB)
    monkeypatch.setattr(resources, "_tree_bytes", lambda: 803*MIB)
    node = NodeBudget.application(1, "1GiB")
    assert node.capacity == 221*MIB
    with _workload(node, 1, node.capacity, 10.) as caller:
        with pytest.raises(MemoryError), caller.setup(workspace=300*MIB):
            pytest.fail("the caller cannot fit this allocation")
        with caller.setup(workspace=128*MIB):
            assert node.snapshot().cpus == 1


def test_application_tracks_runtime_growth_and_retains_child_pressure(monkeypatch):
    parent = 128 * MIB
    child = 0
    monkeypatch.setattr(resources, "_process_bytes", lambda pid: parent)
    monkeypatch.setattr(resources, "_tree_bytes", lambda: parent + child)
    node = NodeBudget.application(1, "512MiB")
    with _workload(node, 1, node.capacity, 5) as caller:
        assert caller.take(1)
        caller.release(1)
        parent = 280 * MIB
        node._next_sample = 0
        assert caller.take(32 * MIB)
        caller.release(32 * MIB)
        child = 116 * MIB
        node._next_sample = 0
        assert not caller.take(32 * MIB)
        child = 0
        node._next_sample = 0
        assert caller.take(32 * MIB)
        caller.release(32 * MIB)


def test_monitored_active_claim_is_charged_once_and_expires_on_release(monkeypatch):
    # Start with 256 MiB in an unrelated process, 128 MiB parked separately
    # and 256 MiB of active work. The other 384 MiB remain available.
    tree = 256 * MIB
    monkeypatch.setattr(resources, "_tree_bytes", lambda: tree)
    monkeypatch.setattr(resources, "_headroom", lambda limits: (1024 * MIB) - tree)
    node = NodeBudget(4, 1024 * MIB, resident_bytes=0, monitor_processes=True)
    with _workload(node, 4, node.capacity, 5) as client:
        assert client.reserve(128 * MIB)
        tree += 128 * MIB
        node._next_sample = 0.
        assert client.take(256 * MIB)
        tree += 256 * MIB
        node._next_sample = 0.
        assert not client.take(385 * MIB)
        assert client.take(384 * MIB)
        # The last 384 MiB has yet to be touched. Releasing the first
        # allocation must not transfer that credit to the new one.
        client.release(256 * MIB)
        assert not client.take(1)
        # Even a new PSS sample can still see the released buffer.
        node._next_sample = 0.
        assert not client.take(1)
        tree -= 256 * MIB
        node._next_sample = 0.
        assert client.take(256 * MIB)
        assert not client.take(1)
        client.release(256 * MIB)
        client.release(384 * MIB)
        client.retired(128 * MIB)


@pytest.mark.parametrize("observed", [True, False])
def test_exception_cannot_donate_resident_bytes_to_the_next_caller(monkeypatch, observed):
    tree = 256 * MIB
    monkeypatch.setattr(resources, "_tree_bytes", lambda: tree)
    monkeypatch.setattr(resources, "_headroom", lambda limits: 1024*MIB-tree)
    node = NodeBudget(4, 1024*MIB, resident_bytes=0, monitor_processes=True)
    with _workload(node, 4, node.capacity, 5) as reader:
        with pytest.raises(OSError, match="writer"):
            with _workload(node, 4, node.capacity, 5) as writer:
                assert writer.take(256*MIB)
                if observed:
                    tree += 256*MIB
                    node._next_sample = 0.
                assert reader.take(512*MIB)
                if not observed:
                    # The writer touches the pages between tree samples.
                    tree += 256*MIB
                raise OSError("writer failed")
        # The writer's traceback still holds the result. The reader
        # has not touched its allocation, even on the first fresh scan.
        node._next_sample = 0.
        assert not reader.take(1)
        tree -= 256*MIB
        node._next_sample = 0.
        assert reader.take(256*MIB)
        reader.release(256*MIB)
        reader.release(512*MIB)
    assert node.snapshot().reserved_bytes == 0


def test_native_published_package_before_init_ack(tmp_path, monkeypatch):
    root = tmp_path / "saved"
    publish = runs._publish

    def interrupt(path, value):
        if path.name == "run.json":
            raise InterruptedError
        publish(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(runs, "_publish", interrupt)
        with pytest.raises(InterruptedError):
            runs.run(EX, output=root, cores=1, stop_after="init")
    store = root / "checkpoints"
    index = store / "input" / "observations.bcf.csi"
    normal = index.read_bytes()
    index.write_bytes(b"interrupted index")
    with pytest.raises(ValueError, match="changed|damaged"):
        runs.run(EX, output=root, cores=1, stop_after="init")
    assert not (store / "run.json").exists()
    index.write_bytes(normal)
    assert runs.run(EX, output=root, cores=1, stop_after="init")["state"] == "stopped"


def test_copy_selection_preserves_configured_order_and_uncomputed_work(tmp_path):
    root = tmp_path / "saved"
    runs.run(EX, output=root, cores=1, stop_after="evidence")
    mirror = tmp_path / "copy"
    receipt = runs.copy_run(root, mirror, contigs=["y"])
    assert receipt["sites"] == {"y": 1000}
    assert list(runs.status(mirror)["contigs"]) == ["x", "y"]
    assert runs.run(mirror, cores=1)["written"] == {"x": 1000}
    other = tmp_path / "reverse"
    runs.copy_run(root, other, contigs=["y", "x"])
    assert runs.run(other, cores=1)["contigs"] == ["x", "y"]


@pytest.mark.parametrize("location", ["default", "external", "nested"])
def test_retry_after_layout_sync_before_locator(tmp_path, monkeypatch, location):
    source = package(tmp_path / "source", ["x"])
    root = tmp_path / "job"
    checkpoints = {"external": tmp_path / "data", "nested": root / "storage" / "charts"}.get(location)
    publish = runs._publish

    def interrupt(path, value):
        if path.name == "storage.json":
            raise InterruptedError
        publish(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(runs, "_publish", interrupt)
        with pytest.raises(InterruptedError):
            runs.run(source, output=root, checkpoints=checkpoints, cores=1)
    assert runs.run(source, output=root, checkpoints=checkpoints, cores=1)["written"] == {"x": 3}


def test_committed_first_group_survives_lost_progress_event(tmp_path, monkeypatch):
    from haploom.records import ObservationWriter

    source = package(tmp_path / "source", ["x", "y"])
    root = tmp_path / "job"
    finish = ObservationWriter.finish

    def interrupt(writer, **opts):
        finish(writer, **opts)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(ObservationWriter, "finish", interrupt)
        with pytest.raises(InterruptedError):
            runs.run(source, output=root, lanes=1, cores=1)
    info = runs.status(root)
    assert info["contigs"]["x"]["sites"] == 3 and info["contigs"]["y"]["sites"] == 0
    other = tmp_path / "copy"
    assert runs.copy_run(root, other)["sites"] == {"x": 3}
    assert runs.run(other, cores=1)["written"] == {"y": 3}
    code = runs._current_code
    monkeypatch.setattr(runs, "_current_code", lambda frozen: code(frozen) | {"evidence": "new"})
    with pytest.raises(ValueError, match="evidence code"):
        runs.run(root, cores=1)
    with pytest.warns(UserWarning, match="equivalence"):
        assert runs.run(root, cores=1, reuse_records=["evidence"])["written"] == {"y": 3}


def test_partial_copy_disk_and_memory_preflight_and_report_location(tmp_path, monkeypatch):
    from types import SimpleNamespace

    source = package(tmp_path / "source", ["x", "y"])
    root = tmp_path / "job"
    runs.run(source, output=root, stop_after="evidence", cores=1)
    with pytest.raises(ValueError, match="checkpoint"):
        runs.report(root, root / "checkpoints" / "reports", budget=NodeBudget.application(1))
    target = tmp_path / "new"
    with monkeypatch.context() as patch:
        patch.setattr(runs.shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
        import errno
        with pytest.raises(OSError, match="bytes") as caught:
            runs.copy_run(root, target)
        assert caught.value.errno == errno.ENOSPC
    assert not target.exists()
    with pytest.raises(MemoryError):
        runs.copy_run(root, target, budget=NodeBudget(1, MIB, resident_bytes=0))
    assert not target.exists()


def test_concurrent_publish_after_header_preflight(tmp_path, monkeypatch):
    # Another invocation commits after we inspect the empty index but
    # before we acquire the chromosome. Its publication wins and is reused.
    source = package(tmp_path / "source", ["x", "y"])
    root = tmp_path / "job"
    runs.run(source, output=root, cores=1, stop_after="init")
    opened = staging.observation_writer

    def publish_first(*args, **kwargs):
        monkeypatch.setattr(staging, "observation_writer", opened)
        assert runs.run(root, contigs=["x"], cores=1, stop_after="evidence")["written"] == {"x": 3}
        return opened(*args, **kwargs)

    monkeypatch.setattr(staging, "observation_writer", publish_first)
    assert runs.run(root, cores=1)["written"] == {"y": 3}


def test_contended_fresh_init_and_copy_observe_timeout(tmp_path):
    source = package(tmp_path / "source", ["x"])
    root = tmp_path / "job"
    node = NodeBudget.application(1, "1GiB")
    with _workload(node, 1, node.capacity, 1) as owner, owner.setup():
        with pytest.raises(TimeoutError):
            runs.run(source, output=root, stop_after="init", budget=node, timeout_s=.05)
    runs.run(source, output=root, budget=node, stop_after="init")
    with _workload(node, 1, node.capacity, 1) as owner, owner.setup():
        with pytest.raises(TimeoutError):
            runs.copy_run(root, tmp_path / "blocked", budget=node, timeout_s=.05)
    assert not (tmp_path / "blocked").exists()


@pytest.mark.parametrize("changed", [False, True])
def test_changed_first_writer_cannot_rebind_a_live_shard(tmp_path, monkeypatch, changed):
    source = package(tmp_path / "source", ["x", "y"])
    root = tmp_path / "job"
    evidence, code = runs._evidence, runs._current_code

    def second_shard(*args):
        with monkeypatch.context() as patch:
            patch.setattr(runs, "_evidence", evidence)
            if changed:
                patch.setattr(runs, "_current_code", lambda frozen: code(frozen) | {"evidence": "new"})
                with pytest.raises(ValueError, match="evidence code"):
                    runs.run(root, cores=1, stop_after="evidence", contigs=["y"])
            else:
                runs.run(root, cores=1, stop_after="evidence", contigs=["y"])
        return evidence(*args)

    with monkeypatch.context() as patch:
        patch.setattr(runs, "_evidence", second_shard)
        runs.run(source, output=root, cores=1, stop_after="evidence", contigs=["x"])
    assert runs.run(root, cores=1)["written"] == ({"y": 3} if changed else {})
    assert runs.status(root)["state"] == "complete"


def test_uncommitted_intent_is_recoverable_after_exit(tmp_path, monkeypatch):
    source = package(tmp_path / "source", ["x"])
    root = tmp_path / "job"

    def interrupt(*args):
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(runs, "_evidence", interrupt)
        with pytest.raises(InterruptedError):
            runs.run(source, output=root, cores=1)
    assert "evidence" not in runs.status(root)["code"]
    code = runs._current_code
    monkeypatch.setattr(runs, "_current_code", lambda frozen: code(frozen) | {"evidence": "new"})
    assert runs.run(root, cores=1)["written"] == {"x": 3}
    assert runs.status(root)["code"]["evidence"] == "new"


def test_evidence_change_is_visible_before_opening_a_saved_product(tmp_path, monkeypatch):
    from haploom.api import Results

    root = tmp_path / "job"
    runs.run(package(tmp_path / "sample", ["x", "y"]), output=root, cores=1, stop_after="evidence")
    result = Results(root)
    original = result.product_identity("evidence", "x")
    size = result.record_bytes("evidence", "x")
    assert original and size > 0 and result.stage_present("evidence")
    current = runs._current_code
    monkeypatch.setattr(runs, "_current_code", lambda frozen: current(frozen) | {"evidence": "next"})
    with pytest.raises(ValueError, match="evidence code"):
        with result.observations("x"):
            pass
    assert result.status()["state"] == "error"
    assert not result.stage_present("evidence", "x") and not result.stage_present("evidence")
    assert result.product_identity("evidence", "x") is None
    assert result.record_bytes("evidence", "x") == size
    with pytest.warns(UserWarning, match="equivalence"):
        runs.run(root, cores=1, stop_after="evidence", reuse_records=["evidence"])
        assert result.product_identity("evidence", "x") == original
        assert result.stage_present("evidence")
        with result.observations("x") as record:
            assert record.sites == 3


def test_copy_cannot_omit_damaged_first_header(tmp_path):
    root = tmp_path / "job"
    runs.run(package(tmp_path / "source", ["x"]), output=root, stop_after="evidence", cores=1)
    product, = (root / "checkpoints").glob("*.ad")
    with product.open("r+b") as out:
        out.seek(10)
        old = out.read(1)
        out.seek(10)
        out.write(bytes([old[0] ^ 1]))
    assert runs.status(root)["contigs"]["x"]["state"] == "error"
    mirror = tmp_path / "mirror"
    with pytest.raises(ValueError):
        runs.copy_run(root, mirror)
    assert not mirror.exists()
    assert runs.copy_run(root, mirror, through="init")["sites"] == {}
    assert runs.run(mirror, cores=1)["written"] == {"x": 3}


def test_map_preflight_precedes_parse_and_releases_the_grant(tmp_path):
    mapping = tmp_path / "dense.tsv"
    with mapping.open("w") as out:
        out.write("chromosome position_bp map_cm\n")
        for i in range(32768):
            out.write(f"x {i} {i // 16}\n")
    source = package(tmp_path / "source", ["x"], map_file=mapping)
    root = tmp_path / "job"
    node = NodeBudget(1, 128 * MIB + 128 * 1024, resident_bytes=128 * MIB)
    with pytest.raises(MemoryError, match="setup|map"):
        runs.run(source, output=root, budget=node, stop_after="init", timeout_s=2)
    assert node.snapshot().reserved_bytes == node.resident_bytes
    assert not (root / "checkpoints" / "input").exists()
    runs.run(source, output=root, cores=1, stop_after="init")
    with pytest.raises(MemoryError, match="setup|map"):
        runs.run(root, budget=node, stop_after="evidence", timeout_s=2)
    assert node.snapshot().reserved_bytes == node.resident_bytes
    assert runs.run(root, cores=1)["written"] == {"x": 3}


def test_extra_scaffold_map_memory_is_charged(tmp_path):
    from haploom.genetic_map import map_memory

    path = tmp_path / "scaffolds.map"
    with path.open("w") as out:
        for i in range(10_000):
            out.write(f"c{i} a 0 1\nc{i} b 1 100\n")
    retained, peak = map_memory(path, ["c0"])
    mapping = load_map(path, fallback_cm_per_mb=5)
    assert len(mapping._curves) == 10_000
    assert peak > retained >= mapping.storage_bytes > 2 * MIB


def test_generating_map_obeys_shared_grant(tmp_path):
    from haploom.scenario import read_scenario
    from haploom.simulator import simulate_to_directory

    path = tmp_path / "dense.map"
    with path.open("w") as out:
        for i in range(32768):
            out.write(f"x a {i // 16 / 1000} {i + 1}\n")
    settings = read_scenario(EX)
    settings["simulation"]["generating_map"] = str(path)
    node = NodeBudget(1, 128 * MIB + 128 * 1024, resident_bytes=128 * MIB)
    with pytest.raises(MemoryError):
        simulate_to_directory(settings, tmp_path / "result", cpus=1, budget=node, timeout_s=2)
    assert node.snapshot().reserved_bytes == node.resident_bytes
    assert not (tmp_path / "result").exists()
    normal = NodeBudget(1, 1024 * MIB, resident_bytes=384 * MIB)
    held = []
    simulate_to_directory(settings, tmp_path / "result", cpus=1, budget=normal,
                          progress=lambda name: held.append(normal.snapshot().reserved_bytes))
    assert len(held) == 2 and min(held) >= normal.resident_bytes + 16 * 32768
    assert normal.snapshot().reserved_bytes == normal.resident_bytes


def dense_map(path, knots):
    with path.open("w") as out:
        out.write("chromosome position_bp map_cm\n")
        for i in range(knots):
            out.write(f"x {i + 1} {i / knots}\n")
    return str(path)


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="two live readers")
def test_two_maps_cannot_strand_both_readers(tmp_path, monkeypatch):
    mapping = dense_map(tmp_path / "map.tsv", 100000)
    source = package(tmp_path / "source", ["x"], map_file=mapping)
    roots = [tmp_path / name for name in ("a", "b")]
    node = NodeBudget(2, 384 * MIB + 27_500_000, resident_bytes=384 * MIB)
    for root in roots:
        runs.run(source, output=root, stop_after="init", budget=node)

    # Two 2 MB maps fit but one must give way for the 24.45 MB reader.
    original = runs._map
    first, both = Event(), Event()

    def load(settings):
        if first.is_set():
            both.set()
        first.set()
        both.wait(.25)
        return original(settings)

    monkeypatch.setattr(runs, "_map", load)
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(runs.run, root, budget=node, stop_after="evidence", timeout_s=4) for root in roots]
        assert [f.result(timeout=12)["written"] for f in futures] == [{"x": 3}] * 2
    assert node.snapshot().reserved_bytes == node.resident_bytes


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="two live simulators")
@pytest.mark.parametrize("live", [False, True], ids=["fixed", "external"])
def test_two_maps_can_drain_one_simulation_at_a_time(tmp_path, monkeypatch, live):
    from haploom import drawing, simulator
    from haploom.experiment import Experiment
    from haploom.genetic_map import map_memory
    from haploom.kernels import prepare, simulation_tasks
    from haploom.scenario import read_scenario

    config = read_scenario(EX)
    path = dense_map(tmp_path / "dense.map", 20000)
    options = config["simulation"]
    options.update(generating_map=path)
    options["sites"]["count"] = 12000
    plan = Experiment(options)
    prepare(simulation_tasks(plan), NodeBudget.application(2, "2GiB"))
    retained, _ = simulator._plan_space(config)
    metadata = retained - map_memory(path, plan.contigs)[0]
    largest = max(drawing._reservation(plan, c)[0] for c in plan.contigs)
    # Both setup calls fit. With two retained plans the first draw cannot.
    grant = 384 * MIB + largest + retained + retained // 2
    if live:
        import weakref

        from haploom import experiment, genetic_map

        # Model an independent charge that falls with each loaded map.
        maps = []
        original_map = genetic_map.load_map

        def load(*args, **kw):
            obj = original_map(*args, **kw)
            maps.append(weakref.ref(obj))
            return obj

        def available():
            # Include the newly charged pedigree as well as map storage.
            # One fits, two exceed the same physical working margin.
            return largest + retained + retained//2 - sum(
                m.storage_bytes + metadata for ref in maps if (m := ref()) is not None)

        monkeypatch.setattr(experiment, "load_map", load)
        monkeypatch.setattr(genetic_map, "load_map", load)
        node = NodeBudget(2, grant + 2 * retained, resident_bytes=384 * MIB, available_bytes=available)
    else:
        node = NodeBudget(2, grant, resident_bytes=384 * MIB)
    original = simulator._draw_package
    both = Barrier(2)

    def ready(root, work, settings, client, progress, acquire, resume, scratch):
        def arrive(reopen, needed=0):
            result = acquire(reopen, needed)
            if not reopen:
                both.wait(10)
            return result
        return original(root, work, settings, client, progress, arrive, resume, scratch)

    monkeypatch.setattr(simulator, "_draw_package", ready)
    with ThreadPoolExecutor(2) as pool:
        fs = [pool.submit(simulator.simulate_to_directory, config, tmp_path / name, budget=node,
                          cpus=1, timeout_s=5) for name in ("first", "second")]
        a, b = (f.result(timeout=20) for f in fs)
    assert node.snapshot().reserved_bytes == node.resident_bytes
    for first, second in zip(*(read_variants(p / "observations.bcf", genetic_map=plan.genetic_map)
                               for p in (a, b)), strict=True):
        np.testing.assert_array_equal(first.ad, second.ad)


def test_relatedness_resume_checks_the_included_and_excluded_axes_once(tmp_path, monkeypatch):
    from haploom import records

    root = tmp_path / "joint"
    runs.run(package(tmp_path / "source", ["x", "y"]), output=root, stop_after="relatedness",
             exclude=["y"], cores=1)
    checks = []
    original = records._checked
    payload = {}
    for path in (root / "checkpoints").glob("*.ad"):
        with observation_reader(path) as reader:
            for tile in reader._data():
                for entry in tile:
                    payload[path.stat().st_ino, int(entry[0])] = reader.contig

    def count(fd, entry):
        key = os.fstat(fd).st_ino, int(entry[0])
        if key in payload:
            checks.append(key)
        return original(fd, entry)

    monkeypatch.setattr(records, "_checked", count)
    complete = []
    result = runs.run(root, stop_after="relatedness", cores=1,
                      progress=lambda name, sites, done: complete.append((name, sites, done)))
    assert set(payload.values()) == {"x", "y"}
    assert sorted(complete) == [("x", 3, True), ("y", 3, True)]
    assert result["written"] == {}
    assert sorted(checks) == sorted(payload)


def test_completed_run_verifies_once_and_does_not_skip_excluded_requests(tmp_path, monkeypatch):
    from haploom import records

    source = package(tmp_path / "source", ["x", "y"])
    root = tmp_path / "job"
    runs.run(source, output=root, cores=1)
    seen, notifications = [], []
    read = records._checked

    # Headers and index checks can repeat. Count each actual axis and
    # depth payload at its on-disk offset, including any duplicate reads.
    payload = set()
    for path in (root / "checkpoints").glob("*.ad"):
        with observation_reader(path) as reader:
            payload.update((path.stat().st_ino, int(entry[0])) for tile in reader._data() for entry in tile)

    def watch(fd, entry):
        key = os.fstat(fd).st_ino, int(entry[0])
        if key in payload:
            seen.append(key)
        return read(fd, entry)

    with monkeypatch.context() as patch:
        patch.setattr(records, "_checked", watch)
        result = runs.run(root, cores=1, progress=lambda *event: notifications.append(event))
    assert result["written"] == {}
    assert notifications == [("x", 3, True), ("y", 3, True)]
    assert payload and sorted(seen) == sorted(payload)

    home = root / "checkpoints"
    path, key = runs._product(home, runs._state(home), "y")
    with observation_reader(path, key) as reader:
        start = int(reader._data()[0][-1][0])
    with path.open("r+b") as file:
        file.seek(start)
        byte = file.read(1)
        file.seek(start)
        file.write(bytes([byte[0] ^ 1]))
    notifications.clear()
    with pytest.raises(ValueError, match="damaged checkpoint"):
        runs.run(root, cores=1, progress=lambda *event: notifications.append(event))
    assert not notifications
    with pytest.raises(ValueError, match="damaged checkpoint"):
        runs.run(root, cores=1, contigs=["y"], exclude=["y"])
    with pytest.raises(ValueError, match="damaged checkpoint"):
        runs.run(root, cores=1, stop_after="evidence", contigs=["y"])
    assert runs.run(root, cores=1, contigs=["x"])["state"] == "complete"


def test_scattered_wait_renews_on_owner_progress_but_bounds_silence(tmp_path, monkeypatch):
    # Drive the production wait loop over two claims on the same inode.
    # A synthetic monotonic clock excludes machine-load noise.
    clock = [0.]
    samples = []
    node = NodeBudget(1, 64*MIB, resident_bytes=0)
    with _workload(node, 1, node.capacity, 1) as writer, ExitStack() as owner:
        monkeypatch.setattr(runs, "monotonic", lambda: clock[0])
        owner.enter_context(runs._exclusive(tmp_path, 1, client=writer))
        stamp = (tmp_path/runs._LOCK).stat().st_mtime_ns

        def advance(_):
            clock[0] += .4
            with writer.setup():
                pass
            samples.append(clock[0])
            if len(samples) == 7:
                owner.close()

        # Inject a continually advancing file clock while retaining the
        # actual flock protocol and progress callback.
        touch = os.utime
        def update(fd):
            ns = stamp + int(clock[0]*1e9)
            touch(fd, ns=(ns, ns))
        monkeypatch.setattr(runs.os, "utime", update)
        monkeypatch.setattr(runs, "sleep", advance)
        with runs._exclusive(tmp_path, 1) as delay:
            assert delay > 2 and len(samples) == 7
        assert writer.pulse is None
        monkeypatch.setattr(runs, "sleep", lambda dt: clock.__setitem__(0, clock[0]+dt))
        with runs._exclusive(tmp_path), pytest.raises(TimeoutError, match="writer"), runs._exclusive(tmp_path, 1):
            pytest.fail("stalled owner released")


def test_a_deferred_writer_only_renews_its_own_wait(tmp_path, monkeypatch):
    clock = [0.]
    waiting = {}
    monkeypatch.setattr(runs, "monotonic", lambda: clock[0])
    node = NodeBudget(1, 1 << 28, resident_bytes=0)
    (tmp_path/"other").mkdir()
    with ExitStack() as stack:
        client = stack.enter_context(_workload(node, 1, node.capacity, 1))
        stack.enter_context(runs._exclusive(tmp_path, client=client))
        stack.enter_context(runs._exclusive(tmp_path/"other"))
        real_touch = os.utime
        def advance(fd):
            real_touch(fd, ns=(10**18, 10**18+int(clock[0]*1e9)))
        monkeypatch.setattr(runs.os, "utime", advance)
        def wait_for(path):
            with pytest.raises(runs._WriterBusy) as exc, runs._exclusive(path):
                pytest.fail("the other writer still owns this directory")
            exc.value.defer(waiting, path, 1.)
        wait_for(tmp_path/"other")
        for tick in range(6):
            clock[0] = tick*.4
            client.progress()
            wait_for(tmp_path)
        with pytest.raises(TimeoutError, match="another writer"):
            wait_for(tmp_path/"other")
        clock[0] += 1.5
        with pytest.raises(TimeoutError, match="another writer"):
            wait_for(tmp_path)


def test_writer_group_prices_the_live_reader_and_releases_its_handles(tmp_path, monkeypatch):
    node = NodeBudget(1, 256*MIB, resident_bytes=0)
    products = {c: (tmp_path/c, c) for c in ("a", "b")}
    with (_workload(node, 1, node.capacity, 2) as owner, _workload(node, 1, node.capacity, 2) as peer):
        cost = [4*MIB]
        groups = staging._groups(products, 1, ("u",), owner, lambda: (cost[0], 1, cost[0]))
        first = next(groups)
        assert len(first) == 1 and owner.writers is first and owner.held
        monkeypatch.setattr(resources.resource, "getrlimit", lambda _: (16, 16))
        with peer.file_capacity(writers={}) as room:
            assert room == 0
        # Reader setup widened its batch after the initial reservation.
        # A new group must reject an impossible packet without a long wait.
        cost[0] = node.capacity
        with pytest.raises(MemoryError, match="packet"):
            next(groups)
        assert not first and not owner.held and not owner.writers
        with pytest.raises(OSError, match="observation writer"), peer.file_capacity(writers={}):
            pytest.fail("a closed publisher cannot free any more handles")


def test_activation_leaves_user_eviction_outside_the_admission_lock():
    pressure = [0]
    node = NodeBudget(1, 128*MIB, resident_bytes=0, available_bytes=lambda: pressure[0])
    with _workload(node, 1, node.capacity, 1) as client, ThreadPoolExecutor(1) as pool:
        def reclaim():
            # A cooperating consumer may need the grant lock to free pages.
            pool.submit(node.snapshot).result(timeout=2)
            pressure[0] = 64*MIB
            return pressure[0]
        node.register_evictor(reclaim)
        with client.file_capacity():
            assert not client.reserve_pool(1, 16*MIB, 0)
        assert node.eviction_calls == 0
        assert client.reserve(16*MIB, 1*MIB)
        client.retired(16*MIB)
        assert node.eviction_calls == 1


def test_writer_claim_survives_retry_and_shards_share_only_their_revision(tmp_path):
    root = tmp_path / "study"
    root.mkdir()
    marker = root / runs._LOCK
    with runs._exclusive(root):
        assert marker.is_file() and not marker.stat().st_size
        inode = marker.stat().st_ino
        with pytest.raises(BlockingIOError), runs._exclusive(root):
            pytest.fail("competing writer entered")
    home = runs._start(root, None, 1)
    assert marker.stat().st_ino == inode
    runs._publish(home / "run.json", {"code": {}})
    with ExitStack() as first:
        runs._record_code(home, "assembly", "first", 1, first)
        with ExitStack() as second:
            runs._record_code(home, "assembly", "first", 1, second)
            first.close()
            with pytest.raises(ValueError, match="earlier writer"), ExitStack() as other:
                runs._record_code(home, "assembly", "later", 1, other)
            with pytest.raises(BlockingIOError), runs._exclusive(home / "assembly"):
                pytest.fail("exclusive claim while a shard is active")
    with ExitStack() as writer:
        runs._record_code(home, "assembly", "later", 1, writer)
    assert runs._state(home)["pending_assembly"] == "later"


@pytest.mark.parametrize("name", ["storage.json", "layout.json"])
def test_initializer_resumes_pending_json_but_refuses_foreign_files(tmp_path, name):
    home = tmp_path / "checkpoints"
    home.mkdir()
    parent = home if name == "layout.json" else tmp_path
    pending = parent / (f".haploom-{name}." + "d"*32)
    pending.write_text('{"foreign":')
    with pytest.raises(FileExistsError):
        runs._start(tmp_path, None, 1)
    assert pending.read_text() == '{"foreign":'
    pending.write_text('{"')
    assert runs._start(tmp_path, None, 1) == home


def test_writer_claim_does_not_hide_unrelated_files(tmp_path):
    (tmp_path / "notes").write_text("observations")
    with pytest.raises(FileExistsError, match="new or empty"):
        runs._start(tmp_path, None, 1)
    assert (tmp_path / "notes").read_text() == "observations"
    assert not (tmp_path / "storage.json").exists()


def test_nested_work_on_the_same_budget_renews_the_initializer(tmp_path, monkeypatch):
    clock = [0.]
    node = NodeBudget(1, 64*MIB, resident_bytes=0)
    other = NodeBudget(1, 64*MIB, resident_bytes=0)
    monkeypatch.setattr(runs, "monotonic", lambda: clock[0])
    ticks = []
    monkeypatch.setattr(runs.os, "utime", lambda fd: ticks.append(clock[0]))
    with _workload(node, 1, node.capacity, 1) as owner, runs._exclusive(tmp_path, 1, client=owner):
        clock[0] += 1.
        with _workload(other, 1, other.capacity, 1) as independent, independent.setup():
            pass
        assert not ticks
        with _workload(node, 1, node.capacity, 1) as operation, operation.setup():
            pass
        assert len(ticks) == 1
    assert owner.pulse is None


def test_remaining_chromosome_does_not_repeat_complete_verification(tmp_path, monkeypatch):
    from haploom import records

    root = tmp_path / "joint"
    runs.run(package(tmp_path / "source", ["x", "y"]), output=root, stop_after="evidence",
             contigs=["x"], cores=2)
    path, = (root/"checkpoints").glob("*.ad")
    with observation_reader(path) as reader:
        offsets = {int(e[0]) for tile in reader._data() for e in tile}
    targets = []
    check = records._checked
    inode = path.stat().st_ino

    def count(fd, entry):
        if int(entry[0]) in offsets and os.fstat(fd).st_ino == inode:
            targets.append(int(entry[0]))
        return check(fd, entry)

    # Count the input stage and its report. The ensuing QC fit is
    # entitled to read the depth data again for its own calculations.
    from haploom import quality_stage

    fit = quality_stage._publish

    def enter_quality(*args, **kwargs):
        monkeypatch.setattr(records, "_checked", check)
        return fit(*args, **kwargs)

    monkeypatch.setattr(quality_stage, "_publish", enter_quality)
    monkeypatch.setattr(records, "_checked", count)
    result = runs.run(root, cores=2, stop_after="quality")
    assert result["state"] == "complete"
    assert offsets and sorted(targets) == sorted(offsets)
