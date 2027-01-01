"""Real public assembly products across grants, selectors and interruptions."""

from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from haploom import api, path_store, records, runs
from haploom.resources import NodeBudget


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs/examples/observed.toml"  # documented three-sample synthetic VCF
BIN = ROOT / "bin/haploom"
NAMES = ["chr2", "chr1"]


def _execute(*command):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def complete(tmp_path_factory):
    # Use a fresh interpreter to opt in to the in-process numerical
    # policy without changing the test runner's imported library pools.
    root = tmp_path_factory.mktemp("assembled") / "study"
    script = """
import json, sys
sys.path.insert(0, sys.argv[1])
import haploom
result = haploom.run(sys.argv[2], output=sys.argv[3], cores=2, memory_limit='2GiB',
                     in_process=True, stop_after='assembly', feedback_rounds=0, outlier_rate=.013)
print(json.dumps(result, allow_nan=False))
"""
    result = _execute(sys.executable, "-P", "-c", script, ROOT, SOURCE, root)
    assert result["stage"] == "assembly" and result["state"] == "complete"
    assert list(result["assembly"]) == NAMES and result["assembly_summary"]["n_contigs"] == 2
    return root


@pytest.fixture
def node():
    budget = NodeBudget.application(2, "2GiB")
    yield budget
    usage = budget.snapshot()
    assert usage.cpus == 0 and usage.active_bytes == 0 and usage.reserved_bytes == budget.resident_bytes


def _check_tables(parent, names):
    folder = parent / "assembly"
    doc = json.loads((folder/"assembly_summary.json").read_text())
    assert [row["contig"] for row in doc["contigs"]] == names
    assert all((folder/row["archive"]).is_file() for row in doc["contigs"])
    ties = json.loads((parent/"ties"/"summary.json").read_text())
    assert ties["stages"]["assembly"] == doc["totals"]  # copied scalars and diagnostics
    with (parent/"ties"/"decisions.tsv").open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream, dialect="excel-tab") if row["stage"] == "assembly"]
    assert [r["contig"] for r in rows] == [*names, ""]
    assert int(rows[-1]["decisions"]) == doc["totals"]["components"]
    return doc


def test_complete_binding_light_flags_and_retained_positions(complete, node):
    view = api.open_results(complete, budget=node)
    assert view.stage_present("assembly")
    table = _check_tables(complete, NAMES)
    keys = []
    for row in table["contigs"]:
        name = row["contig"]
        status = view.status(contigs=[name])["assembly"][name]
        assert status["complete"] and status["tables_current"]
        assert view.product_identity("assembly", name) == status["key"]
        assert view.record_bytes("assembly", name) == status["bytes"] > 0
        keys.append(status["key"])
        with view.quality(name) as (fit, _):
            positions = fit.positions_bp[fit.kept]
        with np.load(complete / "assembly" / row["archive"], allow_pickle=False) as archive:
            np.testing.assert_array_equal(positions, archive["positions_bp"])
            with view.assembly(name) as result:
                assert node.snapshot().cpus == 1 and node.snapshot().active_bytes > 0
                flags = tuple((i, *item) for i, component in enumerate(result.components)
                              for item in component.identity_flags)
                assert len(result.components) == status["components"]
                for i, segment in enumerate(result.segments):
                    np.testing.assert_array_equal(archive[f"segment_{i}_indices"], segment.indices)
                    np.testing.assert_array_equal(archive[f"segment_{i}_calls"], segment.calls)
        with view.assembly(name, flags_only=True) as light:
            assert light == flags
    assert len(set(keys)) == len(NAMES)
    insufficient = NodeBudget(1, 1 << 20, resident_bytes=0)
    with pytest.raises(MemoryError):
        with view.assembly("chr2", budget=insufficient):
            pytest.fail("decoded a product without admitting its workspace")
    assert insufficient.snapshot().cpus == 0 and insufficient.snapshot().reserved_bytes == 0


def test_scatter_terminal_command_and_saved_options(complete, node, tmp_path):
    root = tmp_path / "shards"
    runs.copy_run(complete, root, through="discovery", budget=node)
    view = api.open_results(root, budget=node)
    assert not view.stage_present("assembly")
    first = runs.assembly(root, contigs=["chr2"], budget=node, feedback_rounds=0)
    assert list(first) == ["chr2"] and not first["chr2"]["reused"]
    assert view.status()["state"] == "partial"
    assert view.stage_present("assembly", "chr2") and not view.stage_present("assembly", "chr1")
    assert view.product_identity("assembly", "chr1") is None
    with pytest.raises(ValueError, match="assembly"):
        with view.assembly("chr1"):
            pytest.fail("opened an absent shard")
    first_dir = Path(first["chr2"]["output"]).parent
    _check_tables(first_dir, ["chr2"])
    # An included but unfinished shard cannot inherit the other shard's decisions.
    subset = runs.run(root, stop_after="quality", contigs=["chr1"], budget=node)
    assert "assembly" not in subset["ties"]["stages"]
    _check_tables(first_dir, ["chr2"])
    key = view.product_identity("assembly", "chr2")
    second = _execute(BIN, "assembly", root, "--contigs", "chr1", "--cores", "1", "--memory-limit", "1GiB")
    assert list(second) == ["chr1"] and not second["chr1"]["reused"]
    assert view.product_identity("assembly", "chr2") == key
    status = _execute(BIN, "status", root, "--json")
    assert status["state"] == "complete" and status["stage"] == "assembly"
    assert all(entry["tables_current"] for entry in status["assembly"].values())
    _check_tables(Path(second["chr1"]["output"]).parent, ["chr1"])
    _check_tables(first_dir, ["chr2"])
    gathered = tmp_path/"gathered"
    runs.report(root, gathered, budget=node)
    full = _check_tables(gathered, NAMES)
    resumed = runs.assembly(root, budget=node)
    assert _check_tables(root, NAMES) == full  # identical saved summaries
    assert all(r["reused"] for r in resumed.values())
    with pytest.raises(ValueError, match="feedback"):
        runs.assembly(root, budget=node, feedback_rounds=2)
    assert view.product_identity("assembly", "chr2") == key


def test_concurrent_terminal_shards_keep_outputs_and_gather_in_input_order(complete, node, tmp_path):
    root = tmp_path / "together"
    runs.copy_run(complete, root, through="discovery", budget=node)

    def fit(name):
        return runs.assembly(root, budget=node, contigs=[name], feedback_rounds=0, timeout_s=30)

    with ThreadPoolExecutor(2) as pool:
        replies = list(pool.map(fit, reversed(NAMES), timeout=60))
    assert [list(reply) for reply in replies] == [["chr1"], ["chr2"]]
    for name, receipt in zip(reversed(NAMES), replies, strict=True):
        _check_tables(Path(receipt[name]["output"]).parent, [name])
    assert not (root/"assembly"/"assembly_summary.json").exists()
    gathered = tmp_path/"ordered"
    runs.report(root, gathered, budget=node)
    _check_tables(gathered, NAMES)
    status = runs.status(root)
    assert status["state"] == "complete"
    assert all(row["tables_current"] for row in status["assembly"].values())


def test_shard_visits_only_requested_products_and_reuses_joint_decision(complete, node, tmp_path, monkeypatch):
    from haploom import family_stage, observation_report, path_report, quality_store

    root = tmp_path/"staged"
    runs.copy_run(complete, root, through="discovery", budget=node)
    # A copy must first reopen its own family payload under the shared claim.
    full = runs.run(root, budget=node, stop_after="relatedness")
    reads, encoded, assessed, decoded = [], [], [], []
    tile, archive = observation_report._tile, path_report._archive
    read, joint = quality_store.read_payload, family_stage._read

    def observe(reader, i, *args):
        reads.append((reader.contig, i))
        return tile(reader, i, *args)

    def write(folder, name, *args):
        encoded.append(name)
        return archive(folder, name, *args)

    def assessment(product, **kw):
        assessed.append(product.parent.name)
        return read(product, **kw)

    def families(*args, **kwargs):
        decoded.append(1)
        return joint(*args, **kwargs)

    monkeypatch.setattr(observation_report, "_tile", observe)
    monkeypatch.setattr(path_report, "_archive", write)
    monkeypatch.setattr(quality_store, "read_payload", assessment)
    monkeypatch.setattr(family_stage, "_read", families)
    for name in NAMES:
        # Physical tiles can straddle a filter boundary or a worker cut.
        # Verify one visit per actual tile, irrespective of scheduling order.
        with runs.observations(root, name, budget=node) as saved:
            expected_tiles = [(name, i) for i in range(saved.tile_count)]
        reads.clear()
        result = runs.run(root, stop_after="assembly", contigs=[name], feedback_rounds=0, budget=node)
        assert sorted(reads) == expected_tiles
        assert result["contigs"] == [name] and list(result["quality"]) == [name]
        assert result["relatedness"]["contigs"] == NAMES
        # Tiny rounding differences are immaterial in cM per megabase.
        np.testing.assert_allclose(result["relatedness"]["working_rate_cm_per_mb"],
                                   full["relatedness"]["working_rate_cm_per_mb"], rtol=1.e-9, atol=1.e-9)
        assert result["assembly_summary"]["n_contigs"] == 1
        expected = Path(result["quality"][name]["output"]).name
        assert set(assessed) == {expected}
        assessed.clear()
    assert encoded == NAMES and not decoded

    # A cached rate does not excuse an incompatible pilot or an altered family.
    with pytest.raises(ValueError, match="different evidence, pilot or settings"):
        runs.assembly(root, contigs=["chr2"], budget=node, outlier_rate=.02)
    reads.clear()
    again = runs.assembly(root, contigs=["chr1"], budget=node)
    assert again["chr1"]["reused"] and encoded == NAMES and sorted(reads) == expected_tiles
    assert not decoded
    product = Path(full["relatedness"]["checkpoint"])
    product.write_bytes(b"truncated checkpoint")
    with pytest.raises(ValueError, match="checkpoint"):
        runs.assembly(root, contigs=["chr2"], budget=node)


def test_damaged_sibling_is_detected_at_its_shard_and_the_gather(complete, node, tmp_path):
    root = tmp_path/"sibling"
    runs.copy_run(complete, root, through="assembly", budget=node)
    home = runs._location(root)
    ad, key = runs._product(home, runs._state(home), "chr1")
    with records.observation_reader(ad, key) as reader:
        offset = int(reader._data()[0][-1][0])
    with ad.open("r+b") as stream:
        stream.seek(offset)
        byte = stream.read(1)[0]
        stream.seek(offset)
        stream.write(bytes([byte ^ 1]))
    assert runs.assembly(root, contigs=["chr2"], budget=node)["chr2"]["reused"]
    with pytest.raises(ValueError, match="damaged checkpoint"):
        runs.assembly(root, contigs=["chr1"], budget=node)
    with pytest.raises(ValueError, match="damaged checkpoint"):
        runs.report(root, tmp_path/"all", budget=node)


def test_report_reselection_repair_and_unrelated_files(complete, node, tmp_path):
    destination = tmp_path / "report"
    folder = destination / "assembly"

    def select(names):
        selected = runs.report(complete, destination, stage="assembly", contigs=names, budget=node)
        assert list(selected["assembly"]) == names
        selection = json.loads((destination/"output_selection.json").read_text())
        assert list(selection["assembly"]) == names
        return _check_tables(destination, names)

    select(["chr1"])
    full = select(NAMES)
    omitted = folder / full["contigs"][0]["archive"]
    note = folder / "notes.txt"
    note.write_text("keep this note")
    select(["chr1"])
    assert omitted.is_file()
    select(NAMES)
    assert note.read_text() == "keep this note"
    kept = runs._stamp(omitted)
    segments = folder / "assembly_segments.tsv"
    intact = segments.read_bytes()
    segments.write_bytes(intact + b"interrupted row")
    select(NAMES)
    assert segments.read_bytes() == intact and runs._stamp(omitted) == kept


def test_report_interrupted_after_growing_the_archive_set(complete, node, tmp_path, monkeypatch):
    destination = tmp_path / "report"
    folder = destination / "assembly"
    runs.report(complete, destination, stage="assembly", contigs=["chr2"], budget=node)
    publish = runs._publish

    def interrupt(path, content):
        if path == folder/"tables.json" and content.get("key") and len(list(folder.glob("*.npz"))) == 2:
            raise OSError("interrupted final receipt")
        publish(path, content)

    with monkeypatch.context() as patch:
        patch.setattr(runs, "_publish", interrupt)
        with pytest.raises(OSError, match="final receipt"):
            runs.report(complete, destination, stage="assembly", budget=node)
    selection = json.loads((destination/"output_selection.json").read_text())
    assert "assembly" not in selection
    runs.report(complete, destination, stage="assembly", budget=node)
    _check_tables(destination, NAMES)


def test_report_lock_and_unknown_destination_file(complete, node, tmp_path):
    target = tmp_path / "tables"
    folder = target / "assembly"
    folder.mkdir(parents=True)
    with runs._exclusive(folder, 1):
        with pytest.raises(TimeoutError, match="writer"):
            runs.report(complete, target, stage="assembly", budget=node, timeout_s=.1)
    assert node.snapshot().cpus == 0
    runs.report(complete, target, stage="assembly", budget=node)
    _check_tables(target, NAMES)
    clash = tmp_path/"occupied"/"assembly"/"assembly_counts.tsv"
    clash.parent.mkdir(parents=True)
    clash.write_text("unrelated")
    with pytest.raises(FileExistsError, match="unowned"):
        runs.report(complete, clash.parent.parent, stage="assembly", budget=node)
    assert clash.read_text() == "unrelated"


def test_copy_completed_shard_and_repair_only_the_damaged_report(complete, node, tmp_path):
    copied = tmp_path / "copied"
    receipt = runs.copy_run(complete, copied, through="assembly", contigs=["chr2"], budget=node)
    assert receipt["assembly"] == receipt["discovery"] == ["chr2"]
    assert receipt["dependencies"] == ["chr1"]
    open_copy = api.open_results(copied, budget=node)
    original = api.open_results(complete, budget=node)
    key = original.product_identity("assembly", "chr2")
    assert open_copy.product_identity("assembly", "chr2") == key
    assert not open_copy.stage_present("assembly", "chr1")
    assert not open_copy.status()["assembly"]["chr2"]["tables_current"]
    first = runs.assembly(copied, budget=node)
    assert first["chr2"]["reused"] and not first["chr1"]["reused"]
    assert open_copy.product_identity("assembly", "chr1") == original.product_identity("assembly", "chr1")
    doc = _check_tables(copied, NAMES)
    folder = copied / "assembly"
    retained = folder / doc["contigs"][0]["archive"]
    damaged = folder / doc["contigs"][1]["archive"]
    stamp = runs._stamp(retained)
    damaged.write_bytes(b"short")
    stale = open_copy.status(contigs=["chr2"])["assembly"]["chr2"]
    assert stale["complete"] and not stale["tables_current"]  # shared publication
    assert runs.assembly(copied, contigs=["chr2"], budget=node)["chr2"]["reused"]
    assert damaged.read_bytes() == b"short"  # repairing this shard leaves siblings alone
    current = open_copy.status()["assembly"]
    assert current["chr2"]["tables_current"] and not current["chr1"]["tables_current"]
    assert all(row["reused"] for row in runs.assembly(copied, budget=node).values())
    assert runs._stamp(retained) == stamp
    with np.load(damaged, allow_pickle=False) as archive:
        assert str(archive["contig"]) == "chr1"
    assert all(r["tables_current"] for r in open_copy.status()["assembly"].values())


def test_copy_unfinished_prefix_then_resume_at_smaller_grant(complete, node, tmp_path, monkeypatch):
    source, copied = tmp_path/"interrupted", tmp_path/"restart"
    runs.copy_run(complete, source, through="discovery", budget=node)
    append = path_store._Writer.append

    def interrupt(writer, component):
        append(writer, component)
        raise RuntimeError("stop after committing an island")

    with monkeypatch.context() as patch:
        patch.setattr(path_store._Writer, "append", interrupt)
        with pytest.raises(RuntimeError, match="committing an island"):
            runs.assembly(source, contigs=["chr2"], budget=node, feedback_rounds=0)
    interrupted = api.open_results(source, budget=node)
    status = interrupted.status()["assembly"]["chr2"]
    assert status["state"] == "partial" and status["components"] == 1
    assert interrupted.product_identity("assembly", "chr2") is None
    with pytest.raises(ValueError, match="incomplete"):
        with interrupted.assembly("chr2", flags_only=True):
            pytest.fail("opened a partial flag stream")
    with pytest.raises(ValueError, match="incomplete"):
        runs.report(source, tmp_path/"tables", stage="assembly", contigs=["chr2"], budget=node)
    receipt = runs.copy_run(source, copied, contigs=["chr2"], budget=node)
    assert receipt["through"] == "assembly" and receipt["assembly"] == ["chr2"]
    smaller = NodeBudget.application(1, "1GiB")
    view = api.open_results(copied, budget=smaller)
    assert view.record_bytes("assembly", "chr2") == status["bytes"]
    resumed = runs.assembly(copied, contigs=["chr2"], budget=smaller)
    assert not resumed["chr2"]["reused"] and resumed["chr2"]["components_reused"] == 1
    assert interrupted.status()["assembly"]["chr2"] == status
    with api.open_results(complete, budget=node).assembly("chr2") as expected, view.assembly("chr2") as result:
        for left, right in zip(expected.components, result.components, strict=True):
            np.testing.assert_array_equal(left.paths, right.paths)
            np.testing.assert_array_equal(left.calls, right.calls)
            # Independent reduction order after the changed grant can
            # move posterior probabilities far below report precision.
            np.testing.assert_allclose(left.alt_probability, right.alt_probability, rtol=1e-9, atol=1e-10)
    assert smaller.snapshot().cpus == 0


def test_excluded_manual_assembly_uses_its_own_report(complete, node, tmp_path):
    root = tmp_path / "selection"
    runs.copy_run(complete, root, through="discovery", budget=node)
    first = runs.run(root, stop_after="assembly", exclude=["chr1"], feedback_rounds=0, budget=node)
    assert first["included"] == ["chr2"] and list(first["assembly"]) == ["chr2"]
    _check_tables(root, ["chr2"])
    ties = runs._stamp(root/"ties"/"summary.json")
    summary = runs._stamp(root/"assembly"/"assembly_summary.json")
    shard = runs.assembly(root, contigs=["chr1"], budget=node)
    other = Path(shard["chr1"]["output"])
    assert other.parent == root/"assembly"/"excluded"
    entries = json.loads((other/"assembly_summary.json").read_text())["contigs"]
    assert [r["contig"] for r in entries] == ["chr1"]
    assert runs._stamp(root/"ties"/"summary.json") == ties
    assert runs._stamp(root/"assembly"/"assembly_summary.json") == summary
    view = api.open_results(root, budget=node)
    assert view.stage_present("assembly") and view.stage_present("assembly", "chr1")
    assert view.status()["assembly"]["chr1"]["tables_current"]


@pytest.fixture
def products(complete, node, tmp_path):
    """Faults below are confined to each test's own disposable run."""
    directory = tmp_path/"study"
    runs.copy_run(complete, directory, through="assembly", budget=node)
    view = api.open_results(directory, budget=node)
    home = view.checkpoint_root
    state = runs._state(home)
    return view, {c: path_store.path(home, state, c) for c in NAMES}


def test_managed_ties_use_the_current_selection_under_the_producer_claim(products, node, monkeypatch):
    view, _ = products
    root = view.directory
    runs.assembly(root, budget=node)
    full = _check_tables(root, NAMES)
    family = runs._read(root/"ties"/"summary.json")["stages"]["relatedness"]

    # An init command can also change the persistent exclusions. It must
    # observe the same live writer as a competing assembly invocation.
    with (view.checkpoint_root/"layout.json").open("rb") as writer:
        runs._lock(writer, shared=True)
        with pytest.raises(ValueError, match="writer is active"):
            runs.run(root, stop_after="init", exclude=["chr1"], budget=node)
    assert view.status()["included"] == NAMES

    def check(target, name):
        stages = runs._read(target/"ties"/"summary.json")["stages"]
        assert stages["relatedness"] == family  # unchanged saved family denominator
        row = next(r for r in full["contigs"] if r["contig"] == name)
        assert stages["assembly"] == {k: row[k] for k in full["totals"]}  # same stored scalars
        with (target/"ties"/"decisions.tsv").open(newline="") as stream:
            rows = csv.DictReader(stream, dialect="excel-tab")
            assert [r["contig"] for r in rows if r["stage"] == "assembly"] == [name, ""]

    # The earlier stop only reads the cumulative assembly. Challenge the
    # producer claim at the receipt and at both data reads, without sleeps.
    opened = set()
    original = Path.open

    def probe(path, *args, **kwargs):
        if path.parent == root/"assembly":
            opened.add(path.name)
            with pytest.raises(BlockingIOError):
                with runs._exclusive(path.parent):
                    pass
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", probe)
        selected = runs.run(root, stop_after="discovery", exclude=["chr1"], budget=node)
    assert {"tables.json", "assembly_summary.json", "assembly_counts.tsv"} <= opened
    check(Path(selected["output"]), "chr2")
    check(root, "chr2")
    runs.run(root, stop_after="quality", exclude=[], budget=node)
    _check_tables(root, NAMES)
    subset = runs.run(root, stop_after="quality", contigs=["chr1"], budget=node)
    check(Path(subset["output"]), "chr1")
    _check_tables(root, NAMES)


def test_earlier_stop_rejects_unfinished_or_damaged_assembly_tables(products, node, monkeypatch):
    view, _ = products
    root = view.directory
    folder = root/"assembly"
    publish = runs._publish

    def interrupt(path, data):
        if path == folder/"tables.json" and data.get("key"):
            raise OSError("interrupted final receipt")
        publish(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(runs, "_publish", interrupt)
        with pytest.raises(OSError, match="final receipt"):
            runs.assembly(root, budget=node)
    with pytest.raises(ValueError, match="incomplete assembly tables"):
        runs.run(root, stop_after="quality", budget=node)
    runs.assembly(root, budget=node)
    _check_tables(root, NAMES)
    with (folder/"assembly_counts.tsv").open("a") as stream:
        stream.write("truncated row\n")
    with pytest.raises(ValueError, match="stale assembly tables"):
        runs.run(root, stop_after="quality", contigs=["chr2"], budget=node)


def test_first_assembly_commit_is_independent_of_later_index_damage(complete, node, tmp_path, monkeypatch):
    root = tmp_path/"fresh"
    runs.copy_run(complete, root, through="discovery", budget=node)
    view = api.open_results(root, budget=node)
    home = view.checkpoint_root
    path = path_store.path(home, runs._state(home), "chr2")
    publish = records._publish

    def stop_before_binding(file, start, metadata):
        # The assembly writer publishes its binding as a single string.
        if start == 0 and isinstance(metadata, str) and path.is_file():
            raise OSError("before first commit")
        publish(file, start, metadata)

    def fit():
        runs.assembly(root, contigs=["chr2"], budget=node, feedback_rounds=0)

    with monkeypatch.context() as patch:
        patch.setattr(records, "_publish", stop_before_binding)
        with pytest.raises(OSError, match="before first commit"):
            fit()
    pending = view.status()
    assert "assembly" not in pending["code"]
    assert pending["assembly"]["chr2"]["state"] == "partial"
    assert pending["assembly"]["chr2"]["bytes"] == 0
    fit()
    assert "pending_assembly" in runs._read(home/"run.json")
    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        last = stream.read(1)[0]
        stream.seek(-1, 2)
        stream.write(bytes([last ^ 1]))
    damaged = runs._stamp(path)
    assert view.status()["assembly"]["chr2"]["state"] == "error"
    with pytest.raises(ValueError, match="damaged checkpoint"):
        with view.assembly("chr2"):
            pytest.fail("opened a damaged committed index")
    assert view.status(contigs=["chr1"])["state"] == "complete"
    with view.discovery("chr1") as panels:
        assert panels.blocks
    rescue = runs.copy_run(root, tmp_path/"rescue", through="discovery", budget=node)
    assert rescue["discovery"] == NAMES and not rescue["assembly"]
    assert runs._stamp(path) == damaged


@pytest.mark.parametrize("parent", ["partial", "missing"])
def test_assembly_requires_complete_local_dictionary(products, node, tmp_path, parent):
    from haploom import local_stage, local_store

    view, _ = products
    home = view.checkpoint_root
    path = local_stage._path(home, runs._state(home), "chr2")/"panels"
    if parent == "partial":
        # A valid prefix with every selected block, just before calibration.
        with path.open("r+b") as stream:
            frames = list(records._frames(stream, local_store._VERSION))
            stream.truncate(frames[-2][0])
    else:
        path.rename(tmp_path/"offline")
    status = view.status()
    assert status["discovery"]["chr2"]["state"] == parent
    assert status["assembly"]["chr2"]["state"] == "error"
    assert status["assembly"]["chr1"]["complete"]
    for flags in (False, True):
        with pytest.raises(ValueError, match="complete local panels"):
            with view.assembly("chr2", flags_only=flags):
                pytest.fail("opened an assembly without its local dictionary")
    with pytest.raises(ValueError, match="complete local panels"):
        runs.report(view.directory, tmp_path/"tables", stage="assembly", budget=node)
    assert not (tmp_path/"tables"/"assembly"/"assembly_summary.json").exists()
    with pytest.raises(ValueError, match="complete local panels"):
        runs.copy_run(view.directory, tmp_path/"bad", through="assembly", budget=node)
    assert not (tmp_path/"bad").exists()
    runs.copy_run(view.directory, tmp_path/"earlier", through="discovery", budget=node)
    assert runs.status(tmp_path/"earlier")["discovery"]["chr2"]["state"] == parent


def test_other_contig_binding_is_isolated_and_cannot_publish(products, node, tmp_path):
    view, paths = products
    correct = view.product_identity("assembly", "chr1")
    assert correct and correct != view.product_identity("assembly", "chr2")
    paths["chr2"].write_bytes(paths["chr1"].read_bytes())
    before = {name: runs._stamp(path) for name, path in paths.items()}
    status = view.status()
    assert status["state"] == status["assembly"]["chr2"]["state"] == "error"
    assert view.product_identity("assembly", "chr2") is None
    assert not view.stage_present("assembly", "chr2")
    assert view.status(contigs=["chr1"])["state"] == "complete"
    assert view.product_identity("assembly", "chr1") == correct
    with view.assembly("chr1") as good:
        assert len(good.components) == status["assembly"]["chr1"]["components"]
    for flags in (False, True):
        with pytest.raises(ValueError, match="different fit"):
            with view.assembly("chr2", flags_only=flags):
                pytest.fail("opened the wrong chromosome")
    with pytest.raises(ValueError, match="different fit"):
        runs.copy_run(view.directory, tmp_path/"wrong", through="assembly", budget=node)
    with pytest.raises(ValueError, match="different fit"):
        runs.report(view.directory, tmp_path/"tables", stage="assembly", budget=node)
    assert not (tmp_path/"wrong"/"storage.json").exists()
    assert not (tmp_path/"tables"/"assembly"/"assembly_summary.json").exists()
    assert before == {name: runs._stamp(path) for name, path in paths.items()}


@pytest.mark.parametrize("damaged", [False, True])
def test_pending_tail_after_an_island_and_a_damaged_committed_index(products, node, tmp_path, damaged):
    view, paths = products
    path = paths["chr2"]
    key = view.product_identity("assembly", "chr2")
    # Preserve the actual binding and first committed component. Simulate
    # a crash after the writer started but before it sealed the next frame.
    with path.open("r+b") as file:
        frames = list(records._frames(file, path_store._VERSION))
        end, _ = frames[1]
        if damaged:
            file.seek(end-1)
            last = file.read(1)[0]
            file.seek(end-1)
            file.write(bytes([last ^ 1]))
        file.seek(end)
        records._begin(file, path_store._VERSION)
        file.write(b"partial output" * 64)
        file.truncate()
    interrupted = path.read_bytes()
    if damaged:
        assert view.status()["assembly"]["chr2"]["state"] == "error"
        with pytest.raises(ValueError, match="damaged checkpoint"):
            runs.assembly(view.directory, contigs=["chr2"], budget=node)
        assert path.read_bytes() == interrupted
        return

    partial = view.status()["assembly"]["chr2"]
    assert partial["state"] == "partial" and partial["bytes"] == end
    runs.copy_run(view.directory, tmp_path/"prefix", through="assembly", contigs=["chr2"], budget=node)
    prefix = api.open_results(tmp_path/"prefix")
    assert prefix.record_bytes("assembly", "chr2") == end
    assert path.read_bytes() == interrupted
    receipt = runs.assembly(view.directory, contigs=["chr2"], budget=node)["chr2"]
    assert receipt["components_reused"] == 1
    assert view.product_identity("assembly", "chr2") == key
    assert path.read_bytes()[:end] == interrupted[:end]
    assert path.stat().st_size == view.record_bytes("assembly", "chr2") < len(interrupted)


@pytest.mark.parametrize("rounds", [1, 2, "auto"])
def test_explicit_feedback_is_bound_across_public_resume_and_report(complete, node, tmp_path, rounds):
    directory = tmp_path/"feedback"
    runs.copy_run(complete, directory, through="discovery", budget=node)
    # One fresh interpreter exercises the public in-process route for the
    # initial choice, implicit continuation and rejected incompatible fit.
    script = """
import json, sys
sys.path.insert(0, sys.argv[1])
import haploom
def fit(rounds):
    return haploom.run(sys.argv[2], cores=1, memory_limit="1GiB", in_process=True,
                       stop_after="assembly", contigs=["chr2"], feedback_rounds=rounds)["assembly"]["chr2"]
first = fit(json.loads(sys.argv[3]))
view = haploom.open_results(sys.argv[2])
key = view.product_identity("assembly", "chr2")
second = fit(None)
try:
    fit(0)
except ValueError as e:
    assert "feedback" in str(e)
else:
    raise AssertionError("changed feedback setting was accepted")
print(json.dumps([first["reused"], second["reused"], key]))
"""
    first, second, key = _execute(sys.executable, "-P", "-c", script, ROOT, directory, json.dumps(rounds))
    assert not first and second
    view = api.open_results(directory, budget=node)
    state = runs._state(view.checkpoint_root)
    assert state["assembly_options"]["feedback_rounds"] == (2 if rounds == "auto" else rounds)
    if rounds == "auto":
        assert runs._assembly_options(saved=state["assembly_options"], feedback_rounds=2) == state["assembly_options"]
    assert key and view.product_identity("assembly", "chr2") == key
    saved = path_store.path(view.checkpoint_root, state, "chr2")
    before = runs._stamp(saved)
    with view.assembly("chr2") as result:
        events = [e for e in result.components[0].history if e["operation"] == "selection"]
        assert 1 <= len(events) <= (2 if rounds == "auto" else rounds)
    target = tmp_path/"tables"
    runs.report(directory, target, stage="assembly", contigs=["chr2"], budget=node)
    _check_tables(target, ["chr2"])
    with (target/"assembly"/"assembly_search.tsv").open(newline="") as stream:
        rows = csv.DictReader(stream, dialect="excel-tab")
        assert sum(r["operation"] == "selection" for r in rows) == len(events)
    assert runs._stamp(saved) == before


def test_interrupted_component_copy_and_progress_loss(complete, node, tmp_path, monkeypatch):
    from haploom import chromosome, path_search

    source = tmp_path/"during"
    runs.copy_run(complete, source, through="discovery", budget=node)
    expected = []

    def before_commit(writer, component):
        expected.append(component)
        raise InterruptedError("before component commit")

    with monkeypatch.context() as patch:
        patch.setattr(path_store._Writer, "append", before_commit)
        with pytest.raises(InterruptedError, match="before component"):
            runs.assembly(source, contigs=["chr2"], budget=node, feedback_rounds=2, progress_minutes=0)
    original, = expected
    rounds = sum(row["operation"] == "selection" for row in original.history)
    partial = runs.status(source)["assembly"]["chr2"]
    assert partial["components"] == 0 and partial["progress_bytes"] > 0
    with pytest.raises(ValueError, match="feedback"):
        runs.assembly(source, contigs=["chr2"], budget=node, feedback_rounds=0)

    smaller = NodeBudget.application(1, "1GiB")
    select, reconstruct = chromosome._reselect, path_search.reconstruct
    attempts = []

    def counted(function):
        def call(*args, **kwargs):
            attempts.append(function)
            return function(*args, **kwargs)
        return call

    monkeypatch.setattr(chromosome, "_reselect", counted(select))
    monkeypatch.setattr(path_search, "reconstruct", counted(reconstruct))
    for lost in (0, 1, 2):
        copied = tmp_path/f"recover-{lost}"
        runs.copy_run(source, copied, budget=node)
        home = runs._location(copied)
        path = path_store.path(home, runs._state(home), "chr2")
        slots = list(path_store.pending(path))
        assert len(slots) == 2
        for slot in slots[:lost]:
            with slot.open("r+b") as file:
                file.truncate(12)

        def resume():
            return runs.assembly(copied, contigs=["chr2"], budget=smaller, progress_minutes=0)["chr2"]

        if lost == 1:
            # Interrupt again after recovering the older fit. Saving the
            # new winner must preserve that generation, even on a second
            # loss during the subsequent release.
            previous = runs._stamp(slots[1])
            with monkeypatch.context() as patch:
                patch.setattr(path_store._Writer, "append", before_commit)
                with pytest.warns(UserWarning, match="Ignoring unusable assembly progress"):
                    with pytest.raises(InterruptedError, match="before component"):
                        resume()
            assert runs._stamp(slots[1]) == previous
            with slots[0].open("r+b") as file:
                # Preserve a complete header and index but spoil a data chunk.
                first = len(records._PAYLOAD) + 1 + records._HEADER.size + records._CRC.size
                file.seek(first)
                value, = file.read(1)
                file.seek(first)
                file.write(bytes([value ^ 1]))
        attempts.clear()
        if lost:
            with pytest.warns(UserWarning, match="assembly progress|Restarting assembly component"):
                result = resume()
        else:
            result = resume()
        assert result["feedback_reused"] == (0 if lost == 2 else rounds)
        assert result["panels_reused"] == int(lost == 0)
        assert attempts == ([select]*rounds if lost == 2 else []) + ([reconstruct] if lost else [])
        assert not path_store.pending(path)
        saved, = path_store.read(path).components
        for field in ("paths", "calls", "origin", "withheld"):
            np.testing.assert_array_equal(getattr(saved, field), getattr(original, field))
        assert saved.breaks == original.breaks and saved.identity_flags == original.identity_flags
        # A different grant can change the summation order below reporting precision.
        np.testing.assert_allclose(saved.alt_probability, original.alt_probability, rtol=1e-9, atol=1e-10)
        attempts.clear()
        assert resume()["reused"] and not attempts
        assert smaller.snapshot().cpus == 0
    assert runs.status(source)["assembly"]["chr2"] == partial


def test_all_dependent_reports_require_a_complete_family_fit(tmp_path, node):
    root = tmp_path/"early"
    runs.run(SOURCE, output=root, budget=node, stop_after="quality")
    for stage in ("relatedness", "discovery", "assembly"):
        with pytest.raises(ValueError, match="complete family fit"):
            runs.report(root, tmp_path/stage, stage=stage, budget=node)
        assert not (tmp_path/stage).exists()


def test_light_and_full_open_validate_the_family_axis(complete, node, monkeypatch):
    from haploom import family_stage

    check = family_stage._check_key
    seen = []

    def verify(saved, expected):
        check(saved, expected)
        seen.append(saved)

    monkeypatch.setattr(family_stage, "_check_key", verify)
    view = api.open_results(complete, budget=node)
    for flags in (True, False):
        seen.clear()
        with view.assembly(NAMES[0], flags_only=flags):
            assert len(seen) == 1
