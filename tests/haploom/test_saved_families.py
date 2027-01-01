"""One family product across automatic, scattered and archived execution."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from haploom import __version__, api, family_stage, records, runs
from haploom.resources import NodeBudget

BASE = Path(__file__).resolve().parents[2]
SOURCE = BASE / "docs/examples/observed.toml"
BIN = BASE / "bin/haploom"
PILOT = .0199


def _job(tmp_path, name="fit"):
    root = tmp_path/name
    node = NodeBudget.application(2, "2GiB")
    result = runs.run(SOURCE, output=root, budget=node, exclude=["chr1"],
                      stop_after="relatedness", outlier_rate=PILOT)
    return root, node, result


def _stamps(root):
    return {p.relative_to(root): runs._stamp(p) for p in root.rglob("*") if p.is_file()}


def test_cli_and_api_stop_before_discovery(tmp_path):
    version = subprocess.run([BIN, "--version"], capture_output=True, text=True, timeout=30, check=True)
    assert __version__ in version.stdout
    absent = subprocess.run([BIN, "simulation-status", tmp_path/"absent"], capture_output=True, timeout=30)
    assert absent.returncode == 3 and b"Traceback" not in absent.stderr
    direct = tmp_path/"automatic"
    with pytest.raises(ValueError, match="outlier"):
        runs.run(SOURCE, output=direct, stop_after="relatedness", outlier_rate=1.1)
    assert not direct.exists()
    result = api.run(SOURCE, output=direct, stop_after="relatedness", outlier_rate=PILOT,
                     exclude=["chr1"], profile=True, cores=2, memory_limit="2GiB")
    summary = runs.status(direct)
    assert result["stage"] == "relatedness" and result["state"] == "complete"
    assert result["included"] == ["chr2"] and result["relatedness"]["contigs"] == ["chr2", "chr1"]
    assert summary["relatedness"]["tables_current"]
    assert all(row["tables_current"] for row in summary["quality"].values())
    assert summary["latest"]["stages"]["quality"]["events"] == 2
    assert summary["latest"]["stages"]["relatedness"]["states"]["complete"] == 1
    scattered = tmp_path/"scattered"
    runs.run(SOURCE, output=scattered, cores=2, stop_after="init", exclude=["chr1"])
    for name in ("chr1", "chr2"):
        runs.run(scattered, stop_after="evidence", contigs=[name], cores=1)
    opts = [BIN, "relatedness", scattered, "--outlier-rate", str(PILOT), "--cores", "1", "--profile"]
    result = json.loads(subprocess.run(opts, text=True, capture_output=True, timeout=60, check=True).stdout)
    assert not result["reused"]
    assert runs.status(scattered)["latest"]["stages"]["relatedness"]["events"] == 1
    with family_stage.families(direct) as x, family_stage.families(scattered) as y:
        assert x.contigs == y.contigs and x.samples == y.samples
        for key in ("family_of", "parents", "half_sib"):
            np.testing.assert_array_equal(getattr(x, key), getattr(y, key))
        # Ignore sub-decision reduction noise, retain errors affecting support.
        for key in ("support", "parent_support", "half_sib_gain", "score"):
            np.testing.assert_allclose(getattr(x, key), getattr(y, key), rtol=1.e-8, atol=1.e-8)


def test_archived_reports_only_and_cheap_status(tmp_path, monkeypatch):
    root, node, result = _job(tmp_path)
    home = root/"checkpoints"
    target = tmp_path/"render"
    source = Path(result["relatedness"]["output"])
    for p in (home/"input").iterdir():
        if p.name != "inference.toml":
            p.rename(tmp_path/p.name)
    before = _stamps(root)
    answer = runs.report(home, target, budget=node)
    assert list(answer["quality"]["contigs"]) == ["chr2"]
    assert answer["relatedness"]["contigs"] == ["chr2", "chr1"]
    for p in source.iterdir():
        if p.name != "tables.json":
            assert p.read_bytes() == (target/"relatedness"/p.name).read_bytes()
    assert (target/"quality/flagged_libraries.tsv").is_file()
    files = _stamps(target)
    (target/"relatedness/members.tsv").write_text("truncated")
    again = runs.report(home, target, budget=node, stage="relatedness")
    assert again["relatedness"]["rendered"]
    changed = {p for p, stamp in _stamps(target).items() if stamp != files[p]}
    assert changed == {Path("relatedness/members.tsv"), Path("relatedness/tables.json")}
    assert _stamps(root) == before
    assert node.snapshot().cpus == 0
    def no_decode(*args, **kwargs):
        pytest.fail("status decoded a checkpoint array")

    monkeypatch.setattr(records, "read_payload", no_decode)
    accessible = runs.status(root, checkpoints=home)
    assert accessible["relatedness"]["tables_current"]
    (source/"members.tsv").write_text("changed")
    assert not runs.status(root)["relatedness"]["tables_current"]
    path = Path(result["relatedness"]["checkpoint"])
    path.write_bytes(path.read_bytes()[:-1])
    info = runs.status(root)
    assert info["relatedness"]["state"] == "error" and info["assessed"] == ["chr2", "chr1"]


@pytest.mark.parametrize("stage", ["quality", "relatedness"])
def test_scoped_code_change_requires_explicit_reuse(tmp_path, monkeypatch, stage):
    root, node, result = _job(tmp_path)
    original = runs._current_code
    monkeypatch.setattr(runs, "_current_code", lambda frozen: original(frozen) | {stage: "new"})
    before = _stamps(root)
    assert runs.status(root)["relatedness"]["state"] == "error"
    assert bool(runs.status(root)["assessed"]) == (stage == "relatedness")
    report = tmp_path/"render"
    with pytest.raises(ValueError, match=stage+" code changed"):
        runs.report(root, report, budget=node)
    # Earlier products remain usable. An explicit report pin is read-only.
    runs.report(root, report, budget=node, stage="evidence")
    with pytest.warns(UserWarning, match="equivalence"):
        runs.report(root, report, budget=node, reuse_records=[stage])
    assert _stamps(root) == before
    opts = dict(budget=node, stop_after="relatedness", outlier_rate=PILOT)
    with pytest.warns(UserWarning, match="equivalence"):
        replay = runs.run(root, reuse_records=[stage], **opts)
        assert replay["relatedness"]["reused"]
        assert replay["relatedness"]["checkpoint"] == result["relatedness"]["checkpoint"]
        assert runs.status(root)["reuse"] == [stage]
        with pytest.raises(ValueError, match="pilot"):
            runs.run(root, budget=node, stop_after="relatedness", outlier_rate=.01)
    assert node.snapshot().cpus == 0


def test_only_one_family_publisher(tmp_path):
    root = tmp_path/"joint"
    node = NodeBudget.application(3, "2GiB")
    runs.run(SOURCE, output=root, budget=node)

    def fit():
        return family_stage.relatedness(root, budget=node, outlier=PILOT, timeout_s=15)

    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(fit) for _ in range(2)]
        results = [job.result(timeout=45) for job in jobs]
    assert sum(row["reused"] for row in results) == sum(row["rendered"] for row in results) == 1
    assert runs.status(root)["relatedness"]["tables_current"]
    assert node.snapshot().cpus == 0


def test_active_selection_grows_without_globbing_old_folders(tmp_path):
    root, target = tmp_path/"run", tmp_path/"reports"
    budget = NodeBudget.application(2, "2GiB")
    runs.run(SOURCE, output=root, budget=budget, contigs=["chr2"], stop_after="evidence")
    runs.report(root, target, budget=budget)
    receipt = target / "output_selection.json"
    assert json.loads(receipt.read_text())["evidence"] == ["chr2"]
    runs.run(root, budget=budget, stop_after="relatedness", outlier_rate=PILOT)
    runs.report(root, target, budget=budget)
    active = json.loads(receipt.read_text())
    assert list(active["quality"]) == active["evidence"] == ["chr2", "chr1"]
    assert all((target/"quality"/stem/"summary.tsv").exists() for stem in active["quality"].values())
    omitted = target / "quality" / active["quality"]["chr2"]
    (omitted / "notes.txt").write_text("keep the exclusion rationale")
    before = _stamps(omitted)
    runs.report(root, target, budget=budget, contigs=["chr1"])
    active = json.loads(receipt.read_text())
    assert list(active["quality"]) == active["evidence"] == ["chr1"]
    assert active["relatedness"] == ["chr2", "chr1"]
    assert _stamps(omitted) == before
    # A wider selection can reuse those tables without touching the annotation.
    runs.report(root, target, budget=budget)
    assert _stamps(omitted) == before
    assert list(json.loads(receipt.read_text())["quality"]) == ["chr2", "chr1"]
    # An output bound to one public input cannot be mixed with a different run.
    other = tmp_path/"other"
    config = tmp_path/"other.toml"
    config.write_text(f'[input]\nkind="vcf"\nvcf="{SOURCE.with_suffix(".vcf")}"\n')
    runs.run(config, output=other, stop_after="evidence", budget=budget)
    before = _stamps(target)
    with pytest.raises(FileExistsError, match="separate report directory"):
        runs.report(other, target, budget=budget)
    assert _stamps(target) == before


def test_disagreement_of_two_family_partitions_is_separate_from_tie_counts(tmp_path):
    # One five-member family vs a split into 2 and 3 changes 6 of 10 pairs,
    # even when the two fitted objectives differ by several nats.
    doc = dict(samples=10, profiles=5, profile_pairs=10, families=2, search_disagreement_pairs=6, search_margin_nats=4.)
    (tmp_path/"summary.json").write_text(json.dumps(doc))
    rows, tied = runs._tie_rows(None, None, tmp_path, {}, None)
    family = tied["stages"]["relatedness"]
    assert (family["profile_pairs"], family["search_disagreement_pairs"]) == (10, 6)
    assert family["families"] == 2 and family["margin_nats"]["below_one"] == 0
    assert tied["totals"]["decisions"] == tied["totals"]["inside_tie"] == 0
    assert rows[0][7:9] == (None, None)


def test_metadata_only_array_count_and_typed_empty_payload(tmp_path):
    data = np.arange(300_000, dtype=np.int64)
    product = tmp_path/"sealed"
    size = records.write_payload(product, (("family", PILOT), (data, {"thin": data[::3], "empty": data[:0]})))
    key, stored, arrays = records.payload_info(product)
    assert key == ("family", PILOT)  # Exact copies of input configuration.
    assert stored == size and arrays == data.nbytes + data[::3].nbytes


def test_rejected_reuse_cannot_change_next_command(tmp_path):
    root, node, result = _job(tmp_path)
    assert runs.status(root)["reuse"] == []
    args = [BIN, "relatedness", root, "--cores", "1", "--outlier-rate", ".002", "--reuse-records", "all"]
    rejected = subprocess.run(args, capture_output=True, timeout=45)
    assert rejected.returncode == 2 and b"pilot" in rejected.stderr
    assert runs.status(root)["reuse"] == []
    with pytest.warns(UserWarning, match="equivalence"):
        runs.run(root, stop_after="init", reuse_records=["quality"], budget=node)
    invalid = subprocess.run([BIN, "quality", root, "--contigs", "not-a-contig", "--reuse-records", "none"],
                             capture_output=True, timeout=45)
    assert invalid.returncode == 2
    assert runs.status(root)["reuse"] == ["quality"]
    assert Path(result["relatedness"]["checkpoint"]).is_file()


def test_implicit_map_rate_is_frozen_at_initialization(tmp_path, monkeypatch):
    from haploom import observations

    config = tmp_path/"default.toml"
    config.write_text(f'[input]\nkind="vcf"\nvcf="{SOURCE.with_suffix(".vcf")}"\n')
    root = tmp_path/"map"
    node = NodeBudget.application(2, "2GiB")
    runs.run(config, output=root, contigs=["chr2"], stop_after="evidence", budget=node)
    settings = observations.read_inference(root/"checkpoints/input")
    assert settings["genetic_map"]["rate_cm_per_mb"] == 5  # Value recorded from the configured default.
    monkeypatch.setattr(observations, "_WORKING_RATE", 17.)
    runs.run(root, contigs=["chr1"], stop_after="evidence", budget=node)
    for contig in ("chr1", "chr2"):
        with runs.observations(root, contig, budget=node) as reader:
            distance = reader.read("intervals_morgans")
            expected = np.diff(reader.read("positions_bp"))*5.e-8
            np.testing.assert_allclose(distance, expected, atol=1.e-10, rtol=1.e-8)


def test_linear_metadata_allowance_for_a_saved_sparse_fit():
    # Without decoding any arrays, a 10,000-member sparse product
    # needs linear metadata, not a hypothetical dense link table.
    assert family_stage._metadata_bytes(10_000, ["A", "B"]) < 64 << 20


def test_sparse_fit_reuse_and_transfer_charge_stored_links(tmp_path, monkeypatch):
    root, node, result = _job(tmp_path)
    before = Path(result["relatedness"]["checkpoint"])
    key, _, arrays = records.payload_info(before)
    n = result["relatedness"]["samples"]
    names = result["relatedness"]["contigs"]
    expected = family_stage._metadata_bytes(n, names) + 2*arrays
    plans = []
    plan = family_stage.saved_plan

    def capture(client, product, state):
        saved, amount = plan(client, product, state)
        assert saved == key  # Stored revision and unchanged configuration value.
        plans.append(amount)
        return saved, amount

    monkeypatch.setattr(family_stage, "saved_plan", capture)
    assert family_stage.relatedness(root, budget=node, outlier=PILOT)["reused"]
    assert runs.copy_run(root, tmp_path/"second", budget=node)["relatedness"]
    with family_stage.families(root, budget=node) as fit:
        assert len(fit.samples) == n
    assert plans == [expected]*3 and node.snapshot().cpus == 0


def test_excluded_evidence_only_affects_the_configured_gather(tmp_path):
    root, node, original = _job(tmp_path)
    config = tmp_path/"changed.toml"
    source = SOURCE.with_suffix(".vcf")
    data = source.read_text().splitlines()
    # Keep the same marker axes and alleles. Clear depth on the excluded contig.
    for i, line in enumerate(data):
        if line.startswith("chr1\t"):
            data[i] = "\t".join([*line.split("\t")[:8], "AD", "0,0", "0,0", "0,0"])
    (tmp_path/"observed.vcf").write_text("\n".join(data)+"\n")
    config.write_text(SOURCE.read_text().replace("cross-map.tsv", str(SOURCE.parent/"cross-map.tsv")))
    changed = tmp_path/"second"
    updated = runs.run(config, output=changed, budget=node, exclude=["chr1"],
                       stop_after="relatedness", outlier_rate=PILOT)
    for run in (original, updated):
        assert run["included"] == ["chr2"] and run["relatedness"]["contigs"] == ["chr2", "chr1"]
    assert Path(original["flagged_libraries"]).read_bytes() == Path(updated["flagged_libraries"]).read_bytes()
    with family_stage.families(root, budget=node) as a, family_stage.families(changed, budget=node) as b:
        np.testing.assert_array_equal(a.sites[0].indices, b.sites[0].indices)
        assert len(a.sites[1].indices) > 0 and len(b.sites[1].indices) == 0
