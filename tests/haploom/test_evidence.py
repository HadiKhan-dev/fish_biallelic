"""Integrated quality checks on public simulated and file-backed observations."""

import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest
from scipy.special import logsumexp

from haploom import runs
from haploom.emissions import emissions
from haploom.evidence import discovery_support, site_support
from haploom.quality_stage import assessment, evidence_tiles, quality
from haploom.resources import NodeBudget

BASE = Path(__file__).resolve().parents[2]
DOCS = BASE / "docs/examples"
SOURCE = DOCS / "observed.toml"


def test_quality_controls_across_partial_and_zero_observations(tmp_path):
    node = NodeBudget.application(2, "2GiB")
    run = tmp_path / "analysis"
    result = runs.run(SOURCE, output=run, budget=node)
    assert result["stage"] == "quality"
    assert list(result["quality"]) == ["chr2", "chr1"]
    assert Path(result["flagged_libraries"]).read_text().splitlines() == [
        "sample\tcontigs_flagged\tcontigs_assessed\tmax_amplitude\tat_ceiling"]
    assert runs.status(run)["assessed"] == ["chr2", "chr1"]
    with assessment(run, "chr1", budget=node) as (a, reader):
        np.testing.assert_array_equal(a.positions_bp, [10, 20, 250, 850])
        np.testing.assert_array_equal(a.kept, [0, 1, 2, 3])
        np.testing.assert_array_equal(a.depth, [0, 10, 0, 6])
        np.testing.assert_array_equal(a.observed_samples, [0, 2, 0, 2])
        np.testing.assert_array_equal(a.discovery, [False, True, False, True])
        np.testing.assert_array_equal(a.common, [-1] * 4)
        np.testing.assert_array_equal(a.fallback_bp, reader.read("fallback_bp"))
        # All positions remain, so the same map projects at sub-bp accuracy.
        np.testing.assert_allclose(a.intervals_morgans, reader.read("intervals_morgans"), atol=1e-10)
        tile = a.tile(reader, 0, 4)
        np.testing.assert_array_equal(tile.ad, reader.read("ad"))
        assert not tile.observed[:, [0, 2]].any()
        assert a.fit.diagnostics["partial"] == 2
        assert a.fit.diagnostics["missing"] == 5
        assert a.fit.diagnostics["zero"] == 1
        np.testing.assert_allclose(tile.log_likelihoods[~tile.observed], 0., atol=1e-10)
        pred = a.predict(tile.ad)
        np.testing.assert_allclose(logsumexp(pred, axis=2), 0., atol=1e-10)
        np.testing.assert_allclose(np.exp(pred[~tile.observed]), tile.background[~tile.observed], atol=1e-10)
        rev = tile.ad.copy()
        rev[:, 1] = rev[:, 1, ::-1]
        swapped = a.predict(rev)
        swapped[:, 1] = swapped[:, 1, ::-1]
        np.testing.assert_allclose(pred, swapped, atol=1e-8)
    with assessment(run, "chr2", budget=node) as (other, reader):
        np.testing.assert_array_equal(other.depth, [6, 4])
        np.testing.assert_array_equal(other.discovery, [True, False])
        with pytest.raises(ValueError, match="source"):
            a.tile(reader, 0, 1)
    assert node.snapshot().cpus == 0


def test_scatter_repair_and_checked_copy(tmp_path):
    run = tmp_path / "run"
    node = NodeBudget.application(2, "2GiB")
    runs.run(SOURCE, output=run, stop_after="evidence", budget=node)
    assert not runs.status(run)["assessed"]
    cli = subprocess.run([BASE / "bin/haploom", "quality", run, "--cores", "1", "--contigs", "chr2"],
                         capture_output=True, text=True, timeout=60)
    assert cli.returncode == 0, cli.stderr
    single = json.loads(cli.stdout)
    latest = runs.status(run)["latest"]
    assert latest["command"] == "quality" and latest["state"] == "complete"
    assert list(single["contigs"]) == ["chr2"]
    folder = Path(single["contigs"]["chr2"]["output"])
    stable = {p: p.stat().st_mtime_ns for p in (folder / "assessment", folder / "rules.tsv")}
    damaged = folder / "markers.tsv"
    original = damaged.read_bytes()
    damaged.write_text("interrupted")
    again = quality(run, budget=node)
    assert again["flagged_libraries"] != single["flagged_libraries"]
    assert again["contigs"]["chr2"]["reused"] and again["contigs"]["chr2"]["rendered"]
    assert not again["contigs"]["chr1"]["reused"]
    assert all(p.stat().st_mtime_ns == stamp for p, stamp in stable.items())
    assert damaged.read_bytes() == original
    mirror = tmp_path / "mirror"
    assert runs.copy_run(run, mirror, through="quality", contigs=["chr2"])["assessed"] == ["chr2"]
    replay = runs.run(mirror, budget=node)
    assert replay["quality"]["chr2"]["reused"] and not replay["quality"]["chr1"]["reused"]
    assert (Path(replay["quality"]["chr2"]["output"]) / damaged.name).read_bytes() == original
    raw = next((mirror / "checkpoints").glob("*.ad"))
    raw.write_bytes(raw.read_bytes()[:-1])
    with pytest.raises(ValueError, match="observation checkpoint"):
        quality(mirror, budget=node)
    with pytest.raises(ValueError):
        runs.run(mirror, budget=node)
    (folder / "assessment").write_bytes(b"short")
    with pytest.raises(ValueError):
        quality(run, budget=node, contigs=["chr2"])
    with pytest.raises(ValueError):
        runs.copy_run(run, tmp_path / "broken", through="quality")
    assert not (tmp_path / "broken").exists()
    assert node.snapshot().cpus == 0


def test_settings_identity_and_fixed_probability(tmp_path):
    root = tmp_path / "observed"
    path = tmp_path / "settings.toml"
    cfg = SOURCE.read_text().replace('= "observed.vcf"', f'= "{DOCS}/observed.vcf"').replace(
        '= "cross-map.tsv"', f'= "{DOCS}/cross-map.tsv"')
    path.write_text(cfg + '\n[quality]\nsite_filtre="off"\n')
    with pytest.raises(ValueError, match="unknown quality settings"):
        runs.run(path, output=root, cores=1, stop_after="init")
    assert not (root / "checkpoints" / "run.json").exists()
    path.write_text(cfg + '\n[quality]\nsite_filter="off"\nread_calibration=false\n')
    result = runs.run(path, output=root, cores=1)
    with assessment(root, "chr1") as (a, reader):
        assert not a.sites.enabled and a.libraries is None
        assert a.fit.diagnostics["reason"] == "calibration disabled"
        tile = a.tile(reader, 0, 4)
        counts = tile.ad[0, 1]
        # Analytic log ratios. The common count coefficient cancels.
        expected = counts[1] * np.log([.02, .5, .98]) + counts[0] * np.log([.98, .5, .02])
        np.testing.assert_allclose(tile.log_likelihoods[0, 1], expected - expected.max(), atol=1e-9)
    with (Path(result["quality"]["chr1"]["output"]) / "summary.tsv").open() as stream:
        row, = csv.DictReader(stream, dialect="excel-tab")
        assert row["read_status"] == "fixed" and row["site_enabled"] == "0"
    path.write_text(cfg)
    with pytest.raises(ValueError, match="quality settings"):
        runs.run(path, output=root, cores=1)
    assert runs.run(root, cores=1)["quality"]["chr1"]["reused"]


def test_support_normalization_and_unborrowed_predictions(tmp_path):
    run = tmp_path / "simulated"
    runs.run(DOCS / "simulator.toml", output=run, cores=2, contigs=["x"], stop_after="evidence")
    quality(run, contigs=["x"], budget=NodeBudget.application(2))
    with assessment(run, "x") as (a, reader):
        assert not a.sites.enabled and a.fit.diagnostics["status"] == "fitted"
        tile = a.tile(reader, 0, len(a.kept))
        conditional, seen = emissions(tile.ad, a.fit, coding=tile.coding)
        marginal, _ = emissions(tile.ad, a.fit, independent=True, coding=tile.coding)
        expected = conditional + np.log(tile.background)
        expected -= logsumexp(expected, axis=2, keepdims=True)
        # The same fitted model gives single-person predictions and joint
        # observation terms. Only the predictions may use peer sign evidence.
        np.testing.assert_allclose(a.predict(tile.ad, coding=tile.coding), expected, atol=1e-9)
        np.testing.assert_allclose(tile.log_likelihoods, marginal, atol=1e-9)
        active = np.asarray(a.fit.diagnostics["covered_samples"])
        depth, info, _, observed = site_support(tile.ad, a.fit, a.clean, a.clean[active].sum(), coding=tile.coding)
        use, scaled = discovery_support(depth, info)
        np.testing.assert_array_equal(use, a.discovery)
        np.testing.assert_array_equal(active, seen.any(axis=1))
        np.testing.assert_array_equal(observed, seen.sum(axis=0))
        np.testing.assert_array_equal(observed, a.observed_samples)
        np.testing.assert_allclose(scaled, a.information, atol=1e-9)
        # Direct joint KL by explicit draws, well below one read of evidence.
        from scipy.special import rel_entr

        i = np.flatnonzero(depth >= 10)[0]
        p = np.exp(marginal[:, i])*a.frequencies[i]
        p /= p.sum(axis=1, keepdims=True)
        p[~seen[:, i]] = np.average(p[seen[:, i]], weights=a.clean[seen[:, i]], axis=0)
        joint = sum(w*np.outer(row, row) for w,row in zip(a.clean*active, p, strict=True))
        joint /= joint.sum()
        kl = rel_entr(joint, np.outer(joint.sum(0), joint.sum(1))).sum()
        assert a.information[i] == pytest.approx(kl, abs=1e-9)


def test_parallel_views_and_early_exit_return_the_grant(tmp_path):
    node = NodeBudget.application(3, "2GiB")
    run = tmp_path / "simulation"
    runs.run(DOCS / "simulator.toml", output=run, budget=node)

    def replay(name):
        with evidence_tiles(run, name, budget=node) as (fit, _, tiles):
            parts = list(tiles)
            assert len(parts) > 1
            np.testing.assert_array_equal(np.concatenate([p.original for p in parts]), fit.kept)
        with assessment(run, name, budget=node) as (fitted, reader):
            whole = fitted.tile(reader, 0, len(fitted.kept))
            for key in ("ad", "observed"):
                np.testing.assert_array_equal(np.concatenate([getattr(p, key) for p in parts], 1), getattr(whole, key))
            # The intervals have identical endpoints and evidence. These
            # tolerances allow for the reordering of floating-point sums.
            for key in ("log_likelihoods", "founder", "background"):
                joined = np.concatenate([getattr(p, key) for p in parts], 1)
                np.testing.assert_allclose(joined, getattr(whole, key), rtol=1e-8, atol=1e-9)
    with ThreadPoolExecutor(2) as team:
        list(team.map(replay, ("x", "y"), timeout=60))
    with evidence_tiles(run, "y", budget=node) as (_, _, tiles):
        assert len(next(tiles).original)
    assert node.snapshot().cpus == node.snapshot().active_bytes == 0


def test_high_depth_fails_before_histogram_under_small_grant_then_resumes(tmp_path):
    path = tmp_path / "counts.vcf"
    with path.open("w") as out:
        out.write("##fileformat=VCFv4.3\n##contig=<ID=x,length=2300>\n##contig=<ID=y,length=2300>\n")
        out.write('##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allele depth">\n')
        out.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ta\tb\tc\td\n")
        for name in ("x", "y"):
            for i in range(1, 2301):
                # The four library profiles must be distinct. Repeating one
                # profile now needs only one high-depth histogram.
                counts = "".join(f"\t{i+50+j},10" for j in range(4))
                out.write(f"{name}\t{i}\t.\tC\tT\t.\tPASS\t.\tAD{counts}\n")
    config = tmp_path / "input.toml"
    config.write_text('[input]\nkind="vcf"\nvcf="counts.vcf"\n[quality]\nsite_filter="off"\n')
    run = tmp_path / "run"
    runs.run(config, output=run, cores=2, stop_after="evidence")
    node = NodeBudget(2, 5 << 20, resident_bytes=0)
    with pytest.raises(MemoryError, match="high-depth"):
        quality(run, budget=node, timeout_s=5)
    assert node.snapshot().cpus == node.snapshot().active_bytes == 0
    assert not runs.status(run)["assessed"]
    # Each fit fits this grant alone. Parked simultaneous summaries
    # previously stranded both owners at the calibration phase.
    tight = NodeBudget(2, 6 << 20, resident_bytes=0)
    result = quality(run, budget=tight, lanes=2, timeout_s=10)
    assert [r["kept"] for r in result["contigs"].values()] == [2300, 2300]
    assert tight.snapshot().cpus == tight.snapshot().active_bytes == 0
    restored = quality(run, budget=node, lanes=2, timeout_s=10)
    assert all(r["reused"] for r in restored["contigs"].values())

    # Both indexes fit. The readers must adapt to the remaining space at
    # dispatch, even though a full 512-site batch would strand both here.
    small = NodeBudget(2, 7 << 19, resident_bytes=0)
    ready = Barrier(2, timeout=10)

    def consume(name):
        with evidence_tiles(run, name, budget=small, timeout_s=8) as (_, _, stream):
            ready.wait()
            return sum(len(tile.original) for tile in stream)

    with ThreadPoolExecutor(2) as team:
        assert list(team.map(consume, ("x", "y"), timeout=20)) == [2300, 2300]
    assert small.snapshot().cpus == small.snapshot().reserved_bytes == 0
