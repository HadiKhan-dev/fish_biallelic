"""Public chromosome selection, conditional pilot, storage and resume."""

import json
import subprocess
from pathlib import Path

import pytest

from haploom import runs
from haploom.family_stage import families, relatedness
from haploom.resources import NodeBudget

BASE = Path(__file__).resolve().parents[2]
DOCS = BASE / "docs/examples"


@pytest.mark.parametrize("populations", [1, 2])
def test_all_configured_inputs_and_recovery(tmp_path, populations):
    config = tmp_path / "conditional.toml"
    text = (DOCS / "observed.toml").read_text()
    for name in ("observed.vcf", "cross-map.tsv"):
        text = text.replace(f'"{name}"', f'"{DOCS / name}"')
    config.write_text(text.replace("[input]", f"[input]\nsource_populations = {populations}"))
    root = tmp_path / "fit"
    node = NodeBudget.application(3, "2GiB")
    runs.run(config, budget=node, output=root, contigs=["chr2"], exclude=["chr1"], stop_after="evidence")
    assert runs.status(root)["contigs"]["chr1"]["state"] == "pending"
    first = relatedness(root, budget=node, outlier=.001)
    assert first["contigs"] == ["chr2", "chr1"]
    assert runs.status(root)["included"] == ["chr2"]
    assert first["sites"] > 0 and first["rendered"] and not first["reused"]
    path = Path(first["checkpoint"])
    assert runs.status(root)["family_checkpoint"]
    with families(root, outlier=.001, budget=node) as fit:
        assert fit.contigs == tuple(first["contigs"])
    with pytest.raises(ValueError, match="different evidence, pilot or settings"):
        with families(root, outlier=.01, budget=node):
            pytest.fail("incompatible pilot")
    assert fit.sources.local is None
    assert fit.sources.frequencies.shape == (first["sites"], populations)
    assert len(fit.samples) == len(fit.family_of)
    assert list(fit.contigs) == first["contigs"]
    assert fit.rate.working_rate_cm_per_mb == 2.5  # unchanged configured value
    assert fit.sites[1].report["selected"] >= 1

    target = Path(first["output"]) / "members.tsv"
    marker = path.stat().st_mtime_ns
    expected = target.read_bytes()
    target.write_text("interrupted report")
    command = [str(BASE/"bin/haploom"), "relatedness", str(root), "--cores", "1",
               "--memory-limit", "2GiB", "--outlier-rate", ".001"]
    repair = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert repair.returncode == 0, repair.stderr
    result = json.loads(repair.stdout)
    assert result["reused"] and result["rendered"]
    assert path.stat().st_mtime_ns == marker and target.read_bytes() == expected
    with pytest.raises(ValueError, match="different evidence, pilot or settings"):
        relatedness(root, budget=node, outlier=.01)
    assert node.snapshot().cpus == 0


@pytest.mark.parametrize("inputs,genetic", [
    (dict(source_populations=3), {}),
    (dict(source_populations=True), {}),
    ({}, dict(rate_estimate="auto")),
])
def test_invalid_family_options(inputs, genetic):
    with pytest.raises(ValueError):
        runs._family_settings(dict(input=inputs, genetic_map=genetic))


def test_monitor_snapshots_and_empty_scaffold_budget():
    from dataclasses import asdict

    import numpy as np

    from haploom.family_model import FamilyModel, one_source
    from haploom.family_stage import _output_bytes, family_jobs
    from haploom.resources import _workload

    budget = NodeBudget(2, 128 << 20, resident_bytes=4 << 20)
    seen = []
    with _workload(budget, 2, budget.capacity, 10) as client:
        with family_jobs(client, resident=1 << 20, scratch=8 << 20) as mapper:
            def measured(work, items, *, scratch):
                for result in mapper(work, items, scratch=scratch):
                    seen.append(json.dumps(asdict(budget.snapshot()), allow_nan=False))
                    yield result

            axis = np.array([[0, 2], [2, 4]], dtype=np.int64)
            laws = one_source(np.zeros((2, 4, 3)), np.full(4, .5))
            model = FamilyModel(laws, axis, map_jobs=measured)
            model.score(0, unit=1)
            model.score(0, unit=2)
    assert len(seen) == 2
    assert budget.snapshot().cpus == 0
    # The record has per-contig arrays and JSON even after all SNPs fail.
    names = [f"unplaced_{i}" for i in range(32768)]
    assert _output_bytes(3, names, 0) > _output_bytes(3, names[:1], 0) + (5 << 20)


def test_relatedness_streams_one_assessment_even_with_empty_scaffolds(tmp_path, monkeypatch):
    import weakref

    from haploom import family_stage

    node = NodeBudget.application(2, "2GiB")
    data = (DOCS/"observed.vcf").read_text().replace(
        "#CHROM", "##contig=<ID=unplaced,length=500>\n#CHROM")
    (tmp_path/"axis.vcf").write_text(data)
    source = tmp_path/"inputs.toml"
    source.write_text('[input]\nkind="vcf"\nvcf="axis.vcf"\n')
    run = tmp_path/"stream"
    read = family_stage.read_assessment
    refs = []

    def one(*args, **kwargs):
        assert all(r() is None for r in refs)
        fit = read(*args, **kwargs)
        refs.append(weakref.ref(fit))
        return fit

    monkeypatch.setattr(family_stage, "read_assessment", one)
    runs.run(source, output=run, budget=node, stop_after="relatedness", outlier_rate=.001)
    assert len(refs) == 3 and all(r() is None for r in refs)


def test_density_bound_charges_the_selection_map():
    import numpy as np

    from haploom.family_sites import _budget, site_bound

    sites = np.arange(10000)
    bp = np.full(len(sites)-1, 100, dtype=np.int64)
    for gaps, free in [(bp * 0., bp * 0), (bp * 5.e-8, bp), (bp * 1.e-8, bp)]:
        rate = 1. if free.any() and gaps.max() < 2.e-6 else 5.
        bound = site_bound(len(sites), gaps.sum(), free.sum(), rate)
        assert len(_budget(sites, gaps, free, rate)) <= bound <= 132


def test_native_public_calibrated_family_recovery(tmp_path, monkeypatch):
    """Compare fitted QC and family outcomes after relocation and interrupted publication."""
    import os

    import numpy as np

    from haploom.quality_stage import assessment

    config = tmp_path / "calibrated.toml"
    config.write_text((DOCS / "simulator.toml").read_text()
                      + '\n[quality]\nsite_filter="on"\nsample_filter="on"\nread_calibration=true\n')
    node = NodeBudget.application(3, "2GiB")
    native = tmp_path / "native"
    runs.run(config, output=native, budget=node, stop_after="evidence")
    package = tmp_path / "public"
    package.mkdir()
    for name in ("observations.bcf", "observations.bcf.csi", "inference.toml"):
        (package/name).write_bytes((native/"checkpoints"/"input"/name).read_bytes())
    blind = tmp_path / "blind"
    runs.run(package, output=blind, budget=node, stop_after="evidence")
    assert not (blind/"checkpoints"/"input"/"truth").exists()
    first = relatedness(native, budget=node, outlier=.001)
    replace = os.replace

    def interrupt(src, dest):
        if Path(dest).name == "families":
            raise InterruptedError("before family publication")
        return replace(src, dest)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(InterruptedError, match="family publication"):
            relatedness(blind, budget=node, outlier=.001)
    assert node.snapshot().cpus == 0
    assert not (blind/"checkpoints"/"relatedness"/"families").exists()
    second = relatedness(blind, budget=NodeBudget.application(1, "2GiB"), outlier=.001)
    assert second["sites"] > 0 and second["contigs"] == ["x", "y"]
    assert relatedness(blind, budget=node, outlier=.001)["reused"]
    for name in second["contigs"]:
        with assessment(native, name, budget=node) as (x, xr), assessment(blind, name, budget=node) as (y, yr):
            assert x.sites.enabled and y.sites.enabled
            assert x.libraries is not None and y.libraries is not None
            assert x.fit.diagnostics["status"] == y.fit.diagnostics["status"] == "fitted"
            np.testing.assert_array_equal(x.kept, y.kept)
            np.testing.assert_array_equal(x.discovery, y.discovery)
            np.testing.assert_array_equal(xr.read("ad"), yr.read("ad"))
            # Far below a change in inference, allowing reordered floating reductions.
            for a, b in [(x.clean, y.clean), (x.frequencies, y.frequencies)]:
                np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-8)

    assert first["sites"] == second["sites"]
    with families(native, outlier=.001, budget=node) as a, families(blind, outlier=.001, budget=node) as b:
        assert a.contigs == b.contigs
    assert a.samples == b.samples
    for field in ("family_of", "parents", "half_sib", "slot_class"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    for field in ("support", "parent_support", "half_sib_gain", "score"):
        np.testing.assert_allclose(getattr(a, field), getattr(b, field), rtol=1e-8, atol=1e-8)
    assert a.rate.decision == b.rate.decision
    np.testing.assert_allclose(a.rate.working_rate_cm_per_mb, b.rate.working_rate_cm_per_mb,
                               rtol=1e-8, atol=1e-8)
