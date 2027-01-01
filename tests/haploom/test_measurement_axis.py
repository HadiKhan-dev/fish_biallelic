"""Keep physical IDs. Count a supported measurement once through the family fit."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from haploom import library_overlap, quality, quality_stage, runs
from haploom.family_report import write_tables
from haploom.family_stage import families
from haploom.genetic_map import load_map
from haploom.observations import write_observations
from haploom.relatedness import fit_relatedness
from haploom.resources import NodeBudget
from haploom.simulation import Observations


def _read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, dialect="excel-tab"))


def _study(tmp_path, *axes, filters=False):
    samples = tuple("id"+str(i) for i in range(len(axes[0])))
    blocks = [Observations("chr"+str(i), samples, 1000*np.arange(1, x.shape[1]+1), np.asarray(x, np.int32))
              for i, x in enumerate(axes)]
    lengths = {b.contig: int(b.positions_bp[-1]) for b in blocks}
    write_observations(tmp_path/"public.bcf", samples, lengths, blocks)
    settings = tmp_path/"input.toml"
    mode = "on" if filters else "off"
    settings.write_text('[input]\nkind="vcf"\nvcf="public.bcf"\n[quality]\nread_calibration=false\n'
                        f'site_filter="{mode}"\nsample_filter="{mode}"\n')
    return settings, tmp_path/"fit", NodeBudget.application(2, "2GiB")


@pytest.mark.parametrize("shard", [False, True])
def test_census_reads_each_staged_contig_and_only_missing_input(tmp_path, monkeypatch, shard):
    from concurrent.futures import ThreadPoolExecutor
    from haploom import variants
    from haploom.resources import _workload

    # Only the last signed count separates library 1. Prior stripes
    # give overwhelming support for copying, so still check every cell.
    ad = np.full((5, 1280, 2), 3, np.int32)
    ad[2] = 0
    ad[3, 1] = [1, 0]
    final = ad.copy()
    final[1, -1] = [2, 4]
    src, root, node = _study(tmp_path, ad, ad, ad, ad, final)
    names = ["chr0", "chr2", "chr4"] if shard else [f"chr{i}" for i in range(5)]
    runs.run(src, output=root, contigs=names, stop_after="evidence", budget=node)
    home = root/"checkpoints"
    state = runs._state(home)
    path = quality_stage.read_inference(home/"input")["input"]["vcf"]
    opened = []
    original = variants._source

    def count(path, contigs, indexed):
        opened.append(list(contigs))
        return original(path, contigs, indexed)

    monkeypatch.setattr(variants, "_source", count)
    with _workload(node, node.cpus, node.capacity, 30) as client, ThreadPoolExecutor(node.cpus) as pool:
        result = quality_stage._measurements(home, state, path, "test", client, set(names), pool)
        assert client.cpus == client.held == 0
        cached = quality_stage._measurements(home, state, path, "test", client, set(), pool)
    assert opened == ([["chr1", "chr3"]] if shard else [])
    np.testing.assert_array_equal(result, [[0, 1, 2, 3, 0]]*2)
    np.testing.assert_array_equal(cached, result)


def test_short_scaffold_is_not_a_measurement_identifier(tmp_path):
    # A single identical AD on chr0, three classes on chr1. Only the last
    # row repeats the first *everywhere*. Assess chr0 first as a shard.
    small = np.tile([[[2, 0]]], (4, 1, 1))
    long = np.tile([[8, 0], [0, 8], [2, 6], [8, 0]], (48, 1, 1)).transpose(1, 0, 2)
    long[:, ::2, 0] += np.array([1, 2, 3, 1])[:, None]
    settings, root, node = _study(tmp_path, small, long)
    runs.run(settings, output=root, contigs=["chr0"], stop_after="quality", budget=node)
    with quality_stage.assessment(root, "chr0", budget=node) as (q, _):
        np.testing.assert_array_equal(q.precision.source, [0, 1, 2, 0])
        np.testing.assert_array_equal(q.input_totals[:, 0], [8, 4])
        # These are sums of unit measurement weights.
        np.testing.assert_allclose(q.depth, [6], atol=1e-9, rtol=1e-8)
    runs.run(root, stop_after="relatedness", outlier_rate=.001, budget=node)
    with families(root, budget=node) as fit:
        np.testing.assert_array_equal(fit.profile_index, [0, 1, 2, 0])
        assert fit.family_of[0] == fit.family_of[3]
        assert len(fit.samples) == 4
    with quality_stage.assessment(root, "chr1", budget=node) as (q, _):
        np.testing.assert_array_equal(q.precision.source, [0, 1, 2, 0])


@pytest.mark.parametrize("populations", [1, 2])
def test_family_grid_cannot_make_an_alias_out_of_an_opposing_haplotype(tmp_path, populations):
    # The 16-site family grid keeps every other site. The other 15
    # carry decisive evidence that both apparent aliases are different.
    ad = np.zeros((4, 31, 2), np.int32)
    ad[[0, 1], ::2, 0] = ad[[2, 3], ::2, 1] = 8
    ad[[0, 3], 1::2, 0] = ad[[1, 2], 1::2, 1] = 8
    if populations == 2:
        ad = ad[[1, 3, 2, 0], :, ::-1].copy()
    source, root, node = _study(tmp_path, ad)
    source.write_text(source.read_text().replace("[input]", f"[input]\nsource_populations={populations}"))
    runs.run(source, output=root, stop_after="relatedness", outlier_rate=.001, budget=node)
    with families(root, budget=node) as fitted:
        np.testing.assert_array_equal(fitted.sites[0].indices, np.arange(0, 31, 2))
        np.testing.assert_array_equal(fitted.profile_index, np.arange(4))
    # Even technical contacts nominated by the count screen still
    # face an independent challenge on all retained, unthinned counts.
    with quality_stage.assessment(root, "chr0", budget=node) as (q, reader):
        similar = np.array([0, 0, 2, 2]) if populations == 1 else np.array([0, 1, 1, 0])
        trial = replace(q, precision=replace(q.precision, component=similar, supported_pairs=2))
        attempted = []
        def tiles(_, sites):
            attempted.append(np.asarray(sites))
            yield q.gather(reader, sites)

        summary = fit_relatedness([trial], tiles, load_map(None, fallback_cm_per_mb=5.),
                                  outlier=.001, misread=0., populations=populations)
        assert len(attempted) == 2
        np.testing.assert_array_equal(attempted[1], np.arange(31))
        np.testing.assert_array_equal(summary.profile_index, np.arange(4))


def test_profile_pair_report_counts_measured_comparisons(tmp_path):
    rng = np.random.default_rng(447)
    x = rng.poisson(3, size=(5, 44, 2))
    settings, root, node = _study(tmp_path, x[[0, 1, 2, 0, 2, 3, 4, 4]])
    runs.run(settings, output=root, stop_after="relatedness", outlier_rate=.001, budget=node)
    decision = json.loads((root/"ties"/"summary.json").read_text())["stages"]["relatedness"]
    assert decision["profile_pairs"] == 10  # 5 profiles, 8 physical IDs
    with families(root, budget=node) as fit:
        assert decision["search_disagreement_pairs"] == fit.disagreement


def test_peer_moments_count_pairs_within_each_measurement():
    from haploom.relatedness import _cross_evidence, _opposition

    rng = np.random.default_rng(94274)
    reference = rng.poisson(1.7, (1, 1024, 2)).astype(np.int32)
    # Perfectly copied peers must not add a new kind of read pair.
    for copies in (2, 3, 5):
        data = np.repeat(reference, copies, axis=0)
        inputs = _cross_evidence(data, np.zeros(copies, int), 1)
        np.testing.assert_allclose(_opposition(*inputs), 0., rtol=1.e-8, atol=1.e-8)
        # One clearly distinct contributor still opposes the others.
        data[-1, :, 0] = 12
        data[-1, :, 1] = 0
        scores = _opposition(*_cross_evidence(data, np.zeros(copies, int), 1))
        assert scores[-1] > np.log(copies)
        # Tiled reductions and relabeling change only summation order.
        pieces = [_cross_evidence(tile, np.zeros(copies, int), 1)
                  for tile in np.array_split(data[::-1, :, ::-1], 4, axis=1)]
        other = _opposition(*(sum(group) for group in zip(*pieces)))
        np.testing.assert_allclose(other[::-1], scores, rtol=1.e-7, atol=1.e-7)


def test_depth_templates_are_not_shared_reads():
    # Prescribed depths vary across markers within each batch. Other
    # distinct allele profiles identify that the depths are replicated.
    d = np.tile([1, 2, 3, 4], 32)
    rows = []
    for depth in (d, d+2):
        for alt in (np.zeros_like(d), np.zeros_like(d), depth):
            rows.append(np.stack((depth-alt, alt), axis=1))
    ad = np.array(rows, np.int32)
    for parts in ((ad,), (ad[:, :16], ad[:, 16:]), (ad[:, ::-1],)):
        np.testing.assert_array_equal(library_overlap.representatives(len(ad), parts)[0], np.arange(len(ad)))
    short = np.repeat(np.arange(7)[:, None, None], 2, axis=2).repeat(12, axis=0)
    np.testing.assert_array_equal(library_overlap.representatives(len(short), [short])[0], np.arange(len(short)))


@pytest.mark.parametrize("populations", [1, 2])
def test_aliases_do_not_invent_siblings_or_rate_evidence(tmp_path, populations):
    ad = np.repeat([[[8, 0]], [[8, 0]], [[0, 8]], [[0, 8]]], 16, axis=1)
    settings, root, node = _study(tmp_path, ad)
    runs.run(settings, output=root, stop_after="quality", budget=node)
    with quality_stage.assessment(root, "chr0", budget=node) as (q, reader):
        def tile(name, where):
            yield q.gather(reader, where)
        fit = fit_relatedness([q], tile, load_map(None, fallback_cm_per_mb=5.), populations=populations,
                              outlier=.001, misread=0., rate_estimate="adopt")
    np.testing.assert_array_equal(fit.profile_index, [0, 0, 2, 2])
    assert fit.rate.estimate_cm_per_mb is None and fit.rate.meioses == 0
    assert len(fit.parents) == 2
    assert len(fit.sources.shares) == len(fit.sources.local) == 4
    assert fit.family_of[0] != fit.family_of[2]
    folder = tmp_path/"tables"
    write_tables(folder, fit)
    assert [v["members"] for v in _read(folder/"families.tsv")] == ["1", "1"]
    assert [v["sample"] for v in _read(folder/"members.tsv")] == list(fit.samples)


def test_duplicating_an_unflagged_measurement_keeps_flagged_tracts_private(tmp_path):
    rng = np.random.default_rng(961)
    depth = rng.poisson(40, (12, 1200))
    p = np.full((12, 1200), .005)
    p[:, 800:] = rng.choice([.005, .5, .995], (12, 400))
    p[0, :800:3] = .12
    p[0, 200:220] = .5
    alt = rng.binomial(depth, p)
    ad = np.stack([depth-alt, alt], axis=2)
    ad[-1] = ad[-2]
    settings, root, node = _study(tmp_path, ad, filters=True)
    result = runs.run(settings, output=root, stop_after="quality", budget=node)
    with quality_stage.assessment(root, "chr0", budget=node) as (q, _):
        assert q.precision.source[-1] == 10 and q.libraries.flagged[0]
        assert len(q.libraries.libraries[0].segments) == 1
        assert not q.libraries.segments
        # The same diagnostic can be reported when the carrier is clean.
        passed = q.libraries.flagged.copy()
        passed[0] = False
        assert len(quality.reported_segments(q.libraries.libraries, passed)) == 1
    assert not _read(Path(result["quality"]["chr0"]["output"])/"segments.tsv")
