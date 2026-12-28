"""One independently integrated map through the current observation and copy models."""

import os
from math import exp, log
from pathlib import Path

import numpy as np
import pysam
import pytest

from haploom import staging
from haploom.ancestry import paint
from haploom.continuity import compare_paths, path_log_likelihood
from haploom.coordinates import Chromosome
from haploom.experiment import Experiment
from haploom.genetic_map import load_map
from haploom.observation_report import report
from haploom.records import observation_reader
from haploom.resources import NodeBudget
from haploom.sites import draw_sites
from haploom.staging import materialize
from haploom.transmission import transmission
from haploom.variants import read_variants

# From bp 1, slopes in ticks per Mb are 1 (fallback), 2, 0, 1, 1 (fallback).
# A tick is 1/32 Morgan. The first cumulative cM is an arbitrary offset.
MB = 1_000_000
BP = 1 + MB * np.array([0, 1, 2, 4, 6, 8, 9, 10, 11])
TICKS = np.array([0, 1, 3, 3, 3, 5, 6, 7, 8])
OUTSIDE = MB * np.array([1, 0, 0, 0, 0, 0, 0, 1])
RATE = 3.125
# Resolve far less than one bp on the rising segments, allowing binary64 drift.
TOL = dict(rtol=1e-9, atol=1e-10)


@pytest.fixture
def knots(tmp_path):
    path = tmp_path / "knots.tsv"
    path.write_text("chromosome position_bp map_cm\n"
                    "x 1000001 -4\nx 2000001 2.25\nx 6000001 2.25\nx 10000001 14.75\n")
    return path


def test_inverse_event_and_physical_site_ownership(knots):
    mapping = load_map(knots, fallback_cm_per_mb=RATE)
    axis = Chromosome(mapping, "x", 1, 11 * MB + 1)
    np.testing.assert_allclose(axis.morgans(BP) * 32, TICKS, **TOL)
    cuts = np.array([.25, 2, 3, 3.25, 7.5]) / 32
    expected = 1 + MB * np.array([.25, 1.5, 2, 6.25, 10.5])
    np.testing.assert_allclose(axis.bp(cuts), expected, **TOL)
    np.testing.assert_array_equal(axis.first_at(cuts), expected.astype(int))

    # The genetic cut at 3 ticks owns the plateau's first base. A physical
    # segment can still begin partway along that same plateau, at 4 Mb + 1.
    intervals = ([0, 3 / 32, 3 / 32, 5 / 32], [1, -np.inf, BP[3], -np.inf], [1, 0, 1, 0])
    sites, null, dropped = draw_sites(axis, intervals, {"positions": BP},
                                      np.random.default_rng(8), np.random.default_rng(9))
    np.testing.assert_array_equal(sites, BP[[0, 1, 3, 4]])
    np.testing.assert_array_equal(dropped, BP[[2, 5, 6, 7, 8]])
    assert not null.any()


def _file(root):
    source = root / "counts.vcf"
    header = ('##fileformat=VCFv4.3\n##contig=<ID=x,length=11000001>\n'
              '##contig=<ID=y,length=11000001>\n'
              '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allele depths">\n'
              '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tB\tC\tA\n')
    depths = ("0,0", ".", ".,0", "0,.", ".,7", "9,.", "3,0", "0,7", ".,.")
    rows = [f"x\t{bp}\t.\tA\tC\t.\tPASS\t.\tAD\t{ad}\t0,0\t1,2\n" for bp, ad in zip(BP, depths, strict=True)]
    # Two rejected SNPs between the retained markers at 4 and 6 Mb + 1.
    rows[4:4] = ["x\t5500000\t.\tA\tC\t.\tPASS\t.\tAD\t3,0\t1,2\t0,0\n"] * 2
    rows += [f"y\t{bp}\t.\tC\tG\t.\tPASS\t.\tAD\t0,0\t1,1\t2,0\n" for bp in BP[[2, 4]]]
    source.write_text(header + "".join(rows))
    indexed = root / "counts.vcf.gz"
    pysam.tabix_compress(str(source), str(indexed))
    pysam.tabix_index(str(indexed), preset="vcf")
    return indexed


def _check_x(blocks):
    assert [b.previous_bp for b in blocks] == [None, BP[3], BP[7]]
    np.testing.assert_array_equal(np.concatenate([b.positions_bp for b in blocks]), BP)
    np.testing.assert_array_equal(np.concatenate([b.fallback_bp for b in blocks]), OUTSIDE)
    gaps = np.concatenate([b.intervals_morgans for b in blocks])
    np.testing.assert_allclose(gaps * 32, np.diff(TICKS), **TOL)
    np.testing.assert_array_equal(gaps > 0, np.diff(TICKS) > 0)
    np.testing.assert_array_equal(np.concatenate([b.ad[0] for b in blocks]), [
        [0, 0], [-1, -1], [-1, 0], [0, -1], [-1, 7], [9, -1], [3, 0], [0, 7], [-1, -1]])


def test_gaps_survive_a_discarded_group_chunk_seams_and_restart(tmp_path, knots, monkeypatch):
    path = _file(tmp_path)
    mapping = load_map(knots, fallback_cm_per_mb=RATE)
    *x, y = read_variants(path, genetic_map=mapping, block_sites=4)
    _check_x(x)
    # The same 4 Mb span is flat on x, uncovered on y. No edge crosses contigs.
    assert y.contig == "y" and y.previous_bp is None
    np.testing.assert_array_equal(y.fallback_bp, [4 * MB])
    np.testing.assert_allclose(y.intervals_morgans, [4 / 32], **TOL)

    node = NodeBudget(1, 1 << 30, resident_bytes=384 << 20)
    lengths = {"x": 11 * MB + 1, "y": 11 * MB + 1}
    products = {n: (tmp_path / n, n) for n in lengths}
    args = path, mapping, products, lengths, y.samples, node

    def interrupt(name, sites, done):
        if not done and sites:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        materialize(*args, progress=interrupt, progress_minutes=0, timeout_s=30)
    # A caller can use a TBI-only source directly with a larger grant
    # on restart. Lower the launch cost threshold for this small fixture.
    assert Path(str(path) + ".tbi").exists()
    monkeypatch.setattr(staging, "_READER_BYTES", 1)
    slots = min(2, len(os.sched_getaffinity(0)))
    resumed = NodeBudget(slots, 1 << 30, resident_bytes=384 << 20)
    materialize(*args[:-1], resumed, progress=lambda *_: None, timeout_s=30)
    with observation_reader(*products["x"]) as saved:
        _check_x([saved.block(0, 4), saved.block(4, 8), saved.block(8, 9)])
    summary = report(products, tmp_path / "report", node)["contigs"]
    row = summary["x"]
    assert (row["sites"], row["missing_pairs"], row["partial_pairs"], row["zero_pairs"]) == (9, 2, 4, 10)
    assert (row["zero_intervals"], row["fallback_bp"]) == (2, 2 * MB)
    assert (summary["y"]["zero_intervals"], summary["y"]["fallback_bp"]) == (0, 4 * MB)
    np.testing.assert_allclose([row["span_morgans"], summary["y"]["span_morgans"]], [8 / 32, 4 / 32], **TOL)


@pytest.mark.parametrize("dense", [False, True])
def test_copy_costs_and_meiosis_parity_on_the_same_interval(tmp_path, knots, dense):
    mapping = load_map(knots, fallback_cm_per_mb=RATE)
    if dense:
        blocks = read_variants(_file(tmp_path), genetic_map=mapping, block_sites=4, contigs=["x"])
        gaps = np.concatenate([b.intervals_morgans for b in blocks])
        ticks = np.diff(TICKS)
    else:
        gaps = mapping.project("x", BP[[0, -1]]).intervals_morgans
        ticks = np.array([8])
    length = len(ticks) + 1
    panel = np.repeat([[0], [1]], length, axis=1)

    # These are supplied neutral interior likelihoods. The file's AD is
    # used only to check the observation axes, never to invent emissions.
    # Uniform start, one unobserved gamete and one forced from 0 to 1.
    gametes = np.ones((2, length, 2))
    gametes[1, 0, 1] = gametes[1, -1, 0] = 0
    meiosis = transmission([panel], gaps, gametes, [1])
    odd = (1 - exp(-.5)) / 2  # Poisson mean 1/4. Even nonzero counts cancel.
    np.testing.assert_allclose(meiosis.change_probability, [odd, 1], **TOL)
    np.testing.assert_allclose(meiosis.panel_log_likelihood, [log(odd / 2)], **TOL)

    # Start at 00 and force 0, 1 or 2 changed copies. The heterozygote
    # has two orientations. Here q = 1/2 over the entire chromosome.
    logs = np.zeros((3, length, 3))
    logs[:, 0, 1:] = -np.inf
    logs[:, -1] = np.where(np.eye(3, dtype=bool), 0., -np.inf)
    rate = 4 * log(2)
    for weights, masses, given in (
        # Equal masses, a copy changes with probability 1/4.
        ([1, 1], np.array([9, 6, 1]) / 64, [1 / 3, 2 / 3, 1]),
        # Row 0 has mass 3/4. A redraw switches to row 1 with chance 1/4.
        # Given no change, a redraw occurred with probability (3/8)/(7/8).
        ([3, 1], 9 * np.array([49, 14, 1]) / 1024, [3 / 7, 5 / 7, 1]),
    ):
        result = paint(panel, gaps, logs, weights, rate, sites=[length - 1])
        np.testing.assert_allclose(result.log_likelihood, np.log(masses), **TOL)
        np.testing.assert_allclose(result.pair_probability[:, 0],
                                   [[[1, 0], [0, 0]], [[0, .5], [.5, 0]], [[0, 0], [0, 1]]], **TOL)
        # A redraw on any specified edge leaves the endpoint distributed
        # as the prior. Conditional on any redraw, edge i has mass q_i / q.
        per_edge = 2 * (1 - 2. ** (-ticks / 8))
        expected = np.outer(given, per_edge)
        np.testing.assert_allclose(result.redraw_probability, expected, **TOL)
        np.testing.assert_array_equal(result.redraw_probability > 0, expected > 0)

    # Continuity takes explicit reset probabilities, with uniform slots.
    # Supply the identical edge law and score the same diploid evidence.
    reset = -np.expm1(-rate * gaps)
    blocks = np.take(logs, [[0, 1], [1, 2]], axis=-1).swapaxes(0, 1)
    scores = path_log_likelihood(blocks, panel, reset)
    np.testing.assert_allclose(scores, np.log(np.array([9, 6, 1]) / 64), **TOL)
    alternate = panel.copy()
    alternate[:, -1] = [1, 0]
    comparison = compare_paths(blocks[:, 2:3], [panel, alternate], reset, [1, 1])
    # Swapping the far-end continuation now requires zero changes instead of two.
    np.testing.assert_allclose(comparison.panel_probability, [.1, .9], **TOL)


def test_no_switch_support_on_a_mapped_plateau_or_zero_fallback(knots):
    panel = [[0, 0], [1, 1]]
    forced = [[[1, 0], [0, 1]]]
    logs = [[[0, -np.inf, -np.inf], [-np.inf, -np.inf, 0]]]
    for name, rate, uncovered in (("x", RATE, 0), ("y", 0, 4 * MB)):
        mapping = load_map(knots, fallback_cm_per_mb=rate)
        result = mapping.project(name, BP[[2, 4]])
        np.testing.assert_array_equal(result.fallback_bp, [uncovered])
        with pytest.raises(ValueError):
            transmission([panel], result.intervals_morgans, forced, [1])
        with pytest.raises(ValueError):
            paint(panel, result.intervals_morgans, logs, [1, 1], 2)


def test_physical_events_and_changed_copies_under_reparameterization(tmp_path, knots):
    def generate(directory, positions, source):
        directory.mkdir()
        alleles = np.repeat([[0], [1], [0], [1]], len(positions), axis=1).astype(np.int8)
        np.savez(directory / "x.npz", positions=positions, alleles=alleles)
        plan = Experiment(dict(seed=52, cohorts=[192], mutation_rate=0,
                               source=dict(kind="file", file=directory),
                               generating_map=source, generating_rate_cm_per_mb=RATE), contigs=["x"])
        np.testing.assert_allclose(plan.spans["x"], 1 / 4, **TOL)
        return plan.inheritance("x")[1]

    # Same meioses on a shorter uniform chromosome of exactly the same
    # genetic length. Physical event positions should change, parity should not.
    regular = generate(tmp_path / "regular", [1, 8 * MB + 1], None)
    mapped = generate(tmp_path / "mapped", BP, knots)
    counts = np.array(list(map(len, mapped.events)))
    assert np.any(counts == 2)
    np.testing.assert_array_equal(counts, list(map(len, regular.events)))
    np.testing.assert_array_equal(mapped.starts, regular.starts)
    cuts = np.concatenate(mapped.events)
    assert not np.any((cuts > BP[2]) & (cuts <= BP[4]))
    ticks = np.interp(cuts, BP, TICKS)
    np.testing.assert_allclose(ticks, (np.concatenate(regular.events) - 1) / MB, **TOL)
    # The first four labels are the two diploid founders, so the low bit
    # at the final marker gives the transmitted parental copy for each child.
    last = np.array([labels[-1] for _, labels in mapped.founders[4:]])
    np.testing.assert_array_equal(last % 2, (mapped.starts.ravel() + counts) % 2)
