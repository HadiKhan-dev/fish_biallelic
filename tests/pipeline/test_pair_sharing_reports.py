"""The optional genome table sums released per-contig founder sharing."""

import csv
from itertools import combinations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.contracts.genetic_map import GeneticMapSet
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.interface.settings.load import load_settings
from haplotype_reconstruction.outputs.reports.pair_sharing import contig_pair_sharing, write_pair_sharing
from haplotype_reconstruction.results.pair_sharing import pair_sharing
from haplotype_reconstruction.stages.configure import genetic_maps


def test_pair_sharing_reads_checked_maps_and_preserves_input_order_in_reports(results, run_path, tmp_path):
    reader = results("equiv")
    paths = run_path("equiv") / "run"
    maps = genetic_maps(load_settings(paths / "config.toml"))
    contigs = reader.contigs[:2]
    parts = [contig_pair_sharing(tmp_path, reader, contig, genetic_maps=maps) for contig in contigs]
    combined = sum(np.load(paths["lengths"]) for _, paths in parts)
    api_first = pair_sharing(reader, maps, contigs[0])
    api_second = pair_sharing(reader, maps, contigs[1])
    assert api_first.sample_ids == api_second.sample_ids
    assert api_first.contigs == contigs[:1] and api_second.contigs == contigs[1:]
    # Cumulative lengths on identical map coordinates can differ only at float summation precision.
    assert_allclose(api_first.lengths + api_second.lengths, combined, atol=1e-10)
    assert np.all(combined >= 0) and combined[:, :3].sum() > 0
    genome, chromosomes = write_pair_sharing(tmp_path, reader, parts)
    pairs = list(combinations(reader.input_sample_ids, 2))
    with genome.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
        assert [(row["sample_a"], row["sample_b"]) for row in rows] == pairs
        assert_allclose([sum(float(row[name]) for name in ("coverage", "candidates", "unidentified", "abstained"))
                         for row in rows], 1, atol=1e-9)
    with chromosomes.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
        assert [row["contig"] for row in rows] == [name for name in contigs for _ in pairs]
        assert [(row["sample_a"], row["sample_b"]) for row in rows] == pairs * 2
    assert not any(path.exists() for _, files in parts for path in files.values())


def test_unbound_pair_sharing_maps_are_refused(results):
    reader = results("equiv")
    with pytest.raises(SettingsError, match="configured map"):
        pair_sharing(reader, GeneticMapSet(default_rate_cm_per_mb=50.0), reader.contigs[0])
