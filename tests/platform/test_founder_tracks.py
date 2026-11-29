"""Founder tracks preserve missing calls and segment-local columns."""

import csv
import gzip

import numpy as np
import pytest

from haplotype_reconstruction.outputs.export.founders import write_founder_tracks


@pytest.mark.output_product("d5")
def test_founder_tracks_write_local_rows_and_missing_alleles(tmp_path):
    path = tmp_path / "chr1.tracks.csv.gz"
    write_founder_tracks(
        path, "chr1",
        [(np.array([11, 23]), np.array([[0, -1], [1, 0]], dtype=np.int8)),
         (np.array([31]), np.array([[1]], dtype=np.int8))],
    )
    with gzip.open(path, "rt", newline="") as stream:
        assert list(csv.reader(stream)) == [
            ["contig", "component", "pos", "h0", "h1"],
            ["chr1", "0", "11", "0", "1"],
            ["chr1", "0", "23", ".", "0"],
            ["chr1", "1", "31", "1", ""],
        ]
