"""Run-level library report from per-contig TSVs in public sample order."""

import csv

import numpy as np
import pytest

from haploom.emissions import fit_reads
from haploom.evidence import Assessment
from haploom.quality_report import write_flags, write_tables
from haploom.sample_quality import LibraryQuality, summarize_samples
from haploom.site_quality import SiteQuality, inactive_screen

_HEADER = ["sample", "contigs_flagged", "contigs_assessed", "max_amplitude", "at_ceiling"]
_IDS = ("NA", "001", 'q"\tλ', "nan")


def _contig(directory, records):
    # Small projected assessments exercise the actual libraries.tsv writer.
    # Each record gives the recorded score, amplitude and model ceiling.
    libraries = None
    if records is not None:
        rows = [LibraryQuality(i, 40, 30, 10, 8, 23., .02, score=score, threshold=15.,
                               amplitude=amplitude, ceiling=limit)
                for i, (score, amplitude, limit) in enumerate(records)]
        libraries = summarize_samples(rows, error=.01, balance=(.49, .51))
    bp = np.array([11], dtype=np.int64)
    ad = np.full((len(_IDS), 1, 2), 2, dtype=np.int32)
    fit = fit_reads(ad, bp, read_calibration=False)
    site = (inactive_screen(1, enabled=False) if libraries is None else
            SiteQuality(True, True, None, {}, .01, (.49, .51), np.zeros(1, np.uint8),
                        np.array([2.]), ("r5",)))
    assessment = Assessment(
        "input", directory.name, _IDS, bp, site, libraries, None, fit,
        np.array([0]), np.empty(0), np.empty(0, np.int64), np.array([True]), np.array([16]), np.array([len(_IDS)]),
        np.array([.02]), np.array([[.2, .6, .2]]), np.array([-1]), np.array([0]), np.array([0]),
        np.array([""]))
    write_tables(directory, assessment)
    return directory


def _read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream, dialect="excel-tab"))


def test_stream_maximum_and_ceiling_use_only_flagged_contigs(tmp_path):
    off = _contig(tmp_path/"off", None)
    a = _contig(tmp_path/"a", [(20.,.07,.20), (20.,.12341,.12341), (None,None,None), (0.,None,.20)])
    b = _contig(tmp_path/"b", [(20.,.07,.07), (20.,.12342,.20), (21.,.08,.10), (3.,.08,.08)])
    c = _contig(tmp_path/"c", [(1.,.22,.22), (None,None,None), (0.,None,.10), (None,None,None)])
    output = tmp_path/"flagged.tsv"
    # Two close recorded amplitudes can round to the same four decimal places.
    # Only the higher one can determine the ceiling indicator for sample 001.
    write_flags(output, iter((off,a,b,c)), iter(_IDS))
    assert _read(output) == [_HEADER, ["NA","2","3","0.07","1"],
                             ["001","2","2","0.12342","0"], ['q"\tλ',"1","2","0.08","0"]]
    backward = tmp_path/"reverse.tsv"
    write_flags(backward, (c,b,a,off), _IDS[::-1])
    assert _read(backward) == [_HEADER, *_read(output)[:0:-1]]
    with pytest.raises(FileExistsError):
        write_flags(output, (), _IDS)


def test_unavailable_amplitudes_and_literal_ids(tmp_path):
    # Exercise the report boundary directly, including a historical "NA"
    # placeholder in a numeric column and the same literal as a sample name.
    names = ("NA", "all missing", "zero")
    folders = [tmp_path/"x", tmp_path/"y"]
    for folder, rows in zip(folders, (
        [("NA","1","","inf","1"), ("all missing","1","20","NA","1"), ("zero","1","18","0","")],
        [("NA","0","nan",".2","1"), ("all missing","1","19","",""), ("zero","0","0",".10","0")],
    ), strict=True):
        folder.mkdir()
        with (folder/"libraries.tsv").open("x", encoding="utf-8", newline="") as out:
            table = csv.writer(out, dialect="excel-tab")
            table.writerow(("sample","flagged","score","amplitude","amplitude_at_ceiling"))
            table.writerows(rows)
    output = tmp_path/"flags.tsv"
    write_flags(output, folders, names)
    assert _read(output) == [_HEADER, ["NA","1","1","",""], ["all missing","2","2","",""],
                             ["zero","1","2","0.0",""]]


def test_header_always_published_even_if_all_assessments_skipped(tmp_path):
    skipped = _contig(tmp_path/"skipped", None)
    clean = _contig(tmp_path/"clean", [(0.,None,.22)]*len(_IDS))
    for i, folders in enumerate(([], [skipped], [skipped,clean])):
        output = tmp_path/f"flags-{i}.tsv"
        write_flags(output, folders, _IDS)
        assert _read(output) == [_HEADER]
