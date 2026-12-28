"""Portable limits and publication of simulated allele depths."""

import numpy as np
import pysam
import pytest

from haploom.simulation import Observations, simulate_cross
from haploom.variants import write_variants

MAX_INT32 = 2**31 - 1


@pytest.fixture(params=[".vcf", ".bcf"])
def destination(tmp_path, request):
    return tmp_path / ("cross" + request.param)


def _simulated(contig="chr1", sample="s1"):
    observations, _ = simulate_cross(
        seed=42, replicate=0, contig=contig, positions_bp=[1], intervals_morgans=[],
        founders={"private": [[0, 1]]}, offspring=[], observed=[("private", sample, 3)], error_rate=0.01,
    )
    return observations


def test_position_and_depth_limits_apply_to_each_component(destination):
    # Literal simulator-shaped int64 draws put both endpoints exactly on the
    # boundary. The last two depth pairs each total more than signed int32.
    observations = Observations(
        "scaffold_2.1", ("z-9", "A.2"), np.array([1, MAX_INT32], dtype=np.int64),
        np.array([[[0, 0], [MAX_INT32, 1]], [[4, 9], [7, MAX_INT32]]], dtype=np.int64),
    )
    write_variants(destination, observations)
    with pysam.VariantFile(destination) as source:
        assert source.format == destination.suffix[1:].upper()
        assert tuple(source.header.samples) == ("z-9", "A.2")
        first, last = source
        assert (first.contig, first.pos) == ("scaffold_2.1", 1)
        assert (last.contig, last.pos) == ("scaffold_2.1", MAX_INT32)
        assert first.samples["z-9"]["AD"] == (0, 0)
        assert first.samples["A.2"]["AD"] == (4, 9)
        assert last.samples["z-9"]["AD"] == (MAX_INT32, 1)
        assert last.samples["A.2"]["AD"] == (7, MAX_INT32)
    assert list(destination.parent.iterdir()) == [destination]


@pytest.mark.parametrize("position, ref, alt", [
    (MAX_INT32 + 1, 3, 1),
    (2, MAX_INT32 + 1, 0),
    (2, 0, MAX_INT32 + 1),
])
def test_reject_overflow_without_publishing_a_prefix(destination, position, ref, alt):
    observations = Observations(
        "chr1", ("s1",), np.array([1, position], dtype=np.int64),
        np.array([[[2, 3], [ref, alt]]], dtype=np.int64),
    )
    with pytest.raises(ValueError):
        write_variants(destination, observations)
    assert not list(destination.parent.iterdir())


@pytest.mark.parametrize("contig, sample", [
    ("chr1", "plate 1"), ("chr1", "s1\ts2"), ("chr1", "s1\x00a"),
    ("#chr1", "s1"), ("chr1,alt", "s1"), ("chr[1]", "s1"),
    ("chr(1)", "s1"), ("café", "s1"),
])
def test_reject_unrepresentable_public_ids(destination, contig, sample):
    observations = _simulated(contig, sample)
    with pytest.raises(ValueError):
        write_variants(destination, observations)
    assert not list(destination.parent.iterdir())


def test_unsupported_extension_leaves_neighbour_untouched(tmp_path):
    neighbour = tmp_path / "cross.vcf"
    neighbour.write_bytes(b"previous result")
    observations = _simulated()
    with pytest.raises(ValueError):
        write_variants(tmp_path / "cross.vcf.gz", observations)
    assert neighbour.read_bytes() == b"previous result"
    assert list(tmp_path.iterdir()) == [neighbour]


def test_existing_output_is_preserved(destination):
    destination.write_bytes(b"previous result")
    observations = _simulated()
    with pytest.raises(FileExistsError):
        write_variants(destination, observations)
    assert destination.read_bytes() == b"previous result"
    assert list(destination.parent.iterdir()) == [destination]


def test_dangling_symlink_also_occupies_the_output_name(destination):
    # An existence check that follows the link would wrongly see a free name.
    target = destination.parent / "offline"
    destination.symlink_to(target)
    observations = _simulated()
    with pytest.raises(FileExistsError):
        write_variants(destination, observations)
    assert destination.readlink() == target
    assert list(destination.parent.iterdir()) == [destination]
