"""Only observed counts and the working map reach a controlled transmission calculation."""

from math import log

import numpy as np
import pysam
import pytest

from haploom.genetic_map import load_map
from haploom.simulation import simulate_cross
from haploom.transmission import transmission
from haploom.variants import read_variants, write_variants

# Allow decimal conversion and log-space rounding well below the posterior contrast.
TOL = {"rtol": 1e-9, "atol": 1e-10}


@pytest.fixture
def working_map(tmp_path):
    path = tmp_path / "working.tsv"
    path.write_text("chromosome position_bp map_cm\nchr1 10 0\nchr1 20 11.157177565710488\n")
    return load_map(path, fallback_cm_per_mb=0)


def _changes(ad, gaps):
    # Stipulate a REF complement, a 00/11 donor and 10% error independently
    # of the simulated family. The only missing pairs in these fixtures are wholly absent.
    likelihood = np.ones(ad.shape)
    present = (ad >= 0).all(axis=-1)
    ref, alt = ad[present].T
    likelihood[present] = np.column_stack((0.9**ref * 0.1**alt, 0.5 ** (ref + alt)))
    return transmission([[[0, 0], [1, 1]]], gaps, likelihood, [1]).change_probability


@pytest.mark.parametrize("suffix", [".vcf", ".bcf"])
def test_counts_only_despite_pedigree_phase_and_reported_depth(tmp_path, working_map, suffix):
    text = tmp_path / "hand.vcf"
    text.write_text(
        '##fileformat=VCFv4.3\n##contig=<ID=chr1,length=20>\n'
        '##PEDIGREE=<Derived=F2,Original=G0>\n'
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">\n'
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read depth">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF2\tG0\tF1\n"
        "chr1\t10\t.\tA\tC\t.\tPASS\t.\tGT:AD:DP\t1|1:1,0:8\t0|1:1,0:8\t0|1:1,0:8\n"
        "chr1\t20\t.\tA\tC\t.\tPASS\t.\tGT:AD:DP\t0|0:0,1:8\t1|1:0,0:8\t1|0:.,.:8\n"
    )
    path = text.with_suffix(suffix)
    if suffix == ".bcf":
        with pysam.VariantFile(text) as source, pysam.VariantFile(path, "wb", header=source.header) as out:
            for record in source:
                out.write(record)
    (block,) = read_variants(path, genetic_map=working_map)
    assert block.samples == ("F2", "G0", "F1")
    np.testing.assert_array_equal(block.ad, [[[1, 0], [0, 1]], [[1, 0], [0, 0]], [[1, 0], [-1, -1]]])
    # Parity 0.1. Changed mass = .05(.9×.5 + .5×.1) = .025, stayed = .45(.9×.1 + .5×.5) = .153.
    # If either flank is neutral, the endpoint change retains the prior.
    np.testing.assert_allclose(_changes(block.ad, block.intervals_morgans), [25 / 178, 0.1, 0.1], **TOL)


@pytest.mark.parametrize("suffix", [".vcf", ".bcf"])
def test_hidden_founders_parent_phase_and_generating_map_do_not_pass_through(tmp_path, working_map, suffix):
    # Homozygous parents keep all three children heterozygous. Holding their
    # private identities and depths fixed therefore preserves every AD draw.
    observed = (("private-H", "F2", 5), ("private-S", "G0", 3), ("private-T", "F1", 7))
    realised = []
    for flip, gap in enumerate((0, 64)):
        p = np.array([[0, 0], [flip, flip]])
        founders = {"private-P": p, "private-Q": 1 - p}
        if flip:
            founders["private-R"] = 1 - p
        observations, truth = simulate_cross(
            seed=31, replicate=17, contig="chr1", positions_bp=[10, 20], intervals_morgans=[gap],
            founders=founders, observed=observed, error_rate=0.01,
            offspring=[("private-H", "private-P", "private-R" if flip else "private-Q"),
                       ("private-S", "private-P", "private-Q"), ("private-T", "private-P", "private-Q")],
        )
        assert not hasattr(observations, "intervals_morgans")
        np.testing.assert_array_equal(truth.intervals_morgans, [gap])  # Unchanged input copied to truth.
        np.testing.assert_array_equal(truth.alleles[truth.observed_rows, 1], [[flip, 1 - flip]] * 3)
        # The second parental copy of H originates in founder individual Q (row 1) or R (row 2).
        np.testing.assert_array_equal(truth.origins[truth.observed_rows[0], :, 1] // 2, [1 + flip] * 2)
        realised.append(observations.ad.copy())
        path = tmp_path / f"cross{flip}{suffix}"
        write_variants(path, observations)
        # Inspect the public artifact too. A reader ignoring leaked annotations could hide a bad writer.
        with pysam.VariantFile(path) as source:
            assert "private-" not in str(source.header)
            assert tuple(source.header.samples) == ("F2", "G0", "F1")
            for j, record in enumerate(source):
                assert tuple(record.format) == ("AD",) and not record.info and "private-" not in str(record)
                counts = [record.samples[name]["AD"] for name in source.header.samples]
                np.testing.assert_array_equal(counts, realised[0][:, j])
        (block,) = read_variants(path, genetic_map=working_map)
        assert block.contig == "chr1" and block.samples == ("F2", "G0", "F1")
        np.testing.assert_array_equal(block.positions_bp, [10, 20])
        assert all(x in "ACGT" and y in "ACGT" and x != y for x, y in zip(block.ref, block.alt))
        if not flip:
            labels = block.ref, block.alt
        else:
            assert (block.ref, block.alt) == labels
        np.testing.assert_array_equal(block.ad, realised[0])
        np.testing.assert_array_equal(block.fallback_bp, [0])
        expected_gap = [log(1.25) / 2]
        np.testing.assert_allclose(block.intervals_morgans, expected_gap, **TOL)
        direct = _changes(realised[0], expected_gap)
        np.testing.assert_allclose(_changes(block.ad, block.intervals_morgans), direct, **TOL)
    np.testing.assert_array_equal(*realised)
