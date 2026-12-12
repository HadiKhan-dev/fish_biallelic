"""Read-state map frames keep their sample-specific class widths and cache bindings."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
from haplotype_reconstruction.science.painting.read_inputs import ReadEmissionBuilder
from haplotype_reconstruction.science.pedigree.map_scale_chains import frame_loglik
from haplotype_reconstruction.science.pedigree.map_scale_operators import full_sib
from haplotype_reconstruction.science.pedigree.map_scale_reads import ContigReads, FrameSites, ReadFrames
from haplotype_reconstruction.science.shared.reads import ReadSurvival, no_survival
from tests.methods.painting import _builders as builders


@pytest.mark.parametrize("foreign", [False, True])
def test_frame_cache_reuses_permuted_labels_and_gives_a_library_without_sharing_full_frames(foreign):
    """Sample 2's library shows no read sharing: it is the zero-survival case of the same chain and has the same
    frames (and, with a foreign share, the same foreign class) as the others. It never bypasses the read state."""
    params = ReadStateParameters()
    positions = np.arange(1, 10, dtype=np.int64) * 12
    counts = np.array(
        [[[2, 1], [1, 2], [3, 0]] * 3, [[1, 3], [2, 2], [4, 0]] * 3, [[2, 0], [0, 2], [2, 1]] * 3],
        dtype=np.int32,
    )
    allele = np.linspace(0.08, 0.92, 4 * len(positions)).reshape(4, -1)
    background = np.full(len(positions), 0.5)
    cohort = builders.flat_cohort(len(counts), len(positions))
    gl = np.linspace(0.02, 0.98, len(counts) * len(positions) * 3).reshape(len(counts), len(positions), 3)
    # a carry of 90 bp: reads survive the 12 bp site gaps with probability 0.88 (neither 0 nor 1)
    survival = ReadSurvival(np.array([90.0]), np.array([1.0 / 90]), 0.0, "fitted", carry_bp=90.0)
    builder = ReadEmissionBuilder(
        builders.builder(cohort), counts, positions, survival, np.full(3, 0.01), np.full(3, 2.0),
        cohort, 0, params, library=np.array([0, 0, 1]), survivals=[survival, no_survival(params)],
        foreign_read_share=0.08 if foreign else 0.0, corrected_rows=(1,),
    )
    bins = FrameSites(
        0, positions, allele, background, np.array([0, 3, 6]), np.array([3, 6, 9]), 5,
        window_index=np.array([0, 0, 1], dtype=np.int64),
    )
    config = builders.config(read_classes=3)
    evidence = SimpleNamespace(positions=positions, likelihoods=gl, observed=np.ones(gl.shape[:2], dtype=bool))
    loaded = []

    def load(contig):
        loaded.append(contig)
        return ContigReads(evidence, builder, config, 0.01, 0.0)

    read = ReadFrames((bins,), np.arange(len(counts)), load)
    rows, selected = np.array([0, 0, 1, 2]), np.array([0, 2, 1, 1])
    labels = np.repeat([[0, 1, 2, 3]], len(rows), axis=0)
    first = np.array([True, False, True, True])
    classes = read.prepare([(0, rows, selected, labels)])
    swapped = labels[:, [1, 0, 2, 3]]
    assert read.prepare([(0, rows, selected, swapped)]) == classes
    assert loaded == [0]
    assert read.statistics() == dict(loads=1, requests=8, computed=4, classes=classes,
                                     rows_bypassed=0, rows_with_reads=3)
    assert read.class_count(0, np.array([2])) == classes
    frames, entry = read.emissions(0, rows, selected, labels, first, classes)
    # dense frame matrices whatever the share: the foreign class is the last class of the read matrices
    assert frames.shape == (len(rows), 26, classes, classes)
    assert entry.shape == (len(rows), classes) and classes == (4 if foreign else 3)
    assert_allclose(entry.sum(axis=1), np.ones(len(rows)), atol=1e-8)
    if foreign:
        # Row 0's second frame (bin 2) enters with the law after its first frame's bin: the component's entry law
        # carried through bin 0, not the fresh-entry class law of the site before bin 1.
        _, composed, laws = builder.chain_parts(np.arange(len(positions)), slice(0, len(counts)))
        carried = laws[0, 0].copy()
        for site in range(3):
            carried = carried @ composed[site, 0]
        # a product of three small matrices: 1e-12 is far above its rounding
        assert_allclose(entry[1], carried, rtol=1e-12, atol=1e-14)
        assert abs(entry[1, -1] - laws[2, 0, -1]) > 1e-4    # the two laws differ at this share (0.08)
    if foreign:
        # Row 0's second frame (bin 2) enters with the law after its first frame's bin: the component's entry law
        # carried through bin 0, not the fresh-entry class law of the site before bin 1.
        _, composed, laws = builder.chain_parts(np.arange(len(positions)), slice(0, len(counts)))
        carried = laws[0, 0].copy()
        for site in range(3):
            carried = carried @ composed[site, 0]
        # a product of three small matrices: 1e-12 is far above its rounding
        assert_allclose(entry[1], carried, rtol=1e-12, atol=1e-14)
        assert abs(entry[1, -1] - laws[2, 0, -1]) > 1e-4    # the two laws differ at this share (0.08)
    flipped, flipped_entry = read.emissions(0, rows, selected, swapped, first, classes)
    # Swapping one parent's homologue labels exchanges its two state rows, preserving the symbol weights.
    assert_allclose(flipped[:, 2], frames[:, 7], atol=1e-10)
    assert_allclose(flipped_entry, entry, atol=1e-10)
    scores = frame_loglik(np.array([0, 2, 3, 4]), positions[np.array([1, 7, 4, 4])].astype(float),
                          full_sib(frames), entry, np.array([2.0, 6.0]), np.array([0.0, 0.02]))
    assert scores.shape == (3, 2, 2) and np.isfinite(scores).all()
