"""File-map frames use in-knot genetic distances and aligned observations."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.science.pedigree.map_scale_frames import Frames, file_frames


def test_file_map_trims_extrapolated_frames_and_preserves_each_retained_entry():
    positions = np.array([50, 100, 200, 400, 650, 800], dtype=float)
    weight = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    entries = np.column_stack([weight, 1.0 - weight])
    emissions = np.broadcast_to(entries[:, None, :, None], (len(entries), 5, 2, 2)).copy()
    frames = Frames(
        contig=[0, 1, 2], family=[7, 7, 8], target=[1, 1, 2],
        positions=[positions] * 3, emissions=[emissions] * 3, entry=[entries] * 3,
    )
    chromosomes = {
        0: ChromosomeGeneticMap("chr0", np.array([100, 400, 650]), np.array([1.0, 7.0, 8.0])),
        2: ChromosomeGeneticMap("chr2", np.array([150, 250]), np.array([0.0, 2.0])),
    }
    result = file_frames(frames, chromosomes, free={1})
    assert result.contig == [0] and result.family == [7] and result.target == [1]
    # The first 100 bp inside the knots add 2 cM. The rate drops after 400 bp.
    assert_allclose(result.positions[0], np.array([1.0, 3.0, 7.0, 8.0]) * 1e6, rtol=1e-9)
    assert_array_equal(result.emissions[0], emissions[1:5])  # sliced from the original arrays
    assert_array_equal(result.entry[0], entries[1:5])
