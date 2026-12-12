"""PR19 (4.34): the painting product's decoded pair path and top pair masses survive a partial progress restore and the
stage records (the current schema)."""

import numpy as np
import pytest

from haplotype_reconstruction.contracts.painting import PAINTING_SCHEMA
from haplotype_reconstruction.science.painting.diagnostics import summarise
from haplotype_reconstruction.science.painting.parameters import PAIR_MASS_TOP
from haplotype_reconstruction.stages.painting import records
from haplotype_reconstruction.stages.painting.compute import PROGRESS_BLOCK_SAMPLES, paint_chromosome
from haplotype_reconstruction.stages.painting.tasks import _Progress
from haplotype_reconstruction.store.container import CheckpointFile
from tests.methods.painting import _builders as pb

pytestmark = pytest.mark.method_unit("pr19")

NEW_FIELDS = ("paths", "pair_states", "pair_masses")


def _case(n_samples=20):
    """Two founders exchanged at site 30 (label continuity's planted case) carried by more samples than one progress
    block holds, so a partial restore spans a block boundary."""
    alleles = np.tile([[0, 0, 1, 1, 0], [1, 1, 0, 0, 1]], (1, 12)).astype(np.int8)
    scrambled = alleles.copy()
    scrambled[:2, 30:] = alleles[1::-1, 30:]
    carrier = np.arange(n_samples) % 2
    dosage = 2 * alleles[carrier]
    dosage[::3, 10:20] = 1                                   # some heterozygous stretches: pairs of two classes
    gl = np.full((*dosage.shape, 3), 0.0005)
    np.put_along_axis(gl, dosage[..., None], 0.999, axis=2)
    seen = np.ones_like(dosage, dtype=bool)
    panel = pb.make_panel(scrambled, positions=100_000 * np.arange(1, 61), offsets=(0, 30))
    params = pb.config(
        max_bin_morgans=1.0, max_bin_sites=5, reference_window_morgans=1.0, reference_window_max_bp=10_000_000,
        reference_window_max_sites=10, reference_window_min_sites=1, reference_window_merge_max_morgans=2.0,
    )
    return panel, pb.evidence(gl, seen, pb.flat_cohort(*dosage.shape)), params


def _paint(panel, source, params, **kwargs):
    return paint_chromosome((panel,), source, params, pb.genetic_map(), reverse=False, robustness_epsilon=0.001,
                            site_correlation=0.0, copy_mass=pb.COPY_MASS, **kwargs)


class _Partial:
    """Progress records with the second sample block's decode withheld: that block is decoded again."""

    def __init__(self, inner):
        self.inner = inner

    def load(self, key):
        return None if key.endswith(f"/decode/{PROGRESS_BLOCK_SAMPLES}") else self.inner.load(key)

    def save(self, key, payload):
        return None


def test_pair_summary_survives_partial_restore_and_the_painting_records(tmp_path):
    panel, source, params = _case()
    assert source.likelihoods.shape[0] > PROGRESS_BLOCK_SAMPLES
    file = CheckpointFile(tmp_path / "c1.ckpt", name="c1", kind="contig")
    progress = _Progress(file, "pair-summary-identity")
    whole = _paint(panel, source, params, batch_samples=8, progress=progress)
    resumed = _paint(panel, source, params, batch_samples=3, progress=_Partial(_Progress(file, progress.identity)))
    original, restored = whole.components[0], resumed.components[0]
    n_samples, _, n_bins = original.status.shape
    expected = {
        "paths": (np.int8, (n_samples, 2, n_bins)),
        "pair_states": (np.uint8, (n_samples, n_bins, PAIR_MASS_TOP, 2)),
        "pair_masses": (np.float32, (n_samples, n_bins, PAIR_MASS_TOP)),
    }
    block = slice(0, PROGRESS_BLOCK_SAMPLES)                     # restored from the progress records
    again = slice(PROGRESS_BLOCK_SAMPLES, None)                   # decoded again with another batch size
    for name in NEW_FIELDS:
        dtype, shape = expected[name]
        assert getattr(original, name).dtype == dtype and getattr(original, name).shape == shape, name
        # exact on the restored block: the stored values, read back
        assert np.array_equal(getattr(restored, name)[block], getattr(original, name)[block]), name
        if name == "pair_masses":
            # a fresh computation: within rounding (float32 masses; scientific tolerance, AGENTS 2.6)
            np.testing.assert_allclose(getattr(restored, name)[again], getattr(original, name)[again], rtol=1e-6,
                                       atol=1e-7)
        else:
            assert np.array_equal(getattr(restored, name)[again], getattr(original, name)[again]), name   # discrete
    assert np.all(original.paths[original.eligible] >= 0) and np.all(original.paths[~original.eligible] == -1)
    assert np.any(original.pair_states[..., 0] != original.pair_states[..., 1])     # two-class pairs occur
    records.write(file, "pair-summary-painting", resumed, summarise(resumed))
    loaded = records.load(file, "pair-summary-painting", emissions=False)
    assert loaded is not None and loaded.schema == PAINTING_SCHEMA == 6
    assert np.array_equal(loaded.components[0].bins.window_index, original.bins.window_index)
    for name in NEW_FIELDS:
        value = getattr(loaded.components[0], name)
        assert value.dtype == expected[name][0], name
        assert np.array_equal(value, getattr(original, name)), name                   # exact: stored and read back
    # The published calls (4.36, discrete): the same after a partial restore, and read back exactly.
    for name in ("published_status", "published_member_ids"):
        assert np.array_equal(getattr(restored, name), getattr(original, name)), name
        assert np.array_equal(getattr(loaded.components[0], name), getattr(original, name)), name
    assert loaded.components[0].member_sets == original.member_sets
