"""Regression tests for v4.51.0 simulation fixes (BH10-01, BH10-02, BH10-03, BH10-04, BH10-06)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.simulation import reads, structure
from haplotype_reconstruction.simulation.artefacts import ArtefactModel, draw_stretches
from haplotype_reconstruction.simulation.reads import ReadModel, contamination_levels, read_inputs, read_rows
from haplotype_reconstruction.simulation.structure import DELETION, DUPLICATION, ContigStructure, _check_layout
from haplotype_reconstruction.simulation.validation import validate_artefact_model


def test_bh10_01_empty_contig_read_samplers_and_read_rows():
    """BH10-01: all three read samplers and read_rows handle empty contigs (sites == 0) cleanly."""
    h0 = np.zeros((3, 0), dtype=np.int8)
    h1 = np.zeros((3, 0), dtype=np.int8)
    pos = np.zeros(0, dtype=np.int64)

    models = [
        ReadModel(),
        ReadModel(read_length_bp=150, fragment_mean_bp=400, fragment_sd_bp=50),
        ReadModel(long_read_mean_bp=5000, long_read_length_sigma=0.3),
    ]
    for model in models:
        rng = np.random.default_rng(45110)
        inp = read_inputs(h0, h1, pos, depth=4.0, model=model, rng=rng)
        out = read_rows(inp, 0, 3)
        assert out.shape == (3, 0, 2) and out.dtype == np.int64
        # Shape validation still fires when out has wrong shape.
        with pytest.raises(ValueError, match="wrong shape"):
            read_rows(inp, 0, 3, out=np.zeros((2, 0, 2), dtype=np.int64))

    # Direct calls to all three underlying samplers.
    rng = np.random.default_rng(45111)
    s_out = reads._site_sample(h0[0], h1[0], pos, 4.0, models[0], 1.0, None, rng)
    f_out = reads._fragment_sample(h0[0], h1[0], pos, 4.0, models[1], 1.0, None, rng, batch_key=(1, 0))
    l_out = reads._long_read_sample(h0[0], h1[0], pos, 4.0, models[2], 1.0, None, rng, None, batch_key=(1, 0))
    for arr in (s_out, f_out, l_out):
        assert arr.shape == (0, 2) and arr.dtype == np.int64


def test_bh10_02_contamination_levels_single_sample_raises_settings_error():
    """BH10-02: 1-sample explicit contamination without contamination_donors raises SettingsError, not IndexError."""
    model_no_donor = ReadModel(contamination_samples=("S0",), contamination_shares=(0.15,))
    with pytest.raises(SettingsError, match="at least two sequenced samples"):
        contamination_levels(("S0",), model_no_donor, seed=45102)

    # With an explicit unsequenced extra_donor, 1 sequenced sample remains valid.
    model_with_donor = ReadModel(
        contamination_samples=("S0",), contamination_shares=(0.15,), contamination_donors=("D0",)
    )
    shares, donors = contamination_levels(("S0",), model_with_donor, seed=45102, extra_donors=("D0",))
    assert shares.tolist() == [0.15]
    assert donors.tolist() == [1]


def test_bh10_03_draw_stretches_boundary_gap_probability_clamped():
    """BH10-03: boundary (stretch_sites, stretch_cover) passing validation never crashes rng.geometric."""
    sites_val = 1.6923032903719215
    cover_val = 0.6285708212829701
    assert sites_val * (1.0 - cover_val) / cover_val >= 1.0
    assert cover_val / sites_val / (1.0 - cover_val) > 1.0  # old formula overflowed > 1.0
    model = ArtefactModel(enabled=True, stretch_cover=cover_val, stretch_sites=sites_val)
    validate_artefact_model(model)
    covered = draw_stretches(32, model, np.random.default_rng(45103))
    assert covered.shape == (32,) and covered.dtype == np.bool_


def test_bh10_04_tandem_duplication_adjacent_to_deletion():
    """BH10-04: tandem duplication [s, e) with target=e immediately before deletion [e, e2) is valid."""
    # Tandem dup [100, 200) target=200 immediately precedes deletion [200, 300) -> anchor=199, NOT inside deletion!
    _check_layout([DUPLICATION, DELETION], [100, 200], [200, 300], [200, 0], "chr1")
    cs = ContigStructure(
        contig="chr1",
        kind=np.array([DUPLICATION, DELETION], dtype=np.int8),
        start=np.array([100, 200], dtype=np.int64),
        end=np.array([200, 300], dtype=np.int64),
        target=np.array([200, 0], dtype=np.int64),
        carriers=np.ones((2, 2), dtype=bool),
        seed=1,
        paralog_divergence=0.0,
    )
    assert int(cs.anchor[0]) == 199

    # Dispersed duplication [50, 100) with target=200 landing inside deletion [200, 300) MUST still be rejected!
    with pytest.raises(SettingsError, match="inside a deletion"):
        _check_layout([DUPLICATION, DELETION], [50, 200], [100, 300], [200, 0], "chr1")

    # Verify _random_variants also accepts a tandem dup immediately preceding a deletion when drawn.
    class _FixedRng:
        def __init__(self):
            self.p_calls = 0
            self.i_calls = 0

        def poisson(self, _lam):
            # Order: large inv (0), misorder (0), small inv (0), deletions (1), duplications (1)
            counts = (0, 0, 0, 1, 1)
            v = counts[self.p_calls]
            self.p_calls += 1
            return v

        def exponential(self, _mean):
            # Deletion size=100, Dup size=100
            return 100.0

        def integers(self, lo, hi=None):
            # Deletion start=200, Dup start=100
            vals = (200, 100)
            v = vals[self.i_calls]
            self.i_calls += 1
            return v

        def random(self):
            # dispersed = random() < dispersed_fraction (0.0) -> False => tandem (target = start + size = 200)
            return 0.5

    model = structure.StructureModel(
        enabled=True,
        deletion_rate_per_mb=1.0,
        deletion_mean_bp=100.0,
        duplication_rate_per_mb=1.0,
        duplication_mean_bp=100.0,
        dispersed_fraction=0.0,
    )
    kinds, starts, ends, targets = structure._random_variants(model, _FixedRng(), 0, 1000)
    assert kinds == [DELETION, DUPLICATION]
    assert starts == [200, 100] and ends == [300, 200] and targets == [0, 200]


def test_bh10_06_read_inputs_long_read_rejects_unsorted_positions():
    """BH10-06: read_inputs validates sorted positions aligned with haplotypes for long_read_mean_bp too."""
    h0 = np.zeros((2, 3), dtype=np.int8)
    h1 = np.ones((2, 3), dtype=np.int8)
    lr_model = ReadModel(long_read_mean_bp=5000, long_read_length_sigma=0.3)

    with pytest.raises(SettingsError, match="sorted positions"):
        read_inputs(h0, h1, np.array([200, 100, 300], dtype=np.int64), 4.0, lr_model, np.random.default_rng(1))

    with pytest.raises(SettingsError, match="sorted positions"):
        read_inputs(h0, h1, np.array([100, 200], dtype=np.int64), 4.0, lr_model, np.random.default_rng(1))

    # Sorted positions pass cleanly.
    inp = read_inputs(h0, h1, np.array([100, 200, 300], dtype=np.int64), 4.0, lr_model, np.random.default_rng(1))
    assert_array_equal(inp.positions, [100, 200, 300])
