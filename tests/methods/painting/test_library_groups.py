"""Read-sharing profiles resolve distinct sequencing libraries."""

import numpy as np
import pytest

from haplotype_reconstruction.science.evidence.read_sharing import read_sharing
from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
from haplotype_reconstruction.science.shared.reads import library_groups


@pytest.mark.parametrize("long_library", [True, False])
def test_library_split_needs_distinct_read_carry(long_library):
    rng = np.random.default_rng(452)
    n, blocks, block_sites = 10, 70, 16
    positions = np.arange(1, blocks * block_sites + 1) * 10
    short = rng.poisson(7.0, size=(n, len(positions)))
    if long_library:
        # The same molecules contribute to 16 consecutive sites. The other
        # library has comparable depth and independent molecules at each site.
        covered = np.repeat(rng.poisson(6.0, size=(n, blocks)), block_sites, axis=1)
        second = covered + rng.poisson(1.0, size=covered.shape)
    else:
        # A difference in total depth with the same no-sharing law cannot
        # justify a separate library, even if a two-means candidate splits it.
        second = rng.poisson(14.0, size=short.shape)
    parameters = ReadStateParameters(
        library_lags_bp=(10, 30, 60, 50000), library_seed_lag_bp=50000, library_gaps_bp=(10.0, 40.0, 80.0),
        library_minimum_samples=5, library_levels=1, minimum_sharing_bins=3,
    )
    depths = np.concatenate((short, second))
    library, laws, reports, strengths = library_groups(depths, positions, "chr1", parameters, read_sharing, 4.0)
    if long_library:
        assert len(laws) == 2
        assert len(set(library[:n])) == len(set(library[n:])) == 1
        assert library[0] != library[-1]
        assert laws[library[0]].status == "none"
        assert laws[library[-1]].status == "fitted"
        assert laws[library[-1]].survival(40) > 0.35
        assert reports[0]["accepted"]
        assert len(strengths) == 2 and all(value is not None for value in strengths)
    else:
        assert library.tolist() == [0] * len(depths)
        assert laws == strengths == [None]
        assert all(not report["accepted"] for report in reports)


def test_second_split_and_loss_correction_respect_first_split_strength(monkeypatch):
    """A barely accepted 6+3 split must still pool the strong 3+3 descendants."""
    from dataclasses import replace
    from types import SimpleNamespace

    from haplotype_reconstruction.science.shared import reads
    from haplotype_reconstruction.stages.painting import read_state

    params = ReadStateParameters(detection_z=4.0)
    positions = np.array([1, 101])
    depth = np.repeat(np.arange(9)[:, None], len(positions), axis=1)
    contrast = 4.0

    def sharing(rows, *_):
        key = int(rows[0, 0]), len(rows)
        excess, carry = {
            (0, 9): (0.25, 120), (0, 6): (0.1 + contrast * 0.01, 500),
            (6, 3): (0.1, 5), (0, 3): (0.3, 1000), (3, 3): (0.05, 10),
        }[key]
        return SimpleNamespace(excess=[excess], standard_error=[0.01 / np.sqrt(2)], edges=[0, 100], carry=carry)

    pooled = sharing(depth)
    monkeypatch.setattr(read_state, "_count_inputs", lambda *_: (dict(contig="x"), None, positions, depth))
    monkeypatch.setattr(read_state.evidence_records, "load_read_sharing", lambda *_: pooled)
    monkeypatch.setattr(read_state, "read_sharing", sharing)
    monkeypatch.setattr(reads, "_correlation_curves", lambda *a, rows, **kw: rows)
    monkeypatch.setattr(reads, "_two_means", lambda rows, *_: rows >= len(rows) - 3)
    monkeypatch.setattr(reads, "fit_survival", lambda est, *_: replace(
        reads.no_survival(params), status="fitted", carry_bp=float(est.carry)
    ))
    monkeypatch.setattr(read_state, "check_zero_loss", lambda law, d, rows, *a, **kw: (
        replace(law, loss=0.01 * len(rows)), dict(status="corrected")
    ))
    monkeypatch.setattr(reads, "refit_carry", lambda est, loss: est.carry * (1.0 + loss))
    for contrast, size in ((4.0 - 1e-5, 1), (4.0 + 1e-5, 3), (7.0, 3)):
        laws, strengths = read_state._library_laws(None, "", params)[-2:]
        assert len(laws) == size
        if contrast < 6:
            for law, strength in zip(laws, strengths):
                np.testing.assert_allclose([law.carry_bp, law.loss, strength["applied_loss"]],
                                           [130.8, 0.09, 0.09], rtol=1e-8, atol=1e-9)
        else:
            np.testing.assert_allclose([law.carry_bp for law in laws], [1030.0, 10.3, 5.15], rtol=1e-9)
