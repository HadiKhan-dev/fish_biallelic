"""Latent parent summaries, uninformative starts and mirror ties."""
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.science.relatedness import ancestry, partition, run


@pytest.mark.parametrize("slot", [0, -1])
def test_pair_class_probability_respects_exchangeability(slot):
    def fill(f, u, v, table):
        table.fill(0.0)

    part = SimpleNamespace(laws=np.zeros((6, 1, 1)), slots=[[slot, -1]], _chunked_class=True,
                           _class_family_table_chunked=fill, composition=None)
    labels, p = partition._Partition.slot_classes(part, [0])
    assert labels.tolist() == ([[0, 1]] if slot == -1 else [[-1, 0]])
    # Uniform posterior. Off-diagonal pair events have two orders only for latent slots.
    assert p[0] == pytest.approx(2 / 36 if slot == -1 else 1 / 6, abs=1e-9)


@pytest.mark.parametrize("n", [8, 64, 65])
def test_zero_dosage_signal_has_no_sample_outlier(n):
    g = np.broadcast_to([0.125, 0.75, 0.125], (n, 10, 3)).copy()
    seen = np.ones((n, 10), bool)
    starts, _ = ancestry._spectral_starts(g, seen, seen.astype(float), seen.sum(1), np.zeros(n, bool), 3)
    for z in starts:
        np.testing.assert_allclose(np.ptp(z, axis=0), 0.0, atol=1e-9, rtol=1e-9)


def test_no_preferred_end_of_isolated_tied_pair():
    sites = np.arange(2)
    for p in (np.array([2, 19]), np.array([81, 98])):
        assert not len(run.spaced_sites(sites, p, 20))
        np.testing.assert_array_equal(run.spaced_sites(sites, p, 17), sites)
