"""34-01: the paired-read kernel's random stream does not depend on genotypes, so a run with replaced genotypes is
matched to the run without them outside the fragments that cover a replaced site."""
import numpy as np
import pytest

from haplotype_reconstruction.simulation import reads
from haplotype_reconstruction.simulation.design import ReadModel
from haplotype_reconstruction.simulation.reads import _fragment_own_batch_kernel

F_MAX = 1_000  # no fragment is longer, so a replaced site can reach no site farther away than this


def _reads(h0, h1, *, ref_bias, error, dup, seed=7, fragments=6_000):
    positions = np.arange(200, 400_000, 137, dtype=np.int64)
    lo = -F_MAX
    span = int(positions[-1]) + 1 - lo
    edges = np.arange(lo, lo + span + F_MAX, F_MAX, dtype=np.int64)
    first = np.searchsorted(positions, edges[:-1])
    stop = np.searchsorted(positions, edges[1:])
    counts = np.zeros(len(positions), dtype=np.int64)
    alt = np.zeros(len(positions), dtype=np.int64)
    e_f, e_i, e_b = np.empty(0, np.float64), np.empty(0, np.int64), np.empty((0, 0), np.bool_)
    _fragment_own_batch_kernel(
        np.random.default_rng(seed), counts, alt, positions, first, stop, h0, h1, h0, h1, e_f, e_b,
        e_i, e_i, e_f, e_i, 0, fragments, lo, span, 150, 50, F_MAX, 400.0, 60.0, ref_bias, 1.0, error, dup,
    )
    return positions, counts, alt


def _genotypes(seed=3, replaced=30):
    rng = np.random.default_rng(seed)
    n = len(np.arange(200, 400_000, 137))
    h0 = (rng.random(n) < 0.3).astype(np.int8)
    h1 = (rng.random(n) < 0.3).astype(np.int8)
    sites = np.sort(rng.choice(n, size=replaced, replace=False))
    g0 = h0.copy()
    g0[sites] = 1 - g0[sites]  # every replacement changes whether the cell is heterozygous
    return h0, h1, g0, sites


@pytest.mark.parametrize("error, dup", [(0.02, 0.0), (0.02, 0.4), (0.0, 0.4)])
def test_replaced_genotypes_leave_every_other_cell_unchanged_without_reference_bias(error, dup):
    h0, h1, g0, sites = _genotypes()
    _, c_a, a_a = _reads(h0, h1, ref_bias=0.0, error=error, dup=dup)
    _, c_b, a_b = _reads(g0, h1, ref_bias=0.0, error=error, dup=dup)
    other = np.ones(len(h0), dtype=bool)
    other[sites] = False
    np.testing.assert_array_equal(c_a, c_b)  # depths: every cell, the replaced ones included
    np.testing.assert_array_equal(a_a[other], a_b[other])
    assert (a_a[sites] != a_b[sites]).any()  # the replacement itself is read


def test_with_reference_bias_only_fragments_over_a_replaced_site_differ():
    h0, h1, g0, sites = _genotypes()
    positions, c_a, a_a = _reads(h0, h1, ref_bias=0.05, error=0.02, dup=0.4)
    _, c_b, a_b = _reads(g0, h1, ref_bias=0.05, error=0.02, dup=0.4)
    nearest = np.abs(positions[:, None] - positions[sites][None, :]).min(axis=1)
    far = nearest > F_MAX
    assert far.sum() > 1_000
    np.testing.assert_array_equal(c_a[far], c_b[far])
    np.testing.assert_array_equal(a_a[far], a_b[far])
    assert (c_a != c_b).any() or (a_a != a_b).any()


def test_base_error_is_applied_at_homozygous_cells_only_and_at_its_rate():
    h0, h1, _, _ = _genotypes()
    error = 0.05
    _, counts, alt = _reads(h0, h1, ref_bias=0.0, error=error, dup=0.0, fragments=60_000)
    hom_ref = (h0 == 0) & (h1 == 0)
    hom_alt = (h0 == 1) & (h1 == 1)
    for cells, expected in ((hom_ref, error), (hom_alt, 1.0 - error)):
        n = int(counts[cells].sum())
        share = alt[cells].sum() / n
        # binomial standard error; 5 of them is far above Monte Carlo noise and far below the rate itself
        assert abs(share - expected) < 5.0 * np.sqrt(error * (1.0 - error) / n)


@pytest.mark.parametrize("source", ["own", "cohort", "library"])
@pytest.mark.parametrize("bias, duplicate", [(0.0, 0.3), (0.35, 0.0), (0.35, 0.3)])
def test_matched_paired_reads_with_overlapping_mates_and_donors(monkeypatch, source, bias, duplicate):
    """Draws before mapping loss must match in both routes, including chunked donor emissions."""
    positions = 1 + np.arange(600, dtype=np.int64) * 40
    g = np.random.default_rng(73)
    hap = g.integers(0, 2, size=(2, len(positions)), dtype=np.int8)
    donor = g.integers(0, 2, size=hap.shape, dtype=np.int8)
    changed = hap.copy()
    changed[0, 200:218] = 1 - changed[0, 200:218]
    model = ReadModel(read_length_bp=150, fragment_mean_bp=220, fragment_sd_bp=0,
                      error_rate=0.03, reference_bias=bias, foreign_read_share=0.25 if source == "cohort" else 0.0)
    factor = np.linspace(0.8, 1.2, len(positions))
    present = np.ones_like(hap, dtype=bool)
    present[1, 70:85] = False
    donor_present = present[:, ::-1].copy()
    # Keep the fragment batches identical when changing only the hit-buffer limit.
    monkeypatch.setattr(reads, "_batch_size", lambda *args, **kwargs: 10000)

    def simulate(own, cap):
        monkeypatch.setattr(reads, "READ_BATCH_INCIDENCES", cap)
        rng = np.random.default_rng(11)
        cohort = tuple(np.stack((a, b)) for a, b in zip(own, donor, strict=True)) + (0,)
        contamination = (0.25, 1, *donor) if source == "library" else None
        obs = reads._fragment_sample(
            *own, positions, 10., model, 1., factor, rng, batch_key=(11, 0), cohort=cohort,
            contamination=contamination, duplicate=duplicate, present=present,
            cohort_present=np.stack((present, donor_present)), lib_present=donor_present,
        )
        return obs, rng.bit_generator.state

    baseline, state = simulate(hap, 100000)
    other, state_after = simulate(changed, 100000)
    assert state_after == state
    far = np.ones(len(positions), dtype=bool)
    far[194:224] = False
    np.testing.assert_array_equal(baseline[far], other[far])
    assert np.any(baseline[200:218] != other[200:218])
    if not bias:
        np.testing.assert_array_equal(baseline.sum(axis=1), other.sum(axis=1))
    if source != "own":
        chunked, state_chunked = simulate(changed, 73)
        assert state_chunked == state
        np.testing.assert_array_equal(chunked, other)
