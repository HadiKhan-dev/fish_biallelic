"""Public checks of physical read coverage and the boundary between AD and truth."""

from fractions import Fraction

import numpy as np
import pysam
import pytest

from haploom.genetic_map import load_map
from haploom.simulation import simulate_cross
from haploom.transmission import transmission
from haploom.variants import read_variants, write_variants


def _single(bp, alleles, libraries, *, error=0):
    obs, _ = simulate_cross(
        seed=37, replicate=14, contig="c", positions_bp=bp, intervals_morgans=np.zeros(len(bp) - 1),
        founders={"P": alleles}, offspring=[], observed=[("P", "x", libraries)], error_rate=error,
    )
    return obs.ad[0]


@pytest.mark.parametrize("gap, stride, library", [
    (175, 2, {"depth": 1, "read_bp": 150, "fragment_bp": 500}),
    (60_000, 1, {"depth": 1, "read_bp": 120_000}),
])
def test_each_interior_hit_has_a_partner_on_the_same_copy(gap, stride, library):
    # A mate shifted by 350 bp hits exactly the second neighbor, skipping the first.
    # A 120 kb read hits two successive sites exactly 60 kb apart. Neither design
    # can leave an interior hit without one of those two possible partners.
    sites = np.arange(128)
    first = (sites // (2 * stride)) % 2  # Include both coupling and repulsion.
    phase = np.column_stack((first, 1 - first))
    ad = _single(1 + gap * sites, phase, [library])
    by_copy = np.take_along_axis(ad, phase, axis=1)
    assert np.all(by_copy[stride:-stride] <= by_copy[:-2 * stride] + by_copy[2 * stride:])
    # The other geometry's rule does fail on these same observations.
    other = 3 - stride
    assert np.any(by_copy[other:-other] > by_copy[:-2 * other] + by_copy[2 * other:])


def test_touching_overlapping_and_short_inserts_count_each_base_once():
    bp = [1, 3, 101, 200, 201, 351, 10_000, 120_001]
    alleles = [[0, 1], [1, 0], [0, 0], [1, 1]] * 2
    split = [
        {"depth": 1, "read_bp": 100, "fragment_bp": 200},
        {"depth": 2, "read_bp": 150, "fragment_bp": 200},
        {"depth": 3, "read_bp": 250, "fragment_bp": 200},
        {"depth": 4, "read_bp": 200},
    ]
    merged = [{"depth": 10, "read_bp": 200}]
    # These four declarations describe exactly the same sequenced offsets [0, 200).
    np.testing.assert_array_equal(_single(bp, alleles, split, error=0.1), _single(bp, alleles, merged, error=0.1))


@pytest.mark.parametrize("error", [0, 1])
def test_mixed_counts_above_uint32_at_both_coordinate_limits(error):
    bp = [1, 2, 2**63 - 2, 2**63 - 1]
    libraries = ({"depth": 3_000_000_000, "read_bp": 120_000},
                 {"depth": 3_000_000_000, "read_bp": 150, "fragment_bp": 500})
    ad = _single(bp, [[0, 0], [1, 1]] * 2, libraries, error=error)
    assert ad.dtype == np.int64
    # Each component alone is below 2**32. Homozygotes put both in one channel.
    channel = (np.arange(4) % 2) ^ error
    assert (ad[np.arange(4), channel] > 2**32).all()
    assert not ad[np.arange(4), 1 - channel].any()


def test_cumulative_arrivals_may_exceed_int64_when_every_site_fits():
    # Disjoint reads. Each copy contributes about 20 × 2**60 arrivals across
    # the contig, but only the two counts at an individual marker must fit.
    ad = _single(1 + 200 * np.arange(20), np.zeros((20, 2), int), [{"depth": 2**61, "read_bp": 100}])
    assert ((ad[:, 0] > 2**60) & (ad[:, 0] < 2**62)).all()
    assert not ad[:, 1].any()


@pytest.mark.parametrize("libraries", [
    [], [1], {"depth": 1, "read_bp": 150}, [{"depth": 2}], [{"read_bp": 1}],
    [{"read_bp": 1, "depth": 1, "fragment": 4}],
    *[[{"read_bp": 1, "depth": 0, "fragment_bp": x}] for x in (None, False, 0, 2.5, 2**63)],
    *[[{"read_bp": x, "depth": 1}] for x in (True, -1, 0, 1.5, 2**63)],
    *[[{"read_bp": 1, "depth": x}] for x in (False, -1, np.inf, np.nan, Fraction(1, 10**400))],
    [{"read_bp": 1, "depth": 2**62}, {"read_bp": 2, "depth": 2**62}],
])
def test_invalid_library_declarations(libraries):
    with pytest.raises(ValueError):
        _single([1], [[0, 1]], libraries)


def _family():
    p = np.array([[0, 0], [1, 1], [0, 0], [0, 0]])
    return dict(
        seed=107, replicate=3, contig="chr1", positions_bp=[1, 176, 351, 60_351], intervals_morgans=[0, 0, 0],
        founders={"private-P": p, "private-Q": 1 - p}, offspring=[("private-C", "private-P", "private-Q")],
        error_rate=0.1,
    )


def test_public_names_sample_order_and_library_order_do_not_select_draws():
    design = _family()
    mix = [{"depth": 5, "read_bp": 150, "fragment_bp": 500}, {"depth": 3.5, "read_bp": 120_000}]
    scalar = ("private-Q", "a", 7)
    obs, truth = simulate_cross(**design, observed=[("private-C", "z", mix), scalar])
    other, moved = simulate_cross(**design, observed=[("private-Q", "x", 7), ("private-C", "y", tuple(mix[::-1]))])
    legacy, original = simulate_cross(**design, observed=[scalar])
    assert obs.samples == ("z", "a") and other.samples == ("x", "y")
    np.testing.assert_array_equal(other.ad, obs.ad[::-1])
    np.testing.assert_array_equal(moved.observed_rows, truth.observed_rows[::-1])
    np.testing.assert_array_equal(obs.ad[1], legacy.ad[0])
    np.testing.assert_array_equal(truth.origins, original.origins)
    np.testing.assert_array_equal(truth.alleles, original.alleles)


def _support(ad, gaps, flip):
    # Controlled transmission with a stipulated REF complement. Recode it together
    # with the realized AD and both candidate panels. This checks transport only.
    panels = np.array([[[0, 0, 0, 0], [1, 1, 1, 1]], [[0, 1, 0, 1], [1, 0, 1, 0]]])
    ref, alt = np.where(flip[:, None], ad[..., ::-1], ad).transpose(2, 0, 1)
    p = np.array([0.1, 0.5, 0.9])[flip[:, None] + np.arange(2)]
    evidence = p ** alt[..., None] * (1 - p) ** ref[..., None]
    return transmission(panels ^ flip, gaps, evidence, [1, 2])


def test_hidden_intermediate_and_generating_map_stay_out_of_public_variants(tmp_path):
    design = _family()
    mix = [{"depth": 5, "read_bp": 150, "fragment_bp": 500}, {"depth": 3.5, "read_bp": 120_000}]
    design["observed"] = [("private-C", "z", mix), ("private-P", "a", [{"depth": 0, "read_bp": 1}])]
    obs, truth = simulate_cross(**design)
    # The added parent and its parents are homozygous for Q's alleles. The child's
    # ordered alleles stay fixed even though its hidden ancestry and map change.
    # One unused founder moves the second draw across the compiled threshold.
    q = design["founders"]["private-Q"]
    design.update(
        founders=design["founders"] | {"private-R": q, "private-S": q, "unused": q},
        offspring=[("private-H", "private-R", "private-S"), ("private-C", "private-P", "private-H")],
        intervals_morgans=[1, 0, 2],
    )
    other, hidden = simulate_cross(**design)
    np.testing.assert_array_equal(truth.alleles[-1], hidden.alleles[-1])
    assert np.all(truth.origins[-1, :, 1] != hidden.origins[-1, :, 1])
    np.testing.assert_array_equal(other.ad, obs.ad)
    assert obs.ad[0].any() and not obs.ad[1].any()
    working = load_map(None, fallback_cm_per_mb=1)
    gaps = np.diff(obs.positions_bp) / 1e8
    direct = _support(obs.ad, gaps, np.zeros(4, int))
    for sample, suffix in ((obs, ".vcf"), (other, ".bcf")):
        assert set(vars(sample)) == {"contig", "samples", "positions_bp", "ad"}
        path = tmp_path / ("cross" + suffix)
        write_variants(path, sample)
        with pysam.VariantFile(path) as source:
            assert tuple(source.header.formats) == ("AD",)
            assert not any(tag in str(source.header) for tag in ("private-", "read_bp", "fragment_bp"))
            assert all(tuple(row.format) == ("AD",) and not row.info and row.id is None for row in source)
        left, right = read_variants(path, genetic_map=working, block_sites=2)
        assert left.samples == right.samples == ("z", "a")
        ad = np.concatenate((left.ad, right.ad), axis=1)
        np.testing.assert_array_equal(ad, obs.ad)
        np.testing.assert_array_equal(np.r_[left.positions_bp, right.positions_bp], obs.positions_bp)
        restored = _support(ad, np.r_[left.intervals_morgans, right.intervals_morgans], np.array([1, 0, 1, 0]))
        # Allow rounding in the recoded likelihoods, far below a meaningful change in support.
        np.testing.assert_allclose(restored.panel_probability, direct.panel_probability, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(restored.change_probability, direct.change_probability, rtol=1e-9, atol=1e-10)
