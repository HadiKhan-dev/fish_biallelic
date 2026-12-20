"""OU23: founder materialisation from templates (docs/methods/simulation.md#ou23).

Validation of template axes and masses, the maximum-probability rule with one vector draw per haplotype only where
exact ties exist (in site order), consecutive pairing into diploid founders and the per-contig founder stream.
"""

import numpy as np
import pytest

from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.core.random import stream
from haplotype_reconstruction.simulation.pedigree import materialise_founders, pair_founders
from haplotype_reconstruction.simulation.source import FounderTemplate
from tests.methods.simulation._builders import plan, template

pytestmark = pytest.mark.method_unit("ou23")


def _probabilities(seed, haplotypes, sites, tie_share):
    """float [H, L, 2] masses, tied (equal masses, including (0.5, 0.5) and (2, 2)) at a share of cells."""
    rng = np.random.default_rng(seed)
    first = rng.uniform(0.0, 1.0, (haplotypes, sites))
    second = 1.0 - first
    tied = rng.random((haplotypes, sites)) < tie_share
    first[tied] = second[tied] = rng.choice([0.5, 2.0], size=int(tied.sum()))
    return np.stack((first, second), axis=2), tied


def test_maximum_allele_and_tie_draws_in_haplotype_then_site_order():
    probabilities, tied = _probabilities(1, 5, 300, 0.2)
    tied[2] = False  # fixed-length draw keeps downstream haplotypes invariant to tie counts
    probabilities[2, :, 0] = np.where(probabilities[2, :, 0] == probabilities[2, :, 1], 0.9, probabilities[2, :, 0])
    result = np.asarray(materialise_founders(probabilities, np.random.default_rng(7)))
    reference_rng = np.random.default_rng(7)
    expected = np.argmax(probabilities, axis=2).astype(np.int8)
    for h in range(5):
        tie_breakers = reference_rng.integers(0, 2, size=300, dtype=np.int8)
        if tied[h].any():
            expected[h, tied[h]] = tie_breakers[tied[h]]
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.int8


def test_fixed_length_draws_prevent_tie_rng_desynchronisation():
    probabilities, _ = _probabilities(2, 4, 100, 0.0)
    rng_free = np.random.default_rng(3)
    res_free = np.asarray(materialise_founders(probabilities, rng_free))
    perturbed = probabilities.copy()
    perturbed[0, 5] = [0.5, 0.5]
    rng_tied = np.random.default_rng(3)
    res_tied = np.asarray(materialise_founders(perturbed, rng_tied))
    assert rng_free.bit_generator.state == rng_tied.bit_generator.state
    # Every site other than (0, 5) is identical across tie/non-tie transitions.
    mask = np.ones_like(res_free, dtype=bool)
    mask[0, 5] = False
    np.testing.assert_array_equal(res_free[mask], res_tied[mask])


def test_ties_are_resolved_without_reference_bias():
    # Unknown (0.5, 0.5) cells are drawn uniformly: over 40k tied cells the ALT share is 1/2 (sd 0.0025).
    probabilities = np.full((4, 10_000, 2), 0.5)
    result = np.asarray(materialise_founders(probabilities, np.random.default_rng(11)))
    assert result.mean() == pytest.approx(0.5, abs=0.015)


@pytest.mark.parametrize(
    "bad",
    [
        lambda p: p[:, :, :1],  # not (sites, 2)
        lambda p: np.where(p == p.max(), np.nan, p),
        lambda p: np.where(p == p.max(), -0.1, p),
        lambda p: np.where(np.arange(p.shape[1])[None, :, None] == 3, 0.0, p),  # a site without mass
    ],
)
def test_invalid_masses_are_refused(bad):
    probabilities, _ = _probabilities(4, 2, 10, 0.0)
    with pytest.raises(InputError):
        materialise_founders(bad(probabilities), np.random.default_rng(0))
    with pytest.raises(InputError):
        FounderTemplate(np.arange(1, 11, dtype=np.int64), allele_probabilities=bad(probabilities))


@pytest.mark.parametrize(
    "positions,alleles,kwargs",
    [
        (np.array([1, 2, 2, 4]), np.zeros((2, 4), np.int8), {}),  # not increasing
        (np.array([4, 3, 2, 1]), np.zeros((2, 4), np.int8), {}),
        (np.array([1, 2, 3, 4]), np.zeros((3, 4), np.int8), {}),  # odd haplotype count
        (np.array([1, 2, 3, 4]), np.zeros((2, 3), np.int8), {}),  # site axis mismatch
        (np.array([1.0, 2.0, 3.0, 4.0]), np.zeros((2, 4), np.int8), {}),  # non-integer bp
        (np.array([1, 2, 3, 4]), np.array([[0, -1, 1, 0], [0, 0, 0, 0]], np.int8), {}),  # unknown needs "draw"
        (np.array([1, 2, 3, 4]), np.array([[0, 2, 1, 0], [0, 0, 0, 0]], np.int8), {}),
    ],
)
def test_template_axes_are_validated(positions, alleles, kwargs):
    with pytest.raises(InputError):
        FounderTemplate(positions, alleles=alleles, **kwargs)


def test_unknown_alleles_drawn_only_with_draw():
    positions = np.arange(1, 7, dtype=np.int64)
    alleles = np.array([[0, -1, 1, -1, 0, 1], [1, 1, 1, 1, 1, 1]], np.int8)
    panel = FounderTemplate(positions, alleles=alleles, unknown="draw").materialise(np.random.default_rng(5))
    expected = alleles.copy()
    expected[0, [1, 3]] = np.random.default_rng(5).integers(0, 2, size=2, dtype=np.int8)
    np.testing.assert_array_equal(panel.alleles, expected)


def test_consecutive_haplotypes_pair_into_founders():
    haplotypes = [np.full(3, i, np.int8) for i in range(6)]
    founders = pair_founders(haplotypes)
    assert [[int(h[0]) for h in pair] for pair in founders] == [[0, 1], [2, 3], [4, 5]]
    with pytest.raises(InputError):
        pair_founders(haplotypes[:5])


def test_contigs_with_different_founder_counts_are_refused():
    with pytest.raises(InputError):
        plan(contigs=("a", "b"), templates=[template(1, haplotypes=6), template(2, haplotypes=8)])


def test_each_contig_resolves_ties_from_its_own_founder_stream():
    # Founder haplotypes of contig c come from the stream simulation.founders(seed, c): a contig's founders do not
    # depend on how many contigs follow it, and equal templates on two contigs resolve their ties independently.
    positions = 1 + 1000 * np.arange(400, dtype=np.int64)
    ties = FounderTemplate(positions, allele_probabilities=np.full((6, 400, 2), 0.5))
    one = plan(seed=8, contigs=("a",), templates=[ties])
    three = plan(seed=8, contigs=("a", "b", "c"), templates=[ties, ties, ties])
    np.testing.assert_array_equal(one.contigs[0].panel.alleles, three.contigs[0].panel.alleles)
    for c in range(3):
        expected = materialise_founders(ties.allele_probabilities, stream("simulation.founders", seed=8, index=c))
        np.testing.assert_array_equal(three.contigs[c].panel.alleles, np.asarray(expected))
    assert not np.array_equal(three.contigs[0].panel.alleles, three.contigs[1].panel.alleles)
