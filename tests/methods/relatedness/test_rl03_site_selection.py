"""rl03: family-site selection: the inclusive minor-frequency gate, the inclusive observed-share threshold on the
floating mean of the Boolean mask, then thinning of the survivors by ``family_site_step``; with a resolved
read-sharing range the thinned sites are spaced so that no two kept sites are closer than the range (evidence.md,
"Relatedness uses the fitted range for B3 spacing when resolved"; an unresolved range arrives as 0)."""

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.relatedness.run import contig_terms
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl03")


def _selected(p, observed, positions, parameters, reach=0):
    """Positions of the family sites the package selects (law q = (1 - p, 0, p), so p = q1 / 2 + q2 exactly)."""
    p = np.asarray(p, dtype=np.float64)
    cohort = np.stack([1 - p, np.zeros_like(p), p], axis=1)
    gl = np.ones(observed.shape + (3,))
    evidence = B.evidence(gl, observed, cohort, positions, reach=reach)
    terms = contig_terms(evidence, ChromosomeGeneticMap("c"), parameters, outlier_rate=0.0)
    return terms.positions.astype(np.int64).tolist()


def _reference(p, observed, positions, maf, minimum, step, reach):
    keep = (np.minimum(p, 1 - p) >= maf) & (observed.mean(axis=0) >= minimum)
    sites = list(np.flatnonzero(keep)[::step])
    spaced = sites[:1]
    for s in sites[1:]:
        if positions[s] - positions[spaced[-1]] >= reach:
            spaced.append(s)
    return [int(positions[s]) for s in spaced]


def test_gates_are_inclusive_at_both_thresholds():
    # Both threshold allele frequencies and their complements are exact binary fractions.
    p = np.array([0.0625, 0.04, 0.5, 0.5, 0.9375, 0.5])
    observed = np.ones((4, 6), dtype=bool)
    observed[2:, 2] = False  # 2 of 4 observed: exactly the 0.5 threshold, kept
    observed[1:, 3] = False  # 1 of 4: dropped
    positions = np.arange(6) * 1000
    parameters = FamilyParameters(minor_allele_frequency=0.0625, minimum_observed=0.5, family_site_step=1)
    assert _selected(p, observed, positions, parameters) == [0, 2000, 4000, 5000]


def test_thinning_takes_every_step_th_survivor_from_the_first():
    p = np.array([0.5, 0.01, 0.5, 0.5, 0.01, 0.5, 0.5, 0.5])
    observed = np.ones((3, 8), dtype=bool)
    positions = np.arange(8) * 1000
    parameters = FamilyParameters(minor_allele_frequency=0.05, minimum_observed=0.5, family_site_step=2)
    # survivors 0, 2, 3, 5, 6, 7 -> every second from the first: 0, 3, 6
    assert _selected(p, observed, positions, parameters) == [0, 3000, 6000]


def test_spacing_keeps_a_site_exactly_at_the_range_and_drops_closer_ones():
    p = np.full(5, 0.5)
    observed = np.ones((2, 5), dtype=bool)
    positions = np.array([0, 150, 200, 299, 450])
    parameters = FamilyParameters(minor_allele_frequency=0.05, minimum_observed=0.5, family_site_step=1)
    # reach 150: 0 kept, 150 (distance exactly 150) kept, 200 and 299 closer than 150 to 150, 450 kept
    assert _selected(p, observed, positions, parameters, reach=150) == [0, 150, 450]
    # an unresolved range arrives as 0: the stride stays alone
    assert _selected(p, observed, positions, parameters, reach=0) == positions.tolist()


@pytest.mark.parametrize("step,reach", [(1, 0), (3, 0), (2, 2500), (5, 900)])
def test_selection_agrees_with_the_documented_rule(rng, step, reach):
    n, sites = 7, 400
    p = rng.choice([0.01, 0.03, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99], size=sites)
    observed = rng.random((n, sites)) < rng.choice([0.3, 0.5, 0.9], size=sites)
    positions = np.cumsum(rng.integers(50, 2000, sites))
    parameters = FamilyParameters(minor_allele_frequency=0.05, minimum_observed=0.5, family_site_step=step)
    want = _reference(p, observed, positions, 0.05, 0.5, step, reach)
    assert _selected(p, observed, positions, parameters, reach=reach) == want
    assert len(want) > 5  # the case exercises the rule
