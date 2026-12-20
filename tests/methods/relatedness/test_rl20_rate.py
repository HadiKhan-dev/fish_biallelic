"""rl20: the genome-wide recombination rate from full-sib families and the working map: the estimate on a log-spaced
grid with parabolic refinement on log rate, the gate, the two-level bootstrap kinds, the decision (veto / ignore /
adopt, at least minimum_adoption_families families, rounding to working_digits) and the working map (an adopted
rate replaces only the fallback rate; a map file's own distances never change)."""

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap, GeneticMapSet
from haplotype_reconstruction.science.relatedness import rate as rate_module
from haplotype_reconstruction.science.relatedness.parameters import RateParameters
from haplotype_reconstruction.science.relatedness.rate import RateFit, decide, estimate_rate, rate_grid
from haplotype_reconstruction.science.relatedness.run import ContigTerms, concatenate_terms
from haplotype_reconstruction.science.relatedness.terms import family_terms, scaled_likelihoods
from haplotype_reconstruction.stages.relatedness import working_map

pytestmark = pytest.mark.method_unit("rl20")

CONTIGS = ("a", "b", "c")


def _fit(passed=True, estimate=2.1404, interval=(1.74, 2.58), families=5, sites=9000.0):
    return RateFit(
        estimate, interval, "family_unit", 22, sites, 0.0, (0.1, 200.0), False, np.full(3, estimate), (), {},
        {f: "used" for f in range(families)}, {}, passed, "family x unit interval" if passed else "low material",
        effective_families=float(families),
    )


@pytest.mark.parametrize(
    "fit,supplied,free,mode,decision,warns",
    [
        (_fit(passed=False, estimate=float("nan"), interval=(float("nan"), float("nan")), families=0, sites=float("nan")), 5.0, CONTIGS, "adopt", "kept", False),
        (_fit(), 5.0, (), "adopt", "kept", False),  # every contig has a map file
        (_fit(families=1), 5.0, CONTIGS, "adopt", "kept", True),  # N_eff=1 -> zero shrinkage weight (0 df)
        (_fit(), 5.0, CONTIGS, "veto", "kept", True),
        (_fit(), 5.0, CONTIGS, "ignore", "kept", True),
        (_fit(), 5.0, ("a",), "adopt", "adopted", False),
        (_fit(families=4), 5.0, CONTIGS, "adopt", "adopted", True),  # continuous EB shrinkage at N_eff=4
        (_fit(families=4), 5.0, CONTIGS, "veto", "kept", True),
    ],
)
def test_decision_branches(fit, supplied, free, mode, decision, warns):
    result = decide(fit, CONTIGS, supplied_rate=supplied, map_free_contigs=free, rate_estimate=mode)
    assert result.decision == decision
    assert bool(result.warning) == warns
    if decision == "kept":
        assert result.working_rate_cm_per_mb == supplied  # exact unchanged supplied float
    else:
        lo_b, hi_b = min(supplied, fit.estimate), max(supplied, fit.estimate)
        assert lo_b < result.working_rate_cm_per_mb < hi_b
    if not fit.gate_passed and decision == "kept":
        assert result.decision_reason.startswith("gate failed")
    if warns and fit.used_families < 5:
        assert "at least 5" in result.warning


@pytest.mark.parametrize("estimate", [2.1404123, 12.3456789, 0.9876543, 7.012345])
def test_adopted_rate_keeps_full_float64_precision_without_rounding_cliff(estimate):
    """D03-14 + D03-60: adopt returns full-precision float64 EB-shrunk rate converging to estimate as N_eff grows."""
    fit = _fit(estimate=estimate, interval=(0.95 * estimate, 1.05 * estimate), families=20, sites=20_000.0)
    result = decide(fit, CONTIGS, supplied_rate=50.0, map_free_contigs=CONTIGS, rate_estimate="adopt")
    assert result.decision == "adopted"
    # Full float64 EB shrinkage (not coarsely rounded to 3 significant digits) and close to estimate at N_eff=20.
    lam = rate_module._eb_shrinkage_weight(estimate, fit.interval, 20.0, 20_000.0, RateParameters())
    expected = float(np.exp((1.0 - lam) * np.log(50.0) + lam * np.log(estimate)))
    np.testing.assert_allclose(result.working_rate_cm_per_mb, expected, rtol=1e-9, atol=1e-10)
    assert abs(result.working_rate_cm_per_mb / estimate - 1.0) < 0.02
    assert result.working_rate_cm_per_mb != float(f"{result.working_rate_cm_per_mb:.3g}")


def test_grid_is_log_spaced_and_refinement_finds_a_parabola_vertex():
    parameters = RateParameters(rate_low=0.2, rate_high=50.0, rate_points=48)
    grid = rate_grid(parameters)
    assert len(grid) == 48
    np.testing.assert_allclose(grid[[0, -1]], [0.2, 50.0], rtol=1e-9)
    # Tolerance above float ULP/FMA/SIMD drift, well below grid step scale.
    np.testing.assert_allclose(np.diff(np.log(grid)), np.log(250.0) / 47, rtol=1e-9, atol=1e-10)
    for true in (0.7, 3.3, 17.0):
        ll = -2.5 * (np.log(grid) - np.log(true)) ** 2
        # a parabola in log rate through three grid points is recovered exactly up to rounding
        np.testing.assert_allclose(rate_module._grid_argmax(grid, ll), true, rtol=1e-9)
    edge = -np.log(grid)  # increasing toward the low edge: the grid point is returned
    assert rate_module._grid_argmax(grid, edge) == grid[0]


def _tables(rng, families, units, peak):
    """Composite tables [F, U, E=1, A=1, R] whose per-family maxima sit at ``peak`` on a 30-point grid."""
    grid = rate_grid(RateParameters(rate_points=30))
    shape = -(np.log(grid) - np.log(peak)) ** 2
    X = shape[None, None, None, None, :] * rng.uniform(1.0, 3.0, size=(families, units, 1, 1, 1))
    return X, grid


@pytest.mark.parametrize("families,units,kind", [(2, 6, "family_unit"), (6, 3, "family"), (4, 4, "none")])
def test_bootstrap_kind_follows_material_then_families(rng, families, units, kind):
    X, grid = _tables(rng, families, units, 4.0)
    parameters = RateParameters(rate_points=30, bootstrap_replicates=50, minimum_interval_units=5)
    interval, got = rate_module._bootstrap(X, grid, parameters)
    assert got == kind
    if kind == "none":
        assert np.isnan(interval).all()
    else:
        assert interval[0] <= 4.0 <= interval[1]


def _family(rng, contigs=5, sites=800, length=60e6, children=10, rate=4.0, error=0.01):
    """Two sequenced parents (0, 1) and their children with Haldane crossovers at ``rate`` cM/Mb; returns the terms,
    family vector, parent slots and the realised rate (crossovers per Morgan of exposure x rate)."""
    n = 2 + children
    parts, crossovers, morgans = [], 0, 0.0
    for _ in range(contigs):
        positions = np.sort(rng.choice(np.arange(1, int(length)), size=sites, replace=False)).astype(np.float64)
        parents = rng.binomial(1, 0.5, (2, 2, sites))
        genotypes = [parents[0].sum(0), parents[1].sum(0)]
        for _ in range(children):
            child = np.zeros(sites, dtype=np.int64)
            for parent in parents:
                switch = rng.random(sites - 1) < 0.5 * (1 - np.exp(-2 * np.diff(positions) * rate * 1e-8))
                copy = (rng.integers(2) + np.concatenate(([0], np.cumsum(switch)))) % 2
                crossovers += int(switch.sum())
                morgans += (positions[-1] - positions[0]) * rate * 1e-8
                child += parent[copy, np.arange(sites)]
            genotypes.append(child)
        gl = np.full((n, sites, 3), error)
        np.put_along_axis(gl, np.asarray(genotypes)[:, :, None], 1.0, axis=2)
        observed = np.ones((n, sites), dtype=bool)
        p = np.clip(np.asarray(genotypes).mean(0) / 2, 0.05, 0.95)
        child_terms, prior, post = family_terms(gl, observed, p)
        parts.append(ContigTerms(child_terms, prior, post, positions * 5e-8, positions,
                                 scaled_likelihoods(gl, observed).astype(np.float32), observed))
    terms = concatenate_terms(tuple(f"s{i}" for i in range(n)), tuple(f"c{c}" for c in range(contigs)), tuple(parts))
    family = np.asarray([-1, -1] + [0] * children, dtype=np.int64)
    return terms, family, np.asarray([[0, 1]], dtype=np.int64), crossovers / morgans * rate


FAST = RateParameters(rate_points=24, artefacts=((0.0, 20.0),), error_rates=(0.0, 0.01), bootstrap_replicates=200,
                      minimum_determined_sites=500.0)


def test_estimate_recovers_the_realised_rate_of_a_simulated_sibship(rng):
    terms, family, parents, realised = _family(rng)
    fit = estimate_rate(terms, family, parents, FAST)
    assert fit.status == {0: "used"} and fit.meioses == 20
    assert fit.interval_kind == "family_unit"  # 15 working Morgans of material, one family
    assert fit.interval[0] <= realised <= fit.interval[1]
    assert abs(fit.estimate / realised - 1) < 0.15
    assert fit.gate_passed, fit.gate_reason


def test_families_below_the_information_minimum_are_not_used(rng):
    terms, family, parents, _ = _family(rng, contigs=2, sites=300)
    two = np.full(len(family), -1, dtype=np.int64)
    two[2:4] = 0  # two children with latent parents: information 2 - 2 + 0 = 0
    fit = estimate_rate(terms, two, np.asarray([[-1, -1]], dtype=np.int64), FAST)
    assert fit.status == {0: "too_little_information"}
    assert not fit.gate_passed and fit.gate_reason == "no informative family"


def test_an_adopted_rate_replaces_only_the_fallback_rate():
    mapped = ChromosomeGeneticMap("a", np.asarray([1e6, 3e6]), np.asarray([0.0, 4.0]), default_rate_cm_per_mb=5.0)
    maps = GeneticMapSet({"a": mapped}, default_rate_cm_per_mb=5.0)
    working = maps.with_fallback_rate(2.14)
    a, b = working.for_contig("a"), working.for_contig("b")
    np.testing.assert_array_equal(a.positions_bp, mapped.positions_bp)  # the file's knots: unchanged copies
    np.testing.assert_array_equal(a.map_cm, mapped.map_cm)
    # inside the knots the file's distance (4 cM over 2 Mb); beyond them and on map-free contigs the new rate
    np.testing.assert_allclose(a.interval_morgans(1e6, 3e6), 0.04, rtol=1e-9)
    np.testing.assert_allclose(a.interval_morgans(3e6, 4e6), 2.14e-2, rtol=1e-9)
    np.testing.assert_allclose(b.interval_morgans(0.0, 1e6), 2.14e-2, rtol=1e-9)
    # without adopt the configured maps are the working maps, whatever relatedness decided (no record is read)
    manifest = dict(parameters=dict(relatedness=dict(rate_estimate="veto")), map_identities={"a": "configured"})
    assert working_map.working_maps(None, manifest, maps) is maps
    assert working_map.map_identity(None, manifest, "a") == "configured"
