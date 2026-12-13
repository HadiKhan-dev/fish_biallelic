"""OU26: meiosis (docs/methods/simulation.md#ou26).

The crossover law on both branches (exponential gaps without a map, Poisson uniform in genetic distance with one),
the transmission convention at a crossover exactly on a marker and at the terminal marker, mutation flips, and the
draw order (starting homologue, crossovers, mutations; zero distance draws no crossover).
"""

import numpy as np
import pytest
from scipy import stats

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.simulation.haplotypes import alleles, founder_mosaic, transmit
from haplotype_reconstruction.simulation.pedigree import gamete

pytestmark = pytest.mark.method_unit("ou26")

# Two source haplotypes: source 0 carries REF and source 1 ALT at every marker, so a gamete's alleles name the
# parental homologue it copied at each marker.
def _parent(positions):
    return [founder_mosaic(float(positions[0]), 0, 0), founder_mosaic(float(positions[0]), 1, 1)]


def _source_panel(sites):
    return np.vstack((np.zeros(sites, np.int8), np.ones(sites, np.int8)))


def _gametes(positions, n, seed, **kwargs):
    rng = np.random.default_rng(seed)
    parent = _parent(positions)
    return [gamete(parent, parent, positions, rng=rng, **kwargs) for _ in range(n)]


def test_transmission_follows_crossover_parity_with_markers_on_a_crossover_moving():
    # Marker k copies homologue (first + #crossovers <= position_k) mod 2: a marker exactly on a crossover belongs to
    # the new homologue; a crossover on the final marker gives a one-marker final segment.
    rng = np.random.default_rng(4)
    positions = np.sort(rng.choice(np.arange(1, 100_000), size=300, replace=False)).astype(np.int64)
    panel = _source_panel(len(positions))
    parent = _parent(positions)
    for trial in range(20):
        on_markers = rng.choice(positions, size=3, replace=False).astype(float)
        between = rng.uniform(positions[0], positions[-1], size=3)
        events = np.sort(np.r_[on_markers, between, positions[-1]])
        first = int(trial % 2)
        child = alleles(transmit(parent, first, events, [], positions), panel, positions)
        expected = (first + np.searchsorted(events, positions, side="right")) % 2
        np.testing.assert_array_equal(child, expected)


def test_starting_homologue_is_the_first_draw():
    # Without crossovers (zero fallback rate) and mutations (negligible rate), the gamete copies the homologue named by
    # the stream's first draw.
    positions = 1 + 1000 * np.arange(50, dtype=np.int64)
    panel = _source_panel(len(positions))
    for seed in range(12):
        parent = _parent(positions)
        result = gamete(parent, parent, positions, recombination_rate=0.0, mutation_rate=1e-15,
                        rng=np.random.default_rng(seed))
        expected = int(np.random.default_rng(seed).choice([0, 1]))
        np.testing.assert_array_equal(alleles(result[0], panel, positions), np.full(len(positions), expected))
        assert len(result[2]) == 0


def test_zero_distance_consumes_no_crossover_draws():
    # A zero fallback rate (no map) and a map with zero genetic length both draw no crossover: the stream then serves
    # the same mutation draws, and both leave the generator in the same state; a positive length draws.
    positions = 1 + 50 * np.arange(400, dtype=np.int64)
    parent = _parent(positions)
    flat = ChromosomeGeneticMap("c", positions_bp=[0.0, 1e6], map_cm=[3.0, 3.0])
    results, states = [], []
    for kwargs in (dict(recombination_rate=0.0), dict(recombination_rate=1e-6, chromosome_map=flat)):
        rng = np.random.default_rng(99)
        results.append(gamete(parent, parent, positions, mutation_rate=0.05, rng=rng, **kwargs))
        states.append(rng.bit_generator.state["state"])
    assert states[0] == states[1]
    np.testing.assert_array_equal(results[0][0].flips, results[1][0].flips)
    assert len(results[0][0].flips) > 0  # mutations were drawn (rate 0.05 per site over 400 sites)
    rng = np.random.default_rng(99)
    gamete(parent, parent, positions, recombination_rate=1e-4, mutation_rate=0.05, rng=rng)
    assert rng.bit_generator.state["state"] != states[0]


def test_no_map_crossovers_are_a_poisson_process_in_whole_bp():
    # Gaps are exponential at the per-bp rate, rounded up: crossovers form (approximately, to 1 bp) a Poisson process
    # of intensity rate on (first marker, last marker], recorded only inside it, in whole bp.
    rate, n = 1e-7, 4000
    positions = 1 + 10_000 * np.arange(1001, dtype=np.int64)  # 10 Mb: 1 Morgan expected
    events = [g[2] for g in _gametes(positions, n, 5, recombination_rate=rate, mutation_rate=1e-15)]
    counts = np.array([len(e) for e in events])
    every = np.concatenate(events)
    span = positions[-1] - positions[0]
    # 4000 gametes with Poisson(1) counts: sd of the mean and of the variance ~0.016 and ~0.03.
    assert counts.mean() == pytest.approx(rate * span, abs=0.07)
    assert counts.var() == pytest.approx(rate * span, abs=0.15)
    assert np.all((every > positions[0]) & (every <= positions[-1]))
    assert np.all(every == np.round(every))
    # Positions uniform over the span (~4000 points: KS p-value far above 1e-4 unless the law is wrong).
    assert stats.kstest((every - positions[0]) / span, "uniform").pvalue > 1e-4


def test_map_crossovers_are_poisson_uniform_in_genetic_distance():
    # With a map: a Poisson number with mean the contig's Morgans, uniform in genetic coordinate; the interval with
    # 1.0 M of the 1.1 M receives 1/1.1 of the events, and positions are continuous (not whole bp).
    positions = 1 + 10_000 * np.arange(1000, dtype=np.int64)
    chromosome = ChromosomeGeneticMap("c", positions_bp=[0.0, 5e6, 1e7], map_cm=[0.0, 10.0, 110.0])
    morgans = chromosome.interval_morgans(float(positions[0]), float(positions[-1]))
    events = [
        g[2] for g in _gametes(positions, 4000, 6, recombination_rate=0.0, mutation_rate=1e-15,
                               chromosome_map=chromosome)
    ]
    counts = np.array([len(e) for e in events])
    every = np.concatenate(events)
    # Poisson(~1.1): sd of the mean ~0.017, of the variance ~0.04.
    assert counts.mean() == pytest.approx(morgans, abs=0.07)
    assert counts.var() == pytest.approx(morgans, abs=0.17)
    high = every >= 5e6
    expected_high = chromosome.interval_morgans(5e6, float(positions[-1])) / morgans
    # ~4400 events: sd of the share ~0.004.
    assert high.mean() == pytest.approx(expected_high, abs=0.02)
    # Linear map inside the high interval: uniform in bp there.
    assert stats.kstest((every[high] - 5e6) / (positions[-1] - 5e6), "uniform").pvalue > 1e-4
    assert np.mean(every != np.round(every)) > 0.99


def test_duplicate_mutation_indices_flip_once():
    # Direct site-level Binomial mutation sampling emits distinct sorted marker indices and flips each selected
    # marker once; rate 0 flips nothing (without dividing by zero) and rate 1 flips every marker once.
    positions = 1 + 100 * np.arange(200, dtype=np.int64)
    panel = _source_panel(len(positions))
    for seed in range(5):
        parent = _parent(positions)
        child_zero, _, ev_zero = gamete(
            parent, parent, positions, recombination_rate=0.0, mutation_rate=0.0, rng=np.random.default_rng(seed)
        )
        assert len(ev_zero) == 0 and len(child_zero.flips) == 0
        child_all, _, ev_all = gamete(
            parent, parent, positions, recombination_rate=0.0, mutation_rate=1.0, rng=np.random.default_rng(seed)
        )
        first = int(np.random.default_rng(seed).choice([0, 1]))
        assert len(ev_all) == 0
        assert np.all(alleles(child_all, panel, positions) != first)
        np.testing.assert_array_equal(child_all.flips, np.arange(len(positions), dtype=np.int64))
        child, _, events = gamete(
            parent, parent, positions, recombination_rate=0.0, mutation_rate=0.5, rng=np.random.default_rng(seed)
        )
        flipped = alleles(child, panel, positions) != first
        assert len(events) == 0
        np.testing.assert_array_equal(child.flips, np.flatnonzero(flipped))
        np.testing.assert_array_equal(child.flips, np.unique(child.flips))


def test_mutation_rate_law():
    # Mutations act directly per marker site with Binomial(L, p) distinct flips, invariant to physical bp spacing
    # (no gap-snapping inflation) and uniform across all markers including index 0.
    rate = 0.01
    sparse = 1 + 10_000 * np.arange(500, dtype=np.int64)
    dense = 1 + 10 * np.arange(500, dtype=np.int64)
    flips_sparse = [len(g[0].flips) for g in _gametes(sparse, 600, 8, recombination_rate=0.0, mutation_rate=rate)]
    flips_dense = [len(g[0].flips) for g in _gametes(dense, 600, 8, recombination_rate=0.0, mutation_rate=rate)]
    # Identical site count and seed draw the exact same site-level mutations regardless of physical spacing.
    np.testing.assert_array_equal(flips_sparse, flips_dense)
    expected = len(sparse) * rate
    # 600 gametes of Binomial(500, 0.01): mean 5.0, sd of the sample mean ~0.09.
    assert np.mean(flips_sparse) == pytest.approx(expected, abs=0.4)


@pytest.mark.method_unit("ou24")
def test_child_seed_block_and_maternal_then_paternal_gametes():
    # The master stream's first draw seeds the structure (random cohorts); each cohort then draws an int64 [C, n]
    # contig-by-child seed block; a child's maternal gamete and then its paternal gamete come from one stream
    # seeded by its block entry. Reproduce cohort 1 of a planned two-contig simulation from these rules.
    import random

    from haplotype_reconstruction.simulation.parameters import MUTATION_RATE_PER_BP
    from haplotype_reconstruction.simulation.pedigree import pair_founders
    from tests.methods.simulation._builders import plan

    seed, rate = 2024, 50.0
    result = plan(seed=seed, contigs=("c1", "c2"), cohorts=(5, 4), rate_cm_per_mb=rate)
    master = np.random.default_rng(seed)
    random.Random(int(master.integers(0, 2**31)))
    block = master.integers(0, 2**63, size=(2, 5), dtype=np.int64)
    for c, task in enumerate(result.contigs):
        founders = pair_founders([founder_mosaic(task.panel.positions[0], int(h), int(h)) for h in task.panel.source_id])
        for i in range(5):
            mother = int(result.generated.parent1[i].split("_")[1])
            father = int(result.generated.parent2[i].split("_")[1])
            rng = np.random.default_rng(int(block[c, i]))
            kwargs = dict(recombination_rate=rate / 1e8, mutation_rate=MUTATION_RATE_PER_BP, rng=rng)
            maternal = gamete(founders[mother], founders[mother], task.positions, **kwargs)
            paternal = gamete(founders[father], founders[father], task.positions, **kwargs)
            for slot, expected in enumerate((maternal, paternal)):
                observed = task.offspring[i][slot]
                np.testing.assert_array_equal(observed.starts, expected[0].starts)
                np.testing.assert_array_equal(observed.source, expected[0].source)
                np.testing.assert_array_equal(observed.flips, expected[0].flips)
