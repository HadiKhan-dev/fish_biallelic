"""Independent checks of an explicit cross, its released data and private truth."""

from dataclasses import fields
from math import log

import numpy as np
import pytest

from haploom.scoring import score_diploids
from haploom.simulation import simulate_cross
from haploom.transmission import transmission

OFFSPRING = (("H", "P", "Q"), ("S", "P", "Q"), ("C", "H", "S"), ("D", "H", "P"))
OBSERVED = (("D", "a", 5), ("Q", "b", 0), ("C", "c", 3), ("S", "d", 7))
GAPS = np.r_[0.0, np.ones(64)]


def _design(gaps=GAPS):
    n = len(gaps) + 1
    # Q's homologues are indistinguishable by allele but have different origins.
    founders = {"P": np.tile([0, 1], (n, 1)), "Q": np.zeros((n, 2), int)}
    return dict(
        seed=31, replicate=17, contig="linkage group", positions_bp=np.arange(1, n + 1, dtype=np.int64) ** 2,
        intervals_morgans=np.asarray(gaps), founders=founders, offspring=OFFSPRING, observed=OBSERVED, error_rate=0.1,
    )


def test_trace_two_generations_including_hidden_parent_and_backcross():
    design = _design()
    obs, truth = simulate_cross(**design)
    assert {f.name for f in fields(obs)} == {"contig", "samples", "positions_bp", "ad"}
    assert obs.contig == "linkage group" and obs.samples == ("a", "b", "c", "d")
    np.testing.assert_array_equal(obs.positions_bp, design["positions_bp"])
    np.testing.assert_array_equal(truth.intervals_morgans, GAPS)  # Unchanged input distances.
    assert obs.ad.shape == (4, 66, 2) and obs.ad.dtype.kind in "iu" and (obs.ad >= 0).all()
    assert not obs.ad[1].any()
    assert truth.individuals == ("P", "Q", "H", "S", "C", "D")
    assert truth.parents == (("P", "Q"), ("P", "Q"), ("H", "S"), ("H", "P"))
    np.testing.assert_array_equal(truth.observed_rows, [5, 1, 4, 3])
    assert truth.start_copy.shape == (4, 2) and np.isin(truth.start_copy, [0, 1]).all()
    assert len(truth.crossovers_morgans) == 4

    # Count events at or before each marker directly. Each generation
    # inherits reconstructed labels, never the emitted ones.
    markers = np.r_[0, GAPS.cumsum()]
    sites = np.arange(len(markers))
    origins = np.empty((6, len(sites), 2), int)
    origins[0], origins[1] = (0, 1), (2, 3)
    inherited = False
    for child, parents in enumerate(((0, 1), (0, 1), (2, 3), (2, 0))):
        for slot, parent in enumerate(parents):
            events = truth.crossovers_morgans[child][slot]
            assert events.ndim == 1 and events.dtype.kind == "f" and (np.diff(events) >= 0).all()
            assert ((events > 0) & (events <= markers[-1])).all()
            counts = (events[:, None] <= markers).sum(axis=0)
            copy = (int(truth.start_copy[child, slot]) + counts) % 2
            labels = origins[parent, sites, copy]
            origins[child + 2, :, slot] = labels
            inherited |= np.any((np.diff(counts) == 0) & (np.diff(labels) != 0))
    assert inherited  # Fixture includes a label change with no new crossover.
    np.testing.assert_array_equal(truth.origins, origins)
    np.testing.assert_array_equal(truth.alleles, (origins == 1).astype(int))
    assert not np.shares_memory(obs.ad, truth.alleles)


def test_marker_on_event_and_following_plateau():
    # Place a knot exactly at event one and then event two. Two events
    # in the first gap restore the start copy. Both remain in truth.
    _, original = simulate_cross(**_design())
    events = original.crossovers_morgans[0][0]
    assert len(events) >= 2
    first = int(original.start_copy[0, 0])
    for count in (1, 2):
        knot = events[count - 1]
        _, truth = simulate_cross(**_design([knot, 0, 64 - knot]))
        switch = (first + count) % 2
        np.testing.assert_array_equal(truth.origins[2, :3, 0], [first, switch, switch])
        # Same Poisson arrivals, allowing rounding far below a typical 1 M gap.
        np.testing.assert_allclose(truth.crossovers_morgans[0][0], events, rtol=1e-9, atol=1e-10)


def test_right_extension_and_public_subset_leave_existing_draws_unchanged():
    obs, truth = simulate_cross(**_design())
    short = _design(GAPS[:17])
    short["observed"] = (("C", "new C", 3), ("D", "new D", 5))
    other, prefix = simulate_cross(**short)
    assert other.samples == ("new C", "new D")
    np.testing.assert_array_equal(other.ad, obs.ad[[2, 0], :18])
    np.testing.assert_array_equal(prefix.origins, truth.origins[:, :18])
    np.testing.assert_array_equal(prefix.start_copy, truth.start_copy)
    for pair, full in zip(prefix.crossovers_morgans, truth.crossovers_morgans, strict=True):
        for part, events in zip(pair, full, strict=True):
            # Allow rounding well below the 1 M intervals.
            np.testing.assert_allclose(part, events[events <= 16], rtol=1e-9, atol=1e-10)


def test_distinct_scientific_identities_do_not_reuse_the_same_depth_stream():
    design = _design()
    obs, _ = simulate_cross(**design)
    for change in (dict(seed=31 + 2**32), dict(replicate=17 + 2**32), dict(contig="other")):
        other, _ = simulate_cross(**(design | change))
        assert not np.array_equal(obs.ad[0].sum(axis=1), other.ad[0].sum(axis=1))


def test_noiseless_founders_and_certain_error_reverse_the_count_channels():
    design = _design([0.0] * 7)
    same = np.array([[0, 0], [1, 1]] * 4)
    design.update(founders={"P": same, "Q": same}, offspring=(), observed=(("P", "x", 100000), ("Q", "y", 100000)))
    clean, _ = simulate_cross(**(design | dict(error_rate=0)))
    reverse, _ = simulate_cross(**(design | dict(error_rate=1)))
    assert not clean.ad[:, ::2, 1].any() and not clean.ad[:, 1::2, 0].any()
    depths = clean.ad.sum(axis=2)
    assert (depths > 65535).all()  # A 16-bit counter would wrap at this depth.
    assert not np.array_equal(depths[0], depths[1])  # Distinct private IDs with identical designs.
    np.testing.assert_array_equal(reverse.ad, clean.ad[..., ::-1])


def test_same_observations_different_hidden_phase():
    # Both parents are homozygous. Only the child's phase changes at the
    # second marker. A fixed call is correct in one cross and switched in the other.
    design = _design([log(1.25) / 2])
    design.update(offspring=(("H", "P", "Q"),), observed=(("H", "only", 5),))
    calls = np.array([[[0, 1], [0, 1]]])
    observed = []
    for flip in (0, 1):
        p = np.array([[0, 0], [flip, flip]])
        obs, truth = simulate_cross(**(design | dict(founders={"P": p, "Q": 1 - p})))
        observed.append(obs.ad.copy())
        actual = truth.alleles[truth.observed_rows]
        np.testing.assert_array_equal(actual, [[[0, 1], [flip, 1 - flip]]])
        score = score_diploids(actual, calls, [[[0, 1, 0]] * 2], [[1, 1]], [[0]])
        assert (score.genotypes, score.genotype_errors, score.phased_hets, score.covered_pairs) == (2, 0, 2, 1)
        assert (score.phase_site_errors, score.pair_switches, score.switches) == (flip, flip, flip)
    np.testing.assert_array_equal(*observed)


def test_known_complement_conditioning_from_generated_ad():
    design = _design([log(1.25) / 2])
    design["observed"] = (("S", "only", 5),)
    obs, _ = simulate_cross(**design)
    # Controlled P=00/11 and Q=00/00. One ALT copy in the child gives
    # balanced reads. No parent or allele is looked up in the hidden truth.
    evidence = [(0.9**r * 0.1**a, 0.5 ** (r + a)) for r, a in obs.ad[0]]
    (x, y), (u, v) = evidence
    changed, stayed = (x * v + y * u) / 20, 9 * (x * u + y * v) / 20
    result = transmission([[[0, 0], [1, 1]]], design["intervals_morgans"], [evidence], [1])
    # Recode marker two, including the fixed complementary allele and realized AD.
    a, r = obs.ad[0, 1]
    recoded = [evidence[0], (0.5 ** (r + a), 0.1**r * 0.9**a)]
    other = transmission([[[0, 1], [1, 0]]], design["intervals_morgans"], [recoded], [1])
    # Direct products and log-space sums may differ by rounding.
    for answer in (result, other):
        assert answer.change_probability[0] == pytest.approx(changed / (changed + stayed), rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("invalid", [
    dict(positions_bp=[2, 2]), dict(positions_bp=[0, 1]), dict(intervals_morgans=[-0.1]),
    dict(founders={"P": [[0, 2], [0, 1]], "Q": [[0, 0], [0, 0]]}),
    dict(offspring=(("H", "P", "P"), *OFFSPRING[1:])),
    dict(offspring=(("H", "P", "S"), *OFFSPRING[1:])),
    dict(observed=(("C", "x", 5), ("C", "y", 5))), dict(observed=(("C", "x", 5), ("S", "x", 5))),
    dict(observed=(("C", "x", -1),)), dict(error_rate=1.1),
])
def test_invalid_explicit_cross(invalid):
    with pytest.raises(ValueError):
        simulate_cross(**(_design([0.1]) | invalid))


@pytest.mark.parametrize("field", ["positions_bp", "intervals_morgans", "founder"])
@pytest.mark.parametrize("invalid", [True, np.ma.masked])
def test_masked_or_boolean_values_cannot_become_numeric_design_inputs(field, invalid):
    # A mixed list makes array conversion silently coerce a flag to 1.
    design = _design([0.0, 0.1])
    if field == "founder":
        design["founders"]["P"] = [[invalid, 0], [0, 1], [1, 1]]
    elif field == "positions_bp":
        design[field] = [invalid, 2, 3]
    else:
        design[field] = [invalid, 0.1]
    with pytest.raises(ValueError):
        simulate_cross(**design)
