"""Replay a controlled cross from biological identities alone."""

import json
from hashlib import blake2b

import numpy as np

from haploom.simulation import simulate_cross

EXPERIMENT = (2**61 + 15, 2**40 + 3, "LG-α")
SITES = np.arange(512)
OFFSPRING = (("H", "P", "Q"), ("S", "P", "Q"), ("C", "H", "S"), ("D", "H", "P"), ("E", "D", "C"))
OBSERVED = (("E", "a", 0.75), ("P", "b", 100), ("D", "c", 1000), ("S", "d", 2))


def _stream(person, event):
    # Read the 128-bit key as two little-endian words. Replay with the
    # installed NumPy so the test needs no version-specific draw table.
    identity = json.dumps([*EXPERIMENT, person, event], separators=(",", ":"))
    digest = blake2b(identity.encode("ascii"), digest_size=16).digest()
    key = np.frombuffer(digest, "<u8").copy()
    return np.random.Generator(np.random.Philox(key=key))


def _arrivals(person, slot):
    rng = _stream(person, slot)
    return rng.integers(2), rng.exponential(size=len(SITES)).cumsum()


def _check_events(actual, expected):
    # Allow accumulation roundoff well below the positive marker spacings.
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)


def _design():
    # Hit the first event exactly, stay on its plateau, then cross two
    # further events in one gap by stopping between events three and four.
    _, events = _arrivals("H", 0)
    gaps = np.full(len(SITES) - 1, 1 / 256)
    gaps[:3] = events[0], 0, events[2:4].mean() - events[0]
    # All 16 ordered configurations of the four founder copies, repeated.
    panel = (SITES[:, None] >> np.arange(4)) & 1
    seed, replicate, contig = EXPERIMENT
    return dict(
        seed=seed, replicate=replicate, contig=contig, positions_bp=1 + SITES**2, intervals_morgans=gaps,
        founders={"P": panel[:, :2], "Q": panel[:, 2:]}, offspring=OFFSPRING, observed=OBSERVED, error_rate=0.025,
    )


def test_private_streams_through_hidden_parent_backcross_and_third_generation():
    design = _design()
    markers = np.r_[0, design["intervals_morgans"].cumsum()]
    founders = np.column_stack(tuple(design["founders"].values()))
    observations, truth = simulate_cross(**design)
    people = ("P", "Q", "H", "S", "C", "D", "E")
    assert truth.individuals == people
    assert truth.parents == tuple(row[1:] for row in OFFSPRING)
    assert observations.samples == ("a", "b", "c", "d")
    labels = np.empty((len(people), len(SITES), 2), int)
    labels[0], labels[1] = (0, 1), (2, 3)
    # Descendants depend on earlier rows. Rank each marker among the
    # replayed events, including a hit at the marker itself.
    for i, (child, first, second) in enumerate(OFFSPRING):
        for slot, parent in enumerate((first, second)):
            start, events = _arrivals(child, slot)
            assert events[-1] > markers[-1]  # The vector covers this whole short map.
            events = events[events <= markers[-1]]
            assert truth.start_copy[i, slot] == start
            _check_events(truth.crossovers_morgans[i][slot], events)
            copy = (start + np.searchsorted(events, markers, side="right")) % 2
            labels[i + 2, :, slot] = labels[people.index(parent), SITES, copy]
    np.testing.assert_array_equal(truth.origins, labels)
    alleles = founders[SITES[:, None], labels]
    np.testing.assert_array_equal(truth.alleles, alleles)

    rows = [6, 0, 5, 3]
    np.testing.assert_array_equal(truth.observed_rows, rows)
    for row, (person, _, mean), ad in zip(rows, OBSERVED, observations.ad, strict=True):
        a, b = alleles[row].T
        depth = _stream(person, "depth").poisson(mean, size=len(SITES))
        # Draw ALT for heterozygotes and discordant reads for homozygotes.
        counts = _stream(person, "alleles").binomial(depth, np.where(a == b, design["error_rate"], 0.5))
        channels = np.column_stack((depth - counts, counts))
        np.testing.assert_array_equal(ad, np.where((a & b)[:, None], channels[:, ::-1], channels))


def test_reordered_founders_siblings_and_samples_with_selected_sites_recoded():
    design = _design()
    original, truth = simulate_cross(**design)
    # At these sites every founder copy agrees. Recoding must exchange
    # the channels even with errors. For heterozygotes the same draw stays ALT.
    flip = np.isin(SITES % 16, [0, 15])[:, None]
    founders = {name: pair ^ flip for name, pair in reversed(design["founders"].items())}
    observed = [(person, f"new{i}", mean) for i, (person, _, mean) in enumerate(reversed(OBSERVED))]
    design.update(founders=founders, offspring=(OFFSPRING[1], OFFSPRING[0], *OFFSPRING[2:]), observed=observed)
    other, reordered = simulate_cross(**design)
    rows = [1, 0, 3, 2, 4, 5, 6]
    assert other.samples == ("new0", "new1", "new2", "new3")
    assert reordered.individuals == ("Q", "P", "S", "H", "C", "D", "E")
    np.testing.assert_array_equal(reordered.observed_rows, [2, 5, 1, 6])
    children = [1, 0, 2, 3, 4]
    np.testing.assert_array_equal(reordered.start_copy, truth.start_copy[children])
    for pair, i in zip(reordered.crossovers_morgans, children, strict=True):
        for actual, expected in zip(pair, truth.crossovers_morgans[i], strict=True):
            _check_events(actual, expected)
    # Exchanging the two founders exchanges labels 0,1 with 2,3.
    np.testing.assert_array_equal(reordered.origins, truth.origins[rows] ^ 2)
    np.testing.assert_array_equal(reordered.alleles, truth.alleles[rows] ^ flip)
    np.testing.assert_array_equal(other.ad, np.where(flip, original.ad[::-1, :, ::-1], original.ad[::-1]))
