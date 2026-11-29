"""ec34 (accretion): valley census. Compared values go to an explicitly supplied sink as typed records; with
collection disabled no diagnostic work is done and no decision changes; typed tie counters are returned; census
output is outside scientific identity."""

import numpy as np
import pytest

from haplotype_reconstruction.core import ties
from haplotype_reconstruction.store.protocol import Derivation

pytestmark = pytest.mark.method_unit("ec34")


def test_records_reach_only_an_explicit_sink_with_a_key():
    received = []
    ties.census("nll", ties.census_key("block", 3, "swap"), [1.5, 2], sink=received.append)
    assert received == [ties.TieCensus("nll", "block/3/swap", (1.5, 2.0))]
    assert isinstance(received[0].values[1], float)
    ties.census("nll", None, [1.0], sink=received.append)  # no key: nothing delivered
    assert len(received) == 1
    assert ties.census_enabled(received.append) and not ties.census_enabled(None)


def test_disabled_collection_does_no_work():
    consumed = []

    def values():
        consumed.append(1)
        yield 1.0

    ties.census("nll", "k", values(), sink=None)
    ties.census("nll", None, values(), sink=lambda record: None)
    assert consumed == []  # the value generator is never advanced


def test_counting_does_not_change_decisions(rng):
    items = list(range(30))
    weights = rng.integers(0, 40, 30) * 2.0**-8
    counter = ties.TieCounter()
    with_counter = ties.class_sort(items, value=lambda i: weights[i], quantum=2.0**-6, counter=counter, kind="cell")
    without = ties.class_sort(items, value=lambda i: weights[i], quantum=2.0**-6)
    assert with_counter == without
    (entry,) = counter.record().entries
    assert isinstance(entry, ties.TieCount) and entry.kind == "cell" and entry.decisions == 1


def test_decision_relevant_boundary_events_are_counted():
    q, motion = 2.0**-6, 2.0**-12
    values = np.array([0.0, q + motion, 5 * q, 5 * q + q - motion, 20 * q])
    result = ties.tie_classes(values, q, motion=motion)
    # the winner is decided by the gap after the best class (q + motion: within ten motions of q)
    assert ties.relevant_boundaries(values, result, q, motion, descending=False) == 1
    counter = ties.TieCounter()
    ties.add_decision(counter, "nll", result, values, q, motion, descending=False)
    assert counter.record().entries == (ties.TieCount("nll", 1, 0, 0, 1),)
    ties.add_decision(None, "nll", result, values, q, motion, descending=False)  # disabled: a no-op


def test_census_is_outside_scientific_identity():
    assert set(ties.TieSettings.__dataclass_fields__) == {"reverse", "keep", "census"}
    assert "census" not in Derivation.__dataclass_fields__
