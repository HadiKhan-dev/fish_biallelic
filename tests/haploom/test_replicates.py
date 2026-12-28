"""One-CPU streaming checks. Concurrent placement and shutdown are exercised in the lab."""

import math
from collections import Counter
from dataclasses import fields
from functools import partial

import numpy as np
import pytest

from haploom.replicates import run_replicates
from haploom.scoring import score_diploids
from haploom.simulation import Observations, simulate_cross

_BYTES = 256 * 1024**2
# Two markers and three diploids in the unswitched fixture. Count alleles and
# origins, AD, positions, gap, starts and the one observed row, excluding events.
_FIXED_BYTES = 24 + 32 + 16 + 8 + 2 + np.dtype(np.intp).itemsize


def _design(switch=False, *, seed=2**40 + 7):
    # The child's dosage stays one at both sites. Change the hidden parent,
    # number of founders, phase at the second site and generating map together.
    p = np.array([[0, 0], [int(switch), int(switch)]])
    founders = {"P": p, "Q": 1 - p}
    if switch:
        founders["R"] = 1 - p
    return dict(
        seed=seed, contig="LG-α", positions_bp=(10, 20), intervals_morgans=(0 if switch else 6,),
        founders=founders, offspring=(("child", "P", "R" if switch else "Q"),),
        observed=(("child", "a", 7),), error_rate=0.01,
    )


def _analyze(obs):
    assert isinstance(obs, Observations)
    assert {f.name for f in fields(obs)} == {"contig", "samples", "positions_bp", "ad"}
    assert obs.contig == "LG-α" and obs.samples == ("a",) and obs.ad.shape == (1, 2, 2)
    np.testing.assert_array_equal(obs.positions_bp, [10, 20])
    # The two phases are indistinguishable. Score one fixed representative.
    return tuple(obs.ad.flat), [[[0, 1], [0, 1]]]


def _score(estimate, truth):
    ad, calls = estimate
    actual = truth.alleles[truth.observed_rows]
    result = score_diploids(actual, calls, [[[0, 1, 0]] * 2], [[1, 1]], [[0]])
    return ad, result.covered_pairs, result.switches


def _emit(rows, replicate, summary):
    rows.append((replicate, summary))


def _options(rows):
    return dict(
        analyze=_analyze, score=_score, emit=partial(_emit, rows),
        cpus=1, memory_bytes=_BYTES, worker_bytes=_BYTES, timeout_s=5,
    )


def test_identical_observations_and_blind_call_but_different_scores():
    rows = []
    for switch in (False, True):
        assert run_replicates(_design(switch), [17], **_options(rows)) == 1
    (first, (ad, pairs, errors)), (second, (other, more_pairs, more_errors)) = rows
    assert first == second == 17
    assert ad == other
    assert (pairs, errors, more_pairs, more_errors) == (1, 0, 1, 1)


def _trace(estimate, truth):
    # Keep both short event lists for this two-marker replay only.
    ad, _ = estimate
    return ad, tuple(truth.start_copy.flat), tuple(truth.origins.flat), truth.crossovers_morgans[0]


def _bounded(ids, emitted, window):
    for issued, replicate in enumerate(ids):
        assert issued - len(emitted) < window
        yield replicate


def test_one_pass_sparse_ids_reordering_retries_and_batches_match_single_draws():
    ids = (11, 0, 2**32 + 11, 11, 2**61 + 3)
    for seed, order, size in ((7, ids, 1), (7, reversed(ids), 3), (7 + 2**40, ids, 2)):
        rows = []
        design = _design(seed=seed)
        options = _options(rows) | dict(score=_trace, batch_size=size)
        assert run_replicates(design, _bounded(order, rows, size), **options) == len(ids)
        assert Counter(i for i, _ in rows) == Counter(ids)
        for i, (ad, starts, origins, events) in rows:
            obs, truth = simulate_cross(**_design(seed=seed), replicate=i)
            assert ad == tuple(obs.ad.flat)
            assert starts == tuple(truth.start_copy.flat)
            assert origins == tuple(truth.origins.flat)
            for actual, expected in zip(events, truth.crossovers_morgans[0], strict=True):
                assert ((0 < actual) & (actual <= 6)).all()
                # Allow coordinate roundoff well below the 6 M gap. Marker decisions above are exact.
                np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)


def _fail_second(attempts, callback, *args):
    attempts.append(1)
    if len(attempts) == 2:
        raise RuntimeError("second occurrence failed")
    return callback(*args)


@pytest.mark.parametrize("stage", ["analyze", "score", "emit"])
def test_callback_failure_stops_admission_and_caller_can_retry(stage):
    rows, attempts = [], []
    options = _options(rows)
    options[stage] = partial(_fail_second, attempts, options[stage])
    with pytest.raises(RuntimeError, match="second occurrence failed"):
        run_replicates(_design(), _bounded([17, 17, 19], rows, 1), **options)
    assert len(attempts) == 2 and len(rows) == 1 and rows[0][0] == 17
    assert run_replicates(_design(), [17], **_options(rows)) == 1
    assert rows[1] == rows[0]  # Integer AD and discrete scores only.


def _broken_source():
    yield 17
    raise RuntimeError("ID source failed")


def test_empty_and_interrupted_sources():
    rows = []
    assert run_replicates(_design(), iter(()), **_options(rows)) == 0
    assert not rows
    with pytest.raises(RuntimeError, match="ID source failed"):
        run_replicates(_design(), _broken_source(), **_options(rows))
    assert [i for i, _ in rows] == [17]


@pytest.mark.parametrize("worker_bytes", [_BYTES + 1, _FIXED_BYTES - 1])
def test_oversize_or_underestimated_worker_rejected_before_reading_ids(worker_bytes):
    source = (pytest.fail("consumed an ID before admission") for _ in range(1))
    with pytest.raises(MemoryError):
        run_replicates(_design(), source, **(_options([]) | dict(worker_bytes=worker_bytes)))


@pytest.mark.parametrize("invalid", [
    dict(cpus=0), dict(cpus=True), dict(memory_bytes=0), dict(worker_bytes=0), dict(batch_size=0), dict(batch_size=1.5),
    dict(timeout_s=0), dict(timeout_s=math.inf), dict(timeout_s=math.nan),
])
def test_invalid_grants_and_limits(invalid):
    with pytest.raises(ValueError):
        run_replicates(_design(), [1], **(_options([]) | invalid))


@pytest.mark.parametrize("override", [dict(threads=1), dict(replicate=1)])
def test_fixed_design_cannot_override_dispatch(override):
    with pytest.raises(ValueError):
        run_replicates(_design() | override, [1], **_options([]))


@pytest.mark.parametrize("replicate", [-1, 1.5, True])
def test_invalid_id_is_never_emitted(replicate):
    rows = []
    with pytest.raises(ValueError):
        run_replicates(_design(), [replicate], **_options(rows))
    assert not rows
