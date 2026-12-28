"""Whole-chromosome ancestry, delivered in independent sample batches."""

import os
from threading import get_ident

import numpy as np
import pytest

from haploom.ancestry import Ancestry, paint
from haploom.execution import paint_chromosomes

_ROOM = 1024**2


def _chromosomes():
    logs = np.zeros((5, 4, 3))
    logs[0, 0] = [0, -np.inf, -np.inf]
    logs[1, 1] = [-np.inf, 0, -np.inf]
    logs[2, 2] = [-np.inf, -np.inf, 0]
    logs[3, 3] = [-3, 0, -5]
    logs[4, 0] = [0, -400, -7]
    logs.flags.writeable = False
    return {
        "long": dict(panel=[[0]*4, [1]*4], intervals_morgans=[0, .25, 0], weights=[2, 3],
                     rate_per_morgan=2, log_likelihoods=logs, sites=[0, 2, 3]),
        "short": dict(panel=[[1, 0], [0, 0], [0, 1]], intervals_morgans=[0], weights=[1, 2, 4],
                      rate_per_morgan=1, log_likelihoods=logs[:3, :2, ::-1]),
    }


def _run(chromosomes, emit, **limits):
    options = dict(cpus=min(3, len(os.sched_getaffinity(0))), batch_size=2, workspace_bytes=_ROOM,
                   available_bytes=lambda: _ROOM, timeout_s=60)
    return paint_chromosomes(chromosomes, emit=emit, **(options | limits))


def _check_delivery(chromosomes, reference, batch_size, **limits):
    pending = {(name, first) for name, whole in reference.items()
               for first in range(0, len(whole.log_likelihood), batch_size)}
    caller = get_ident()

    def emit(name, first, result):
        assert get_ident() == caller
        assert isinstance(result, Ancestry)
        pending.remove((name, first))  # Reject duplicate and unexpected batches in any order.
        for field, full in vars(reference[name]).items():
            expected = full[first:first + batch_size]
            actual = getattr(result, field)
            assert actual.shape == expected.shape
            # Allow rounding far below a meaningful change to a marginal.
            np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)
            if field != "log_likelihood":
                np.testing.assert_array_equal(actual > 0, expected > 0)
                np.testing.assert_array_equal(actual >= .99, expected >= .99)
            if field == "genotype_probability":
                # On the queried panel dosage also identifies the unordered pair.
                np.testing.assert_array_equal(actual.argmax(axis=-1), expected.argmax(axis=-1))

    count = _run(chromosomes, emit, batch_size=batch_size, **limits)
    assert not pending
    assert count == sum(len(whole.log_likelihood) for whole in reference.values())


def test_batches_match_direct_paint_across_grants_and_nondividing_sizes():
    chromosomes = _chromosomes()
    reference = {name: paint(**data) for name, data in chromosomes.items()}
    _check_delivery(chromosomes, reference, batch_size=2)
    _check_delivery(chromosomes, reference, batch_size=3, cpus=1, workspace_bytes=4096)


def test_consumer_failure_stops_delivery_and_same_inputs_can_be_retried():
    chromosomes = _chromosomes()
    reference = {name: paint(**data) for name, data in chromosomes.items()}
    attempted = []

    def write(name, first, result):
        attempted.append((name, first))
        if len(attempted) == 2:
            raise OSError("write failed")

    with pytest.raises(OSError, match="write failed"):
        _run(chromosomes, write)
    assert len(attempted) == 2
    _check_delivery(chromosomes, reference, batch_size=2)


def _unexpected(*args):
    pytest.fail("unexpected delivery")


def test_worker_propagates_impossible_plateau_without_emitting_the_batch():
    data = _chromosomes()["long"]
    logs = data["log_likelihoods"][:2].copy()
    # The first sample requires both 0 and 2 ALT copies on a single tract.
    logs[0, 1] = [-np.inf, -np.inf, 0]
    with pytest.raises(ValueError, match="impossible"):
        _run({"plateau": data | dict(log_likelihoods=logs)}, _unexpected)


def test_pressure_delays_admission_then_recovers_in_one_call():
    # With one CPU the next batch cannot run ahead of the first callback.
    rows = probes = 0

    def available():
        nonlocal probes
        if rows:
            probes += 1
            if probes <= 2:
                return 1
        return _ROOM

    def emit(name, first, result):
        nonlocal rows
        if rows:
            assert probes > 2
        rows += len(result.log_likelihood)

    assert _run(_chromosomes(), emit, cpus=1, available_bytes=available) == rows == 8


def test_persistent_pressure_times_out_but_oversize_is_a_memory_error():
    with pytest.raises(TimeoutError):
        _run(_chromosomes(), _unexpected, available_bytes=lambda: 0, timeout_s=.01)
    with pytest.raises(MemoryError):
        _run(_chromosomes(), _unexpected, workspace_bytes=1)


@pytest.mark.parametrize("bad", [
    dict(cpus=0), dict(cpus=len(os.sched_getaffinity(0)) + 1), dict(batch_size=0),
    dict(workspace_bytes=0), dict(timeout_s=0),
])
def test_invalid_grants(bad):
    with pytest.raises(ValueError):
        _run(_chromosomes(), _unexpected, **bad)


def test_chromosome_cannot_override_cpu_grant():
    with pytest.raises(ValueError):
        _run({"one": _chromosomes()["long"] | dict(threads=2)}, _unexpected)


def test_small_ready_batch_can_release_memory_behind_larger_batches():
    large = _chromosomes()["long"]
    tiny = dict(panel=[[0]], weights=[1], intervals_morgans=[], rate_per_morgan=1,
                log_likelihoods=[[[0, 0, 0]]])
    keys = []

    def emit(key, first, result):
        keys.append(key)

    def available():
        return _ROOM if keys else 160

    # With a single CPU, a scan of only the first entry per pressure
    # poll can time out before it finds the sole batch that can proceed.
    inputs = {i: large for i in range(128)}
    inputs["tiny"] = tiny
    assert _run(inputs, emit, cpus=1, batch_size=5, timeout_s=.1, available_bytes=available) == 641
    assert keys[0] == "tiny" and len(set(keys)) == 129
