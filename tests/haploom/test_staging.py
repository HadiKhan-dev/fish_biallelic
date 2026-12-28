"""Scoped checks against the native variant stream and real indexed readers."""

from contextlib import ExitStack

import numpy as np
import pytest

from haploom.genetic_map import load_map
from haploom.observations import write_observations
from haploom.records import observation_reader
from haploom.resources import NodeBudget
from haploom.simulation import Observations
from haploom.staging import materialize
from haploom.variants import read_variants


def _record(name, samples, sites, rng):
    # Irregular gaps followed by a densely packed prefix in the next piece.
    bp = np.arange(1, sites + 1, dtype=np.int64)
    bp[sites // 2:] += 1_000_000
    return Observations(name, samples, bp, rng.integers(0, 15, (len(samples), sites, 2), dtype=np.int32))


def test_checkpoint_restarts_at_next_marker_and_bridges_map(tmp_path):
    rng = np.random.default_rng(487)
    samples = ("B", "A", "D")
    lengths = dict(x=1200000, empty=9, y=1200000)
    observed = [_record(name, samples, size, rng) for name, size in zip(lengths, (41581, 0, 25), strict=True)]
    source = tmp_path / "observations.bcf"
    write_observations(source, samples, lengths, observed)
    path = tmp_path / "working.map"
    path.write_text("x a 0 1\nx b 1 15000\nx c 1 20000\nx d 2 1111111\n")
    genetic_map = load_map(path, fallback_cm_per_mb=3)

    def run(progress):
        node = NodeBudget(1, 1 << 30, resident_bytes=384 << 20)
        products = {n: (tmp_path / n, n) for n in lengths}
        return materialize(source, genetic_map, products, lengths, samples, node, progress=progress,
                           progress_minutes=0, timeout_s=30)

    interrupted = []

    def pause(name, sites, done):
        interrupted.append((name, sites, done))
        raise InterruptedError

    with pytest.raises(InterruptedError):
        run(pause)
    (name, sites, done), = interrupted
    assert name == "x" and 0 < sites < 41581 and not done
    with observation_reader(tmp_path / name, name, partial=True) as reader:
        assert not reader.complete and reader.sites == sites
    changed = run(lambda *_: None)
    assert changed == {"x": 41581 - sites, "empty": 0, "y": 25}
    assert run(lambda *_: None) == {}
    indices = dict.fromkeys(lengths, 0)
    with ExitStack() as stack:
        rows = {n: stack.enter_context(observation_reader(tmp_path / n, n)) for n in lengths}
        assert rows["empty"].sites == 0 and rows["empty"].samples == samples
        for reference in read_variants(source, genetic_map=genetic_map, block_sites=1811):
            n = reference.contig
            end = indices[n] + len(reference.positions_bp)
            actual = rows[n].block(indices[n], end)
            indices[n] = end
            assert (actual.ref, actual.alt, actual.previous_bp) == (reference.ref, reference.alt, reference.previous_bp)
            for field in ("ad", "positions_bp", "fallback_bp"):
                np.testing.assert_array_equal(getattr(actual, field), getattr(reference, field))
            # Tolerance is far below genetic map resolution, above binary64 rounding.
            np.testing.assert_allclose(actual.intervals_morgans, reference.intervals_morgans, atol=1e-10, rtol=1e-9)
    assert indices == dict(x=41581, empty=0, y=25)
