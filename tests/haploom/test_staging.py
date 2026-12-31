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


@pytest.mark.parametrize("lanes", [1, 4])
def test_completed_replay_prices_each_map_curve_once(tmp_path, monkeypatch, lanes):
    from haploom.genetic_map import GeneticMap

    names = tuple(f"c{i}" for i in range(20))
    samples = ("a", "b")
    products = {c: (tmp_path/f"{c}.data", c) for c in names}
    lengths = dict.fromkeys(names, 1_000_020)
    mapping = tmp_path/"map.tsv"
    mapping.write_text("chromosome position_bp map_cm\n" +
                       "".join(f"{c} 1 0\n{c} 1000020 1\n" for c in names))
    curve = load_map(mapping, fallback_cm_per_mb=5.)
    path = tmp_path/"observed.bcf"
    rng = np.random.default_rng(207)
    write_observations(path, samples, lengths, [_record(c, samples, 2, rng) for c in names])
    ledger = NodeBudget(2, 512 << 20, resident_bytes=0)
    original = GeneticMap.storage_bytes.fget
    prices = []

    def observe(g):
        prices.append(len(g._curves))
        return original(g)

    monkeypatch.setattr(GeneticMap, "storage_bytes", property(observe))
    for resume in (False, True):
        prices.clear()
        seen = []
        result = materialize(path, curve, products, lengths, samples, ledger, lanes=lanes,
                             progress=lambda c, n, done: seen.append((c, n, done)))
        assert result == ({} if resume else dict.fromkeys(names, 2))
        assert sum(prices) <= len(names)
        assert sorted(x for x in seen if x[2]) == sorted((c, 2, True) for c in names)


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
