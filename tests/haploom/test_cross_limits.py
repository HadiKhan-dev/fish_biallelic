"""Projection, map and count boundaries for explicit synthetic crosses."""

import json
import subprocess
from fractions import Fraction
from hashlib import blake2b
from pathlib import Path

import numpy as np
import pytest

from haploom.simulation import simulate_cross


def _two_sites():
    return dict(seed=123, replicate=7, contig="t", positions_bp=[1, 2], intervals_morgans=[0.0],
                founders={"a": [[0, 0], [1, 1]]}, offspring=[], observed=[("a", "x", 2)], error_rate=0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_distance_outside_binary64_cannot_become_a_plateau(sign):
    if np.finfo(np.longdouble).minexp == np.finfo(float).minexp:
        pytest.skip("same floating-point exponent range")
    design = _two_sites()
    design["intervals_morgans"] = np.array([sign * np.longdouble("1e-400")])
    with pytest.raises(ValueError):
        simulate_cross(**design)


@pytest.mark.parametrize("key,value", [
    ("error_rate", Fraction(1, 10**400)), ("error_rate", 1 - Fraction(1, 10**20)),
    ("observed", [("a", "x", Fraction(1, 10**400))]),
])
def test_probability_or_depth_cannot_disappear(key, value):
    with pytest.raises(ValueError):
        simulate_cross(**(_two_sites() | {key: value}))


@pytest.mark.parametrize("token", ["0.99999999999999999999", "1.00000000000000000001", "1.0"])
def test_only_an_exact_unit_error_rate_means_certain_error(token, tmp_path):
    root = Path(__file__).resolve().parents[2]
    source, truth = tmp_path / "cross.json", tmp_path / "truth.json"
    example = (root / "docs/examples/cross.json").read_text()
    # A distance near one Morgan remains an ordinary real length.
    source.write_text(example.replace("0.85", "0.99999999999999999999").replace("0.01", token))
    result = subprocess.run([root / "bin/haploom", "simulate", source, "--truth", truth],
                            capture_output=True, check=False, timeout=10)
    if token == "1.0":
        assert result.returncode == 0 and truth.is_file()
    else:
        assert result.returncode == 2 and not result.stdout and not truth.exists()


def test_wide_read_totals_and_distance_ownership():
    design = _two_sites()
    gaps = np.array([0.25])
    design.update(intervals_morgans=gaps, observed=[("a", "x", 2**33)])
    obs, truth = simulate_cross(**design)
    assert not np.shares_memory(truth.intervals_morgans, gaps)
    assert obs.ad.dtype == np.int64 and obs.ad[0, 0, 0] > 2**32
    assert obs.ad[0, 1, 1] > 2**32
    assert not obs.ad[0, 0, 1] and not obs.ad[0, 1, 0]
    with pytest.raises(ValueError, match="int64"):
        simulate_cross(**(design | {"observed": [("a", "x", 2**65)]}))
    # Checking int64 capacity must not cast its maximum down to float16.
    with np.errstate(over="raise"):
        simulate_cross(**(design | {"observed": [("a", "x", np.float16(1.5))]}))


def test_long_count_tiles_preserve_whole_vectors_and_prefixes():
    # Include two complete count tiles and a single terminal marker.
    length = 65537
    founder = np.resize([[0, 0], [0, 1], [1, 1]], (length, 2))

    def generate(sites):
        design = _two_sites()
        design.update(positions_bp=np.arange(1, sites + 1), intervals_morgans=np.zeros(sites - 1),
                      founders={"a": founder[:sites]}, observed=[("a", "x", 11)], error_rate=0.03)
        return simulate_cross(**design)[0].ad[0]

    def stream(event):
        identity = json.dumps([123, 7, "t", "a", event], separators=(",", ":"))
        key = blake2b(identity.encode(), digest_size=16).digest()
        return np.random.Generator(np.random.Philox(key=int.from_bytes(key, "little")))

    depth = stream("depth").poisson(11, size=length)
    dosage = founder.sum(axis=1)
    draws = stream("alleles").binomial(depth, np.where(dosage == 1, 0.5, 0.03))
    alt = np.where(dosage == 2, depth - draws, draws)
    expected = np.column_stack((depth - alt, alt))
    for sites in (32767, 32770, length):
        np.testing.assert_array_equal(generate(sites), expected[:sites])


@pytest.mark.parametrize("founder_count", [64, 65, 129])
def test_origin_label_width_and_replay_with_a_shared_grant(founder_count):
    from numba import get_num_threads

    length = 128
    ids = [f"p{i}" for i in range(founder_count)]
    high = ids[-1]
    children = [("a", high, ids[0]), ("b", high, ids[1]), ("c", "a", "b")]
    design = dict(seed=123, replicate=7, contig="t", positions_bp=np.arange(1, length + 1),
                  intervals_morgans=np.full(length - 1, 0.15),
                  founders={name: np.tile([0, 1], (length, 1)) for name in ids},
                  offspring=children, observed=[("b", "first", 2), ("c", "second", 100)], error_rate=0.02)
    before = get_num_threads()
    expected, truth = simulate_cross(**design)
    assert int(truth.origins.max()) == 2 * founder_count - 1
    for row, start in enumerate(truth.start_copy[:2, 0]):
        assert int(truth.origins[founder_count + row, 0, 0]) == 2 * (founder_count - 1) + int(start)
    obs, other = simulate_cross(**design, threads=min(2, before))
    assert get_num_threads() == before
    np.testing.assert_array_equal(other.origins, truth.origins)
    np.testing.assert_array_equal(other.alleles, truth.alleles)
    np.testing.assert_array_equal(other.start_copy, truth.start_copy)
    np.testing.assert_array_equal(obs.ad, expected.ad)
    with pytest.raises(ValueError, match="threads"):
        simulate_cross(**design, threads=0)
