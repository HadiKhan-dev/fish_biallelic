"""ec30: tie quanta. Named quanta are built from their noise motion, scale and floor as powers of two rounded up;
the catalogue has six shared kinds (nll, h_step, improvement, sample, cell, probability) and the assembly kinds; a
block scale is computed once from its evidence; shared and assembly policies use one power-of-two ceiling but handle
non-finite scales differently; the relative-coefficient multiplier is 1024, separate from the 1000-fold scaling of
the measured motions."""

import math

import numpy as np
import pytest

from haplotype_reconstruction.core import ties

pytestmark = pytest.mark.method_unit("ec30")

SHARED = ("nll", "h_step", "improvement", "sample", "cell", "probability")


def _is_power_of_two(x):
    mantissa, _ = math.frexp(x)
    return x > 0 and mantissa == 0.5


def _ceiling(target):
    """Reference: the smallest power of two at least ``target`` (exact search on binary exponents)."""
    exponent = math.frexp(target)[1]  # target < 2**exponent
    value = math.ldexp(1.0, exponent)
    while math.ldexp(value, -1) >= target:
        value = math.ldexp(value, -1)
    return value


# Stay above the rounding scale of log2 while exercising the next quantum.
@pytest.mark.parametrize("motion", [2.0**-10, 1.001 * 2.0**-10, 5.5e-5, 1e-5, 2e-6, 3.3e-7])
def test_noise_quantum_is_the_smallest_power_of_two_above_sixteen_motions(motion):
    q = ties.noise_quantum(motion)
    assert _is_power_of_two(q)
    assert q == _ceiling(16.0 * motion)  # powers of two: exact
    assert q >= 16.0 * motion > q / 2


def test_the_catalogue_has_six_shared_kinds_with_floors_from_their_motions():
    assert set(ties.QUANTUM_KINDS) == set(SHARED) == set(ties.NOISE_MOTION)
    assert ties.NOISE_SCALE == 1024.0 and ties.NOISE_MARGIN == 16.0  # the adopted multiplier, not 1000
    for kind in SHARED:
        floor, factor = ties.QUANTUM_KINDS[kind]
        assert floor == ties.noise_quantum(ties.NOISE_MOTION[kind])
        assert _is_power_of_two(floor)
    assert ties.QUANTUM_KINDS["nll"][1] == 2.0**-20  # 2^-30 x 1024
    assert ties.QUANTUM_KINDS["sample"][1] == 2.0**-26  # 2^-36 x 1024
    # distinct comparisons get distinct quanta: one generic epsilon cannot stand for them
    assert len({ties.QUANTUM_KINDS[k][0] for k in SHARED}) >= 4


@pytest.mark.parametrize("kind", SHARED)
@pytest.mark.parametrize("scale", [0.0, 1.0, -3.5e3, 1e6, 7.7e9])
def test_tie_quantum_is_the_power_of_two_ceiling_of_floor_or_relative_scale(kind, scale):
    floor, factor = ties.QUANTUM_KINDS[kind]
    q = ties.tie_quantum(scale, kind)
    assert q == _ceiling(max(floor, factor * abs(scale)))
    assert ties.tie_quantum(-scale, kind) == q


def test_tie_quantum_is_monotone_in_scale_and_refuses_unknown_kinds():
    scales = np.geomspace(1e-3, 1e12, 200)
    for kind in ("nll", "sample"):
        values = [ties.tie_quantum(s, kind) for s in scales]
        assert all(b >= a for a, b in zip(values, values[1:]))
        assert values[-1] > values[0]  # the relative factor takes over at large scales
    with pytest.raises(KeyError):
        ties.tie_quantum(1.0, "epsilon")


def test_block_quanta_are_built_once_per_scale():
    quanta = ties.BlockQuanta.for_scale(-2.5e7)
    assert quanta.scale == 2.5e7
    for kind in SHARED:
        assert getattr(quanta, kind) == ties.tie_quantum(2.5e7, kind)
    floors = ties.BlockQuanta.floors()
    for kind in SHARED:
        assert getattr(floors, kind) == ties.QUANTUM_KINDS[kind][0]


@pytest.mark.parametrize("penalty", [0.0, 0.7])
def test_block_scale_is_the_null_nll_over_observed_cells(rng, penalty):
    gl = np.exp(rng.normal(0.0, 3.0, size=(7, 30, 3)))
    gl[0, 0] = 0.0  # a cell with no likelihood: floored at the smallest positive double, not infinite
    observed = rng.random((7, 30)) > 0.3
    observed[0, 0] = True
    maximum = np.maximum(gl.max(axis=2), np.finfo(np.float64).tiny)
    want = float(np.sum(-np.log(maximum)[observed])) + 2.0 * penalty * observed.sum()
    # a sum of ~150 terms of O(1-700) nats: 1e-12 relative is above summation-order drift
    np.testing.assert_allclose(ties.block_scale(gl, observed, penalty), want, rtol=1e-9)
    assert gl[0, 0].tolist() == [0.0, 0.0, 0.0]  # inputs unchanged


@pytest.mark.parametrize("kind", sorted(ties.ASSEMBLY_QUANTA))
def test_assembly_quanta_share_the_ceiling_and_take_the_floor_at_non_finite_scales(kind):
    floor, factor = ties.ASSEMBLY_QUANTA[kind]
    for scale in (0.0, 3.0, -1e5, 1e9):
        assert ties.quantum(kind, scale) == _ceiling(max(floor, factor * abs(scale)))
    for scale in (np.inf, -np.inf, np.nan):
        assert ties.quantum(kind, scale) == _ceiling(floor)
    absolute, relative = ties.ASSEMBLY_MOTION[kind]
    expected = max(absolute, relative * 1e4) or None
    assert ties.motion(kind, 1e4) == expected
    assert ties.motion(kind, np.inf) == (absolute or None)


def test_shared_quanta_do_not_absorb_an_infinite_scale():
    # the shared rule has no non-finite guard: a relative factor times an infinite scale propagates as an error
    with pytest.raises((OverflowError, ValueError)):
        ties.tie_quantum(np.inf, "nll")
