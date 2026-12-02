"""DI02 block tie quanta and class/budget primitives: BlockQuanta, tie_classes, whole_class_cut, improves
(docs/methods/discovery.md#di02; tie rules in docs/developer/ties.md)."""

import math

import numpy as np
import pytest

import _discovery_builders as B
from haplotype_reconstruction.core.ties import (
    NOISE_MARGIN,
    NOISE_MOTION,
    QUANTUM_KINDS,
    BlockQuanta,
    block_scale,
    improves,
    tie_classes,
)
from haplotype_reconstruction.science.discovery.fixed_k.assign import assign
from haplotype_reconstruction.science.discovery.fixed_k.fit import prepare_workspace
from haplotype_reconstruction.science.discovery.panel import whole_class_cut

pytestmark = pytest.mark.method_unit("di02")

KINDS = ("nll", "h_step", "improvement", "sample", "cell", "probability")


def power_of_two_ceiling(value):
    return math.ldexp(1.0, math.ceil(math.log2(value)))


def test_block_scale_is_the_exactly_rounded_null_nll(rng, config):
    likelihoods, observed = B.random_likelihoods(rng, 9, 17, missing=0.3)
    cohort = B.random_cohort(rng, 9, 17)
    # One rounding of an exact sum plus per-cell libm logs: 1e-9 relative is far above a few ulps.
    np.testing.assert_allclose(block_scale(likelihoods, observed, cohort), B.ref_block_scale(likelihoods, observed, cohort), rtol=1e-9)
    workspace = prepare_workspace(likelihoods, observed, config.model, bin_reset=B.BIN_RESET, cohort=cohort)
    np.testing.assert_allclose(workspace.quanta.scale, B.ref_block_scale(likelihoods, observed, cohort), rtol=1e-9)
    # without a cohort the unexplained copy is a fair allele
    fair = prepare_workspace(likelihoods, observed, config.model, bin_reset=B.BIN_RESET)
    np.testing.assert_allclose(fair.quanta.scale, B.ref_block_scale(likelihoods, observed), rtol=1e-9)


@pytest.mark.parametrize("seed", range(3))
def test_every_panel_nll_is_at_most_the_null_with_its_entry_costs(seed, config):
    rng = np.random.default_rng(seed)
    likelihoods, observed = B.random_likelihoods(rng, 8, 23, missing=0.25)
    cohort = B.random_cohort(rng, 8, 23)
    workspace = prepare_workspace(likelihoods, observed, config.model, bin_reset=B.BIN_RESET, cohort=cohort)
    for k in (1, 2, 4):
        cost = assign(workspace, rng.integers(0, 2, (k, 23)).astype(np.int64))[1]
        # Staying in (U, U) is always a path: its cells cost the block scale and each of the 2 N unknown copies pays
        # its entry once, where the path begins. 1e-9 nats covers reassociated sums.
        null = workspace.quanta.scale + 2 * len(likelihoods) * B.unknown_entry(config.model, k)
        assert math.fsum(cost.tolist()) <= null + 1e-9


@pytest.mark.parametrize("scale", [0.0, 1.0, 100.0, 1e4, 1e6, 1e8, 1e10])
def test_quanta_are_powers_of_two_above_floor_and_scaled_magnitude(scale):
    quanta = BlockQuanta.for_scale(scale)
    for kind in KINDS:
        floor, factor = QUANTUM_KINDS[kind]
        value = getattr(quanta, kind)
        assert math.frexp(value)[0] == 0.5  # exactly a power of two
        assert value == power_of_two_ceiling(max(floor, factor * scale))
        # The floor sits NOISE_MARGIN above the kind's measured noise motion.
        assert floor == power_of_two_ceiling(NOISE_MARGIN * NOISE_MOTION[kind])


def test_only_nll_and_sample_quanta_scale_with_evidence_magnitude():
    small, large = BlockQuanta.for_scale(10.0), BlockQuanta.for_scale(1e12)
    assert large.nll > small.nll and large.sample > small.sample
    for kind in ("h_step", "improvement", "cell", "probability"):
        assert getattr(large, kind) == getattr(small, kind)


def test_search_keeps_the_block_quanta_of_its_null_nll(known_block, known_result, config):
    scale = B.ref_block_scale(known_block.likelihoods, known_block.observed)
    assert known_result.search.tie_quantum == BlockQuanta.for_scale(scale).nll
    workspace = prepare_workspace(known_block.likelihoods, known_block.observed, config.model, bin_reset=B.BIN_RESET)
    assert workspace.quanta == BlockQuanta.for_scale(scale)


def test_tie_classes_chain_consecutive_gaps():
    q = 0.125
    values = [0.0, 0.6 * q, 1.2 * q, 3.0 * q, 3.5 * q]
    classes = tie_classes(values, q)
    # 0 and 1.2q differ by more than q yet share a class through 0.6q (single linkage).
    np.testing.assert_array_equal(classes.classes, B.chained_classes(values, q))
    np.testing.assert_array_equal(classes.classes, [0, 0, 0, 1, 1])


def test_tie_class_order_secondary_then_content_and_reversal_of_content_only():
    q = 0.125
    values = [0.0, 0.01, 0.02, 1.0]
    secondary = [(3,), (2,), (2,), (1,)]
    content = [b"a", b"c", b"b", b"a"]
    forward = tie_classes(values, q, content=content, secondary=secondary)
    # Class 0 by secondary (K) then content; the later class stays last although its K is smallest.
    np.testing.assert_array_equal(forward.order, [2, 1, 0, 3])
    backward = tie_classes(values, q, content=content, secondary=secondary, reverse=True)
    np.testing.assert_array_equal(backward.order, [1, 2, 0, 3])


@pytest.mark.parametrize(
    "sizes,width",
    [
        ([1, 1, 1], 2),
        ([1, 3], 2),
        ([1, 4], 2),
        ([5], 2),
        ([2, 2], 2),
        ([3], 2),
        ([1, 1, 2, 5], 3),
        ([4, 1, 1], 4),
        ([], 3),
    ],
)
def test_whole_class_cut_keeps_complete_classes_with_a_two_width_straddle(sizes, width):
    classes = [index for index, size in enumerate(sizes) for _ in range(size)]
    items = list(range(len(classes)))
    omissions = []
    kept, cut = whole_class_cut(items, classes, width, omissions, cause="x", scope="s")
    admitted, omitted_whole = B.whole_class_admission(sizes, width)
    trimmed = B.whole_class_leading_trim(sizes, width)
    # An overlarge leading class keeps its first 2 x width members (Z04): never an empty admission.
    assert kept == items[: sum(sizes[:admitted]) + trimmed]
    assert cut == omitted_whole
    expected = []
    if omitted_whole:
        expected.append(("tie_class_at_budget", "x_tie_class_at_budget", sizes[admitted] - trimmed))
    rest = sum(sizes[admitted + int(omitted_whole):])
    if rest:
        expected.append(("ranked_truncation", "x_ranked_truncation", rest))
    assert [(o["kind"], o["cause"], o["count"]) for o in omissions] == expected
    assert all(o["count_kind"] == "exact" and o["scope"] == "s" for o in omissions)


def test_improvement_must_exceed_the_quantum():
    q = 2.0**-10
    assert not improves(1.0 + q, 1.0, q)
    assert improves(1.0 + 2 * q, 1.0, q)
    assert not improves(1.0 - q, 1.0, q, higher_is_better=False)
    assert improves(1.0 - 2 * q, 1.0, q, higher_is_better=False)


def test_an_overlarge_leading_class_keeps_its_first_two_widths():
    """Z04: a leading tie class larger than 2 x width admits its first 2 x width members (the tie convention's order)
    instead of none; the tied members left out are a search limit and lower classes a ranked truncation."""
    items = list(range(12))
    classes = [0] * 9 + [1] * 3
    omissions = []
    kept, cut = whole_class_cut(items, classes, 2, omissions, cause="x", scope="s")
    assert kept == [0, 1, 2, 3] and cut
    assert [(o["kind"], o["count"]) for o in omissions] == [("tie_class_at_budget", 5), ("ranked_truncation", 3)]
