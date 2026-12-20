"""u11: hierarchy partition (informative samples, phase breaks, symmetric batches, batch cohorts).

Spec (docs/methods/assembly.md#u11 and the batches module): a sample is informative for a component when its
evidence is non-uniform at one of the component's usable linking-proxy sites; existing break reasons are kept and
a boundary with fewer than min_informative jointly informative samples becomes a break; both sides of a break carry
the reason; each unbroken span is cut into orientation-symmetric batches of at most batch_size components (a
palindrome of sizes); a batch uses samples informative on two or more components, or one for a singleton.
"""

import math

import numpy as np
import pytest

from haplotype_reconstruction.contracts.panels import FounderComponent
from haplotype_reconstruction.science.assembly.hierarchy.batches import (
    INSUFFICIENT_JOINT_SAMPLES,
    informative_masks,
    partition,
    symmetric_ranges,
)
from haplotype_reconstruction.science.assembly.linker.proxies import proxy_from_usable
from tests.methods.assembly_u._builders import identity_components, prepared_chain

pytestmark = pytest.mark.method_unit("u11")


def segments(breaks):
    n = len(breaks)
    out, start = [], 0
    for i in range(n):
        if i == n - 1 or breaks[i]:
            out.append((start, i + 1))
            start = i + 1
    return out


@pytest.mark.parametrize("batch_size", [2, 3, 4, 7])
@pytest.mark.parametrize("seed", range(4))
def test_symmetric_ranges_properties(batch_size, seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 40))
    breaks = (rng.random(n) < 0.2).tolist()
    ranges = symmetric_ranges(breaks, batch_size)
    assert ranges[0][0] == 0 and ranges[-1][1] == n
    assert all(a[1] == b[0] for a, b in zip(ranges[:-1], ranges[1:], strict=True))
    for first, end in ranges:
        # An unbroken length-3 segment with batch_size == 2 has no reducing palindrome of sizes <= 2
        # ([1, 1, 1] would deadlock the hierarchy), so it collapses into one symmetric batch [3].
        max_allowed = 3 if batch_size == 2 else batch_size
        assert 1 <= end - first <= max_allowed
        assert not any(breaks[i] for i in range(first, end - 1))  # never across a break
    for start, stop in segments(breaks):
        sizes = [end - first for first, end in ranges if start <= first and end <= stop]
        length = stop - start
        if length <= batch_size or (length == 3 and batch_size == 2):
            assert sizes == [length]
        else:
            centre = batch_size - (batch_size - length) % 2
            assert len(sizes) == 1 + 2 * math.ceil((length - centre) / (2 * batch_size))
            assert max(sizes) >= 2  # each level reduces the unbroken run
        assert sizes == sizes[::-1] and sum(sizes) == length
    # the mirrored chromosome's partition is the mirror of this one
    mirrored_breaks = [breaks[n - 2 - j] for j in range(n - 1)] + [False]
    mirrored = symmetric_ranges(mirrored_breaks, batch_size)
    assert mirrored == sorted((n - end, n - first) for first, end in ranges)


@pytest.mark.parametrize(
    "length, batch_size, sizes",
    [(5, 2, [2, 1, 2]), (6, 4, [2, 2, 2]), (7, 4, [2, 3, 2]), (4, 4, [4]), (9, 2, [2, 2, 1, 2, 2]), (1, 3, [1])],
)
def test_symmetric_ranges_hand_cases(length, batch_size, sizes):
    ranges = symmetric_ranges([False] * length, batch_size)
    assert [end - first for first, end in ranges] == sizes


def plain_components(n, before=None):
    before = before or {}
    return tuple(
        FounderComponent(i, i + 1, np.zeros((2, 1), np.int32), break_before=before.get(i), break_after=before.get(i + 1))
        for i in range(n)
    )


def test_breaks_from_joint_informative_counts(rng):
    n, samples = 6, 10
    masks = rng.random((n, samples)) < 0.6
    masks[2, :] = masks[3, :] = False
    masks[2, :4] = masks[3, :4] = True  # boundary 2 has exactly 4 jointly informative samples
    split = partition(plain_components(n), (), None, batch_size=3, min_informative=4, max_sites=100, masks=masks)
    joint = (masks[:-1] & masks[1:]).sum(axis=1)
    assert split.joint.tolist() == joint.tolist()
    assert joint[2] == 4
    for boundary in range(n - 1):
        expected = INSUFFICIENT_JOINT_SAMPLES if joint[boundary] < 4 else None  # equality is not a break
        assert split.components[boundary].break_after == expected
        assert split.components[boundary + 1].break_before == expected
    assert list(split.ranges) == symmetric_ranges([c.break_after is not None for c in split.components], 3)
    for (first, end), cohort in zip(split.ranges, split.batch_samples, strict=True):
        assert cohort.tolist() == np.flatnonzero(np.logical_and.reduce(masks[first:end])).tolist()


def test_existing_break_reasons_are_kept_on_both_sides():
    n = 5
    components = plain_components(n, {2: "earlier_reason"})  # a break between components 1 and 2
    components = components[:1] + (FounderComponent(1, 2, np.zeros((2, 1), np.int32)),) + components[2:]
    masks = np.ones((n, 8), bool)
    split = partition(components, (), None, batch_size=5, min_informative=1, max_sites=100, masks=masks)
    assert split.components[1].break_after == "earlier_reason"
    assert split.components[2].break_before == "earlier_reason"
    assert [c.break_after for c in split.components[:-1]] == [None, "earlier_reason", None, None]
    assert split.ranges == ((0, 2), (2, 5))
    # the input components are not modified
    assert components[1].break_after is None


def reference_informative(components, prepared, neutral, max_sites):
    out = np.zeros((len(components), neutral.shape[0]), bool)
    for index, component in enumerate(components):
        panels = prepared[component.start:component.stop]
        sites = np.concatenate([np.arange(p.site_start, p.site_start + p.sites) for p in panels])
        usable = np.concatenate([p.kept & (p.inference[component.rows[:, b]] >= 0).any(axis=0)
                                 for b, p in enumerate(panels)])
        proxy = proxy_from_usable(usable, max_sites)
        chosen = sites[proxy[usable[proxy]]]
        values = neutral[:, chosen]
        informative = (values.sum(axis=2) > 0) & ~((values[..., 0] == values[..., 1]) & (values[..., 1] == values[..., 2]))
        out[index] = informative.any(axis=1)
    return out


@pytest.mark.parametrize("max_sites", [4, 1000])
def test_informative_samples_read_usable_proxy_sites_only(rng, max_sites):
    sites, samples = 12, 9
    inferences = []
    for _ in range(3):
        calls = rng.integers(-1, 2, size=(3, sites)).astype(np.int8)
        calls[:, 5] = -1  # no founder called: never usable
        inferences.append(calls)
    prepared = prepared_chain(inferences)
    neutral = np.ones((samples, 3 * sites, 3))  # uniform everywhere ...
    mask = rng.random((samples, 3 * sites)) < 0.15
    neutral[mask] = rng.dirichlet([1, 1, 1], size=int(mask.sum())) * 3.0  # ... except a few informative cells
    neutral[0, :, :] = 1.0
    neutral[0, 5, :] = [0.2, 1.0, 1.8]  # sample 0 is informative only at an unusable site
    components = identity_components(prepared)
    masks = informative_masks(components, prepared, neutral, max_sites)
    assert masks.tolist() == reference_informative(components, prepared, neutral, max_sites).tolist()
    assert not masks[0, 0]


def test_cohort_is_empty_when_no_sample_is_informative_everywhere():
    masks = np.array([[True, False], [False, True]])
    split = partition(plain_components(2), (), None, batch_size=2, min_informative=0, max_sites=10, masks=masks)
    assert split.ranges == ((0, 2),)
    assert split.batch_samples[0].tolist() == []
