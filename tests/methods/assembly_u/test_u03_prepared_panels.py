"""U03: the prepared panels are local selection's panels; assembly reads each allele from its stored posterior at the
release level without the supporter rule, and the later stages read the released calls (4.35)."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.panels import (
    FounderComponent,
    LocalPanel,
    materialise,
    materialise_released,
    released_reading,
)
from haplotype_reconstruction.science.assembly.prepared import prepare_panels, read_alleles
from haplotype_reconstruction.science.selection.parameters import PathReleaseParameters

pytestmark = pytest.mark.method_unit("u03")

LEVEL = PathReleaseParameters().min_call_probability      # the release's own declared level; nothing new is declared


def _local(calls, kept, block=3, site_start=40, alt_probability=None, support=None):
    calls = np.asarray(calls, dtype=np.int8)
    rows, sites = calls.shape
    if alt_probability is None:
        alt_probability = np.where(calls < 0, 0.5, calls.astype(np.float64))
    return LocalPanel(
        block=block, site_start=site_start, positions=np.arange(sites, dtype=np.int64) * 10 + 101,
        kept=np.asarray(kept, dtype=bool), calls=calls,
        alt_probability=np.asarray(alt_probability, dtype=np.float64),
        support=np.full((rows, sites), 2.0) if support is None else np.asarray(support, dtype=np.float64),
        has_depth=np.ones(4, dtype=bool),
        unknown_slots=np.zeros(4, dtype=np.int8), unknown_mass=0.0,
    )


def test_prepared_panel_carries_the_released_calls_and_masks_not_kept_sites_for_inference():
    panel = _local([[0, 1, -1, 1], [1, -1, 0, 0]], [True, True, False, True])
    (prepared,) = prepare_panels([panel], LEVEL)
    assert (prepared.block, prepared.site_start) == (3, 40)
    assert_array_equal(prepared.released, panel.calls)            # an unreleased allele stays unreleased
    assert_array_equal(prepared.inference, [[0, 1, -1, 1], [1, -1, -1, 0]])
    assert_array_equal(prepared.alt_probability, panel.alt_probability)
    assert_array_equal(prepared.support, panel.support)
    assert not prepared.released.flags.writeable


def test_a_cell_is_read_as_a_call_when_its_posterior_reaches_the_release_level():
    # exact binary fractions on either side of the level 0.875, so the comparisons are exact
    posterior = np.array([[0.0, 0.0625, 0.125, 0.1875, 0.5, 0.8125, 0.875, 0.9375, 1.0]])
    assert_array_equal(read_alleles(posterior, np.ones(9, bool), 0.875), [[0, 0, 0, -1, -1, -1, 1, 1, 1]])
    # with the declared level: a confident posterior is a call, a weaker one unknown, 1/2 unknown
    posterior = np.array([[0.999, 0.9, 0.8, 0.5, 0.2, 0.1, 0.001]])
    assert 0.8 < LEVEL < 0.9
    assert_array_equal(read_alleles(posterior, np.ones(7, bool), LEVEL), [[1, 1, -1, -1, -1, 0, 0]])
    # the reading is the release rule without its supporter test: ALT at P(ALT) >= level, REF at P(REF) >= level
    rng = np.random.default_rng(435)
    values = rng.uniform(0.0, 1.0, size=(3, 4000))
    expected = np.where(values >= LEVEL, 1, np.where(1.0 - values >= LEVEL, 0, -1))
    assert_array_equal(read_alleles(values, np.ones(4000, bool), LEVEL), expected)


def test_a_posterior_exactly_at_the_level_is_a_call_and_just_below_it_unknown():
    level = 0.875
    below = np.nextafter(level, 0.0)             # the largest probability under the level
    posterior = np.array([[1.0 - level, 1.0 - below, 0.5, below, level]])     # 1 - below is exact
    assert_array_equal(read_alleles(posterior, np.ones(5, bool), level), [[0, -1, -1, -1, 1]])


def test_the_reading_is_unchanged_by_exchanging_ref_and_alt():
    # p -> 1 - p exchanges the two calls and keeps the unknowns; multiples of 1/64 make 1 - p exact, ties included
    posterior = (np.arange(65, dtype=np.float64) / 64.0).reshape(1, 65)
    kept = np.ones(65, bool)
    kept[[3, 40]] = False
    for level in (0.875, 0.75, LEVEL):
        alleles = read_alleles(posterior, kept, level)
        mirrored = read_alleles(1.0 - posterior, kept, level)
        assert_array_equal(mirrored, np.where(alleles < 0, alleles, 1 - alleles))
        assert (alleles[:, [3, 40]] == -1).all() and (mirrored[:, [3, 40]] == -1).all()
    rng = np.random.default_rng(34)
    values = np.round(rng.uniform(0.0, 1.0, size=(4, 500)), 6)      # no value within rounding of the level
    values = values[:, np.all(np.abs(np.maximum(values, 1.0 - values) - LEVEL) > 1e-9, axis=0)]
    everywhere = np.ones(values.shape[1], bool)
    alleles = read_alleles(values, everywhere, LEVEL)
    assert_array_equal(read_alleles(1.0 - values, everywhere, LEVEL), np.where(alleles < 0, -1, 1 - alleles))


def test_the_reading_ignores_the_supporters_and_reads_the_stored_posterior_not_the_release():
    # row 0: released cells; row 1: cells the supporter rule withheld (one or no supporter)
    calls = [[1, 0, 1, -1], [-1, -1, -1, -1]]
    posterior = [[0.6, 0.02, 0.97, 0.5], [0.99, 0.1, 0.8, 0.9]]
    support = [[2.0, 5.0, 3.0, 0.0], [1.0, 1.0, 0.0, 1.0]]
    panel = _local(calls, [True, True, True, True], alt_probability=posterior, support=support)
    (prepared,) = prepare_panels([panel], LEVEL)
    # a withheld cell with a confident posterior is read (row 1); a cell below the level is unknown, released or not
    assert_array_equal(prepared.inference, [[-1, 0, 1, -1], [1, 0, -1, 1]])
    assert_array_equal(prepared.released, calls)                  # the release is untouched
    changed = prepare_panels([_local(calls, [True] * 4, alt_probability=posterior, support=np.zeros((2, 4)))], LEVEL)[0]
    assert_array_equal(changed.inference, prepared.inference)     # supporters do not enter


def test_not_kept_sites_and_missing_posteriors_are_unknown_and_the_level_is_a_probability_above_one_half():
    posterior = np.array([[0.0, 1.0, np.nan, 0.9]])
    assert_array_equal(read_alleles(posterior, [True, False, True, True], LEVEL), [[0, -1, -1, 1]])
    for bad in (0.5, 0.2, 1.5):
        with pytest.raises(ValueError):
            read_alleles(posterior, [True] * 4, bad)


def test_assembly_reads_the_posterior_and_the_later_stages_read_the_released_calls():
    calls = [[1, 0, 1, -1, 1], [-1, -1, 0, -1, 0]]
    posterior = [[0.6, 0.02, 0.97, 0.5, 0.9], [0.99, 0.1, 0.05, 0.9, 0.3]]
    kept = [True, True, True, True, False]
    prepared = prepare_panels([_local(calls, kept, alt_probability=posterior, block=0, site_start=0)], LEVEL)
    component = FounderComponent(0, 1, np.array([[1], [0]], np.int32))      # founders copy rows 1 and 0
    (inside,) = materialise((component,), prepared)
    (outside,) = materialise_released((component,), prepared)
    assert_array_equal(inside.inference, [[1, 0, 0, 1, -1], [-1, 0, 1, -1, -1]])     # the posterior at the level
    assert_array_equal(outside.inference, [[-1, -1, 0, -1, -1], [1, 0, 1, -1, -1]])  # released calls at kept sites
    for name in ("released", "alt_probability", "support", "kept", "positions", "rows"):
        assert_array_equal(getattr(outside, name), getattr(inside, name))
    assert_array_equal(outside.released, [[-1, -1, 0, -1, 0], [1, 0, 1, -1, 1]])     # not-kept release carried
    assert_array_equal(released_reading(outside).inference, outside.inference)       # idempotent
