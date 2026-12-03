"""U03: the prepared panels are local selection's panels as released (4.32 removed the completion fills)."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.panels import LocalPanel
from haplotype_reconstruction.science.assembly.prepared import prepare_panels

pytestmark = pytest.mark.method_unit("u03")


def _local(calls, kept, block=3, site_start=40):
    calls = np.asarray(calls, dtype=np.int8)
    rows, sites = calls.shape
    return LocalPanel(
        block=block, site_start=site_start, positions=np.arange(sites, dtype=np.int64) * 10 + 101,
        kept=np.asarray(kept, dtype=bool), calls=calls,
        alt_probability=np.where(calls < 0, 0.5, calls.astype(np.float64)),
        support=np.full((rows, sites), 2.0), has_depth=np.ones(4, dtype=bool),
        unknown_slots=np.zeros(4, dtype=np.int8), unknown_mass=0.0,
    )


def test_prepared_panel_carries_the_released_calls_and_masks_not_kept_sites_for_inference():
    panel = _local([[0, 1, -1, 1], [1, -1, 0, 0]], [True, True, False, True])
    (prepared,) = prepare_panels([panel])
    assert (prepared.block, prepared.site_start) == (3, 40)
    assert_array_equal(prepared.released, panel.calls)            # an unknown allele stays unknown
    assert_array_equal(prepared.inference, [[0, 1, -1, 1], [1, -1, -1, 0]])
    assert_array_equal(prepared.alt_probability, panel.alt_probability)
    assert_array_equal(prepared.support, panel.support)
    assert not prepared.released.flags.writeable
