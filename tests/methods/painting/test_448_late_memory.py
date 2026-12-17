"""A planner's optional memory cut must reach the actual cache admission limits."""

from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.stages.painting.compute import _size_read_batches

pytestmark = pytest.mark.method_unit("pr14")


def test_tight_lease_charges_packed_and_limits_parts_without_reuse():
    n, b, k = 80, 1000, 31
    builder = SimpleNamespace(
        minor=1, cache_bytes=16 << 30, cache_statistics=lambda: {"bytes": 0, "table_bytes": 0},
        fit_bytes=lambda *args: 50 << 20, sample_bytes=lambda *args, **kwargs: 256 << 20,
    )
    states = SimpleNamespace(n_states=k, anchored=np.ones(k - 1, bool), n_sites=200_000)
    packed = 8 * n * (k * (k+1) // 2) * b
    _, batch, fits, _, reuse, planned = _size_read_batches(
        builder, np.arange(states.n_sites), states, SimpleNamespace(n_bins=b), n, 8, 1, 1 << 30, 8 << 30,
        apply_limits=True,
    )
    assert fits and not reuse
    assert builder.cache_bytes < 16 << 30
    assert builder.cache_bytes + builder.table_cache_bytes + packed + batch * (256 << 20) <= planned <= 8 << 30
