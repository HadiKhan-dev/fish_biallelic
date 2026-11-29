"""eng-17: temporary mapped arrays (store/mapped.py).

Spec (docs/methods/execution.md#eng-17): temporary mapped arrays come through an explicit storage capability
(the root); dirty data are flushed before eviction; scratch lifetime is distinct from immutable products (the
backing file is unlinked while open, so no path survives); mapping and eviction may change residency but never the
values read by science. WINDOW_BYTES bounds initialisation windows (scaled down here to cross windows cheaply).
"""

import os

import numpy as np
import pytest

from haplotype_reconstruction.store import mapped
from haplotype_reconstruction.store.mapped import WINDOW_BYTES, discard_pages, mapped_array

pytestmark = pytest.mark.method_unit("eng-17")


def test_window_parameter_is_declared():
    assert WINDOW_BYTES == 16 << 20


@pytest.mark.parametrize("dtype,fill", [(np.float64, 0.0), (np.float32, -2.5), (np.int16, 7), (np.uint8, 255)])
def test_initialised_values_cross_windows(tmp_path, monkeypatch, dtype, fill):
    monkeypatch.setattr(mapped, "WINDOW_BYTES", 1000)  # several initialisation windows on a small array
    array = mapped_array((37, 41), dtype, fill, root=tmp_path / "scratch")
    assert array.shape == (37, 41) and array.dtype == dtype and array.flags.c_contiguous
    np.testing.assert_array_equal(array, np.full((37, 41), fill, dtype=dtype))  # exact: integer-valued fills


def test_eviction_keeps_written_values(tmp_path, rng):
    array = mapped_array((64, 1024), np.float64, root=tmp_path)
    values = rng.normal(size=(64, 1024))
    array[:] = values
    discard_pages(array[10:40])  # flush and evict a contiguous window
    discard_pages(array)
    np.testing.assert_array_equal(array, values)  # exact: stored and read back
    array[5] = 1.0
    discard_pages(array[5])
    np.testing.assert_array_equal(array[5], np.ones(1024))


def test_ordinary_arrays_are_untouched(rng):
    values = rng.normal(size=(8, 8))
    copy = values.copy()
    discard_pages(values)
    discard_pages(values[::2])  # non-contiguous views are ignored
    np.testing.assert_array_equal(values, copy)


def test_scratch_leaves_no_path_and_empty_shapes_need_no_file(tmp_path):
    root = tmp_path / "scratch"
    array = mapped_array((100, 10), np.int32, 3, root=root)
    assert os.listdir(root) == []  # the backing file is unlinked while it is open
    assert int(array.sum()) == 3000
    empty = mapped_array((0, 5), np.float64, root=tmp_path / "unused")
    assert empty.shape == (0, 5) and not (tmp_path / "unused").exists()
