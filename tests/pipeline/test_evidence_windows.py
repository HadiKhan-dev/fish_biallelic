"""Compact evidence checkpoint windows retain sample, site, and likelihood bindings."""

import numpy as np
from numpy.testing import assert_array_equal

from haplotype_reconstruction.stages.evidence import records
from haplotype_reconstruction.store.store import CheckpointStore


def test_resident_evidence_window_agrees_with_the_same_checkpoint_on_disk(results):
    reader = results("lowdepth")
    contig = reader.contigs[0]
    evidence_request = reader.request(records, "evidence", contig, counts=True)
    assert evidence_request.encoding == "paired"
    store = CheckpointStore(reader.checkpoint_location)
    file = store.contig(contig)
    names = ("likelihoods", "counts", "observed")
    columns = np.array([0, 1, 4, 8, 23, 26, 35, 53, 54, 55, 68, 100, 145, 199])
    source_rows, local_rows = slice(2, 6), slice(0, 4)
    with records.open_arrays(file, names, expected_identity=evidence_request.identity) as windows:
        gl = windows["likelihoods"]
        copy = gl.resident_columns(columns, source_rows)
        expected = {name: windows[name].gather(source_rows, columns) for name in names}
        resident = {"likelihoods": copy}
        for name in ("counts", "observed"):
            resident[name] = windows[name].resident_columns(columns, copy, source_rows)
        assert gl.resident_bytes(len(columns), source_rows) > 0
        assert windows["counts"].source is windows["observed"].source is gl

    # These arrays hold identical persisted numbers, copied from the same dictionary.
    for name in names:
        assert_array_equal(resident[name].gather(local_rows, slice(None)), expected[name])
    assert_array_equal(expected["counts"].sum(axis=2) > 0, expected["observed"])
    assert np.any(expected["observed"]) and np.any(~expected["observed"])
