"""File-backed task arrays retain their byte offset, order and immutability."""

import pytest

from tests.methods.execution._builders import fresh_python, result_of


@pytest.mark.parametrize("order", ["C", "F"])
def test_workers_receive_a_read_only_mapped_file_slice(order, tmp_path):
    code = f"""
        import json
        import os
        from pathlib import Path
        import numpy as np
        from haplotype_reconstruction.engine.graph import Task, TaskKey, run_graph
        from haplotype_reconstruction.engine.runtime import start
        from tests.methods.execution._worker_tasks import expand_with_shared_value

        start(1)
        shape = (1024, 1152)
        offset = 104
        file = Path("matrix.bin")
        file.write_bytes(b'!' * offset)
        raw = np.memmap(file, mode="r+", dtype=np.float64, shape=shape, offset=offset, order={order!r})
        raw[:] = np.arange(shape[0])[:, None] + 8 * np.arange(shape[1])[None, :]
        raw.flush()
        del raw
        source = np.memmap(file, mode="r", dtype=np.float64, shape=shape, offset=offset, order={order!r})
        contact = TaskKey("mapped", "wave", "reader")
        task = Task(contact, expand_with_shared_value, (source, "mapped", 2, "reader"), affinity="reader")
        got = run_graph([task], in_process=False)[contact]
        assert source[0, 1] == 8.0  # exact integer data stored as float64
        # The publisher and both independent consumers leave the file byte prefix alone.
        with file.open("rb") as stream:
            assert stream.read(offset) == b'!' * offset
        print("RESULT " + json.dumps({{"rows": got, "shape": shape, "pid": os.getpid()}}))
    """
    result = result_of(fresh_python(code, tmp_path, timeout=15))
    rows, (n, m) = result["rows"], result["shape"]
    # Integer-valued source and exact sums below 2**53.
    expected = m * n * (n - 1) / 2 + 8 * n * m * (m - 1) / 2
    assert len(rows) == 2
    for row in rows:
        assert row["shape"] == [n, m] and row["sum"] == expected
        assert not row["writeable"] and not row["mutated"]
        assert row[f"{order.lower()}_contiguous"]
