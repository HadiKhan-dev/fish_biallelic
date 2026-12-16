"""eng-14: the checkpoint container: append-only records, crash safety and concurrency.

Spec (docs/methods/execution.md#eng-14, store/container.py): records are appended under the container's lock
with an envelope/trailer protocol (payload and trailer durable before the validating header); only a recognisable
torn tail is recovered and other corruption is refused; readers scan complete records and refresh their index when
the file changes; processes append concurrently under file locking; scientific publication rejects a conflicting
derivation while designated output snapshots may be superseded; atomic publication is distinct from workflow
completion.
"""

import warnings

import numpy as np
import pytest

from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.store.container import CheckpointFile, CheckpointMismatch
from haplotype_reconstruction.store.protocol import publish, publish_output, read_output
from tests.methods.execution._builders import fresh_python, result_of

pytestmark = pytest.mark.method_unit("eng-14")


def _file(tmp_path, name="c1"):
    return CheckpointFile(tmp_path / f"{name}.ckpt", kind="contig", name=name)


def test_latest_record_of_a_key_wins_and_earlier_bytes_stay(tmp_path, rng):
    file = _file(tmp_path)
    first = rng.normal(size=5)
    file.put("a", {"x": first})
    size = file.size()
    file.put("a", {"x": first + 1.0})
    file.put("b", 7)
    assert file.keys() == ("a", "b")
    np.testing.assert_array_equal(file.get("a")["x"], first + 1.0)  # exact: stored and read back
    first_seq = file.info("a").seq - 1  # the superseded record keeps its sequence number; numbering is consecutive
    assert file.size() > size and file.info("b").seq == first_seq + 2


def test_bound_record_accepts_only_its_own_value(tmp_path):
    file = _file(tmp_path)
    assert file.put_once("manifest", {"k": [1, 2]}) == {"k": [1, 2]}
    assert file.put_once("manifest", {"k": [1, 2]}) == {"k": [1, 2]}
    with pytest.raises(CheckpointMismatch):
        file.put_once("manifest", {"k": [1, 3]})


def test_container_refuses_another_kind_or_name(tmp_path):
    _file(tmp_path).put("a", 1)
    with pytest.raises(ValueError, match="holds checkpoint"):
        CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c2").keys()
    with pytest.raises(ValueError):
        CheckpointFile(tmp_path / "x.ckpt", kind="genome")
    with pytest.raises(ValueError, match="invalid checkpoint record key"):
        _file(tmp_path).put("", 1)


def _fresh(path, name="c1"):
    """A reader in a fresh process (indexes are cached per process): the keys it sees."""
    return """
        import json, sys
        from haplotype_reconstruction.store.container import CheckpointFile
        file = CheckpointFile(sys.argv[1], kind="contig", name="%s")
        print("RESULT " + json.dumps(list(file.keys())))
    """ % name


def test_torn_tail_is_ignored_by_readers_and_truncated_by_the_next_writer(tmp_path, rng):
    file = _file(tmp_path)
    file.put("a", {"x": rng.normal(size=8)})
    end = file.size()
    # An interrupted Format-2 append leaves a truncated record prefix at EOF.
    src = _file(tmp_path, "c1_src")
    src.put("a", {"x": rng.normal(size=8)})
    src_end = src.size()
    src.put("partial", {"x": rng.normal(size=16)})
    partial_rec = open(src.path, "rb").read()[src_end:]
    with open(file.path, "ab") as handle:
        handle.write(partial_rec[: len(partial_rec) // 2])
    assert result_of(fresh_python(_fresh(file.path), tmp_path, file.path)) == ["a"]
    with pytest.warns(RuntimeWarning, match="discarded an incomplete record"):
        file.put("b", 2)
    assert file.keys() == ("a", "b") and file.info("b").offset == end
    assert result_of(fresh_python(_fresh(file.path), tmp_path, file.path)) == ["a", "b"]


def test_corruption_of_a_committed_record_is_refused_not_truncated(tmp_path):
    file = _file(tmp_path)
    file.put("first", 1)
    file.put("second", 2)
    info = file.info("first")
    with open(file.path, "r+b") as handle:  # damage a committed header byte (its key) so its CRC fails
        handle.seek(info.payload_offset - 6)
        byte = handle.read(1)
        handle.seek(info.payload_offset - 6)
        handle.write(bytes([byte[0] ^ 0xFF]))
    size = file.size()
    writer = CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    code = """
        import json, sys
        from haplotype_reconstruction.store.container import CheckpointFile
        file = CheckpointFile(sys.argv[1], kind="contig", name="c1")
        try:
            file.put("third", 3)
            outcome = "appended"
        except ValueError as error:
            outcome = str(error)
        print("RESULT " + json.dumps([outcome, list(file.keys())]))
    """
    outcome, keys = result_of(fresh_python(code, tmp_path, writer.path))
    assert "refusing to truncate" in outcome
    assert keys == []  # nothing past the damaged record is indexed
    assert file.size() == size


def test_readers_refresh_when_another_process_appends(tmp_path):
    file = _file(tmp_path)
    file.put("a", 1)
    assert file.keys() == ("a",)  # this process has indexed the file
    code = """
        import sys
        from haplotype_reconstruction.store.container import CheckpointFile
        CheckpointFile(sys.argv[1], kind="contig", name="c1").put("from_other_process", {"v": 2})
    """
    fresh_python(code, tmp_path, file.path)
    assert file.keys() == ("a", "from_other_process")
    assert file.get("from_other_process") == {"v": 2}


def test_concurrent_processes_append_every_record(tmp_path):
    file = _file(tmp_path)
    file.put("seed", 0)
    code = """
        import sys
        from haplotype_reconstruction.store.container import CheckpointFile
        file = CheckpointFile(sys.argv[1], kind="contig", name="c1")
        for i in range(25):
            file.put(f"{sys.argv[2]}/{i}", {"i": i})
    """
    import subprocess
    import sys

    from tests.methods.execution._builders import policy_environment

    env = policy_environment(tmp_path)
    import textwrap

    processes = [
        subprocess.Popen([sys.executable, "-P", "-c", textwrap.dedent(code), file.path, tag], env=env)
        for tag in ("p", "q")
    ]
    try:
        codes = [process.wait(timeout=60) for process in processes]
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()
    assert codes == [0, 0]
    keys = file.keys()
    assert len(keys) == 51 and {f"p/{i}" for i in range(25)} | {f"q/{i}" for i in range(25)} <= set(keys)
    sequence = sorted(info.seq for info in file.infos())
    assert sequence == list(range(sequence[0], sequence[0] + 51))  # one sequence, no gap, no duplicate


def test_output_snapshots_may_be_superseded_scientific_records_may_not(tmp_path):
    file = _file(tmp_path)
    publish_output(file, "selection", "v1" * 32, {"chosen": [1]})
    with pytest.raises(CheckpointMismatch):
        publish_output(file, "selection", "v2" * 32, {"chosen": [2]})  # a changed output needs supersede=True
    publish_output(file, "selection", "v2" * 32, {"chosen": [2]}, supersede=True)
    latest = read_output(file, "selection", identity=lambda payload: "v2" * 32 if payload == {"chosen": [2]} else "")
    assert latest.payload == {"chosen": [2]}
    with pytest.raises(CheckpointMismatch):
        read_output(file, "selection", identity=lambda payload: "other")  # identity recomputed from the payload
    publish(file, "science", "s" * 64, {"value": 1})
    with pytest.raises(InvariantError, match="cannot supersede a scientific record"):
        publish_output(file, "science", "t" * 64, {"value": 2}, supersede=True)
    with pytest.raises(InvariantError):
        read_output(file, "science", identity=lambda payload: "s" * 64)


def test_publication_is_not_workflow_completion(tmp_path):
    from haplotype_reconstruction.store.protocol import is_complete
    from haplotype_reconstruction.store.status_index import completed_stages

    file = _file(tmp_path)
    publish(file, "product", "a" * 64, {"value": 1})
    assert is_complete(file, {"product": "a" * 64})
    assert completed_stages(file) == []  # no complete/<step> record until a cut marks it
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert file.keys() == ("product",)
