"""Linux limits and outstanding input costs under a single node grant."""

import io
from pathlib import Path

import pytest

from haploom import resources


@pytest.mark.parametrize("legacy", [False, True])
def test_job_ancestor_and_physical_headroom_both_apply(tmp_path, monkeypatch, legacy):
    root = tmp_path / "memory"
    job = root / "job"
    step = job / "step"
    step.mkdir(parents=True)
    if legacy:
        membership = "3:memory:/team/job/step"
        fs, usage, limit = "cgroup cgroup rw,memory", "memory.usage_in_bytes", "memory.limit_in_bytes"
        stats = "total_inactive_file 210\ntotal_dirty 7\ntotal_writeback 3\ninactive_file 0\n"
    else:
        membership = "0::/team/job/step"
        fs, usage, limit = "cgroup2 cgroup rw", "memory.current", "memory.max"
        stats = "inactive_file 210\nfile_dirty 7\nfile_writeback 3\n"
        (root / limit).write_text("max")
    mount = f"3 1 0:2 /team {root} rw - {fs}"
    (job / limit).write_text("10000")
    (job / usage).write_text("9900")
    (step / limit).write_text("8000")
    (step / usage).write_text("7500")
    (job / "memory.stat").write_text(stats)
    read = Path.read_text

    def proc(path, *args, **kwargs):
        if str(path) == "/proc/self/cgroup":
            return membership
        if str(path) == "/proc/self/mountinfo":
            return mount
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", proc)
    monkeypatch.setattr(resources, "open", lambda path: io.StringIO("MemAvailable: 1 kB\n"), raising=False)
    limits = tuple(resources._limits())
    assert resources._headroom(limits) == 300  # Parent includes 200 bytes of clean inactive files.
    (job / usage).write_text("4000")
    assert resources._headroom(limits) == 500  # The smaller step now binds.
    (step / usage).write_text("2000")
    assert resources._headroom(limits) == 1024  # Physical memory still bounds both.


def test_pending_part_of_resident_reserve_limits_preparation(monkeypatch):
    monkeypatch.setattr(resources, "_headroom", lambda limits: 600)
    budget = resources.NodeBudget(1, 4096, resident_bytes=1024)
    assert budget._measure() == 0
    budget = resources.NodeBudget(1, 4096, resident_bytes=1024, pending_bytes=400)
    assert budget._measure() == 200
    assert budget.snapshot().reserved_bytes == 1024
    with pytest.raises(ValueError):
        resources.NodeBudget(1, 4096, resident_bytes=1024, pending_bytes=1025)
