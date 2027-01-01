"""Public errors and pressure cases from the joint inference review."""

from pathlib import Path
from threading import Event, current_thread, main_thread

import numpy as np
import pytest

from haploom import api, invocations, resources, runs
from haploom.observation_law import mixture_fraction


def test_sharing_law_has_the_same_root_for_bins_and_full_sites():
    # Both endpoints have saturated contrasts. At the optimum the log
    # derivative is zero for three successes and seven failures.
    x = np.array([500., -500., 0.])
    count = np.array([3, 7, 250])
    for estimate in (mixture_fraction(x, count), mixture_fraction(np.repeat(x, count))):
        np.testing.assert_allclose(estimate, .3, rtol=1e-9, atol=1e-9)


def test_exhausted_selection_cannot_silently_run_every_chromosome(tmp_path, monkeypatch):
    from types import SimpleNamespace

    for key in ("contigs", "reuse_records"):
        with pytest.raises(ValueError, match=key):
            api.run(tmp_path, **{key: iter(())})

    def inspect(command, **kwargs):
        assert "--exclude" in command
        assert "--contigs=one" in command
        return SimpleNamespace(returncode=0, stderr="", stdout='{"state":"complete"}')

    monkeypatch.setattr(api.subprocess, "run", inspect)
    assert api.run(tmp_path, exclude=iter(()), contigs=iter(["one"]))["state"] == "complete"


@pytest.mark.parametrize("direct", [False, True])
def test_output_conflict_is_a_usage_error_on_both_api_paths(tmp_path, direct):
    example = Path(__file__).resolve().parents[2]/"docs/examples/simulator.toml"
    item = tmp_path/"keep.txt"
    item.write_text("untouched")
    with pytest.raises(ValueError, match="new or empty"):
        api.run(example, output=tmp_path, stop_after="init", cores=1, in_process=direct)
    assert item.read_text() == "untouched"


def test_delayed_measurement_cannot_overwrite_a_terminal_receipt(tmp_path, monkeypatch):
    # Hold a slow process-tree read outside the publication lock. Simulate
    # a join deadline, then let that very same observer finish.
    entered, release = Event(), Event()
    original = invocations._tree
    join = invocations.Thread.join
    blocked = []

    def tree():
        if current_thread() is not main_thread():
            blocked.append(current_thread())
            entered.set()
            assert release.wait(5)
        return original()

    def no_wait(thread, timeout=None):
        return join(thread, 0 if blocked and thread is blocked[0] else timeout)

    node = resources.NodeBudget(1, 1 << 30, resident_bytes=0)
    monkeypatch.setattr(invocations, "_SAMPLE", .01)
    monkeypatch.setattr(invocations, "_tree", tree)
    monkeypatch.setattr(invocations.Thread, "join", no_wait)
    try:
        with invocations.invocation(tmp_path, "run", node) as attempt:
            assert entered.wait(2.)
            attempt.finish("complete")
        done = invocations.latest(tmp_path)
        assert done["state"] == "complete" and "monitor_warning" in done
    finally:
        release.set()
        if blocked:
            join(blocked[0], 2)
    # Repeated reads of the same saved JSON object, with no new calculations.
    assert invocations.latest(tmp_path) == done


def test_linked_settings_bind_the_effective_assembly_law():
    linked = runs._assembly_options()
    for classes in (3, 5, 7, 9):
        for rounds in (2, "auto"):
            settings = dict(assembly=dict(read_classes=classes, feedback_rounds=rounds))
            assert runs._assembly_options(settings) == linked
    assert runs._assembly_options(dict(assembly=dict(read_classes=1))) != linked
    assert runs._assembly_options(feedback_rounds=1) != linked
