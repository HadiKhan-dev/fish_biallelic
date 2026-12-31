"""Evaluate only public fits, including positions at which no calls were made."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from haploom import evaluation, runs
from haploom.resources import NodeBudget
from haploom.simulator import VerifiedSimulation

EXAMPLE = Path(__file__).resolve().parents[2]/"docs/examples/simulator.toml"


def test_local_recovery_on_original_grid_and_explicit_public_binding(tmp_path):
    config = tmp_path/"source.toml"
    config.write_text(EXAMPLE.read_text().replace("count = 1000", "count = 24")
                      .replace("[20, 30, 30]", "[4, 4, 4]"))
    root = tmp_path/"fit"
    node = NodeBudget.application(2, "2GiB")
    runs.run(config, output=root, stop_after="discovery", contigs=["y"], budget=node)
    output = tmp_path/"scores"
    scores = evaluation.evaluate(root, output, budget=node, stages=["all"])
    assert scores["contigs"] == ["y"] and set(scores["skipped"]) == {"x"}
    assert list(scores["totals"]) == ["initial", "selected"]
    for row in scores["totals"].values():
        assert row["truth_alleles"] == 6*24
        assert row["markers"] == row["reconstructed_markers"]+row["uncovered_markers"] == 24
        assert row["truth_to_panel_errors_missing"]+row["represented_correct"]+row["absent_correct"] == 144
    with (output/"founders.csv").open() as table:
        assert [row["stage"] for row in csv.DictReader(table)] == ["initial", "selected"]
    assert json.loads((output/"summary.json").read_text())["stages"] == ["initial", "selected"]
    with pytest.raises(ValueError, match="unfinished"):
        evaluation.evaluate(root, tmp_path/"incomplete", stages=["initial"], budget=node)
    with pytest.raises(FileExistsError):
        evaluation.evaluate(root, output, budget=node)

    truth = root/"checkpoints"/"input"
    with pytest.raises(ValueError, match="own simulation truth"):
        evaluation.evaluate(root, tmp_path/"override", truth=truth, budget=node)
    assert not (tmp_path/"override").exists()
    with VerifiedSimulation(truth) as package:
        assert set(package.truth("y", fields="positions_bp")) == {"contig", "samples", "positions_bp"}
    public = tmp_path/"public"
    runs.run(truth, output=public, stop_after="discovery", exclude=["x"], budget=node)
    with pytest.raises(ValueError, match="--truth"):
        evaluation.evaluate(public, tmp_path/"unbound", budget=node)
    moved = evaluation.evaluate(public, tmp_path/"bound", truth=truth, budget=node)
    assert moved["stages"] == ("selected",)
    assert moved["configured"] == ["x", "y"] and moved["included"] == ["y"]
    assert moved["totals"]["selected"]["markers"] == 24
    assert node.snapshot().cpus == 0


def test_unresolved_projected_unit_retains_its_transmitted_sequences():
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from haploom.resources import _workload

    truth = np.array([[0, 0, 0, 1, 1], [0, 1, 0, 0, 1], [0, 1, 0, 0, 1]])
    unit = SimpleNamespace(indices=np.arange(4), selected=SimpleNamespace(calls=np.empty((0, 4), np.int8)))
    blank = SimpleNamespace(indices=np.empty(0, int), selected=None)
    parts, matches = [], []
    node = NodeBudget(1, 1024, resident_bytes=0)
    with (_workload(node, 1, 1024, 5) as client, client.setup(workspace=1024),
          ThreadPoolExecutor(1) as pool):
        row = evaluation._evaluate_stage(
            client, pool, 1024, "a", "selected", [blank, unit],
            lambda b: evaluation._local_unit(b, "selected", np.arange(5)),
            dict(positions_bp=np.arange(1, 6)), truth, np.ones_like(truth), parts.append, matches.append)
    assert len(parts) == 1 and len(matches) == 3
    assert row["distinct_transmitted_sequences"] == row["missed_sequences"] == 2
    assert row["sequences_without_strong_match"] == row["row_count_deficit"] == 2
    assert row["recovered_sequences"] == row["rows_without_strong_match"] == 0
    assert row["reconstructed_markers"] == 0 and row["uncovered_markers"] == 5
    assert row["truth_alleles"] == row["truth_to_panel_errors_missing"] == truth.size


def test_out38_window_independent_labeling_detects_duplicate_switches():
    """Pub-B1 (OUT38): independent per-row window labeling catches duplicate switches & preserves monotonicity."""
    rng = np.random.default_rng(123)
    truth = rng.integers(0, 2, size=(3, 300), dtype=np.int8)
    for w in range(3):
        s, e = w * 100, (w + 1) * 100
        truth[1, s:e] = 1 - truth[0, s:e]
        truth[2, s : s + 50] = truth[0, s : s + 50]
        truth[2, s + 50 : e] = 1 - truth[0, s + 50 : e]
    wt = evaluation._window_truth_table(truth, np.full((3, 300), 2, dtype=np.int32))
    at = np.arange(300, dtype=np.int64)

    # Case 1: exact duplicate switch (r1 -> truth[0] on w1, back to truth[1] on w2).
    calls_c1 = truth.copy()
    calls_c1[1, 100:200] = truth[0, 100:200]
    c1, _, cov1, _, _ = evaluation._score_unit_windows(calls_c1, at, truth, wt)
    assert c1["window_labelled_cells"] == 9  # r0, r1, and uninvolved r2 all retain labels on w1.
    assert c1["window_direct_correct"] == 4  # r0 (2) + r2 (2).
    assert c1["window_direct_wrong"] == 2  # r1 switches f1->f0 (w0->w1) and f0->f1 (w1->w2).
    assert c1["window_gap_correct"] == 0
    assert c1["window_gap_wrong"] == 0
    assert c1["window_set_direct_wrong"] <= c1["window_direct_wrong"]
    assert c1["window_set_direct_wrong"] == 2
    assert (2, 1) in cov1 and (2, 2) in cov1  # Uninvolved r2 retains w1 label and coverage.

    # Case 2: non-tied duplicate switch (r1 has 1 mismatch vs truth[0] on w1, well within <= 5%).
    calls_c2 = calls_c1.copy()
    calls_c2[1, 100] = 1 - calls_c2[1, 100]
    c2, _, cov2, _, _ = evaluation._score_unit_windows(calls_c2, at, truth, wt)
    assert c2["window_labelled_cells"] == 9
    assert c2["window_direct_correct"] == 4
    assert c2["window_direct_wrong"] == 2
    assert c2["window_gap_correct"] == 0
    assert c2["window_gap_wrong"] == 0
    assert c2["window_set_direct_wrong"] <= c2["window_direct_wrong"]
    assert c2["window_set_direct_wrong"] == 2
    assert (2, 1) in cov2 and (2, 2) in cov2

def test_evaluator_notifies_the_first_worker_of_a_later_chromosome_error(tmp_path, monkeypatch):
    from threading import Event

    config = tmp_path/"both.toml"
    config.write_text(EXAMPLE.read_text().replace("count = 1000", "count = 12")
                      .replace("[20, 30, 30]", "[4, 4, 4]"))
    root = tmp_path/"run"
    node = NodeBudget.application(2, "2GiB")
    runs.run(config, output=root, stop_after="discovery", budget=node)
    first = Event()

    def score(client, pool, name, *args, rows):
        if name == "x":
            first.set()
            client.cancelled.result(timeout=1.5)
        assert first.wait(1.)
        raise ValueError("second chromosome input mismatch")

    monkeypatch.setattr(evaluation, "_score_chromosome", score)
    with pytest.raises(ValueError, match="second chromosome input mismatch"):
        evaluation.evaluate(root, tmp_path/"scores", budget=node)
    assert not (tmp_path/"scores").exists() and not node.snapshot().cpus
