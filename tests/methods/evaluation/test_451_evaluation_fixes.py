"""Regression tests for v4.51.0 evaluation fixes (BH10-05)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from haplotype_reconstruction.evaluation.tasks import EvaluationTask, evaluate_task
from haplotype_reconstruction.results.panels import StagePanel
from tests.methods.evaluation._builders import make_contig_truth, make_painting


def test_bh10_05_evaluate_projected_slices_truth_painting_for_sample_subset():
    """BH10-05: _evaluate_projected slices truth.painting to task.names before scoring founder stages."""
    # 3 truth samples: s0 & s1 carry ONLY founder 0; excluded s2 carries ONLY founder 1.
    names = ("s0", "s1", "s2")
    positions = np.arange(1, 9, dtype=np.int64) * 100
    founders = np.array(
        [
            [0, 1, 0, 1, 0, 1, 0, 1],
            [1, 0, 1, 0, 1, 0, 1, 0],
        ],
        dtype=np.int8,
    )
    painting = make_painting([
        [(0, 8, 0, 0)],  # s0: founder 0 only
        [(0, 8, 0, 0)],  # s1: founder 0 only
        [(0, 8, 1, 1)],  # s2: founder 1 only (excluded from subset!)
    ])
    labels = np.array([
        [[0, 0]] * 8,
        [[0, 0]] * 8,
        [[1, 1]] * 8,
    ])
    alleles = founders[labels, np.arange(8)[None, :, None]]
    truth = make_contig_truth(names, positions, alleles, founders, painting=painting)

    # Reconstructed panel recovers founder 0 perfectly and has no row for founder 1.
    panel = StagePanel(positions=positions, calls=founders[:1].copy())
    subset_names = ("s0", "s1")
    reader = SimpleNamespace(
        truth_sidecar=object(),
        stage_panels=lambda _contig, _stage: (panel,),
        phase=lambda _contig: None,
        recombination=lambda _contig: None,
        simulation_truth=lambda _contig: truth,
        observation_axes=lambda _contig: SimpleNamespace(positions=positions, sample_ids=subset_names),
    )

    # On subset ("s0", "s1"), only founder 0 is represented (8 represented alleles, 8 absent for founder 1).
    # Previously truth.painting included s2, counting founder 1 as represented (16 represented, 0 absent)!
    task_sub = EvaluationTask("chr1", subset_names, ("founder_refit",), ("founder_refit",))
    eval_sub = evaluate_task(task_sub, reader)
    assert len(eval_sub.founders) == 1
    summary_sub = eval_sub.founders[0]
    assert summary_sub["represented_truth_alleles"] == 8
    assert summary_sub["absent_truth_alleles"] == 8
    assert summary_sub["represented_truth_to_panel_errors_missing"] == 0

    # On full sample set ("s0", "s1", "s2"), both founders are represented (16 represented, 0 absent).
    task_full = EvaluationTask("chr1", names, ("founder_refit",), ("founder_refit",))
    eval_full = evaluate_task(task_full, reader)
    summary_full = eval_full.founders[0]
    assert summary_full["represented_truth_alleles"] == 16
    assert summary_full["absent_truth_alleles"] == 0
