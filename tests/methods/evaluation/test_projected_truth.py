"""VCF-route scoring uses semantic sample and site axes from the bound observation truth."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.results.truth import project_truth
from haplotype_reconstruction.simulation.truth import TruthFlips
from tests.methods.evaluation._builders import make_contig_truth, make_crossovers, make_painting


@pytest.fixture
def truth():
    names = ("c", "a", "b")
    positions = np.arange(10, 70, 10, dtype=np.int64)
    founders = np.array([[0, 1, 0, 1, 1, 0], [1, 0, 1, 0, 0, 1]], dtype=np.int8)
    chunks = [[(0, 2, 0, 1), (2, 6, 1, 0)], [(0, 6, 1, 1)], [(0, 4, 0, 0), (4, 6, 0, 1)]]
    labels = np.array([
        [[0, 1], [0, 1], [1, 0], [1, 0], [1, 0], [1, 0]],
        [[1, 1]] * 6,
        [[0, 0]] * 4 + [[0, 1]] * 2,
    ])
    alleles = founders[labels, np.arange(6)[None, :, None]]
    base = make_contig_truth(
        names, positions, alleles, founders, painting=make_painting(chunks),
        crossovers=make_crossovers([(0, "c", "a", 0, 1, [24.0]), (1, "a", "b", 1, 0, [29.5]),
                                    (2, "b", "a", 1, 1, [48.0])]),
    )
    missed = np.zeros((3, 6), dtype=bool)
    missed[2, 2] = True
    return replace(
        base, missed=missed, systematic_site=(positions == 50),
        flips=TruthFlips(np.array([0, 2, 2, 2, 2, 3, 4]), np.array([1, 2, 3, 4])),
    )


def test_projection_remaps_intervals_and_flips_but_keeps_meiosis_events_in_base_pairs(truth):
    projected = project_truth(truth, np.array([10, 30, 50, 60]), ["b", "c"])
    assert projected.sample_ids == ("b", "c")
    assert_array_equal(projected.positions, [10, 30, 50, 60])
    assert_array_equal(projected.alleles, truth.alleles[[2, 0]][:, [0, 2, 4, 5]])
    assert_array_equal(projected.missed, [[False, True, False, False], [False] * 4])
    assert_array_equal(projected.systematic_site, [False, False, True, False])
    assert_array_equal(projected.painting.offsets, [0, 2, 4])
    assert_array_equal(projected.painting.start, [0, 2, 0, 1])
    assert_array_equal(projected.painting.end, [2, 4, 1, 4])
    assert_array_equal(projected.painting.hap1, [0, 0, 0, 1])
    assert_array_equal(projected.painting.hap2, [0, 1, 1, 0])
    assert_array_equal(projected.flips.offsets, [0, 0, 1, 2, 2])
    assert_array_equal(projected.flips.markers, [2, 1])
    assert projected.crossovers.child == ("c", "b")
    assert_array_equal(projected.crossovers.child_index, [1, 0])
    assert_array_equal(projected.crossovers.positions, [24.0, 48.0])  # retained coordinates
    assert_array_equal(projected.founder_haplotypes, truth.founder_haplotypes[:, [0, 2, 4, 5]])


@pytest.mark.parametrize(
    "sites,names,message",
    [([20, 10], ["a"], "strictly increasing"), ([10, 65], ["a"], "sites are absent"),
     ([15, 30], ["a"], "sites are absent"), ([10], ["a", "a"], "unique sample identifiers"),
     ([10], ["z"], "samples absent"), ([10.0], ["a"], "integer positions")],
)
def test_unbound_run_axes_are_refused(truth, sites, names, message):
    with pytest.raises(InputError, match=message):
        project_truth(truth, np.asarray(sites), names)


def test_sidecar_evaluation_keeps_removed_truth_sites_out_of_the_phase_denominator(truth):
    from types import SimpleNamespace

    from haplotype_reconstruction.evaluation.evaluate import collect, new_report
    from haplotype_reconstruction.evaluation.tasks import EvaluationTask, evaluate_task
    from tests.methods.evaluation._builders import make_phase_arrays

    names = ("b", "c")
    columns = np.array([0, 2, 4, 5])
    positions = truth.positions[columns]
    phase = make_phase_arrays(names, positions, truth.alleles[[2, 0]][:, columns])
    axes = SimpleNamespace(positions=positions, sample_ids=names)
    reader = SimpleNamespace(
        truth_sidecar=object(),
        phase=lambda _contig: phase,
        recombination=lambda _contig: None,
        simulation_truth=lambda _contig: truth,
        observation_axes=lambda _contig: axes,
    )
    task = EvaluationTask("chr1", ("c", "b"), (), ("available",), parent_counts=np.array([2, 1]))
    evaluated = evaluate_task(task, reader)
    row = evaluated.chromosome
    # The native route's columns: sites counts the truth markers, site_qc_removed_sites the removed ones
    # (without embedding full qc_removed_positions lists that break standard csv.reader).
    assert row["sites"] == 6 and "truth_sites" not in row and "qc_removed_sites" not in row
    assert row["site_qc_removed_sites"] == 2 and "qc_removed_positions" not in row
    assert row["called_genotypes"] == 8 and row["genotype_errors"] == 0
    assert row["switch_errors"] == 0
    assert "chr1/recombination" in evaluated.skipped
    assert row["site_qc_removed_sites"] == 2
    report = new_report(1, names, task.requested, ".")
    collect(report, [evaluated.parts()])
    assert report["totals"]["site_qc_removed_sites"] == 2


@pytest.mark.parametrize("requested,missing", [("family_phase", "family phase"), ("recombination", "recombination map")])
def test_explicit_missing_sidecar_products_raise_at_their_own_stage(truth, requested, missing):
    from types import SimpleNamespace

    from haplotype_reconstruction.evaluation.tasks import EvaluationTask, evaluate_task

    reader = SimpleNamespace(
        truth_sidecar=object(),
        phase=lambda _contig: None,
        recombination=lambda _contig: None,
        simulation_truth=lambda _contig: truth,
        observation_axes=lambda _contig: SimpleNamespace(positions=truth.positions),
    )
    task = EvaluationTask("chr1", truth.sample_ids, (), (requested,))
    with pytest.raises(InputError, match=f"no completed {missing}"):
        evaluate_task(task, reader)
