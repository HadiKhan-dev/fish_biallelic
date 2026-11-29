"""Completion can resume one finished range before publishing the gathered contig."""

import numpy as np
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import LocalPanel
from haplotype_reconstruction.engine.graph import TaskKey
from haplotype_reconstruction.science.assembly.completion.parameters import CompletionParameters
from haplotype_reconstruction.science.assembly.evidence import AssemblyEvidence
from haplotype_reconstruction.science.assembly.run import AssemblyInputs
from haplotype_reconstruction.stages.assembly.completion import complete_stage, expand_completion
from haplotype_reconstruction.stages.assembly.records import COMPLETION, RecordCapability
from haplotype_reconstruction.store.container import CheckpointFile
from tests.methods.assembly_u._builders import genotype_scoring


def test_gathered_completion_resumes_ranges_and_agrees_with_the_single_task(tmp_path):
    from haplotype_reconstruction.core.ties import TieSettings

    blocks, sites, samples = 17, 4, 4
    positions = 100 * np.arange(1, blocks * sites + 1)
    calls = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.int8)
    genotypes = np.tile(np.repeat(calls, 2, axis=0) * 2, (1, blocks))
    neutral = genotype_scoring(genotypes).astype(np.float64)
    kept, depth = np.ones(sites, bool), np.ones(samples, bool)
    panels = tuple(
        LocalPanel(b, b * sites, positions[b * sites:(b + 1) * sites], kept, calls, calls.astype(float),
                   np.ones(calls.shape), depth, np.zeros(samples, dtype=np.int8), 0.0)
        for b in range(blocks)
    )
    evidence = AssemblyEvidence(positions, neutral, neutral.astype(np.float32), np.ones(genotypes.shape, bool),
                                 np.ones(len(positions), bool), "synthetic")
    inputs = AssemblyInputs(panels, evidence, ChromosomeGeneticMap("c1"))
    parameters = CompletionParameters()
    capability = RecordCapability(CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1"), "test", "test")
    options = dict(ties=TieSettings(), parent=TaskKey("assembly", "completion", "c1"), max_cores=1)

    def keep(product, *, cores):
        assert cores == 1
        return product

    expanded = expand_completion(inputs, parameters, capability, keep, **options)
    assert [len(task.args[0]) for task in expanded.subtasks] == [16, 1]
    finished = expanded.subtasks[0]
    first = finished.function(*finished.args)
    assert capability.load(f"{COMPLETION}/range000000") is not None
    restarted = expand_completion(inputs, parameters, capability, keep, **options)
    replayed = restarted.subtasks[0]
    saved = replayed.function(*replayed.args)
    assert len(first) == len(saved) == 16
    for original, restored in zip(first, saved, strict=True):
        assert type(original) is type(restored)
    last = restarted.subtasks[1]
    gather = restarted.gather
    gathered = gather.function(*gather.args[:5], (saved, last.function(*last.args)), gather.args[-1])
    direct = complete_stage(inputs, parameters, None)
    reused = expand_completion(inputs, parameters, capability, keep, **options)
    for part in (gathered, reused):
        assert len(part.prepared) == blocks
        for expected, actual in zip(direct.prepared, part.prepared, strict=True):
            assert_array_equal(expected.released, actual.released)
            assert_array_equal(expected.inference, actual.inference)
            assert_array_equal(expected.positions, actual.positions)
