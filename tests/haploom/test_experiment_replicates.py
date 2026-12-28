"""One admitted worker streams native experiments and delivers whole-replicate scores."""

from functools import partial
from weakref import ref

import numpy as np
import pytest

from haploom.drawing import _reservation
from haploom.experiment import Experiment, SimulationTruth, observation_id
from haploom.replicates import run_replicates
from haploom.resources import NodeBudget
from haploom.simulation import Observations

_BYTES = 256 << 20
_FOUNDERS = np.array([[0, 0, 1], [1, 1, 0], [0, 1, 0]], dtype=np.int8)


@pytest.fixture
def plan(tmp_path):
    # The first three markers identify each homozygous parent independently
    # of the random initial homologue. The contigs have unequal lengths.
    for name, size in (("z", 3), ("a", 11)):
        panel = np.repeat(_FOUNDERS[:, np.arange(size) % 3], 2, axis=0)
        np.savez(tmp_path / f"{name}.npz", positions=1 + 101 * np.arange(size), alleles=panel)
    options = dict(seed="random", source=dict(kind="file", file=tmp_path),
                   cohorts=[7], depth=9, reads=dict(error_rate=0),
                   mutation_rate=0, generating_rate_cm_per_mb=0)
    return Experiment(options, contigs=("z", "a"), realized_seed=2**90 + 41, replicate=8)


def _analyze(obs):
    assert isinstance(obs, Observations)
    assert set(vars(obs)) == {"contig", "samples", "positions_bp", "ad"}
    assert obs.ad.shape == (7, len(obs.positions_bp), 2)
    return obs.contig, observation_id(obs)


def _score(answer, truth):
    assert isinstance(truth, SimulationTruth)
    name, digest = answer
    assert name == truth.panel.axis.contig and digest == truth.observation_id
    # The private lineage includes three founder diploids followed by
    # seven children. Infer parent indices from the inherited alleles.
    observed = truth.alleles[:, :3].transpose(0, 2, 1)
    matches = (observed[:, :, None, :] == _FOUNDERS).all(axis=-1)
    assert (matches.sum(axis=-1) == 1).all()
    parents = matches.argmax(axis=-1)
    assert (parents[:, 0] != parents[:, 1]).all()
    labels = [int(path[1][0]) // 2 for path in truth.lineage.founders[6:]]
    np.testing.assert_array_equal(parents.ravel(), labels)
    return digest, tuple(labels)


def _emit(rows, replicate, summary):
    rows.append((replicate, summary))


def _options(rows):
    return dict(analyze=_analyze, score=_score, emit=partial(_emit, rows),
                cpus=1, memory_bytes=_BYTES, worker_bytes=_BYTES, timeout_s=5)


def test_one_family_per_id_with_the_bound_seed_and_no_partial_deliveries(plan):
    rows = []
    ids = (2**40 + 9, 3, 2**40 + 9)
    assert run_replicates(plan, iter(ids), batch_size=2, **_options(rows)) == len(ids)
    assert [i for i, _ in rows] == list(ids)
    assert rows[0] == rows[2] and rows[0][1] != rows[1][1]
    for i, summaries in rows[:2]:
        assert tuple(summaries) == ("z", "a")
        assert summaries["z"][1] == summaries["a"][1]
        direct = Experiment(plan.options, contigs=plan.contigs, replicate=i, realized_seed=plan.seed)
        for name in direct.contigs:
            obs, truth = direct.draw(name)
            assert summaries[name] == _score(_analyze(obs), truth)
    assert plan.replicate == 8 and plan.options["seed"] == "random"


def _small_view(previous, budget, obs):
    # Small score views must not pin a previous contig's full allocation.
    assert all(array() is None for array in previous)
    previous.append(ref(obs.ad))
    usage = budget.snapshot()
    assert (usage.cpus, usage.active_bytes) == (1, _BYTES)
    return obs.ad[0, :1]


def _keep_view(view, truth):
    return {"first": view}


def test_summary_views_release_dense_data_before_the_next_contig(plan):
    budget = NodeBudget(1, _BYTES, resident_bytes=0)
    rows, previous = [], []
    options = _options(rows) | dict(analyze=partial(_small_view, previous, budget), score=_keep_view)
    assert run_replicates(plan, [2], budget=budget, **options) == 1
    assert len(previous) == 2 and all(array() is None for array in previous)
    assert rows[0][1]["z"]["first"].shape == (1, 2)
    assert not budget.snapshot().reserved_bytes


def _fail_last(answer, truth):
    if answer[0] == "a":
        raise RuntimeError("second chromosome failed")
    return _score(answer, truth)


def test_failure_in_one_contig_releases_grant_and_allows_whole_id_retry(plan):
    rows = []
    budget = NodeBudget(1, _BYTES, resident_bytes=0)
    with pytest.raises(RuntimeError, match="second chromosome"):
        run_replicates(plan, [7], budget=budget, **(_options(rows) | dict(score=_fail_last)))
    assert not rows and not budget.snapshot().reserved_bytes
    assert run_replicates(plan, [7], budget=budget, **_options(rows)) == 1
    assert tuple(rows[0][1]) == plan.contigs


def test_admit_largest_chromosome_before_reading_ids(plan):
    first, largest = (_reservation(plan, name)[0] for name in plan.contigs)
    assert first < largest
    source = (pytest.fail("read an ID before checking memory") for _ in range(1))
    with pytest.raises(MemoryError, match="worker_bytes"):
        run_replicates(plan, source, **(_options([]) | dict(worker_bytes=largest - 1)))
    # Check the boundary without actually launching under a minimal grant.
    assert run_replicates(plan, [], **(_options([]) | dict(worker_bytes=largest))) == 0
