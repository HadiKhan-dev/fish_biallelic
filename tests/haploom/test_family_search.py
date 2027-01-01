"""Joint search recovery and preserved stage identities on copies."""
from pathlib import Path

import numpy as np
import pytest

from haploom import family_sources, family_stage, kinship, local_stage, records, relatedness, runs
from haploom.family_model import FamilyModel, one_source
from haploom.resources import NodeBudget, _workload

DOCS = Path(__file__).resolve().parents[2]/"docs"/"examples"


def _observed(tmp_path, populations):
    config = tmp_path/"design.toml"
    text = (DOCS/"observed.toml").read_text()
    for name in ("observed.vcf", "cross-map.tsv"):
        text = text.replace(f'"{name}"', f'"{DOCS/name}"')
    config.write_text(text.replace("[input]", f"[input]\nsource_populations = {populations}"))
    return config


def _unexpected(*args, **kwargs):
    pytest.fail("a completed calculation ran on resume")


@pytest.mark.parametrize("populations,rate", [(1, .0199), (2, None)])
def test_interrupted_rate_reuses_search_and_preserves_joint_axis(tmp_path, monkeypatch, populations, rate):
    node = NodeBudget.application(3, "2GiB")
    config = _observed(tmp_path, populations)
    root, other, control = [tmp_path/n for n in ("partial", "resumed", "clean")]
    options = dict(stop_after="relatedness", budget=node, outlier_rate=rate)
    runs.run(config, output=control, **options)

    def interrupt(*args, **kwargs):
        raise InterruptedError("before rate")

    with monkeypatch.context() as patch:
        patch.setattr(relatedness, "estimate_rate", interrupt)
        with pytest.raises(InterruptedError, match="before rate"):
            runs.run(config, output=root, **options)
    status = runs.status(root)
    joint = status["relatedness"]
    assert status["state"] == joint["state"] == "partial"
    assert status["stage"] == "relatedness" and joint["phase"] == "support"
    assert joint["bytes"] > 0
    # A partial fit must not be usable as a published set of families.
    assert not (Path(status["checkpoint_root"])/"relatedness"/"families").exists()
    with pytest.raises(ValueError, match="pilot"):
        family_stage.relatedness(root, budget=node, outlier=.037)
    receipt = runs.copy_run(root, other, budget=node, contigs=["chr1"])
    assert receipt["family_search"] and not receipt["relatedness"]
    assert receipt["assessed"] == ["chr2", "chr1"]
    assert runs.status(other)["relatedness"]["phase"] == "support"
    with monkeypatch.context() as patch:
        # The pilot is complete. Even its rounded diagnostic values
        # must come from the saved decision, without another fit.
        patch.setattr(local_stage, "strict_pilot", _unexpected)
        patch.setattr(family_sources, "_estimate", _unexpected)
        patch.setattr(family_sources, "_condition", _unexpected)
        patch.setattr(relatedness, "frequency_weight", _unexpected)
        patch.setattr(kinship._Partition, "merges", _unexpected)
        patch.setattr(kinship._Partition, "support", _unexpected)
        result = family_stage.relatedness(other, budget=NodeBudget.application(1, "2GiB"))
    assert not Path(result["checkpoint"]).with_name("search").exists()
    assert runs.status(other)["relatedness"]["state"] == "complete"
    with family_stage.families(other, budget=node) as held, family_stage.families(control, budget=node) as fresh:
        for name in ("family_of", "parents", "slot_class", "half_sib", "sweeps", "converged"):
            np.testing.assert_array_equal(getattr(held, name), getattr(fresh, name))
        # Well below the uncertainty of the model and above reduction noise.
        for name in ("support", "score", "parent_support", "slot_class_probability", "half_sib_gain"):
            np.testing.assert_allclose(getattr(held, name), getattr(fresh, name), rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(held.sources.frequencies, fresh.sources.frequencies, rtol=1e-8, atol=1e-9)
        assert held.rate.decision == fresh.rate.decision
        assert held.pilot["source"] == fresh.pilot["source"]
        np.testing.assert_allclose(held.pilot["rate"], fresh.pilot["rate"], rtol=1e-8, atol=1e-9)
    assert node.snapshot().cpus == 0


def test_last_allowed_merge_cannot_veto_an_unchecked_successor():
    from copy import deepcopy
    from types import SimpleNamespace

    from haploom.dosages import cohort
    from haploom.emissions import cell_log_likelihood
    from haploom.family_model import FamilySteps
    from haploom.genetic_map import load_map

    # Only the central sample covers all 30 private marker ranges.
    # The very last merge opens a previously untested comparison.
    n, m = 32, 480
    ad = np.zeros((n, m, 2), np.int32)
    ad[0, -1, 0], ad[-1, :-1, 0] = 6000, 10
    for row in range(1, n-1):
        ad[row, 16*(row-1):16*row, 0] = 310
    ad[-2, -1, 0] = 10
    gl = cell_log_likelihood(ad)
    observed = ad[..., 0] > 0
    dosage, bg = cohort(gl, observed, leave_one_out=True)
    site = SimpleNamespace(contig="x", samples=tuple(map(str, range(n))), kept=np.arange(m),
                           positions_bp=1+np.arange(m)*20000, sharing=None, precision=None, observed_samples=observed.sum(0),
                           frequencies=dosage, intervals_morgans=np.full(m-1, .001), fallback_bp=np.full(m-1, 20000))

    def tiles(fit, indices, project):
        yield project(SimpleNamespace(original=indices, log_likelihoods=gl[:, indices], background=bg[:, indices]))

    def solve(steps):
        return relatedness._fit_selected([site], tiles, load_map(None, fallback_cm_per_mb=5.),
                                         outlier=0., misread=0., populations=1, rate_estimate="veto",
                                         map_jobs=None, cache_bytes=0, allele_order=None, progress=steps)

    saved = {}

    def save(key, values):
        if key == "merges":
            saved.update(deepcopy(values))

    fresh = solve(FamilySteps(publish=save))
    resumed = solve(FamilySteps(saved))
    assert fresh.converged and resumed.converged
    assert len(fresh.members) == 1
    assert fresh.rate.meioses == resumed.rate.meioses == 64
    np.testing.assert_array_equal(fresh.family_of, resumed.family_of)
    # Full recomputation can reorder additions within a tile.
    np.testing.assert_allclose(fresh.score, resumed.score, rtol=1e-8, atol=1e-9)


def test_sweep_commits_resume_after_a_rename_failure(tmp_path, monkeypatch):
    calls = np.array([[0, 0, 1, 0, 1, 2], [0, 0, 0, 0, 1, 2],
                      [2, 2, 1, 1, 0, 1], [2, 2, 1, 1, 0, 2]])
    gl = np.log(np.maximum(np.eye(3)[calls], .001))
    laws = one_source(gl, np.full(6, .5))
    path = tmp_path/"search"
    key = ("ordered", .0199, None)
    visited = []
    before = kinship._Partition.merges

    def track(partition):
        visited.append(tuple(partition.of))
        return before(partition)

    def run():
        model = FamilyModel(laws, [(0, 3), (3, 6)])
        with _workload(node, 1, node.capacity, 60) as client, client.setup():
            return kinship.fit_families(model, progress=family_stage._search(client, path, key))

    node = NodeBudget.application(1)
    clean = kinship.fit_families(FamilyModel(laws, [(0, 3), (3, 6)]))
    rename = records.os.replace

    def halt(src, dest):
        if dest == path and path.exists():
            raise InterruptedError("during second commit")
        return rename(src, dest)

    monkeypatch.setattr(kinship._Partition, "merges", track)
    with monkeypatch.context() as patch:
        patch.setattr(records.os, "replace", halt)
        with pytest.raises(InterruptedError, match="second commit"):
            run()
    assert records.payload_info(path)[0][1:] == ("merges", 1)
    committed = family_stage._read_search(path, key)
    assert "sweep" in committed and "merges" not in committed
    visited.clear()
    fit = run()
    assert visited[0] == tuple(committed["sweep"][0]) and tuple(range(len(gl))) not in visited
    np.testing.assert_array_equal(fit.family_of, clean.family_of)
    np.testing.assert_array_equal(fit.parents, clean.parents)
    np.testing.assert_allclose(fit.score, clean.score, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("stage", ["quality", "relatedness"])
def test_copy_preserves_changed_code_without_approving_reuse(tmp_path, monkeypatch, stage):
    node = NodeBudget.application(2, "2GiB")
    root, copied = tmp_path/"fit", tmp_path/"transfer"
    runs.run(DOCS/"observed.toml", output=root, budget=node, stop_after="relatedness", outlier_rate=.0199)
    digest = runs.status(root)["code"][stage]
    old = runs._current_code
    monkeypatch.setattr(runs, "_current_code", lambda frozen: old(frozen) | {stage: "changed"})
    top = runs.copy_run(root, copied, budget=node, through=stage)
    assert top["code_changes"] == [stage] and top["code_warnings"]
    assert runs.status(copied)["code"][stage] == digest
    with pytest.raises(ValueError, match=f"{stage} code changed"):
        runs.run(copied, budget=node, stop_after=stage)
    with pytest.warns(UserWarning, match="equivalence"):
        runs.run(copied, budget=node, stop_after=stage, reuse_records=[stage])
    assert node.snapshot().cpus == 0
