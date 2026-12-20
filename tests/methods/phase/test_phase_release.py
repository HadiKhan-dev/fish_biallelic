"""Checks at the phase release, storage and diagnostic boundaries."""

from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.phase import SampleRelease
from haplotype_reconstruction.science.phase.agreement import agreement, edge_chains
from haplotype_reconstruction.science.phase.component import PhaseWorkspace, phase_component, phase_contig
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from haplotype_reconstruction.science.phase.transmission_passages import _continuation_odds
from haplotype_reconstruction.stages.phase.records import PhaseMemo
from haplotype_reconstruction.stages.phase.tasks import use_windows
from haplotype_reconstruction.store.container import CheckpointFile
from tests.methods.phase import _fp_builders as fb


@pytest.mark.method_unit("fp20")
def test_passage_odds_include_flanks_and_both_endpoint_orientations():
    likelihood = np.array([[1, 2, 1, 4], [3, 1, 2, 6], [4, 2, 1, 3], [1, 3, 1, 2], [5, 1, 1, 2]])
    switch = np.array([[0.11, 0.18, 0.29, 0.21], [0.14, 0.26, 0.13, 0.24]])
    labels = np.broadcast_to([[0, 1], [0, 1]], (5, 2, 2)).copy()
    focal = np.broadcast_to(np.array([[0], [1]]), (2, 5)).copy()
    mass = np.zeros(2)
    for path in product(range(4), repeat=5):
        if path[1] not in (1, 2) or path[3] not in (1, 2):
            continue
        weight = float(np.prod(likelihood[np.arange(5), path])) / 4
        for edge, (a, b) in enumerate(zip(path[:-1], path[1:], strict=True)):
            weight *= switch[0, edge] if a // 2 != b // 2 else 1 - switch[0, edge]
            weight *= switch[1, edge] if a % 2 != b % 2 else 1 - switch[1, edge]
        mass[int(path[1] != path[3])] += weight
    actual = _continuation_odds(np.log(likelihood), switch, labels, focal, np.array([[1, 3]]))
    # Direct enumeration and log-space messages may differ through reduction order.
    assert_allclose(actual, [np.log(mass[0] / mass[1])], atol=1e-10, rtol=0)


@pytest.mark.method_unit("fp20")
def test_agreement_unions_breaks_and_splits_a_relative_flip():
    left = np.array([[0, 1], [0, 1], [0, 0], [0, 1], [0, 1], [1, 1], [0, 1]], dtype=np.int8)
    right = np.array([[1, 0], [1, 0], [1, 1], [0, 1], [1, 0], [1, 1], [1, 0]], dtype=np.int8)
    undetermined = np.zeros(len(left), dtype=bool)
    second_undetermined = undetermined.copy()
    second_undetermined[4] = True
    baseline = np.full((2, len(left)), 0.875, dtype=np.float32)
    other = np.full_like(baseline, 0.75)
    agreed = agreement(
        SampleRelease(left, undetermined, (0, 3), baseline, None),
        SampleRelease(right, second_undetermined, (2,), other, None),
        np.array([0, 0, 1, 1, 2, 3, 3]),
    )
    expected = left.copy()
    expected[2] = -1
    assert_array_equal(agreed.calls, expected)
    assert_array_equal(agreed.undetermined, second_undetermined)
    assert_array_equal(agreed.set_starts, [3, 4, 5])
    assert_array_equal(agreed.scores[:, 2], [-1, -1])
    assert agreed.scores[1, 4] == -1
    assert agreed.scores[1, 0] == 0.75  # selected from an exactly representable input


@pytest.mark.method_unit("fp21")
def test_edge_release_aligns_each_reset_segment_and_blocks_mixed_orientation():
    bins = 6
    labels = np.tile(np.array([0, 1])[None, :, None], (2, 1, bins))
    mirror = labels.copy()
    columns = [0, 2]
    mirror[0][:, columns] = mirror[0][::-1, columns]
    model = SimpleNamespace(B=bins, X=labels, par=np.array([[-1, -1], [0, -1]]))
    other = SimpleNamespace(X=mirror)
    reset_c = np.zeros(bins, dtype=bool)
    reset_c[[1, 2]] = True
    blocked_c = np.zeros(bins, dtype=bool)
    blocked_c[1] = True
    starts = ((np.zeros(bins, dtype=bool), np.zeros(bins, dtype=bool)), (reset_c, blocked_c))
    a = np.zeros((2, 2, 2, bins))
    a[1, 0, 0] = [0.95, 0.95, 0.95, 0.95, 0.93, 0.86]
    b = a.copy()
    b[1, 0, :, 0] = [0, 0.925]
    source, support, reset = edge_chains(model, other, a, b, [0.1, 0.1, 0.1, 0.5, 0.1], starts, 0.9)[(0, 1, 0)]
    # D10-26: local transition break between swapped bin 2 and unswapped bin 3 resets bin 3 locally.
    assert_array_equal(reset, [True, True, True, True, True, False])
    assert_array_equal(source, [0, -1, -1, -1, 0, -1])
    # Support is a direct input selection followed by a float32 conversion.
    assert_array_equal(support, np.array([0.925, 0, 0, 0, 0.93, 0], dtype=np.float32))


def _contig(inputs, parameters, workspace=None, *, allocate=None):
    obs = inputs.observations
    return phase_contig(inputs.contig, obs.sample_ids, obs.positions, (inputs,), parameters,
                        inputs.pedigree, workspace, allocate=allocate)


def _assert_release_equal(left, right):
    for name in ("calls", "frame_undetermined", "phase_breaks", "phase_break_offsets", "chain_source", "chain_reset"):
        assert_array_equal(getattr(left, name), getattr(right, name), err_msg=name)
    # Continuous posteriors stored in float32 may round differently across storage routes.
    assert_allclose(left.chain_support, right.chain_support, atol=5e-7, rtol=0)
    assert left.edges_identity == right.edges_identity


@pytest.mark.method_unit("fp22")
def test_resident_and_windowed_release_preserve_mapped_calls_and_chains(rng, tmp_path):
    inputs, _ = fb.component(rng, bins=5, sites_per_bin=6)
    params = PhaseParameters()
    assert not use_windows(4, 30, "auto")
    assert use_windows(4, 30, "windowed")
    allocated = []

    def allocate(shape, fill, *, dtype):
        buffer = np.memmap(tmp_path / f"release-{len(allocated)}", shape=shape, dtype=dtype, mode="w+")
        buffer.fill(fill)
        allocated.append(buffer)
        return buffer

    resident = _contig(inputs, params)
    windowed = _contig(inputs, params, PhaseWorkspace(windowed=True), allocate=allocate)
    assert len(allocated) == 5
    assert isinstance(windowed.calls, np.memmap)
    _assert_release_equal(resident, windowed)


@pytest.mark.method_unit("fp23")
def test_phase_memo_resumes_complete_batches_and_binds_the_derivation(rng, tmp_path):
    inputs, _ = fb.component(rng, bins=5, sites_per_bin=6)
    params = PhaseParameters()
    expected = SimpleNamespace(identity="phase-snapshot")
    file = CheckpointFile(tmp_path / f"{inputs.contig}.ckpt", name=inputs.contig, kind="contig")

    class PausedRelease(RuntimeError):
        pass

    class PausingMemo(PhaseMemo):
        def save(self, unit, value):
            super().save(unit, value)
            if unit[1] == "release":
                raise PausedRelease

    interrupted = PausingMemo(file, expected)
    with pytest.raises(PausedRelease):
        phase_component(inputs, params, PhaseWorkspace(memo=interrupted, release_batch=interrupted.batch))
    resume = PhaseMemo(file, expected)
    assert resume.lookup((0, "component")) is None
    resumed = _contig(inputs, params, PhaseWorkspace(memo=resume, release_batch=resume.batch))
    assert resume.reused == 2  # the solve and the first completed release batch
    assert resume.lookup((0, "component")) is not None
    different = PhaseMemo(file, SimpleNamespace(identity="another-snapshot"))
    assert different.lookup((0, "solve")) is None
    assert different.lookup((0, "release", 0)) is None
    _assert_release_equal(resumed, _contig(inputs, params))


@pytest.mark.method_unit("fp24")
def test_published_diagnostics_count_history_entries_and_eligible_spans(rng):
    inputs, _ = fb.component(rng, bins=5, sites_per_bin=6)
    eligible = inputs.painting.eligible.copy()
    eligible[0] = False
    inputs = replace(inputs, painting=replace(inputs.painting, eligible=eligible))
    phased = _contig(inputs, PhaseParameters())
    info = phased.diagnostics
    assert info.history_steps == (len(info.objective[0]) - 1,)
    assert info.history_steps[0] > 0
    assert info.called_alleles == int(np.count_nonzero(phased.calls >= 0))
    assert info.phased_heterozygotes + info.unphased_heterozygotes == int(
        np.count_nonzero((phased.calls >= 0).all(axis=2) & (phased.calls[..., 0] != phased.calls[..., 1]))
    )
    assert_array_equal(phased.coverage_offsets, np.r_[0, np.cumsum(eligible)])
    assert_array_equal(phased.coverage, np.tile([0, len(phased.positions)], (eligible.sum(), 1)))
    assert phased.edges_identity == inputs.pedigree.identity
