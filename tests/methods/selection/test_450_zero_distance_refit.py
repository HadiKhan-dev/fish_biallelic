"""ls28: a context refit over a map with zero-distance stretches gives the results of the log-space cavity route.

The cavity weights of a chain with zero-distance edges come from the merged-chain route (assembly, u10). Here a whole
component refit is run both ways (the second with the merge switched off, which sends every sample to the log-space
recurrences as before 4.50) and its released calls and release mask must be the same. Posterior mean background
copies agree up to roundoff.
"""

import numpy as np
import pytest
import selection_ls_builders as B
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.assembly.alleles import cavity
from haplotype_reconstruction.science.selection import context_refit
from haplotype_reconstruction.science.selection.parameters import ContextRefitParameters
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE

pytestmark = pytest.mark.method_unit("ls28")


@pytest.mark.parametrize("duplicated", [False, True], ids=["distinct_rows", "duplicated_rows"])
def test_refit_over_zero_distance_stretches_matches_the_log_space_route(monkeypatch, duplicated):
    rng = np.random.default_rng(45200)
    k, n_blk, blk_sites, n_samples = 5, 6, 12, 24
    total_sites = n_blk * blk_sites
    starts = np.arange(0, total_sites, blk_sites, dtype=np.int64)
    stops = starts + blk_sites
    # Blocks 1-3 and blocks 4-5 sit at one map position each: zero-distance edges 1-2, 2-3 and 4-5.
    block_morgans = np.array([0.0, 0.005, 0.005, 0.005, 0.010, 0.010])
    site_morgans = np.repeat(block_morgans, blk_sites)
    intervals = np.diff(block_morgans)
    h = B.distinct_rows(rng, k, total_sites).astype(np.int8)
    if duplicated:
        h[1, starts[2] : stops[3]] = h[0, starts[2] : stops[3]]  # two founders identical on blocks 2 and 3
    data = B.simulate_block(rng, n=n_samples, length=total_sites, k=k, depth=4.0, founders=h.astype(np.int64))
    gl, obs = data["gl"], data["observed"]
    cohort = np.broadcast_to([0.25, 0.25], (n_samples, total_sites, 2)).copy()

    def refit():
        return context_refit.refit_component(
            h, gl, obs, starts, stops, intervals, COPYING_RATE, ContextRefitParameters(), 0.01,
            cohort=cohort, reverse=False, site_morgans=site_morgans,
        )

    plans = []
    plan = cavity._zero_run_plan
    monkeypatch.setattr(cavity, "_zero_run_plan", lambda *args: plans.append(plan(*args)) or plans[-1])
    result, probabilities, supporters, slots, _report, released = refit()
    assert any(p is not None for p in plans)  # the refit met zero-distance runs and merged them
    monkeypatch.setattr(cavity, "_zero_run_plan", lambda *args: None)
    want, want_probabilities, want_supporters, want_slots, _want_report, want_released = refit()

    assert_array_equal(result, want)  # refitted calls
    assert_array_equal(released, want_released)
    # Posterior expectations differ at roundoff between the two recurrences.
    assert_allclose(slots, want_slots, rtol=1e-9, atol=1e-10)
    # Posteriors and carrier support are sums over samples of cavity weights that agree to about 1e-11 between the
    # routes; 1e-9 is far above that and far below the release thresholds' scale.
    assert_allclose(probabilities, want_probabilities, rtol=1e-9, atol=1e-10)
    assert_allclose(supporters, want_supporters, rtol=1e-9, atol=1e-10)


def test_private_cohort_gather_and_reversal_preserve_refit_proposals():
    """A swapped input has swapped calls, with every unknown and witness unchanged."""
    from dataclasses import replace

    from haplotype_reconstruction.stages.selection.tasks import _run_refit

    rng = np.random.default_rng(45222)
    n, k, blocks, sites = 18, 4, 6, 72
    starts = np.arange(0, sites, sites // blocks, dtype=np.int64)
    h = B.distinct_rows(rng, k, sites).astype(np.int8)
    data = B.simulate_block(rng, n=n, length=sites, k=k, depth=4.0, founders=h.astype(np.int64))
    gl = data["gl"]
    cohort = rng.uniform(0.10, 0.45, size=(n, sites, 2)).astype(np.float32)
    cohort.setflags(write=False)
    task = context_refit.ContextRefitTask(
        index=0, members=tuple(range(blocks)), h=h, columns=np.arange(sites, dtype=np.int64),
        starts=starts, stops=starts + sites // blocks,
        intervals_morgans=np.array([0.004, 0.0, 0.0, 0.004, 0.0]), rate=COPYING_RATE,
        config=ContextRefitParameters(), unknown_mass=0.01, census_key=None, template=h,
        block_ids=tuple(range(blocks)), carriers=np.ones(k),
    )
    assert task.cavity_layout() == (blocks, True)
    assert replace(task, intervals_morgans=np.full(blocks - 1, 0.004)).cavity_layout() == (blocks, False)
    options = dict(outlier_rate=0.003, allele_misread=0.001, reverse=False)
    before = _run_refit(task, gl, data["observed"], cohort, **options)
    after = _run_refit(
        replace(task, search_alleles_reversed=True), gl[:, :, ::-1], data["observed"], cohort[:, :, ::-1], **options
    )
    assert before[2:6] == after[2:6]  # changed, filled, sites, founders
    for normal, swapped in zip(before[1], after[1], strict=True):
        assert_array_equal(swapped.calls, np.where(normal.calls >= 0, 1 - normal.calls, -1))
        assert_array_equal(swapped.witnessed, normal.witnessed)
        assert_allclose(swapped.unknown_slots, normal.unknown_slots, rtol=1e-9, atol=1e-10)
        assert_array_equal(swapped.multiplicity, normal.multiplicity)
        # The reversed coding subtracts from one, well below this tolerance and the release threshold.
        assert_allclose(swapped.posterior_alt, 1.0 - normal.posterior_alt, rtol=1e-9, atol=1e-10)
        assert_allclose(swapped.support, normal.support, rtol=1e-9, atol=1e-10)
