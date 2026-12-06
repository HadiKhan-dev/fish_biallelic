"""RC01: the component workspace: objective site mask, informative samples, coded leaves, map hazards, normalisers."""

import dataclasses
import math

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("rc01")


def test_objective_sites_are_kept_sites_with_a_called_row_and_partial_sites_are_marked():
    syn = B.make_component(11, founders=3, blocks=4, sites=6, samples=5, uncalled=0.35, not_kept=0.3)
    # Make one kept site entirely uncalled: it must leave the objective mask.
    panel = syn.panels[1]
    inference = np.array(panel.inference)
    column = int(np.flatnonzero(panel.kept)[0])
    inference[:, column] = -1
    syn.panels = syn.panels[:1] + (dataclasses.replace(panel, inference=inference),) + syn.panels[2:]
    ws = B.workspace(syn)
    kept, partial = B.objective_sites(syn.panels)
    np.testing.assert_array_equal(ws.kept, kept)
    np.testing.assert_array_equal(ws.partial, partial)
    assert not ws.kept[syn.panels[1].site_start + column]
    assert ws.partial.any() and (ws.kept & ~ws.partial).any()  # both kinds present: the check is not vacuous


def test_count_samples_are_the_informative_rows():
    syn = B.make_component(12, founders=3, blocks=3, sites=4, samples=6)
    ws = B.workspace(syn)
    assert ws.count_samples is None and ws.count_sample_count == 6  # every sample informative
    syn.evidence[[1, 4]] = 1.0  # no evidence anywhere for samples 1 and 4
    ws = B.workspace(syn)
    np.testing.assert_array_equal(ws.count_samples, [0, 2, 3, 5])
    assert ws.count_sample_count == 4
    # F still sums every evidence row: the uninformative rows contribute exact zeros (normaliser included).
    scores = B.engine(ws).per_sample(np.asarray(syn.component.rows, np.int64), B.team())
    assert scores[1] == 0.0 and scores[4] == 0.0  # exact by construction: no site step runs


def test_sample_with_evidence_only_at_unkept_sites_is_uninformative():
    syn = B.make_component(13, founders=3, blocks=3, sites=4, samples=4, not_kept=0.5)
    kept, _ = B.objective_sites(syn.panels)
    syn.evidence[0, kept] = 1.0  # evidence left only where the objective does not read it
    ws = B.workspace(syn)
    assert 0 not in set(ws.count_samples.tolist())


def test_uncalled_leaves_are_coded_by_row_identity():
    """An uncalled cell of local row i is coded -2 - i (one latent allele per row), a called one by its allele."""
    syn = B.make_component(14, founders=3, blocks=3, sites=5, samples=3, uncalled=0.4)
    ws = B.workspace(syn)
    for b, panel in enumerate(syn.panels):
        inference = np.asarray(panel.inference, np.int64)
        expected = np.where(inference >= 0, inference, -2 - np.arange(len(inference))[:, None])
        np.testing.assert_array_equal(np.asarray(ws.leaves[b]), expected)


@pytest.mark.parametrize("founders", [2, 3, 7, 30])
def test_normalisers_follow_the_uniform_start_and_stay_terms(founders):
    syn = B.make_component(15, founders=3, blocks=3, sites=4, samples=5, missing=0.3)
    ws = B.workspace(syn)
    expected = B.reference_normalisers(syn.panels, syn.evidence, syn.genetic_map, founders)
    # A sum of ~12 log1p terms: 1e-10 nats is far above rounding and far below any scale of interest.
    np.testing.assert_allclose(ws.normalisers(founders), expected, rtol=0, atol=1e-10)


def test_map_hazards_are_reset_rate_times_morgans_with_the_floor():
    from haplotype_reconstruction.science.assembly.refinement.component_workspace import map_hazards

    positions = np.array([1_000, 3_000, 4_000, 503_000, 504_000], np.int64)
    # A map with a flat stretch (equal cM between 2.5 kb and 400 kb): edges inside it have zero length.
    gmap = ChromosomeGeneticMap(
        "x", positions_bp=np.array([0.0, 2_500.0, 400_000.0, 1e6]), map_cm=np.array([0.0, 0.1, 0.1, 1.0])
    )
    for rate, floor in ((1.0, 1e-15), (2.5, 1e-15), (1.0, 1e-3)):
        actual = map_hazards(positions, gmap, rate, floor)
        expected = B.reference_hazards(positions, gmap, rate, floor)
        assert actual[0] == 0.0  # edge 0 has no preceding site (exact)
        # One product and a max: 1e-15 relative is a few ulps.
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=0)
        assert actual[2] == pytest.approx(-math.log1p(-floor), rel=1e-9, abs=0)  # inside the flat stretch: the floor


def test_a_map_is_required():
    from haplotype_reconstruction.science.assembly.refinement.component_workspace import ComponentWorkspace

    syn = B.make_component(16, founders=2, blocks=2, sites=3, samples=3)
    with pytest.raises(ValueError, match="genetic map"):
        ComponentWorkspace(syn.panels, syn.evidence, min_sites_per_bin=1, max_bins=10, genetic_map=None)


def test_robust_emission_error_is_fixed():
    from haplotype_reconstruction.science.assembly.refinement.component_workspace import ComponentWorkspace

    syn = B.make_component(17, founders=2, blocks=2, sites=3, samples=3)
    with pytest.raises(ValueError, match="0.01"):
        ComponentWorkspace(
            syn.panels, syn.evidence, min_sites_per_bin=1, max_bins=10, genetic_map=syn.genetic_map, genotype_error=0.02
        )


def test_surrogate_penalty_is_the_path_strength_of_the_view_times_the_copying_cost_at_the_bin_gap():
    """The binned surrogate's switch penalty: assembly's path strength x c(rho, largest row count) across the median
    map distance between the centres of adjacent bins of the component's sites, at the workspace's reset rate. The
    strength is the copying cost alone where the evidence carries the read-sharing correction and the shared path
    divisor where it does not (the default of a workspace: science.assembly.parameters.path_strength)."""
    from haplotype_reconstruction.science.assembly.parameters import ASSEMBLY_PATH_DIVISOR
    from haplotype_reconstruction.science.shared.parameters import COPYING_RATE, PATH_DIVISOR

    syn = B.make_component(5, founders=4, blocks=3, sites=8, samples=4)
    for min_sites_per_bin in (1, 4):
        ws = B.workspace(syn, min_sites_per_bin=min_sites_per_bin)
        centres = []  # bins start anew in every block; a bin's centre is its middle site
        for panel in syn.panels:
            positions = np.asarray(panel.positions)
            for start in range(0, len(positions), ws.bin_size):
                centres.append(positions[(start + min(start + ws.bin_size, len(positions)) - 1) // 2])
        morgans = float(np.median([syn.genetic_map.interval_morgans(a, b) for a, b in zip(centres[:-1], centres[1:])]))
        rho = -math.expm1(-COPYING_RATE * morgans)
        rows = max(panel.rows for panel in syn.panels)
        cost = math.log1p(-rho * (1.0 - 1.0 / rows)) - math.log(rho / rows)
        # 1e-9 relative: closed-form logs of float64 values, far above rounding.
        np.testing.assert_allclose(ws.penalty, PATH_DIVISOR * cost, rtol=1e-9, atol=1e-10)
        corrected = B.workspace(syn, min_sites_per_bin=min_sites_per_bin, corrected=True)
        assert corrected.bin_size == ws.bin_size
        np.testing.assert_allclose(corrected.penalty, ASSEMBLY_PATH_DIVISOR * cost, rtol=1e-9, atol=1e-10)
