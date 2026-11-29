"""Map scale estimation against synthetic transmissions and release routing."""

from dataclasses import replace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.science.pedigree.map_scale import (
    consistency,
    estimate_record,
    fit,
    gate,
    joint_interval,
    route_of,
    unit_segments,
)
from haplotype_reconstruction.science.pedigree.map_scale_frames import Frames
from haplotype_reconstruction.science.pedigree.map_scale_parameters import MapScaleParameters
from haplotype_reconstruction.science.pedigree.material_parameters import MaterialParameters


def test_family_consistency_rejects_one_clear_outlier_with_the_others_retained():
    parameters = MapScaleParameters(bootstrap_replicates=64)
    grid = parameters.error_run_grid()
    log_distance = np.log(grid)[None, :] - np.log([3, 3, 3, 12])[:, None]
    cells = np.broadcast_to((-120 * log_distance**2)[None, :, :, None], (8, 4, len(grid), 1)).copy()
    kept, dropped, rows, threshold, consistent, near = consistency(cells, grid, parameters)
    assert kept == [0, 1, 2]
    assert [index for index, _ in dropped] == [3]
    assert {row[0] for row in rows} == set(kept)
    assert threshold > 0 and consistent and not near
    # With these identical kept profiles, every crossed bootstrap replicate has the same maximum.
    assert joint_interval(cells[:, kept], grid, parameters) == pytest.approx((3.0, 3.0), rel=0.01)
    assert joint_interval(cells[:2, kept], grid, parameters) is None


def test_material_axis_concatenates_contig_spans_in_configured_order():
    contig = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    # Contig one spans 2.5 M and contig two starts there despite its unrelated coordinate origin.
    coordinates = np.array([0.25, 0.8, 1.5, 2.75, 17.0, 17.4, 18.0, 18.7])
    units, segments, owners, count, span = unit_segments(
        contig, coordinates, np.array([0, 4, 8]), MaterialParameters()
    )
    assert units.tolist() == [0, 0, 1, 2, 2, 2, 3, 3]
    assert segments.tolist() == [0, 0, 1, 2, 3, 3, 4, 4]
    assert owners.tolist() == [0, 1, 2, 2, 3]
    assert count == 4
    assert span == pytest.approx(4.2, abs=1e-10)


@pytest.fixture(scope="module")
def transmission_fit():
    rng = np.random.default_rng(844)
    rate = 6.0
    positions = np.arange(120, dtype=np.float64) * 1_500_000
    switch = (1 - np.exp(-2 * rate * 1e-8 * 1_500_000)) / 2
    frames = Frames()
    for family in range(4):
        for contig in range(2):
            # Two independent parental switches generate the four visible transmission states.
            flips = rng.random((len(positions), 2)) < switch
            state = (np.cumsum(flips, axis=0) % 2) @ np.array([2, 1])
            emission = np.full((len(positions), 5, 1, 1), 0.002)
            emission[np.arange(len(positions)), state, 0, 0] = 0.994
            emission[:, 4, 0, 0] = 0.25
            frames.family.append(family)
            frames.contig.append(contig)
            frames.target.append(family)
            frames.positions.append(positions.copy())
            frames.emissions.append(emission)
            frames.entry.append(np.ones((len(positions), 1)))
    params = MapScaleParameters(
        rate_grid=(2.0, 15.0, 25), bootstrap_replicates=64,
        misfit_weights=(0.0, 0.03), error_run_starts=(0.0, 0.01), error_run_ends=(0.1, 0.4),
    )
    maps = {i: ChromosomeGeneticMap(f"chr{i}", default_rate_cm_per_mb=rate) for i in range(2)}
    fit_result = fit(frames, maps, params, MaterialParameters())
    assert fit_result is not None
    return fit_result, params, rate


def test_known_transmissions_recover_the_simulated_rate(transmission_fit):
    fitted, params, truth = transmission_fit
    # Finite number of recombination events, sampled at a fixed seed. A 30% margin
    # leaves room for bootstrap and grid interpolation while rejecting the grid endpoints.
    assert fitted.estimate == pytest.approx(truth, rel=0.30)
    assert not fitted.at_edge and fitted.consistent
    assert fitted.families == fitted.kept == (0, 1, 2, 3)
    assert fitted.frames == 960 and fitted.targets == 4 and fitted.events > 90
    assert fitted.units >= params.minimum_interval_units
    assert fitted.interval is not None and fitted.interval[0] < fitted.estimate < fitted.interval[1]


@pytest.mark.parametrize(
    "mode,working,expected",
    [("ignore", 3.0, "working_map"), ("veto", 3.0, "both_maps"), ("adopt", 3.0, "estimate"),
     ("adopt", 6.0, "both_maps")],
)
def test_estimate_reports_fallback_and_file_map_results_in_separate_coordinates(transmission_fit, mode, working, expected):
    fitted, parameters, _ = transmission_fit
    strong = replace(fitted, estimate=6.0, events=200.0, interval=(5.5, 6.5))
    file_fit = replace(strong, estimate=0.7, interval=(0.6, 0.8))
    result = estimate_record(strong, file_fit, None, replace(parameters, mode=mode),
                             working_rate=working, map_free=["chr1"], file_contigs=["chr2"])
    assert result.route == expected
    assert result.file_contigs == ("chr2",) and result.map_free_contigs == ("chr1",)
    assert result.estimate_cm_per_mb == pytest.approx(6.0)
    assert result.file_ratio == pytest.approx(0.7)


@pytest.mark.parametrize("change,usable", [
    ({"at_edge": True}, False),
    ({"events": 8.0}, False),
    ({"events": 40.0}, True),
    ({"interval": None}, False),
    ({"interval": (1.0, 12.0)}, False),
    ({"interval": (3.0, 9.0)}, True),
    ({"consistent": False}, False),
    ({"kept": (0,)}, False),
])
def test_adoption_and_veto_are_distinct_decisions(transmission_fit, change, usable):
    fitted, parameters, _ = transmission_fit
    strong = replace(fitted, estimate=6.0, events=200.0, interval=(5.5, 6.5))
    value = replace(strong, **change)
    adopted, _, got_usable, _ = gate(value, parameters)
    assert not adopted and got_usable == usable
    route, _ = route_of("adopt", adopted, got_usable, value.interval, 3.0)
    assert route == ("both_maps" if usable else "working_map")
