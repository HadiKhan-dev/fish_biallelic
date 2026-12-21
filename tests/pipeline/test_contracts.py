"""Check the axes, bounds and decisions joining the published records."""

import numpy as np
import pytest
from support.designs import DESIGNS


@pytest.mark.output_product("d8")
@pytest.mark.parametrize("design", ["core", "lowdepth", "longread", "structure"])
def test_simulation_manifest_truth_and_site_alignment(results, design):
    reader = results(design)
    manifest = reader.simulation_manifest()
    assert manifest.state == "complete"
    assert manifest.seed == manifest.requested_seed == DESIGNS[design].seed
    assert manifest.contigs == reader.contigs
    assert manifest.sample_ids == reader.input_sample_ids
    for contig in reader.contigs:
        truth = reader.simulation_truth(contig)
        sites = reader.sites(contig)
        assert truth.sample_ids == manifest.sample_ids
        assert truth.alleles.shape == (len(manifest.sample_ids), len(truth.positions), 2)
        assert np.isin(truth.alleles, (0, 1)).all()
        assert sites.synthetic
        np.testing.assert_array_equal(sites.positions, truth.positions)


@pytest.mark.parametrize("contig", ["chr1", "chr2", "chr3", "chr4", "chr5", "chr6"])
def test_founder_painting_phase_and_recombination_agree_on_axes(results, contig):
    reader = results("core")
    sites = reader.sites(contig)
    assert len(sites.positions) == DESIGNS["core"].sites
    assert np.all(np.diff(sites.positions) > 0)
    np.testing.assert_array_equal(sites.kept, sites.removed_bits == 0)
    kept_positions = sites.positions[sites.kept]
    evidence = reader.evidence_summary(contig)
    assert evidence is not None

    founders = reader.founders(contig)
    painting = reader.painting(contig)
    release = reader.release(contig)
    assert founders and release.segments
    assert len(founders) == len(painting.components)
    for panel, painted in zip(founders, painting.components, strict=True):
        assert panel.released.shape == panel.inference.shape
        assert panel.released.shape[1] == len(panel.positions)
        assert np.isin(panel.positions, kept_positions).all()
        assert np.isin(panel.released, (-1, 0, 1)).all()
        assert painted.labels.shape == painted.status.shape == painted.member_ids.shape
        assert painted.labels.shape[:2] == (len(painting.sample_ids), 2)
        assert np.all((painted.member_ids >= 0) & (painted.member_ids < len(painted.member_sets)))
        if painted.label_error is not None:
            valid = painted.label_error[np.isfinite(painted.label_error)]
            # Allow float32 rounding at the probability endpoints.
            assert np.all((valid >= -1e-7) & (valid <= 1 + 1e-7))

    for segment in release.segments:
        source = founders[segment.source_component]
        assert np.isin(segment.positions, source.positions).all()
        assert segment.calls.shape == (len(segment.source_founder_rows), len(segment.positions))
        assert np.isin(segment.calls, (-1, 0, 1)).all()
        assert segment.called_alleles == np.count_nonzero(segment.calls >= 0)
        assert segment.called_alleles + segment.missing_alleles == segment.calls.size

    family_phase = reader.phase(contig)
    recombination = reader.recombination(contig)
    assert painting.sample_ids == family_phase.sample_ids == recombination.sample_ids
    assert painting.sample_ids == tuple(sorted(reader.input_sample_ids))
    assert np.isin(family_phase.positions, kept_positions).all()
    assert family_phase.calls.shape == (len(family_phase.sample_ids), len(family_phase.positions), 2)
    assert np.isin(family_phase.calls, (-1, 0, 1)).all()

    edges = reader.pedigree().edges
    for names in (("parent", "parents"), ("child", "children"), ("slot", "slots")):
        np.testing.assert_array_equal(getattr(recombination, "edge_" + names[0]), getattr(edges, names[1]))
    assert recombination.crossover_offsets[-1] == len(recombination.reported_intervals)
    intervals = recombination.reported_intervals
    assert len(intervals) > 0
    assert np.all((intervals[:, 0] >= 1) & (intervals[:, 0] < intervals[:, 1]))
    assert np.all(intervals[:, 1] <= DESIGNS["core"].length_bp)
    assert np.all(np.diff(recombination.map.edges_bp) > 0)
    assert recombination.exposure.shape == recombination.expected_crossovers.shape
    assert np.all(recombination.exposure >= 0)


def test_genome_wide_records_share_the_observed_axes(results):
    reader = results("core")
    relatedness, pedigree = reader.relatedness(), reader.pedigree()
    assert relatedness.sample_ids == pedigree.sample_ids == tuple(sorted(reader.input_sample_ids))
    assert relatedness.contigs == pedigree.contigs == reader.contigs
    assert relatedness.family.shape == (len(relatedness.sample_ids),)
    assert relatedness.parents.shape[1] == 2
    assert relatedness.member_support.shape == relatedness.family.shape

    edges = pedigree.edges
    assert edges.sample_ids == pedigree.sample_ids
    assert len(edges.parents) > 0
    assert np.all(edges.parents != edges.children)
    minimum = np.bincount(edges.children, minlength=len(pedigree.sample_ids))
    for group in pedigree.second_parent_sets:
        # The anonymous second slot certifies one more sampled parent without adding a link.
        assert minimum[group.sample] == 1
        minimum[group.sample] += 1
    np.testing.assert_array_equal(edges.observed_parent_minimum, minimum)
    assert np.all(edges.observed_parent_minimum <= edges.observed_parent_maximum)
    assert np.all(edges.observed_parent_maximum <= 2)


@pytest.mark.output_product("d6")
def test_second_parent_sets_confirm_two_but_name_only_the_anchor(results, run_path):
    """Check every group in both ambiguity controls. The calibrated model may abstain in one."""
    counts = [_check_second_sets(results(design), run_path(design)) for design in ("structure", "lowdepth")]
    assert sum(counts) > 0, "the validation designs should exercise a calibrated second-parent set"


def _check_second_sets(reader, path):
    import csv

    pedigree = reader.pedigree()
    ids = pedigree.sample_ids
    groups = pedigree.second_parent_sets
    truth = reader.simulation_manifest().observed
    observed = set(ids)
    parents = {
        name: {a, b} & observed
        for name, a, b in zip(truth.samples, truth.parent1, truth.parent2, strict=True)
    }
    edges = pedigree.edges
    expected_rows = []
    for group in groups:
        i = group.sample
        sample, anchor = ids[i], ids[group.anchor]
        alternatives = {ids[j] for j in group.candidates}
        assert len(alternatives) == len(group.candidates) >= 2
        assert alternatives.isdisjoint({sample, anchor})
        assert len(parents[sample]) == 2 and anchor in parents[sample]
        assert parents[sample] - {anchor} <= alternatives
        assert (edges.observed_parent_minimum[i], edges.observed_parent_maximum[i]) == (2, 2)
        assert pedigree.calls.state[i] == pedigree.complete.state[i] == -1
        assert pedigree.views.parent_state_calls[i].selected_parent_state == 2
        candidate = pedigree.views.candidate_sets[i]
        assert not candidate.exact_configuration_resolved
        assert candidate.parent2_candidates == group.candidates
        assert candidate.configuration_candidates == tuple((group.anchor, j) for j in group.candidates)
        named = [ids[p] for p in edges.parents[edges.children == i]]
        assert named == [anchor] and alternatives.isdisjoint(named)
        expected_rows.extend((sample, anchor, other) for other in alternatives)

    with (path / "run" / "pedigree" / "second_parent_sets.csv").open(newline="") as handle:
        actual_rows = [(r["sample"], r["anchor"], r["candidate"]) for r in csv.DictReader(handle)]
    assert sorted(actual_rows) == sorted(expected_rows)
    return len(groups)
