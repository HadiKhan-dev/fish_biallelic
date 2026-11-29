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
    np.testing.assert_array_equal(edges.observed_parent_minimum, np.bincount(
        edges.children, minlength=len(pedigree.sample_ids)
    ))
    assert np.all(edges.observed_parent_minimum <= edges.observed_parent_maximum)
    assert np.all(edges.observed_parent_maximum <= 2)
