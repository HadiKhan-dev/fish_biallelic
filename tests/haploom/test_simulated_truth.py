"""Round-trip and project private evidence from real simulated chromosomes."""

import numpy as np
import pysam
import pytest

from haploom.experiment import Experiment
from haploom.simulation import Observations
from haploom.simulator import VerifiedSimulation, simulate_to_directory
from haploom.truth import founder_alleles, founder_copies, painting, project_truth, read_truth, write_truth
from haploom.validation import score_observations


def _save(path, plan):
    obs, truth = plan.draw("a")
    write_truth(path, plan, truth)
    with np.load(path, allow_pickle=False) as archive:
        assert all(archive[key].dtype.kind in "iuUbf" for key in archive.files)
    full = read_truth(path)
    assert str(full["contig"]) == obs.contig
    np.testing.assert_array_equal(full["samples"], obs.samples)
    np.testing.assert_array_equal(full["positions_bp"], obs.positions_bp)
    np.testing.assert_array_equal(full["alleles"], truth.alleles)
    return full, truth


def _pack_row(data, key, field, row):
    a, b = data[key + "_offsets"][row:row + 2]
    return data[key + "_" + field][a:b]


def _lookup(paths, first, bp):
    # Independent dense lookup by counting starts on the left of a marker,
    # including starts at the bp itself.
    out = np.empty((len(bp), 2), int)
    for copy in (0, 1):
        starts, ids = paths[first + copy]
        count = (starts[:, None] <= bp).sum(axis=0)
        out[:, copy] = ids[count - 1]
    return out


def _reconstruct(data, truth):
    bp, columns = data["positions_bp"], data["marker_indices"]
    matrix = founder_alleles(data)
    expected_copies = np.zeros(matrix.shape, np.int32)
    for i in range(int(data["founder_count"])):
        labels = _lookup(truth.panel.founders, 2 * i, bp)
        expected = truth.panel.alleles[labels, columns[:, None]]
        np.testing.assert_array_equal(matrix[2 * i:2 * i + 2].T, expected)
    # Use the original paths, then compare both stored coordinate systems.
    for row, person in enumerate(data["observed_rows"]):
        for source in (False, True):
            paths = truth.lineage.sources if source else truth.lineage.founders
            reference = _lookup(paths, 2 * person, bp)
            if not source:
                # Independent dense count from the simulator's transmitted
                # labels and actual primary presence, including both slots.
                hit = np.arange(len(matrix))[:, None, None] == reference
                if truth.present is not None:
                    hit &= truth.present[data["sample_indices"][row], columns]
                expected_copies += hit.sum(axis=2, dtype=np.int32)
            starts, ends, ids = painting(data, row, source=source)
            assert (starts < ends).all() and (ids[1:] != ids[:-1]).any(axis=1).all()
            np.testing.assert_array_equal(ends[:-1], starts[1:])
            recovered = np.repeat(ids, ends - starts, axis=0)
            np.testing.assert_array_equal(recovered, reference)
            bases = data["source_haplotypes"] if source else matrix
            emitted = bases[recovered, np.arange(len(bp))[:, None]]
            for slot in (0, 1):
                h = 2 * person + slot
                flips = _pack_row(data, "flip", "markers", h)
                np.testing.assert_array_equal(flips, np.flatnonzero(np.isin(columns, truth.lineage.flips[h])))
                emitted[flips, slot] ^= 1
            np.testing.assert_array_equal(emitted, data["alleles"][row])
    copies = founder_copies(data)
    assert copies.dtype == np.int32
    np.testing.assert_array_equal(copies, expected_copies)


def test_copy_counts_use_marker_boundaries_primary_homologues_and_stock_deletions():
    # Founder 0 is observed, founder 1 and the first offspring are not.
    # The first track of child 3 changes three times between 10 and 20,
    # once exactly at 40 and again past the last retained marker.
    data = dict(positions_bp=np.arange(10, 61, 10), observed_rows=np.array([3, 0]),
                founder_count=2, founder_offsets=np.array([0, 1, 2, 3, 4, 5, 6, 12, 15]),
                founder_start_bp=np.array([1.]*6 + [1., 11.5, 19.75, 20., 40., 61., 1., 20., 40.]),
                founder_copy=np.array([0, 1, 2, 3, 2, 3, 0, 1, 0, 2, 0, 2, 0, 2, 1], np.int32))
    expected = np.array([[3, 1, 1, 2, 2, 2], [1, 1, 1, 2, 2, 2],
                         [0, 2, 2, 0, 0, 0], [0, 0, 0, 0, 0, 0]], np.int32)
    np.testing.assert_array_equal(founder_copies(data), expected)
    # Include a duplication, one deletion with no retained marker, adjacent
    # intervals, and a final deletion reaching beyond the last retained bp.
    carriers = np.zeros((4, 5), bool)
    carriers[[0, 1, 2, 0, 1], np.arange(5)] = True
    data.update(variant_kind=np.array(["duplication"] + ["deletion"]*4),
                variant_start_bp=np.array([1, 12, 20, 40, 50]),
                variant_end_bp=np.array([11, 15, 40, 50, 70]), founder_carries=carriers)
    expected[2, 1:3] = expected[0, 3] = expected[1, 4:] = 0
    np.testing.assert_array_equal(founder_copies(data), expected)
    np.testing.assert_array_equal(founder_copies(data | dict(observed_rows=np.empty(0, int))),
                                  np.zeros_like(expected))
    assert founder_copies(data | dict(positions_bp=np.empty(0, int))).shape == (4, 0)


def test_selective_truth_reads_check_version_and_skip_missing_fields(tmp_path):
    path = tmp_path/"tiny.npz"
    np.savez(path, truth_version=1, samples=["A", "B"], founder_count=2, positions_bp=[10, 20])
    assert list(read_truth(path, fields="samples")) == ["samples"]
    assert not read_truth(path, fields=[])
    data = read_truth(path, fields=("founder_count", "variant_kind", "truth_version", "founder_count"))
    assert set(data) == {"founder_count", "truth_version"}
    assert int(data["founder_count"]) == 2
    for i, fields in enumerate(({}, dict(truth_version=2))):
        bad = tmp_path/f"old{i}.npz"
        np.savez(bad, **fields)
        with pytest.raises(ValueError, match="version"):
            read_truth(bad, fields=())


def _generated():
    return dict(
        seed=102, genome=dict(contigs=["a"], length_bp=25_000), generating_rate_cm_per_mb=10_000,
        source=dict(kind="coalescent", populations=dict(base=dict(size=9),
                    lake=dict(size=12, parent="base", split_generations=5))),
        stocks=dict(left=dict(population="lake", founders=6, size=7, generations=2)),
        founders=dict(left=3), sites=dict(count=256, spurious_fraction=0.125, variant_against="reference"),
        cohorts=[4, 7], observe_cohorts=[2], mutation_rate=0.21,
    )


def test_founder_and_source_reconstruction_after_filtering_and_composed_projection(tmp_path):
    plan = Experiment(_generated())
    path = tmp_path / "truth.npz"
    full, truth = _save(path, plan)
    with pytest.raises(FileExistsError):
        write_truth(path, plan, truth)
    assert full["total_sources"] == 12 and full["founder_count"] == 3
    assert full["source_population"].tolist() == ["lake"] * 12
    assert full["spurious"].sum() == 32 and not full["alleles"][:, full["spurious"]].any()
    np.testing.assert_array_equal(full["reference_derived"], truth.panel.reference_derived)
    assert not {"present", "copies", "collapsed", "missed", "injected", "replaced"} & full.keys()
    assert len(full["flip_markers"]) and len(full["crossover_bp"])
    assert np.any(np.abs(full["crossover_bp"] - np.rint(full["crossover_bp"])) > 0.01)
    # All 11 generated children have transmissions, only 7 have public rows.
    assert len(full["crossover_offsets"]) == 23
    np.testing.assert_array_equal(full["gamete_index"], np.arange(8, 22))
    _reconstruct(full, truth)
    rows, cols = [5, 2, 1], np.arange(2, 256, 7)
    part = project_truth(full, full["samples"][rows], full["positions_bp"][cols])
    np.testing.assert_array_equal(part["sample_indices"], rows)
    np.testing.assert_array_equal(part["marker_indices"], cols)
    np.testing.assert_array_equal(part["observed_rows"], plan.observed_rows[rows])
    _reconstruct(part, truth)
    samples, bp = part["samples"][[1, 0]], part["positions_bp"][1::3]
    via_part = project_truth(part, samples, bp)
    direct = project_truth(full, samples, bp)
    assert direct.keys() == via_part.keys()
    # Every projected continuous field is merely selected from stored data.
    for field in direct:
        np.testing.assert_array_equal(direct[field], via_part[field])
    np.testing.assert_array_equal(full["alleles"], truth.alleles)


def test_hidden_parents_reordered_observed_founder_and_damaged_evidence(tmp_path):
    pedigree = tmp_path / "pedigree.tsv"
    pedigree.write_text("sample\tparent1\tparent2\tobserved\tsex\tgeneration\n"
                        "A\t\t\t1\nB\t\t\t0\nU\tA\tB\t0\nC\tB\tU\t1\nD\tC\tA\t1\n")
    bp = 1 + 10 * np.arange(256)
    copies = np.arange(4)[:, None]
    np.savez(tmp_path / "a.npz", positions=bp, alleles=(copies + np.arange(len(bp))) % 2)
    variants = [
        dict(contig="a", kind="deletion", start=101, end=281, carriers=[1]),
        dict(contig="a", kind="duplication", start=501, end=711, target=1001, carriers=[0, 1, 2, 3]),
    ]
    variants.extend(dict(contig="a", kind="unlinked", start=x, end=x + 40) for x in range(1400, 2200, 100))
    settings = dict(
        seed=73, source=dict(kind="file", file=tmp_path), pedigree=pedigree,
        generating_rate_cm_per_mb=0, mutation_rate=0.2,
        structure=dict(enabled=True, variants=variants, paralog_divergence=1, collapsed_fraction=0.6,
                       collapsed_mean_bp=30, collapsed_psv_share=0.9, collapsed_carrier_frequency=0.8),
        reads=dict(read_length_bp=100, duplicate_rate=0.15, library_error_sigma=0.2,
                   contamination_samples=["C"], contamination_shares=[0.7], contamination_donors=["B"],
                   injected_outlier_rate=0.35, allele_misread=0.2),
        artefacts=dict(enabled=True, hard_sites=0.4, balance_dispersion=0, systematic_sites=0.5),
    )
    plan = Experiment(settings, contigs=("a",))
    full, truth = _save(tmp_path / "marked.npz", plan)
    # The local evaluator can omit every dense sample-by-marker field.
    small = read_truth(tmp_path/"marked.npz", fields=(
        "positions_bp", "observed_rows", "founder_count", "founder_offsets", "founder_start_bp",
        "founder_copy", "source_offsets", "source_start_bp", "source_copy", "source_haplotypes",
        "variant_kind", "variant_start_bp", "variant_end_bp", "founder_carries"))
    assert not {"present", "alleles", "copies"} & small.keys()
    np.testing.assert_array_equal(founder_copies(small), founder_copies(full))
    np.testing.assert_array_equal(founder_alleles(small), founder_alleles(full))
    _reconstruct(full, truth)
    assert len(full["switch_bp"]) and not full["crossover_offsets"].any()
    assert full["psv"].any() and full["missed"].any() and full["replaced"].any()
    assert (full["copies"] >= 0).any() and not full["present"].all()
    np.testing.assert_array_equal(full["initial_copy"], truth.lineage.starts)
    # Switches and crossovers are stored copies, including hidden U's empty and nonempty lists.
    for g, switches in enumerate(truth.lineage.switches):
        np.testing.assert_array_equal(_pack_row(full, "switch", "bp", g), switches)
    rows, cols = [2, 0, 1], np.arange(3, len(bp), 5)
    part = project_truth(full, full["samples"][rows], bp[cols])
    np.testing.assert_array_equal(part["observed_rows"], [4, 0, 3])
    np.testing.assert_array_equal(part["gamete_child"], [0, 0, 2, 2])
    np.testing.assert_array_equal(part["gamete_slot"], [0, 1, 0, 1])
    np.testing.assert_array_equal(part["gamete_index"], [4, 5, 2, 3])
    np.testing.assert_array_equal(part["gamete_parent"], [3, 0, 1, 2])
    np.testing.assert_array_equal(part["gamete_cohort"], [3, 3, 2, 2])
    assert part["contamination_donor"].tolist() == ["", "", "B"]
    np.testing.assert_allclose(part["contamination_share"], [0, 0, 0.7], atol=1e-10, rtol=1e-9)
    for key in ("alleles", "copies", "present"):
        np.testing.assert_array_equal(part[key], getattr(truth, key)[rows][:, cols])
    for key in ("injected", "missed", "replaced"):
        np.testing.assert_array_equal(part[key], getattr(truth.reads, key)[rows][:, cols])
    np.testing.assert_array_equal(part["sample_carries"], full["sample_carries"][rows])
    np.testing.assert_array_equal(part["founder_carries"], full["founder_carries"])
    np.testing.assert_array_equal(part["collapsed"], truth.collapsed[rows])
    np.testing.assert_array_equal(part["psv"], truth.panel.psv[cols])
    np.testing.assert_array_equal(part["systematic"], truth.reads.systematic[cols])
    duplication = np.flatnonzero(part["variant_kind"] == "duplication")[0]
    np.testing.assert_array_equal(_pack_row(part, "paralog", "markers", duplication),
                                  np.flatnonzero((bp[cols] >= 501) & (bp[cols] < 711)))
    _reconstruct(part, truth)


def test_projection_rejects_missing_or_repeated_identifiers_and_allows_empty_axes(tmp_path):
    full, _ = _save(tmp_path / "source.npz", Experiment(_generated()))
    names, bp = full["samples"], full["positions_bp"]
    for samples, sites in [(["absent"], bp), (names[[1, 1]], bp), (names, [30_000]), (names, bp[::-1])]:
        with pytest.raises(ValueError):
            project_truth(full, samples, sites)
    empty = project_truth(full, [], [])
    assert empty["alleles"].shape == (0, 0, 2) and empty["gamete_index"].size == 0
    assert founder_alleles(empty).shape == (6, 0)
    assert founder_copies(empty).shape == (6, 0)
    assert len(empty["crossover_bp"]) == len(full["crossover_bp"])


def test_all_supplied_positions_dropped_after_stock_fixation_on_flat_map(tmp_path):
    positions = [1, 41, *range(500, 562)]
    options = _generated() | dict(
        stocks=dict(left=dict(population="lake", founders=2, size=2, generations=150)),
        founders=dict(left=2), generating_rate_cm_per_mb=0, mutation_rate=0,
        sites=dict(positions=positions, variant_against="cohort"),
    )
    full, truth = _save(tmp_path / "dropped.npz", Experiment(options))
    # Verify the realized source fixation independently of the site filter.
    (fixed,) = {int(copy) for _, labels in truth.panel.founders for copy in labels}
    np.testing.assert_array_equal(full["dropped_positions_bp"], positions)
    assert full["alleles"].shape == (7, 0, 2)
    assert painting(full, 0)[2].shape == (0, 2)

    settings = dict(input=dict(kind="simulation", contigs=["a"]), simulation=options)
    package = simulate_to_directory(settings, tmp_path / "empty", cpus=1)
    with pysam.VariantFile(package / "observations.bcf") as reader:
        samples = tuple(reader.header.samples)
        assert samples == tuple(full["samples"]) and tuple(reader.header.contigs) == ("a",)
        assert not list(reader)
    # A header-only BCF has samples but no records from which to infer the empty axes.
    n = len(samples)
    obs = Observations("a", samples, np.empty(0, np.int64), np.empty((n, 0, 2), np.int32))
    with VerifiedSimulation(package) as reopened:
        np.testing.assert_array_equal(reopened.truth("a")["dropped_positions_bp"], positions)
        report = score_observations(obs, reopened, calls=np.empty((n, 0, 2), np.int8),
                                    genotype_weights=np.empty((n, 0, 3)), phased=np.empty((n, 0), bool),
                                    breaks=np.empty((n, 0), bool))
    assert (report.samples, report.markers, report.total_cells, report.score) == (7, 0, 0, None)

    # With only one surviving source, a separating mutation must distinguish
    # that copy from the reference, whichever of the two is derived.
    reference = options | dict(sites=dict(positions=positions, variant_against="reference"))
    kept, _ = _save(tmp_path / "reference.npz", Experiment(reference))
    np.testing.assert_array_equal(kept["positions_bp"], positions)
    assert not kept["dropped_positions_bp"].size
    assert set(kept["reference_derived"]) == {False, True}
    assert kept["alleles"].shape == (7, 64, 2)
    assert np.all(kept["source_copy"] == fixed)
    assert np.all(kept["source_haplotypes"][fixed] == 1)
    assert np.all(kept["alleles"] == 1)


def test_f1_mutations_per_marker_are_independent_across_parental_slots(tmp_path):
    siblings, sites, p = 512, 512, 0.125
    for contig, spacing in (("near", 1), ("far", 1000)):
        np.savez(tmp_path / f"{contig}.npz", positions=1 + spacing * np.arange(sites),
                 alleles=np.zeros((4, sites), np.int8))
    options = dict(seed=732, source=dict(kind="file", file=tmp_path), cohorts=[siblings],
                   mutation_rate=p, generating_rate_cm_per_mb=0, depth=0)
    plan = Experiment(options, contigs=("near", "far"))

    # All F1 ALT alleles are new mutations. Each gamete count is Binomial(sites, p).
    # Six standard errors per check. The unbiased sample variance uses the
    # binomial fourth cumulant v * (1 - 6 p (1 - p)).
    mean, v = sites * p, sites * p * (1 - p)
    variance_se = np.sqrt(2 * v**2 / (siblings - 1) + v * (1 - 6 * p * (1 - p)) / siblings)
    for contig in plan.contigs:
        _, truth = plan.draw(contig)
        hits = truth.alleles
        assert hits.shape == (siblings, sites, 2)
        counts = hits.sum(axis=1)
        assert np.all(abs(counts.mean(axis=0) - mean) < 6 * np.sqrt(v / siblings))
        assert np.all(abs(counts.var(axis=0, ddof=1) - v) < 6 * variance_se)
        # Shared counts and shared marker choices are distinct failure modes.
        covariance = np.mean((counts[:, 0] - mean) * (counts[:, 1] - mean))
        assert abs(covariance) < 6 * v / np.sqrt(siblings)
        both = np.count_nonzero(hits[:, :, 0] & hits[:, :, 1])
        expected = siblings * sites * p**2
        assert abs(both - expected) < 6 * np.sqrt(expected * (1 - p**2))
