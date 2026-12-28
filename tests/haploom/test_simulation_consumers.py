"""Bind public QC and family markers to a simulation only after both fits."""

import csv
from pathlib import Path

import numpy as np
import pytest

from haploom import runs
from haploom.family_stage import families, relatedness
from haploom.quality_stage import assessment
from haploom.resources import NodeBudget
from haploom.simulator import VerifiedSimulation
from haploom.validation import score_observations
from haploom.variants import VariantBlock


@pytest.fixture(scope="module")
def cross(tmp_path_factory):
    root = tmp_path_factory.mktemp("private_family")
    # Four founders, two hidden intermediates, two sibships and a later
    # generation. Descriptive generations deliberately differ from depth.
    (root / "family.tsv").write_text(
        "sample\tparent1\tparent2\tobserved\tsex\tgeneration\n"
        "A\t\t\t1\tF\t9\nB\t\t\t0\nC\t\t\t1\nD\t\t\t0\n"
        "U,hidden\tA\tB\t0\nV\tD\tC\t0\n"
        + "".join(f"H{i}\tU,hidden\tV\t1\tM\t9\n" for i in range(4))
        + "".join(f"J{i}\tC\tU,hidden\t1\n" for i in range(4))
        + "K0\tH0\tC\t1\nK1\tC\tH0\t1\n")
    panels = root / "panels"
    panels.mkdir()
    # Enough markers for the empirical QC fit. Interspersed monomorphic
    # sites make retained, original and family indices distinguishable.
    alleles = np.random.default_rng(72191).integers(2, size=(8, 1024), dtype=np.int8)
    alleles[:, ::7] = 0
    np.savez(panels / "x.npz", positions=1 + 1000*np.arange(1024), alleles=alleles)
    (root / "working.tsv").write_text(
        "chromosome position_bp map_cm\nx 1 0\nx 200001 1\nx 400001 1\nx 900001 3.5\n")
    config = root / "input.toml"
    config.write_text("""
[input]
kind = "simulation"
contigs = ["x"]
[genetic_map]
file = "working.tsv"
rate_cm_per_mb = 2
[quality]
site_filter = "on"
sample_filter = "on"
read_calibration = true
[simulation]
seed = 7341
depth = 8
pedigree = "family.tsv"
generating_rate_cm_per_mb = 0
mutation_rate = 0
source = {kind = "file", file = "panels"}
reads = {injected_outlier_rate = 0.12}
artefacts = {enabled = true}
[simulation.structure]
enabled = true
variants = [{contig = "x", kind = "deletion", start = 100001, end = 400001, carriers = [0]}]
collapsed_fraction = 0.30
collapsed_mean_bp = 3000
collapsed_carrier_frequency = 0.5
collapsed_psv_share = 0.5
""")
    node = NodeBudget.application(2, "2GiB")
    native, blind, public = root / "native", root / "blind", root / "public"
    runs.run(config, output=native, budget=node, stop_after="evidence")
    package = native / "checkpoints" / "input"
    public.mkdir()
    for name in ("observations.bcf", "observations.bcf.csi", "inference.toml", "genetic_map.tsv"):
        (public / name).write_bytes((package / name).read_bytes())
    runs.run(public, output=blind, budget=node, stop_after="evidence")
    fits = []
    for directory in (native, blind):
        result = relatedness(directory, budget=node, outlier=.001)
        with families(directory, outlier=.001, budget=node) as fit:
            fits.append((directory, fit, Path(result["output"])))
    assert not (blind / "checkpoints" / "input" / "truth").exists()
    with VerifiedSimulation(package) as truth:
        yield truth, fits, node


def test_observed_pedigree_keeps_hidden_parents_and_calculated_depth(cross):
    truth, fits, _ = cross
    # Public aliases follow observed rows, including sampled founders.
    manifest = truth.manifest
    samples, observed = manifest["samples"], manifest["observed_rows"]
    assert observed == [0, 2, *range(6, 16)]
    expected = [("A", "0", "", ""), ("C", "0", "", "")]
    expected += [(f"H{i}", "2", "U,hidden", "V") for i in range(4)]
    expected += [(f"J{i}", "2", "C", "U,hidden") for i in range(4)]
    expected += [("K0", "3", "H0", "C"), ("K1", "3", "C", "H0")]
    with (truth.root / "truth" / "pedigree.csv").open(newline="") as stream:
        header, *rows = csv.reader(stream)
    assert header == ["sample", "individual", "cohort", "parent1", "parent2"]
    assert rows == [[s, *r] for s, r in zip(samples, expected, strict=True)]
    assert not set(samples).intersection(manifest["individuals"])
    assert [manifest["individuals"][i] for i in observed] == [r[0] for r in expected]
    assert [manifest["cohort"][i] for i in observed] == [int(r[1]) for r in expected]
    np.testing.assert_array_equal(truth.truth("x")["gamete_parent"], [4, 5]*4 + [2, 4]*4 + [6, 2, 2, 6])

    # Count true sibling pairs by the two private parents, never by cohort.
    parents = np.sort(np.asarray(rows)[:, 3:], axis=1)
    i, j = np.triu_indices(len(samples), 1)
    siblings = (parents[i, 0] != "") & (parents[i] == parents[j]).all(axis=1)
    assert siblings.sum() == 13
    recovered = []
    for _, fit, folder in fits:
        assert list(fit.samples) == samples
        with (folder / "members.tsv").open(newline="") as stream:
            members = list(csv.DictReader(stream, dialect="excel-tab"))
        assert [r["sample"] for r in members] == samples
        np.testing.assert_array_equal([int(r["family"]) for r in members], fit.family_of)
        recovered.append((fit.family_of[i] == fit.family_of[j]) & siblings)
    np.testing.assert_array_equal(*recovered)
    np.testing.assert_array_equal(fits[0][1].family_of, fits[1][1].family_of)


@pytest.mark.parametrize("family_sites", [False, True])
def test_score_retained_predictions_against_bound_truth(cross, family_sites):
    truth, fits, node = cross
    full = truth.truth("x")
    assert not np.any(full["positions_morgans"])  # Zero generating rate by construction.
    reference = None
    for directory, fit, _ in fits:
        panel, = fit.sites
        with assessment(directory, "x", budget=node) as (qc, reader):
            assert qc.sites.applied and 0 < len(panel.indices) < len(qc.kept) < reader.sites
            axis = panel if family_sites else qc
            indices = panel.indices if family_sites else np.arange(len(qc.kept))
            tile = qc.gather(reader, indices)
            bp = qc.positions_bp[tile.original]
            bases = [reader.read(key, sites=tile.original).tobytes().decode("ascii") for key in ("ref", "alt")]
            obs = VariantBlock("x", qc.samples, bp, *bases, tile.ad, None, axis.intervals_morgans, axis.fallback_bp)
            probability = np.exp(qc.predict(tile.ad))
        if reference is None:
            reference = tile, probability
        else:
            first, prediction = reference
            np.testing.assert_array_equal(tile.original, first.original)
            np.testing.assert_array_equal(tile.observed, first.observed)
            # Allow changes of reduction order far below one read of evidence.
            np.testing.assert_allclose(tile.log_likelihoods, first.log_likelihoods, rtol=1e-8, atol=1e-9)
            np.testing.assert_allclose(probability, prediction, rtol=1e-8, atol=1e-9)
        if family_sites:
            np.testing.assert_array_equal(bp, panel.positions_bp)
        working = np.interp(bp, [1, 200001, 400001, 900001], [0., .01, .01, .035])
        tail = np.maximum(0, bp-900001)
        # Sub-bp resolution suffices for sums over retained map gaps.
        np.testing.assert_allclose(obs.intervals_morgans, np.diff(working + 2e-8*tail), rtol=1e-8, atol=1e-10)
        np.testing.assert_array_equal(obs.fallback_bp, np.diff(tail))
        data = truth.truth_for(obs)
        original = (bp-1)//1000
        np.testing.assert_array_equal(data["marker_indices"], original)
        np.testing.assert_array_equal(data["observed_rows"], truth.manifest["observed_rows"])
        for key in ("alleles", "present", "injected", "replaced", "missed"):
            np.testing.assert_array_equal(data[key], full[key][:, original])
        np.testing.assert_array_equal(data["psv"], full["psv"][original])
        np.testing.assert_array_equal(data["collapsed"], full["collapsed"])
        assert data["psv"].any() and not data["present"].all()

        # One unphased diagnostic prediction per cell, including zero depth.
        # These are QC posterior modes. Family slots do not define phase.
        calls = np.array([[0, 0], [0, 1], [1, 1]], np.int8)[probability.argmax(axis=2)]
        valid = full["present"][:, original].all(axis=2)
        n, m = valid.shape
        for target, key in (("biological", "alleles"), ("injected", "injected")):
            result = score_observations(obs, truth, calls=calls, genotype_weights=probability,
                                        phased=np.zeros((n, m), bool), breaks=np.ones((n, m-1), bool), target=target)
            expected = full[key][:, original].sum(axis=2)
            assert result.excluded_non_diploid == (~valid).sum()
            assert result.scored_injected_cells == (valid & data["replaced"]).sum() > 0
            assert result.score.genotypes == valid.sum()
            assert result.score.genotype_errors == (valid & (calls.sum(axis=2) != expected)).sum()
            loss = ((probability[valid] - np.eye(3)[expected[valid]])**2).sum()
            # Allow the scorer's normalization and compensated addition.
            assert result.score.genotype_brier_sum == pytest.approx(loss, rel=1e-8, abs=1e-9)
