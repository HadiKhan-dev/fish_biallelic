"""Public package reuse and two small end-to-end sampling-law witnesses."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from haploom.experiment import Experiment
from haploom.observations import read_inference
from haploom.simulator import VerifiedSimulation, simulate_to_directory


def _options(root, sites=1, *, recipient_het=False, donor_het=True):
    copies = np.array([0, recipient_het, 0, donor_het, 1, 1], np.int8)
    np.savez(root / "x.npz", positions=1 + np.arange(sites),
             alleles=np.repeat(copies[:, None], sites, axis=1))
    pedigree = root / "family.tsv"
    pedigree.write_text("sample\tparent1\tparent2\tsex\tgeneration\tobserved\n"
                        "A\t\t\t\t\t1\nB\t\t\t\t\t0\nC\t\t\t\t\t1\n")
    return dict(source=dict(kind="file", file=root), pedigree=pedigree, seed=91, depth=10)


def test_reuse_unavailable_template_rejects_changed_depth_and_changed_data(tmp_path):
    with TemporaryDirectory(dir=tmp_path) as temporary:
        root = Path(temporary)
        options = _options(root, 8)
        settings = dict(input=dict(kind="simulation", contigs=["x"]), simulation=options)
        frozen = simulate_to_directory(settings, tmp_path / "initial")
        observed = VerifiedSimulation(frozen)
        data = observed.truth("x")
        assert data["alleles"].shape == (2, 8, 2)
        options["depth"] = 9
        with pytest.raises(ValueError, match="different generating design"):
            simulate_to_directory(settings, tmp_path / "copy", reuse=frozen)
        options["depth"] = 10
        np.savez(root / "x.npz", positions=[1], alleles=np.ones((6, 1), np.int8))
        with pytest.raises(ValueError, match="input changed"):
            simulate_to_directory(settings, tmp_path / "copy", reuse=frozen)
    # The original template and pedigree are now unavailable. Reuse the frozen
    # material, changing only the analyst's working map and quality controls.
    settings.update(genetic_map={"rate_cm_per_mb": 4.}, quality={"site_filter": "on"})
    moved = simulate_to_directory(settings, tmp_path / "copy", reuse=frozen)
    assert read_inference(moved)["quality"]["site_filter"] == "on"
    assert read_inference(moved)["genetic_map"]["rate_cm_per_mb"] == 4  # TOML round-trip.
    assert (moved / "observations.bcf").read_bytes() == (frozen / "observations.bcf").read_bytes()
    np.testing.assert_array_equal(VerifiedSimulation(moved).truth("x")["alleles"], data["alleles"])
    with pytest.raises(FileNotFoundError):
        simulate_to_directory(settings, tmp_path / "fresh")
    assert not (tmp_path / ".fresh.simulating").exists()


@pytest.mark.parametrize("share,recipient_het,donor_het", [
    (1., False, True), (.25, False, True), (.75, False, True), (.5, True, True), (.25, True, False),
])
def test_balance_variance_tracks_each_emitter_in_a_mixed_library(tmp_path, share, recipient_het, donor_het):
    options = _options(tmp_path, 20_000, recipient_het=recipient_het, donor_het=donor_het)
    options.update(depth=30, reads=dict(error_rate=0, heterozygote_alt_probability=.7,
                                       contamination_samples=["A"], contamination_donors=["B"],
                                       contamination_shares=[share]),
                   artefacts=dict(enabled=True, hard_sites=0, miss=0, stretch_cover=0,
                                  systematic_sites=0, balance_dispersion=.2))
    plan = Experiment(options, contigs=["x"])
    obs, truth = plan.draw("x")
    assert plan.observed == ("A", "C")  # Donor B is unobserved.
    assert np.all(truth.alleles[0].sum(axis=1) == int(recipient_het))
    assert not obs.ad[1, :, 0].any()  # C has only ALT.
    reads = obs.ad[0]
    alt, total = reads[:, 1], reads.sum(axis=1)
    # Given total D, each read selects donor B with probability w. Against
    # a REF recipient, two reads share a beta balance only with probability
    # w². Two equally weighted independent heterozygotes instead halve rho.
    mean = .7 * (recipient_het * (1 - share) + donor_het * share)
    covariance = .7 * .3 * .2 * (recipient_het * (1 - share)**2 + donor_het * share**2)
    expected = total * mean * (1 - mean) + total * (total - 1) * covariance
    good = total > 0
    residual = (alt - mean * total)[good] / np.sqrt(expected[good])
    # Across 20,000 independent markers, depth SE is .039 and the
    # standardized mean and second moment have SE about .007 and .01.
    assert abs(total.mean() - 30) < .25
    assert abs(residual.mean()) < .05 and abs((residual**2).mean() - 1) < .07


def test_primary_polarity_and_mosaic_at_collapsed_markers():
    options = dict(seed=831, genome=dict(contigs=["x"], length_bp=4000),
                   source=dict(kind="coalescent", populations=dict(base=dict(size=50))),
                   stocks=dict(A=dict(population="base", founders=3, size=3)),
                   founders=dict(A=3), sites=dict(count=1024), cohorts=[4], depth=1,
                   structure=dict(enabled=True, collapsed_fraction=.7, collapsed_mean_bp=100,
                                  collapsed_psv_share=.9, inversion_rate=0, deletion_rate_per_mb=0,
                                  duplication_rate_per_mb=0, misorder_rate_per_mb=0))
    obs, truth = Experiment(options).draw("x")
    psv = truth.panel.psv
    assert psv.any() and truth.panel.spurious[psv].all()
    assert not truth.panel.reference_derived[psv].any()
    assert not truth.alleles[:, psv].any() and obs.ad[:, psv, 1].any()
