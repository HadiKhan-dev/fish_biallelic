"""Family output preserves the fitted axes without requiring observation laws."""

import csv
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from haploom.family_report import write_tables
from haploom.family_sites import FamilySites
from haploom.family_sources import SourceFit
from haploom.relatedness import Relatedness
from haploom.working_rate import FamilyRate, WorkingRate


def _axis(pos, indices, frequency, gaps, outside):
    n = len(pos)
    diagnostics = dict(retained=10, observed=9, common=7 if n else 0, eligible=6 if n else 0, spaced=n, selected=n,
                       sharing_status={"none_detected": 1, "unresolved": 3, "resolved_within": 2},
                       range_bp=39, reach_bp=63, spacing_bp=40,
                       minimum_gap_bp=int(np.diff(pos).min()) if n > 1 else None)
    return FamilySites(np.array(indices, np.int64), np.array(pos, np.int64), np.array(frequency),
                       np.array(gaps), np.array(outside, np.int64), diagnostics)


def _fixture():
    # Numeric literals below are recorded fields. Exact report checks
    # concern their serialization, never floating-point fit arithmetic.
    contigs = ("z", "no_markers", "a")
    sites = (_axis([7, 47, 147], [0, 2, 9], [.4, .3, .8], [0., .001], [0, 20]),
             _axis([], [], [], [], []), _axis([11, 371], [4, 9], [.2, .5], [7.2e-06], [360]))
    samples = ("β,1", "quoted\"id", "NA", "z", "007", "A")
    parents = np.array([[-1, -1], [-1, -1], [0, -1], [1, 2]])
    classes = np.array([[0,0], [0,.5], [0,1], [.5,.5], [.5,1], [1,1]])
    shares = np.array([[.1, .6, .3], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                       [.75, .25, 0.], [.6, .15, .25]])
    sources = SourceFit(None, np.array([[.1, .7], [.3, .3], [.9, .7], [.35, .05], [.55, .45]]),
                        classes, shares, .5*shares + 1/6, (-38., -35.), 42, 7, .8, .24,
                        .1, .2, ("weak depth", "poor separation"))
    rate = WorkingRate(8., (4., 16.), 1.5, 2., 4, 3., .01, .1, 200_000.,
                       (FamilyRate(1, 2, 0, 1, 3., 9., .2, .7, "used"),
                        FamilyRate(2, 2, 1, 1, 0., None, None, 0., "no supported linkage")),
                       contigs, (None, None, 10.), ("no_markers", "a"), True, "precise",
                       2., "adopt", .5, "adopted", "precision weighting", 4., "outside interval")
    return Relatedness(
        family_of=np.array([1, 2, 0, 1, 3, 2]), members=([2], [0, 3], [1, 5], [4]), parents=parents,
        profile_index=np.arange(len(samples)), parent_profile=parents.copy(),
        support=np.array([.4, .5, .6, .7, 1., .2]),
        parent_support=np.array([[np.nan,np.nan],[np.nan,np.nan],[0.,np.nan],[1., .4]]),
        half_sib=np.array([[0, 1]]), half_sib_gain=np.array([4.3]), score=-181., search="content",
        search_margin=2.4, sweeps=3, converged=False, disagreement=5,
        slot_class=np.array([[0, 1], [5, 5], [-1, 2], [-1, -1]]),
        slot_class_probability=np.array([.58, .92, .7, 1.]),
        samples=samples, contigs=contigs, sites=sites, sources=sources, rate=rate,
        ranges=np.array([[0, 3], [3, 5]]), weights=np.array([.6, .8]))


def _rows(folder, stem):
    with (folder/(stem + ".tsv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, dialect="excel-tab"))


def test_sparse_family_ids_slot_zero_and_conditional_support(tmp_path):
    fit = _fixture()
    names = write_tables(tmp_path, fit)
    assert set(names) == {p.name for p in tmp_path.iterdir()} == {
        "summary.json", "families.tsv", "members.tsv", "slots.tsv", "half_sib_links.tsv",
        "support_units.tsv", "chromosomes.tsv", "sites.tsv"}
    rows = _rows(tmp_path, "members")
    assert [r["sample"] for r in rows] == list(fit.samples)
    assert [int(r["family"]) for r in rows] == fit.family_of.tolist()
    # The report serializes the supplied support without recomputation.
    support = [float(r["member_support"]) for r in rows]
    np.testing.assert_allclose(support, fit.support, rtol=1e-9, atol=1e-10)
    slots = _rows(tmp_path, "slots")
    assert len(slots) == 8
    assert slots[4]["sample_index"] == "0" and slots[4]["sample"] == "β,1"
    assert slots[4]["slot_support"] == "0.0" and slots[4]["latent_class"] == ""
    assert slots[5] == dict(family="2", slot="2", kind="latent", sample_index="", sample="",
                            slot_support="", latent_class="2", profile_index="")
    assert slots[7]["sample"] == "NA" and slots[7]["kind"] == "sampled"
    families = _rows(tmp_path, "families")
    assert [r["rate_status"] for r in families] == ["", "used", "no supported linkage", ""]
    assert [r["members"] for r in families] == ["1", "2", "2", "1"]
    assert families[2]["estimate_cm_per_mb"] == "" and families[2]["rate_weight"] == "0.0"
    assert families[2]["latent_class_probability"] == "0.7"
    assert families[3]["latent_class_probability"] == ""
    assert _rows(tmp_path, "half_sib_links") == [dict(family_a="0", family_b="1", gain_nats="4.3")]
    assert _rows(tmp_path, "support_units")[1] == dict(unit="1", first_site="3", stop_site="5", weight="0.8")
    with pytest.raises(FileExistsError):
        write_tables(tmp_path, fit)


def test_chromosome_resets_and_working_rate_summary(tmp_path):
    fit = _fixture()
    write_tables(tmp_path, fit)
    axes = _rows(tmp_path, "chromosomes")
    assert [r["contig"] for r in axes] == list(fit.contigs)
    assert [r["selected"] for r in axes] == ["3", "0", "2"]
    assert axes[0]["median_gap_bp"] == "70.0" and axes[0]["minimum_gap_bp"] == "40"
    assert axes[0]["unresolved"] == "3" and axes[0]["reach_bp"] == "63"
    assert axes[1]["median_gap_bp"] == "" and axes[1]["map_free"] == "1"
    assert [r["diagnostic_cm_per_mb"] for r in axes] == ["", "", "10.0"]
    markers = _rows(tmp_path, "sites")
    assert [r["retained_index"] for r in markers] == ["0", "2", "9", "4", "9"]
    assert [r["previous_gap_morgans"] for r in markers] == ["", "0.0", "0.001", "", "7.2e-06"]
    assert [r["previous_fallback_bp"] for r in markers] == ["", "0", "20", "", "360"]
    summary = json.loads((tmp_path/"summary.json").read_text())
    assert summary["families"] == 4 and summary["sampled_slots"] == 3
    assert summary["search_disagreement_pairs"] == 5 and not summary["converged"]
    assert summary["rate"]["decision"] == "adopted"
    assert summary["rate"]["interval_95_cm_per_mb"] == [4., 16.]
    assert summary["rate"]["working_rate_cm_per_mb"] == 4.
    assert summary["rate"]["supplied_rate_cm_per_mb"] == 2.
    assert summary["sources"]["warnings"] == ["weak depth", "poor separation"]
    assert summary["sources"]["refinement_iterations"] == 7
    assert summary["sources"]["class_b_fractions"][2] == [0., 1.]
    assert "shares" not in summary["sources"] and "frequencies" not in summary["sources"]


def test_unavailable_source_diagnostics_are_null(tmp_path):
    fit = _fixture()
    source = replace(fit.sources, depth=np.nan, differentiation=np.nan, excess_mismatch=np.nan,
                     within_mismatch=np.nan, start_logliks=(-np.inf, -23.))
    write_tables(tmp_path, replace(fit, sources=source))
    fields = json.loads((tmp_path/"summary.json").read_text())["sources"]
    assert fields["reads_per_site"] is fields["mean_absolute_frequency_difference"] is None
    assert fields["excess_mismatch"] is fields["within_mismatch"] is None
    assert fields["start_scores_nats"] == [None, -23.]


def test_source_relabelling_and_reopened_product(tmp_path):
    fit = _fixture()
    source = fit.sources
    base, replay, swap = (tmp_path/name for name in ("base", "replay", "swap"))
    names = write_tables(base, fit)
    # Neither large transient data nor the in-memory model is needed to report.
    reopened = SimpleNamespace(**{k:v for k,v in vars(fit).items() if k != "members"})
    reopened.sources = SimpleNamespace(**{k:v for k,v in vars(source).items() if k != "laws"})
    assert write_tables(replay, reopened) == names
    for name in names:
        assert (replay/name).read_bytes() == (base/name).read_bytes()
    reversed_labels = replace(source, frequencies=source.frequencies[:, ::-1],
                              stationary=source.stationary[:, ::-1],
                              shares=source.shares[:, ::-1], classes=1-source.classes[:, ::-1])
    write_tables(swap, replace(fit, sources=reversed_labels))
    for a,b in zip(_rows(base,"members"), _rows(swap,"members"), strict=True):
        assert a["share_AA"] == b["share_BB"] and a["share_AB"] == b["share_AB"]
        assert a["stationary_AA"] == b["stationary_BB"] and a["stationary_AA"] != a["share_AA"]
    for a,b in zip(_rows(base,"sites"), _rows(swap,"sites"), strict=True):
        assert a["source_A_alt"] == b["source_B_alt"] and a["cohort_alt"] == b["cohort_alt"]
    for name in ("families.tsv", "slots.tsv", "support_units.tsv", "half_sib_links.tsv"):
        assert (base/name).read_bytes() == (swap/name).read_bytes()


def test_one_source_no_links_and_unavailable_interval(tmp_path):
    fit = _fixture()
    pooled = np.concatenate([axis.frequency for axis in fit.sites])
    source = SourceFit(None, pooled[:, None], np.zeros((1, 2)), np.ones((6, 1)),
                       np.ones((6, 1)), (), 0, 0, None, 0., 0., 0., ())
    rate = replace(fit.rate, estimate_cm_per_mb=None, interval_cm_per_mb=(None,None),
                   gate_passed=False, gate_reason="no supported linkage", decision="kept",
                   decision_reason="diagnostic only", working_rate_cm_per_mb=2.,
                   warning="", rate_estimate="veto", weight=0.)
    fit = replace(fit, sources=source, rate=rate, slot_class=np.full((4,2), -1),
                  slot_class_probability=np.full(4,np.nan), half_sib=np.empty((0,2),int),
                  half_sib_gain=np.empty(0))
    write_tables(tmp_path,fit)
    summary = json.loads((tmp_path/"summary.json").read_text())
    assert summary["sources"]["reads_per_site"] is None
    assert summary["rate"]["interval_95_cm_per_mb"] == [None,None]
    assert not _rows(tmp_path,"half_sib_links")
    assert "share_BB" not in _rows(tmp_path,"members")[0]
    assert "source_B_alt" not in _rows(tmp_path,"sites")[0]
    assert all(not row["latent_class"] for row in _rows(tmp_path,"slots"))
