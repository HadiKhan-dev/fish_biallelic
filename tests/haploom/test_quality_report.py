"""Read-only assessment tables on the exact recorded axes and sample order."""

import csv
from dataclasses import replace

import numpy as np
import pytest

from haploom.emissions import ReadFit, ReadLaw, fit_reads
from haploom.evidence import Assessment, discovery_support, export_counts
from haploom.quality_report import write_tables
from haploom.read_dependence import DependenceRows, finish_dependence
from haploom.sample_quality import LibraryQuality, PrivateSegment, summarize_samples
from haploom.site_quality import fit_sites, inactive_screen


def _assessment(sites):
    n = len(sites.rule_bits)
    kept = np.flatnonzero(sites.kept)
    bp = np.arange(1, n + 1, dtype=np.int64) * 10
    samples = ("NA", 'b"eta', "A\tλ")
    depth = np.where(np.arange(len(kept)) % 2 == 0, 20, 1)
    discovery, information = discovery_support(depth, np.linspace(0., .75, len(kept)))
    fallback = np.diff(bp[kept])
    if len(fallback):
        fallback[-1] = 0  # The last interval is a genuine mapped plateau.
    ad = np.zeros((3, len(kept), 2), np.int32)
    ad[0, :, 0] = depth
    fit = fit_reads(ad, bp[kept], read_calibration=False)

    def counts(positions):
        np.testing.assert_array_equal(positions, [20, 70, 80])
        return [2**34, 0, 2], [2**34-1, 0, 3], ["AD", "AD", "GT"]

    common, ref, alt, source = export_counts(sites, bp, counts)
    return Assessment(
        input_id="fixture", contig="x,2", samples=samples, positions_bp=bp,
        kept=kept, discovery=discovery, depth=depth, information=information,
        observed_samples=np.ones(len(kept), dtype=np.int64),
        intervals_morgans=fallback/1e8, fallback_bp=fallback,
        frequencies=np.tile([.2, .3, .5], (len(kept), 1)),
        sites=sites, fit=fit, libraries=None, sharing=None,
        source=source, common=common, ref_total=ref, alt_total=alt)


def test_paged_markers_keep_ordinals_across_empty_pages_and_plateaus(tmp_path, monkeypatch):
    from haploom import quality_report

    a = _assessment(_sites())
    plain, paged = tmp_path/"direct", tmp_path/"paged"
    names = write_tables(plain, a)
    # Raw indices 2 and 3 both fall out. The gap preceding 4 spans
    # their complete page. Later pages include a mapped zero gap.
    monkeypatch.setattr(quality_report, "_PAGE", 2)
    assert names == write_tables(paged, a, distribute=map)
    for name in names:
        assert (plain/name).read_bytes() == (paged/name).read_bytes()


def test_export_uses_one_sample_selection_for_checkpoint_depth_and_missing_depth_gt():
    from types import SimpleNamespace

    from haploom.quality import _export
    from haploom.resources import NodeBudget, _workload

    # The excluded row alone has AD at 20. The site has AD, so it stays
    # unresolved with zero selected reads. Only 30 needs the GT adapter.
    ad = np.array([[[1, 0], [-1, -1], [-1, -1]],
                   [[0, 8], [0, 5], [-1, -1]],
                   [[3, 1], [-1, -1], [-1, -1]]], np.int32)
    site = SimpleNamespace(applied_rules=("r5",), rule_bits=np.full(3, 1 << 5))
    reader = SimpleNamespace(samples=("whole", "excluded", "partial"))

    def tiles(fn, kept):
        yield slice(None), fn(slice(None), ad[:, kept])

    def lookup(positions, samples):
        np.testing.assert_array_equal(positions, [30])
        assert samples == ["whole", "partial"]
        return [1], [3], ["GT"]

    node = NodeBudget(1, 1 << 30, resident_bytes=0)
    with _workload(node, 1, node.capacity, 4) as client:
        result = _export(site, np.array([10, 20, 30]), reader, np.array([1., 0., .25]), tiles, lookup, client)
    for actual, expected in zip(result, ([0, -1, 1], [4, 0, 1], [1, 0, 3], ["AD", "AD", "GT"]), strict=True):
        np.testing.assert_array_equal(actual, expected)


def _read(tmp_path, a):
    for value in (*vars(a).values(), a.sites.rule_bits, a.sites.carriers):
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    names = write_tables(tmp_path, a)
    assert names == ["summary.tsv", "markers.tsv", "rules.tsv", "libraries.tsv",
                     "segments.tsv", "read_models.tsv", "calibration.tsv", "dependence.tsv"]
    assert {p.name for p in tmp_path.iterdir()} == set(names)
    tables = {}
    for name in names:
        with (tmp_path / name).open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, dialect="excel-tab")
            assert reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames))
            rows = list(reader)
            assert all(None not in row and None not in row.values() and row["contig"] == a.contig for row in rows)
            tables[name[:-4]] = rows
    return tables


def _sites(report_only=False):
    # Sampled statistics have a wide empirical center plus two isolated
    # extremes. Use the actual empirical tail and carrier decisions.
    stats = np.zeros((1024, 18))
    stats[:, 0] = stats[:, 1] = np.linspace(-1., 1., len(stats))
    stats[2, 0] = stats[3, 1] = 100.
    stats[:, 4] = 2.
    stats[[1, 2, 6, 7], 4] = [1., 1., 0., 1.]
    return fit_sites(stats, drop_uninformative=not report_only)


@pytest.mark.parametrize("report_only", [False, True])
def test_retained_and_excluded_axes_flags_and_exact_export_counts(tmp_path, report_only):
    sites = _sites(report_only)
    a = _assessment(sites)
    tables = _read(tmp_path / "quality", a)
    markers = tables["markers"]
    assert [int(row["position_bp"]) for row in markers] == list(a.positions_bp)
    assert [int(row["original_index"]) for row in markers] == list(range(1024))
    for column, expected in (("kept_index", a.kept), ("discovery_index", a.kept[a.discovery]),
                             ("excluded_index", np.flatnonzero(~sites.kept))):
        selected = [(int(r[column]), int(r["original_index"])) for r in markers if r[column]]
        assert selected == list(enumerate(expected))
    assert markers[0]["q1"] == "0.3"  # directly serialized input
    assert markers[0]["previous_kept_gap_morgans"] == ""
    assert markers[4]["previous_kept_fallback_bp"] == ("30" if report_only else "40")
    assert markers[-1]["previous_kept_gap_morgans"] == "0.0"
    assert markers[2]["depth"] == markers[2]["previous_kept_fallback_bp"] == ""
    assert [m["depth"] for m in markers if m["kept_index"]] == list(map(str, a.depth))
    assert markers[2]["q1"] == markers[2]["information"] == ""
    assert markers[2]["flags"] == "r1,r5"
    assert markers[2]["removed_by"] == ("r1" if report_only else "r1,r5")
    assert markers[1]["removed_by"] == ("" if report_only else "r5")
    assert [int(m["common"]) for m in markers] == list(a.common)
    assert markers[2]["source"] == markers[2]["ref_total"] == ""
    if not report_only:
        assert (markers[1]["ref_total"], markers[1]["alt_total"]) == (str(2**34), str(2**34-1))
        assert (markers[6]["ref_total"], markers[6]["common"]) == ("0", "-1")
        assert markers[7]["source"] == "GT"
    summary, = tables["summary"]
    assert [int(summary[k]) for k in ("common_ref", "common_alt", "common_tie", "source_ad", "source_gt")] == (
        [0] * 5 if report_only else [1, 1, 1, 2, 1])
    rules = {row["rule"]: row for row in tables["rules"]}
    assert rules["r3"]["reason"] == sites.fits["r3"].reason
    assert rules["r5"]["status"] == ("report_only" if report_only else "applied")
    assert rules["r5"]["overlap"] == "1"
    # This report field is the exact round-trip of a recorded floating-point number.
    assert float(rules["r2"]["tail_median"]) == sites.fits["r2"].tail_quartiles[1]
    assert {k: int(r["flagged"]) for k, r in rules.items()} == sites.flagged
    assert {k: int(r["removed_alone"]) for k, r in rules.items() if r["removed_alone"]} == sites.removed_only_by


def test_fitted_depth_context_reaches_retained_and_excluded_original_sites(tmp_path):
    # The core is displaced above the cutoff. Without centering, even
    # the quiet far end of the chromosome would supply upper-tail votes.
    rng = np.random.default_rng(775535)
    stats = np.zeros((1600, 18))
    stats[:, :2] = rng.normal(size=(len(stats), 2))
    stats[:, 0] += 12.
    stats[330:360, 0] = 20.
    stats[345, 0] = 12.
    stats[:, 4] = 4.
    sites = fit_sites(stats)
    tail = sites.fits["r1"]
    assert tail.center > tail.context_cut > 0.
    assert not sites.kept[344] and sites.kept[345]
    assert sites.extra_weight[345] > .9 and sites.extra_weight[890] < .01
    tables = _read(tmp_path/"regional", _assessment(sites))
    rules = {r["rule"]: r for r in tables["rules"]}
    markers = tables["markers"]
    # Verify values at the original indices, including a removed site.
    np.testing.assert_allclose(float(rules["r1"]["context_cut"]), tail.context_cut, atol=1e-9, rtol=1e-8)
    np.testing.assert_allclose([float(m["extra_copy_weight"]) for m in markers],
                    sites.extra_weight, atol=1e-9, rtol=1e-8)


def test_sample_power_weights_and_segments_follow_the_final_sample_records(tmp_path):
    a = _assessment(replace(_sites(), error=.01, balance=(.48, .52)))
    shared = PrivateSegment(1, 0, 10, 60, 3, 5, .25, .32)
    alone = PrivateSegment(1, None, 70, 100, 3, 3, .44, None)
    first = LibraryQuality(0, 10, 9, 6, 4, 7.5, .03, score=18., threshold=17.,
                           amplitude=.24, ceiling=.24, share=.45, iterations=6, converged=True,
                           related_limit=.48, related_capped=True, divergent_limit=.20)
    second = replace(first, row=1, amplitude=None, share=0., score=0., segments=(shared, alone))
    third = LibraryQuality(2, 0, 0, 0, 0, 0., .03, reason="no eligible observations")
    a = replace(a, libraries=summarize_samples([first, second, third], error=.01, balance=(.48, .52)))
    tables = _read(tmp_path, a)
    samples = tables["libraries"]
    assert [s["sample"] for s in samples] == list(a.samples)
    assert [s["flagged"] for s in samples] == ["1", "0", ""]
    assert 0 < float(samples[0]["clean_weight"]) < .5
    assert samples[0]["amplitude_at_ceiling"] == samples[0]["related_capped"] == "1"
    assert samples[0]["divergent_capped"] == "0"
    assert samples[1]["amplitude"] == samples[1]["amplitude_at_ceiling"] == ""
    assert samples[2]["qc_status"] == "unavailable" and samples[2]["related_capped"] == ""
    shared_row, alone_row = tables["segments"]
    assert (shared_row["partner"], shared_row["partner_index"], shared_row["end_bp"]) == ("NA", "0", "60")
    assert alone_row["partner"] == alone_row["partner_fraction"] == ""
    assert tables["summary"][0]["flagged"] == "1"


def test_empty_held_stretch_does_not_shift_scores_or_erase_failed_models(tmp_path):
    a = _assessment(inactive_screen(8, enabled=False))
    law = ReadLaw("sample", np.array([.02, .01, .03]), np.full(3, .42), .01, np.full(3, .45))
    d = dict(status="fitted", failures={"other": "insufficient folded moments"},
             iterations={"sample": 13}, held_starts=[20, 40, 60], exposure=[2, 0, 3],
             unordered=[[-3., -5.]], scores=[[[-1., -4.], [-1., -2.]]], gains=[[-2., 0.]], gain_se=[[2., 0.]],
             sign_weights=[[.12, .88]], untrained=[0, 2], max_training_depth=30)
    a = replace(a, fit=ReadFit((law,), np.ones(1), np.array([.88]), d))
    tables = _read(tmp_path, a)
    assert [r["first_bp"] for r in tables["calibration"]] == ["20", "40", "60"]
    assert [r["unordered_log_score"] for r in tables["calibration"]] == ["-3.0", "", "-5.0"]
    assert [r["independent_log_score"] for r in tables["calibration"]] == ["-1.0", "", "-4.0"]
    assert [r["shared_log_score"] for r in tables["calibration"]] == ["-1.0", "", "-2.0"]
    assert [r["untrained"] for r in tables["libraries"]] == ["1", "0", "1"]
    assert [r["m0_error"] for r in tables["libraries"]] == ["0.02", "0.01", "0.03"]
    good, failed = tables["read_models"]
    assert good["iterations"] == "13" and good["shared_weight"] == "0.88"
    assert (failed["status"], failed["reason"], failed["model_index"]) == (
        "failed", d["failures"]["other"], "")
    assert tables["rules"][0]["status"] == "off"


@pytest.mark.parametrize("sites", [10, 100])
def test_lag_curve_preserves_signed_overlap_and_exposes_unavailable_bins(tmp_path, sites):
    a = _assessment(inactive_screen(sites))
    raw = np.array([[-.4, 0., 0.], [.7, 0., 0.], [.1, 0., 0.]])
    pairs = np.tile([20, 4, 0], (3, 1))
    deleted = np.repeat(raw[:, None], 24, axis=1)
    deleted[:, :, 2] = np.nan
    rows = DependenceRows(np.array([25, 50, 75]), np.full(3, sites), pairs, pairs * 100.,
                          np.ones(3), np.zeros(3), np.zeros(3), np.zeros(3),
                          np.full(3, np.inf), np.zeros(3), raw, deleted, np.ones((3, 24)))
    a = replace(a, sharing=finish_dependence([rows]))
    a.sharing.weights.setflags(write=False)
    tables = _read(tmp_path, a)
    lag = tables["dependence"]
    assert [(r["sample"], r["lower_bp"], r["upper_bp"]) for r in lag[:3]] == [
        (name, "1", "25") for name in a.samples]
    assert lag[3]["lower_bp"] == "26"
    # The short control is shrunk across zero. With more independent
    # sites the negative estimate survives. Preserve both raw and fitted.
    assert float(lag[0]["raw"]) < 0
    assert float(lag[0]["excess"]) == a.sharing.excess[0, 0]  # round-trip of the stored value
    if sites == 10:
        assert float(lag[0]["excess"]) > 0
    else:
        assert float(lag[0]["excess"]) < 0 and float(lag[0]["clipping_distance"]) > 0
    assert lag[0]["weight"] == "0.0"
    assert float(lag[0]["increment_scale"]) == a.sharing.increment_scale[0, 0]  # exact round-trip
    assert lag[6]["increment_scale"] == ""
    assert lag[6]["available"] == "0" and lag[6]["standard_error"] == ""
    assert lag[6]["raw"] == lag[6]["pooled"] == ""
    assert lag[6]["pairs"] == "0"
    assert tables["libraries"][0]["sharing_control_se"] == ""
    assert tables["libraries"][1]["sharing_range_bp"] == str(a.sharing.range_bp[1])


def test_empty_assessment_and_disabled_tables_are_distinct_from_zero(tmp_path):
    a = _assessment(inactive_screen(0))
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    tables = _read(first, a)
    assert all(not tables[k] for k in ("markers", "segments", "calibration", "dependence"))
    assert tables["summary"][0]["kept"] == "0"
    assert tables["summary"][0]["sample_applied"] == ""
    assert tables["libraries"][0]["qc_status"] == "not_run"
    assert tables["summary"][0]["sample_reason"] == a.sites.reason
    assert tables["libraries"][0]["reason"] == a.sites.reason
    assert tables["libraries"][0]["clean_weight"] == "1.0"
    assert tables["libraries"][0]["flagged"] == ""
    assert tables["libraries"][0]["m0_heterozygosity"] == ""
    assert tables["read_models"][0]["status"] == "fixed"
    assert all(r["status"] == "unavailable" for r in tables["rules"])
    assert _read(second, a) == tables
    with pytest.raises(FileExistsError):
        write_tables(first, a)
    assert all((second / p.name).read_bytes() == p.read_bytes() for p in first.iterdir())
