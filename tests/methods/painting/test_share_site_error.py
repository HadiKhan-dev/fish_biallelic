"""Directional site-error mixture (share_site_error), short-read held-path cavities, the count cells built from them,
and the short-read P9 score at fitted own errors and site rates."""

from dataclasses import replace
from itertools import product
from math import exp
from threading import Lock
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel, materialise
from haplotype_reconstruction.science.painting import _share_short_reads, share_counts, share_site_error
from haplotype_reconstruction.science.painting import share_estimator as p9
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.painting.read_inputs import ReadEmissionBuilder, split_minor
from haplotype_reconstruction.science.shared.observation import count_log_likelihoods
from haplotype_reconstruction.science.shared.reads import ReadSurvival

# Standard float tolerance well above SIMD/FMA/reduction ULP drift and far below calibration decision scale.
RTOL = 1e-9
ATOL = 1e-10


def _conditional_fit(counts, error, own_alt, donor_alt, share, cohort, *, epsilon=0.0055, misread=0.005):
    """One covering class and a named own pair, with no losses or carry."""
    n, sites, _ = counts.shape
    ref, alt = counts.transpose(2, 0, 1)
    gl = np.exp(count_log_likelihoods(ref, alt, np.full(n, error), np.full(n, 0.5), 0.0))
    likelihood = np.ones((sites, 4, 1))
    chain = np.ones((sites, 1, 1))
    laws = np.ones((sites, 1))
    seen = np.ones(sites, dtype=bool)
    alleles = np.stack((own_alt, donor_alt, np.full(sites, 0.5)))
    donor = misread + (1 - 2 * misread) * donor_alt
    path = np.zeros((sites, 2), dtype=np.int64)
    config = PaintingParameters()
    rates = np.asarray(config.share_site_error_rates)
    total = np.zeros((sites, 2, len(rates)))
    for i in range(n):
        values, cavities, valid = _share_short_reads.held_window(
            alleles, gl[i], seen, likelihood, chain, laws, np.sum(gl[i] * cohort, axis=1),
            error, share, epsilon, donor, counts[i], error, np.full(sites, -1, dtype=np.int64),
            np.zeros(sites), path, seen, rates, 0, sites, misread, True,
        )
        assert valid.all()
        np.testing.assert_allclose(cavities[:, :3].sum(axis=1), 1.0, rtol=RTOL, atol=ATOL)
        total += values
    fit = share_site_error.fit_mixture(((np.arange(sites), total),), sites, config)
    return fit, total


def test_contig_em_recovers_both_directions_and_known_rates():
    rng = np.random.default_rng(4257)
    n, sites, depth = 40, 200, 100
    own_alt = np.zeros(sites)
    own_alt[6:12] = 1.0
    truth = np.zeros(sites)
    truth[:12] = 0.0625
    error = 0.0002
    wrong = rng.binomial(depth, error + truth, size=(n, sites))
    alt = np.where(own_alt == 0, wrong, depth - wrong)
    counts = np.stack((depth - alt, alt), axis=2)
    fit, _ = _conditional_fit(counts, error, own_alt, np.zeros(sites), 0.0, np.full((sites, 3), 1 / 3))
    np.testing.assert_array_equal(fit.direction, np.r_[np.zeros(6), np.ones(6), np.full(sites - 12, -1)])
    # Binomial sampling noise on 40 samples x depth 100 is O(1e-3); 0.002 catches model drift without noise flakes.
    np.testing.assert_allclose(fit.rate[:12], truth[:12], atol=0.002, rtol=0)
    assert fit.trained == sites


def test_panel_discordant_raw_redraw_does_not_support_a_site_correction():
    n, sites, depth = 48, 200, 11
    alt = np.zeros((n, sites), dtype=np.int64)
    alt[:36, 0] = 11
    alt[36:, 0] = 10
    alt[:12, 1:13] = 1
    counts = np.stack((depth - alt, alt), axis=2)
    cohort = np.tile([0.6, 0.3, 0.1], (sites, 1))
    cohort[0] = (0.1, 0.4, 0.5)
    fit, bayes = _conditional_fit(counts, 0.002, np.zeros(sites), np.zeros(sites), 0.0, cohort)
    assert bayes[0, 1].max() < 0.7
    assert fit.direction[0] == -1
    np.testing.assert_array_equal(np.flatnonzero(fit.direction == 0), np.arange(1, 13))


def test_sparse_named_donor_is_not_attributed_to_site_error():
    n, sites, depth = 48, 2000, 11
    error, share = 0.0002, 0.01
    donor = np.zeros(sites)
    donor[:200] = 1
    rng = np.random.default_rng(4257)
    alt = rng.binomial(depth, error + (1 - 2 * error) * share * donor, size=(n, sites))
    counts = np.stack((depth - alt, alt), axis=2)
    fit, _ = _conditional_fit(
        counts, error, np.zeros(sites), donor, share, np.tile([0.65, 0.30, 0.05], (sites, 1)),
    )
    assert not fit.rate.any()


def test_zero_rates_use_the_original_count_factors():
    builder = SimpleNamespace()
    direction, shifts = p9._own_error_shifts(builder, np.arange(2), np.arange(3), np.zeros(3, dtype=int), np.zeros(3))
    assert not len(direction)
    assert shifts.shape == (2, 0, 3)


def test_long_read_libraries_have_no_count_cells():
    law = ReadSurvival(np.array([100.0]), np.array([1.0]), 0.1, "fitted", 0.1, carry_bp=30_000)
    builder = SimpleNamespace(survivals=[law], library=np.zeros(2, dtype=int), corrected=np.zeros(2, dtype=bool),
                              positions=np.arange(3))
    cells, positions = share_site_error.count_cells(
        None, None, PaintingParameters(), None, builder, epsilon=0.0, eligible=np.ones(2, dtype=bool),
        batch_samples=2,
    )
    assert cells == {}
    assert not len(positions)


def test_named_homozygote_cavity_cancels_covering_classes_with_redraw():
    error, share, epsilon = 0.002, 0.01, 0.005
    gl = np.array([[0.01, 1.0, 0.01], [0.08, 1.0, 0.01], [0.60, 1.0, 0.2], [0.01, 1.0, 0.01]])
    raw = gl @ np.array([0.3, 0.4, 0.3])
    counts = np.array([[4, 4], [6, 2], [2, 6], [5, 5]], dtype=np.int64)
    seen = np.ones(4, dtype=bool)
    donor = np.array([0.25, 0.25, 0.6, 0.5])
    alleles = np.tile([[0.0], [1.0], [0.5]], (1, 4))
    path = np.array([[0, 1], [0, 0], [1, 1], [0, 1]], dtype=np.int64)
    chain = np.array([np.eye(2), [[0.9, 0.1], [0.2, 0.8]], [[0.7, 0.3], [0.1, 0.9]], [[0.6, 0.4], [0.3, 0.7]]])
    laws = np.tile([0.65, 0.35], (4, 1))
    own = np.ones((4, 4, 2))
    own[:, 1:3] = [2.0, 4.0]
    rates = np.array([0.002, 0.01, 0.04])
    direct = _share_short_reads.homozygous_cells(
        gl[1:3], seen[1:3], raw[1:3], error, share, epsilon, donor[1:3], counts[1:3], error,
        np.array([0, 1], dtype=np.int8), rates, True,
    )
    held = _share_short_reads.held_window(
        alleles, gl, seen, own, chain, laws, raw, error, share, epsilon, donor, counts, error,
        np.array([0, 0, 1, 1], dtype=np.int64), np.array([0.04, 0.02, 0.01, 0.04]),
        path, np.array([False, True, True, False]), rates, 1, 3, 0.0, True,
    )
    for scalar, reference in zip(direct, held, strict=True):
        np.testing.assert_allclose(scalar, reference, rtol=RTOL, atol=ATOL)


def _observed_short_case(alleles, alt, anchors, cohort, *, spacing, length, config, epsilon, library=None,
                         survivals=None, corrected_rows=()):
    """Build a short-read panel and evidence at the supplied evidence error."""
    samples, sites = alt.shape
    positions = np.arange(sites, dtype=np.int64) * spacing + 1
    panel = PreparedPanel(
        0, 0, positions, np.ones(sites, dtype=bool), alleles, alleles, alleles.astype(float),
        np.ones_like(alleles, dtype=float),
    )
    panels = materialise((FounderComponent(0, 1, np.array([[0], [1]], dtype=np.int32)),), (panel,))
    ref = 11 - alt
    counts = np.stack((ref, alt), axis=2)
    gl = np.exp(count_log_likelihoods(ref, alt, anchors, np.full(samples, 0.5), 0.0))
    gl /= gl.sum(axis=2, keepdims=True)
    evidence = SimpleNamespace(likelihoods=gl, observed=np.ones_like(alt, dtype=bool))
    survival = ReadSurvival(np.array([length]), np.array([1.0]), 0.0, "fitted")
    builder = ReadEmissionBuilder(
        None, counts, positions, survival, anchors, np.full(samples, 5.5),
        np.tile(np.asarray(cohort)[[0, 2]], (samples, sites, 1)), split_minor(config.read_classes), config.read_state,
        library=library, survivals=None if survivals is None else survivals(config), corrected_rows=corrected_rows,
    )
    return (panels, evidence, config, ChromosomeGeneticMap("short")), dict(
        epsilon=epsilon, emission_builder=builder, batch_samples=min(samples, 8),
    )


def _cell_table(args, kw):
    """count_cells of every row of a one-contig case as a share_counts table, and the cells' site positions."""
    builder = kw["emission_builder"]
    blocks, positions = share_site_error.count_cells(
        *args, builder, epsilon=kw["epsilon"], eligible=np.ones(builder.counts.shape[0], dtype=bool),
        batch_samples=kw["batch_samples"],
    )
    return share_counts.table([(blocks, builder.error_rate, len(positions))], builder.counts.shape[0]), positions


def _two_mode_short_case():
    alleles = np.zeros((2, 69), dtype=np.int8)
    alleles[1, :21] = 1
    alt = np.zeros((1, 69), dtype=np.int64)
    alt[0, 0] = 2
    config = replace(PaintingParameters(), reference_snps_per_bin=69, snps_per_bin=1)
    return _observed_short_case(
        alleles, alt, np.array([0.01]), [0.6, 0.3, 0.1], spacing=100, length=160.0,
        config=config, epsilon=0.0055,
    )


def test_count_fit_finds_the_better_mode_from_zero_share():
    args, kw = _two_mode_short_case()
    config = args[2]
    cells, _ = _cell_table(args, kw)
    assert cells.cells.tolist() == [69]
    fitted = share_counts.fit(cells, config)
    assert not any((sites.rate > 0).any() for sites in fitted["sites"])
    fit = fitted["counts"][0]
    assert fit["at_floor"]
    np.testing.assert_allclose(fit["count_share"], 0.01222314, rtol=1e-6, atol=ATOL)

    block = np.column_stack([np.exp(v) for v in (cells.log_other, cells.log_ref, cells.log_alt)])
    constant, wr, wa = block.T
    nr, na, q = cells.ref, cells.alt, cells.donor
    anchor = kw["emission_builder"].error_rate[0]
    error = fit["own_error"]

    def objective(share):
        pr = (1 - share) * error + share * q
        pa = (1 - share) * error + share * (1 - q)
        return np.log(constant + wr * ((1 - pr) / (1 - anchor)) ** nr * (pr / anchor) ** na
                      + wa * ((1 - pa) / (1 - anchor)) ** na * (pa / anchor) ** nr).sum()

    gain = objective(fit["count_share"]) - objective(0.0)
    np.testing.assert_allclose(gain, 1.6078962, rtol=1e-6, atol=ATOL)
    np.testing.assert_allclose(fit["log_likelihood_gain"], gain, rtol=1e-6, atol=ATOL)


def _twelve_planted_case(**options):
    config = PaintingParameters()
    samples, sites = 24, 240
    planted = np.arange(5, sites, 20)
    alt = np.zeros((samples, sites), dtype=np.int64)
    alleles = np.vstack((np.zeros(sites, dtype=np.int8), np.ones(sites, dtype=np.int8)))
    alleles[1, planted] = 0
    for i, col in enumerate(planted):
        alt[(np.arange(8) + i) % samples, col] = 1
    return _observed_short_case(
        alleles, alt, np.full(samples, config.read_state.fallback_error), [0.92, 0.06, 0.02],
        spacing=1000, length=1500.0, config=config, epsilon=1e-5, **options,
    )


def test_zero_share_count_fit_finds_all_twelve_planted_site_directions():
    """Every wrong read sits at one of twelve REF-to-ALT site errors: the fit selects exactly those sites, puts every
    own error on its floor and every share at zero."""
    args, kw = _twelve_planted_case()
    config = args[2]
    builder = kw["emission_builder"]
    cells, positions = _cell_table(args, kw)
    fitted = share_counts.fit(cells, config)
    assert fitted["settled"] and not fitted["censored"].any()
    site = fitted["sites"][0].payload(positions)
    np.testing.assert_array_equal(site["position"], builder.positions[np.arange(5, 240, 20)])
    np.testing.assert_array_equal(site["direction"], np.zeros(12, dtype=int))
    errors = [fit["own_error"] for fit in fitted["counts"].values()]
    shares = [fit["count_share"] for fit in fitted["counts"].values()]
    # On the floor within the rounding of the optimiser's scaled units; the zero share is the box bound itself.
    np.testing.assert_allclose(np.median(errors), config.share_site_error_e0_floor, rtol=RTOL, atol=0)
    assert np.mean([fit["at_floor"] for fit in fitted["counts"].values()]) >= 0.5
    assert shares == [0.0] * 24
    # The pooled likelihood peaks at the zero knot of its grid, so the refined pool lies below the first positive one.
    assert 0.0 <= fitted["pooled"] <= 1e-7


def _cells_by_position(blocks, positions):
    """{row: {position: cell[:6]}} of count_cells output."""
    return {row: {int(positions[int(cell[6])]): cell[:6] for cell in block} for row, block in blocks.items()}


def test_only_eligible_fitted_uncorrected_short_rows_get_count_cells():
    """Rows of a library without a fitted short survival law, of a long-read library, builder-corrected rows and
    ineligible rows have no cells; the others' cells do not depend on which rows are scored with them."""
    args, kw = _twelve_planted_case(
        library=np.r_[[1] * 4, [2] * 2, [0] * 18], corrected_rows=(6,),
        survivals=lambda config: [ReadSurvival(np.array([1500.0]), np.array([1.0]), 0.0, "fitted"),
                                  p9.reads.no_survival(config.read_state),
                                  ReadSurvival(np.array([1500.0]), np.array([1.0]), 0.0, "fitted", 0.0,
                                               carry_bp=30_000.0)],
    )
    builder = kw["emission_builder"]
    samples = builder.counts.shape[0]
    eligible = np.ones(samples, dtype=bool)
    eligible[7] = False
    options = dict(epsilon=kw["epsilon"], batch_samples=kw["batch_samples"])
    blocks, positions = share_site_error.count_cells(*args, builder, eligible=eligible, **options)
    assert sorted(blocks) == list(range(8, samples))
    few, few_positions = share_site_error.count_cells(*args, builder, eligible=np.isin(np.arange(samples), (8, 9)),
                                                      **options)
    assert sorted(few) == [8, 9]
    every, chosen = _cells_by_position(blocks, positions), _cells_by_position(few, few_positions)
    for row in (8, 9):
        assert sorted(chosen[row]) == sorted(every[row])
        for position, cell in chosen[row].items():
            np.testing.assert_allclose(cell, every[row][position], rtol=RTOL, atol=ATOL)


def test_short_p9_cell_sums_assignments_with_multiple_foreign_reads():
    error, rate, share, donor, epsilon = 0.002, 0.013, 0.07, 0.62, 0.01
    counts = np.array([[[5, 3]]], dtype=np.int64)
    retained, multiple = 0.0, 0.0
    for marks in product((False, True), repeat=8):
        probability = 1.0
        for read, foreign in enumerate(marks):
            wrong = donor if foreign else error + rate
            probability *= (share if foreign else 1 - share) * (wrong if read < 3 else 1 - wrong)
        retained += probability
        if sum(marks[:3]) >= 2:
            multiple += probability
    assert multiple > retained / 2

    gl = np.array([[[0.001, 0.998, 0.001]]])
    raw_redraw = np.sum(gl * [0.3, 0.4, 0.3], axis=2)
    scores = np.empty((1, 1))
    _share_short_reads.score_window(
        np.zeros((2, 1)), gl, np.ones((1, 1), dtype=bool), np.ones((1, 1, 4, 1)), np.ones((1, 1, 1, 1)),
        np.ones((1, 1, 1)), raw_redraw, np.array([error]), np.zeros(1),
        np.array([share]), epsilon, 0, 1, scores, 0.0, np.array([[donor]]), counts,
        np.array([error]), np.zeros(1, dtype=np.int64), np.array([rate]),
    )
    evidence_probability = error**3 * (1 - error)**5
    expected = (1 - epsilon) * gl[0, 0, 0] * retained / evidence_probability + epsilon * raw_redraw[0, 0]
    np.testing.assert_allclose(exp(scores[0, 0]), expected, rtol=RTOL, atol=ATOL)


def test_dense_rates_put_a_contig_site_fit_on_its_position_axis():
    positions = np.array([100, 250, 300, 420, 999], dtype=np.int64)
    payload = dict(position=np.array([250, 420]), direction=np.array([2, 0]), rate=np.array([0.01, 0.06]))
    direction, rate = share_site_error.dense_rates(positions, payload)
    np.testing.assert_array_equal(direction, [-1, 1, -1, 0, -1])
    # Stored rates copied unchanged.
    np.testing.assert_array_equal(rate, [0.0, 0.01, 0.0, 0.06, 0.0])
    assert share_site_error.dense_rates(positions, None) == (None, None)


def test_short_read_p9_reads_fitted_own_errors_and_site_rates():
    """P9 of short-read libraries at the count fit's own errors and site rates (share_counts.score_shares): NaN errors
    stand for the evidence errors, the contig's site fit enters on its position axis, and both the own errors and the
    site rates change the score (their arithmetic is checked cell by cell in
    test_short_p9_cell_sums_assignments_with_multiple_foreign_reads)."""
    args, kw = _twelve_planted_case()
    builder = kw["emission_builder"]
    samples, sites = builder.counts.shape[:2]
    planted = np.arange(5, sites, 20)
    payload = dict(position=builder.positions[planted], direction=np.zeros(len(planted), dtype=int),
                   rate=np.full(len(planted), 0.06))
    direction, rate = share_site_error.dense_rates(builder.positions, payload)
    options = dict(epsilon=kw["epsilon"], emission_builder=builder, batch_samples=kw["batch_samples"])
    nan = np.full(samples, np.nan)
    corrected = np.asarray(share_counts.score_shares(*args, **options, scored_bins=None, errors=nan,
                                                     site_payload=payload)["rows"])
    reference = p9.score_contig(*args, **kw, short_errors=builder.error_rate.copy(), site_direction=direction,
                                site_rate=rate, run_placed=True)
    np.testing.assert_allclose(corrected, np.asarray(reference["rows"]), rtol=RTOL, atol=ATOL)
    uncorrected = np.asarray(share_counts.score_shares(*args, **options, scored_bins=None, errors=nan,
                                                       site_payload=None)["rows"])
    doubled = np.asarray(share_counts.score_shares(*args, **options, scored_bins=None,
                                                   errors=2 * builder.error_rate, site_payload=None)["rows"])
    assert np.abs(corrected - uncorrected).max() > 1e-6 and np.abs(doubled - uncorrected).max() > 1e-6
    assert reference["supported"] > 0 and not np.any(corrected[0])


def _misread_short_case(*, samples=12, sites=96, skipped=(), deep=(), seed=4261, loss=0.0):
    """Two-founder short-read panel with read sharing, applied loss, and positive allele misread."""
    rng = np.random.default_rng(seed)
    config = replace(PaintingParameters(), reference_snps_per_bin=8, snps_per_bin=1, read_classes=5)
    evidence_sites = sites + len(skipped)
    positions = np.arange(evidence_sites, dtype=np.int64) * 90 + 1
    kept = np.ones(evidence_sites, dtype=bool)
    kept[list(skipped)] = False
    haplotypes = rng.integers(0, 2, size=(2, evidence_sites)).astype(np.int8)
    pairs = rng.integers(0, 2, size=(samples, 2))
    dosage = haplotypes[pairs[:, 0]] + haplotypes[pairs[:, 1]]
    depth = np.full((samples, evidence_sites), 9)
    depth[:, list(deep)] = 60
    error = 0.003
    alt = rng.binomial(depth, np.where(dosage == 0, error, np.where(dosage == 2, 1 - error, 0.5)))
    alt[:3, 10] = np.minimum(depth[:3, 10], alt[:3, 10] + 2)
    counts = np.stack((depth - alt, alt), axis=2)
    anchors = np.full(samples, error)
    gl = np.exp(count_log_likelihoods(depth - alt, alt, anchors, np.full(samples, 0.5), 0.0))
    gl /= gl.sum(axis=2, keepdims=True)
    panel = PreparedPanel(
        0, 0, positions, kept, haplotypes, haplotypes, haplotypes.astype(float), np.ones((2, evidence_sites)),
    )
    panels = materialise((FounderComponent(0, 1, np.array([[0], [1]], dtype=np.int32)),), (panel,))
    evidence = SimpleNamespace(likelihoods=gl, observed=np.ones((samples, evidence_sites), dtype=bool))
    survival = ReadSurvival(np.array([200.0]), np.array([1.0]), loss, "fitted", loss)
    covering = np.where(np.arange(samples) % 3 == 0, 2.0, 4.5)
    builder = ReadEmissionBuilder(
        None, counts, positions, survival, anchors, covering, np.tile([0.5, 0.2], (samples, evidence_sites, 1)),
        split_minor(config.read_classes), config.read_state, allele_misread=0.004,
    )
    return (panels, evidence, config, ChromosomeGeneticMap("short")), dict(
        epsilon=0.0055, emission_builder=builder, batch_samples=5,
    )


def test_one_hot_offsets_make_window_parts_slices_of_a_span():
    args, kw = _misread_short_case(skipped=(20, 21, 50), deep=(30, 31, 32, 33))
    builder = kw["emission_builder"]
    columns = np.flatnonzero(~np.isin(np.arange(len(builder.positions)), (20, 21, 50)))
    rows = np.arange(builder.counts.shape[0])
    assert share_site_error._one_hot_offsets(builder, 0)
    law = builder.survivals[0]
    spans = share_site_error._span_parts(builder, rows, columns, 0, len(columns), [], {}, Lock(), map)
    kind, members, transition, laws, own = spans[0]
    assert kind == "span"
    np.testing.assert_array_equal(members, rows)
    eye = np.eye(transition.shape[-1])
    for left, right, chosen in ((0, 18, rows), (12, 40, rows[::2]), (25, 70, rows[1::3]), (60, len(columns), rows)):
        window = columns[left:right]
        alone = p9._parts(builder, chosen, window, law, {}, 1 << 30, Lock(), independent=True)
        np.testing.assert_allclose(alone[0][0], np.broadcast_to(eye, alone[0][0].shape), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(alone[0][1:], transition[left + 1:right][:, chosen], rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(alone[1], laws[left:right][:, chosen], rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(alone[2], own[chosen, left:right], rtol=RTOL, atol=ATOL)


def test_loss_offset_window_parts_read_a_span_state():
    args, kw = _misread_short_case(skipped=(20, 21, 50), deep=(30, 31, 32, 33), loss=0.06)
    builder = kw["emission_builder"]
    assert not share_site_error._one_hot_offsets(builder, 0)
    offsets = builder._offset_widths[0]
    assert offsets > builder.parameters.offsets
    columns = np.flatnonzero(~np.isin(np.arange(len(builder.positions)), (20, 21, 50)))
    rows = np.arange(builder.counts.shape[0])
    law = builder.survivals[0]
    depth_bin = np.rint(builder.covering / builder.parameters.depth_step)
    for value in np.unique(depth_bin):
        group = rows[depth_bin == value]
        tables, (slots, sums), width = share_site_error._span_state(builder, group, columns, law, {}, Lock())
        assert width == offsets
        for left, right, keep in ((0, 18, slice(None)), (12, 40, slice(None, None, 2)), (25, 70, slice(1, None)),
                                  (60, len(columns), slice(None))):
            window, chosen = columns[left:right], group[keep]
            split = (np.ascontiguousarray(slots[keep]), sums)
            shared = share_site_error._window_parts(builder, chosen, window, law, tables, split, width)
            alone = p9._parts(builder, chosen, window, law, {}, 1 << 30, Lock(), independent=True)
            for mine, reference in zip(shared, alone[:3], strict=True):
                np.testing.assert_allclose(mine, reference, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("loss", [0.0, 0.06])
def test_positive_misread_count_cells_equal_per_window_parts(monkeypatch, loss):
    args, kw = _misread_short_case(skipped=(40,), deep=(70, 71), loss=loss)
    builder = kw["emission_builder"]
    samples = builder.counts.shape[0]
    options = dict(epsilon=kw["epsilon"], eligible=np.ones(samples, dtype=bool), batch_samples=kw["batch_samples"])
    calls = []
    span_parts = share_site_error._span_parts

    def counted(*a, **k):
        spans = span_parts(*a, **k)
        calls.append(len(spans))
        return spans

    monkeypatch.setattr(share_site_error, "_span_parts", counted)
    reference = share_site_error.count_cells(*args, builder, **options)
    assert calls and all(calls)
    windowed = []
    window_parts = share_site_error._window_parts
    monkeypatch.setattr(share_site_error, "_window_parts", lambda *a: windowed.append(1) or window_parts(*a))
    again = share_site_error.count_cells(*args, builder, **options)
    assert bool(windowed) == (loss > 0)
    monkeypatch.setattr(share_site_error, "_SPAN_PARTS_BYTES", 1)
    runs = share_site_error.count_cells(*args, builder, **options)
    monkeypatch.setattr(share_site_error, "_one_hot_offsets", lambda builder, library: False)
    windows = share_site_error.count_cells(*args, builder, **options)
    assert sorted(reference[0]) == list(range(samples))
    for other in (again, runs, windows):
        np.testing.assert_array_equal(other[1], reference[1])
        assert sorted(other[0]) == sorted(reference[0])
        for row, cells in reference[0].items():
            np.testing.assert_array_equal(other[0][row][:, 6], cells[:, 6])
            np.testing.assert_allclose(other[0][row], cells, rtol=RTOL, atol=ATOL)


def test_sampled_bins_keep_the_cells_of_their_flanked_windows(monkeypatch):
    """A scored bin's cells come from its flanked window alone: scoring a sample of bins gives those bins' cells of
    the all-bin pass, and no cells elsewhere."""
    args, kw = _misread_short_case(skipped=(40,), deep=(70, 71))
    builder = kw["emission_builder"]
    samples = builder.counts.shape[0]
    options = dict(epsilon=kw["epsilon"], eligible=np.ones(samples, dtype=bool), batch_samples=kw["batch_samples"])
    every = _cells_by_position(*share_site_error.count_cells(*args, builder, **options))
    # Twelve reference bins of eight sites; runs of two bins at three evenly spaced starts: bins 0-1, 5-6 and 10-11.
    monkeypatch.setattr(p9, "COUNT_RUN_BINS", 2)
    blocks, positions = share_site_error.count_cells(*args, builder, scored_bins=6, **options)
    kept = np.flatnonzero(~np.isin(np.arange(len(builder.positions)), (40,)))
    expected = set(builder.positions[kept[np.r_[0:16, 40:56, 80:96]]].tolist())
    sampled = _cells_by_position(blocks, positions)
    assert set(positions.tolist()) <= expected
    assert sorted(sampled) == sorted(every)
    for row, cells in sampled.items():
        assert set(cells) == set(every[row]) & expected
        for position, cell in cells.items():
            np.testing.assert_allclose(cell, every[row][position], rtol=RTOL, atol=ATOL)


def _brute_held(alleles, gl, seen, own, transition, laws, raw_redraw, anchor, share, epsilon, foreign_alt, counts,
                error, directions, previous, path, usable, rates, lo, hi, misread):
    """held_window by enumeration: class sequences, allele misread flips, and read origins."""
    sites, _, classes = own.shape
    background = len(alleles) - 1

    def configuration(t):
        x, y = path[t]
        weights = np.zeros(4)
        if x == y and x < background:
            draws = [((a, a), p) for a, p in ((0, 1 - alleles[x, t]), (1, alleles[x, t]))]
        else:
            draws = [((a, b), p * q) for a, p in ((0, 1 - alleles[x, t]), (1, alleles[x, t]))
                     for b, q in ((0, 1 - alleles[y, t]), (1, alleles[y, t]))]
        for (a, b), p in draws:
            for f, g in product((0, 1), repeat=2):
                weights[2 * (a ^ f) + (b ^ g)] += p * (misread if f else 1 - misread) * (misread if g else 1 - misread)
        return weights

    def table(t, config, c):
        norm = sum(own[t, config, k] * laws[t, k] for k in range(classes))
        return (1 - epsilon) * gl[t, (config + 1) // 2] * own[t, config, c] / norm

    def reads_ratio(t, config, own_error, foreign_share, direction, rate):
        ref, alt = counts[t]
        right, wrong = (ref, alt) if config == 0 else (alt, ref)
        donor = foreign_alt[t] if config == 0 else 1 - foreign_alt[t]
        site = rate if direction == (0 if config == 0 else 1) else 0.0
        total = 0.0
        for marks in product((False, True), repeat=right + wrong):
            probability = 1.0
            for read, foreign in enumerate(marks):
                p_wrong = donor if foreign else own_error + site
                probability *= (foreign_share if foreign else 1 - foreign_share) * (
                    p_wrong if read < wrong else 1 - p_wrong)
            total += probability
        return total / (anchor ** wrong * (1 - anchor) ** right)

    def terms(t, c):
        w = configuration(t)
        return (epsilon * raw_redraw[t] + w[1] * table(t, 1, c) + w[2] * table(t, 2, c),
                w[0] * table(t, 0, c), w[3] * table(t, 3, c))

    def factor(t, c):
        if not seen[t]:
            return 1.0
        constant, ref_term, alt_term = terms(t, c)
        return (constant + ref_term * reads_ratio(t, 0, error, share, directions[t], previous[t])
                + alt_term * reads_ratio(t, 3, error, share, directions[t], previous[t]))

    factors = np.array([[factor(t, c) for c in range(classes)] for t in range(sites)])
    start = laws[0] @ transition[0]
    bayes = np.zeros((hi - lo, 2, len(rates)))
    cavity = np.zeros((hi - lo, 6))
    for t0 in range(lo, hi):
        if not (seen[t0] and usable[t0]):
            continue
        mass = np.zeros(classes)
        for sequence in product(range(classes), repeat=sites):
            weight = start[sequence[0]]
            for t in range(1, sites):
                weight *= transition[t][sequence[t - 1], sequence[t]]
            for t in range(sites):
                if t != t0:
                    weight *= factors[t, sequence[t]]
            mass[sequence[t0]] += weight
        parts = np.array([[*terms(t0, c)] for c in range(classes)])
        constant, ref_term, alt_term = mass @ parts
        normalizer = constant + ref_term + alt_term
        cavity[t0 - lo] = (constant / normalizer, ref_term / normalizer, alt_term / normalizer, *counts[t0],
                           foreign_alt[t0])
        spike = np.log(constant + ref_term * reads_ratio(t0, 0, error, share, 0, 0.0)
                       + alt_term * reads_ratio(t0, 3, error, share, 1, 0.0))
        for i, rate in enumerate(rates):
            bayes[t0 - lo, 0, i] = np.log(constant + ref_term * reads_ratio(t0, 0, error, share, 0, rate)
                                          + alt_term * reads_ratio(t0, 3, error, share, 1, 0.0)) - spike
            bayes[t0 - lo, 1, i] = np.log(constant + ref_term * reads_ratio(t0, 0, error, share, 0, 0.0)
                                          + alt_term * reads_ratio(t0, 3, error, share, 1, rate)) - spike
    return bayes, cavity


def test_held_cavity_applies_misread_to_each_generating_allele_by_enumeration():
    rng = np.random.default_rng(4263)
    sites, classes = 6, 3
    alleles = np.array([[0, 0, 1, 0, 1, 0], [0, 1, 1, 0, 0, 1], [0.3, 0.6, 0.2, 0.5, 0.4, 0.7]], dtype=float)
    path = np.array([[0, 0], [0, 1], [1, 1], [0, 0], [2, 0], [1, 1]], dtype=np.int64)
    named = np.r_[alleles[:2], np.full((1, sites), -1.0)]
    call = named[path, np.arange(sites)[:, None]]
    usable = (call[:, 0] >= 0) & (call[:, 0] == call[:, 1])
    counts = np.array([[4, 0], [2, 2], [1, 3], [3, 1], [2, 1], [0, 3]], dtype=np.int64)
    seen = np.array([True, True, True, True, False, True])
    gl = rng.uniform(0.05, 1.0, size=(sites, 3))
    own = rng.uniform(0.2, 2.0, size=(sites, 4, classes))
    transition = rng.uniform(0.1, 1.0, size=(sites, classes, classes))
    transition /= transition.sum(axis=2, keepdims=True)
    laws = rng.dirichlet(np.ones(classes), size=sites)
    raw_redraw = rng.uniform(0.1, 0.5, size=sites)
    foreign_alt = np.array([0.2, 0.5, 0.7, 0.1, 0.4, 0.9])
    directions = np.array([0, -1, 1, 0, -1, 1], dtype=np.int64)
    previous = np.array([0.03, 0.0, 0.02, 0.05, 0.0, 0.01])
    rates = np.array([0.01, 0.04, 0.12])
    anchor, error, share, epsilon, misread = 0.004, 0.003, 0.02, 0.01, 0.03
    lo, hi = 1, 6
    held = _share_short_reads.held_window(
        alleles, gl, seen, own, transition, laws, raw_redraw, anchor, share, epsilon, foreign_alt, counts, error,
        directions, previous, path, usable, rates, lo, hi, misread, True,
    )
    bayes, cavity = _brute_held(
        alleles, gl, seen, own, transition, laws, raw_redraw, anchor, share, epsilon, foreign_alt, counts, error,
        directions, previous, path, usable, rates, lo, hi, misread,
    )
    expected = usable[lo:hi] & seen[lo:hi]
    np.testing.assert_array_equal(held[2], expected)
    assert expected.sum() == 3
    np.testing.assert_allclose(held[1], cavity, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(held[0], bayes, rtol=RTOL, atol=ATOL)
    plain = _share_short_reads.held_window(
        alleles, gl, seen, own, transition, laws, raw_redraw, anchor, share, epsilon, foreign_alt, counts, error,
        directions, previous, path, usable, rates, lo, hi, 0.0, True,
    )
    assert np.abs(plain[1][expected, 0] - cavity[expected, 0]).min() > 1e-4
