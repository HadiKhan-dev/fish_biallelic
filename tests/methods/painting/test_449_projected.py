"""Unified painting through the real planner, both strengths, panel exchange and restart."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import emissions
from haplotype_reconstruction.science.painting.read_inputs import ReadEmissionBuilder
from haplotype_reconstruction.science.shared.reads import no_survival
from haplotype_reconstruction.stages.painting import compute
from tests.methods.painting import _builders as pb

pytestmark = pytest.mark.method_unit("pr14")


def test_window_design_interpolates_using_survival_at_fixed_observations():
    carry = np.array([0., 125., 499., 500., 501., 2_000., 30_000.])
    sites = np.arange(20) * 100
    observed = np.ones((len(carry), len(sites)), dtype=bool)
    observed[:, 2] = False
    starts = np.arange(0, 20, 5)
    windows = np.repeat(np.arange(2), 2)
    design = emissions.window_design(sites, observed, starts, starts + 5, windows, carry)
    weight = np.r_[0., np.exp(-500. / carry[1:])]
    # Independent dense sum of all ordered marker pairs. Rounding in the two scans is immaterial.
    np.testing.assert_allclose(design.weight, weight, rtol=1e-9, atol=1e-10)
    for group in (0, 1):
        x = sites[(np.arange(20) // 10 == group) & observed[0]]
        distance = np.abs(x[:, None] - x[None, :])
        kernel = np.exp(-distance[None, :, :] / carry[1:, None, None])
        effective = np.r_[len(x), len(x)**2 / kernel.sum(axis=(1, 2))]
        for corr in (0., 3 / 99, 7 / 99):
            ordinary = 1 + (len(x) - 1) * corr
            floor = np.sqrt(1 + 99 * corr)
            mixed = weight * np.minimum(ordinary, np.maximum(1 + (effective - 1) * corr, floor))
            expected = (1 - weight) * ordinary + mixed
            np.testing.assert_allclose(design.divisor(corr)[:, 2 * group], expected, rtol=1e-9, atol=1e-10)


def _case():
    data = pb.continuity_case(448, n_samples=20)
    dosage = pb.mosaic_dosage(data.haplotypes, data.labels)
    p = np.array([.01, .5, .99])
    alt = np.random.default_rng(448).binomial(6, p[dosage])
    counts = np.stack((6 - alt, alt), axis=2).astype(np.int32)
    gl = p ** alt[..., None] * (1 - p) ** (6 - alt[..., None])
    gl /= gl.sum(axis=2, keepdims=True)
    evidence = pb.evidence(gl, np.ones_like(alt, bool), data.cohort)
    config = pb.config(read_classes=5, foreign_read_share=.001, estimation_iterations=2)
    law = no_survival(config.read_state)
    libraries = [law, replace(law, status="fitted", carry_bp=30_000.)]

    def build():
        return ReadEmissionBuilder(
            pb.builder(data.cohort), counts, data.positions, law, np.full(20, .01), np.full(20, 3.),
            data.cohort, 1, config.read_state, library=np.arange(20) % 2, survivals=libraries,
            confidence_correlation=7 / 99, foreign_read_share=.001, unit_batches=True,
        )

    def paint(batch, progress=None, *, grid=False, lean=False, follow_task=False, continuity=None):
        return compute.paint_chromosome(
            (data.panel,), evidence, replace(config, reference_grid=grid), pb.genetic_map(),
            batch_samples=batch, reverse=False, reference_only=lean, follow_task=follow_task, label_continuity=continuity,
            emission_builder=build(), progress=progress, site_correlation=3 / 99,
            confidence_correlation=7 / 99, copy_mass=.01, robustness_epsilon=.001,
        )

    return paint


def test_projected_exchange_and_partial_resume_with_different_tiling(monkeypatch):
    paint = _case()
    records = {}
    progress = SimpleNamespace(load=records.get, save=records.__setitem__)
    reference = paint(8, progress)
    assert reference.label_continuity[0].accepted
    assert "c0/relabelled_model" in records
    # Restore just the pre-exchange fit, or one block of 16 samples and the fits.
    resumed = paint(3, SimpleNamespace(load={"c0/model": records["c0/model"]}.get, save=lambda *_: None))
    del records["c0/decode/16"]
    partial = paint(4, progress)
    # Force the streaming path on the same problem without a change in scientific settings.
    monkeypatch.setattr(compute, "_compute_headroom", lambda *a, **kw: (0, 8))
    streaming = paint(8)
    expected, = reference.components
    assert expected.packed_emissions is None  # projected scores cannot serve as phase marker likelihoods
    for product in (resumed, partial, streaming):
        actual, = product.components
        assert product.label_continuity[0].accepted
        np.testing.assert_array_equal(actual.panel.rows, expected.panel.rows)
        for field in ("paths", "classes", "status", "published_status", "switch_counts", "direct", "pair_states"):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field), err_msg=field)
        # Posteriors are stored as float32 and can differ by a few ulps after fitting.
        for field in ("genotype_laws", "pair_masses"):
            np.testing.assert_allclose(getattr(actual, field), getattr(expected, field), rtol=1e-6, atol=1e-7)


def test_replan_charges_virtual_depth_slab_against_remaining_ram():
    # A depth slot is allocated before its class pages are filled. A previous lease and its
    # virtual allocation cannot exempt all those pages from a smaller live memory grant.
    reads = SimpleNamespace(minor=1, cache_statistics=lambda: dict(bytes=0, table_bytes=1 << 30))
    builder = SimpleNamespace(
        reads=reads, used_bytes=0, parts_limit=1 << 30, fixed_panel=False, sample_bytes=lambda *args: 1 << 20,
    )
    states = SimpleNamespace(n_states=5, n_sites=400, anchored=np.ones(4, bool))
    limit = 64 << 20
    plan = compute._size_projected_batches(
        builder, np.arange(400), states, SimpleNamespace(n_bins=20), 40, 8, 1, 1 << 30, limit, apply_limits=True,
    )
    assert 0 < reads.table_cache_bytes < limit
    assert reads.table_cache_bytes + plan[0] * (1 << 20) <= plan[-1] <= limit


def test_reference_omits_auxiliary_outputs_without_moving_evidence_or_resume():
    paint = _case()
    saved = {}
    progress = SimpleNamespace(load=saved.get, save=saved.__setitem__)
    reference = paint(5, grid=True).components[0]
    lean = paint(5, progress, grid=True, lean=True).components[0]
    assert reference.genotype_laws is not None and reference.pair_masses is not None
    assert "genotype_laws" not in saved["c0/decode/0"]
    assert "pair_masses" not in saved["c0/decode/0"]
    del saved["c0/decode/16"]
    restored = paint(3, progress, grid=True, lean=True).components[0]
    for result in (lean, restored):
        assert result.pair_masses is result.pair_states is result.genotype_laws is None
        for field in ("paths", "classes", "labels", "status", "published_status", "switch_counts", "direct"):
            np.testing.assert_array_equal(getattr(result, field), getattr(reference, field), err_msg=field)

def test_grant_changes_between_both_fits_and_release_do_not_repeat_the_pilot(monkeypatch):
    from haplotype_reconstruction.science.painting import label_continuity, projected
    from tests.methods.painting.test_448_painting_schedule import _fake_admission

    paint = _case()
    # As in repaint, the reference panel already carries the chosen row mapping.
    options = dict(grid=True, lean=True, continuity=(label_continuity._outcome("no_move"),))
    reference = paint(8, **options).components[0]
    # Initial admission, start of first fit, changed grant and its fresh lease
    # for confidence, followed by another change and lease for decoding.
    grants = (8, 8, 16, 16, 7, 7)
    reservations, measured_grants = _fake_admission(monkeypatch, grants)
    pilot = projected.coherent_likelihood
    calls = []

    def record(tape, initial, raw, *args):
        calls.append(len(raw))
        return pilot(tape, initial, raw, *args)

    monkeypatch.setattr(projected, "coherent_likelihood", record)
    changed = paint(8, follow_task=True, **options).components[0]
    assert tuple(measured_grants) == grants and not reservations
    assert calls == [8, 8, 4]
    for field in ("paths", "classes", "status", "published_status", "switch_counts", "direct"):
        np.testing.assert_array_equal(getattr(changed, field), getattr(reference, field))
    # The full observation order is unchanged, up to rounding in the fitted probabilities.
    np.testing.assert_allclose(changed.transitions.reset, reference.transitions.reset, rtol=1e-9, atol=1e-10)

@pytest.mark.parametrize("fixed,all_scores", [(True, True), (True, False), (False, True)])
def test_read_parts_retained_only_for_panel_trials_or_incomplete_coverage(monkeypatch, fixed, all_scores):
    reads = SimpleNamespace(minor=1, cache_statistics=lambda: dict(bytes=0, table_bytes=0))
    builder = SimpleNamespace(
        reads=reads, used_bytes=0, parts_limit=1 << 30, fixed_panel=fixed, sample_bytes=lambda *args: 1 << 20,
    )
    full = 40 * compute.cache_row_bytes(400, 5, 20)
    monkeypatch.setattr(compute, "PILOT_CACHE_BYTES", full if all_scores else full - 1)
    compute._size_projected_batches(
        builder, np.arange(400), SimpleNamespace(n_states=5, n_sites=400, anchored=np.ones(4, bool)),
        SimpleNamespace(n_bins=20), 40, 8, 1, 1 << 30, 4 << 30, apply_limits=True,
    )
    assert (reads.cache_bytes == 0) == (fixed and all_scores)
