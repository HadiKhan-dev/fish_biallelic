"""Changing sample batches must preserve projected scores and rebuild only the missing samples."""

from dataclasses import replace

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import projected
from haplotype_reconstruction.science.painting.read_inputs import ReadEmissionBuilder
from haplotype_reconstruction.science.shared.reads import no_survival
from tests.methods.painting import _builders as pb

pytestmark = pytest.mark.method_unit("pr14")


def _case(monkeypatch, *, deep=0, corrected_rows=()):
    n = 20
    case = pb.simulated_component(449, n_samples=n, n_sites=40, spacing=125)
    dosage = pb.mosaic_dosage(case.haplotypes, case.labels)
    rng = np.random.default_rng(449)
    p = np.array([.01, .5, .99])
    depth = rng.poisson(3, size=dosage.shape)
    depth[:deep] = 60
    alt = rng.binomial(depth, p[dosage])
    counts = np.stack((depth - alt, alt), axis=2).astype(np.int32)
    gl = p ** alt[..., None] * (1 - p) ** (depth - alt)[..., None]
    gl /= gl.sum(axis=2, keepdims=True)
    observed = depth > 0
    config = pb.config(read_classes=5, foreign_read_share=.001)
    law = no_survival(config.read_state)
    libraries = [law, replace(law, status="fitted", carry_bp=3_000.)]

    def build():
        reads = ReadEmissionBuilder(
            pb.builder(case.cohort), counts, case.positions, law, np.full(n, .01), depth.mean(axis=1),
            case.cohort, 1, config.read_state, library=np.arange(n) % 2, survivals=libraries,
            corrected_rows=corrected_rows, foreign_read_share=.001, unit_batches=True,
        )
        return projected.ProjectedBuilder(reads, pb.genetic_map(), .01, 3 / 99)

    # A resident component starts after contig marker zero and only some of its markers are selected.
    sites = np.flatnonzero(np.arange(len(case.positions)) % 5 != 0)
    columns = np.arange(1, len(case.positions))
    source = gl, observed, sites
    resident = gl[:, 1:].copy(), observed[:, 1:].copy(), sites - 1
    panel = case.panel.alt_probability[:, sites].copy()
    background = np.full(len(sites), .5)
    starts = np.arange(0, len(sites), 4)
    windows = np.arange(len(starts)) // 2
    control, cached = build(), build()
    cached.cache_bytes = 1 << 20
    base = cached.reads.base
    pilot = projected.coherent_likelihood

    def check(start, stop, missing, *, strength=3 / 99, local=False, pilot_rows=None):
        rows = []
        calls = []

        def track_base(values, seen, indices, samples, *args, **kwargs):
            rows.extend(range(*samples.indices(n)))
            return base(values, seen, indices, samples, *args, **kwargs)

        def track_pilot(tape, initial, raw, *args):
            calls.append(len(raw))
            return pilot(tape, initial, raw, *args)

        args = slice(start, stop), panel, background, starts, starts + 4, config
        kwargs = dict(robustness_epsilon=.001, site_correlation=strength, window_index=windows)
        expected = control(*source, *args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(cached.reads, "base", track_base)
            patch.setattr(projected, "coherent_likelihood", track_pilot)
            inputs = resident if local else source
            actual = cached(*inputs, *args, **kwargs, columns=columns if local else None)
        # The same per-row likelihood can be evaluated in a different batch. Allow ordinary float64 drift.
        np.testing.assert_allclose(actual[0], expected[0], rtol=1e-9, atol=1e-10)
        np.testing.assert_array_equal(actual[1], expected[1])
        np.testing.assert_array_equal(actual[2], expected[2])
        assert rows == list(missing)
        assert sum(calls) == (len(rows) if pilot_rows is None else pilot_rows)
        assert cached.used_bytes <= cached.cache_bytes
        return actual[0]

    return cached, check, panel


def test_wider_and_shifted_batches_reuse_source_scores_at_confidence_strength(monkeypatch):
    cached, check, _ = _case(monkeypatch)
    left = check(0, 8, range(8))
    check(8, 16, range(8, 16))
    used = cached.used_bytes
    confidence = check(0, 16, (), strength=7 / 99, local=True)
    assert np.max(np.abs(left - confidence[:8])) > .01
    check(0, 8, (), strength=7 / 99)
    assert cached.used_bytes == used
    check(4, 20, range(16, 20), local=True)
    check(0, 20, ())


def test_narrower_batches_reuse_resident_scores_until_panel_exchange(monkeypatch):
    cached, check, panel = _case(monkeypatch)
    before = check(0, 16, range(16), local=True)
    check(8, 16, ())
    check(0, 8, ())
    # A continuity trial exchanges two rows after an atomic boundary. Shapes and sample IDs stay fixed.
    panel[:2, 16:] = panel[[1, 0], 16:]
    after = check(0, 8, range(8))
    assert np.max(np.abs(before[:8] - after)) > .01
    check(0, 8, (), local=True)
    cached.clear()
    assert cached.used_bytes == 0
    check(0, 8, range(8))


def test_fill_holes_inside_a_shifted_batch(monkeypatch):
    _, check, _ = _case(monkeypatch)
    check(4, 8, range(4, 8))
    check(11, 14, range(11, 14), local=True)
    check(2, 16, [2, 3, 8, 9, 10, 14, 15], strength=7 / 99)
    check(2, 16, (), local=True)


@pytest.mark.parametrize("capacity", [0, 5])
def test_cache_admits_only_whole_rows_and_can_grow_after_a_replan(monkeypatch, capacity):
    cached, check, panel = _case(monkeypatch)
    cost = projected.cache_row_bytes(panel.shape[1], len(panel) + 1, 8)
    cached.cache_bytes = capacity * cost + (cost - 1 if capacity else 0)
    check(0, 8, range(8))
    assert cached.used_bytes == capacity * cost
    check(0, 16, range(capacity, 16), strength=7 / 99)
    assert cached.used_bytes == capacity * cost
    cached.cache_bytes = 16 * cost
    check(0, 16, range(capacity, 16), local=True)
    assert cached.used_bytes == 16 * cost
    check(3, 14, ())


def test_mixed_and_all_bypassed_batches_are_interchangeable(monkeypatch):
    # v4.52.0 D08-07: deep rows bypass only when foreign_depth == 0 (e.g. corrected rows); keep foreign_read_share > 0
    # on uncorrected rows 8..19 so mixed and all-bypassed batches remain exercised.
    cached, check, _ = _case(monkeypatch, deep=8, corrected_rows=tuple(range(8)))
    check(0, 8, range(8), pilot_rows=0)
    check(0, 16, range(8, 16))
    cached.clear()
    check(0, 16, range(16))
    check(0, 8, (), strength=7 / 99)
    check(4, 12, ())
    cached.clear()
    check(8, 16, range(8, 16))
    check(0, 16, range(8), pilot_rows=0)
