"""A proposal is checked by the actual read-state paths with the pre-relabel fit."""

from dataclasses import replace
from itertools import cycle

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import label_continuity, read_inputs, states
from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
from haplotype_reconstruction.science.shared.reads import no_survival
from tests.methods.painting import _builders as pb

pytestmark = pytest.mark.method_unit("pr17")


def _planted_inputs(foreign=.001):
    case = pb.continuity_case(448)
    dosage = pb.mosaic_dosage(case.haplotypes, case.labels)
    n = len(dosage)
    p = np.array([.01, .5, .99])
    alt = np.random.default_rng(448).binomial(6, p[dosage])
    counts = np.stack((6 - alt, alt), axis=2).astype(np.int32)
    gl = p ** alt[..., None] * (1-p) ** (6-alt[..., None])
    gl /= gl.sum(axis=2, keepdims=True)
    config = pb.config(read_classes=5, foreign_read_share=foreign)
    params = ReadStateParameters()
    builder = read_inputs.ReadEmissionBuilder(
        pb.builder(case.cohort), counts, case.positions,
        replace(no_survival(params), status="fitted", carry_bp=30_000.),
        np.full(n, .01), np.full(n, 6.), case.cohort, 1, params, foreign_read_share=foreign,
        confidence_correlation=.2, label_correlation=.3,
    )
    bins = states.build_bins(case.positions, pb.genetic_map(), config)
    model = pb.chain_model(np.full(bins.n_bins - 1, .01), .001, .5, 5, rate=4.)
    args = (case.panel, gl, np.ones_like(alt, bool), case.evidence_sites, config, pb.genetic_map())
    return case, builder, bins, model, args


@pytest.mark.parametrize("reverse", [False, True])
def test_planted_exchange_reduces_read_state_switches(reverse):
    case, builder, _, model, args = _planted_inputs()
    kwargs = dict(
        model=model, robustness_epsilon=.001, site_correlation=.1, batch_samples=8,
        reverse=reverse, emission_builder=builder,
    )
    panel, outcome = label_continuity.relabel_component(*args, **kwargs)
    assert outcome.accepted
    assert outcome.switches_before > outcome.switches_after
    assert builder.cache_statistics()["misses"] > 0
    np.testing.assert_array_equal(panel.inference, case.haplotypes)
    spans = []

    def measured(*items, **options):
        if options.get("parts") is None:
            assert options["path_only"]
            spans.append(items[3])
        return builder(*items, **options)

    measured.__wrapped__ = builder
    widths = cycle((1, 12, 2, 7))
    varied, alternative = label_continuity.relabel_component(
        *args, **dict(kwargs, emission_builder=measured, batch_samples=1), read_batch_size=lambda: next(widths),
    )
    assert spans[:4] == [slice(0, 1), slice(1, 13), slice(13, 15), slice(15, 20)]
    np.testing.assert_array_equal(varied.inference, panel.inference)
    np.testing.assert_array_equal(alternative.row_maps, outcome.row_maps)
    assert alternative.accepted and alternative.switches_after == outcome.switches_after
    assert alternative.switches_before == outcome.switches_before
    assert alternative.candidate_checks == outcome.candidate_checks
    assert len(outcome.moves) == len(alternative.moves)
    for want, got in zip(outcome.moves, alternative.moves, strict=True):
        # Score sums may differ by roundoff across sample batches. All winners,
        # losers, directions and accepted moves are discrete and must agree.
        assert got.score_gain_switches == pytest.approx(want.score_gain_switches, rel=1e-8, abs=1e-9)
        assert replace(got, score_gain_switches=want.score_gain_switches) == want


@pytest.mark.parametrize("foreign", [0., .001])
def test_continuity_only_builds_the_requested_strength(foreign):
    case, builder, bins, _, args = _planted_inputs(foreign)
    panel, gl, observed, sites, config, _ = args
    alphabet = states.build_states(panel.positions, panel.inference, panel.kept, panel.cohort_alt)
    inputs = (gl, observed, sites, slice(0, 8), alphabet.alt_probability(),
              alphabet.background_frequency, bins.starts, bins.stops, config)
    kwargs = dict(window_index=bins.window_index, site_correlation=.1, robustness_epsilon=.001)
    path, flags, info = builder(*inputs, **kwargs, path_only=True)
    full, all_flags, all_info = builder(*inputs, **kwargs)
    assert path.confidence is None and path.label is None
    assert full.confidence is not None and full.label is not None
    np.testing.assert_array_equal(flags, all_flags)
    np.testing.assert_array_equal(info, all_info)
    np.testing.assert_array_equal(path.bypass, full.bypass)
    for name in ("raw", "read", "read_log", "initial"):
        # The matrices are stored at single precision.
        np.testing.assert_allclose(getattr(path, name), getattr(full, name), rtol=1e-6, atol=1e-7)
