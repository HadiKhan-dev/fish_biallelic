"""Z05: the painting read state's dense route stays within O(K^3) and never starves the team (T2).

- ReadEmissions._dense compiles only at class width <= DENSE_MAX_WIDTH and within the batch's dense_limit; otherwise the
  site walk is kept (the same linear maps, equal to rounding: test_dense_walk_equals_the_site_walk in the 4.25 suite).
- stages.painting.compute._read_batches chooses the route with the batch: dense when its batch keeps at least
  1/DENSE_TEAM_FACTOR of the walk's batch, else the walk at full width, and sets the builder's dense_limit to match.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import read_decode, read_operator
from haplotype_reconstruction.science.painting.read_decode import DENSE_MAX_WIDTH, ReadEmissions
from haplotype_reconstruction.science.painting.read_inputs import ReadEmissionBuilder
from haplotype_reconstruction.stages.painting import compute


def _tape(named, sizes, samples=3, seed=11, fractional=False):
    rng = np.random.default_rng(seed + named)
    own, count = 5, sum(sizes)
    law = rng.dirichlet(np.ones(own), size=(count, samples))
    transition = 0.08 * law[:, :, None] + 0.92 * np.eye(own)[None, None]
    counts = rng.integers(0, 6, (samples, count, 2)).astype(float)
    observed = counts.sum(axis=-1) > 0
    gl = rng.dirichlet(np.ones(3), size=(samples, count))
    cohort = rng.dirichlet(np.ones(3), size=(samples, count))
    background = (gl * cohort).sum(axis=2)
    alt = np.vstack((rng.integers(0, 2, (named, count)), rng.random(count))).astype(float)
    alt[2:4] = alt[:2]                                    # copied labels: pairs share representatives
    if fractional:
        alt[0] = rng.random(count)                        # an uncalled named allele: no allele codes
    starts, stops = np.cumsum([0, *sizes[:-1]]), np.cumsum(sizes)
    depth = np.array([0.01, 0.04, 0.0])                   # the last sample bypasses the read state
    bypass = np.array([False, False, True])
    tape, entry, own_entry = read_operator.site_tape(
        (transition, law, rng.random((samples, count, 4, own))), observed, alt, gl, background, 0.01, starts, stops,
        counts, np.full(samples, 0.01), np.full(samples, 0.07), rng.uniform(0.5, 1.0, (samples, count)), depth,
        bypass,
    )
    return rng, tape, entry, own_entry


def _emissions(named, dense_limit=read_decode.DENSE_READ_BYTES):
    """A minimal foreign-axis batch: the structured operator of a real site tape (bins of 6, 9 and 7 sites)."""
    rng, tape, entry, _ = _tape(named, (6, 9, 7))
    samples, bins = entry.shape[0], len(tape[0])
    weight = rng.uniform(0.3, 1.0, (samples, bins))
    _, _, operator, _ = ReadEmissionBuilder._structured(None, tape, entry, weight, with_shift=True)
    pairs = len(operator[0][2])
    return ReadEmissions(np.zeros((samples, 1, bins)), np.zeros((samples, pairs, bins, 5, 5), dtype=np.float32),
                         np.zeros((samples, pairs, bins)), entry, 1, operator=operator, dense_limit=dense_limit)


def test_dense_compiles_at_small_width_and_matches_its_estimate():
    batch = _emissions(5)
    width = batch.operator[2].shape[1]
    assert width <= DENSE_MAX_WIDTH
    estimate = batch.estimated_dense_bytes
    assert estimate > 0
    assert batch._dense is not None
    assert batch.dense_bytes <= estimate


def test_dense_limit_zero_keeps_the_walk():
    batch = _emissions(5, dense_limit=0)
    assert batch.estimated_dense_bytes == 0
    assert batch._dense is None
    read, read_log, *_ = batch.dense_chain_inputs()
    assert read is batch._read  # the walk route's storage, unchanged (an unchanged copy: identity by construction)


def test_dense_is_never_compiled_above_the_width_cap():
    """At class width above DENSE_MAX_WIDTH (O(K^4) dense matrices per bin) the walk is kept whatever the limit."""
    batch = _emissions(20, dense_limit=1 << 62)
    assert batch.operator[2].shape[1] > DENSE_MAX_WIDTH
    assert batch.estimated_dense_bytes == 0
    assert batch._dense is None


def test_views_carry_the_dense_limit():
    batch = _emissions(5, dense_limit=0)
    assert batch.path_only().dense_limit == 0
    assert batch.with_raw(batch.raw.copy()).dense_limit == 0


class _Builder:
    """The batch-model surface _read_batches reads (bytes per sample), with a settable dense_limit."""

    def __init__(self, dense_sample, minor=1):
        self.minor = minor
        self.cache_bytes = 0
        self.dense_limit = read_decode.DENSE_READ_BYTES
        self._dense = dense_sample

    def cache_statistics(self):
        return {"bytes": 0}

    def fit_bytes(self, selected, labels, count):
        return 1 << 20

    def sample_bytes(self, selected, labels, count, extra, search=True):
        return 1 << 20

    def dense_sample_bytes(self, labels, count):
        return self._dense


def _plan(monkeypatch, labels, dense_sample, headroom, samples=112, requested=112):
    monkeypatch.setattr(compute, "_read_headroom", lambda requested: headroom)
    monkeypatch.setattr(compute, "_decoder_bytes", lambda states, count: 1 << 20)
    monkeypatch.setattr(compute, "READ_TABLE_CACHE_BYTES", 0)
    builder = _Builder(dense_sample)
    states, bins = SimpleNamespace(n_states=labels), SimpleNamespace(n_bins=100)
    result = compute._read_batches(builder, np.arange(50), states, bins, samples, requested, 0, 0)
    return builder, result


def test_dense_route_at_full_team_when_memory_allows(monkeypatch):
    builder, (fit_batch, decode_batch, _, _, _, dense_budget) = _plan(monkeypatch, 7, 64 << 20, 1 << 40)
    assert fit_batch == decode_batch == 112
    assert dense_budget > 0 and builder.dense_limit == 112 * (64 << 20)


def test_walk_above_the_width_cap_at_full_team(monkeypatch):
    builder, (fit_batch, _, _, _, _, dense_budget) = _plan(monkeypatch, 30, 64 << 20, 1 << 40)
    assert fit_batch == 112
    assert dense_budget == 0 and builder.dense_limit == 0


def test_walk_when_dense_memory_would_starve_the_team(monkeypatch):
    """Headroom for the full team on the walk but under a quarter of it with dense bytes: the walk at full width."""
    builder, (fit_batch, _, _, _, _, dense_budget) = _plan(monkeypatch, 7, 8 << 30, 120 * (8 << 20))
    assert fit_batch == 112
    assert dense_budget == 0 and builder.dense_limit == 0


def test_dense_kept_when_its_batch_is_at_least_a_quarter_of_the_walks(monkeypatch):
    # Walk: 112 samples at ~3 MiB each; dense adds 30 MiB per sample: about 40 dense samples fit (>= 112 / 4).
    builder, (fit_batch, decode_batch, _, _, _, dense_budget) = _plan(monkeypatch, 7, 30 << 20, 1300 << 20)
    assert 28 <= min(fit_batch, decode_batch) < 112
    assert dense_budget > 0 and builder.dense_limit == max(fit_batch, decode_batch) * (30 << 20)


def _read_component(n_samples=12, n_founders=3, n_sites=160, seed=7):
    """A small read-state component with the foreign axis (each held batch carries a site tape, so it can compile
    ReadEmissions._dense): (panel, likelihoods, observed, builder, config)."""
    from functools import partial

    from haplotype_reconstruction.science.painting.emissions import tempered_emissions
    from haplotype_reconstruction.science.painting.read_inputs import split_minor
    from haplotype_reconstruction.science.shared.reads import ReadSurvival
    from tests.methods.painting import _builders as B

    rng = np.random.default_rng(seed)
    haplotypes = rng.integers(0, 2, size=(n_founders, n_sites))
    dosage = B.mosaic_dosage(haplotypes, B.random_labels(rng, n_samples, n_founders, n_sites))
    depth = rng.poisson(3.0, size=dosage.shape)
    error = B.READ_ERROR
    alt = rng.binomial(depth, np.array([error, 0.5, 1 - error])[dosage])
    q = np.array([error, 0.5, 1 - error])[None, None, :]
    logs = alt[..., None] * np.log(q) + (depth - alt)[..., None] * np.log1p(-q)
    gl = np.exp(logs - logs.max(axis=2, keepdims=True))
    gl /= gl.sum(axis=2, keepdims=True)
    observed = depth > 0
    gl[~observed] = 1.0 / 3.0
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 150      # ~200 bp reads span neighbouring sites
    config = B.config(snps_per_bin=10, reference_snps_per_bin=20)
    cohort = B.flat_cohort(n_samples, n_sites)
    survival = ReadSurvival(np.array([200.0]), np.array([1.0 / 200]), 0.0, "fitted")
    builder = ReadEmissionBuilder(
        partial(tempered_emissions, cohort=cohort), np.stack((depth - alt, alt), axis=2), positions, survival,
        np.full(n_samples, error), np.full(n_samples, 1.5), cohort, split_minor(config.read_classes),
        config.read_state, foreign_read_share=0.05,
    )
    panel = B.make_panel(haplotypes.astype(np.int8), positions=positions)
    return panel, gl, observed, builder, config


def test_fit_never_recompiles_the_batches_its_dense_budget_keeps(monkeypatch):
    """Z07: with held batches whose dense matrices do not all fit dense_budget_bytes, the copying-model fit decides
    once, before its EM updates, which batches keep their dense matrices (in span order, within the budget less one
    batch) and never evicts them; each other batch compiles its matrices for each update and releases them after use,
    so the live dense bytes stay within the budget. Every batch stays on the dense route: the fit equals the
    ample-budget fit. (The 4.26 RC4 fit evicted every other batch whenever the next did not fit, recompiling all
    batches at every update.)"""
    from haplotype_reconstruction.science.painting import fidelity
    from haplotype_reconstruction.science.painting.run import component_model
    from haplotype_reconstruction.science.painting.states import build_bins, build_states
    from tests.methods.painting import _builders as B

    panel, gl, observed, builder, config = _read_component()
    batch = 4                                                           # three held batches of 4 samples
    passes, compiles, seen, live = [0], [], [], []
    walk, estimate = read_decode.dense_walk, fidelity.estimate_chain

    def counted_walk(tape, exponent):
        # the batch (by its site tape) and the update of every compilation, and the dense bytes live once it is built
        index = next(k for k, held in enumerate(seen) if held.operator[0] is tape)
        compiles.append((passes[0] - 1, index))
        result = walk(tape, exponent)
        live.append(sum(held.dense_bytes for held in seen) + result[0].nbytes + result[1].nbytes)
        return result

    def counted_estimate(raw_batches, *args, **kwargs):
        def source():
            passes[0] += 1
            for item in raw_batches():
                if all(item[0] is not held for held in seen):
                    seen.append(item[0])
                yield item
        return estimate(source, *args, **kwargs)

    monkeypatch.setattr(read_decode, "dense_walk", counted_walk)
    monkeypatch.setattr(fidelity, "estimate_chain", counted_estimate)

    def fit(budget):
        passes[0] = 0
        compiles.clear()
        seen.clear()
        live.clear()
        return component_model(
            panel, gl, observed, np.arange(gl.shape[1]), config, B.genetic_map(), robustness_epsilon=0.01,
            site_correlation=0.1, batch_samples=batch, cache_emissions=True, emission_builder=builder,
            final_likelihood=True, fit_workspace_bytes=0, dense_budget_bytes=budget,
        )

    states = build_states(panel.positions, panel.inference, panel.kept)
    bins = build_bins(states.positions, config.snps_per_bin, config.reference_snps_per_bin)
    batch_dense = batch * builder.dense_sample_bytes(states.n_states, bins.n_bins)
    assert batch_dense > 0
    ample = fit(None)
    assert sorted(compiles) == [(0, 0), (0, 1), (0, 2)]          # every batch compiled once, in the first update
    budget = int(2.5 * batch_dense)                              # room for one kept batch and one working batch
    tight = fit(budget)
    n_passes = config.estimation_iterations + 1                  # the EM updates and the final likelihood pass
    assert passes[0] == n_passes and len(seen) == 3
    assert [index for _, index in compiles].count(0) == 1        # the kept batch: compiled once, never evicted
    assert sorted(compiles) == sorted([(0, 0)] + [(p, k) for p in range(n_passes) for k in (1, 2)])
    assert max(live) <= budget                                   # the kept batch and at most one working batch
    # Every batch takes the dense route in both fits, so they run the same arithmetic; 1e-9 relative is far above any
    # rounding drift and far below a meaningful change in the fit.
    for got, reference in (
        (tight.rate, ample.rate), (tight.entry, ample.entry), (tight.exit, ample.exit),
        (tight.fitted_log_likelihood, ample.fitted_log_likelihood),
    ):
        np.testing.assert_allclose(got, reference, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(tight.fitted_sample_log_likelihood, ample.fitted_sample_log_likelihood,
                               rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(np.asarray(tight.trajectory), np.asarray(ample.trajectory), rtol=1e-9, atol=1e-10)
