"""u01: the assembly evidence view (centred float64 neutral view, float32 scoring copy, masks, depth keys, release).

Spec (docs/methods/assembly.md#u01 and the evidence module): an observed cell at a kept site has the centred value
L~(g) = (1 - eps) F(L)(g) / B + eps with B = q0 l0 + (1 - q0 - q2) l1 + q2 l2 (q the cell's cohort law, F the allele
misread projection); every other cell is exactly 1. The scoring view is the float32 copy, observed = observed & kept,
coded and dense inputs agree, depth keys are SHA256 of the little-endian int64 founder-visible total depth.
"""

import hashlib

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.evidence import (
    AssemblyEvidence,
    AssemblyEvidenceSource,
    depth_row_keys,
)
from haplotype_reconstruction.science.evidence.compact import encode_likelihoods

pytestmark = pytest.mark.method_unit("u01")

N, L = 7, 40


def _inputs(rng, *, kept_all=False):
    likelihoods = rng.dirichlet([0.7, 0.7, 0.7], size=(N, L))
    observed = rng.random((N, L)) < 0.7
    kept = np.ones(L, bool) if kept_all else rng.random(L) < 0.8
    loo = rng.dirichlet([2.0, 2.0, 2.0], size=(N, L))[:, :, [0, 2]].astype(np.float32)
    positions = np.arange(L, dtype=np.int64) * 7 + 100
    return positions, likelihoods, observed, kept, loo


def _misread(l, d):
    """F(L): each allele of the observed genotype flipped independently with probability d."""
    same, one, both = (1 - d) ** 2, d * (1 - d), d * d
    l0, l1, l2 = l[..., 0], l[..., 1], l[..., 2]
    return np.stack(
        (same * l0 + 2 * one * l1 + both * l2, one * (l0 + l2) + (same + both) * l1, both * l0 + 2 * one * l1 + same * l2),
        axis=-1,
    )


def _reference(likelihoods, observed, kept, loo, eps, misread):
    q0 = loo[..., 0].astype(np.float64)
    q2 = loo[..., 1].astype(np.float64)
    background = q0 * likelihoods[..., 0] + (1 - q0 - q2) * likelihoods[..., 1] + q2 * likelihoods[..., 2]
    value = (1 - eps) * _misread(likelihoods, misread) / background[..., None] + eps
    used = observed & kept[None, :]
    return np.where(used[..., None], value, 1.0), used


@pytest.mark.parametrize("misread", [0.0, 0.003])
@pytest.mark.parametrize("kept_all", [False, True])
def test_centred_views_match_the_documented_formula(rng, misread, kept_all):
    positions, likelihoods, observed, kept, loo = _inputs(rng, kept_all=kept_all)
    eps = 0.02
    view = AssemblyEvidence.from_likelihoods(
        positions, likelihoods, observed, kept, "id", cohort=None, loo=loo, outlier_rate=eps, allele_misread=misread
    )
    expected, used = _reference(likelihoods, observed, kept, loo, eps, misread)
    # rtol 1e-12: one division and a few products per cell, far above last-bit drift, far below any evidence scale.
    np.testing.assert_allclose(view.neutral, expected, rtol=1e-9, atol=0)
    assert view.neutral.dtype == np.float64 and view.scoring.dtype == np.float32
    # The scoring view is the float32 cast of the neutral view (exact by construction: one cast).
    assert np.array_equal(view.scoring, view.neutral.astype(np.float32))
    # Cells without evidence are exactly 1 (written as the literal, not computed).
    assert np.all(view.neutral[~used] == 1.0) and np.all(view.scoring[~used] == 1.0)
    assert np.array_equal(view.observed, used)
    assert np.array_equal(view.positions, positions) and np.array_equal(view.kept, kept)


def test_borrowed_observation_view_is_read_only_when_every_site_is_kept(rng):
    positions, likelihoods, observed, kept, loo = _inputs(rng, kept_all=True)
    view = AssemblyEvidence.from_likelihoods(positions, likelihoods, observed, kept, "id", cohort=None, loo=loo,
                                             outlier_rate=0.01)
    assert np.array_equal(view.observed, observed)
    assert not view.observed.flags.writeable
    with pytest.raises(ValueError):
        view.observed[0, 0] = not view.observed[0, 0]
    # the caller's own flags are untouched and still writable
    assert observed.flags.writeable


def test_coded_and_dense_inputs_give_the_same_views(rng):
    # GL depends only on the (ref, alt) depth pair, so the encoder chooses the coded layout for most samples.
    counts = rng.integers(0, 3, size=(N, 300, 2)).astype(np.int32)
    table = rng.dirichlet([1.0, 1.0, 1.0], size=(3, 3))
    dense = table[counts[..., 0], counts[..., 1]]

    def fill(samples, out, columns):
        out[...] = dense[samples][:, columns]

    coded = encode_likelihoods(counts, fill)
    assert not isinstance(coded, np.ndarray), "fixture must exercise the coded layout"
    observed = counts.sum(axis=2) > 0
    kept = rng.random(300) < 0.9
    loo = rng.dirichlet([2.0, 2.0, 2.0], size=(N, 300))[:, :, [0, 2]].astype(np.float32)
    positions = np.arange(300, dtype=np.int64)
    a = AssemblyEvidence.from_likelihoods(positions, coded, observed, kept, "id", counts=counts, cohort=None, loo=loo,
                                          outlier_rate=0.01, allele_misread=0.001)
    b = AssemblyEvidence.from_likelihoods(positions, dense, observed, kept, "id", counts=counts, cohort=None, loo=loo,
                                          outlier_rate=0.01, allele_misread=0.001)
    # The coded gather copies the exact float64 triples, so the same kernel sees the same numbers: equal views.
    np.testing.assert_allclose(a.neutral, b.neutral, rtol=1e-9, atol=0)
    np.testing.assert_allclose(a.scoring, b.scoring, rtol=1e-7, atol=0)
    assert np.array_equal(a.observed, b.observed)
    assert a.depth_keys == b.depth_keys


def test_depth_keys_hash_the_founder_visible_little_endian_total_depth(rng):
    counts = rng.integers(0, 5, size=(N, L, 2))
    observed = rng.random((N, L)) < 0.6
    kept = rng.random(L) < 0.7
    keys = depth_row_keys(counts, observed, kept)
    for sample in range(N):
        depth = counts[sample].sum(axis=1).astype("<i8")
        depth[~observed[sample] | ~kept] = 0
        assert keys[sample] == hashlib.sha256(depth.tobytes()).digest()


def test_depth_keys_ignore_hidden_cells_and_depend_only_on_content(rng):
    counts = rng.integers(0, 5, size=(N, L, 2))
    observed = rng.random((N, L)) < 0.6
    kept = rng.random(L) < 0.7
    keys = depth_row_keys(counts, observed, kept)
    changed = counts.copy()
    hidden = ~observed | ~kept[None, :]
    changed[hidden] += 7  # unobserved or non-discovery cells never enter a key
    assert depth_row_keys(changed, observed, kept) == keys
    # rows with equal visible depth have equal keys, whatever the sample's position
    order = rng.permutation(N)
    assert depth_row_keys(counts[order], observed[order], kept) == tuple(keys[i] for i in order)
    # more than one DEPTH_ROWS batch gives the same per-row keys as single-row calls
    big = np.repeat(counts, 6, axis=0)
    big_observed = np.repeat(observed, 6, axis=0)
    assert depth_row_keys(big, big_observed, kept) == tuple(k for k in keys for _ in range(6))


def test_released_neutral_view_refuses_founder_evidence_but_keeps_scoring(rng):
    positions, likelihoods, observed, kept, loo = _inputs(rng)
    raw = likelihoods.copy()
    source = AssemblyEvidenceSource(positions, likelihoods, observed, kept, "id", None, None, loo, 0.01)
    first, second = source(), source()
    scoring = first.scoring.copy()
    first.release_neutral()
    assert first.neutral is None
    with pytest.raises(ValueError):
        first.founder_evidence()
    assert np.array_equal(first.scoring, scoring) and first.observed.shape == (N, L)
    # Another consumer's view and the raw evidence are unaffected by that release.
    assert second.neutral is not None
    assert np.array_equal(second.founder_evidence().likelihoods, second.neutral)
    assert np.array_equal(likelihoods, raw)
    # each call builds its own arrays: no materialised view is shared between consumers
    assert not np.shares_memory(first.scoring, second.scoring)


@pytest.mark.parametrize("rate", [-0.1, 1.0])
def test_outlier_rate_outside_unit_interval_is_refused(rng, rate):
    positions, likelihoods, observed, kept, loo = _inputs(rng)
    with pytest.raises(ValueError):
        AssemblyEvidence.from_likelihoods(positions, likelihoods, observed, kept, "id", cohort=None, loo=loo,
                                          outlier_rate=rate)


def test_cohort_laws_of_the_wrong_shape_are_refused(rng):
    positions, likelihoods, observed, kept, loo = _inputs(rng)
    with pytest.raises(ValueError):
        AssemblyEvidence.from_likelihoods(positions, likelihoods, observed, kept, "id", cohort=None, loo=loo[:, :-1],
                                          outlier_rate=0.01)
