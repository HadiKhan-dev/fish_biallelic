"""Refit on fixed painted labels with independent likelihood and record checks."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.refit import ComponentRefit, FounderRefit
from haplotype_reconstruction.science.refit.parameters import (
    GAIN_BIN_WIDTH,
    GAIN_LIMIT,
    REFIT_TIE_QUANTUM,
    REFIT_TIE_QUANTUM_PER_CARRIER,
    RefitParameters,
)
from haplotype_reconstruction.science.refit.refit import (
    _decision_order,
    _stable_argsort,
    refit_alleles,
    withhold_unidentified,
)
from haplotype_reconstruction.science.refit.run import run_priors, summary
from haplotype_reconstruction.stages.refit import records
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.protocol import CheckpointMismatch


def fit(calls, tracks, likelihoods, observed, sites, *, penalty=2.0, min_supporters=2, reverse=False, masses=None):
    # Match production Evidence records (read-only buffers) so refit_alleles hits declared cached overloads.
    gl = np.ascontiguousarray(likelihoods, dtype=np.float64)
    gl.flags.writeable = False
    obs = np.ascontiguousarray(observed, dtype=bool)
    obs.flags.writeable = False
    # masses: float64 [N, L] each carrier's posterior mass of its row, the same on both tracks and for the pair.
    weights = {} if masses is None else dict(mass_first=masses, mass_second=masses, pair_mass=masses)
    return refit_alleles(
        calls, tracks[:, 0], tracks[:, 1], gl, obs, sites,
        thresholds=np.array([np.inf] + [penalty] * 6),
        cohort_alt=np.full(gl.shape[1], 0.5),
        coordinate_sweeps=3, min_supporters=min_supporters, reverse=reverse, **weights,
    )


@pytest.mark.method_unit("fr01")
def test_site_refit_scores_only_observed_cells_with_released_labels_on_the_mapped_axis():
    calls = np.array([[0, 0]], dtype=np.int8)
    tracks = np.zeros((4, 2, 2), dtype=np.int16)
    tracks[3, 1] = -1
    likelihoods = np.tile([[0.9, 0.05, 0.05], [0.05, 0.05, 0.9]], (4, 1, 1))
    # A third sample has a missing site; the fourth lacks one released painted homologue.
    observed = np.array([[False, True], [False, True], [False, False], [False, True]])
    alleles, gain, guard, classes, _ = fit(calls, tracks, likelihoods, observed, [1, 0])
    assert_array_equal(alleles, [[1, 0]])
    assert_array_equal(classes, [[1, -1]])  # The repaired cell has exactly two scoring carriers.
    # A gain of about six nats, allowing last-bit differences in the two log sums.
    assert_allclose(gain, [[2 * np.log(18), 0.0]], rtol=1e-9, atol=1e-10)
    assert not guard.any()
    assert_array_equal(calls, [[0, 0]])


@pytest.mark.method_unit("fr02")
@pytest.mark.parametrize(
    ("penalty", "min_supporters", "want", "refused"),
    [(2.0, 2, 1, 0), (9.0, 2, 0, 0), (2.0, 4, 0, 1)],
)
def test_departures_require_both_a_net_gain_and_own_row_support(penalty, min_supporters, want, refused):
    calls = np.array([[0]], dtype=np.int8)
    tracks = np.zeros((3, 2, 1), dtype=np.int16)
    likelihoods = np.tile([0.05, 0.05, 0.9], (3, 1, 1))
    alleles, _, guard, _, residual = fit(
        calls, tracks, likelihoods, np.ones((3, 1), dtype=bool), [0],
        penalty=penalty, min_supporters=min_supporters,
    )
    assert_array_equal(alleles, [[want]])
    assert not guard[0]
    assert_array_equal(residual[:, 0], [0, refused, 0])


@pytest.mark.method_unit("fr02")
@pytest.mark.parametrize("swap_alleles", [False, True])
def test_calls_the_refit_cannot_identify_are_published_unknown(swap_alleles):
    """Three samples painted homozygous for the one row; their reads support every call. Site 0 has three scoring
    carriers (a class prior: decided, kept), site 1 one (scored without a prior: not identified, published unknown),
    site 2 none (no observed sample: not scored, keeps its call for the export's carrier rule), site 3 is unknown and
    filled by two carriers. Swapping REF and ALT (calls and dosages reversed) swaps the published alleles and
    withholds the same cell."""
    calls = np.array([[0, 1, 0, -1]], dtype=np.int8)
    tracks = np.zeros((3, 2, 4), dtype=np.int16)
    likelihoods = np.tile(np.array([[0.9, 0.05, 0.05], [0.05, 0.05, 0.9], [0.9, 0.05, 0.05], [0.05, 0.05, 0.9]]),
                          (3, 1, 1))
    observed = np.array([[True, True, False, True], [True, False, False, True], [True, False, False, False]])
    if swap_alleles:
        calls = np.where(calls >= 0, 1 - calls, -1).astype(np.int8)
        likelihoods = likelihoods[..., ::-1]
    thresholds = np.array([np.inf] + [2.0] * 6)
    alleles, _, _, classes, _ = fit(calls, tracks, likelihoods, observed, [0, 1, 2, 3])
    want = np.array([[0, 1, 0, 1]], dtype=np.int8)
    if swap_alleles:
        want = 1 - want
    assert_array_equal(alleles, want)  # the refit itself keeps the unidentified calls (the inference panel's)
    assert_array_equal(classes, [[2, 0, -1, 1]])
    published = withhold_unidentified(alleles, classes, thresholds)
    assert published.dtype == np.int8
    assert_array_equal(published, [[want[0, 0], -1, want[0, 2], want[0, 3]]])
    assert_array_equal(alleles, want)  # inputs are not changed


@pytest.mark.method_unit("fr02")
def test_masses_of_one_give_the_integer_refit_exactly():
    """Posterior carriers (4.36): carriers of mass 1 are the integer counts of the certain-carrier refit, every output
    equal (exact: the same counts reach the same integer decisions, and the gains are the same sums)."""
    rng = np.random.default_rng(5)
    n, rows, sites = 12, 4, 30
    calls = rng.integers(0, 2, (rows, sites)).astype(np.int8)
    tracks = rng.integers(0, rows, (n, 2, sites)).astype(np.int16)
    tracks[rng.random((n, 2, sites)) < 0.1] = -1
    likelihoods = rng.dirichlet([1.0, 1.0, 1.0], size=(n, sites))
    observed = rng.random((n, sites)) < 0.8
    plain = fit(calls, tracks, likelihoods, observed, np.arange(sites))
    ones = fit(calls, tracks, likelihoods, observed, np.arange(sites), masses=np.ones((n, sites)))
    for got, want in zip(ones, plain, strict=True):
        assert_array_equal(got, want)


@pytest.mark.method_unit("fr02")
@pytest.mark.parametrize(("second_mass", "carrier_class"), [(0.3, 0), (0.7, 1)])
def test_a_doubtful_second_carrier_does_not_make_a_lone_carrier_a_pair(second_mass, carrier_class):
    """The identification rule in posterior form: the carrier class counts the expected carriers sum_i m_i rounded to
    the nearest integer. One sure carrier and one of mass 0.3 (expected 1.3) is one carrier, class 0: the call never
    departs (a wrong allele and a sample that does not carry the row are the same observation); with mass 0.7
    (expected 1.7) they are two, class 1, and the cell is decided."""
    calls = np.array([[0]], dtype=np.int8)
    tracks = np.zeros((3, 2, 1), dtype=np.int16)
    likelihoods = np.tile([0.05, 0.05, 0.9], (3, 1, 1))
    masses = np.array([[1.0], [second_mass], [0.0]])
    alleles, _, _, classes, _ = fit(calls, tracks, likelihoods, np.ones((3, 1), dtype=bool), [0], penalty=0.5,
                                    masses=masses)
    assert_array_equal(classes, [[carrier_class]])
    if carrier_class == 0:
        assert_array_equal(alleles, [[0]])            # the lone carrier's call stays
    else:
        assert_array_equal(alleles, [[1]])            # two carriers both favour the alternative


@pytest.mark.method_unit("fr03")
@pytest.mark.parametrize("large_carrier_class", [False, True])
def test_carrier_scaled_ties_change_order_under_reversal_without_changing_membership(large_carrier_class):
    values = 1 + np.array([0.0, 6 * REFIT_TIE_QUANTUM_PER_CARRIER])
    carriers = np.array([8, 2] if large_carrier_class else [2, 2], dtype=np.int64)
    forward_classes = np.empty(2, dtype=np.int64)
    reverse_classes = np.empty_like(forward_classes)
    forward = _decision_order(values, carriers, 2, False, forward_classes)
    reverse = _decision_order(values, carriers, 2, True, reverse_classes)
    assert_array_equal(forward, [0, 1] if large_carrier_class else [1, 0])
    assert_array_equal(reverse, [1, 0])
    assert_array_equal(forward_classes, [0, 0] if large_carrier_class else [1, 0])
    assert_array_equal(reverse_classes, forward_classes)


@pytest.mark.method_unit("fr03")
def test_wide_classes_retain_value_order_and_radix_sort_keeps_equal_keys_stable(rng):
    # v4.52.0 D08-20: leader-anchored tie balls bound every class span to <= q (zero wide-class 4q -> 0 collapse),
    # partitioning 6 steps of 0.9*q into 3 bounded classes {4,5}, {2,3}, {0,1} ordered by content direction inside each.
    values = 1 + np.arange(6) * (0.9 * REFIT_TIE_QUANTUM)
    carriers = np.full(6, 2, dtype=np.int64)
    for reverse, expected in ((False, [4, 5, 2, 3, 0, 1]), (True, [5, 4, 3, 2, 1, 0])):
        classes = np.empty(6, dtype=np.int64)
        assert_array_equal(_decision_order(values, carriers, 6, reverse, classes), expected)
        assert np.unique(classes).size == 3
    keys = rng.integers(-20, 21, 4109).astype(float)
    keys[:6] = [-0.0, 0.0, -np.inf, np.inf, 0.0, -0.0]
    assert_array_equal(_stable_argsort(keys, len(keys)), np.argsort(keys, kind="stable"))


@pytest.mark.method_unit("fr04")
@pytest.mark.parametrize("reverse", [False, True])
def test_mutually_exclusive_tied_flips_withhold_both_calls(reverse):
    calls = np.zeros((2, 1), dtype=np.int8)
    tracks = np.tile([[[0], [1]]], (4, 1, 1))
    # The observed dosage is one. Either flip alone explains it, but both flips would give dosage two.
    likelihoods = np.tile([0.05, 0.9, 0.05], (4, 1, 1))
    alleles, _, _, _, _ = fit(calls, tracks, likelihoods, np.ones((4, 1), dtype=bool), [0], reverse=reverse)
    assert_array_equal(alleles, [[-1], [-1]])
    assert_array_equal(calls, [[0], [0]])


@pytest.mark.method_unit("fr05")
@pytest.mark.parametrize(("min_supporters", "filled"), [(2, True), (3, False)])
def test_flat_prior_fill_requires_enough_carriers_and_preserves_unsupported_unknowns(min_supporters, filled):
    calls = np.array([[-1, -1]], dtype=np.int8)
    tracks = np.zeros((2, 2, 2), dtype=np.int16)
    likelihoods = np.tile([0.05, 0.05, 0.9], (2, 2, 1))
    observed = np.array([[True, False], [True, False]])
    alleles, gains, _, classes, _ = fit(calls, tracks, likelihoods, observed, [0, 1], min_supporters=min_supporters)
    assert_array_equal(alleles, [[1 if filled else -1, -1]])
    assert_array_equal(classes, [[1 if filled else -1, -1]])
    # A filled cell records its two-carrier likelihood improvement in nats.
    assert_allclose(gains, [[2 * np.log(18) if filled else 0.0, 0.0]], rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("fr06")
def test_refit_record_resumes_matching_painting_and_rejects_an_alternative_recipe(tmp_path):
    names = ("a", "b")
    parameters = RefitParameters()
    upstream = dict(contig="c1", sample_ids=names, painting_identity="paint", evidence_identity="evidence",
                    payload_identity="payload", priors_identity="priors")
    identity = records.derivation(parameters, **upstream)
    for changed in ("painting_identity", "evidence_identity", "priors_identity"):
        assert records.derivation(parameters, **(upstream | {changed: "different"})) != identity
    alternate = records.derivation(replace(parameters, min_supporters=3), **upstream)
    assert alternate != identity
    component = ComponentRefit(
        released=np.array([[0, 1]], dtype=np.int8), inference=np.array([[0, -1]], dtype=np.int8),
        changed_rows=np.array([0]), changed_sites=np.array([1]), gain_nats=np.array([8.0]), filled=np.array([True]),
    )
    result = FounderRefit(contig="c1", sample_ids=names, components=(component,), excluded_samples=())
    file = CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    assert records.load(file, identity) is None
    records.write(file, identity, result, summary(result))
    loaded = records.load(file, identity)
    assert loaded is not None and loaded.sample_ids == names
    restored, = loaded.components
    assert_array_equal(restored.released, [[0, 1]])
    assert_array_equal(restored.inference, [[0, -1]])
    assert_array_equal(restored.filled, [True])
    with pytest.raises(CheckpointMismatch, match="differs from expected"):
        records.load(file, alternate)


@pytest.mark.method_unit("fr07")
def test_pooled_run_coefficients_maximize_the_two_gain_mixture_and_keep_single_carrier_calls():
    bins = round(2 * GAIN_LIMIT / GAIN_BIN_WIDTH)
    lo, hi = (int((gain + GAIN_LIMIT) / GAIN_BIN_WIDTH) for gain in (-np.log(4), np.log(4)))
    first = np.zeros((7, bins), dtype=np.int64)
    second = first.copy()
    first[0, lo], first[1, lo], first[3, lo] = 12, 2950, 4096
    second[2, hi], second[6, lo] = 2000, 30
    fit = run_priors([first, second])
    reversed_fit = run_priors([second, first])
    # v4.52.0 D08-09: hierarchical Empirical-Bayes shrinkage fits every multi-carrier class continuously without
    # a discrete MINIMUM_CLASS_CELLS pooling cliff, while keeping single-carrier calls protected at +inf penalty.
    assert fit.classes == (-1, 0, 1, 2, 3, 4, 5)
    assert_array_equal(fit.cells, [12, 2950, 2000, 4096, 0, 0, 30])
    assert np.isinf(fit.penalty[0]) and np.isnan(fit.coefficient[0])
    assert np.all(np.isfinite(fit.coefficient[1:])) and np.all(np.isfinite(fit.penalty[1:]))
    assert np.all((fit.coefficient[1:] >= fit.floor) & (fit.coefficient[1:] <= 0.5))
    # Class 2 has the high-gain cells (hi), so EB shrinkage puts its coefficient strictly above classes 1 and 3 (lo).
    assert fit.coefficient[2] > fit.coefficient[1]
    assert fit.coefficient[2] > fit.coefficient[3]
    # Every multi-carrier penalty equals log((1 - c) / c) and contig ordering is invariant.
    assert_allclose(fit.penalty[1:], np.log((1.0 - fit.coefficient[1:]) / fit.coefficient[1:]), rtol=1e-9, atol=1e-10)
    assert_allclose(reversed_fit.coefficient[1:], fit.coefficient[1:], rtol=1e-9, atol=1e-10)
    assert np.isnan(reversed_fit.coefficient[0])


@pytest.mark.method_unit("fr01")
@pytest.mark.parametrize("seed", [3, 11, 29])
def test_release_decisions_do_not_depend_on_row_numbering(seed):
    """The release pass decides every cell against the same final allele column before masking any (the error budget
    of a released call): renumbering the founder rows renumbers the released calls and changes nothing else. The
    carriers' reads favour every call, weakly and by varying amounts, so no move qualifies and the release pass (a
    1-nat class prior plus the reads against ln 999) withholds some cells and releases others."""
    rng = np.random.default_rng(seed)
    founders, sites, samples = 3, 8, 14
    calls = rng.integers(0, 2, (founders, sites)).astype(np.int8)
    tracks = rng.integers(0, founders, (samples, 2, sites)).astype(np.int16)
    dosage = calls[tracks[:, 0], np.arange(sites)] + calls[tracks[:, 1], np.arange(sites)]
    strength = rng.uniform(0.34, 0.6, (samples, sites))
    likelihoods = np.repeat(((1.0 - strength) / 2.0)[..., None], 3, axis=2)
    np.put_along_axis(likelihoods, dosage[..., None], strength[..., None], axis=2)
    observed = rng.random((samples, sites)) < 0.8
    columns = np.arange(sites, dtype=np.int64)

    def released(order):
        inverse = np.argsort(order)
        gl = np.ascontiguousarray(likelihoods, dtype=np.float64)
        gl.flags.writeable = False
        obs = np.ascontiguousarray(observed, dtype=bool)
        obs.flags.writeable = False
        out = refit_alleles(
            np.ascontiguousarray(calls[order]), inverse[tracks[:, 0]].astype(np.int16),
            inverse[tracks[:, 1]].astype(np.int16), gl, obs, columns,
            thresholds=np.array([np.inf] + [1.0] * 6), cohort_alt=np.full(sites, 0.5), coordinate_sweeps=3,
            min_supporters=2, release_log_odds=float(np.log(999.0)),
        )[0]
        return out[inverse]

    base = released(np.arange(founders))
    assert (base < 0).any() and (base >= 0).any()  # the fixture withholds some cells and releases others
    for order in ([2, 0, 1], [1, 2, 0], [2, 1, 0]):
        assert_array_equal(released(np.asarray(order)), base)
