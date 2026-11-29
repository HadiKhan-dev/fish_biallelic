"""Method-unit tests for shared founder-pair genotype emissions (docs/methods/core.md#ec35).

Covers pair_code, predictive_likelihood, centred_likelihoods, robust_log_likelihood, and the shared
constants defining the seven predictive founder-pair classes and centred log-likelihood floor.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from haplotype_reconstruction.science.shared.emissions import (
    CENTER,
    CENTRED_FLOOR,
    GENOTYPE_CODES,
    PREDICTIVE_CODES,
    centred_likelihoods,
    pair_code,
    predictive_likelihood,
    robust_log_likelihood,
)

pytestmark = pytest.mark.method_unit("ec35")


def test_ec35_constants():
    assert GENOTYPE_CODES == 3
    assert PREDICTIVE_CODES == 7
    assert CENTER == 0.0
    # Closed-form definition: -2 - log(1/3).
    np.testing.assert_allclose(CENTRED_FLOOR, -2.0 - math.log(1.0 / 3.0), rtol=1e-9, atol=1e-10)


def test_ec35_pair_code_exhaustive_truth_table():
    expected = {
        (0, 0, False): 0,
        (0, 0, True): 0,
        (0, 1, False): 1,
        (1, 0, False): 1,
        (0, 1, True): 1,
        (1, 0, True): 1,
        (1, 1, False): 2,
        (1, 1, True): 2,
        (0, -1, False): 3,
        (-1, 0, False): 3,
        (0, -1, True): 3,
        (-1, 0, True): 3,
        (1, -1, False): 4,
        (-1, 1, False): 4,
        (1, -1, True): 4,
        (-1, 1, True): 4,
        (-1, -1, False): 5,
        (-1, -1, True): 6,
    }
    for (a, b, same), code in expected.items():
        assert int(pair_code(np.int8(a), np.int8(b), same)) == code
        assert int(pair_code(np.int64(a), np.int64(b), same)) == code
        # Order symmetry: swapping first and second allele never changes the pair class.
        assert int(pair_code(np.int8(b), np.int8(a), same)) == code


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_ec35_predictive_likelihood_matches_bernoulli_marginalisation(rng, dtype):
    # Independent reference distributions p(g | class) for codes 0..6:
    # unknown alleles are Bernoulli(1/2); two copies of one latent row (code 6) share the allele (0.5, 0, 0.5).
    class_weights = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.5],
            [0.25, 0.5, 0.25],
            [0.5, 0.0, 0.5],
        ],
        dtype=np.float64,
    )
    tol = 1e-6 if dtype is np.float32 else 1e-9
    triples = rng.uniform(1e-4, 5.0, size=(20, 3)).astype(dtype)
    for row in triples:
        p0, p1, p2 = dtype(row[0]), dtype(row[1]), dtype(row[2])
        for code in range(PREDICTIVE_CODES):
            got = float(predictive_likelihood(p0, p1, p2, np.int8(code)))
            want = float(class_weights[code] @ row.astype(np.float64))
            # Exact linear combination; tolerance matches float32/float64 precision.
            np.testing.assert_allclose(got, want, rtol=tol, atol=tol)

    # Flat likelihood (c, c, c) returns c for every class (probability conservation: sum_g p(g | code) == 1).
    c = dtype(2.75)
    for code in range(PREDICTIVE_CODES):
        got = float(predictive_likelihood(c, c, c, np.int64(code)))
        np.testing.assert_allclose(got, float(c), rtol=tol, atol=tol)

    # Code 6 (shared unknown) assigns strictly zero heterozygote mass; code 5 (distinct unknown) gives 0.5 * p1.
    assert float(predictive_likelihood(dtype(0.0), dtype(1.0), dtype(0.0), np.int8(6))) == 0.0
    np.testing.assert_allclose(
        float(predictive_likelihood(dtype(0.0), dtype(1.0), dtype(0.0), np.int8(5))), 0.5, rtol=tol, atol=tol
    )


def test_ec35_centred_likelihoods_neutrality_and_scale_preservation():
    # Equal triples (including neutral 1/3, 1/3, 1/3 or centred 1, 1, 1) and non-positive sums are uninformative.
    for triple in ((1.0, 1.0, 1.0), (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), (0.0, 0.0, 0.0), (-0.5, 0.1, 0.2)):
        informative, o0, o1, o2 = centred_likelihoods(*triple)
        assert bool(informative) is False
        # Values are returned verbatim, never renormalised.
        assert (o0, o1, o2) == triple

    # Informative centred likelihoods keep their exact un-renormalised scale.
    informative, o0, o1, o2 = centred_likelihoods(2.4, 0.6, 0.15)
    assert bool(informative) is True
    assert (o0, o1, o2) == (2.4, 0.6, 0.15)


def test_ec35_robust_log_likelihood_floor_and_identity(rng):
    threshold = math.exp(CENTRED_FLOOR)
    # Well above the floor: exact log(P~).
    for val in (threshold * 1.5, 0.5, 1.0, 2.5):
        got = float(robust_log_likelihood(np.float64(val)))
        # Elementary math.log evaluation; 1e-14 bounds last-bit drift.
        np.testing.assert_allclose(got, math.log(val), rtol=1e-9, atol=1e-10)

    # Below the floor: clamped at CENTRED_FLOOR.
    for val in (1e-12, 1e-4, threshold * 0.5):
        got = float(robust_log_likelihood(np.float64(val)))
        np.testing.assert_allclose(got, CENTRED_FLOOR, rtol=1e-9, atol=1e-10)

    # At eps = 0.01 and uniform cohort q = (1/3, 1/3, 1/3), the centred floor coincides with
    # the legacy uncentred floor -2 - log(1/3): log[(0.99 * P + 0.01 * B) / B] for P = 0 is log(0.01) < CENTRED_FLOOR.
    assert math.log(0.01) < CENTRED_FLOOR
    assert float(robust_log_likelihood(np.float64(1.0))) == 0.0
    # Random positive values satisfy monotone non-decreasing property and lower bound.
    xs = np.sort(rng.uniform(1e-6, 3.0, size=20))
    vals = np.array([float(robust_log_likelihood(np.float64(x))) for x in xs])
    assert np.all(vals >= CENTRED_FLOOR - 1e-10)
    assert np.all(np.diff(vals) >= -1e-10)
