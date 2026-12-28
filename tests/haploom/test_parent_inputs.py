"""Original values at the diploid parent-support boundary."""

from fractions import Fraction

import numpy as np
import pytest

from haploom.parents import parent_support


@pytest.mark.parametrize("field", range(4))
@pytest.mark.parametrize("problem", ["mask", "imaginary"])
def test_posterior_cannot_use_values_hidden_by_conversion(field, problem):
    args = [np.zeros((2, 2)), np.eye(2), np.ones(2), np.ones(3)]
    if problem == "mask":
        args[field] = np.ma.array(args[field], mask=True)
    else:
        args[field] = args[field] + 1j
    with pytest.raises(ValueError):
        parent_support(*args, 0)


def test_underflow_cannot_remove_the_only_compatible_sampled_pair():
    # No candidate but the first can supply state one. Rounding its weight
    # to zero would make the only two-person explanation impossible.
    donors = [[1, Fraction(1, 10**400)], [1, 0]]
    with pytest.raises(ValueError, match="binary64"):
        parent_support([[-np.inf, 0], [0, -np.inf]], donors, [1, 0], [0, 0, 1], 0)


def test_extended_log_conversion_cannot_make_an_attainable_state_impossible():
    if np.finfo(np.longdouble).minexp == np.finfo(float).minexp:
        pytest.skip("same floating-point exponent range")
    log_likelihood = np.array([["-1e400"]], dtype=np.longdouble)
    with pytest.raises(ValueError, match="binary64"):
        parent_support(log_likelihood, [[1], [1]], [1], [0, 0, 1], 1)


def test_large_integer_priors_and_weights_work_for_plain_numeric_lists():
    scale = 10**25
    answer = parent_support([[0]], [[scale], [2 * scale]], [3 * scale], [scale, 2 * scale, scale], 1)
    # Multiplying a probability law by a common factor leaves it unchanged.
    np.testing.assert_allclose(answer.count_probability, [0.25, 0.5, 0.25], rtol=1e-9, atol=1e-10)


def test_zero_information_preserves_all_candidates_and_rejects_a_zero_law():
    m = 129
    laws = np.arange(1, 3 * m + 1).reshape(m, 3)
    evidence = np.full((3, 3), -1e16)
    answer = parent_support(evidence, laws, [1, 2, 3], [7, 2, 1], 5)
    # The common evidence cancels. Allow rounding on the prior and division.
    tol = dict(rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(answer.count_probability, [0.7, 0.2, 0.1], **tol)
    np.testing.assert_allclose(answer.single_probability, 0.2 / m, **tol)
    np.testing.assert_allclose(answer.presence_probability, 0.4 / m, **tol)
    expected = np.full(m, 0.2 / (m * (m - 1)))
    expected[5] = 0
    np.testing.assert_allclose(answer.pair_probability, expected, **tol)
    laws[-1] = 0
    with pytest.raises(ValueError):
        parent_support(evidence, laws, [1, 2, 3], [7, 2, 1], 5)


def test_parallel_rare_pairs_keep_distinct_identities_and_restore_caller_mask():
    from numba import get_num_threads

    # Only state 0 can explain both transmissions. The two compatible
    # partners transmit it with probabilities near 2^-1200 and 3 × 2^-1200.
    m, k = 129, 6
    h, tiny = 2.0**600, 2.0**-600
    weights = np.zeros((m, k))
    weights[:, 1] = h
    weights[1, 0], weights[-1, 0] = tiny, 3 * tiny
    weights[0] = [1, 0, 0, 0, 0, 0]
    evidence = np.full((k, k), -np.inf)
    evidence[0, 0] = 0
    before = get_num_threads()
    for team in {1, min(2, before)}:
        answer = parent_support(evidence, weights, np.ones(k), [0, 0, 1], 0, threads=team)
        expected = np.zeros(m)
        expected[1], expected[-1] = 0.25, 0.75
        # Tolerate log reductions, well below the physical odds contrast.
        np.testing.assert_allclose(answer.pair_probability, expected, rtol=1e-9, atol=1e-10)
        np.testing.assert_array_equal(answer.pair_probability > 0, expected > 0)
        expected[0] = 1
        np.testing.assert_allclose(answer.presence_probability, expected, rtol=1e-9, atol=1e-10)
        assert get_num_threads() == before
        assert weights.flags.writeable and evidence.flags.writeable
    with pytest.raises(ValueError, match="threads"):
        parent_support(evidence, weights, np.ones(k), [0, 0, 1], 0, threads=0)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64, np.longdouble])
def test_center_achievable_log_contrast_before_narrowing(dtype):
    b = 2**54
    evidence = np.array([[b, b - 1], [b - 1, b + 20]], dtype=dtype)
    if evidence[0, 0] == evidence[0, 1]:
        pytest.skip("input type cannot represent this integer contrast")
    # One missing donor can transmit only zero. The (1,1) high point is
    # excluded and the two attainable scores differ by exactly one nat.
    answer = parent_support(evidence, np.eye(2), [1, 0], [0, 1, 0], 0)
    expected = np.array([np.e, 1]) / (np.e + 1)
    np.testing.assert_allclose(answer.single_probability, expected, rtol=1e-9, atol=1e-10)


def test_mixed_container_preserves_impossible_states_and_unsigned_contrasts():
    b = 2**54
    for a, t in ((b, b - 1), (np.uint64(b), np.uint64(b - 1)), (float(b), b - 1), (b + 1, float(b))):
        logs = [[a, t], [t, -np.inf]]
        for data in (logs, np.array(logs, dtype=object)):
            answer = parent_support(data, np.eye(2), [1, 0], [0, 1, 0], 0)
            # One nat apart after removing the common offset, as above.
            np.testing.assert_allclose(answer.single_probability, np.array([np.e, 1]) / (np.e + 1),
                                       rtol=1e-9, atol=1e-10)


def test_extreme_finite_logs_can_have_an_unrepresentable_difference():
    b = 10**308
    for x in (b, float(b)):
        answer = parent_support([[x, -x], [-x, -np.inf]], np.eye(2), [1, 0], [0, 1, 0], 0)
        # The smaller posterior is far below the smallest positive float.
        np.testing.assert_allclose(answer.single_probability, [1, 0], rtol=1e-9, atol=1e-10)
