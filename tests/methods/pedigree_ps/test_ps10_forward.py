"""ps10 and ps03: the child's M0, M1 and M2 forward likelihoods, one likelihood per configuration.

Each configuration's score is the log likelihood of one forward pass over the ordered transmitted pair: the slots'
initial laws (null frequency or the candidate's pi at the first bin), at every bin edge the first slot's transition
and then the second's (a candidate's bridge followed by its excursion, else the null kernel), and every observed
selected marker entering once at full strength (no tempered view or information exponent, ps03). The reference
(_builders.forward_reference) is a dense pass in the test. The code scales every observed marker's likelihood by one
constant (its polynomial form); the comparison allows that constant per observed marker and nothing else."""

import numpy as np
import pytest

from haplotype_reconstruction.science.pedigree import read_score, resident
from tests.methods.pedigree_ps import _builders as B

pytestmark = pytest.mark.method_unit("ps10", "ps03")

# Log likelihoods of a few dozen markers, two exact evaluations: agreement to ~1e-12 nats; 1e-8 is far above rounding
# and far below any decision-relevant difference.
ATOL = 1e-8


def _state(comp, **scoring):
    state = resident.resident(comp, B.parameters(**scoring))
    return state.projection, state.terms


def _check(code, reference, counts, *, total_atol=ATOL * 10):
    """code - reference = count x c for one constant c (the per-marker scale) over every configuration."""
    code, reference, counts = map(np.asarray, (code, reference, counts))
    usable = counts > 0
    scale = (code[usable] - reference[usable]) / counts[usable]
    np.testing.assert_allclose(scale, scale[0], rtol=0, atol=ATOL)
    np.testing.assert_allclose(code, reference + counts * scale[0], rtol=0, atol=total_atol)


@pytest.mark.parametrize("seed,states,bins", [(1, 3, 4), (2, 4, 5), (3, 5, 4)])
def test_m0_m1_m2_match_the_dense_forward_reference(seed, states, bins):
    n = 5
    comp = B.component(seed, n=n, states=states, bins=bins, per_bin=3, unavailable=(4,), observed_share=0.6)
    p, t = _state(comp)
    claim = lambda: None  # noqa: E731
    zero = read_score.component_m0(p, t, np.ones(n, bool), claim)
    pairs = np.array([(c, q) for c in range(n) for q in range(n) if c != q], dtype=np.int64)
    one = read_score.component_m1(p, t, pairs, zero, 0, None, claim)
    cached = read_score.component_m1(p, t, pairs, zero, 0, t.common_null_second(p, 0, n), claim)
    trios = np.array([(c, a, b) for c in range(n) for a in range(n) for b in range(a + 1, n) if c not in (a, b)],
                     dtype=np.int64)
    two = read_score.component_m2(p, t, trios)
    code, reference, counts = [], [], []
    for c in range(n):
        value, count = B.forward_reference(p, comp, c, -1, -1, 0)
        code.append(zero[c]), reference.append(value), counts.append(count)
    for row, (c, q) in enumerate(pairs):
        mode = 1 if p.available[q] else 0  # an unavailable candidate reduces M1 to M0 (ps01)
        value, count = B.forward_reference(p, comp, c, q, -1, mode)
        code.append(one[row]), reference.append(value), counts.append(count)
    for row, (c, a, b) in enumerate(trios):
        present = [x for x in (a, b) if p.available[x]]
        value, count = B.forward_reference(p, comp, c, *(present + [-1, -1])[:2], len(present))
        code.append(two[row]), reference.append(value), counts.append(count)
    _check(code, reference, counts)
    # the shared emission cache gives the general path's values
    np.testing.assert_allclose(cached, one, rtol=0, atol=1e-10)


def test_unstable_bins_are_recomputed_in_log_space():
    """A bin whose emission product underflows (900 sharp markers at random genotypes) is scored in log space: the
    score is finite and agrees with a log-domain reference."""
    rng = np.random.default_rng(21)
    n, states, sizes = 3, 3, np.array([2, 900, 2])
    markers = int(sizes.sum())
    gl = np.full((n, markers, 3), 1e-8)
    gl[np.arange(n)[:, None], np.arange(markers)[None, :], rng.integers(0, 3, size=(n, markers))] = 1.0
    gl /= gl.sum(axis=2, keepdims=True)
    comp = B.component(21, n=n, states=states, bins=3, per_bin=sizes, gl=gl, observed=np.ones((n, markers), bool))
    p, t = _state(comp)
    zero = read_score.component_m0(p, t, np.ones(n, bool), lambda: None)
    one = read_score.component_m1(p, t, np.array([[0, 1], [2, 0]]), zero, 0, None, lambda: None)
    assert np.all(np.isfinite(zero)) and np.all(np.isfinite(one))
    reference = [B.forward_reference(p, comp, c, -1, -1, 0) for c in range(n)]
    reference += [B.forward_reference(p, comp, 0, 1, -1, 1), B.forward_reference(p, comp, 2, 0, -1, 1)]
    values = np.array([r[0] for r in reference])
    assert np.all(values < -1000)  # far below the smallest normal double's log (-708): the underflowing regime
    # Nine hundred rounded likelihood terms can accumulate about 1.2e-7 nats in the long bin.
    _check(np.concatenate([zero, one]), values, [r[1] for r in reference], total_atol=3e-7)


def _constructed_trio(seed=31):
    """Founders A, B, C, D, E (+ BACKGROUND). Parent P paints (A, B), parent Q (C, D), the child (A, C) and an
    unrelated sample U (E, E); every sample's genotype likelihoods follow its painted founders' alleles."""
    rng = np.random.default_rng(seed)
    states, bins, per_bin = 6, 6, 4
    markers = bins * per_bin
    named = rng.integers(0, 2, size=(states - 1, markers)).astype(np.int8)
    painted = {"P": (0, 1), "Q": (2, 3), "child": (0, 2), "U": (4, 4)}
    names = list(painted)
    emissions = np.full((len(names), states, states, bins), -12.0)
    gl = np.empty((len(names), markers, 3))
    for row, name in enumerate(names):
        a, b = painted[name]
        emissions[row, a, b] = emissions[row, b, a] = 0.0
        dosage = named[a] + named[b]
        gl[row] = 0.03
        gl[row, np.arange(markers), dosage] = 0.94
    comp = B.component(seed, n=len(names), states=states, bins=bins, per_bin=per_bin,
                       emissions=emissions.reshape(len(names), states * states, bins), gl=gl,
                       observed=np.ones((len(names), markers), bool), named=named,
                       selector=np.full(bins - 1, 0.01))
    return comp, {name: row for row, name in enumerate(names)}


def test_constructed_parents_score_above_an_unrelated_sample():
    """On a constructed trio the child's M1 with a true parent exceeds its M1 with an unrelated sample and its M0,
    and M2 with both true parents exceeds M2 with a parent and the unrelated sample (margins of several nats; M1
    over M0 by about 1.7 nats)."""
    comp, row = _constructed_trio()
    p, t = _state(comp)
    child, parent_p, parent_q, other = row["child"], row["P"], row["Q"], row["U"]
    zero = read_score.component_m0(p, t, np.ones(4, bool), lambda: None)
    one = read_score.component_m1(p, t, np.array([[child, parent_p], [child, parent_q], [child, other]]), zero, 0,
                                  None, lambda: None)
    two = read_score.component_m2(p, t, np.array([[child, parent_p, parent_q], [child, parent_p, other]]))
    assert one[0] > one[2] + 5 and one[1] > one[2] + 5
    assert one[0] > zero[child] + 0.5
    assert two[0] > two[1] + 5
