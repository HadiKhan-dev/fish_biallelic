"""ps09: the null source of an unobserved parent slot.

Its frequency is child-specific: the transmitted-state mass of the other available samples (the child's own row
subtracted from the total, rounding residues clipped) plus a positive symmetric prior of ``null_prior_samples``
samples, f_cb(s) = (sum_{j != c} a_j pi_jb(s) + w / S) / (sum_{j != c} a_j + w). Across a bin edge it keeps its state
with keep = diagonal - off of the single-homologue copying kernel mixed with the selector, else redraws from
f_c,b+1. A genuinely negative persistence raises; a rounding-sized one saturates to the uniform kernel."""

import numpy as np
import pytest

from haplotype_reconstruction.core.errors import InvariantError, SettingsError
from haplotype_reconstruction.science.pedigree import forward, projection, read_score
from tests.methods.pedigree_ps import _builders as B

pytestmark = pytest.mark.method_unit("ps09")


def _projection(comp):
    return projection.project(comp, source_gap_support_sites=1, bridge_tolerance=2e-13, bridge_max_iterations=128,
                              reverse=False)


def _terms(comp, p, same=None, one=None, two=None, prior=1.0):
    tr = comp.transition
    return forward.ChildTerms(p, comp.genotype_likelihoods, comp.observed, comp.selector_switch_probability,
                              tr.same if same is None else same, tr.one_change if one is None else one,
                              tr.two_changes if two is None else two, prior)


@pytest.mark.parametrize("prior", [1.0, 0.25, 7.0])
def test_leave_one_out_frequency_with_symmetric_prior(prior):
    comp = B.component(4, n=6, states=4, bins=4, unavailable=(2,))
    p = _projection(comp)
    t = _terms(comp, p, prior=prior)
    expected = B.null_frequency(np.asarray(p.pi), np.asarray(p.available), prior)
    # normalised frequencies from the same sums: equal to rounding
    np.testing.assert_allclose(t.null_frequency, expected, rtol=0, atol=1e-10)
    np.testing.assert_allclose(t.null_frequency.sum(axis=2), 1.0, rtol=0, atol=1e-10)
    assert np.all(t.null_frequency > 0)  # the prior keeps every state possible


def test_frequency_does_not_read_the_childs_own_row():
    """Changing only the child's own transmitted law leaves its null frequency unchanged and moves the others'."""
    comp = B.component(5, n=5, states=3, bins=3)
    p = _projection(comp)
    base = _terms(comp, p).null_frequency
    pi = np.array(p.pi)
    pi[1] = np.roll(pi[1], 1, axis=1)
    moved = forward.null_frequencies(pi, np.asarray(p.available), 1.0)
    np.testing.assert_allclose(moved[1], base[1], rtol=0, atol=1e-10)
    assert np.max(np.abs(moved[0] - base[0])) > 1e-3


def test_kernel_coefficients_and_uniform_limit():
    """diagonal = (1 - theta)(same + (S - 1) one) + theta / S and off = (1 - theta)(one + (S - 1) two) + theta / S;
    with a uniform frequency the step is the symmetric kernel (rows summing to diagonal + (S - 1) off = 1)."""
    comp = B.component(6, n=4, states=4, bins=5)
    p = _projection(comp)
    t = _terms(comp, p)
    tr, theta, s = comp.transition, comp.selector_switch_probability, 4
    np.testing.assert_allclose(t.null_diagonal[0], (1 - theta) * (tr.same + (s - 1) * tr.one_change) + theta / s,
                               rtol=1e-9, atol=0)
    np.testing.assert_allclose(t.null_off[0], (1 - theta) * (tr.one_change + (s - 1) * tr.two_changes) + theta / s,
                               rtol=1e-9, atol=0)
    np.testing.assert_allclose(t.null_diagonal + (s - 1) * t.null_off, 1.0, rtol=0, atol=1e-10)
    current = np.random.default_rng(0).uniform(size=(s, s))
    out = np.empty_like(current)
    forward.apply_null(current, out, t.null_diagonal[0, 0], t.null_off[0, 0], np.full(s, 1.0 / s), 0)
    kernel = np.full((s, s), t.null_off[0, 0])
    np.fill_diagonal(kernel, t.null_diagonal[0, 0])
    np.testing.assert_allclose(out, kernel.T @ current, rtol=1e-9, atol=0)


def test_negative_persistence_raises():
    """A copying kernel that prefers a specific other state to staying (two > one with same = one = 0) is refused."""
    comp = B.component(7, n=3, states=3, bins=3)
    p = _projection(comp)
    zero = np.zeros(2)
    with pytest.raises(InvariantError, match="null source"):
        _terms(comp, p, same=zero, one=zero, two=np.full(2, 0.25))


def test_rounding_negative_persistence_saturates_to_the_uniform_kernel():
    """A memoryless copying kernel (same = one = two = 1/S^2) has keep = 0 up to rounding; after construction the
    persistence is never negative and M0 is the redraw-only chain."""
    comp = B.component(8, n=4, states=3, bins=4)
    p = _projection(comp)
    flat = np.full(3, 1.0 / 9)
    t = _terms(comp, p, same=flat, one=flat, two=flat)
    assert np.all(t.null_diagonal - t.null_off >= 0.0)
    np.testing.assert_allclose(t.null_diagonal - t.null_off, 0.0, rtol=0, atol=1e-10)
    zero = read_score.component_m0(p, t, np.ones(4, bool), lambda: None)
    assert np.all(np.isfinite(zero))


@pytest.mark.parametrize("prior", [0.0, -1.0])
def test_nonpositive_prior_is_refused(prior):
    comp = B.component(9, n=3, states=3, bins=3)
    with pytest.raises(SettingsError, match="null_prior_samples"):
        _terms(comp, _projection(comp), prior=prior)
