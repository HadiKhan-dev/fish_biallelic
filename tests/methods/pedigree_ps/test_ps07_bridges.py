"""ps07: maximum-entropy bridges of the transmitted state between adjacent bins.

Each candidate's bridge T at a boundary is a row-stochastic S x S matrix that reproduces the exact adjacent marginals
(pi_b T = pi_b+1) and the exact persistence flow (pi_b(s) T(s, s) = diagonal flow), and among such matrices has the
maximum-entropy off-diagonal joint: pi_b(s) T(s, d) = r_s c_d (s != d), the product form that iterative proportional
fitting reaches (reference written in the test). Infeasible flows raise; there is no fallback."""

from dataclasses import replace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.pedigree import SourceLaws
from haplotype_reconstruction.science.pedigree import projection
from haplotype_reconstruction.science.pedigree.projection import ProjectionInvariantError
from tests.methods.pedigree_ps import _builders as B

pytestmark = pytest.mark.method_unit("ps07")

# Bridge identities hold to the code's own post-check (max(8 x 2e-13, 256 eps) ~ 1.6e-12); 1e-11 leaves margin.
ATOL = 1e-10


def _project(component, **overrides):
    # the bridges alone: no painting-failure process (transmission_failure is tested in ps06)
    settings = dict(source_gap_support_sites=0, bridge_tolerance=2e-13, bridge_max_iterations=128, reverse=False,
                    failure_rate=0.0, failure_length=0.0025)
    settings.update(overrides)
    return projection.project(component, **settings)


def _dense(p, candidate, boundary):
    return B.dense_bridge(p, candidate, boundary)  # excursion is zero with source_gap_support_sites = 0


@pytest.mark.parametrize("seed,states", [(1, 3), (2, 4), (3, 5), (4, 4)])
def test_bridge_reproduces_marginals_and_persistence(seed, states):
    comp = B.component(seed, n=5, states=states, bins=6)
    p = _project(comp)
    laws = comp.sources
    for candidate in range(5):
        for boundary in range(p.n_bins - 1):
            t = _dense(p, candidate, boundary)
            pi0, pi1 = laws.pi[candidate, boundary], laws.pi[candidate, boundary + 1]
            assert np.all(t >= -ATOL)
            np.testing.assert_allclose(t.sum(axis=1)[pi0 > 0], 1.0, rtol=0, atol=ATOL)
            np.testing.assert_allclose(pi0 @ t, pi1, rtol=0, atol=ATOL)
            np.testing.assert_allclose(pi0 * np.diag(t), laws.diagonal_flow[candidate, boundary], rtol=0, atol=ATOL)


@pytest.mark.parametrize("seed", [5, 6, 7])
def test_off_diagonal_joint_is_the_maximum_entropy_completion(seed):
    """Away from the Hall boundary (branches 1 and 2) the off-diagonal joint equals the iterative-proportional-fitting
    completion of the outgoing (row) and incoming (column) flows on the zero-diagonal support."""
    comp = B.component(seed, n=4, states=4, bins=6)
    p = _project(comp)
    laws = comp.sources
    compared = 0
    for candidate in range(4):
        for boundary in range(p.n_bins - 1):
            if p.branch[candidate, boundary] not in (1, 2):
                continue
            t = _dense(p, candidate, boundary)
            joint = laws.pi[candidate, boundary][:, None] * t
            np.fill_diagonal(joint, 0.0)
            row, column = laws.outgoing_flow[candidate, boundary], laws.incoming_flow[candidate, boundary]
            reference = B.sinkhorn_offdiagonal(row, column)
            assert np.max(np.abs(reference.sum(axis=0) - column)) < 1e-10  # the reference converged
            # both are exact to ~1e-15 of the flows; 1e-10 relative to the largest flow is far above that
            np.testing.assert_allclose(joint, reference, rtol=0, atol=1e-10 * row.max())
            compared += 1
    assert compared >= 10


def test_two_states_use_the_unique_star_bridge():
    """With S = 2 the bridge is unique: each state leaves to the other with its outgoing flow."""
    comp = B.component(8, n=3, states=2, bins=5)
    p = _project(comp)
    assert np.all(p.branch == 3)
    laws = comp.sources
    for candidate in range(3):
        for boundary in range(4):
            t = _dense(p, candidate, boundary)
            pi0 = laws.pi[candidate, boundary]
            np.testing.assert_allclose(pi0[0] * t[0, 1], laws.outgoing_flow[candidate, boundary, 0], rtol=0,
                                       atol=ATOL)
            np.testing.assert_allclose(pi0[1] * t[1, 0], laws.outgoing_flow[candidate, boundary, 1], rtol=0,
                                       atol=ATOL)


def _with_laws(comp, pi, diagonal, outgoing, incoming):
    n = pi.shape[0]
    laws = SourceLaws(comp.sources.pair_mass[:n], pi, diagonal, outgoing, incoming,
                      comp.sources.background_alt[:n], np.ones(n, bool))
    return replace(comp, sources=laws, genotype_likelihoods=comp.genotype_likelihoods[:n],
                   observed=comp.observed[:n], state_classes=comp.state_classes[:n])


def test_zero_residual_is_the_identity_bridge():
    """No mass changes state: the diagonal branch (T = I) and no further checks."""
    comp = B.component(9, n=1, states=3, bins=2, per_bin=1)
    pi = np.array([[[0.5, 0.3, 0.2], [0.5, 0.3, 0.2]]])
    zero = np.zeros((1, 1, 3))
    p = _project(_with_laws(comp, pi, pi[:, :1].copy(), zero, zero))
    assert p.branch[0, 0] == 0
    np.testing.assert_allclose(_dense(p, 0, 0), np.eye(3), rtol=0, atol=0)  # exact by construction


def _exchange_laws(scale=1.0):
    """One feasible boundary (pi, diagonal, outgoing, incoming) read off a known 4 x 4 joint law."""
    joint = np.array([[0.30, 0.05, 0.02, 0.01], [0.04, 0.20, 0.03, 0.02], [0.01, 0.02, 0.15, 0.04],
                      [0.02, 0.01, 0.03, 0.05]])
    joint = joint / joint.sum()
    pi0, pi1 = joint.sum(axis=1), joint.sum(axis=0)
    diagonal = np.diag(joint).copy()
    return (np.stack([pi0, pi1])[None], diagonal[None, None], (pi0 - diagonal)[None, None] * scale,
            (pi1 - diagonal)[None, None])


def test_feasible_joint_is_reproduced_and_negative_flows_raise():
    comp = B.component(10, n=1, states=4, bins=2, per_bin=1)
    pi, diagonal, outgoing, incoming = _exchange_laws()
    p = _project(_with_laws(comp, pi, diagonal, outgoing, incoming))
    t = _dense(p, 0, 0)
    np.testing.assert_allclose(pi[0, 0] @ t, pi[0, 1], rtol=0, atol=ATOL)
    bad = outgoing.copy()
    bad[0, 0, 1] = -1e-6  # far beyond the 64-ulp rounding allowance (later checks may report the clipped totals)
    with pytest.raises(ProjectionInvariantError):
        _project(_with_laws(comp, pi, diagonal, bad, incoming))


def test_inconsistent_flow_totals_raise():
    comp = B.component(11, n=1, states=4, bins=2, per_bin=1)
    pi, diagonal, outgoing, incoming = _exchange_laws()
    with pytest.raises(ProjectionInvariantError, match="flow totals"):
        _project(_with_laws(comp, pi, diagonal, outgoing * 1.1, incoming))


def test_overloaded_state_raises():
    """A state whose outgoing plus incoming share of the residual exceeds one is infeasible (Hall load)."""
    comp = B.component(12, n=1, states=3, bins=2, per_bin=1)
    pi = np.array([[[0.5, 0.25, 0.25], [0.5, 0.25, 0.25]]])
    diagonal = np.array([[[0.1, 0.25, 0.25]]])
    outgoing = np.array([[[0.4, 0.0, 0.0]]])
    incoming = np.array([[[0.4, 0.0, 0.0]]])  # state 0 both sends and receives all residual flow
    with pytest.raises(ProjectionInvariantError):
        _project(_with_laws(comp, pi, diagonal, outgoing, incoming))


def test_too_few_bisection_steps_fail_the_postcheck_without_fallback():
    """The post-check tolerance is not a root tolerance: an under-iterated root is refused, not accepted."""
    comp = B.component(2, n=5, states=4, bins=6)
    assert np.any(np.isin(_project(comp).branch, (1, 2)))
    with pytest.raises(ProjectionInvariantError):
        _project(comp, bridge_max_iterations=3)


@pytest.mark.parametrize("seed", [13, 14])
def test_reversed_tie_convention_gives_the_same_bridges(seed):
    """The index conventions (Hall state, root search, pivot) decide only exact ties: on generic inputs the reversed
    convention gives the same transition matrices."""
    comp = B.component(seed, n=4, states=5, bins=5)
    p, q = _project(comp), _project(comp, reverse=True)
    for candidate in range(4):
        for boundary in range(p.n_bins - 1):
            np.testing.assert_allclose(_dense(q, candidate, boundary), _dense(p, candidate, boundary), rtol=0,
                                       atol=ATOL)
