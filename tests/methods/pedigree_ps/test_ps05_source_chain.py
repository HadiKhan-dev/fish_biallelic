"""ps05: every sample's source chain as a candidate parent, without read state (read_classes = 1: C = 1, M = 1).

The chain is an HMM over ordered diplotypes with the painting's copying transition (reset onto a destination law)
and that process's stationary law as the first bin's diplotype prior; the
transmission-oriented law adds an independent meiotic selector (stationary at 1/2, switch probability tau_b). The
stored class-free laws (unordered pair masses, transmitted marginal pi, the three flows of the transmitted coordinate)
are compared with a brute-force forward-backward written in the test (_builders.source_reference)."""

import numpy as np
import pytest

from haplotype_reconstruction.science.pedigree import projection, read_sources
from haplotype_reconstruction.science.pedigree.sources import SourceInferenceError
from tests.methods.pedigree_ps import _builders as B

pytestmark = pytest.mark.method_unit("ps05")

# Probabilities from two exact algorithms on tiny inputs agree to rounding (~1e-15); 1e-10 is far above that and far
# below any probability that matters.
ATOL = 1e-10


def _laws(seed, states, bins, unavailable=(), *, class_symmetric=False):
    """Source laws of four samples; an ``unavailable`` sample also has flat (uninformative) GL rows, as an
    evidence-free sample has in a run. The destination law is random, or with ``class_symmetric`` the painting's
    (equal founder-class masses, BACKGROUND at the unexplained copy's mass)."""
    rng = np.random.default_rng(seed)
    n = 4
    sizes = np.full(bins, 2)
    emissions = B.log_emissions(rng, n, states, bins)
    transition = B.hamming(bins, states, rng)
    if class_symmetric:
        from haplotype_reconstruction.contracts.pedigree import HammingTransition
        from haplotype_reconstruction.science.painting.transitions import destination_law

        transition = HammingTransition(transition.reset, destination_law(states, 0.01))  # a fixture mass
    selector = rng.uniform(0.01, 0.3, size=bins - 1)
    named = rng.integers(0, 2, size=(states - 1, int(sizes.sum()))).astype(np.int8)
    gl = B.genotype_likelihoods(rng, n, int(sizes.sum()))
    observed = rng.uniform(size=gl.shape[:2]) < 0.8
    available = np.ones(n, bool)
    available[list(unavailable)] = False
    gl[~available] = 1.0 / 3
    laws = B.source_laws(emissions, transition, selector, available, named, sizes, gl, observed)
    return laws, emissions, transition, selector, named, gl, observed, sizes


@pytest.mark.parametrize("seed,states,bins", [(1, 2, 4), (2, 3, 5), (3, 4, 6), (4, 5, 3)])
def test_scalar_chain_matches_brute_force(seed, states, bins):
    laws, emissions, transition, selector, *_ = _laws(seed, states, bins)
    for sample in range(emissions.shape[0]):
        post, pi, joint = B.source_reference(emissions[sample], transition, selector, states)
        np.testing.assert_allclose(laws.pair_mass[sample], B.unordered_masses(post), rtol=0, atol=ATOL)
        np.testing.assert_allclose(laws.pi[sample], pi, rtol=0, atol=ATOL)
        diagonal = np.einsum("bss->bs", joint)
        np.testing.assert_allclose(laws.diagonal_flow[sample], diagonal, rtol=0, atol=ATOL)
        np.testing.assert_allclose(laws.outgoing_flow[sample], joint.sum(axis=2) - diagonal, rtol=0, atol=ATOL)
        np.testing.assert_allclose(laws.incoming_flow[sample], joint.sum(axis=1) - diagonal, rtol=0, atol=ATOL)


def test_laws_are_normalised_and_consistent():
    """pi sums to one, the pair masses sum to one, pi is the homologue-symmetrised marginal of the pair masses, and
    the flows reproduce the adjacent marginals: diagonal + outgoing = pi_b and diagonal + incoming = pi_b+1."""
    laws, *_ = _laws(11, 4, 6)
    states = laws.pi.shape[2]
    np.testing.assert_allclose(laws.pi.sum(axis=2), 1.0, rtol=0, atol=ATOL)
    np.testing.assert_allclose(laws.pair_mass.sum(axis=2), 1.0, rtol=0, atol=ATOL)
    first, second = np.triu_indices(states)
    from_pairs = np.zeros_like(laws.pi)
    for f, (a, b) in enumerate(zip(first, second)):
        from_pairs[..., a] += 0.5 * laws.pair_mass[..., f] * (2 if a == b else 1)
        if a != b:
            from_pairs[..., b] += 0.5 * laws.pair_mass[..., f]
    np.testing.assert_allclose(laws.pi, from_pairs, rtol=0, atol=ATOL)
    np.testing.assert_allclose(laws.diagonal_flow + laws.outgoing_flow, laws.pi[:, :-1], rtol=0, atol=ATOL)
    np.testing.assert_allclose(laws.diagonal_flow + laws.incoming_flow, laws.pi[:, 1:], rtol=0, atol=ATOL)
    assert np.all(laws.outgoing_flow >= -ATOL) and np.all(laws.incoming_flow >= -ATOL)


def test_evidence_free_sample_keeps_the_uniform_chain():
    """An unavailable sample ignores its emissions: the prior chain, stationary at the destination law (pi equal to
    it at every bin), and the prior chain's flows."""
    laws, emissions, transition, selector, named, *_ = _laws(5, 4, 5, unavailable=(2,))
    states = laws.pi.shape[2]
    np.testing.assert_allclose(laws.pi[2], np.broadcast_to(transition.destination, laws.pi[2].shape), rtol=0,
                               atol=ATOL)
    _, pi, joint = B.source_reference(np.zeros_like(emissions[2]), transition, selector, states)
    diagonal = np.einsum("bss->bs", joint)
    np.testing.assert_allclose(laws.diagonal_flow[2], diagonal, rtol=0, atol=ATOL)
    np.testing.assert_allclose(laws.outgoing_flow[2], joint.sum(axis=2) - diagonal, rtol=0, atol=ATOL)
    # with flat GL rows its BACKGROUND ALT stays the panel frequency
    np.testing.assert_allclose(laws.background_alt[2], projection.marker_state_alt(named)[-1], rtol=0, atol=ATOL)


def test_relabelling_founders_permutes_the_laws():
    """The chain treats founder labels symmetrically: permuting the named labels (emissions, panel alleles)
    permutes pi, the flows and the pair masses the same way and leaves BACKGROUND's conditioned ALT unchanged."""
    laws, emissions, transition, selector, named, gl, observed, sizes = _laws(7, 4, 5, class_symmetric=True)
    n, states = emissions.shape[0], laws.pi.shape[2]
    perm = np.array([2, 0, 1, 3])  # BACKGROUND (last) stays last
    e = emissions.reshape(n, states, states, -1)[:, perm][:, :, perm].reshape(n, states * states, -1)
    inverse = np.argsort(perm)
    moved = B.source_laws(e, transition, selector, np.ones(n, bool), named[perm[:-1]], sizes, gl, observed)
    np.testing.assert_allclose(moved.pi, laws.pi[:, :, perm], rtol=0, atol=ATOL)
    np.testing.assert_allclose(moved.diagonal_flow, laws.diagonal_flow[:, :, perm], rtol=0, atol=ATOL)
    np.testing.assert_allclose(moved.incoming_flow, laws.incoming_flow[:, :, perm], rtol=0, atol=ATOL)
    np.testing.assert_allclose(moved.background_alt, laws.background_alt, rtol=0, atol=ATOL)
    first, second = np.triu_indices(states)
    full = np.zeros((n, laws.pi.shape[1], states, states))
    full[:, :, first, second] = laws.pair_mass
    full[:, :, second, first] = laws.pair_mass
    expected = full[:, :, perm][:, :, :, perm][:, :, first, second]
    np.testing.assert_allclose(moved.pair_mass, expected, rtol=0, atol=ATOL)
    assert inverse[perm].tolist() == list(range(states))


def test_background_alt_is_conditioned_on_the_candidates_own_genotype_likelihoods():
    """Without read state, P(a = ALT | x = BACKGROUND) = sum_y P_b(BACKGROUND, y) P(ALT | y, the marker's mixed GL) /
    P_b(BACKGROUND), with the oriented law P_b(x, y) = (p(x, y) + p(y, x)) / 2; unobserved markers keep the panel
    frequency (ps05, ps06)."""
    laws, emissions, transition, selector, named, gl, observed, sizes = _laws(9, 4, 4)
    states = laws.pi.shape[2]
    state_alt = projection.marker_state_alt(named)
    stops = np.cumsum(sizes)
    for sample in range(emissions.shape[0]):
        post, _, _ = B.source_reference(emissions[sample], transition, selector, states)
        for m in range(state_alt.shape[1]):
            b = int(np.searchsorted(stops, m, side="right"))
            q = state_alt[-1, m]
            if not observed[sample, m]:
                assert laws.background_alt[sample, m] == pytest.approx(q, abs=1e-10)
                continue
            w = gl[sample, m]
            law = 0.5 * (post[b, -1, :] + post[b, :, -1])
            numerator = 0.0
            for y in range(states):
                q2 = state_alt[y, m]
                p00, p10, p01, p11 = (1 - q) * (1 - q2), q * (1 - q2), (1 - q) * q2, q * q2
                numerator += law[y] * (w[1] * p10 + w[2] * p11) / (w[0] * p00 + w[1] * (p10 + p01) + w[2] * p11)
            np.testing.assert_allclose(laws.background_alt[sample, m], numerator / law.sum(), rtol=0, atol=ATOL)


def test_lost_mass_names_the_original_sample_and_component():
    """An available sample whose emissions vanish at a bin raises SourceInferenceError with its original index
    (batch offset + row) and the component."""
    _, emissions, transition, selector, named, gl, observed, sizes = _laws(13, 3, 4)
    emissions = emissions.copy()
    emissions[1, :, 2] = -np.inf
    markers = read_sources.MarkerInputs(projection.marker_state_alt(named), gl, observed,
                                        np.arange(int(sizes.sum())), sizes)
    with pytest.raises(SourceInferenceError) as error:
        read_sources.batch_laws(emissions, transition, selector, np.ones(len(gl), bool), markers,
                                component_index=7, sample_offset=40)
    assert (error.value.sample, error.value.component) == (41, 7)
    # the same emissions on an evidence-free row are ignored (the prior chain, stationary at the destination law)
    available = np.array([True, False, True, True])
    laws = read_sources.batch_laws(emissions, transition, selector, available, markers)
    np.testing.assert_allclose(laws["pi"][1], np.broadcast_to(transition.destination, laws["pi"][1].shape), rtol=0,
                               atol=ATOL)
