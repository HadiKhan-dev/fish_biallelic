"""FR08: held-out carrier weights (4.34 D3) and the posterior carriers (4.36).

Oracles independent of the production division: explicit decodes with the focal site's factor removed (same chain,
model and test-computed design effects), a hand-computed remainder example (pair and row masses), a test-local
reference of the mixed likelihoods, informative counts and division, and the refit's production input mixture read
back from science.refit.run over the decoded pair path (no release gate)."""

from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.painting import (
    ComponentPainting, PaintingBins, PaintingStates, PaintingTransitions, TrackStatus,
)
from haplotype_reconstruction.science.painting import fidelity
from haplotype_reconstruction.science.painting.emissions import binned_emissions
from haplotype_reconstruction.science.painting.parameters import INFORMATIVE_SPREAD
from haplotype_reconstruction.science.refit import weights as W
from haplotype_reconstruction.science.refit.weights import (
    carrier_labels, carrier_pairs, design_effects, held_out_masses, held_out_pair_masses,
)
from tests.methods.painting import _builders as B

pytestmark = pytest.mark.method_unit("fr08")

LOG_FLOOR = -30.0
# Continuous comparisons (AGENTS 2.6): float64 results of a few dozen operations compare at rtol 1e-9 / atol 1e-10;
# values derived from float32 stored masses (relative rounding 6e-8) at atol 1e-6, far below any meaningful change of
# a label probability.


def _divisors_reference(mixed, observed, starts, correlation, window_index):
    """Test-local design effects: 1 + (n - 1) r with n the informative observed sites of each reference window."""
    n_samples, n_sites, _ = mixed.shape
    bounds = list(starts) + [n_sites]
    window_index = np.asarray(window_index, dtype=np.int64)
    out = np.empty((n_samples, len(starts)))
    for sample in range(n_samples):
        for b in range(len(starts)):
            w = int(window_index[b])
            members = np.flatnonzero(window_index == w)
            first, last = int(members[0]), int(members[-1]) + 1
            n = sum(
                1
                for site in range(bounds[first], bounds[last])
                if observed[sample, site] and mixed[sample, site].max() - mixed[sample, site].min() > INFORMATIVE_SPREAD
            )
            out[sample, b] = 1.0 + max(n - 1, 0) * correlation
    return out


def _chain(seed, *, capable):
    """A 3-class component (BACKGROUND last) of 3 samples over 12 selected sites in 4 bins, its mixed likelihoods and
    observation flags, test-computed design effects (r = 0.3, 2-bin reference windows), and a decode function of the
    observation flags at those fixed design effects."""
    rng = np.random.default_rng(seed)
    n_classes, n_sites, n_samples = 3, 12, 3
    named = rng.integers(0, 2, size=(n_classes, n_sites)).astype(np.int8)
    named[1, 4] = -1                                       # one uncalled class allele (the panel's call frequency)
    states = PaintingStates(np.arange(n_sites, dtype=np.int64), np.arange(n_sites, dtype=np.int64) * 100, named,
                            tuple((k,) for k in range(n_classes)), rng.uniform(0.1, 0.9, size=n_sites))
    starts = np.array([0, 3, 6, 9])
    window_index = np.array([0, 0, 1, 1], dtype=np.int64)
    bins = PaintingBins(starts, starts + 3, (starts + 1) * 100.0, np.r_[starts * 100, 1200], window_index)
    mixed = rng.dirichlet(np.ones(3) * 0.6, size=(n_samples, n_sites)) * 0.98 + 0.02 / 3
    observed = rng.random((n_samples, n_sites)) < 0.85
    divisor = _divisors_reference(mixed, observed, starts, 0.3, window_index)
    alt = states.alt_probability()
    n_states = n_classes + 1
    model = B.chain_model(rng.uniform(0.05, 0.3, size=3), 0.04, 0.3, n_states)
    capable = np.asarray(capable)

    def decode(seen):
        """Viterbi paths and every unordered faithful pair mass at the fixed design effects."""
        raw = binned_emissions(mixed, seen, alt, states.background_frequency, starts, starts + 3,
                               log_floor=LOG_FLOOR) / divisor[:, None, :]
        paths = fidelity.label_paths(raw, model, capable, reverse=False)
        ids = np.arange(n_states, dtype=np.int32)
        keys = np.tile(ids, (4, 1))
        _, _, pair_states, pair_masses = fidelity.release_posteriors(
            raw, model, capable, paths, paths, ids, keys, pairs=n_states * (n_states + 1) // 2)
        return paths, pair_states, pair_masses

    component = SimpleNamespace(states=states, bins=bins, transitions=SimpleNamespace(site_correlation=0.3))
    return component, mixed, observed, divisor, decode


def _mass(pair_states, pair_masses, sample, b, pair):
    first, second = sorted(pair)
    return float(sum(m for (s0, s1), m in zip(pair_states[sample, b], pair_masses[sample, b], strict=True)
                     if (int(s0), int(s1)) == (first, second)))


def test_design_effects_match_the_test_reference():
    """The production design effects equal the test-local count of informative sites per reference window."""
    component, mixed, observed, divisor, _ = _chain(4, capable=np.zeros(4, dtype=np.int64))
    np.testing.assert_allclose(design_effects(mixed, observed, component.bins.starts, 0.3, component.bins.window_index),
                               divisor, rtol=1e-9, atol=1e-10)
    # Uneven reference windows (1 fine bin + 3 fine bins) use window_index directly.
    uneven = np.array([0, 1, 1, 1], dtype=np.int64)
    np.testing.assert_allclose(design_effects(mixed, observed, component.bins.starts, 0.3, uneven),
                               _divisors_reference(mixed, observed, component.bins.starts, 0.3, uneven),
                               rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("seed", range(3))
def test_division_gives_the_decode_with_the_focal_site_removed(seed):
    """With every pair stored and no panel-error state (remainder 0) the division is exact: the held-out mass of the
    released pair equals the mass of a decode whose bin emission omits the focal site (design effects held fixed)."""
    component, mixed, observed, divisor, decode = _chain(seed, capable=np.zeros(4, dtype=np.int64))
    paths, pair_states, pair_masses = decode(observed)
    released = np.transpose(paths, (0, 2, 1)).astype(np.int64)          # the Viterbi pair as the released pair
    released[1, 2] = (0, 2)                                                # and one pair the decode does not choose
    held = held_out_pair_masses(component, pair_states, pair_masses, mixed, observed, released,
                                emission_log_floor=LOG_FLOOR, divisor=divisor)
    site_bin = np.repeat(np.arange(4), 3)
    for sample in range(3):
        for site in range(12):
            b = site_bin[site]
            if not observed[sample, site]:
                expected = _mass(pair_states, pair_masses, sample, b, released[sample, b])
            else:
                seen = observed.copy()
                seen[sample, site] = False
                _, cavity_states, cavity_masses = decode(seen)
                expected = _mass(cavity_states, cavity_masses, sample, b, released[sample, b])
            np.testing.assert_allclose(held[sample, site], expected, rtol=0, atol=1e-6)   # float32 stored masses


def test_hand_computed_remainder_and_unstored_pairs():
    """One sample, one bin, one site: classes 0 (REF) and 1 (ALT), BACKGROUND at ALT frequency 0.4; stored pairs
    (0, 1) at 0.6 and (0, 0) at 0.3, remainder 0.1; mixed likelihoods (0.2, 0.5, 0.3), design effect 1. Factors:
    (0, 1) 0.5 (a heterozygote), (0, 0) 0.2 (one shared REF allele), the remainder's (BACKGROUND, BACKGROUND)
    0.6^2 0.2 + 2 0.4 0.6 0.5 + 0.4^2 0.3 = 0.36. A released pair outside the stored ones has weight 0."""
    states = PaintingStates(np.array([0]), np.array([100]), np.array([[0], [1]], dtype=np.int8), ((0,), (1,)),
                            np.array([0.4]))
    component = SimpleNamespace(states=states, bins=PaintingBins(np.array([0]), np.array([1]), np.array([100.0]),
                                                                 np.array([100, 101]), np.array([0], dtype=np.int64)),
                                transitions=SimpleNamespace(site_correlation=0.0))
    pair_states = np.array([[[[0, 1], [0, 0]]]], dtype=np.uint8)
    pair_masses = np.array([[[0.6, 0.3]]], dtype=np.float32)
    mixed = np.array([[[0.2, 0.5, 0.3]]])
    seen = np.ones((1, 1), dtype=bool)
    m01, m00 = float(np.float32(0.6)), float(np.float32(0.3))
    remainder = 1.0 - (m01 + m00)
    total = m01 / 0.5 + m00 / 0.2 + remainder / 0.36
    for pair, expected in (((1, 0), (m01 / 0.5) / total), ((0, 0), (m00 / 0.2) / total)):
        held = held_out_pair_masses(component, pair_states, pair_masses, mixed, seen,
                                    np.array([[pair]], dtype=np.int64), emission_log_floor=LOG_FLOOR,
                                    divisor=np.ones((1, 1)))
        np.testing.assert_allclose(held[0, 0], expected, rtol=1e-9, atol=1e-10)
    held = held_out_pair_masses(component, pair_states, pair_masses, mixed, seen, np.array([[[1, 1]]]),
                                emission_log_floor=LOG_FLOOR, divisor=np.ones((1, 1)))
    assert held[0, 0] == 0.0                                 # exact by rule: the pair is not stored
    # Row masses (4.36): a row's held-out mass sums the stored pairs that contain its class. Carrier pair (1, 0) in
    # track order: track 0 names class 1 (only in (0, 1)), track 1 class 0 (in (0, 1) and (0, 0)).
    masses = held_out_masses(component, pair_states, pair_masses, mixed, seen, np.array([[[1, 0]]], dtype=np.int64),
                             emission_log_floor=LOG_FLOOR, divisor=np.ones((1, 1)))
    np.testing.assert_allclose(masses[0, 0], [(m01 / 0.5) / total, (m01 / 0.5) / total,
                                              (m01 / 0.5 + m00 / 0.2) / total], rtol=1e-9, atol=1e-10)
    # (1, 1) is not stored: no pair mass, but class 1 keeps the mass of the stored pair naming it
    masses = held_out_masses(component, pair_states, pair_masses, mixed, seen, np.array([[[1, 1]]], dtype=np.int64),
                             emission_log_floor=LOG_FLOOR, divisor=np.ones((1, 1)))
    np.testing.assert_allclose(masses[0, 0], [0.0, (m01 / 0.5) / total, (m01 / 0.5) / total], rtol=1e-9, atol=1e-10)
    unseen = held_out_masses(component, pair_states, pair_masses, mixed, ~seen, np.array([[[1, 0]]], dtype=np.int64),
                             emission_log_floor=LOG_FLOOR, divisor=np.ones((1, 1)))
    np.testing.assert_allclose(unseen[0, 0], [m01, m01, m01 + m00], rtol=1e-9, atol=1e-10)   # nothing to hold out


def test_carriers_are_the_decoded_pair_path_without_a_release_gate():
    """carrier_pairs / carrier_labels: every eligible sample's decoded pair wherever both tracks are singleton
    anchored classes, whatever the release; BACKGROUND, an unanchored class, a pooled class and an ineligible sample
    name no carrier pair."""
    named = np.array([[0, 1], [1, 0], [-1, -1], [1, 1]], dtype=np.int8)       # class 2 unanchored; class 3 pooled
    states = PaintingStates(np.array([0, 1]), np.array([100, 200]), named, ((0,), (1,), (2,), (3, 4)),
                            np.array([0.5, 0.5]))
    bins = PaintingBins(np.array([0, 1]), np.array([1, 2]), np.array([100.0, 200.0]), np.array([100, 150, 201]),
                        np.array([0, 1], dtype=np.int64))
    paths = np.array([[[0, 1], [1, 4]],          # sample 0: bin 0 (0, 1); bin 1 (1, BACKGROUND)
                      [[2, 0], [0, 0]],          # sample 1: bin 0 (unanchored, 0); bin 1 (0, 0)
                      [[3, 0], [1, 1]]],         # sample 2 (ineligible)
                     dtype=np.int8)
    component = SimpleNamespace(states=states, bins=bins, paths=paths, eligible=np.array([True, True, False]))
    pairs = carrier_pairs(component)
    assert pairs.tolist() == [[[0, 1], [-1, -1]], [[-1, -1], [0, 0]], [[-1, -1], [-1, -1]]]
    labels = carrier_labels(component, np.array([90, 100, 160, 200, 300]))
    assert labels[0].tolist() == [[-1, 0, -1, -1, -1], [-1, 1, -1, -1, -1]]
    assert labels[1].tolist() == [[-1, -1, 0, 0, -1], [-1, -1, 0, 0, -1]]
    assert np.all(labels[2] == -1)


def test_fused_painting_mixture_matches_a_test_reference():
    """painting_mixed: the mixed likelihoods (1 - eps) K_d L + eps B, B = q0 L0 + q1 L1 + q2 L2, written out here
    with the misread channel as a matrix, and the informative observed counts per bin."""
    rng = np.random.default_rng(5)
    gl = rng.dirichlet(np.ones(3) * 0.5, size=(4, 20))
    gl[0, 3] = 1.0 / 3.0                                  # an uninformative row
    observed = rng.random((4, 20)) < 0.8
    selected = np.array([0, 2, 3, 5, 7, 8, 11, 13, 14, 17, 18, 19], dtype=np.int64)
    laws = rng.dirichlet(np.ones(3), size=(4, 12))[..., [0, 2]]
    starts = np.array([0, 3, 6, 9], dtype=np.int64)
    eps, d = 0.01, 0.002
    mixed, counts = W.painting_mixed(gl, selected, laws, observed, eps, d, starts)
    # K_d[g, h]: the probability of reading dosage h for true dosage g (each allele flips with probability d)
    keep, one, both = (1 - d) ** 2, d * (1 - d), d * d
    flip = np.array([[keep, 2 * one, both], [one, keep + both, one], [both, 2 * one, keep]])
    raw = gl[:, selected]
    q = np.stack([laws[..., 0], 1 - laws[..., 0] - laws[..., 1], laws[..., 1]], axis=-1)
    background = (q * raw).sum(axis=-1)
    expected = (1 - eps) * raw @ flip.T + eps * background[..., None]
    np.testing.assert_allclose(mixed, expected, rtol=1e-9, atol=1e-10)
    informative = observed[:, selected] & (np.ptp(expected, axis=2) > INFORMATIVE_SPREAD)
    want = np.stack([informative[:, a:b].sum(axis=1) for a, b in zip(starts, [3, 6, 9, 12], strict=True)], axis=1)
    assert np.array_equal(counts, want)                     # exact: integer counts


def _record_component(seed, read_classes):
    """A frozen ComponentPainting (every array read-only, as a published record) over the _chain fixture's decode,
    with its painting, raw genotype likelihoods (read-only), observation flags and cohort laws."""
    component, mixed, observed, divisor, decode = _chain(seed, capable=np.zeros(4, dtype=np.int64))
    paths, pair_states, pair_masses = decode(observed)
    labels = paths.astype(np.int32).copy()
    labels[1, :, 2] = -1                                    # sample 1, bin 2: not a carrier
    n_states = 4
    record = ComponentPainting(
        states=component.states, bins=component.bins,
        transitions=PaintingTransitions(n_states, np.full(3, 0.1), np.full(n_states, 0.25), site_correlation=0.3),
        local_keys=np.tile(np.arange(n_states, dtype=np.int32), (4, 1)), eligible=np.ones(3, dtype=bool),
        labels=labels, classes=paths.astype(np.int32),
        status=np.full((3, 2, 4), TrackStatus.SINGLETON_NAMED, np.uint8), direct=np.zeros((3, 2, 4), dtype=bool),
        member_ids=np.zeros((3, 2, 4), dtype=np.int32), member_sets=((),), switch_counts=np.zeros(3, dtype=np.int64),
        panel=SimpleNamespace(positions=component.states.positions, site_indices=lambda: np.arange(12),
                              released=np.zeros((3, 12), dtype=np.int8)),
        paths=paths.astype(np.int8), pair_states=pair_states, pair_masses=pair_masses,
    )
    assert not record.pair_states.flags.writeable and not record.states.site_indices.flags.writeable
    painting = SimpleNamespace(
        components=(record,), robustness_epsilon=0.01, allele_misread=0.0,
        parameters=SimpleNamespace(read_classes=read_classes, emission_log_floor=LOG_FLOOR),
    )
    gl = mixed.copy()
    gl.flags.writeable = False
    laws = np.full((3, 12, 2), 0.25, dtype=np.float32)
    return painting, record, gl, observed, laws


def _division_reference(record, mixed, observed, divisor):
    """Test-local held-out masses of each sample's carrier pair (the decoded pair path) at every site (plain Python
    from the definitions)."""
    alt = np.vstack((record.states.alt_probability(), record.states.background_frequency[None, :]))
    out = np.ones((3, 12))
    for n in range(3):
        for site in range(12):
            b = site // 3
            if record.paths[n, 0, b] >= 3 or record.paths[n, 1, b] >= 3:     # BACKGROUND: no carrier pair
                continue
            first, second = sorted((int(record.paths[n, 0, b]), int(record.paths[n, 1, b])))

            def factor(s0, s1, n=n, site=site, b=b):
                q0, q1 = alt[s0, site], alt[s1, site]
                p0, p2 = ((1 - q0), q0) if s0 == s1 and s0 < 3 else ((1 - q0) * (1 - q1), q0 * q1)
                p = max(p0 * mixed[n, site, 0] + (1 - p0 - p2) * mixed[n, site, 1] + p2 * mixed[n, site, 2],
                        np.exp(LOG_FLOOR))
                return p ** (1.0 / divisor[n, b])

            masses = record.pair_masses[n, b].astype(np.float64)
            pairs = [tuple(int(x) for x in p) for p in record.pair_states[n, b]]
            own = sum(m for p, m in zip(pairs, masses, strict=True) if p == (first, second))
            if not observed[n, site]:
                out[n, site] = own
                continue
            total = sum(m / factor(*p) for p, m in zip(pairs, masses, strict=True) if m > 0)
            total += max(0.0, 1.0 - masses.sum()) / factor(3, 3)
            out[n, site] = (own / factor(first, second)) / total if own > 0 else 0.0
    return out


def _evidence(record, gl, observed, laws):
    evidence = SimpleNamespace(likelihoods=gl, observed=observed, positions=record.states.positions,
                               loo_frequencies=laws)
    evidence.founder_view = lambda: evidence
    return evidence


@pytest.mark.parametrize("read_classes", [1, 5])
def test_production_refit_input_mixes_each_carrier_cell_by_its_weight(read_classes):
    """science.refit.run's input reader (the production path, frozen record inputs): the carriers are the decoded
    pair path, released or not (sample 1, bin 2 is not released); each carrier cell is
    w P' + (1 - w) B, w the division on the genotype-likelihood route (against a test-local reference) and the
    full-data stored mass on the read-state route; non-carrier cells are P' bit for bit (x 1 + 0)."""
    from haplotype_reconstruction.science.refit.run import _components
    from haplotype_reconstruction.science.shared.observation import background_likelihoods, mix_likelihoods

    painting, record, gl, observed, laws = _record_component(2, read_classes)
    units, inputs = _components(painting, _evidence(record, gl, observed, laws), None, emission_cohort=laws)
    component, panel, sites = units[0]
    labels, likelihoods, _, masses = inputs(component, panel, sites)
    background = background_likelihoods(np.asarray(gl), laws)
    plain = mix_likelihoods(np.asarray(gl), background, 0.01, 0.0)       # the refit's (and the painting's) mixture
    carrier = (labels[:, 0] >= 0) & (labels[:, 1] >= 0)
    decoded = np.repeat(np.all(np.asarray(record.paths) < 3, axis=1), 3, axis=1)
    assert np.array_equal(carrier, decoded)                              # exact: the decoded path, no gate
    if read_classes > 1:
        full = np.array([[_mass(record.pair_states, record.pair_masses, n, b, record.paths[n, :, b])
                          for b in range(4)] for n in range(3)])
        w = np.repeat(full, 3, axis=1)
    else:
        w = _division_reference(record, plain, observed,
                                _divisors_reference(plain, observed, record.bins.starts, 0.3,
                                                    record.bins.window_index))
    expected = w[:, :, None] * plain + ((1.0 - w) * background)[:, :, None]
    np.testing.assert_allclose(likelihoods[carrier], expected[carrier], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(masses[:, :, 0][carrier], w[carrier], rtol=1e-9, atol=1e-10)
    assert np.all(masses[:, :, 1:][carrier] >= masses[:, :, :1][carrier] - 1e-12)   # a row's mass covers its pair's
    assert np.array_equal(likelihoods[~carrier], plain[~carrier])    # exact by construction (x 1.0 + 0.0)
    if read_classes == 1:
        assert np.any(np.abs(w[carrier] - 1.0) > 1e-3)                # the held-out weights act


def test_frozen_records_reach_only_declared_kernel_layouts():
    """A refit input built from frozen record inputs compiles only the declared overloads of the weight kernels (the
    warm-up's signatures): every kernel input is a read-only C-contiguous view (4.34 review B #1)."""
    from haplotype_reconstruction.science.refit.run import _components

    painting, record, gl, observed, laws = _record_component(3, 1)
    units, inputs = _components(painting, _evidence(record, gl, observed, laws), None, emission_cohort=laws)
    component, panel, sites = units[0]
    inputs(component, panel, sites)
    for kernel in (W._painting_mixed, W._held_out_kernel, W._carrier_bin_masses):
        declared = set(kernel.kernel_declaration.overloads)
        compiled = {tuple(signature) for signature in kernel.signatures}
        assert compiled and compiled <= declared, (kernel.kernel_declaration.function, compiled - declared)
