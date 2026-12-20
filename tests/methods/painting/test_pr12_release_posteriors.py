"""PR12: release posteriors qF and qAF (faithful Viterbi-pair masses, the smaller over the two conventions)."""

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import fidelity
from tests.methods.painting import _builders as B

pytestmark = pytest.mark.method_unit("pr12")


def _reference(masses, masks, other_masks, public_ids, keys):
    n_samples, _, n_bins = masses.shape
    n_states = len(public_ids)
    qf = np.empty((n_samples, n_bins))
    qaf = np.empty((n_samples, n_bins))
    for n in range(n_samples):
        for b in range(n_bins):
            values = []
            for source in (masks, other_masks):
                sets = [[s for s in range(n_states) if (int(source[n, t, b]) >> s) & 1] for t in (0, 1)]
                public = [{public_ids[s] for s in states} for states in sets]
                local = [{keys[b, s] for s in states} for states in sets]
                f = af = 0.0
                for i in range(n_states):
                    for j in range(n_states):
                        mass = masses[n, i * n_states + j, b]
                        if (public_ids[i] in public[0] and public_ids[j] in public[1]) or (
                            public_ids[i] in public[1] and public_ids[j] in public[0]
                        ):
                            f += mass
                        if (keys[b, i] in local[0] and keys[b, j] in local[1]) or (
                            keys[b, i] in local[1] and keys[b, j] in local[0]
                        ):
                            af += mass
                values.append((min(1.0, max(0.0, f)), min(1.0, max(0.0, af))))
            qf[n, b] = min(v[0] for v in values)
            qaf[n, b] = min(v[1] for v in values)
    return qf, qaf


@pytest.mark.parametrize("seed", range(3))
def test_masses_from_pairs_match_reference(seed):
    rng = np.random.default_rng(seed)
    n_classes, n_bins, n_samples = 4, 7, 3
    n_states = n_classes + 1
    masses = rng.dirichlet(np.ones(n_states * n_states), size=(n_samples, n_bins)).transpose(0, 2, 1) * 0.9
    masses = np.ascontiguousarray(masses)
    public_ids = np.array([0, 1, 4, 3, 4], dtype=np.int32)  # class 2 unanchored -> UNKNOWN index C
    keys = np.tile(np.arange(n_states, dtype=np.int32), (n_bins, 1))
    keys[:, 2] = n_classes
    keys[rng.random(n_bins) < 0.5, 3] = 1  # class 3 locally identical to class 1 in some bins
    paths = rng.integers(0, n_states, size=(n_samples, 2, n_bins))
    other = paths.copy()
    other[:, :, 3:] = other[:, ::-1, 3:]  # the mirrored convention's track order differs ...
    other[0, 0, 5] = (other[0, 0, 5] + 1) % n_states  # ... and once its labels
    masks = np.left_shift(np.int64(1), paths.astype(np.int64))
    other_masks = np.left_shift(np.int64(1), other.astype(np.int64))
    masks[1, 0, 2] |= 1 << 0  # an interval candidate set
    qf, qaf = fidelity.masses_from_pairs(masses, masks, other_masks, public_ids, keys)
    expected_qf, expected_qaf = _reference(masses, masks, other_masks, public_ids, keys)
    # Sums of at most 25 masses: 1e-10 absolute is far above rounding and far below any release-relevant change.
    np.testing.assert_allclose(qf, expected_qf, rtol=0, atol=1e-10)
    np.testing.assert_allclose(qaf, expected_qaf, rtol=0, atol=1e-10)
    # Equal public ids imply equal local keys, so the allele-equivalence mass is never the smaller one.
    assert np.all(qaf >= qf - 1e-10)
    assert np.all((qf >= 0) & (qaf <= 1))


@pytest.mark.parametrize("seed", range(3))
def test_release_posteriors_are_the_chain_masses_of_the_viterbi_pairs(seed):
    rng = np.random.default_rng(seed + 5)
    capable = np.array([1, 1, 0, 0])  # two anchored classes, one unanchored class, BACKGROUND
    n_labels, n_bins = 4, 8
    raw = rng.normal(0.0, 3.0, size=(2, n_labels * n_labels, n_bins))
    raw = 0.5 * (raw + raw.reshape(2, n_labels, n_labels, n_bins).swapaxes(1, 2).reshape(raw.shape))
    theta = rng.uniform(0.05, 0.3, size=n_bins - 1)
    model = B.chain_model(theta, 0.04, 0.3, len(capable))
    paths = fidelity.label_paths(raw, model, capable, reverse=False)
    other = fidelity.label_paths(raw, model, capable, reverse=True)
    public_ids = np.array([0, 1, 3, 3], dtype=np.int32)
    keys = np.tile(np.array([0, 1, 3, 3], dtype=np.int32), (n_bins, 1))
    qf, qaf = fidelity.release_posteriors(raw, model, capable, paths, other, public_ids, keys)
    tracks = fidelity.track_states(capable)
    labels, fids = tracks.labels, tracks.fidelity
    faithful = np.outer(fids == 0, fids == 0).ravel()
    first, second = np.repeat(labels, len(labels)), np.tile(labels, len(labels))
    for sample in range(2):
        _, posterior, _ = B.dense_forward_backward(raw[sample], capable, theta, 0.04, 0.3)
        for b in range(n_bins):
            values = []
            for decoded in (paths, other):
                p, q = public_ids[decoded[sample, 0, b]], public_ids[decoded[sample, 1, b]]
                # The unordered public pair of the Viterbi labels, both tracks copying faithfully.
                same_pair = ((public_ids[first] == p) & (public_ids[second] == q)) | (
                    (public_ids[first] == q) & (public_ids[second] == p)
                )
                values.append(posterior[b, faithful & same_pair].sum())
            # Both tracks faithful, conservative over the conventions (1e-10: posterior rounding).
            np.testing.assert_allclose(qf[sample, b], min(values), rtol=0, atol=1e-10)
    assert np.all(qaf >= qf - 1e-10)


def test_projected_genotype_laws_share_the_allele_of_a_repeated_class():
    """The dosage laws and held-out scores projected from emission-label pair masses use the pair's genotype law under
    the site emission (emissions._pair_bin_score): two homologues of one class share one allele, also where the class
    is uncalled (its ALT probability is BACKGROUND's), while BACKGROUND and two different classes draw independently.
    At a called allele both laws are the same numbers (exact comparisons hold by construction there)."""
    from haplotype_reconstruction.science.painting.calibration import hidden_scores, path_score
    from haplotype_reconstruction.science.painting.genotype_laws import dosage_laws

    b = 0.25
    # labels: class 0 (uncalled at site 0, called ALT at site 1), class 1 (called REF at both), BACKGROUND
    probabilities = np.array([[b, 1.0], [0.0, 0.0], [b, b]])
    n_labels = 3
    site_bin = np.zeros(2, dtype=np.int64)

    def law(pair):
        masses = np.zeros((1, n_labels * n_labels, 1))
        masses[0, pair[0] * n_labels + pair[1], 0] = 1.0
        return dosage_laws(masses, site_bin, probabilities)[0].astype(np.float64)

    # float32 output: compare within float32 rounding (the laws are probabilities of order 0.1)
    np.testing.assert_allclose(law((0, 0))[0], [1.0 - b, b], rtol=0, atol=1e-7)          # shared allele
    np.testing.assert_allclose(law((0, 0))[1], [0.0, 1.0], rtol=0, atol=1e-7)            # called: unchanged
    np.testing.assert_allclose(law((2, 2))[0], [(1 - b) ** 2, b * b], rtol=0, atol=1e-7)  # BACKGROUND independent
    np.testing.assert_allclose(law((0, 1))[0], [1.0 - b, 0.0], rtol=0, atol=1e-7)        # different classes
    # held-out scores of a REF/REF cell at site 0 decoded (or posterior) as the repeated class (0, 0)
    gl = np.array([[[1.0, 0.0, 0.0]]])
    seen = np.ones((1, 1), dtype=bool)
    masses = np.zeros((1, n_labels * n_labels, 1))
    masses[0, 0, 0] = 1.0
    predictive, path, _ = hidden_scores(masses, np.zeros((1, 2, 1), dtype=np.int64), np.zeros(1, dtype=np.int64),
                                        probabilities[:, :1], gl, seen, 0.0, np.zeros((1, 1)))
    # rtol=1e-9, atol=1e-10: one log of a sum of products, far above ULP drift and far below any meaningful scale.
    np.testing.assert_allclose([predictive[0], path[0]], [np.log(1.0 - b)] * 2, rtol=1e-9, atol=1e-10)
    cohort = np.array([[0.25, 0.25]])          # the site's homozygote laws (q0, q2), as background_likelihoods reads
    np.testing.assert_allclose(path_score(np.zeros((1, 2), dtype=np.int64), probabilities[:, :1], gl, seen, 0.0,
                                          cohort), np.log(1.0 - b), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("seed", range(3))
def test_top_pair_masses_keep_the_largest_unordered_faithful_pairs_in_order(seed):
    """The product's pair summary (4.34): the k largest unordered faithful pair masses (an ordered pair and its swap
    summed), in decreasing mass, equal masses in (first, second) order, first <= second; k beyond the pairs pads
    with mass 0. release_posteriors returns the same summary of its own faithful masses before the genotype laws."""
    rng = np.random.default_rng(seed + 11)
    n_states, n_bins, n_samples = 4, 5, 3
    masses = rng.dirichlet(np.ones(n_states * n_states), size=(n_samples, n_bins)).transpose(0, 2, 1) * 0.9
    masses = np.ascontiguousarray(masses)
    masses[0, 1 * n_states + 2, 0] = masses[0, 2 * n_states + 1, 0] = 0.0      # an exact tie of two pairs at 0
    masses[0, 0 * n_states + 3, 0] = masses[0, 3 * n_states + 0, 0] = 0.0
    for k in (2, 4, 12):
        states, top = fidelity.top_pair_masses(masses, n_states, k)
        for n in range(n_samples):
            for b in range(n_bins):
                pairs = [(i, j, masses[n, i * n_states + j, b] + (masses[n, j * n_states + i, b] if i != j else 0.0))
                         for i in range(n_states) for j in range(i, n_states)]
                ranked = sorted(pairs, key=lambda p: -p[2])            # stable: equal masses keep (i, j) order
                m_next = ranked[k][2] if len(ranked) > k else 0.0
                ranked += [(0, 0, 0.0)] * (k - len(ranked))
                assert [tuple(map(int, s)) for s in states[n, b]] == [(i, j) for i, j, _ in ranked[:k]]
                # v4.52.0 D08-13: C^1 smoothstep taper on [m_next, 1.25 * m_next] eliminates the rank-k/k+1 cliff.
                expected_top = []
                for _, _, m in ranked[:k]:
                    if m_next > 0.0 and m < 1.25 * m_next:
                        u = min(1.0, max(0.0, (m - m_next) / (0.25 * m_next)))
                        expected_top.append(m * u * u * (3.0 - 2.0 * u))
                    else:
                        expected_top.append(m)
                # float32 storage of probabilities: 1e-7 absolute is float32 rounding at 1
                np.testing.assert_allclose(top[n, b], expected_top, rtol=1e-9, atol=1e-7)
    capable = np.array([1, 1, 0, 0])
    raw = rng.normal(0.0, 3.0, size=(2, 16, 6))
    raw = 0.5 * (raw + raw.reshape(2, 4, 4, 6).swapaxes(1, 2).reshape(raw.shape))
    model = B.chain_model(rng.uniform(0.05, 0.3, size=5), 0.04, 0.3, len(capable))
    paths = fidelity.label_paths(raw, model, capable, reverse=False)
    other = fidelity.label_paths(raw, model, capable, reverse=True)
    public_ids = np.arange(4, dtype=np.int32)
    keys = np.tile(np.arange(4, dtype=np.int32), (6, 1))
    qf, qaf, states, top = fidelity.release_posteriors(raw, model, capable, paths, other, public_ids, keys, pairs=3)
    assert states.shape == (2, 6, 3, 2) and top.shape == (2, 6, 3)
    # The faithful masses of all pairs sum to at most 1 (the rest is the panel-error states' mass).
    assert np.all(top.sum(axis=2) <= 1.0 + 1e-6) and np.all(np.diff(top, axis=2) <= 0.0)
    for n in range(2):
        for b in range(6):
            a, c = sorted((int(paths[n, 0, b]), int(paths[n, 1, b])))
            hit = [m for (s0, s1), m in zip(states[n, b], top[n, b], strict=True) if (s0, s1) == (a, c)]
            if hit:      # qF is this pair's mass, the smaller over both conventions (at most the stored mass)
                assert qf[n, b] <= hit[0] + 1e-6
