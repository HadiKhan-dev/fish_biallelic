"""rl21: two source populations. With one source (the default) nothing runs; with two, latent parents carry ancestry
classes (unordered pairs of homologue types 0, 1/2, 1), a class is a law over parental configurations, a family term
is the marginal over its latent slots' classes, child terms condition on the child's own ancestry state, and the two
warnings fire at their stated thresholds."""

import itertools

import numpy as np
import pytest
from numba.typed import List

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.science.relatedness import ancestry
from haplotype_reconstruction.science.relatedness import class_kernels as ck
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.relatedness.run import ContigTerms, with_sources
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl21")


def test_one_source_runs_nothing(rng):
    _, gl, observed, p = B.sibships([(4, 5)] * 4, 30, rng)
    C, logpi, logpost = B.terms(gl, observed, p)
    terms = (ContigTerms(C, logpi, logpost, np.arange(30) * 0.01),)
    out, model = with_sources(terms, FamilyParameters(source_populations=1))
    assert out is terms and model is None


def test_classes_are_the_unordered_type_pairs_and_a_first_generation_hybrid_is_always_heterozygous_in_ancestry():
    shares = np.array([0.0, 0.5, 1.0])
    classes = ancestry.class_types(shares)
    assert classes.tolist() == [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]]
    mix = ancestry.class_shares(shares, classes)
    np.testing.assert_allclose(mix.sum(axis=1), 1.0, rtol=0, atol=1e-10)
    # products of 0, 1/2 and 1: exact in binary
    assert mix[2].tolist() == [0.0, 1.0, 0.0]  # (pure A, pure B): the first-generation hybrid
    assert mix[0].tolist() == [1.0, 0.0, 0.0] and mix[5].tolist() == [0.0, 0.0, 1.0]
    assert mix[3].tolist() == [0.25, 0.5, 0.25]  # two hybrid-transmitted homologues: F2 or later


def test_configuration_laws_marginalise_to_the_state_genotype_laws(rng):
    frequencies = rng.uniform(0.01, 0.99, size=(2, 50))
    configurations = ancestry.configuration_laws(frequencies)
    states = ancestry.state_laws(frequencies)
    # each state's configuration law is a law, zero outside its own configurations
    np.testing.assert_allclose(configurations.sum(axis=2), 1.0, rtol=0, atol=1e-10)
    own = np.array([c[0] for c in ancestry.CONFIGURATIONS])
    for s in range(3):
        assert np.all(configurations[s][:, own != s] == 0.0)  # zero by construction
    genotypes = np.array([c[1] for c in ancestry.CONFIGURATIONS])
    for g in range(3):
        np.testing.assert_allclose(configurations[:, :, genotypes == g].sum(axis=2), states[:, :, g], rtol=1e-9)


def test_child_terms_condition_on_the_child_state():
    # an unobserved child (all likelihoods 1): a configuration pair that can produce its state scores log 1 = 0,
    # one that cannot scores log(state error)
    G = len(ancestry.CONFIGURATIONS)
    error = 0.01
    g = np.ones((1, 1, 3))
    state_of = np.array([c[0] for c in ancestry.CONFIGURATIONS])
    for child_state in range(3):
        states = np.zeros((1, 1, 3))
        states[0, 0, child_state] = 1.0
        terms = ancestry.child_terms(g, states, error, 1e-300).reshape(G, G)
        for hu, hv in itertools.product(range(G), repeat=2):
            su, sv = state_of[hu], state_of[hv]
            give = {0: {"A"}, 1: {"A", "B"}, 2: {"B"}}  # homologue sources each parental state can transmit
            need = {0: [("A", "A")], 1: [("A", "B"), ("B", "A")], 2: [("B", "B")]}[child_state]
            possible = any(x in give[su] and y in give[sv] for x, y in need)
            # probability sums of binary fractions or the error itself
            np.testing.assert_allclose(terms[hu, hv], 0.0 if possible else np.log(error), atol=1e-10)


def _tasks():
    return [
        (ck.FAMILY, 0, 0, 0.0, -1, -1), (ck.FAMILY, 2, 0, 0.0, 3, -1), (ck.FAMILY, 0, 0, 0.0, 4, 5),
        (ck.FAMILY_SAMPLE, 0, 3, 1.0, -1, -1), (ck.FAMILY_SAMPLE, 2, 4, -1.0, 0, -1),
        (ck.FAMILY_FAMILY, 0, 1, 1.0, -1, -1), (ck.SAMPLE, 5, 0, 0.0, -1, -1),
    ]


def _tables(S, C, laws, logpost, lo, hi):
    tasks = _tasks()
    column = lambda i, dtype=np.int64: np.array([t[i] for t in tasks], dtype=dtype)  # noqa: E731
    out = np.empty((len(tasks), laws.shape[0], laws.shape[0]))
    ck.class_family_tasks(S, C, column(0), column(1), column(2), column(3, np.float64), column(4), column(5), laws,
                          logpost, lo, hi, out)
    return out


@pytest.mark.parametrize("lo,hi", [(0, 40), (10, 30)])
def test_class_tables_are_sums_over_configurations_per_class_pair(rng, lo, hi):
    N, M, G, K = 6, 40, 4, 3
    C = np.log(rng.uniform(1e-3, 1, size=(N, M, G * G)))
    post = rng.dirichlet(np.ones(G), size=(N, M))
    laws = rng.dirichlet(np.ones(G), size=(K, M))
    S = List([C[0] + C[1], C[2].copy(), C[3] + C[4] + C[5]])
    tables = _tables(S, C, laws, np.log(post), lo, hi)
    for t, (kind, f, o, sign, u, v) in enumerate(_tasks()):
        base = C[f] if kind == ck.SAMPLE else S[f]
        if kind == ck.FAMILY_SAMPLE:
            base = base + sign * C[o]
        elif kind == ck.FAMILY_FAMILY:
            base = base + S[o]
        lu = laws if u < 0 else post[u][None]
        lv = laws if v < 0 else post[v][None]
        E = np.exp(base[lo:hi]).reshape(-1, G, G)
        for a in range(len(lu)):
            for b in range(len(lv)):
                want = np.log(np.einsum("mg,mh,mgh->m", lu[a, lo:hi], lv[b, lo:hi], E)).sum()
                # sums of ~40 site logs; rtol=1e-9 / atol=1e-10 above float ULP/FMA/SIMD drift, well below nats scale
                np.testing.assert_allclose(tables[t, a, b], want, rtol=1e-9, atol=1e-10)


def test_one_class_over_genotypes_is_the_one_source_family_model(rng):
    from haplotype_reconstruction.science.relatedness.family_kernels import family_loglik

    N, M = 6, 50
    C = np.log(rng.uniform(1e-3, 1, size=(N, M, 9)))
    S = List([C[0] + C[1], C[2].copy(), C[3] + C[4] + C[5]])
    logpost = np.log(rng.dirichlet(np.ones(3), size=(N, M)))
    hw = B.hardy_weinberg(rng.uniform(0.05, 0.95, M))
    logpi = np.log(hw)
    tables = _tables(S, C, np.ascontiguousarray(hw[None]), logpost, 0, M)
    for t, (kind, f, o, sign, u, v) in enumerate(_tasks()):
        base = S[f] if kind != ck.SAMPLE else C[f]
        change = C[o] if kind == ck.FAMILY_SAMPLE else S[o] if kind == ck.FAMILY_FAMILY else base
        s = sign if kind == ck.FAMILY_SAMPLE else 1.0 if kind == ck.FAMILY_FAMILY else 0.0
        want = family_loglik(base, change, s, logpi if u < 0 else logpost[u], logpi if v < 0 else logpost[v], 0, M)
        np.testing.assert_allclose(tables[t, 0, 0], want, rtol=1e-9)


@pytest.mark.parametrize(
    "strong,depth,count",
    [(0.01, 3.0, 0), (0.008, 3.0, 1), (0.5, 2.8, 1), (0.0, 1.0, 2)],
)
def test_warnings_fire_at_their_stated_thresholds(strong, depth, count):
    parameters = FamilyParameters(source_minimum_strong=0.01, source_validated_depth=3.0)
    assert len(ancestry.source_warnings(strong, depth, parameters)) == count


@pytest.mark.parametrize(
    "bad_rate",
    [
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        None,
        "4.0",
    ],
)
def test_source_switch_rate_rejects_nonpositive_or_nonfinite(bad_rate):
    with pytest.raises(SettingsError, match="source_switch_rate"):
        FamilyParameters(source_switch_rate=bad_rate)


def test_source_switch_rate_default_and_positive_overrides():
    # Default is exact 4.0 at COPYING_RATE = 2.0 (stored constant product).
    assert FamilyParameters().source_switch_rate == 4.0
    assert FamilyParameters(source_switch_rate=0.5).source_switch_rate == 0.5
    assert FamilyParameters(source_switch_rate=8.0).source_switch_rate == 8.0
