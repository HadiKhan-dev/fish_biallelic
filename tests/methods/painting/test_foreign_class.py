"""The foreign-read class is an ordinary class of the read chain (docs/methods/painting.md, "Foreign-read class").

- read_operator.foreign_chain builds the documented Markov chain over the own classes and the foreign class.
- read_operator.bin_matrices compiles a bin's read matrix as the ordered product of its sites' operators and
  factors over all those classes: the same computation as without a foreign share.
"""

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import read_operator

pytestmark = pytest.mark.method_unit("pr09")

OWN = 5


def _parts(seed, sizes=(6, 9, 7), named=4):
    rng = np.random.default_rng(seed)
    samples, count = 4, sum(sizes)
    law = rng.dirichlet(np.ones(OWN), size=(count, samples))
    transition = 0.08 * law[:, :, None] + 0.92 * np.eye(OWN)[None, None]      # rows sum to one
    counts = rng.integers(0, 6, (samples, count, 2)).astype(float)
    observed = counts.sum(axis=-1) > 0
    gl = rng.dirichlet(np.ones(3), size=(samples, count))
    cohort = rng.dirichlet(np.ones(3), size=(samples, count))
    alt = np.vstack((rng.random((named, count)), rng.random(count)))           # fractional alleles: one factor row a pair
    survival = rng.uniform(0.5, 1.0, (samples, count))
    survival[:, 0] = 1.0
    depth = np.array([0.01, 0.04, 0.0, 0.0])
    bypass = np.array([False, False, True, False])     # sample 2 bypasses the read state; sample 3 has no foreign depth
    starts, stops = np.cumsum([0, *sizes[:-1]]), np.cumsum(sizes)
    return dict(rng=rng, law=law, transition=transition, counts=counts, observed=observed, gl=gl,
                background=(gl * cohort).sum(axis=2), alt=alt, survival=survival, depth=depth, bypass=bypass,
                starts=starts, stops=stops, class_lik=rng.random((samples, count, 4, OWN)),
                error=np.full(samples, 0.01), loss=np.full(samples, 0.07))


def test_foreign_chain_has_the_documented_entries():
    p = _parts(3)
    chain, chain_law = read_operator.foreign_chain(p["transition"], p["law"], p["survival"], p["depth"])
    sites, samples = p["law"].shape[:2]
    assert chain.shape == (sites, samples, OWN + 1, OWN + 1) and chain_law.shape == (sites, samples, OWN + 1)
    phi = p["survival"].T                                    # [sites, samples]
    m = p["depth"][None, :]
    p0 = np.exp(-m)
    p1 = -np.expm1(-m)
    q = np.exp(-m * (1.0 - phi))
    p01 = -np.expm1(-m * (1.0 - phi))
    leave = np.where(m > 0.0, p0 * np.divide(p01, p1, out=np.zeros_like(p01), where=m > 0.0), 1.0 - phi)
    # A sum of a few products: rtol=1e-9, atol=1e-10 is far above float64 ULP drift and below any meaningful probability.
    np.testing.assert_allclose(chain[..., :OWN, :OWN], q[..., None, None] * p["transition"], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(chain[..., :OWN, OWN], np.broadcast_to(p01[..., None], (sites, samples, OWN)),
                               rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(chain[..., OWN, :OWN], leave[..., None] * p["law"], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(chain[..., OWN, OWN], 1.0 - leave, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(chain.sum(axis=-1), 1.0, rtol=1e-9, atol=1e-10)  # a Markov chain: every row sums to one
    np.testing.assert_allclose(chain_law[..., OWN], np.broadcast_to(p1, (sites, samples)), rtol=1e-9,
                               atol=1e-10)
    np.testing.assert_allclose(chain_law[..., :OWN], p0[..., None] * p["law"], rtol=1e-9, atol=1e-10)
    # without foreign depth the own classes keep their own chain and never enter the foreign class
    np.testing.assert_array_equal(chain[:, 3, :OWN, OWN], 0.0)                # -expm1(0): exactly zero
    np.testing.assert_allclose(chain[:, 3, :OWN, :OWN], p["transition"][:, 3], rtol=1e-9, atol=1e-10)
    np.testing.assert_array_equal(chain_law[:, 3, OWN], 0.0)


@pytest.mark.parametrize("m", [0.0, 1e-12, 0.01, 0.5, 1.0, 5.0])
@pytest.mark.parametrize("phi", [0.0, 0.25, 0.5, 0.99, 1.0])
def test_foreign_chain_exact_stationarity_and_detailed_balance(m, phi):
    """B-064: exact reversible Poisson-occupancy transition preserves pi = (exp(-m) * law, 1 - exp(-m)) and satisfies
    detailed balance across extreme and interior (m, phi) pairs."""
    rng = np.random.default_rng(64)
    law = rng.dirichlet(np.ones(OWN), size=(1, 1))
    # Reversible own-class transition: T = (1 - a) * I + a * (1 * pi^T) satisfies pi_i T_ij = pi_j T_ji.
    transition = 0.2 * law[:, :, None, :] + 0.8 * np.eye(OWN)[None, None]
    survival = np.array([[phi]], dtype=np.float64)
    depth = np.array([m], dtype=np.float64)

    chain, chain_law = read_operator.foreign_chain(transition, law, survival, depth)
    P = chain[0, 0]
    pi = chain_law[0, 0]

    assert np.all(np.isfinite(P)) and np.all(P >= -1e-15)
    assert np.all(np.isfinite(pi)) and np.all(pi >= 0.0)
    # Markov row sums and stationary-law normalization: rtol=1e-9, atol=1e-10 above float64 ULP drift.
    np.testing.assert_allclose(P.sum(axis=-1), 1.0, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(pi.sum(), 1.0, rtol=1e-9, atol=1e-10)
    # Stationarity: pi @ P == pi.
    np.testing.assert_allclose(pi @ P, pi, rtol=1e-9, atol=1e-10)
    # Detailed balance: diag(pi) @ P is symmetric.
    flux = pi[:, None] * P
    np.testing.assert_allclose(flux, flux.T, rtol=1e-9, atol=1e-10)
    # At m == 0, foreign occupancy is zero and exit limit equals 1 - phi.
    if m == 0.0:
        assert pi[OWN] == 0.0
        np.testing.assert_allclose(P[OWN, OWN], phi, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(P[OWN, :OWN], (1.0 - phi) * law[0, 0], rtol=1e-9, atol=1e-10)
    # At phi == 0, foreign occupancy is independent across sites: every foreign row equals chain_law.
    if phi == 0.0 and m > 0.0:
        np.testing.assert_allclose(P[OWN], pi, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("foreign", [False, True])
def test_bin_matrices_are_the_ordered_site_products(foreign):
    p = _parts(7)
    chain = read_operator.foreign_chain(p["transition"], p["law"], p["survival"], p["depth"]) if foreign else None
    tape, entry = read_operator.site_tape(
        (p["transition"], p["law"], p["class_lik"]), p["observed"], p["alt"], p["gl"], p["background"], 0.01,
        p["starts"], p["stops"], p["counts"] if foreign else np.empty((0, 0, 0)), p["error"],
        p["loss"] if foreign else np.empty(0), p["depth"], p["bypass"], 0.0, chain,
    )
    width = OWN + int(foreign)
    assert entry.shape == (4, width)
    operators, factors = tape[6], tape[9]
    samples, pairs, bins = len(entry), factors.shape[2], len(p["starts"])
    matrices, logs = read_operator.bin_matrices(tape, entry, np.ones((samples, bins)))
    assert matrices.shape == (samples, pairs, bins, width, width) and matrices.dtype == np.float32
    vector = p["rng"].random(width)
    for s in range(samples):
        for pair in (0, pairs // 2, pairs - 1):
            for b in range(bins):
                got = (vector @ matrices[s, pair, b].astype(np.float64)) * np.exp(logs[s, pair, b])
                if p["bypass"][s]:
                    expected = np.zeros(width)
                    expected[0] = vector[0]                                    # the identity on class zero
                else:
                    expected = vector.copy()
                    for t in range(p["starts"][b], p["stops"][b]):
                        expected = (expected @ operators[t, s]) * factors[s, t, pair]
                # the matrices are stored in float32: 1e-5 relative and >= 1e-10 absolute is above that rounding over a
                # bin's sites and far below any difference in a read factor that matters
                np.testing.assert_allclose(
                    got, expected, rtol=1e-5, atol=max(1e-10, 1e-10 * float(np.abs(expected).max()))
                )
    if foreign:
        # a sample without foreign depth cannot reach the class: no entry mass, no arrival
        assert entry[3, OWN] == 0.0
        np.testing.assert_array_equal(matrices[3][..., :OWN, OWN], 0.0)


@pytest.mark.parametrize("foreign", [False, True])
def test_compact_site_factors_equal_the_per_pair_factors(foreign, monkeypatch):
    """The compact tape (ALLELE_FACTOR_ROWS rows per site: REF, ALT, the site's uncalled named fill, BACKGROUND's own
    law) gives the same bin matrices as one factor row per label pair, with BACKGROUND's law different from the fill
    (4.30: the cohort ALT frequency against the panel's call frequency). Its size does not grow with the labels."""
    p = _parts(11, named=6)
    count = p["alt"].shape[1]
    fill = p["rng"].uniform(0.1, 0.9, count)
    called = p["rng"].integers(0, 3, size=(6, count))                     # 0, 1 or uncalled (the site's fill)
    alt = np.where(called == 2, fill[None, :], called).astype(float)
    alt[0, 0] = alt[1, 0] = fill[0]                                       # two uncalled named alleles at one site
    alt = np.vstack((alt, p["rng"].uniform(0.05, 0.95, count)))           # BACKGROUND: its own fractional law
    chain = read_operator.foreign_chain(p["transition"], p["law"], p["survival"], p["depth"]) if foreign else None
    arguments = ((p["transition"], p["law"], p["class_lik"]), p["observed"], alt, p["gl"], p["background"], 0.01,
                 p["starts"], p["stops"], p["counts"] if foreign else np.empty((0, 0, 0)), p["error"],
                 p["loss"] if foreign else np.empty(0), p["depth"], p["bypass"], 0.0, chain)
    compact, entry = read_operator.site_tape(*arguments)
    assert compact[4].size and compact[9].shape[2] == read_operator.ALLELE_FACTOR_ROWS
    monkeypatch.setattr(read_operator, "_compact_codes", lambda a: np.empty((0, 0), dtype=np.int64))
    full, _ = read_operator.site_tape(*arguments)
    assert full[4].size == 0 and full[9].shape[2] == 7 * 8 // 2
    weight = np.ones((len(entry), len(p["starts"])))
    a, la = read_operator.bin_matrices(compact, entry, weight)
    b, lb = read_operator.bin_matrices(full, entry, weight)
    # the same products in the same order from the same factor values: equal to float32 storage (1e-6 rel, 1e-10 abs)
    np.testing.assert_allclose(a.astype(np.float64) * np.exp(la)[..., None, None],
                               b.astype(np.float64) * np.exp(lb)[..., None, None], rtol=1e-6, atol=1e-10)
