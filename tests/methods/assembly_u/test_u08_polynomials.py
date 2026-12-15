"""u08: exact binary-dosage polynomials of unresolved founder alleles."""

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.alleles.polynomials import (
    add_dosage_term,
    quadratic_values,
)

pytestmark = pytest.mark.method_unit("u08")


@pytest.mark.parametrize("bits", [0, 1, 4, 7])
def test_quadratic_values_in_little_endian_order(rng, bits):
    constant = float(rng.normal())
    unary = rng.normal(size=bits)
    coupling = rng.normal(size=(bits, bits))
    coupling = coupling + coupling.T
    np.fill_diagonal(coupling, 0.0)
    values = quadratic_values(constant, unary, coupling)
    for code in range(1 << bits):
        b = np.array([(code >> t) & 1 for t in range(bits)], dtype=float)
        expected = constant + unary @ b + 0.5 * b @ coupling @ b
        np.testing.assert_allclose(values[code], expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("founders, bits", [(1, 1), (4, 2), (6, 6)])
def test_add_dosage_term_accumulates_exact_binary_quadratic(rng, founders, bits):
    pairs = np.asarray([(a, b) for a in range(founders) for b in range(a, founders)], dtype=np.int64)
    ev = rng.dirichlet([1, 1, 1])
    weights = rng.dirichlet(np.ones(len(pairs)))
    unknown = np.sort(rng.choice(founders, size=bits, replace=False)).astype(np.int64)
    fixed = rng.integers(0, 2, founders).astype(np.int8)
    pos = np.full(founders, -1, dtype=np.int64)
    for t, f in enumerate(unknown):
        pos[f] = t

    constant = 0.0
    unary = np.zeros(bits, dtype=np.float64)
    coupling = np.zeros((bits, bits), dtype=np.float64)
    for s in range(len(pairs)):
        a, b = int(pairs[s, 0]), int(pairs[s, 1])
        w = float(weights[s])
        constant = float(
            add_dosage_term(constant, unary, coupling, a, b, fixed, pos, w * float(ev[0]), w * float(ev[1]), w * float(ev[2]))
        )
    got = quadratic_values(constant, unary, coupling)
    for code in range(1 << bits):
        alleles = fixed.astype(int).copy()
        for t, f in enumerate(unknown):
            alleles[f] = (code >> t) & 1
        dosage = alleles[pairs[:, 0]] + alleles[pairs[:, 1]]
        expected = float(np.sum(weights * ev[dosage]))
        np.testing.assert_allclose(got[code], expected, rtol=1e-9, atol=1e-10)
