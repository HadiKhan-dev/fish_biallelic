"""Exact binary-dosage polynomials in unresolved founder alleles.

At one site a sample's genotype likelihood under an unordered founder pair (a, b) depends only
on the dosage x_a + x_b in {0, 1, 2}. Summed over pair states with weights, the likelihood of an
assignment b in {0, 1}^U of the U unresolved founder alleles is a quadratic polynomial

    Q(b) = c + sum_i u_i b_i + sum_{i<j} v_ij b_i b_j,

where called founders enter as constants and a founder that appears twice in a pair is one
shared binary variable (x_a = x_b). :func:`add_dosage_term` accumulates per-state dosage terms
into (c, u, v), and :func:`quadratic_values` evaluates every assignment in O(2^U) by doubling.

Conventions: unresolved founder ``unknown[t]`` is bit t; assignment codes are little-endian
(bit t of the code is founder ``unknown[t]``'s allele); ``fixed`` holds the called alleles
(int8 0/1, ignored at unresolved founders).


Owns the alleles polynomials boundary (U08). Must not read files, clocks or
environment, allocate execution resources or publish diagnostics.
Method: docs/methods/assembly.md#alleles.
"""

import numpy as np

from haplotype_reconstruction.core.kernels import kernel


@kernel(overloads="f64, f64[1], f64[2], i64, i64, i8[1], i64[1], f64*3", cache=True, inline="always", nogil=True)
def add_dosage_term(
    constant: float,
    unary: np.ndarray,
    coupling: np.ndarray,
    first: int,
    second: int,
    fixed: np.ndarray,
    bit_index: np.ndarray,
    f0: float,
    f1: float,
    f2: float,
) -> float:
    """Add one pair state's dosage term f_d (d = dosage 0, 1, 2) to the quadratic (c, u, v).

    Known bits are absorbed into the constant and the unary terms; a repeated founder is one
    shared binary variable. ``unary`` and ``coupling`` are updated in place; returns c.
    """
    a, b = bit_index[first], bit_index[second]
    if first == second:
        if a >= 0:
            constant += f0
            unary[a] += f2 - f0
        else:
            constant += f2 if fixed[first] else f0
        return constant
    linear = f1 - f0
    interaction = f2 - 2.0 * f1 + f0
    constant += f0
    if a >= 0:
        unary[a] += linear
    else:
        constant += linear * fixed[first]
    if b >= 0:
        unary[b] += linear
    else:
        constant += linear * fixed[second]
    if a >= 0 and b >= 0:
        coupling[a, b] += interaction
        coupling[b, a] += interaction
    elif a >= 0:
        unary[a] += interaction * fixed[second]
    elif b >= 0:
        unary[b] += interaction * fixed[first]
    else:
        constant += interaction * fixed[first] * fixed[second]
    return constant


@kernel(overloads="f64, f64[1], f64[2]", cache=True, nogil=True)
def quadratic_values(constant: float, unary: np.ndarray, coupling: np.ndarray) -> np.ndarray:
    """Evaluate all binary configurations in O(2**U), in little-endian order.

    On inserting bit j, the difference between its two halves is a linear
    function of the preceding bits. Build that linear table by doubling,
    then add it to the previous quadratic table. Summing the geometric
    table sizes costs O(2**U), without a long Gray-path rounding recurrence.
    """
    count = 1 << len(unary)
    result = np.empty(count)
    result[0] = constant
    for bit in range(len(unary)):
        width = 1 << bit
        difference = np.empty(width)
        difference[0] = unary[bit]
        for previous in range(bit):
            half = 1 << previous
            for code in range(half):
                difference[half + code] = difference[code] + coupling[bit, previous]
        for code in range(width):
            result[width + code] = result[code] + difference[code]
    return result


__all__ = [
    "add_dosage_term",
    "quadratic_values",
]
