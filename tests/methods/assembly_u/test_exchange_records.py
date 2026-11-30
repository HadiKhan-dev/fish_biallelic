"""Committed exchange alleles retain exact source and block-local identities on replay."""

import numpy as np
from numpy.testing import assert_array_equal

from haplotype_reconstruction.science.assembly.exchange import coded_alleles, exchange_row, is_copy
from haplotype_reconstruction.stages.assembly.exchange import apply_exchange, encode_exchange, latent_identities
from tests.methods.assembly_u._builders import prepared_chain


def test_exchange_copies_the_required_alleles_and_refuses_uncalled_only_novelty():
    v = np.array([0, 1, 1, 0, -1, 1, 0], dtype=np.int8)
    u = np.array([0, 1, 0, 1, 0, -1, 1], dtype=np.int8)
    w = np.array([-1, -1, 0, 1, 1, 1, -1], dtype=np.int8)
    result = exchange_row(v, u, w)
    assert_array_equal(result, [0, 1, 1, 0, -1, -1, -1])
    assert is_copy(result, np.stack((v, u, w)), np.ones(len(v), dtype=bool))
    novel = exchange_row(np.array([0, 0]), np.array([1, 0]), np.array([0, 0]))
    assert_array_equal(novel, [1, 0])
    assert not is_copy(novel, np.array([[0, 0], [1, 1]]), np.ones(2, dtype=bool))
    assert is_copy(novel, np.array([[0, 0], [1, 1]]), np.array([True, False]))


def test_later_exchange_rows_copy_prior_rows_and_have_new_private_unknowns_only_inside_the_run():
    original = prepared_chain([[[0, -1, 1, -1], [1, 1, 0, 0]], [[1, 1, 0, 0], [0, 1, 0, 1]]])
    first = np.array([-1, 0], dtype=np.int8)
    second = np.array([-1, 1], dtype=np.int8)
    record = encode_exchange([(0, 0, 0, 2, -1, first), (0, 2, 2, 4, -1, second)])
    block, unaffected = apply_exchange(original, record)
    assert unaffected is original[1]
    assert_array_equal(block.inference, [[0, -1, 1, -1], [1, 1, 0, 0], [-1, 0, 1, -1], [-1, 0, -1, 1]])
    assert_array_equal(block.alt_probability[3, 2:], [0.5, 1.0])  # defined unknown probability and called allele
    assert_array_equal(block.support[3, 2:], [0, 0])
    latent, unaffected_latent = latent_identities(original, record)
    assert unaffected_latent is None
    assert_array_equal(latent[2:], [[2, 2, 0, 0], [2, 2, 3, 3]])
    coded = coded_alleles((block, unaffected), np.array([[2, 0], [3, 0]]), (latent, unaffected_latent))
    assert coded[0, 0] == coded[1, 0]  # the later row copies the first exchange row at this uncalled site
    assert coded[0, 2] != coded[1, 2]
    assert_array_equal(original[0].inference[0], [0, -1, 1, -1])
