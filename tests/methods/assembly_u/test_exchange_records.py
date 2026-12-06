"""Committed exchange alleles retain exact source and block-local identities on replay."""

import numpy as np
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.panels import FounderComponent, materialise, materialise_released
from haplotype_reconstruction.science.assembly import exchange
from haplotype_reconstruction.science.assembly.exchange import (
    coded_alleles,
    exchange_row,
    is_copy,
    released_alleles,
    with_exchange_row,
)
from haplotype_reconstruction.stages.assembly.exchange import (
    apply_exchange,
    encode_exchange,
    exchange_rows,
    latent_identities,
)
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
    record = encode_exchange([(0, 0, 0, 2, -1, first, first), (0, 2, 2, 4, -1, second, second)])
    block, unaffected = apply_exchange(original, record)
    assert unaffected is original[1]
    assert_array_equal(block.inference, [[0, -1, 1, -1], [1, 1, 0, 0], [-1, 0, 1, -1], [-1, 0, -1, 1]])
    assert_array_equal(block.released, block.inference)
    assert_array_equal(block.alt_probability[3, 2:], [0.5, 1.0])  # defined unknown probability and called allele
    assert_array_equal(block.support[3, 2:], [0, 0])
    latent, unaffected_latent = latent_identities(original, record)
    assert unaffected_latent is None
    assert_array_equal(latent[2:], [[2, 2, 0, 0], [2, 2, 3, 3]])
    coded = coded_alleles((block, unaffected), np.array([[2, 0], [3, 0]]), (latent, unaffected_latent))
    assert coded[0, 0] == coded[1, 0]  # the later row copies the first exchange row at this uncalled site
    assert coded[0, 2] != coded[1, 2]
    assert_array_equal(original[0].inference[0], [0, -1, 1, -1])


# Three rows of one block as assembly reads them (v, u, w) and as local selection released them: v is withheld at
# site 1 and w at site 3, where their posterior still reads as a call (the gate-free reading).
_READING = [[0, 1, 1, 0, 1], [0, 1, 0, 1, 0], [1, 0, 1, 1, 0]]
_RELEASED = [[0, -1, 1, 0, 1], [0, 1, 0, 1, 0], [1, 0, 1, -1, 0]]
_ROW_READ = [0, 1, 0, 0, 1]       # v where u = v (sites 0, 1), else 1 - w, on the reading
_ROW_RELEASED = [0, -1, 0, -1, 1]  # the same rule on the released calls: unknown where v or the needed w is withheld


def test_an_exchange_row_releases_only_what_its_three_rows_released():
    (panel,) = prepared_chain([_READING], released=_RELEASED)
    rows = np.array([[0], [1], [2]])
    read = np.asarray(coded_alleles((panel,), rows, (None,)))
    calls = released_alleles((panel,), rows)
    assert_array_equal(calls, _RELEASED)
    assert_array_equal(exchange_row(*read), _ROW_READ)
    assert_array_equal(exchange_row(*calls), _ROW_RELEASED)
    extended = with_exchange_row(panel, 0, 0, 5, exchange_row(*read), exchange_row(*calls))
    assert_array_equal(extended.inference[3], _ROW_READ)
    assert_array_equal(extended.released[3], _ROW_RELEASED)
    component = FounderComponent(0, 1, np.array([[3], [1], [2]], dtype=np.int32))
    # assembly reads the row's reading; every later stage reads its released calls: the withheld cells stay unknown
    assert_array_equal(materialise([component], [extended])[0].inference[0], _ROW_READ)
    assert_array_equal(materialise_released([component], [extended])[0].inference[0], _ROW_RELEASED)
    # the released calls of a not-kept site are not carried into a row's released view
    kept = np.array([True, True, False, True, True])
    (masked,) = prepared_chain([_READING], released=_RELEASED, kept=kept)
    assert_array_equal(released_alleles((masked,), rows)[:, 2], [-1, -1, -1])


def test_the_exchange_record_keeps_read_and_released_alleles_apart():
    (panel,) = prepared_chain([_READING], released=_RELEASED)
    read, released = np.array(_ROW_READ, np.int8), np.array(_ROW_RELEASED, np.int8)
    record = encode_exchange([(0, 0, 1, 5, -1, read[1:], released[1:]), (0, 1, 2, 5, 2, None, None)])
    assert_array_equal(record["alleles"], read[1:])
    assert_array_equal(record["released"], released[1:])
    first, splice = exchange_rows(record)
    assert_array_equal(first[5], read[1:])
    assert_array_equal(first[6], released[1:])
    assert splice[5] is None and splice[6] is None
    (block,) = apply_exchange((panel,), record)
    assert_array_equal(block.inference[3], _ROW_READ)
    assert_array_equal(block.released[3], _ROW_RELEASED)
    # the splice row (source 1, donor 2 from site 2) copies each field from the same field of its rows
    assert_array_equal(block.inference[4], [0, 1, 1, 1, 0])
    assert_array_equal(block.released[4], [0, 1, 1, -1, 0])


def test_the_exchange_pass_commits_a_row_whose_released_calls_follow_the_released_calls(monkeypatch):
    """The wiring of exchange_pass with the scoring replaced: one candidate (v, u, w = rows 0, 1, 2 over the whole
    block) that the stand-in objective accepts. The committed row and its entry carry both allele vectors."""
    (panel,) = prepared_chain([_READING], released=_RELEASED)
    offered = [[dict(v=0, u=1, w=2, start=0, stop=5, carriers=[0, 1])], []]
    monkeypatch.setattr(exchange, "paint", lambda *args: np.zeros((3, 5), np.int16))
    monkeypatch.setattr(exchange, "locked_partners", lambda *args: None)
    monkeypatch.setattr(exchange, "candidates", lambda states, partner: offered.pop(0))
    monkeypatch.setattr(exchange, "shared_exchange_support", lambda *args: (10.0, 5.0, 1.0))

    class Engine:
        def per_sample(self, rows, team):
            return np.full(3, 2.0 if rows[0, 0] == 3 else 0.0)

    class Team:
        def threads(self):
            return 1

    rows, panels, latent, entries, report = exchange.exchange_pass(
        np.array([[0], [1], [2]]), (panel,), (None,), np.zeros((3, 5, 3), np.float32), np.ones(5, bool),
        np.zeros(5), lambda trial_panels, trial_latent: Engine(), Team(),
    )
    assert len(report["accepted"]) == 1 and rows[0, 0] == 3
    assert_array_equal(panels[0].inference[3], _ROW_READ)
    assert_array_equal(panels[0].released[3], _ROW_RELEASED)
    ((block, source, start, stop, donor, read, released),) = entries
    assert (block, source, start, stop, donor) == (0, 0, 0, 5, -1)
    assert_array_equal(read, _ROW_READ)
    assert_array_equal(released, _ROW_RELEASED)
    (replayed,) = apply_exchange((panel,), encode_exchange(entries))
    assert_array_equal(replayed.inference, panels[0].inference)
    assert_array_equal(replayed.released, panels[0].released)
