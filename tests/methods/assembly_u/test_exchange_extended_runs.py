"""Diplotype exchange candidates: strict locked runs and their extended runs (science.assembly.exchange.candidates).

Paintings are written by hand over K = 4 founders; the lock table comes from locked_partners. Every output compared
here is discrete (founders, site bounds, carriers, flags) and compares exactly."""

import inspect

import numpy as np

from haplotype_reconstruction.science.assembly.exchange import candidates, locked_partners, pair_tables

K = 4
_FIRST, _SECOND = pair_tables(K)


def pair(a: int, b: int) -> int:
    """The unordered pair state {a, b} in paint's order."""
    a, b = min(a, b), max(a, b)
    return int(np.flatnonzero((_FIRST == a) & (_SECOND == b))[0])


def painting(rows: list[list[tuple[int, int]]]) -> np.ndarray:
    return np.array([[pair(a, b) for a, b in row] for row in rows], np.int16)


def lock(states: np.ndarray, founders: int = K) -> np.ndarray:
    """locked_partners on a read-only copy (its declared argument type), one site range."""
    frozen = np.array(states, np.int16)
    frozen.setflags(write=False)
    return locked_partners(frozen, founders, 1)


def offered(states: np.ndarray, founders: int = K) -> list[dict]:
    return candidates(states, lock(states, founders))


def keys(found, v=None, u=None):
    return [
        (c["v"], c["u"], c["w"], c["start"], c["stop"], tuple(c["carriers"]), c["extended"])
        for c in found
        if (v is None or c["v"] == v) and (u is None or c["u"] == u)
    ]


def strict_reference(states: np.ndarray, partner: np.ndarray) -> list[tuple]:
    """The rule without extended runs (release 4.34's candidates), for comparison."""
    founders, sites = partner.shape
    first, second = pair_tables(founders)
    found = []
    for v in range(founders):
        row = partner[v]
        bounds = np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1, sites]
        for left, right in zip(bounds[:-1].tolist(), bounds[1:].tolist(), strict=True):
            u = int(row[left])
            if u < 0:
                continue
            anchors: set[int] = set()
            for inside, outside in ((left, left - 1), (right - 1, right)):
                if outside < 0 or outside >= sites:
                    continue
                at_end = states[:, inside]
                users = (at_end >= 0) & ((first[at_end] == v) | (second[at_end] == v))
                beyond = states[users, outside]
                beyond = beyond[beyond >= 0]
                a, b = first[beyond], second[beyond]
                anchors.update(np.where(a == v, b, a)[(a == v) | (b == v)].tolist())
            anchors -= {u, v}
            block = states[:, left:right]
            uses = ((block >= 0) & ((first[block] == v) | (second[block] == v))).any(axis=1)
            carriers = tuple(int(s) for s in np.flatnonzero(uses))
            found.extend((v, u, int(w), left, right, carriers, False) for w in sorted(anchors))
    return found


# Two carriers (samples 0, 1) hold founder 0 with founder 1 on sites 2-9 and with founder 2 elsewhere.
_CARRIER = [(0, 2)] * 2 + [(0, 1)] * 8 + [(0, 2)] * 2


def test_a_bystander_that_breaks_the_lock_hides_no_run():
    """Sample 2 (outside the carriers) takes founder 0 with founder 3 on sites 6-9: the strict run of 0 locked to 1
    stops at site 6, and the extended run over sites 2-9 is offered beside it with the same carriers."""
    bystander = [(2, 3)] * 6 + [(0, 3)] * 4 + [(2, 3)] * 2
    found = offered(painting([_CARRIER, _CARRIER, bystander]))
    assert keys(found, v=0, u=1) == [
        (0, 1, 2, 2, 6, (0, 1), False),
        (0, 1, 2, 2, 10, (0, 1), True),
    ]


def test_no_extended_run_when_a_carrier_changes_partner_or_leaves_the_row():
    """The run ends where a carrier itself takes founder 0 with founder 3 (sites 6-9), and where every carrier
    leaves founder 0 while another sample keeps it: no extended run in either painting."""
    changes = [(0, 2)] * 2 + [(0, 1)] * 4 + [(0, 3)] * 4 + [(0, 2)] * 2
    found = offered(painting([_CARRIER, changes, [(2, 3)] * 12]))
    assert not any(c["extended"] for c in found if c["v"] == 0)
    assert keys(found, v=0, u=1) == [(0, 1, 2, 2, 6, (0, 1), False), (0, 1, 3, 2, 6, (0, 1), False)]

    leaves = [(0, 2)] * 2 + [(0, 1)] * 4 + [(2, 3)] * 6
    bystander = [(2, 3)] * 6 + [(0, 3)] * 4 + [(2, 3)] * 2
    found = offered(painting([leaves, leaves, bystander]))
    assert not any(c["extended"] for c in found if c["v"] == 0)
    assert keys(found, v=0, u=1) == [(0, 1, 2, 2, 6, (0, 1), False)]


def test_two_strict_runs_extending_to_one_interval_give_one_candidate():
    """A bystander breaks the lock on sites 6-8 only: two strict runs (2-6 and 9-14) with the same carriers both
    extend to sites 2-14, which is offered once."""
    carrier = [(0, 2)] * 2 + [(0, 1)] * 12 + [(0, 2)] * 2
    bystander = [(2, 3)] * 6 + [(0, 3)] * 3 + [(2, 3)] * 7
    found = offered(painting([carrier, carrier, bystander]))
    assert keys(found, v=0, u=1) == [
        (0, 1, 2, 2, 6, (0, 1), False),
        (0, 1, 2, 2, 14, (0, 1), True),
        (0, 1, 2, 9, 14, (0, 1), False),
    ]


def test_without_a_broken_lock_the_candidates_are_the_strict_ones():
    """No bystander: the candidates equal the rule without extended runs. On random paintings the strict
    candidates are always kept unchanged and every extended run covers a site where a sample outside its carriers
    uses v with another partner (the lock it restores)."""
    states = painting([_CARRIER, _CARRIER, [(2, 3)] * 12])
    partner = lock(states)
    assert keys(candidates(states, partner)) == strict_reference(states, partner)

    rng = np.random.default_rng(435)
    first, second = pair_tables(K)
    for _ in range(40):
        samples, sites = 5, 30
        starts = rng.integers(0, len(first), size=(samples, 1))
        changes = rng.random((samples, sites)) < 0.15
        draws = rng.integers(0, len(first), size=(samples, sites))
        states = np.where(changes, draws, -1)
        states[:, 0] = starts[:, 0]
        for f in range(1, sites):
            states[:, f] = np.where(states[:, f] < 0, states[:, f - 1], states[:, f])
        states = states.astype(np.int16)
        partner = lock(states)
        found = candidates(states, partner)
        assert [k for k in keys(found) if not k[-1]] == strict_reference(states, partner)
        for c in found:
            if not c["extended"]:
                continue
            v, u, inside = c["v"], c["u"], np.zeros(sites, bool)
            inside[c["start"] : c["stop"]] = True
            others = np.setdiff1d(np.arange(samples), c["carriers"])
            block = states[np.ix_(others, np.flatnonzero(inside))]
            using = (first[block] == v) | (second[block] == v)
            other = np.where(first[block] == v, second[block], first[block])
            assert np.any(using & (other != u)), "an extended run is offered only where a bystander broke the lock"


def test_the_rule_reads_painted_states_only_and_follows_founder_labels():
    """No allele enters (the signature holds the painting and the lock table only), and relabelling the founders
    relabels the candidates."""
    assert list(inspect.signature(candidates).parameters) == ["states", "partner"]
    bystander = [(2, 3)] * 6 + [(0, 3)] * 4 + [(2, 3)] * 2
    rows = [_CARRIER, _CARRIER, bystander, [(1, 3)] * 5 + [(1, 2)] * 7]
    relabel = np.array([2, 0, 3, 1])
    found = offered(painting(rows))
    moved = offered(painting([[(relabel[a], relabel[b]) for a, b in row] for row in rows]))

    def mapped(c):
        return (int(relabel[c["v"]]), int(relabel[c["u"]]), int(relabel[c["w"]]), c["start"], c["stop"],
                tuple(c["carriers"]), c["extended"])

    assert sorted(mapped(c) for c in found) == sorted(keys(moved))
    assert any(c["extended"] for c in found)
