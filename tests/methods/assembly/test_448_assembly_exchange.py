"""Joint anchor ordering and capped candidate orbits."""

import numpy as np

from haplotype_reconstruction.science.assembly import exchange
from haplotype_reconstruction.science.assembly.refinement.gains import pair_index


def test_last_anchor_depends_on_all_three_roles():
    k = 11
    haps = np.zeros((k, 6), np.int8)
    haps[1, 1:] = [1, 1, 1, 0, 0]
    haps[9, 1:] = [1, 0, 0, 1, 0]
    haps[10, 1:] = 1 - haps[9, 1:]
    kept = np.ones(6, bool)
    idx = pair_index(k)
    weights = np.repeat(np.arange(2, k), [2] * 7 + [1, 1])
    states = np.full((len(weights), 6), idx[0, 1], np.int16)
    states[:, 0] = idx[0, weights]

    def selected(order, calls, path_states):
        trials = [
            dict(v=0, u=1, w=int(order[i]), start=1, stop=6, carriers=list(range(16)), extended=False)
            for i in range(2, k)
        ]
        survivors, _ = exchange._cap_exchange_candidates(trials, path_states, calls, kept, k)
        return {int(order[c["w"]]) for c in survivors}

    order = np.arange(k)
    baseline = selected(order, haps, states)
    assert len(baseline) == 8 and len({9, 10} & baseline) == 1
    assert selected(order, 1 - haps, states) == baseline
    swapped = np.arange(k)
    swapped[9:] = [10, 9]
    after = states.copy()
    after[:, 0] = idx[0, swapped[weights]]
    assert selected(swapped, haps[swapped], after) == baseline

    # Two indistinguishable roles do not justify arbitrarily retaining one of them.
    haps[10] = haps[9]
    assert selected(order, haps, states) == set(range(2, 9))
