"""Traceback horizon and shared crossover attribution."""

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.refinement import acceptance
from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs
from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("refinement:rs10")


def test_sparse_tail_cannot_erase_only_witness_to_a_shared_switch():
    n_blocks, n_sites = 12, 32
    truth = np.zeros((3, n_blocks * n_sites), np.int8)
    truth[1] = 1
    truth[2, ::2] = 1
    labels = np.zeros((2, 2, n_blocks), np.int64)
    labels[:, :, 5] = 1
    labels[0, :, 6:] = 2
    syn = B.make_component(
        44815, founders=3, blocks=n_blocks, sites=n_sites, samples=2, truth=truth, labels=labels,
    )
    # Both remove 0→1 after the edit. The first carrier switches to 2 in both
    # paths and settles. The second has no subsequent genotype information.
    syn.evidence[1, 6 * n_sites:] = 1
    engine = B.engine(B.workspace(syn))
    team = B.team()
    rows = syn.component.rows.astype(np.int64)
    haps = engine.forward.haps(rows)
    fwd, bwd, fcnt, bcnt, _, _ = engine._full_messages(rows, True, team)
    stored = bwd.source(private_view=True)
    win = engine.window(engine.forward, 3, team)
    first, second = unordered_pairs(3)
    perm = np.arange(len(first))
    trial = rows.copy()
    trial[0, 5] = 1
    gains = engine.per_sample(trial, team) - engine.per_sample(rows, team)
    assert np.all(gains > 1)

    def charge(width):
        z = np.zeros((1, 1, 1))
        ahead = acceptance.Ahead(False, 0, -1, z.copy(), z.copy())
        chain = acceptance.Chain(False, 0, 0, z.copy(), z.copy(), np.zeros((1, 1)))
        cbuf = (z.copy(), z.copy(), np.zeros((1, 1)), np.array([0, -1]))
        shared, _, _, _, lo, hi, *_ = acceptance._uncredited_switches_impl(
            haps, engine.forward.leaves, win, engine.forward.offsets, 5, 0, 5, 6, np.array([1]), 0,
            gains, -gains, 0, fwd.data[:1], fcnt[:1], stored, bcnt, perm, False, fwd.data[5], fcnt[5],
            first, second, chain, chain, np.zeros(n_blocks, bool), ahead, np.zeros(len(acceptance.ACC_KEYS)),
            False, np.arange(3), False, perm, perm, np.zeros(0, np.int64), 0, cbuf, width, True,
        )
        return shared, hi - lo

    short, span = charge(2)
    full, extended = charge(0)
    assert span < extended
    np.testing.assert_allclose(full, gains.sum(), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(short, full, atol=1e-6, rtol=1e-6)
