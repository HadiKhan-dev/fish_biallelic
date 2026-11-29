"""RC05: exact normalised block messages (full, in-place update, lexicographic); RC06: reversed-orientation stored
messages by clamping the forward recursion."""

import numpy as np
import pytest

from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("rc05", "rc06")

# Messages are max-plus sums over ~20 sites: 1e-9 nats absolute is far above rounding (1e-13) and below any gain
# threshold (2^-9 nats).
ATOL = 1e-9


def _component(seed):
    syn = B.make_component(seed, founders=3, blocks=5, sites=4, samples=6, missing=0.25, uncalled=0.15)
    return syn, B.workspace(syn)


@pytest.mark.parametrize("seed", [51, 52])
def test_forward_and_backward_messages_recombine_to_the_score_at_every_boundary(seed):
    syn, ws = _component(seed)
    rows = np.random.default_rng(seed).integers(0, 3, size=(3, 5))
    m = B.messages(ws, rows)
    F = B.raw_scores(ws, rows)
    blocks = rows.shape[1]
    for b in range(blocks + 1):
        total = (
            np.max(m["fwd"][b] + m["bwd"][b], axis=1)
            + m["fscale"][:b].sum(axis=0)
            + m["bscale"][b:].sum(axis=0)
        )
        np.testing.assert_allclose(total, F, rtol=0, atol=ATOL, err_msg=f"boundary {b}")


def test_messages_are_normalised_to_maximum_zero():
    syn, ws = _component(53)
    m = B.messages(ws, np.asarray(syn.component.rows, np.int64))
    # Normalisation subtracts the maximum (x - x = +0): exactly zero by construction, no negative zero.
    fmax = m["fwd"][1:].max(axis=2)
    bmax = m["bwd"][:-1].max(axis=2)
    assert np.all(fmax == 0.0) and np.all(bmax == 0.0)
    assert not np.any(np.signbit(fmax)) and not np.any(np.signbit(bmax))


@pytest.mark.parametrize("changed_block", [0, 2, 4])
def test_in_place_update_equals_the_full_messages_of_the_new_panel(changed_block):
    from haplotype_reconstruction.science.assembly.refinement.messages import update_messages
    from haplotype_reconstruction.science.assembly.refinement.objective import selected_alleles

    syn, ws = _component(54)
    old = np.asarray(syn.component.rows, np.int64)
    new = old.copy()
    new[1, changed_block] = (new[1, changed_block] + 1) % 3
    m = B.messages(ws, old)
    fwd, bwd, fscale, bscale = (m[key].copy() for key in ("fwd", "bwd", "fscale", "bscale"))
    changed = np.zeros(old.shape[1], np.bool_)
    changed[changed_block] = True
    haps = selected_alleles(ws.leaves, ws.offsets, new)
    update_messages(haps, ws.windows.view(3), ws.offsets, changed, fwd, bwd, fscale, bscale, True, 0, ws.samples)
    full = B.messages(ws, new)
    # Identical site steps on the update and full routes (RC05): 1e-12 nats is far above last-bit drift.
    for key, value in (("fwd", fwd), ("bwd", bwd), ("fscale", fscale), ("bscale", bscale)):
        np.testing.assert_allclose(value, full[key], rtol=0, atol=1e-10, err_msg=key)


def test_lexicographic_messages_have_the_plain_scores():
    """Plain and lexicographic recursions return bitwise equal primary values (RS02); their switch costs are >= 0."""
    syn, ws = _component(55)
    rows = np.asarray(syn.component.rows, np.int64)
    plain = B.messages(ws, rows)
    lex = B.messages(ws, rows, lex=True)
    for key in ("fwd", "bwd", "fscale", "bscale"):
        np.testing.assert_array_equal(lex[key], plain[key])  # documented bitwise equality (RS02, RS10)
    assert np.all(lex["fcnt"] >= 0) and np.all(lex["bcnt"] >= 0)


def test_block_maximum_takes_the_first_state_attaining_it():
    from haplotype_reconstruction.science.assembly.refinement.messages import max_lead

    row = np.array([-3.0, 0.0, -1.0, 0.0, -2.0, 0.0, -5.0, -0.5, 0.0, -1.0])
    value, lead = max_lead(row)
    assert value == 0.0 and lead == 1


def _reversed_stored(ws, rows):
    """The reversed orientation's stored (backward) messages computed directly by its own recursion."""
    from haplotype_reconstruction.science.assembly.refinement import messages as kernels
    from haplotype_reconstruction.science.assembly.refinement.workspace import Orientation

    orientation = Orientation(ws, True)
    K, Bn = rows.shape
    S, Q = ws.samples, K * (K + 1) // 2
    haps = orientation.haps(rows[:, ::-1])
    fwd, bwd = np.zeros((Bn + 1, S, Q)), np.zeros((Bn + 1, S, Q))
    fs, bs = np.zeros((Bn, S)), np.zeros((Bn, S))
    kernels.messages(haps, orientation.window(K), orientation.offsets, 0, S, fwd, bwd, fs, bs)
    return bwd


@pytest.mark.parametrize("seed", [56, 57])
def test_reversed_stored_messages_are_the_clamped_forward_recursion(seed):
    """out[B - c] = carried forward message at c taken through the transition entering the sample's next informative
    site, renormalised: mathematically the reversed orientation's own stored message (rounding may differ)."""
    from haplotype_reconstruction.science.assembly.refinement.messages import boundary_costs, clamp_reverse

    syn, ws = _component(seed)
    rows = np.random.default_rng(seed).integers(0, 3, size=(3, 5))
    m = B.messages(ws, rows)
    clamped = clamp_reverse(m["fwd"], boundary_costs(m["win"], ws.offsets))
    direct = _reversed_stored(ws, rows)
    # Same max-plus quantity by another recursion order: 1e-9 nats.
    np.testing.assert_allclose(clamped, direct, rtol=0, atol=ATOL)


def test_reversed_orientation_scores_the_same_objective():
    """The reversed orientation reads the same evidence with its own switch costs (the forward cost of the next
    informative site, RC02): a panel's per-sample scores do not depend on the orientation."""
    from haplotype_reconstruction.science.assembly.refinement.objective import score_panel
    from haplotype_reconstruction.science.assembly.refinement.workspace import Orientation

    syn, ws = _component(58)
    rows = np.random.default_rng(58).integers(0, 3, size=(3, 5))
    orientation = Orientation(ws, True)
    haps = orientation.haps(rows[:, ::-1])
    reverse = score_panel(haps, orientation.window(3), [(0, ws.samples, 1)], 1 << 31, B.team())
    np.testing.assert_allclose(reverse, B.raw_scores(ws, rows), rtol=0, atol=ATOL)
