"""Optimized read-state recurrences agree with the retained NumPy reference."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
from haplotype_reconstruction.science.shared import reads


@pytest.mark.parametrize("minor,loss", [(0, 0.0), (0, 0.14), (1, 0.14)])
def test_compiled_class_laws_follow_the_reference_with_zero_shallow_and_deep_counts(minor, loss):
    depth = np.array([[0, 2, 3, 4, 6, 2], [1, 4, 1, 2, 3, 5]])
    alt = np.array([[0, 1, 1, 2, 1, 0], [0, 3, 1, 0, 1, 2]])
    errors = np.array([0.01, 0.04])
    covering = np.array([1.5, 2.25])
    gaps = np.array([0, 4, 8, 20, 15, 40])
    law = reads.ReadSurvival(np.array([32.0, 88.0]), np.array([0.014, 0.005]), loss, "fitted")
    parameters = ReadStateParameters(offsets=3, deep_tail=0.09)
    tables = reads.build_tables(gaps, law, covering, 12, minor, parameters)
    posterior, compiled, covering_depth = reads.offset_operators_fast(depth, covering, loss, tables)
    assert_allclose(posterior.sum(axis=2), 1.0, atol=1e-10)
    if loss == 0:
        assert_allclose(posterior[..., 0], 1.0, atol=1e-10)
    else:
        assert np.max(posterior[..., 1:]) > 0.01

    assert_allclose(compiled.sum(axis=-1), 1.0, atol=1e-10)
    site_law = reads.site_laws(posterior, covering_depth, tables)
    assert_allclose(reads.site_laws_fast(posterior, covering_depth, np.arange(depth.shape[1]), tables), site_law, atol=1e-10)
    assert_allclose(np.einsum("lsx,lsxy->lsy", site_law[:-1], compiled[1:]), site_law[1:], atol=1e-10)
    kept = [True, False, True, False, False, True]
    composed = reads.compose_operators_fast(compiled, kept)
    # Direct matrix composition reference for kept sites [0, 2, 5]:
    expected_composed = np.empty_like(composed)
    expected_composed[0] = compiled[0]
    expected_composed[1] = np.einsum("sxy,syz->sxz", compiled[1], compiled[2])
    expected_composed[2] = np.einsum("sab,sbc,scd->sad", compiled[3], compiled[4], compiled[5])
    assert_allclose(composed, expected_composed, atol=1e-10)

    ref = depth - alt
    lik = reads.class_likelihoods_fast(ref, alt, errors, posterior, tables)
    assert np.all((0.0 <= lik) & (lik <= 1.0 + 1e-10))


def _depth_table_ref(survival: float, arrivals: float, nmax: int) -> np.ndarray:
    """Reference P(N' | N) [nmax + 1, nmax + 1]: Bin(N, survival) survivors + Poisson(2 * arrivals)."""
    from scipy.stats import poisson

    rows = [law[: k + 1] for k, law in enumerate(reads.survivor_laws(survival, nmax))]
    new = poisson.pmf(np.arange(nmax + 1), 2.0 * arrivals)
    table = np.empty((len(rows), len(new)))
    for k, law in enumerate(rows):
        table[k] = np.convolve(law, new)[: len(new)]
    return table


def _class_table_ref(survival: float, arrivals: float, nmax: int, minor: int) -> np.ndarray:
    """Reference [N, N', C, C] depth-conditioned class transition table."""
    from scipy.stats import poisson

    rows = [law[: k + 1] for k, law in enumerate(reads.survivor_laws(survival, nmax))]
    new = poisson.pmf(np.arange(nmax + 1), arrivals)
    one = np.empty((len(rows), len(new)))
    for k, law in enumerate(rows):
        one[k] = np.convolve(law, new)[: len(new)]
    cls, n_classes = reads.split_class_map(nmax, minor)
    within, law = reads.split_weights(nmax, cls, n_classes)
    next_total, next_first = np.nonzero(np.tril(np.ones((nmax + 1, nmax + 1), dtype=bool)))
    target = next_total * n_classes + cls[next_total, next_first]
    table = np.zeros((nmax + 1, nmax + 1, n_classes, n_classes))
    for total in range(nmax + 1):
        first = np.arange(total + 1)
        joint = one[first][:, next_first] * one[total - first][:, next_total - next_first]
        lump = np.zeros((n_classes, total + 1))
        lump[cls[total, first], first] = within[total, first]
        from_class = lump @ joint
        for c in range(n_classes):
            row = np.bincount(target, weights=from_class[c], minlength=(nmax + 1) * n_classes).reshape(
                nmax + 1, n_classes
            )
            mass = row.sum(axis=1, keepdims=True)
            table[total, :, c, :] = np.where(mass > 0, row / np.where(mass > 0, mass, 1.0), law)
    return table


def test_shared_table_build_reuses_the_same_homologue_laws_as_the_reference():
    params = ReadStateParameters(offsets=2)
    law = reads.ReadSurvival(np.array([100.0]), np.array([0.01]), 0.05, "fitted")
    covering = np.array([2.0, 2.25])
    cache = {}
    tables = reads.build_tables(np.array([0, 12, 17]), law, covering, 6, 1, params, cache=cache,
                                cache_bytes=2**20)
    for bin_index, values in tables.classes.items():
        survival = 1.0 - min(params.survival_step ** float(bin_index), 1.0)
        mu = np.maximum(np.rint(covering / params.depth_step) * params.depth_step, params.minimum_arrival_depth)
        for i, mean in enumerate(mu):
            incoming = mean * (1 - survival)
            assert_allclose(tables.depth[bin_index][i], _depth_table_ref(survival, incoming, 6), atol=1e-10)
            assert_allclose(values[i], _class_table_ref(survival, incoming, 6, 1), atol=1e-10)
    shallower = reads.build_tables(np.array([0, 12, 17]), law, covering, 4, 1, params, cache=cache,
                                  cache_bytes=2**20)
    for b, table in shallower.classes.items():
        assert_array_equal(table, tables.classes[b][:, :5, :5])  # stored cache array slice


def test_class_batched_contractions_equal_the_per_class_stages():
    """read_chain's class-batched and fused contractions (_sum_stage_classes, _transposed_sum_classes,
    _transposed_parts_fused) match the per-class reference stages (_sum_stage_x, _transposed_sum_x,
    _transposed_parts_x) within floating-point associativity (rtol=1e-9, atol=1e-10)."""
    from haplotype_reconstruction.science.painting import fidelity, read_chain

    capable = np.array([1, 0, 1, 1, 0], dtype=np.int64)
    tracks = fidelity.track_states(capable)
    labels, fids, error_of = (np.array(x, dtype=np.int64) for x in (tracks.labels, tracks.fidelity, tracks.error_of))
    for x in (labels, fids, error_of):
        x.setflags(write=False)
    n, classes, lab = tracks.n_track, 7, len(capable)
    rng = np.random.default_rng(3)
    stride, offset = classes + 3, 5
    values = rng.random(offset + n * stride)
    fwd_offset, fwd_stride = 3, classes + 2
    forward_edge = rng.random(fwd_offset + n * fwd_stride)
    columns = np.array([[values[offset + y * stride + c] for y in range(n)] for c in range(classes)])
    fwd_cols = np.array([[forward_edge[fwd_offset + y * fwd_stride + c] for y in range(n)] for c in range(classes)])
    # one edge of the reset process (reset 0.03 onto a random destination law) and of the panel-error chain
    destination = rng.dirichlet(np.ones(lab))
    stay, move = 1.0 - 0.03 * (1.0 - destination), 0.03 * destination
    a, b = 0.02, 0.3
    efid = np.array([[1.0 - a, a], [b, 1.0 - b]])
    estat = np.array([b / (a + b), a / (a + b)])
    args = (labels, fids, error_of, capable, stay, move, efid, estat)

    out = np.full(2 + n * classes, np.nan)
    read_chain._sum_stage_classes(values, offset, stride, out, 2, *args, np.empty(classes), np.empty((lab, classes)))
    out2 = np.full(2 + n * classes, np.nan)
    read_chain._transposed_sum_classes(values, offset, stride, out2, 2, *args, np.empty(classes),
                                       np.empty((lab, classes)))
    new_bwd = np.full(4 + n * classes, np.nan)
    stats_w = read_chain._transposed_parts_fused(
        values, offset, stride, forward_edge, fwd_offset, fwd_stride,
        new_bwd, 4, classes, True, *args, np.empty((3, classes)), np.empty((3, lab, classes)),
    )
    untouched = np.full(4 + n * classes, -999.0)
    stats_nw = read_chain._transposed_parts_fused(
        values, offset, stride, forward_edge, fwd_offset, fwd_stride,
        untouched, 0, 0, False, *args, np.empty((3, classes)), np.empty((3, lab, classes)),
    )
    assert_array_equal(untouched, np.full(4 + n * classes, -999.0))
    assert_allclose(stats_nw, stats_w, rtol=1e-9, atol=1e-10)

    # Dense reference one-track transition matrix T[y, z] and its event masks.
    trans = np.zeros((n, n), dtype=np.float64)
    for y in range(n):
        ly, fy = int(labels[y]), int(fids[y])
        for z in range(n):
            lz, fz = int(labels[z]), int(fids[z])
            if ly == lz:
                trans[y, z] = stay[lz] * efid[fy, fz] if capable[lz] else (stay[lz] if fy == fz == 0 else 0.0)
            else:
                trans[y, z] = move[lz] * estat[fz] if capable[lz] else (move[lz] if fz == 0 else 0.0)
    moved_mask = labels[:, None] != labels[None, :]
    cap_z = (capable[labels] == 1)[None, :]
    cap_y = (capable[labels] == 1)[:, None]
    exp_stats = np.zeros(8)
    background = lab - 1
    for c in range(classes):
        col = columns[c]
        assert_allclose(out[2:].reshape(n, classes)[:, c], col @ trans, rtol=1e-9, atol=1e-10)
        bwd_ref = trans @ col
        assert_allclose(out2[2:].reshape(n, classes)[:, c], bwd_ref, rtol=1e-9, atol=1e-10)
        assert_allclose(new_bwd[4:].reshape(n, classes)[:, c], bwd_ref, rtol=1e-9, atol=1e-10)
        a_col = fwd_cols[c]
        exp_stats[0] += float(a_col @ ((trans * moved_mask) @ col))
        exp_stats[1] += float(a_col @ ((trans * moved_mask * cap_z * (fids[None, :] == 1)) @ col))
        exp_stats[2] += float(a_col @ ((trans * moved_mask * cap_z * (fids[None, :] == 0)) @ col))
        exp_stats[3] += float(a_col @ ((trans * (~moved_mask) * cap_y * (fids[:, None] == 0) * (fids[None, :] == 1)) @ col))
        exp_stats[4] += float(a_col @ ((trans * (~moved_mask) * cap_y * (fids[:, None] == 1) * (fids[None, :] == 0)) @ col))
        exp_stats[5] += float(a_col @ ((trans * (~moved_mask) * cap_y * (fids[:, None] == 0) * (fids[None, :] == 0)) @ col))
        exp_stats[6] += float(a_col @ ((trans * (~moved_mask) * cap_y * (fids[:, None] == 1) * (fids[None, :] == 1)) @ col))
        bg_stay = (~moved_mask) * (labels[:, None] == background) * (fids[:, None] == 0) * (fids[None, :] == 0)
        exp_stats[7] += float(a_col @ ((trans * bg_stay) @ col))
    assert_allclose(stats_w, exp_stats, rtol=1e-9, atol=1e-10)


def test_check_zero_loss_keeps_the_carry_for_the_refit():
    """BUG-06 regression: when check_zero_loss corrects a library's loss it keeps the library's memoryless carry.
    The carry length is refitted at the corrected loss by the read state on the read-sharing curve (next test)."""
    from haplotype_reconstruction.science.shared.read_loss import check_zero_loss

    rng = np.random.default_rng(42)
    params = ReadStateParameters(loss_cluster_bp=1000)
    pos_list = []
    for b in range(12):
        base = b * 5000 + 10
        pos_list.extend([base, base + 1, base + 3, base + 4, base + 6, base + 7, base + 50, base + 51, base + 200])
    positions = np.asarray(pos_list, dtype=np.int64)
    n_samples, n_sites = 10, len(positions)
    depth = np.zeros((n_samples, n_sites), dtype=np.int32)
    for s in range(n_samples):
        for b in range(12):
            base = b * 5000 + 10
            n_reads = int(rng.choice([2, 18]))
            starts = base - 100 + rng.integers(0, 350, size=n_reads * 4)
            ends = starts + 150
            for st, en in zip(starts, ends, strict=True):
                lo = int(np.searchsorted(positions, st))
                hi = int(np.searchsorted(positions, en))
                if hi > lo:
                    depth[s, lo:hi] += (rng.random(hi - lo) >= 0.25).astype(np.int32)
    edges = np.array([0.5, 2.5, 5.5, 60.0, 300.0, 2000.0], dtype=np.float64)
    grid = np.array([20.0, 80.0, 150.0, 500.0, 5000.0, 50000.0], dtype=np.float64)
    law = reads.ReadSurvival(grid=grid, weights=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 50000.0]),
                             loss=0.0, status="fitted", fitted_loss=-0.05, carry_bp=30_000.0)
    corrected, info = check_zero_loss(law, depth, np.arange(n_samples), positions, edges, params, z=2.0)
    assert info is not None and info["status"] == "corrected", f"Expected corrected, got {info}"
    assert corrected.loss > 0.05
    assert corrected.carry_bp is not None, "BUG-06 regression: the corrected law lost its carry"
    # The carry length is refitted by the caller on the library's read-sharing curve (reads.refit_carry, below);
    # check_zero_loss keeps it (the adjacent-site statistics it sees cannot place a long-read length).
    assert corrected.carry_bp == law.carry_bp  # an unchanged copy: exact by construction


def test_refit_carry_recovers_the_carry_at_the_corrected_level():
    """reads.refit_carry (Z01): on a read-sharing curve of a memoryless law with loss delta, level (1 - delta) and carry
    L, the refit at the true loss recovers L, and fit_survival's own carry is the same computation at the law's loss.
    The curve is noiseless, so the fitted length agrees within the bounded optimiser's tolerance (rtol 1e-3)."""
    from types import SimpleNamespace

    carry, delta = 26_000.0, 0.05
    edges = np.concatenate(([0.0], np.geomspace(100.0, 4.0e6, 40)))
    low, high = edges[:-1], edges[1:]
    span = high - low
    excess = (1.0 - delta) * np.exp(-low / carry) * (-np.expm1(-span / carry)) / (span / carry)
    sharing = SimpleNamespace(edges=edges, excess=excess, standard_error=np.full(len(excess), 1e-3),
                              pairs=np.ones(len(excess), dtype=np.int64))
    np.testing.assert_allclose(reads.refit_carry(sharing, delta), carry, rtol=1e-3)
    # A zero-loss fit of the same curve (the law before check_zero_loss) lands on a different carry: the refit matters.
    assert abs(reads.refit_carry(sharing, 0.0) - carry) / carry > 0.02
