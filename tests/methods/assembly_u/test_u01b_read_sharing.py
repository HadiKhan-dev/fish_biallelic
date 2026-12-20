"""u01 (read sharing): the read-sharing correction of assembly's scoring view (science.assembly.evidence, release 4.35).

Spec (the evidence module and docs/methods/assembly.md#read-sharing). Per sample, with ACTIVE sites the objective
sites at which the sample's uncorrected centred likelihoods are informative, and s_h the single-homologue diagonal
entries of the three-class read operators composed from the sample's previous active site: phi_j is the stay
probability, the mean of s_1 and s_2, clipped to [0, 1] (0 at a sample's first active site and for an uncorrected
sample). At a cell that looks homozygous (max(L0, L2) > L1), with phi_j > 0, whose previous informative cell of the
sample also looked homozygous,

    L'(1) = L(1) (max(L0, L2) / L(1)) ** phi_j,

L(0) and L(2) unchanged, then the centred view of the corrected triple. Every other cell of the scoring view, and
the whole neutral view, are the uncorrected ones.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.assembly.evidence import (
    AssemblyEvidence,
    ReadMemory,
    _apply_read_memory,
    _read_stay,
)

pytestmark = pytest.mark.method_unit("u01")

N, L = 6, 90
# The scoring view is float32: a corrected cell is one pow, a few products and a division in float64, cast once.
# 1e-6 relative is above float32 rounding (6e-8) and far below any evidence scale.
VIEW = dict(rtol=1e-6, atol=0.0)


def _inputs(rng, *, samples=N, sites=L):
    likelihoods = rng.dirichlet([0.4, 0.4, 0.4], size=(samples, sites))
    observed = rng.random((samples, sites)) < 0.8
    kept = rng.random(sites) < 0.9
    loo = rng.dirichlet([2.0, 2.0, 2.0], size=(samples, sites))[:, :, [0, 2]].astype(np.float32)
    positions = np.arange(sites, dtype=np.int64) * 11 + 5
    objective = kept & (rng.random(sites) < 0.9)
    return positions, likelihoods, observed, kept, loo, objective


def _chain(rng, samples, sites):
    """(operators [L, n, 3, 3], class laws [L, n, 3]) of a chain whose reads are kept with a random probability per
    sample and site: read depths 1 to 4 (each single-homologue class has 2^-n of the class law), and every operator
    row is its stay part plus the next site's law."""
    depth = rng.integers(1, 5, size=(sites, samples)).astype(np.float64)
    single = 0.5**depth
    laws = np.ascontiguousarray(np.stack((1.0 - 2.0 * single, single, single), axis=-1))
    keep = rng.random((sites, samples))
    operators = (1.0 - keep)[..., None, None] * laws[:, :, None, :] + keep[..., None, None] * np.eye(3)
    return np.ascontiguousarray(operators), laws


def _memory(objective, operators, uncorrected=None, report=None, laws=None):
    def batch(first, stop):
        flags = np.zeros(stop - first, bool) if uncorrected is None else np.asarray(uncorrected[first:stop], bool)
        if laws is not None:
            return flags, np.ascontiguousarray(operators[:, first:stop]), np.ascontiguousarray(laws[:, first:stop])
        return flags, np.ascontiguousarray(operators[:, first:stop])

    return ReadMemory(objective, batch, report)


def _build(inputs, memory=None, *, eps=0.01, misread=0.0):
    positions, likelihoods, observed, kept, loo, _ = inputs
    return AssemblyEvidence.from_likelihoods(
        positions, likelihoods, observed, kept, "id", loo=loo, outlier_rate=eps, allele_misread=misread,
        memory=memory,
    )


def _misread(l0, l1, l2, d):
    same, one, both = (1 - d) ** 2, d * (1 - d), d * d
    return (same * l0 + 2 * one * l1 + both * l2, one * (l0 + l2) + (same + both) * l1, both * l0 + 2 * one * l1 + same * l2)


def _stay(carry):
    """The stay probability of the module docstring from the composed operator."""
    return 0.5 * (carry[1, 1] + carry[2, 2])


def _smooth_info(v):
    v0, v1, v2 = float(v[0]), float(v[1]), float(v[2])
    v_max = max(v0, v1, v2)
    v_min = min(v0, v1, v2)
    if not (v_max > 0.0):
        return 0.0
    s = min(max(((v_max - v_min) / v_max) / 1e-3, 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


def _hom_weight(l0, l1, l2):
    best = max(l0, l2)
    l_max = max(best, l1)
    if not (l_max > 0.0):
        return 0.5
    delta = 1e-12 * l_max
    z = np.log((best + delta) / (l1 + delta)) / 0.10
    return 1.0 if z > 40.0 else (0.0 if z < -40.0 else 1.0 / (1.0 + np.exp(-z)))


def _reference(inputs, base, operators, uncorrected, eps, misread, laws=None):
    """The B-042 + D05-05/D05-06 smooth bidirectional chromosome-mirror-symmetric rule in plain Python."""
    _, likelihoods, _, _, loo, objective = inputs
    n_samples, n_sites = base.shape[:2]
    expected = base.astype(np.float64)
    changed = np.zeros((n_samples, n_sites), bool)
    phi_left = np.zeros((n_samples, n_sites), np.float32)
    phi_right = np.zeros((n_samples, n_sites), np.float32)
    for s in range(n_samples):
        if uncorrected[s]:
            continue
        carry, active_f = np.zeros((3, 3)), False
        for j in range(n_sites):
            if active_f:
                carry = carry @ operators[j, s]
            w = _smooth_info(base[s, j]) if objective[j] else 0.0
            if w > 0.0:
                if active_f:
                    phi_left[s, j] = np.float32(w * min(max(_stay(carry), 0.0), 1.0))
                carry = (1.0 - w) * carry + w * np.eye(3)
                active_f = True
        carry_r, active_r = np.zeros((3, 3)), False
        for j in range(n_sites - 1, -1, -1):
            if active_r:
                carry_r = operators[j + 1, s] @ carry_r
            w = _smooth_info(base[s, j]) if objective[j] else 0.0
            if w > 0.0:
                if active_r:
                    if laws is not None:
                        r1 = min(max(float(laws[j, s, 1]) * carry_r[1, 1], 0.0), 1.0)
                        r2 = min(max(float(laws[j, s, 2]) * carry_r[2, 2], 0.0), 1.0)
                        phi_right[s, j] = np.float32(w * 0.5 * (r1 + r2))
                    else:
                        phi_right[s, j] = np.float32(w * min(max(_stay(carry_r), 0.0), 1.0))
                carry_r = (1.0 - w) * carry_r
                if laws is not None:
                    carry_r[1, 1] += w / (float(laws[j, s, 1]) + 1e-12)
                    carry_r[2, 2] += w / (float(laws[j, s, 2]) + 1e-12)
                else:
                    carry_r[1, 1] += w
                    carry_r[2, 2] += w
                active_r = True
    for s in range(n_samples):
        w_info = np.array([_smooth_info(base[s, j]) for j in range(n_sites)], dtype=np.float64)
        hom_w = np.zeros(n_sites, dtype=np.float64)
        h_left = np.zeros(n_sites, dtype=np.float64)
        prev_hom = 0.0
        for j in range(n_sites):
            h_left[j] = prev_hom
            if w_info[j] > 0.0:
                l0, l1, l2 = likelihoods[s, j]
                hom_w[j] = _hom_weight(l0, l1, l2)
                prev_hom = w_info[j] * hom_w[j] + (1.0 - w_info[j]) * prev_hom
        next_hom = 0.0
        for j in range(n_sites - 1, -1, -1):
            hr = next_hom
            if w_info[j] > 0.0:
                next_hom = w_info[j] * hom_w[j] + (1.0 - w_info[j]) * next_hom
                l0, l1, l2 = likelihoods[s, j]
                best = max(l0, l2)
                if best > l1 and best > 0.0:
                    phi = 0.5 * (float(phi_left[s, j]) * h_left[j] + float(phi_right[s, j]) * hr)
                    if phi > 0.0:
                        delta_l1 = 1e-12 * best
                        l1_reg = l1 + delta_l1
                        l1_new = l1 + (np.exp((1.0 - phi) * np.log(l1_reg) + phi * np.log(best + delta_l1)) - l1_reg)
                        q0, q2 = float(loo[s, j, 0]), float(loo[s, j, 1])
                        background = (q0 * l0 + max((1.0 - q0) - q2, 0.0) * l1_new + q2 * l2) + 1e-12 * (l0 + l1_new + l2)
                        expected[s, j] = (1.0 - eps) * np.array(_misread(l0, l1_new, l2, misread)) / background + eps
                        changed[s, j] = True
    return expected, changed


@pytest.mark.parametrize("misread", [0.0, 0.004])
def test_scoring_view_follows_the_rule_and_the_neutral_view_is_never_corrected(rng, misread):
    inputs = _inputs(rng)
    operators, _ = _chain(rng, N, L)
    uncorrected = np.zeros(N, bool)
    reports = []
    base = _build(inputs, misread=misread)
    view = _build(inputs, _memory(inputs[5], operators, uncorrected, reports.append), misread=misread)
    expected, changed = _reference(inputs, base.scoring, operators, uncorrected, 0.01, misread)
    assert changed.sum() > 50, "the fixture must exercise the correction"
    # neutral: the same kernel pass with or without the chain (equal by construction)
    assert np.array_equal(view.neutral, base.neutral)
    assert view.corrected and not base.corrected
    assert_allclose(view.scoring, expected, **VIEW)
    # cells the rule does not change are the uncorrected cells themselves (never rewritten: exact)
    assert np.array_equal(view.scoring[~changed], base.scoring[~changed])
    # a corrected heterozygote is never below the uncorrected one relative to the better homozygote
    ratio = view.scoring[..., 1] / np.maximum(view.scoring[..., 0], view.scoring[..., 2])
    assert np.all(ratio[changed] >= (base.scoring[..., 1] / np.maximum(base.scoring[..., 0], base.scoring[..., 2]))[changed])
    # the report counts the cells whose float32 values changed (the same arrays: exact by construction)
    differ = int((view.scoring != base.scoring).any(axis=2).sum())
    assert reports == [dict(samples=N, deep=0, eligible=reports[0]["eligible"], corrected=differ, stay=reports[0]["stay"])]
    assert 0 < differ <= changed.sum() <= reports[0]["eligible"] and 0.0 < reports[0]["stay"] <= differ


def test_without_memory_and_for_uncorrected_samples_the_view_is_the_uncorrected_one(rng):
    inputs = _inputs(rng)
    operators, _ = _chain(rng, N, L)
    base = _build(inputs)
    # every sample uncorrected (bypassing the read state): phi is 0 everywhere, no cell is rewritten (exact by
    # construction)
    every = _build(inputs, _memory(inputs[5], operators, np.ones(N, bool)))
    assert np.array_equal(every.scoring, base.scoring) and np.array_equal(every.neutral, base.neutral)
    # one uncorrected sample among corrected ones keeps its own cells bit for bit
    flags = np.zeros(N, bool)
    flags[2] = True
    mixed = _build(inputs, _memory(inputs[5], operators, flags))
    assert np.array_equal(mixed.scoring[2], base.scoring[2])
    assert (mixed.scoring != base.scoring).any(axis=(1, 2)).sum() == N - 1


def test_the_stay_probability_is_the_class_law_without_shared_reads_and_one_when_every_read_is_kept(rng):
    inputs = _inputs(rng)
    _, laws = _chain(rng, N, L)
    base = _build(inputs)
    phi_left = np.empty((N, L), np.float32)
    phi_right = np.empty((N, L), np.float32)
    none = np.zeros(N, bool)
    every_site = np.ones(L, bool)
    seen = np.ascontiguousarray(np.full((N, L, 3), (0.5, 0.2, 0.3), np.float32))  # informative everywhere: one gap each
    # no shared read: every operator row is the next site's class law, so over one gap s_h = law_j(h): the stay
    # probability is the single-homologue mass of the law (the classes persist by chance), not zero
    memoryless = np.ascontiguousarray(np.broadcast_to(laws[:, :, None, :], (L, N, 3, 3)))
    _read_stay(seen, every_site, none, memoryless, laws, phi_left, phi_right)
    # float32 store of one float64 sum of two entries: 1e-6 relative is above its rounding
    assert_allclose(phi_left[:, 1:], (0.5 * (laws[1:, :, 1] + laws[1:, :, 2])).T, rtol=1e-6, atol=0.0)
    assert_allclose(phi_right[:, :-1], (0.5 * (laws[:-1, :, 1] + laws[:-1, :, 2])).T, rtol=1e-6, atol=0.0)
    assert np.all(phi_left[:, 0] == 0.0) and np.all(phi_right[:, -1] == 0.0) and phi_left[:, 1:].min() >= 0.5**4
    # such a chain is corrected by that mass (a library without read sharing takes the correction)
    view = _build(inputs, _memory(inputs[5], memoryless, laws=laws))
    assert view.corrected and (view.scoring != base.scoring).any(axis=2).sum() > 50
    # every read kept: identity operators, s_h = 1 at every site after the first (exact: products of 0 and 1)
    kept = np.ascontiguousarray(np.broadcast_to(np.eye(3), (L, N, 3, 3)))
    empty_laws = np.empty((0, 0, 0), np.float64)
    _read_stay(seen, every_site, none, kept, empty_laws, phi_left, phi_right)
    assert np.all(phi_left[:, 1:] == 1.0) and np.all(phi_left[:, 0] == 0.0)
    assert np.all(phi_right[:, :-1] == 1.0) and np.all(phi_right[:, -1] == 0.0)


def test_the_gate_charges_a_homozygous_look_in_full_after_a_site_that_showed_both_alleles():
    hom0, hom2, het = (0.90, 0.09, 0.01), (0.01, 0.09, 0.90), (0.05, 0.90, 0.05)
    cells = [hom0, hom0, het, hom2, hom2, hom0, (1 / 3, 1 / 3, 1 / 3), hom0]
    likelihoods = np.array([cells])
    sites = len(cells)
    loo = np.full((1, sites, 2), 0.3, np.float32)
    inputs = (np.arange(sites, dtype=np.int64), likelihoods, np.ones((1, sites), bool), np.ones(sites, bool), loo,
              np.ones(sites, bool))
    # two reads per site (each single-homologue class has a quarter of the law), 80 % of the class kept per gap
    law = np.array([0.5, 0.25, 0.25])
    operators = np.tile(0.2 * law + 0.8 * np.eye(3), (sites, 1, 1, 1))
    laws = np.tile(law, (sites, 1, 1))
    base = _build(inputs)
    view = _build(inputs, _memory(inputs[5], operators, laws=laws))
    changed = (view.scoring != base.scoring).any(axis=2)[0]
    # B-042 bidirectional gate: het (2) and uninformative (6) are unchanged; every homozygous site adjacent
    # (left or right across uninformative gaps) to another homozygous look is corrected symmetrically.
    assert changed.tolist() == [True, True, False, True, True, True, False, True]
    # At site 1 (left hom0, right het): phi = 0.5 * (stay + 0); at site 4 (both neighbors hom): phi = stay.
    stay = 0.8 + 0.2 * 0.25
    l1_half = 0.09 * (0.90 / 0.09) ** (0.5 * stay)
    bg_half = 0.3 * 0.90 + 0.4 * l1_half + 0.3 * 0.01
    assert_allclose(view.scoring[0, 1], 0.99 * np.array([0.90, l1_half, 0.01]) / bg_half + 0.01, **VIEW)
    l1_full = 0.09 * (0.90 / 0.09) ** stay
    bg_full = 0.3 * 0.01 + 0.4 * l1_full + 0.3 * 0.90
    assert_allclose(view.scoring[0, 4], 0.99 * np.array([0.01, l1_full, 0.90]) / bg_full + 0.01, **VIEW)
    # site 7 composes the operators over the uninformative site 6: s is the (T @ T) diagonal of classes 1 and 2
    two = operators[0, 0] @ operators[0, 0]
    phi_left = np.empty((1, sites), np.float32)
    phi_right = np.empty((1, sites), np.float32)
    _read_stay(base.scoring, inputs[5], np.zeros(1, bool), operators, laws, phi_left, phi_right)
    # float32 store of a float64 expression: 1e-6 relative is above its rounding
    assert_allclose(phi_left[0, 7], 0.5 * (two[1, 1] + two[2, 2]), rtol=1e-6)
    assert_allclose(phi_right[0, 5], 0.5 * (two[1, 1] + two[2, 2]), rtol=1e-6)
    assert phi_left[0, 0] == 0.0 and phi_left[0, 6] == 0.0 and phi_right[0, 7] == 0.0  # written as literal


def test_the_rule_exchanges_with_ref_and_alt(rng):
    inputs = _inputs(rng)
    positions, likelihoods, observed, kept, loo, objective = inputs
    operators, _ = _chain(rng, N, L)
    # exchanging the two single-homologue classes leaves phi unchanged; the chain itself is label-free here
    view = _build(inputs, _memory(objective, operators))
    mirrored = (positions, np.ascontiguousarray(likelihoods[..., ::-1]), observed, kept,
                np.ascontiguousarray(loo[..., ::-1]), objective)
    mirror = _build(mirrored, _memory(objective, operators))
    # the same products with q0 l0 and q2 l2 exchanged in the background sum: equal to rounding of one float64 sum
    assert_allclose(mirror.scoring[..., ::-1], view.scoring, **VIEW)
    assert np.array_equal((mirror.scoring != _build(mirrored).scoring).any(axis=2),
                          (view.scoring != _build(inputs).scoring).any(axis=2))


def test_coded_and_dense_inputs_take_the_same_correction(rng):
    from haplotype_reconstruction.science.assembly.evidence import DEPTH_ROWS
    from tests.support.likelihoods import coded_likelihoods

    samples, sites = DEPTH_ROWS + 5, 200  # two sample batches
    counts = rng.integers(0, 3, size=(samples, sites, 2)).astype(np.int32)
    table = rng.dirichlet([1.0, 1.0, 1.0], size=(3, 3))
    dense = table[counts[..., 0], counts[..., 1]]
    coded = coded_likelihoods(counts, dense)
    assert not isinstance(coded, np.ndarray), "fixture must exercise the coded layout"
    observed = counts.sum(axis=2) > 0
    kept = rng.random(sites) < 0.9
    loo = rng.dirichlet([2.0, 2.0, 2.0], size=(samples, sites))[:, :, [0, 2]].astype(np.float32)
    positions = np.arange(sites, dtype=np.int64)
    operators, _ = _chain(rng, samples, sites)
    views = [
        AssemblyEvidence.from_likelihoods(positions, source, observed, kept, "id", loo=loo,
                                          outlier_rate=0.01, memory=_memory(kept, operators))
        for source in (coded, dense)
    ]
    plain = AssemblyEvidence.from_likelihoods(positions, dense, observed, kept, "id", loo=loo,
                                              outlier_rate=0.01)
    assert (views[1].scoring != plain.scoring).any(axis=2).sum() > 100
    # the coded gather copies the exact float64 triples, so both routes run the same kernels on the same numbers
    assert_allclose(views[0].scoring, views[1].scoring, **VIEW)


def test_lab_excerpt_reproduces_the_truth_checked_reference():
    """One sample at 40 sites of the lab's truth check (lab435 d2_lib h1_phi variant S, h1_view conditional): the
    stay probability and the corrected view the truth tables were computed with."""
    from tests.methods.assembly_u import _read_sharing_lab as lab

    def array(values, dtype, shape):
        return np.ascontiguousarray(np.array([float.fromhex(v) for v in values]).reshape(shape), dtype=dtype)

    sites = lab.SITES
    old = array(lab.OLD, np.float32, (1, sites, 3))
    gl = array(lab.GL, np.float64, (1, sites, 3))
    loo = array(lab.LOO, np.float32, (1, sites, 2))
    operators = array(lab.OPERATORS, np.float64, (sites, 1, 3, 3))
    kept = np.array(lab.KEPT, bool)
    reference = array(lab.PHI, np.float32, (1, sites))
    expected = array(lab.LAB, np.float32, (1, sites, 3))
    phi_left = np.empty((1, sites), np.float32)
    phi_right = np.empty((1, sites), np.float32)
    empty_laws = np.empty((0, 0, 0), np.float64)
    _read_stay(old, kept, np.zeros(1, bool), operators, empty_laws, phi_left, phi_right)
    active = kept & ~((old[0, :, 0] == old[0, :, 1]) & (old[0, :, 1] == old[0, :, 2]))
    after_first = np.flatnonzero(active)[1:]  # the window's first active site continues a chain from before it
    assert len(after_first) > 30
    # the same sums of the same products in the same order, stored as float32: 1e-6 is above float32 rounding
    assert_allclose(phi_left[0, after_first], reference[0, after_first], rtol=1e-6, atol=0.0)
    # With phi_left = 2 * reference and phi_right = 0, bidirectional 0.5 * (p_l + p_r) reproduces the exact lab table.
    scoring = old.copy()
    corrected, total = np.zeros(1, np.int64), np.zeros(1)
    _apply_read_memory(
        gl, loo, np.ascontiguousarray(2.0 * reference, np.float32), np.zeros_like(reference),
        lab.EPSILON, 0.0, scoring, corrected, total,
    )
    changed = (expected != old).any(axis=2)
    # D05-05 smooth neighbor hom-look sigmoid(d/0.10) matches 1-read hom sites (~0.9989) and (2,1) het sites
    # (~0.0008) within <0.2% of the legacy binary lab table while removing the best==l1 discontinuity.
    assert changed.sum() >= 8 and corrected[0] == (scoring != old).any(axis=2).sum()
    assert_allclose(scoring, expected, rtol=3e-3, atol=3e-3)


def test_objective_sites_are_the_kept_sites_whose_prepared_reading_is_called():
    from types import SimpleNamespace

    from haplotype_reconstruction.science.assembly.prepared import prepare_panels
    from haplotype_reconstruction.stages.assembly.read_memory import objective_sites

    withheld = np.full((2, 4), -1, np.int8)
    panels = [
        # the released calls are all withheld; the READING (inference) is called at sites 2 and 5: the objectives read
        # the reading (the join's usable sites: kept & any(inference >= 0)), so those are the objective sites
        SimpleNamespace(site_start=2, reading_level=None, kept=np.array([True, True, False, True]), released=withheld,
                        inference=np.array([[0, -1, 1, 1], [1, -1, 0, -1]], np.int8)),
        SimpleNamespace(site_start=7, reading_level=None, kept=np.array([True, True]), released=np.array([[1, 1]], np.int8),
                        inference=np.array([[-1, 1]], np.int8)),
    ]
    # sites 0-1, 6 and 9 belong to no panel; 3 has no called reading; 4 is not kept; 7 is released but not read
    assert objective_sites(panels, 10).tolist() == [False, False, True, False, False, True, False, False, True, False]
    # on the prepared panels of this tree (the reading is local selection's stored posterior at the release level,
    # at the kept sites, whatever was released) it is the join's own usable-site expression, panel by panel: site 1
    # is withheld in both rows and read as called in row 0 (0.9 >= 0.85); site 4 is released in row 0 but no row's
    # posterior reaches the level, so no row reads it; site 2 is not kept; site 3 is withheld and unread
    local = [
        SimpleNamespace(block=0, site_start=0, positions=np.arange(5, dtype=np.int64), kept=np.array([True, True, False, True, True]),
                        calls=np.array([[0, -1, 1, -1, 1], [1, -1, 0, -1, -1]], np.int8),
                        alt_probability=np.array([[0.02, 0.9, 0.99, 0.5, 0.6], [0.97, 0.5, 0.01, 0.5, 0.5]]),
                        support=np.zeros((2, 5))),
    ]
    prepared = prepare_panels(local, 0.85)
    usable = np.asarray(prepared[0].kept, bool) & (np.asarray(prepared[0].inference) >= 0).any(axis=0)
    assert objective_sites(prepared, 5).tolist() == usable.tolist() == [True, True, False, False, False]
    # the released calls are local selection's, not the reading (site 4 stays released, site 1 withheld)
    assert np.asarray(prepared[0].released).tolist() == local[0].calls.tolist()


def test_site_operators_are_the_operators_and_laws_of_site_parts():
    from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
    from haplotype_reconstruction.science.painting.read_inputs import ReadEmissionBuilder
    from haplotype_reconstruction.science.shared.reads import ReadSurvival, no_survival
    from tests.methods.painting import _builders as builders

    params = ReadStateParameters()
    positions = np.arange(1, 10, dtype=np.int64) * 12
    counts = np.array(
        [[[2, 1], [1, 2], [3, 0]] * 3, [[1, 3], [2, 2], [4, 0]] * 3, [[2, 0], [0, 2], [2, 1]] * 3],
        dtype=np.int32,
    )
    cohort = builders.flat_cohort(len(counts), len(positions))
    survival = ReadSurvival(np.array([90.0]), np.array([1.0 / 90]), 0.0, "fitted", carry_bp=90.0)
    builder = ReadEmissionBuilder(
        builders.builder(cohort), counts, positions, survival, np.full(3, 0.01), np.full(3, 2.0),
        cohort, 0, params, library=np.array([0, 0, 1]), survivals=[survival, no_survival(params)],
    )
    for sites in (np.arange(9), np.array([0, 2, 3, 7])):
        for rows in (slice(0, 3), slice(0, 2), slice(2, 3)):
            deep, composed, class_laws, _ = builder.site_parts(sites, rows)
            flags, operators = builder.site_operators(sites, rows)
            assert np.array_equal(flags, deep)
            assert operators.shape == composed.shape == (len(sites), rows.stop - rows.start, 3, 3)
            # the same kernels on the same inputs (one shared code path): equal to rounding. 1e-9 relative and
            # 1e-10 absolute are far above the rounding of 3 x 3 products of probabilities and far below any of them.
            assert_allclose(operators, composed, rtol=1e-9, atol=1e-10)
            flags, operators, laws = builder.site_operators(sites, rows, laws=True)
            assert np.array_equal(flags, deep)
            assert_allclose(operators, composed, rtol=1e-9, atol=1e-10)
            assert_allclose(laws, class_laws, rtol=1e-9, atol=1e-10)
    assert builder.without_sharing(slice(0, 3)).tolist() == [False, False, True]
    assert builder.without_sharing(slice(2, 3)).tolist() == [True]
    # the library without read sharing (sample 2) is the chain at survival zero: its operator rows are the next
    # site's class law, so its stay probability is the single-homologue mass of that law (not zero)
    _, operators, laws = builder.site_operators(np.arange(9), slice(2, 3), laws=True)
    # two computations of one class law (the operator's rows, the site law): equal far above rounding
    assert_allclose(operators[3, 0], np.tile(laws[3, 0], (3, 1)), rtol=1e-9, atol=1e-10)
    phi_left = np.empty((1, 9), np.float32)
    phi_right = np.empty((1, 9), np.float32)
    seen = np.ascontiguousarray(np.full((1, 9, 3), (0.5, 0.2, 0.3), np.float32))
    _read_stay(seen, np.ones(9, bool), np.zeros(1, bool), np.ascontiguousarray(operators), np.ascontiguousarray(laws), phi_left, phi_right)
    # float32 store of the mean of two class-law entries computed two ways: 1e-6 relative is above its rounding
    assert_allclose(phi_left[0, 1:], 0.5 * (laws[1:, 0, 1] + laws[1:, 0, 2]), rtol=1e-6, atol=0.0)
    assert_allclose(phi_right[0, :-1], 0.5 * (laws[:-1, 0, 1] + laws[:-1, 0, 2]), rtol=1e-6, atol=0.0)
    assert phi_left[0, 0] == 0.0 and phi_left[0, 1:].min() > 0.0 and phi_right[0, -1] == 0.0


def test_the_path_strength_follows_the_view(rng):
    """The join's penalty and the refinement surrogate's charge the copying cost alone where the scoring view carries
    the correction, and keep the shared path divisor where it does not (no read chain: read_classes = 1; or a chain
    that corrected no cell: every sample bypasses the read state)."""
    from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
    from haplotype_reconstruction.core.ties import TieSettings
    from haplotype_reconstruction.science.assembly.parameters import ASSEMBLY_PATH_DIVISOR, AssemblyParameters, path_strength
    from haplotype_reconstruction.science.assembly.refinement.run import RefinementSettings
    from haplotype_reconstruction.science.assembly.run import join_settings
    from haplotype_reconstruction.science.shared.parameters import PATH_DIVISOR

    assert path_strength(True) == ASSEMBLY_PATH_DIVISOR == 1.0 and path_strength(False) == PATH_DIVISOR  # declared values
    inputs = _inputs(rng)
    operators, laws = _chain(rng, N, L)
    plain = _build(inputs)                                                     # no read chain
    # a chain, every sample of the contig uncorrected (the stage's flag: bypassing the read state)
    bypassing = _build(inputs, _memory(inputs[5], operators, np.ones(N, bool)))
    # a chain none of whose gaps is spanned by a read: every operator row is the next site's class law, and the
    # stay probability is that law's single-homologue mass, so its cells are corrected
    memoryless = np.ascontiguousarray(np.broadcast_to(laws[:, :, None, :], (L, N, 3, 3)))
    unspanned = _build(inputs, _memory(inputs[5], memoryless))
    # a chain whose classes all but never persist: phi > 0 at the active sites, too small to move any cell
    # (exp(1e-30 x) is exactly 1 in float64, so every rewritten cell is the value it had: exact by construction)
    reports = []
    faint = _build(inputs, _memory(inputs[5], np.ascontiguousarray(np.broadcast_to(1e-30 * np.eye(3), (L, N, 3, 3))),
                                   None, reports.append))
    shared = _build(inputs, _memory(inputs[5], operators))
    assert (plain.corrected, bypassing.corrected, unspanned.corrected, faint.corrected, shared.corrected) == (
        False, False, True, False, True)
    # 4.34's evidence view bit for bit: no cell is rewritten for an uncorrected sample (exact by construction)
    assert np.array_equal(bypassing.scoring, plain.scoring) and np.array_equal(bypassing.neutral, plain.neutral)
    # the flag is the view's: true exactly when some float32 cell differs (by construction); cells with phi > 0
    # that the rule leaves as they were are not corrected cells
    assert unspanned.corrected == (not np.array_equal(unspanned.scoring, plain.scoring))
    assert np.array_equal(faint.scoring, plain.scoring)
    assert reports[0]["eligible"] > 50 and reports[0]["corrected"] == 0 and reports[0]["stay"] == 0.0
    assert path_strength(faint.corrected) == PATH_DIVISOR
    assert path_strength(unspanned.corrected) == ASSEMBLY_PATH_DIVISOR
    genetic_map = ChromosomeGeneticMap("synthetic")
    ties = TieSettings()
    for view in (plain, bypassing, shared):
        settings = join_settings(AssemblyParameters(), genetic_map, 2, ties, corrected=view.corrected)
        assert settings.corrected is view.corrected
        assert path_strength(settings.corrected) == (ASSEMBLY_PATH_DIVISOR if view is shared else PATH_DIVISOR)
    # a caller that does not say reads uncorrected evidence: the shared divisor
    assert join_settings(AssemblyParameters(), genetic_map, 2, ties).corrected is False
    assert RefinementSettings(None, 1, None).corrected is False
