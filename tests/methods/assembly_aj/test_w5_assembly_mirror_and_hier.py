"""Wave 5 assembly symmetry, hierarchy partition, FounderGate leaves, and dedup tests.

Covers:
- B-038: Break-free segment batch-size shrinking + irreducible L == 3 >= 2-of-3 fallback + level.py guard/clamp.
- B-042: Bidirectional chromosome-mirror-symmetric read-sharing memory with Bayes-reversed stay probabilities.
- B-043: Canonical mirror-invariant row order & symmetric tie-breaking in paint, exchange_pass, and site_exchange_pass.
- B-054: FounderGate / founder_gate optional pre-computed ``leaves`` reuse.
- B-163: Mirror- and row-order-invariant FounderGate (pi+_s half-unit fwd/rev averaging + z_data/z_seq fwd/rev averaging).
- B-164: Mirror- and row-order-invariant choose_exchange + two-sided symmetric shared-row walk in tail exchange.
- B-165: Orientation-symmetric linker EM (regularised_symmetric, symmetric uniform init, priors=None).
- B-168: Symmetric edge weights w(u, v) = 0.5 * (1/deg_in(v) + 1/deg_out(u)), bidirectional endpoint_beam & tie order.
- B-271: Deduplicated ceil_snap & symmetric_stride imports from science.shared.symmetry.
"""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import JoinInputs, JoinSettings, ReleaseFamily
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.assembly import evidence as evidence_mod
from haplotype_reconstruction.science.assembly import exchange
from haplotype_reconstruction.science.assembly import tail_exchange as sci_tail
from haplotype_reconstruction.science.assembly.count_rule import founder_gate as fg_mod
from haplotype_reconstruction.science.assembly.count_rule.founder_gate import (
    FounderGate,
    founder_gate,
    mosaic_evidence_components,
)
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.evidence import (
    AssemblyEvidence,
    ReadMemory,
    _apply_read_memory,
    _read_stay,
)
from haplotype_reconstruction.science.assembly.hierarchy.batches import partition
from haplotype_reconstruction.science.assembly.hierarchy.level import plan_level
from haplotype_reconstruction.science.assembly.join import beam as beam_mod
from haplotype_reconstruction.science.assembly.join import emissions as join_emissions
from haplotype_reconstruction.science.assembly.join.beam import (
    CartesianBeamFamily,
    endpoint_beam,
    path_linkage,
)
from haplotype_reconstruction.science.assembly.linker import kernels as linker_kernels
from haplotype_reconstruction.science.assembly.linker import proxies as linker_proxies
from haplotype_reconstruction.science.assembly.linker.em import Transitions, fit_transitions
from haplotype_reconstruction.science.assembly.linker.kernels import regularised_rows, regularised_symmetric
from haplotype_reconstruction.science.assembly.parameters import JoinParameters, LinkerParameters
from haplotype_reconstruction.science.assembly.refinement.component_workspace import coded_leaf, frozen
from haplotype_reconstruction.science.shared import symmetry as shared_symmetry
from haplotype_reconstruction.stages.assembly import tail_exchange as stage_tail
from tests.methods.assembly_aj.test_aj01_aj04_join_objective import component as make_component_panel
from tests.methods.assembly_aj.test_aj37_founder_gate import FLOOR, MAP, block_panel, posterior
from tests.methods.assembly_u._builders import identity_components, join_settings, prepared_chain
from tests.methods.refinement import _builders as RB

# Float comparison tolerances per AGENTS.md §2.6: well above ULP/FMA/SIMD drift, far below decision scale.
RTOL = 1e-9
ATOL = 1e-10
F32_RTOL = 1e-6
F32_ATOL = 1e-7


def _reverse_hazards(hazards: np.ndarray) -> np.ndarray:
    """Reverse site-edge hazards: hazards[0] == 0, hazards[j] is edge (j-1, j)."""
    haz = np.asarray(hazards, dtype=np.float64)
    out = np.zeros_like(haz)
    if len(haz) > 1:
        out[1:] = haz[:0:-1]
    return out


# ---------------------------------------------------------------------------
# B-038: Break-free segment batch-size shrinking, L == 3 fallback, level guard
# ---------------------------------------------------------------------------


def test_b038_partition_shrinks_batch_size_and_preserves_mirror_symmetry():
    """A break-free 4-component segment whose 4-way intersection < min_informative shrinks bs to 2 symmetrically."""
    # 8 samples: adjacent pairs share 4 samples (>= min_informative=4), 4-way intersection has only 1 sample.
    masks = np.array(
        [
            [1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 0, 1, 1, 0],
            [1, 0, 0, 1, 0, 1, 1, 1],
            [1, 0, 0, 0, 0, 1, 1, 1],
        ],
        dtype=np.bool_,
    )
    comps = tuple(FounderComponent(i, i + 1, np.zeros((2, 1), np.int32)) for i in range(4))
    split = partition(comps, (), None, batch_size=4, min_informative=4, max_sites=100, masks=masks)
    assert all(c.break_after is None for c in split.components[:-1])
    assert split.ranges == ((0, 2), (2, 4))
    assert all(len(s) >= 4 for s in split.batch_samples)

    # Mirror symmetry: reversing component order mirrors ranges and batch sample cohorts identically.
    split_rev = partition(comps, (), None, batch_size=4, min_informative=4, max_sites=100, masks=masks[::-1])
    assert split_rev.ranges == tuple((4 - e, 4 - s) for s, e in reversed(split.ranges))
    for fwd_s, rev_s in zip(split.batch_samples, reversed(split_rev.batch_samples), strict=True):
        assert_array_equal(fwd_s, rev_s)


def test_b038_irreducible_length_3_uses_two_of_three_and_level_guards_and_clamps():
    """Sole irreducible odd L == 3 segment uses >= 2 of 3 components; level.py enforces min_informative and clamps lost."""
    # 6 samples: (0,1) share {0,1,2}, (1,2) share {3,4,5}, 3-way intersection is empty (< min_informative=3).
    masks = np.array(
        [
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 1, 1, 1],
        ],
        dtype=np.bool_,
    )
    calls = [np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.int8) for _ in range(3)]
    prepared = prepared_chain(calls)
    comps = identity_components(prepared)

    split = partition(comps, prepared, None, batch_size=3, min_informative=3, max_sites=100, masks=masks)
    assert split.ranges == ((0, 3),)
    assert split.batch_samples[0].tolist() == [0, 1, 2, 3, 4, 5]

    # Exact mirror symmetry for the L == 3 fallback.
    split_rev = partition(comps, prepared, None, batch_size=3, min_informative=3, max_sites=100, masks=masks[::-1])
    assert split_rev.ranges == ((0, 3),)
    assert_array_equal(split_rev.batch_samples[0], split.batch_samples[0])

    # Build neutral evidence realising the exact same informative masks, plus an incoming ReleaseFamily so
    # level.py computes common_mask_lost = max(0, nominal_mask.sum() - len(samples)).
    neutral = np.ones((6, 12, 3), dtype=np.float32)
    for b in range(3):
        for s in np.flatnonzero(masks[b]):
            neutral[s, 4 * b] = [0.2, 1.0, 1.8]
    alt_family = ReleaseFamily.from_mapping(
        dict(
            start=0,
            stop=1,
            panels=(comps[0].rows, np.array([[1], [0]], dtype=np.int32)),
            reason="test",
            status="equal_F",
        )
    )
    plan = plan_level(
        comps,
        prepared,
        SimpleNamespace(neutral=neutral),
        join_settings(),
        batch_size=3,
        min_informative=3,
        release_alternatives=(alt_family,),
    )
    assert len(plan.tasks) == 1
    assert plan.tasks[0].samples.tolist() == [0, 1, 2, 3, 4, 5]
    # nominal_mask is the 3-way intersection (0) while len(samples) is 6 -> clamped to 0 (never negative).
    assert plan.tasks[0].common_mask_lost == 0

    # When min_informative=0 and a batch has 0 samples, level.py still refuses to emit an empty-sample task.
    empty_neutral = np.ones((2, 8, 3), dtype=np.float32)
    empty_neutral[0, 0] = [0.2, 1.0, 1.8]
    empty_neutral[1, 4] = [0.2, 1.0, 1.8]
    plan_zero = plan_level(
        comps[:2], prepared[:2], SimpleNamespace(neutral=empty_neutral), join_settings(), batch_size=2, min_informative=0
    )
    assert plan_zero.tasks == ()


# ---------------------------------------------------------------------------
# B-042: Bidirectional mirror-symmetric read-sharing memory
# ---------------------------------------------------------------------------


def _consistent_chain(rng: np.random.Generator, samples: int, sites: int):
    """Build a non-stationary 3-class chain (operators[L, N, 3, 3], laws[L, N, 3]) obeying laws[j-1] @ T[j] == laws[j]."""
    depth = rng.integers(1, 5, size=(sites, samples)).astype(np.float64)
    single = 0.5**depth
    base_laws = np.stack((1.0 - 2.0 * single, single, single), axis=-1)
    keep = rng.uniform(0.1, 0.9, size=(sites, samples))
    operators = np.empty((sites, samples, 3, 3), dtype=np.float64)
    laws = np.empty((sites, samples, 3), dtype=np.float64)
    operators[0] = np.eye(3)
    laws[0] = base_laws[0]
    for j in range(1, sites):
        # Reversible-friendly step with non-stationary target law: T[j] = keep * I + (1 - keep) * 1 * target^T.
        operators[j] = keep[j, :, None, None] * np.eye(3) + (1.0 - keep[j, :, None, None]) * base_laws[j, :, None, :]
        laws[j] = np.einsum("sc,scd->sd", laws[j - 1], operators[j])
    return np.ascontiguousarray(operators), np.ascontiguousarray(laws)


def _reverse_chain(operators: np.ndarray, laws: np.ndarray):
    """Exact Bayes time-reversal of a Markov chain (operators, laws) along the site axis."""
    sites, samples, classes, _ = operators.shape
    laws_rev = np.ascontiguousarray(laws[::-1])
    ops_rev = np.empty_like(operators)
    ops_rev[0] = np.eye(classes)
    for j in range(1, sites):
        # Reversed step j enters site (sites - 1 - j) from site (sites - j), reversing forward step (sites - j).
        fwd_to = sites - j
        fwd_from = fwd_to - 1
        # T_rev[a, b] = P(C_{fwd_from} = b | C_{fwd_to} = a) = law[fwd_from, b] * T_fwd[b, a] / law[fwd_to, a]
        t_fwd = operators[fwd_to]
        for s in range(samples):
            for a in range(classes):
                denom = laws[fwd_to, s, a]
                for b in range(classes):
                    ops_rev[j, s, a, b] = (laws[fwd_from, s, b] * t_fwd[s, b, a] / denom) if denom > 0.0 else 0.0
    return np.ascontiguousarray(ops_rev), laws_rev


def test_b042_bidirectional_read_memory_mirror_and_ref_alt_symmetry_and_compat():
    """3-tuple (deep, operators, laws) read-sharing correction is exact chromosome-mirror and REF/ALT symmetric,
    2-tuple backward compatibility still works, and only declared overloads compile."""
    rng = np.random.default_rng(5042)
    samples, sites = 6, 70
    likelihoods = rng.dirichlet([0.35, 0.35, 0.35], size=(samples, sites))
    observed = rng.random((samples, sites)) < 0.85
    kept = rng.random(sites) < 0.9
    objective = kept & (rng.random(sites) < 0.85)
    loo = rng.dirichlet([2.0, 2.0, 2.0], size=(samples, sites))[:, :, [0, 2]].astype(np.float32)
    positions = np.arange(sites, dtype=np.int64) * 20 + 100
    operators, laws = _consistent_chain(rng, samples, sites)
    ops_rev, laws_rev = _reverse_chain(operators, laws)
    uncorrected = np.array([False, False, True, False, False, False], dtype=np.bool_)

    reports_fwd: list[dict] = []
    reports_rev: list[dict] = []
    mem_fwd = ReadMemory(
        objective,
        lambda a, b: (uncorrected[a:b], operators[:, a:b], laws[:, a:b]),
        reports_fwd.append,
    )
    mem_rev = ReadMemory(
        objective[::-1].copy(),
        lambda a, b: (uncorrected[a:b], ops_rev[:, a:b], laws_rev[:, a:b]),
        reports_rev.append,
    )
    view_fwd = AssemblyEvidence.from_likelihoods(
        positions, likelihoods, observed, kept, "fwd", loo=loo, outlier_rate=0.01, allele_misread=0.002, memory=mem_fwd
    )
    view_rev = AssemblyEvidence.from_likelihoods(
        positions,
        np.ascontiguousarray(likelihoods[:, ::-1, :]),
        np.ascontiguousarray(observed[:, ::-1]),
        kept[::-1].copy(),
        "rev",
        loo=np.ascontiguousarray(loo[:, ::-1, :]),
        outlier_rate=0.01,
        allele_misread=0.002,
        memory=mem_rev,
    )

    assert view_fwd.corrected and view_rev.corrected
    assert reports_fwd[0]["corrected"] > 30
    assert reports_fwd[0]["deep"] == reports_rev[0]["deep"] == 1
    assert reports_fwd[0]["eligible"] == reports_rev[0]["eligible"]
    assert reports_fwd[0]["corrected"] == reports_rev[0]["corrected"]
    assert_allclose(reports_fwd[0]["stay"], reports_rev[0]["stay"], rtol=F32_RTOL, atol=1e-4)
    # Exact chromosome-mirror symmetry across all float32 scoring cells (above float32 rounding).
    assert_allclose(view_rev.scoring[:, ::-1, :], view_fwd.scoring, rtol=F32_RTOL, atol=F32_ATOL)
    # Bypassed sample (index 2) stays exact uncorrected neutral bit-for-bit.
    assert_array_equal(view_fwd.scoring[2], view_fwd.neutral[2])

    # REF/ALT swap symmetry.
    view_swap = AssemblyEvidence.from_likelihoods(
        positions,
        np.ascontiguousarray(likelihoods[..., ::-1]),
        observed,
        kept,
        "swap",
        loo=np.ascontiguousarray(loo[..., ::-1]),
        outlier_rate=0.01,
        allele_misread=0.002,
        memory=ReadMemory(objective, lambda a, b: (uncorrected[a:b], operators[:, a:b], laws[:, a:b])),
    )
    assert_allclose(view_swap.scoring[..., ::-1], view_fwd.scoring, rtol=F32_RTOL, atol=F32_ATOL)

    # 2-tuple backward compatibility (operators without laws -> stationary fallback phi_right == phi_left).
    stat_law = np.array([0.5, 0.25, 0.25])
    stat_ops = np.broadcast_to(0.75 * np.eye(3) + 0.25 * stat_law, (sites, samples, 3, 3)).copy()
    view_2t = AssemblyEvidence.from_likelihoods(
        positions,
        likelihoods,
        observed,
        kept,
        "2t",
        loo=loo,
        outlier_rate=0.01,
        memory=ReadMemory(objective, lambda a, b: (uncorrected[a:b], stat_ops[:, a:b])),
    )
    view_2t_rev = AssemblyEvidence.from_likelihoods(
        positions,
        np.ascontiguousarray(likelihoods[:, ::-1, :]),
        np.ascontiguousarray(observed[:, ::-1]),
        kept[::-1].copy(),
        "2t_rev",
        loo=np.ascontiguousarray(loo[:, ::-1, :]),
        outlier_rate=0.01,
        memory=ReadMemory(objective[::-1].copy(), lambda a, b: (uncorrected[a:b], stat_ops[:, a:b])),
    )
    assert view_2t.corrected
    assert_allclose(view_2t_rev.scoring[:, ::-1, :], view_2t.scoring, rtol=F32_RTOL, atol=F32_ATOL)

    # Verify declared overloads on _read_stay and _apply_read_memory.
    for fn in (_read_stay, _apply_read_memory):
        undeclared = set(fn.signatures) - set(fn.kernel_declaration.overloads)
        assert not undeclared, f"{fn.__name__} compiled undeclared overloads: {undeclared}"


def test_b042_open_read_memory_requests_laws_true(monkeypatch):
    """stages.assembly.read_memory.open_read_memory calls builder.site_operators(..., laws=True) and returns 3-tuple."""
    from haplotype_reconstruction.science.painting.parameters import PaintingParameters
    from haplotype_reconstruction.stages.assembly import read_memory as rm_stage

    recorded = []

    class FakeBuilder:
        def site_operators(self, columns, rows, *, laws=False):
            recorded.append((columns.tolist(), rows, laws))
            n = rows.stop - rows.start
            return (
                np.zeros(n, dtype=np.bool_),
                np.broadcast_to(np.eye(3, dtype=np.float64), (len(columns), n, 3, 3)).copy(),
                np.broadcast_to(np.array([0.5, 0.25, 0.25]), (len(columns), n, 3)).copy(),
            )

    monkeypatch.setattr(rm_stage, "open_builder", lambda source, evidence=None: (FakeBuilder(),))
    panel = PreparedPanel(
        block=0,
        site_start=0,
        positions=np.arange(5, dtype=np.int64) * 100,
        kept=np.ones(5, dtype=np.bool_),
        released=np.zeros((2, 5), dtype=np.int8),
        inference=np.zeros((2, 5), dtype=np.int8),
        alt_probability=np.full((2, 5), 0.1),
        support=np.ones((2, 5)),
    )
    mem = rm_stage.open_read_memory("root", "chr1", PaintingParameters(), (panel,), 5)
    out = mem.operators(1, 3)
    assert len(out) == 3
    assert recorded == [([0, 1, 2, 3, 4], slice(1, 3), True)]


# ---------------------------------------------------------------------------
# B-043: Exchange paint, diplotype exchange_pass, and site_exchange_pass
# ---------------------------------------------------------------------------


def test_b043_paint_is_mirror_and_row_order_invariant_under_ties():
    """exchange.paint canonicalizes founder row order and breaks Viterbi & uninformative-gap ties symmetrically."""
    # Construct a panel with a flat switch plateau (sites 4..9 identical between founders 0 and 1) and
    # uninformative interior gaps.
    haps = np.array(
        [
            [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        ],
        dtype=np.int16,
    )
    sites = haps.shape[1]
    kept = np.ones(sites, dtype=np.bool_)
    # Sample 0: switches from (0, 2) on left to (1, 2) on right across the identical plateau 4..9, with uninformative gaps.
    # Sample 1: tied between (0, 0) and (2, 2) on left and switches on right.
    ev = np.ones((2, sites, 3), dtype=np.float32)
    for f in (0, 1, 2, 3):
        d = int(haps[0, f] + haps[2, f])
        ev[0, f] = [0.05, 0.05, 0.05]
        ev[0, f, d] = 2.9
    for f in (5, 7, 8):
        d = int(haps[0, f] + haps[2, f])  # identical to haps[1, f] + haps[2, f]
        ev[0, f] = [0.05, 0.05, 0.05]
        ev[0, f, d] = 2.9
    for f in (10, 11, 12, 13):
        d = int(haps[1, f] + haps[2, f])
        ev[0, f] = [0.05, 0.05, 0.05]
        ev[0, f, d] = 2.9
    ev[1, 0] = [2.9, 0.05, 0.05]
    ev[1, 13] = [0.05, 0.05, 2.9]
    hazards = np.full(sites, 0.01, dtype=np.float64)
    hazards[0] = 0.0

    states_fwd = exchange.paint(haps, ev, kept, hazards)
    states_rev = exchange.paint(
        np.ascontiguousarray(haps[:, ::-1]),
        np.ascontiguousarray(ev[:, ::-1, :]),
        kept[::-1].copy(),
        _reverse_hazards(hazards),
    )
    assert_array_equal(states_rev[:, ::-1], states_fwd)

    # Row-permutation equivariance.
    perm = np.array([2, 0, 1], dtype=np.int64)
    states_perm = exchange.paint(np.ascontiguousarray(haps[perm]), ev, kept, hazards)
    first, second = exchange.pair_tables(len(haps))
    for s in range(ev.shape[0]):
        for f in range(sites):
            z_orig = int(states_fwd[s, f])
            z_perm = int(states_perm[s, f])
            assert {int(first[z_orig]), int(second[z_orig])} == {
                int(perm[first[z_perm]]),
                int(perm[second[z_perm]]),
            }

    # Declared overloads only.
    undeclared = set(exchange.paint.overloads) - set(exchange.paint.kernel_declaration.overloads)
    assert not undeclared


def test_b043_site_exchange_plateau_prefers_block_boundary_and_is_mirror_symmetric(monkeypatch):
    """Flat site-exchange plateau spanning a block boundary widens coarse bracket, prefers 0-splice boundary cut,
    and breaks interior plateau ties by midpoint + center distance symmetrically under reversal."""
    # Two blocks of 40 sites each (boundary at site 40). Founders 0 and 1 agree on sites 35..44 (flat plateau
    # spanning block boundary 40) and disagree outside.
    sites = 80
    haps = np.zeros((3, sites), dtype=np.int16)
    haps[0, :35] = 0
    haps[1, :35] = 1
    haps[0, 35:45] = 0
    haps[1, 35:45] = 0
    haps[0, 45:] = 1
    haps[1, 45:] = 0
    haps[2, :] = (np.arange(sites) % 2).astype(np.int16)

    kept = np.ones(sites, dtype=np.bool_)
    hazards = np.full(sites, 5e-5, dtype=np.float64)
    hazards[0] = 0.0
    block_starts = np.zeros(sites, dtype=np.bool_)
    block_starts[[0, 40]] = True

    # Build 12 straight carriers of true (0_left + 1_right) and (1_left + 0_right) paired with founder 2.
    true0 = np.concatenate([haps[0, :40], haps[1, 40:]])
    true1 = np.concatenate([haps[1, :40], haps[0, 40:]])
    dosage = np.vstack([np.tile(true0 + haps[2], (6, 1)), np.tile(true1 + haps[2], (6, 1))]).astype(np.int8)
    ev = RB.centred_evidence(dosage, None)

    offered, _, _ = exchange._priced_site_candidates(
        haps, ev, kept, hazards, kept, kept, is_block_start=block_starts
    )
    assert offered
    # Block boundary 40 sits inside the flat plateau [35..45] and must win over interior cuts!
    assert offered[0][:3] == (0, 1, 40)

    # Without a block boundary inside the plateau, forward and reversed pick exact mirrored midpoint cuts.
    off_no_bnd_fwd, _, _ = exchange._priced_site_candidates(haps, ev, kept, hazards, kept, kept)
    off_no_bnd_rev, _, _ = exchange._priced_site_candidates(
        np.ascontiguousarray(haps[:, ::-1]),
        np.ascontiguousarray(ev[:, ::-1, :]),
        kept[::-1].copy(),
        _reverse_hazards(hazards),
        kept[::-1].copy(),
        kept[::-1].copy(),
    )
    assert off_no_bnd_fwd and off_no_bnd_rev
    assert off_no_bnd_fwd[0][2] == sites - off_no_bnd_rev[0][2]


def test_b043_site_exchange_pass_prefers_zero_splice_rows_on_tie():
    """site_exchange_pass prefers a 0-splice boundary cut over an interior cut with identical gain."""
    sites_per_block = 20
    # 2 blocks (40 sites), founders 0 and 1 identical on sites 17..22 so cuts 18..22 all produce the exact same panel!
    rng = np.random.default_rng(5043)
    truth = rng.integers(0, 2, size=(3, 40), dtype=np.int8)
    truth[0, 17:23] = truth[1, 17:23] = 0
    truth[0, 16], truth[1, 16] = 0, 1
    truth[0, 23], truth[1, 23] = 0, 1
    diplotypes = np.tile([(0, 2), (1, 2)], (8, 1))
    labels = np.repeat(diplotypes[:, :, None], 2, axis=2)
    sim = RB.make_component(5043, founders=3, blocks=2, sites=sites_per_block, samples=16, truth=truth, labels=labels)
    rows = sim.component.rows.copy()
    rows[[0, 1], 1:] = rows[[1, 0], 1:]  # plant block-boundary exchange at site 20

    kept, _ = RB.objective_sites(sim.panels)
    hazards = RB.reference_hazards(sim.positions, sim.genetic_map)
    from haplotype_reconstruction.stages.assembly import exchange as stage_ex

    offsets = np.array([0, 20, 40], dtype=np.int64)

    def build(prepared, latent):
        partial = kept & np.concatenate([np.any(p.inference < 0, axis=0) for p in prepared])
        windows = stage_ex._windows(sim.evidence, kept, partial, hazards)
        return stage_ex._ExchangeScorer(prepared, latent, offsets, len(sim.evidence), windows, lambda k, t: 0.0)

    team = RB.team(1)
    with team.scope():
        out_rows, _, _, entries, report = exchange.site_exchange_pass(
            rows, sim.panels, (None, None), sim.evidence, kept, hazards, kept, build, team
        )
    assert len(report["accepted"]) == 1
    assert report["accepted"][0]["site"] == 20
    assert report["accepted"][0]["block_site"] == 0
    assert entries == []  # 0 interior splice rows!
    assert_array_equal(out_rows, sim.component.rows)


def test_b043_exchange_pass_tie_breaking_is_mirror_and_row_order_invariant(monkeypatch):
    """exchange_pass selects within top refine_F tie-quantum class using mirror- & row-order-invariant canonical digest."""
    # Construct two distinct candidate locked runs on a 1-block, 4-founder panel that tie on exact gain within quantum.
    sites = 16
    calls = np.array(
        [
            [0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 0],
            [1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1],
            [0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1],
            [1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
        ],
        dtype=np.int8,
    )

    def run_for(haps_calls: np.ndarray, cand_list: list[dict], gain_by_idx: list[float]):
        panel = PreparedPanel(
            block=0,
            site_start=0,
            positions=np.arange(sites, dtype=np.int64) * 100 + 10,
            kept=np.ones(sites, dtype=np.bool_),
            released=haps_calls.copy(),
            inference=haps_calls.copy(),
            alt_probability=haps_calls.astype(np.float64),
            support=np.ones(haps_calls.shape, dtype=np.float64),
        )
        rows = np.arange(4, dtype=np.int64)[:, None]
        ev = np.ones((4, sites, 3), dtype=np.float32)
        kept = np.ones(sites, dtype=np.bool_)
        hazards = np.zeros(sites, dtype=np.float64)
        rounds = [0]

        def fake_candidates(_states, _partner):
            if rounds[0] > 0:
                return []
            rounds[0] += 1
            return [dict(c) for c in cand_list]

        monkeypatch.setattr(exchange, "paint", lambda *args: np.zeros((4, sites), dtype=np.int16))
        monkeypatch.setattr(exchange, "locked_partners", lambda *args: np.full((4, sites), -1, dtype=np.int16))
        monkeypatch.setattr(exchange, "candidates", fake_candidates)

        class FakeEngine:
            def per_sample(self, path, _team):
                # Base panel has rows 0..3; trial i replaces one row with 4 + i.
                mx = int(np.max(path))
                if mx < 4:
                    return np.zeros(4, dtype=np.float64)
                idx = mx - 4
                return np.full(4, gain_by_idx[idx] / 4.0, dtype=np.float64)

        out_rows, out_panels, _, _, rep = exchange.exchange_pass(
            rows,
            (panel,),
            (None,),
            ev,
            kept,
            hazards,
            lambda _p, _l: FakeEngine(),
            SimpleNamespace(threads=lambda: 1),
        )
        assert len(rep["accepted"]) == 1
        final_alleles = out_panels[0].inference[out_rows[:, 0]]
        return final_alleles

    # Two distinct non-copy candidates on [2, 6) and [10, 14) with gains differing by 1e-4 (< refine_F quantum 2^-9).
    cands_fwd = [
        dict(v=0, u=1, w=2, start=2, stop=6, carriers=[0, 1, 2, 3], extended=False),
        dict(v=1, u=0, w=3, start=10, stop=14, carriers=[0, 1, 2, 3], extended=False),
    ]
    final_fwd = run_for(calls, cands_fwd, [20.0, 20.0 - 1e-4])

    # Reversed chromosome: [2, 6) <-> [10, 14) with mirrored alleles.
    cands_rev = [
        dict(v=0, u=1, w=2, start=10, stop=14, carriers=[0, 1, 2, 3], extended=False),
        dict(v=1, u=0, w=3, start=2, stop=6, carriers=[0, 1, 2, 3], extended=False),
    ]
    final_rev = run_for(np.ascontiguousarray(calls[:, ::-1]), cands_rev, [20.0 - 1e-4, 20.0])
    assert sorted(map(tuple, final_rev[:, ::-1].tolist())) == sorted(map(tuple, final_fwd.tolist()))

    # Row permutation [3, 2, 1, 0]: row k -> 3 - k.
    perm = np.array([3, 2, 1, 0], dtype=np.int64)
    cands_perm = [
        dict(v=3, u=2, w=1, start=2, stop=6, carriers=[0, 1, 2, 3], extended=False),
        dict(v=2, u=3, w=0, start=10, stop=14, carriers=[0, 1, 2, 3], extended=False),
    ]
    final_perm = run_for(np.ascontiguousarray(calls[perm]), cands_perm, [20.0, 20.0 - 1e-4])
    assert sorted(map(tuple, final_perm.tolist())) == sorted(map(tuple, final_fwd.tolist()))


# ---------------------------------------------------------------------------
# B-054 + B-163: FounderGate leaves reuse + mirror/row-order invariance
# ---------------------------------------------------------------------------


def test_b054_founder_gate_reuses_precomputed_leaves(monkeypatch):
    """FounderGate and founder_gate store and reuse caller-supplied ``leaves`` without calling coded_leaf."""
    calls = np.array([[0, 1, -1, 0], [1, 0, 1, -1]], dtype=np.int8)
    panels = [
        block_panel(posterior(np.maximum(calls, 0)), block=0, site_start=0, inference=calls),
        block_panel(posterior(np.maximum(calls, 0)), block=1, site_start=4, inference=calls),
    ]
    precomputed = [coded_leaf(p) for p in panels]
    ev = np.full((4, 8, 3), 1.0, dtype=np.float32)
    ev[:, :, 0] = 2.0

    ref_gate = founder_gate(panels, MAP, ev)
    assert ref_gate is not None
    rows = np.array([[0, 0], [1, 1]], dtype=np.int64)
    ref_vals = ref_gate.panel_evidence(rows)

    def forbid_coded_leaf(*args, **kwargs):
        raise AssertionError("coded_leaf must not be called when leaves are provided")

    monkeypatch.setattr(fg_mod, "coded_leaf", forbid_coded_leaf)
    reused_gate = founder_gate(panels, MAP, ev, leaves=precomputed)
    assert reused_gate is not None and reused_gate.leaves is not None
    assert len(reused_gate.leaves) == 2
    _, _, _, _, _, span_leaves = reused_gate.span(1)
    assert len(span_leaves) == 1
    assert_array_equal(span_leaves[0], precomputed[0])
    assert_allclose(reused_gate.panel_evidence(rows), ref_vals, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("exclude", [True, False])
def test_b163_founder_gate_mirror_and_row_order_invariance_with_ties(exclude):
    """FounderGate mosaic_evidence_components is mirror- and row-order-invariant even under pi+_s and z_data/z_seq ties."""
    # 4 founders, 24 sites:
    # - Founders 0 and 1 agree on middle stretch [8..15] -> creates switch-plateau ties in BOTH pi+_s and z_data/z_seq!
    # - Row 3 is an exact recombinant of 0 (left) and 1 (right) across that identical middle stretch [8..15].
    length = 24
    coded = np.array(
        [
            [0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0],
            [1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1],
            [0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0],
            [0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1],
        ],
        dtype=np.int16,
    )
    alt = coded.copy() if exclude else np.ascontiguousarray(coded[:3])
    kept = np.ones(length, dtype=np.bool_)
    partial = np.zeros(length, dtype=np.bool_)
    hazards = np.full(length, 5e-4, dtype=np.float64)
    hazards[0] = 0.0

    # Symmetric evidence for 6 samples:
    # - Samples 0..1: exact carriers of (0, 2) on left and (1, 2) on right -> pi+_s has exact switch-plateau tie!
    # - Samples 2..3: exact carriers of (3, 2) -> z_data and z_seq have exact switch-plateau tie on [8..15]!
    # - Samples 4..5: homozygous-like ties across founders 0 & 1 on [8..15].
    ev = np.full((6, length, 3), 0.1, dtype=np.float32)
    for s in (0, 1):
        for f in range(length):
            d = int((coded[0, f] if f < 12 else coded[1, f]) + coded[2, f])
            ev[s, f, d] = 2.8
    for s in (2, 3):
        for f in range(length):
            d = int(coded[3, f] + coded[2, f])
            ev[s, f, d] = 2.8
    for s in (4, 5):
        for f in range(length):
            d = int(coded[0, f] + coded[1, f])
            ev[s, f, d] = 2.8

    cols = np.arange(length, dtype=np.int64)
    tested = np.arange(len(coded), dtype=np.int64) if exclude else np.array([3], dtype=np.int64)

    g_fwd, sw_fwd = mosaic_evidence_components(ev, cols, kept, partial, hazards, coded, tested, alt, exclude, FLOOR, 2)
    g_rev, sw_rev = mosaic_evidence_components(
        np.ascontiguousarray(ev[:, ::-1, :]),
        cols,
        kept[::-1].copy(),
        partial[::-1].copy(),
        _reverse_hazards(hazards),
        np.ascontiguousarray(coded[:, ::-1]),
        tested,
        np.ascontiguousarray(alt[:, ::-1]),
        exclude,
        FLOOR,
        2,
    )
    assert_allclose(g_rev, g_fwd, rtol=RTOL, atol=ATOL)
    assert_allclose(sw_rev, sw_fwd, rtol=RTOL, atol=ATOL)

    # Row-order permutation invariance for both coded and alternative.
    perm = np.array([2, 3, 0, 1], dtype=np.int64)
    inv_perm = np.argsort(perm)
    tested_perm = inv_perm[tested]
    alt_perm = np.ascontiguousarray(coded[perm]) if exclude else np.ascontiguousarray(alt[[2, 0, 1]])
    g_perm, sw_perm = mosaic_evidence_components(
        ev, cols, kept, partial, hazards, np.ascontiguousarray(coded[perm]), tested_perm, alt_perm, exclude, FLOOR, 2
    )
    assert_allclose(g_perm, g_fwd, rtol=RTOL, atol=ATOL)
    assert_allclose(sw_perm, sw_fwd, rtol=RTOL, atol=ATOL)

    # Verify all compiled kernels in founder_gate are declared.
    for decl in declarations():
        if decl.module == fg_mod.__name__ and decl.overloads:
            assert set(decl.dispatcher.signatures) <= set(decl.overloads)


# ---------------------------------------------------------------------------
# B-164: Tail exchange choose_exchange + two-sided symmetric shared-row walk
# ---------------------------------------------------------------------------


def test_b164_choose_exchange_mirror_and_row_order_invariance():
    """choose_exchange with rows/pairs/tie_quantum breaks ties by symmetric canonical panel digest + center distance."""
    rows = np.array(
        [
            [0, 0, 0, 1, 1],
            [1, 1, 1, 0, 0],
            [2, 2, 2, 2, 2],
        ],
        dtype=np.int64,
    )
    pairs = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int64)
    # Two tied candidates: cut 2 pair (0,1) vs cut 3 pair (0,2), differing within tie_quantum.
    total = np.zeros((5, 3), dtype=np.float64)
    total[2, 0] = 6.0
    total[3, 1] = 6.0 - 1e-4
    strongest = np.full((5, 3), 1.0, dtype=np.float64)
    c_fwd = sci_tail.choose_exchange(total, strongest, 0.002, rows=rows, pairs=pairs, tie_quantum=0.002)
    assert c_fwd is not None
    panel_fwd = sci_tail.exchange_tails(rows, c_fwd[0], int(pairs[c_fwd[1], 0]), int(pairs[c_fwd[1], 1]))

    # Reverse block axis: cut c maps to blocks - c (5 - 2 = 3, 5 - 3 = 2).
    total_rev = np.zeros((5, 3), dtype=np.float64)
    total_rev[3, 0] = 6.0
    total_rev[2, 1] = 6.0 - 1e-4
    c_rev = sci_tail.choose_exchange(
        total_rev, strongest, 0.002, rows=rows[:, ::-1].copy(), pairs=pairs, tie_quantum=0.002
    )
    assert c_rev is not None
    panel_rev = sci_tail.exchange_tails(rows[:, ::-1], c_rev[0], int(pairs[c_rev[1], 0]), int(pairs[c_rev[1], 1]))
    assert sorted(map(tuple, panel_rev[:, ::-1].tolist())) == sorted(map(tuple, panel_fwd.tolist()))

    # Permute founder rows [2, 1, 0]: pair (0, 1) becomes (1, 2), pair (0, 2) becomes (0, 2).
    perm = np.array([2, 1, 0], dtype=np.int64)
    total_p = np.zeros((5, 3), dtype=np.float64)
    total_p[2, 2] = 6.0          # new (1, 2) == old (0, 1)
    total_p[3, 1] = 6.0 - 1e-4   # new (0, 2) == old (0, 2)
    c_p = sci_tail.choose_exchange(total_p, strongest, 0.002, rows=rows[perm], pairs=pairs, tie_quantum=0.002)
    assert c_p is not None
    panel_p = sci_tail.exchange_tails(rows[perm], c_p[0], int(pairs[c_p[1], 0]), int(pairs[c_p[1], 1]))
    assert sorted(map(tuple, panel_p.tolist())) == sorted(map(tuple, panel_fwd.tolist()))


def test_b164_two_sided_shared_row_walk_picks_mirrored_midpoint(monkeypatch):
    """stages.assembly.tail_exchange walks both sides of a shared-row run and picks the mirrored midpoint."""
    # 6 blocks: rows 0 and 1 share prepared row 0 on blocks 1 and 2, so cuts 1, 2, 3 produce the exact same panel.
    # Walking symmetrically over [1, 3] commits midpoint 2 in forward and 4 (= 6 - 2) in reversed!
    entry_fwd = np.array(
        [
            [0, 0, 0, 0, 0, 0],
            [1, 0, 0, 1, 1, 1],
            [2, 2, 2, 2, 2, 2],
        ],
        dtype=np.int32,
    )
    sim_fwd = RB.make_component(5164, founders=3, blocks=6, sites=6, samples=4, start_rows=entry_fwd)
    sim_rev = RB.make_component(5164, founders=3, blocks=6, sites=6, samples=4, start_rows=entry_fwd[:, ::-1].copy())

    def run_once(sim, passing_cuts):
        calls = [0]

        def fake_gains(_alleles, offsets, active, _costs, _terms, _edges, _initial, _laws, _bypass, _weight, memoryless):
            out = np.zeros((len(active), len(offsets) - 1, 3), dtype=np.float64)
            if not memoryless and calls[0] == 0:
                for idx, c in enumerate(passing_cuts):
                    # Tiny 1e-6 perturbation would pick an endpoint under argmax; tie_quantum + 2-sided walk must center.
                    out[:, c, 0] = 5.0 + 1e-6 * idx
            if not memoryless:
                calls[0] += 1
            return out

        monkeypatch.setattr(stage_tail, "tail_gains", fake_gains)
        read = SimpleNamespace(
            classes=3,
            samples=4,
            summary={},
            sample_bytes=lambda *_: 1024,
            term_bytes=lambda _: 256,
            batch=lambda _, span, __: (None, None, None, None, np.zeros(span.stop - span.start, dtype=bool)),
            release_working=lambda: None,
        )
        return stage_tail.tail_exchange_component(
            0, sim.component, sim.panels, (None,) * 6, sim.evidence, RB.settings(sim), read, 1.0, RB.team(1)
        )

    comp_fwd, rep_fwd, _ = run_once(sim_fwd, [1, 2, 3])
    comp_rev, rep_rev, _ = run_once(sim_rev, [3, 4, 5])
    assert rep_fwd["commitments"][0]["block"] == 2
    assert rep_rev["commitments"][0]["block"] == 4  # exact mirror: 6 - 2 == 4
    assert sorted(map(tuple, comp_rev.rows[:, ::-1].tolist())) == sorted(map(tuple, comp_fwd.rows.tolist()))


# ---------------------------------------------------------------------------
# B-165: Orientation-symmetric Linker EM & regularised_symmetric
# ---------------------------------------------------------------------------


def test_b165_regularised_symmetric_and_rectangular_linker_em_mirror_symmetry():
    """regularised_symmetric equals sqrt(P_fwd * P_bwd.T) with exact transpose symmetry, and fit_transitions
    satisfies log_S_rev == log_S_fwd.T across rectangular multi-gap batches."""
    rng = np.random.default_rng(5165)
    log_counts = np.log(rng.uniform(0.01, 5.0, size=(3, 5)))
    log_pseudo, min_lp, mix = math.log(0.1), math.log(1e-3), 0.1
    sym = regularised_symmetric(log_counts, log_pseudo, min_lp, mix)
    sym_t = regularised_symmetric(np.ascontiguousarray(log_counts.T), log_pseudo, min_lp, mix)
    p_fwd = regularised_rows(log_counts, log_pseudo, min_lp, mix)
    p_bwd = regularised_rows(np.ascontiguousarray(log_counts.T), log_pseudo, min_lp, mix)
    assert_allclose(sym, np.sqrt(p_fwd * p_bwd.T), rtol=RTOL, atol=ATOL)
    assert_allclose(sym_t, sym.T, rtol=RTOL, atol=ATOL)
    assert np.all((sym > 0.0) & (sym <= 1.0))

    # Multi-gap rectangular (K = 2, 4, 3, 5) end-to-end chromosome reversal test.
    ks = (2, 4, 3, 5)
    sites_per_block = 18
    samples = 16
    blocks_fwd = []
    pos_all = []
    for b, k in enumerate(ks):
        h = rng.integers(0, 2, size=(k, sites_per_block), dtype=np.int8)
        if b == 1:
            h[0, 2] = -1  # exercise 7-code predictive path too
        pos = np.arange(sites_per_block, dtype=np.int64) * 800 + b * 25_000 + 500
        pos_all.append(pos)
        blocks_fwd.append(make_component_panel(h, pos, start=b))
    gl = rng.uniform(0.05, 1.0, size=(samples, len(ks) * sites_per_block, 3)).astype(np.float32)
    offsets = np.arange(0, (len(ks) + 1) * sites_per_block, sites_per_block, dtype=np.int64)
    sample_idx = np.arange(samples, dtype=np.int64)

    max_pos = int(pos_all[-1][-1])
    min_pos = int(pos_all[0][0])
    knots_bp = np.array([float(min_pos), float(min_pos + 30_000), float(max_pos)])
    knots_cm = np.array([0.0, 2.5, 9.0])
    gm_fwd = ChromosomeGeneticMap("fwd", knots_bp, knots_cm, default_rate_cm_per_mb=5.0)
    gm_rev = ChromosomeGeneticMap(
        "rev", float(max_pos) - knots_bp[::-1] + float(min_pos), float(knots_cm[-1]) - knots_cm[::-1], default_rate_cm_per_mb=5.0
    )
    blocks_rev = [
        make_component_panel(
            np.ascontiguousarray(blk.inference[:, ::-1]),
            np.ascontiguousarray(max_pos - blk.positions[::-1] + min_pos, dtype=np.int64),
            start=idx,
        )
        for idx, blk in enumerate(reversed(blocks_fwd))
    ]
    gl_rev = np.ascontiguousarray(gl[:, ::-1, :])
    cfg = LinkerParameters(max_sites=18, max_iterations=15)

    res_fwd = fit_transitions(JoinInputs(tuple(blocks_fwd), gl, offsets, sample_idx), gm_fwd, max_gap=None, config=cfg)
    res_rev = fit_transitions(JoinInputs(tuple(blocks_rev), gl_rev, offsets, sample_idx), gm_rev, max_gap=None, config=cfg)

    n_blocks = len(ks)
    for gap in range(1, n_blocks):
        for i in range(n_blocks - gap):
            j = i + gap
            m_fwd = res_fwd.matrix(i, j)
            m_rev = res_rev.matrix(n_blocks - 1 - j, n_blocks - 1 - i)
            assert m_fwd is not None and m_rev is not None
            assert_allclose(m_rev, m_fwd.T, rtol=RTOL, atol=ATOL)

    # Check declared overloads on linker.kernels (including regularised_symmetric).
    for decl in declarations():
        if decl.module == linker_kernels.__name__:
            assert set(decl.dispatcher.signatures) <= set(decl.overloads)


# ---------------------------------------------------------------------------
# B-168: Symmetric beam edge weights, bidirectional endpoint_beam & tie order
# ---------------------------------------------------------------------------


def test_b168_symmetric_edge_weights_bidirectional_beam_and_tie_order():
    """path_linkage uses w(u, v) = 0.5*(1/deg_in(v) + 1/deg_out(u)), endpoint_beam is bidirectional and mirror-exact,
    and tie classes break by (min(path, path[::-1]), path) (reversed when reverse=True)."""
    # 1. Exact symmetric weights on 3 blocks with gap 2: w(0,1)=0.75, w(1,2)=0.75, w(0,2)=0.50.
    m01 = np.log(np.array([[0.8, 0.2], [0.3, 0.7]]))
    m12 = np.log(np.array([[0.6, 0.4], [0.1, 0.9]]))
    m02 = np.log(np.array([[0.55, 0.45], [0.99, 0.01]]))
    t_fwd = Transitions(np.array([2, 2, 2]), ((m01, m12), (m02,)))
    t_rev = Transitions(np.array([2, 2, 2]), ((m12.T, m01.T), (m02.T,)))
    path = (1, 0, 1)
    expected = 0.75 * math.log(0.3) + 0.75 * math.log(0.4) + 0.5 * math.log(0.01)
    assert_allclose(path_linkage(t_fwd, 2)(path), expected, rtol=RTOL, atol=ATOL)
    assert_allclose(path_linkage(t_rev, 2)(path[::-1]), expected, rtol=RTOL, atol=ATOL)

    # 2. Bidirectional beam symmetry on a 4-block asymmetric graph with tight quota=1.
    rng = np.random.default_rng(5168)
    dims = (3, 4, 3, 2)
    g1 = tuple(np.log(rng.uniform(0.05, 0.95, size=(dims[i], dims[i + 1]))) for i in range(3))
    g2 = tuple(np.log(rng.uniform(0.05, 0.95, size=(dims[i], dims[i + 2]))) for i in range(2))
    trans_f = Transitions(np.asarray(dims, dtype=np.int64), (g1, g2))
    trans_r = Transitions(
        np.asarray(dims[::-1], dtype=np.int64),
        (tuple(m.T.copy() for m in reversed(g1)), tuple(m.T.copy() for m in reversed(g2))),
    )
    beam_f = endpoint_beam(trans_f, quota=1, max_gap=2)
    beam_r = endpoint_beam(trans_r, quota=1, max_gap=2)
    assert not isinstance(beam_f, CartesianBeamFamily) and not isinstance(beam_r, CartesianBeamFamily)
    assert {p for p, _ in beam_f} == {p[::-1] for p, _ in beam_r}
    scores_f = dict(beam_f)
    scores_r = {p[::-1]: sc for p, sc in beam_r}
    for p, sc in scores_f.items():
        assert_allclose(sc, scores_r[p], rtol=RTOL, atol=ATOL)
        assert_allclose(sc, path_linkage(trans_f, 2)(p), rtol=RTOL, atol=ATOL)

    # 3. Mirror-symmetric tie-class ordering (min(path, path[::-1]), path) for reverse=False and reverse=True.
    tied_paths = np.array([[2, 0], [1, 1], [0, 2]], dtype=np.int64)
    tied_scores = np.array([-1.0, -1.0, -1.0], dtype=np.float64)
    idx_f, _, _, _ = beam_mod._ranked(tied_paths, tied_scores, tie_settings=TieSettings(reverse=False))
    # Keys: (0,2)->((0,2),(0,2)), (2,0)->((0,2),(2,0)), (1,1)->((1,1),(1,1)).
    assert [tuple(tied_paths[i].tolist()) for i in idx_f] == [(0, 2), (2, 0), (1, 1)]
    idx_r, _, _, _ = beam_mod._ranked(tied_paths, tied_scores, tie_settings=TieSettings(reverse=True))
    assert [tuple(tied_paths[i].tolist()) for i in idx_r] == [(1, 1), (2, 0), (0, 2)]

    # 4. Constant family score agrees with symmetric path_linkage.
    c_trans = Transitions(
        np.array([2, 2, 2]),
        ((np.full((2, 2), -1.0), np.full((2, 2), -2.0)), (np.full((2, 2), -4.0),)),
    )
    fam = endpoint_beam(c_trans, quota=1, max_gap=2)
    assert isinstance(fam, CartesianBeamFamily)
    assert_allclose(fam.score, path_linkage(c_trans, 2)((0, 0, 0)), rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# B-271: Deduplicated shared.symmetry imports
# ---------------------------------------------------------------------------


def test_b271_dedup_imports_from_shared_symmetry():
    """linker.proxies and join.emissions import ceil_snap and symmetric_stride from science.shared.symmetry."""
    assert linker_proxies._ceil_snap is shared_symmetry.ceil_snap
    assert join_emissions._ceil_snap is shared_symmetry.ceil_snap
    assert linker_proxies._shared_symmetric_stride is shared_symmetry.symmetric_stride

    for n in (5, 6, 10, 11):
        arr = np.arange(n, dtype=np.int64)
        for target in range(1, n + 1):
            left = linker_proxies.symmetric_stride(arr, target, right_bias=False)
            right = linker_proxies.symmetric_stride(arr, target, right_bias=True)
            assert_array_equal(left, (n - 1) - right[::-1])


# ---------------------------------------------------------------------------
# 5R-4 fixes + B-269 exchange constants regression tests
# ---------------------------------------------------------------------------


def test_5r4_mf1_tail_exchange_impossible_rejected_candidate_does_not_inflate_tie_q(monkeypatch):
    """MUST-FIX #1 (B-164): IMPOSSIBLE (-1e6) rejected candidates must not inflate tie_q in tail_exchange_component."""
    from haplotype_reconstruction.core import ties as ties_mod

    entry = np.array(
        [
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [2, 2, 2, 2],
        ],
        dtype=np.int32,
    )
    sim = RB.make_component(51640, founders=3, blocks=4, sites=6, samples=4, start_rows=entry)
    calls = [0]
    seen_tie_q: list[float] = []
    orig_choose = stage_tail.choose_exchange

    def spy_choose(*args, **kwargs):
        if "tie_quantum" in kwargs:
            seen_tie_q.append(float(kwargs["tie_quantum"]))
        return orig_choose(*args, **kwargs)

    # Pick which passing candidate has a smaller canonical digest so an inflated tie_q would wrongly flip the winner.
    pairs = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int64)
    d1 = sci_tail._symmetric_panel_digest(sci_tail.exchange_tails(entry, 1, 0, 1))
    d2 = sci_tail._symmetric_panel_digest(sci_tail.exchange_tails(entry, 2, 0, 2))
    # Give the lexicographically LARGER digest the strictly higher gain (+0.03 nats > 2^-9, < 0.0625).
    if d1 > d2:
        hi_cut, hi_pair, lo_cut, lo_pair = 1, 0, 2, 1
    else:
        hi_cut, hi_pair, lo_cut, lo_pair = 2, 1, 1, 0

    def fake_gains(_alleles, offsets, active, _costs, _terms, _edges, _initial, _laws, _bypass, _weight, memoryless):
        out = np.zeros((len(active), len(offsets) - 1, 3), dtype=np.float64)
        if not memoryless and calls[0] == 0:
            out[:, hi_cut, hi_pair] = 5.0                # cohort gain = 20.0
            out[:, lo_cut, lo_pair] = 5.0 - 0.03 / 4.0   # cohort gain = 19.97 (0.03 nats worse)
            out[:, 3, 2] = sci_tail.IMPOSSIBLE           # rejected candidate: total = -4e6!
        if not memoryless:
            calls[0] += 1
        return out

    monkeypatch.setattr(stage_tail, "tail_gains", fake_gains)
    monkeypatch.setattr(stage_tail, "choose_exchange", spy_choose)
    read = SimpleNamespace(
        classes=3,
        samples=4,
        summary={},
        sample_bytes=lambda *_: 1024,
        term_bytes=lambda _: 256,
        batch=lambda _, span, __: (None, None, None, None, np.zeros(span.stop - span.start, dtype=bool)),
        release_working=lambda: None,
    )
    _, rep, _ = stage_tail.tail_exchange_component(
        0, sim.component, sim.panels, (None,) * 4, sim.evidence, RB.settings(sim), read, 1.0, RB.team(1)
    )
    assert len(rep["commitments"]) == 1
    assert rep["commitments"][0]["block"] == hi_cut
    assert rep["commitments"][0]["rows"] == pairs[hi_pair].tolist()
    # tie_q on pass 0 is scaled by max passing gain (20.0 -> 2^-9), NOT |-4e6| (-> 2^-4 = 0.0625).
    assert seen_tie_q[0] == ties_mod.quantum("refine_F", 20.0)
    assert seen_tie_q[0] < 0.01


def test_5r4_mf2_paint_double_switch_mirror_tie_selects_optimal_palindrome():
    """MUST-FIX #2 (B-043): exact mirror-image Viterbi ties (path_bwd == path_fwd[::-1] != path_fwd) splice into
    the optimal palindromic path in both even- and odd-length chromosomes."""
    # Exact 5R-4 counterexample: K = 2, L = 10.
    haps = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 0, 1, 1, 1, 1, 0, 1, 1],
        ],
        dtype=np.int16,
    )
    kept = np.ones(10, dtype=np.bool_)
    hazards = np.full(10, 0.01, dtype=np.float64)
    hazards[0] = 0.0
    dosage = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 0], dtype=np.int8)
    # Centred likelihoods with strong contrast (> 2 * switch_cost over the 4-site central segment).
    ev = np.full((1, 10, 3), 0.05, dtype=np.float32)
    for f, d in enumerate(dosage):
        ev[0, f, d] = 10.0

    states_fwd = exchange.paint(haps, ev, kept, hazards)
    states_rev = exchange.paint(
        np.ascontiguousarray(haps[:, ::-1]),
        np.ascontiguousarray(ev[:, ::-1, :]),
        kept[::-1].copy(),
        _reverse_hazards(hazards),
    )
    assert states_fwd[0].tolist() == [0, 0, 0, 1, 1, 1, 1, 0, 0, 0]
    assert_array_equal(states_rev[:, ::-1], states_fwd)

    # Odd-length mirror-image tie (L = 11): center site 5 is also dosage 1.
    haps_odd = np.array(
        [
            [0] * 11,
            [1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1],
        ],
        dtype=np.int16,
    )
    kept_odd = np.ones(11, dtype=np.bool_)
    haz_odd = np.full(11, 0.01, dtype=np.float64)
    haz_odd[0] = 0.0
    dos_odd = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0], dtype=np.int8)
    ev_odd = np.full((1, 11, 3), 0.05, dtype=np.float32)
    for f, d in enumerate(dos_odd):
        ev_odd[0, f, d] = 10.0
    st_odd_fwd = exchange.paint(haps_odd, ev_odd, kept_odd, haz_odd)
    st_odd_rev = exchange.paint(
        np.ascontiguousarray(haps_odd[:, ::-1]),
        np.ascontiguousarray(ev_odd[:, ::-1, :]),
        kept_odd[::-1].copy(),
        _reverse_hazards(haz_odd),
    )
    assert st_odd_fwd[0].tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0]
    assert_array_equal(st_odd_rev[:, ::-1], st_odd_fwd)


def test_5r4_sf1_partition_min_informative_zero_shrinks_and_restricts_l3_fallback():
    """SHOULD-FIX #1 (B-038): min_informative == 0 shrinks bs = 4 -> 2 when 4-way intersection is empty while
    adjacent pairs overlap, and never applies the >= 2-of-3 fallback to seg_len != 3."""
    # 4 components: (0,1) share sample 0, (1,2) share sample 1, (2,3) share sample 2; 4-way intersection is empty.
    masks = np.array(
        [
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 1],
            [0, 0, 1],
        ],
        dtype=np.bool_,
    )
    calls = [np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.int8) for _ in range(4)]
    prepared = prepared_chain(calls)
    comps = identity_components(prepared)

    split = partition(comps, prepared, None, batch_size=4, min_informative=0, max_sites=100, masks=masks)
    assert split.ranges == ((0, 2), (2, 4))
    assert [s.tolist() for s in split.batch_samples] == [[0], [2]]

    split_rev = partition(comps, prepared, None, batch_size=4, min_informative=0, max_sites=100, masks=masks[::-1])
    assert split_rev.ranges == ((0, 2), (2, 4))
    assert [s.tolist() for s in split_rev.batch_samples] == [[2], [0]]

    # plan_level with min_informative == 0 emits both tasks (not dropped).
    neutral = np.ones((3, 16, 3), dtype=np.float32)
    for b in range(4):
        for s in np.flatnonzero(masks[b]):
            neutral[s, 4 * b] = [0.2, 1.0, 1.8]
    plan = plan_level(comps, prepared, SimpleNamespace(neutral=neutral), join_settings(), batch_size=4, min_informative=0)
    assert len(plan.tasks) == 2

    # seg_len == 4 (!= 3) with zero adjacent-pair overlap (sample 0 appears in non-adjacent components 0 and 2):
    # must NOT apply the L == 3 >= 2-of-3 fallback; batch sample intersection remains empty.
    non_adj = np.array(
        [
            [1, 0],
            [0, 0],
            [1, 0],
            [0, 1],
        ],
        dtype=np.bool_,
    )
    split_empty = partition(comps, prepared, None, batch_size=4, min_informative=0, max_sites=100, masks=non_adj)
    assert split_empty.ranges == ((0, 4),)
    assert split_empty.batch_samples[0].tolist() == []


def test_5r4_sf2_site_exchange_leading_non_kept_site_block_boundary_is_mirror_symmetric():
    """SHOULD-FIX #2 (B-043): a 2-block fixture with kept[9]=True, kept[10]=False, kept[11]=True classifies the
    block boundary identically in both orientations and snaps to local == 0 (0 splice rows) in site_exchange_pass."""
    from haplotype_reconstruction.stages.assembly import exchange as stage_ex

    sites_per_block = 10
    total_sites = 20
    # Founders 0 and 1 agree on sites 7..13 (flat plateau crossing boundary 10) and disagree outside.
    truth_fwd = np.zeros((3, total_sites), dtype=np.int8)
    truth_fwd[0, :7] = 0
    truth_fwd[1, :7] = 1
    truth_fwd[0, 7:14] = 0
    truth_fwd[1, 7:14] = 0
    truth_fwd[0, 14:] = 1
    truth_fwd[1, 14:] = 0
    truth_fwd[2, :] = (np.arange(total_sites) % 2).astype(np.int8)

    kept_fwd = np.ones(total_sites, dtype=np.bool_)
    kept_fwd[10] = False  # Block 0 ends with kept[9]=True; Block 1 starts with kept[10]=False, kept[11]=True.

    diplotypes = np.tile([(0, 2), (1, 2)], (8, 1))
    dosage_fwd = (truth_fwd[diplotypes[:, 0]] + truth_fwd[diplotypes[:, 1]]).astype(np.int8)
    ev_fwd = RB.centred_evidence(dosage_fwd, None)
    haz_fwd = np.full(total_sites, 5e-5, dtype=np.float64)
    haz_fwd[0] = 0.0

    def run_orientation(truth: np.ndarray, ev: np.ndarray, kept: np.ndarray, hazards: np.ndarray):
        # Plant a block-boundary swap between Block 0 and Block 1 on founders (0, 1).
        b0 = truth[:, :sites_per_block].copy()
        b1 = truth[:, sites_per_block:].copy()
        panels = (
            PreparedPanel(
                block=0,
                site_start=0,
                positions=np.arange(sites_per_block, dtype=np.int64) * 1000 + 100,
                kept=kept[:sites_per_block].copy(),
                released=b0.copy(),
                inference=b0.copy(),
                alt_probability=b0.astype(np.float64),
                support=np.ones(b0.shape, dtype=np.float64),
            ),
            PreparedPanel(
                block=1,
                site_start=sites_per_block,
                positions=np.arange(sites_per_block, dtype=np.int64) * 1000 + 100 + sites_per_block * 1000,
                kept=kept[sites_per_block:].copy(),
                released=b1.copy(),
                inference=b1.copy(),
                alt_probability=b1.astype(np.float64),
                support=np.ones(b1.shape, dtype=np.float64),
            ),
        )
        rows = np.array([[0, 1], [1, 0], [2, 2]], dtype=np.int64)
        offsets = np.array([0, sites_per_block, total_sites], dtype=np.int64)
        block_starts = np.zeros(total_sites, dtype=np.bool_)
        block_starts[[0, sites_per_block]] = True
        haps = exchange.coded_alleles(panels, rows, (None, None))
        eligible = np.ones(total_sites, dtype=np.bool_)

        offered, _, _ = exchange._priced_site_candidates(
            haps, ev, kept, hazards, eligible, eligible, is_block_start=block_starts
        )

        def build(prepared, latent):
            partial = kept & np.concatenate([np.any(p.inference < 0, axis=0) for p in prepared])
            windows = stage_ex._windows(ev, kept, partial, hazards)
            return stage_ex._ExchangeScorer(prepared, latent, offsets, len(ev), windows, lambda k, t: 0.0)

        team = RB.team(1)
        with team.scope():
            out_rows, out_panels, _, entries, report = exchange.site_exchange_pass(
                rows, panels, (None, None), ev, kept, hazards, eligible, build, team
            )
        final_alleles = np.concatenate([p.inference[out_rows[:, b]] for b, p in enumerate(out_panels)], axis=1)
        return offered, out_rows, entries, report, final_alleles

    off_f, rows_f, ent_f, rep_f, alleles_f = run_orientation(truth_fwd, ev_fwd, kept_fwd, haz_fwd)
    off_r, rows_r, ent_r, rep_r, alleles_r = run_orientation(
        np.ascontiguousarray(truth_fwd[:, ::-1]),
        np.ascontiguousarray(ev_fwd[:, ::-1, :]),
        kept_fwd[::-1].copy(),
        _reverse_hazards(haz_fwd),
    )

    # _priced_site_candidates picks the boundary objective cut in BOTH orientations (11 fwd <-> 10 rev).
    assert off_f and off_r
    assert off_f[0][:3] == (0, 1, 11)
    assert off_r[0][:3] == (0, 1, 10)
    obj_f = np.flatnonzero(kept_fwd)
    obj_r = np.flatnonzero(kept_fwd[::-1])
    assert int(np.searchsorted(obj_f, off_f[0][2])) + int(np.searchsorted(obj_r, off_r[0][2])) == len(obj_f)

    # site_exchange_pass snaps to offsets[1] == 10 (local == 0, 0 splice rows) in BOTH orientations!
    assert len(rep_f["accepted"]) == len(rep_r["accepted"]) == 1
    assert rep_f["accepted"][0]["site"] == rep_r["accepted"][0]["site"] == 10
    assert rep_f["accepted"][0]["block"] == rep_r["accepted"][0]["block"] == 1
    assert rep_f["accepted"][0]["block_site"] == rep_r["accepted"][0]["block_site"] == 0
    assert ent_f == [] and ent_r == []
    assert sorted(map(tuple, alleles_r[:, ::-1].tolist())) == sorted(map(tuple, alleles_f.tolist()))


def test_5r4_sf3_and_nit2_founder_gate_leaves_validation_working_bytes_and_readonly():
    """SHOULD-FIX #3 + NIT #2: FounderGate validates leaves length, working_bytes accounts for both batch buffers,
    and mosaic_evidence_components handles readonly metadata arrays without compiling undeclared overloads."""
    calls = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.int8)
    panels = [
        block_panel(posterior(calls), block=0, site_start=0, inference=calls),
        block_panel(posterior(calls), block=1, site_start=4, inference=calls),
    ]
    precomputed = [coded_leaf(p) for p in panels]
    ev = np.full((4, 8, 3), 1.0, dtype=np.float32)
    ev[:, :, 0] = 2.0

    # Length mismatch raises ValueError cleanly in both FounderGate and founder_gate.
    with pytest.raises(ValueError, match="leaves length"):
        FounderGate(panels, MAP, ev, leaves=precomputed[:1])
    with pytest.raises(ValueError, match="leaves length"):
        founder_gate(panels, MAP, ev, leaves=precomputed[:1])

    # working_bytes accounts for BOTH batch_path and batch_path_rev (2 * batch_cap * n_sites * 2) and stays < 1 GiB.
    n_sites, k, w = 100_000, 10, 32
    max_batch = max(fg_mod.SAMPLE_BATCH, fg_mod._BATCH_BUF_BUDGET // (n_sites * 4))
    batch_cap = min(max(w, fg_mod.SAMPLE_BATCH), max_batch)
    dual_batch_buf = 2 * batch_cap * n_sites * 2
    wb_small = fg_mod.working_bytes(n_sites, k, w)
    # Subtract the other terms to verify batch_buf == 2 * batch_cap * n_sites * 2 exactly.
    states = k * (k + 1) // 2
    chk_step = max(fg_mod.CHECKPOINT_STEP, math.isqrt(n_sites))
    n_chk = max(1, (n_sites + chk_step - 1) // chk_step)
    per_worker = 8 * n_chk * states + 4 * n_chk + (chk_step + 1) * (states + k + 6)
    row_bytes_max = max(1, n_sites * (36 + 8 * k))
    accum_ub = min(k * row_bytes_max, max(row_bytes_max, fg_mod._ACCUM_BUDGET_BYTES))
    strip_ub = max(1, min(k, fg_mod._ACCUM_BUDGET_BYTES // max(1, n_sites * 28)))
    z_dp = min(w, strip_ub) * (13 + k) * n_sites
    other = max(min(w, batch_cap) * per_worker, z_dp) + accum_ub + 4 * k * n_sites + (24 + 2 * k) * n_sites
    assert wb_small - other == dual_batch_buf
    assert fg_mod.working_bytes(1_000_000, 31, 76) < (1 << 30)

    # Readonly metadata arrays passed directly to mosaic_evidence_components match writable and compile no undeclared overload.
    length = 8
    coded = np.array([[0, 1, 0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0, 1, 0]], dtype=np.int16)
    cols = np.arange(length, dtype=np.int64)
    kept = np.ones(length, dtype=np.bool_)
    partial = np.zeros(length, dtype=np.bool_)
    hazards = np.full(length, 1e-4, dtype=np.float64)
    hazards[0] = 0.0
    tested = np.array([0, 1], dtype=np.int64)

    ref_g, ref_sw = mosaic_evidence_components(ev, cols, kept, partial, hazards, coded, tested, coded, True, FLOOR, 1)
    ro_g, ro_sw = mosaic_evidence_components(
        frozen(ev, np.float32),
        frozen(cols, np.int64),
        frozen(kept, np.bool_),
        frozen(partial, np.bool_),
        frozen(hazards, np.float64),
        frozen(coded, np.int16),
        frozen(tested, np.int64),
        frozen(coded, np.int16),
        True,
        FLOOR,
        1,
    )
    assert_allclose(ro_g, ref_g, rtol=RTOL, atol=ATOL)
    assert_allclose(ro_sw, ref_sw, rtol=RTOL, atol=ATOL)
    for decl in declarations():
        if decl.module == fg_mod.__name__ and decl.overloads:
            assert set(decl.dispatcher.signatures) <= set(decl.overloads)


def test_b269_exchange_constants_centralized_in_assembly_parameters():
    """B-269: tunable exchange constants are owned by science.assembly.parameters and re-exported in exchange."""
    from haplotype_reconstruction.science.assembly import parameters as asm_params

    assert exchange.SITE_EXCHANGE_MAX_COARSE_MORGANS == asm_params.SITE_EXCHANGE_MAX_COARSE_MORGANS == 0.00025
    assert exchange.SITE_EXCHANGE_MAX_COARSE_SITES == asm_params.SITE_EXCHANGE_MAX_COARSE_SITES == 25
    assert exchange._COARSE_SNAP_REL == asm_params.SITE_EXCHANGE_COARSE_SNAP_REL == 1e-10
    assert exchange._SITE_GAIN_BATCH_BYTES == asm_params.SITE_EXCHANGE_GAIN_BATCH_BYTES == (256 << 20)
    assert exchange._SITE_PRICE_CHUNK_BYTES == asm_params.SITE_EXCHANGE_PRICE_CHUNK_BYTES == (1 << 30)
    assert exchange.SITE_EXCHANGE_SHORTLIST_PER_FOUNDER == asm_params.SITE_EXCHANGE_SHORTLIST_PER_FOUNDER == 2
    assert exchange._PAINT_TIE_TOL == asm_params.EXCHANGE_PAINT_TIE_TOL == 1e-11
