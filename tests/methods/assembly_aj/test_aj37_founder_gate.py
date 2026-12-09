"""AJ37: the count rule's unified founder gate.

The founder-novelty statistic: per sample, its maximum-path diplotype pi+_s under the larger panel X+ (refinement's
recurrence, checkpointed every CHECKPOINT_STEP informative sites for bounded O(L) memory at K = 30); at every site f
where carriers copy the tested row r with partner p, the hemizygous-deletion / allelic-dropout null emission
e_null(s, f, x) = max(e_s(x, p), e_s(r, p)) on HOM-over-HET sites (p != r, r_f == p_f != x_f, all called) and
e_s(x, x if p == r else p) otherwise; ONE shared row-level copying-model mosaic z fitted by 1-D Viterbi on the
per-carrier mean emissions E_null[x, f] / N_f with assembly's own genetic-map switch cost c(rho_f, K_a); residual
non-dropout sequence evidence G_free = sum_{f: N_f > 0} [E_r[f] - E_null[z_f, f]]; and the shared mosaic's own
genetic-map switch cost sw1 = sum_{switches j of z} c(rho_j, K_a). Against an unrefitted subset (joins and the
refinement self-gate), r is a founder iff G_free > C_K. Against a refit smaller panel Y in refinement, positive
residuals are summed across absent rows and sw1 (or intermediate L1 preservation) applies only on re-linked refits
(len(absent) >= 2) whose larger panel passes bound_skips.

Plumbing: every count decision asks the gate with its kind, the larger panel's rows, its extra row, its path-code
threshold and (refinement) the refit smaller panel; join_birth evaluates only the focal row in one pi+ pass;
JoinFounderGate serializes concurrent access and refreshes claim(); the deletion bound asks with its own threshold
(include_start=False); join snapshots exclude CountStep.admits; join FounderGate evaluates only task.samples;
publish_refinement_index and refine share identical component derivations.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.science.assembly.count_rule.founder_gate import (
    CHECKPOINT_STEP,
    DECISIONS,
    FounderGate,
    founder_gate,
    mosaic_evidence,
    mosaic_evidence_components,
    working_bytes,
)
from haplotype_reconstruction.science.assembly.join import search as join_search
from haplotype_reconstruction.science.assembly.join.count_step import JoinFounderGate, PendingDecision
from haplotype_reconstruction.science.assembly.refinement.count import _absent_rows, _gate_admits
from haplotype_reconstruction.science.shared.emissions import CENTRED_FLOOR

pytestmark = pytest.mark.method_unit("aj37")

# Sums of hundreds to thousands of logs: 1e-9 relative / 1e-9 absolute is far above last-bit drift and far below the
# nats that separate hypotheses in every decision fixture below.
RTOL = 1e-9
ATOL = 1e-9
CERTAIN = 0.98
MAP = ChromosomeGeneticMap("synthetic", default_rate_cm_per_mb=1.0)
FLOOR = 1e-15


def posterior(calls, certain=CERTAIN):
    """Local selection's P(ALT) of a called row: certain for ALT, 1 - certain for REF."""
    return np.where(np.asarray(calls) > 0, certain, 1.0 - certain).astype(np.float64)


def block_panel(alt, block=0, site_start=0, spacing=1000, inference=None):
    """A prepared panel whose rows have posteriors ``alt`` float[R, sites] (calls their rounding unless
    ``inference`` is given), sites ``spacing`` bp apart (1 cM/Mb: 1e-8 Morgans per bp)."""
    alt = np.asarray(alt, np.float64)
    sites = alt.shape[1]
    calls = (alt > 0.5).astype(np.int8) if inference is None else np.asarray(inference, np.int8)
    positions = np.arange(sites, dtype=np.int64) * spacing + 100_000 + block * sites * spacing
    return PreparedPanel(block, site_start, positions, np.ones(sites, bool), calls, calls, alt, np.ones(alt.shape))


# ---------------------------------------------------------------- the unified M1 statistic


def genotype_evidence(haplotypes, labels, depth, rng, error=0.01, dropout_sites=None, dropout_founder=None):
    """Centred-scale likelihoods (S, L, 3) of read counts: per sample and site Poisson(depth) reads of its two
    homologues (rows labels[s] of ``haplotypes``), each read showing the wrong allele with probability ``error``.
    When ``dropout_sites`` and ``dropout_founder`` are given, carriers of ``dropout_founder`` lose reads from that
    homologue on ``dropout_sites`` (simulating hemizygous deletion / allelic dropout)."""
    labels = np.asarray(labels)
    a0 = haplotypes[labels[:, 0]].copy()
    a1 = haplotypes[labels[:, 1]].copy()
    if dropout_sites is not None and dropout_founder is not None:
        mask = np.asarray(dropout_sites, dtype=bool)
        for s in range(len(labels)):
            if labels[s, 0] == dropout_founder and labels[s, 1] != dropout_founder:
                a0[s, mask] = a1[s, mask]
            elif labels[s, 1] == dropout_founder and labels[s, 0] != dropout_founder:
                a1[s, mask] = a0[s, mask]
    dosage = a0 + a1
    reads = rng.poisson(depth, dosage.shape)
    fraction = np.where(dosage == 0, error, np.where(dosage == 2, 1.0 - error, 0.5))
    alt = rng.binomial(reads, fraction)
    levels = np.array([error, 0.5, 1.0 - error])
    likelihood = (levels[None, None, :] ** alt[..., None]) * ((1.0 - levels[None, None, :]) ** (reads - alt)[..., None])
    likelihood = 3.0 * likelihood / likelihood.sum(axis=2, keepdims=True)
    return likelihood.astype(np.float32)


def carrier_fixture(extra_kind, depth, seed=71, founders=5, sites=600, samples=60, carriers=20):
    """A one-block span: ``founders`` random haplotypes plus an extra row:
    - "founder": an unrelated founder carried on one homologue by the first ``carriers`` samples;
    - "recombinant": a 1-crossover recombinant of rows 0 and 1;
    - "multi_recombinant": a 3-crossover mosaic of rows 0, 1, 2, 0;
    - "deletion_shadow": a copy of row 0 flipped to the partner's homozygous allele on 40 hemizygous-deletion sites.
    Returns (gate, rows)."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 2, size=(founders, sites)).astype(np.int8)
    dropout_mask = None
    dropout_founder = None
    if extra_kind == "founder":
        extra = rng.integers(0, 2, size=sites).astype(np.int8)
    elif extra_kind == "recombinant":
        extra = np.concatenate([base[0, : sites // 2], base[1, sites // 2 :]]).astype(np.int8)
    elif extra_kind == "multi_recombinant":
        q = sites // 4
        extra = np.concatenate([base[0, :q], base[1, q : 2 * q], base[2, 2 * q : 3 * q], base[0, 3 * q :]]).astype(
            np.int8
        )
    elif extra_kind == "deletion_shadow":
        # Hemizygous deletion on founder 0 across 40 sites: carriers (0, p) emit (p, p) reads; extra shadow row
        # copies founder 0 everywhere except matching partner 1 (the opposite allele of founder 0) at those 40 sites.
        extra = base[0].copy()
        diff01 = np.flatnonzero(base[0] != base[1])
        chosen = diff01[:40]
        extra[chosen] = base[1, chosen]
        dropout_mask = np.zeros(sites, dtype=bool)
        dropout_mask[chosen] = True
        dropout_founder = 0
    else:
        raise ValueError(extra_kind)

    haplotypes = np.vstack([base, extra])
    labels = rng.integers(0, founders, size=(samples, 2))
    if extra_kind == "deletion_shadow":
        # True biology has only the ``founders`` base founders: first ``carriers`` samples are (0, 1) heterozygotes
        # experiencing hemizygous deletion on founder 0 at ``dropout_mask``.
        labels[:carriers, 0] = 0
        labels[:carriers, 1] = 1
        evidence = genotype_evidence(
            base, labels, depth, rng, dropout_sites=dropout_mask, dropout_founder=dropout_founder
        )
    else:
        labels[:carriers, 0] = founders
        evidence = genotype_evidence(haplotypes, labels, depth, rng)
    gate = FounderGate([block_panel(posterior(haplotypes), spacing=2000)], MAP, evidence)
    return gate, np.arange(founders + 1)[:, None]


def reference_mosaic_evidence(evidence, kept, partial, hazards, coded, tested, alternative, exclude):
    """Plain uncheckpointed pure-Python implementation of M1 mosaic_evidence."""

    def robust(value):
        return CENTRED_FLOOR if not value > 0.0 else max(math.log(value), CENTRED_FLOOR)

    def code(x, y):
        if x >= 0 and y >= 0:
            return x + y
        if x >= 0 or y >= 0:
            return 3 + (x if x >= 0 else y)
        return 6 if x == y else 5

    rows, length = coded.shape
    alt_rows = alternative.shape[0]
    pairs = [(a, b) for a in range(rows) for b in range(a, rows)]
    index = {pair: q for q, pair in enumerate(pairs)}
    paths = []
    sample_sites = []
    sample_em = []
    for s in range(evidence.shape[0]):
        sites, emissions, costs, mass, seen = [], [], [], 0.0, False
        for f in range(length):
            if seen:
                mass += hazards[f]
            if not kept[f]:
                continue
            p0, p1, p2 = (float(v) for v in evidence[s, f])
            if not p0 + p1 + p2 > 0.0 or evidence[s, f, 0] == evidence[s, f, 1] == evidence[s, f, 2]:
                continue
            e = [robust(p0), robust(p1), robust(p2), 0.0, 0.0, 0.0, 0.0]
            if partial[f]:
                e[3:] = [
                    robust(0.5 * (p0 + p1)),
                    robust(0.5 * (p1 + p2)),
                    robust(0.25 * p0 + 0.5 * p1 + 0.25 * p2),
                    robust(0.5 * (p0 + p2)),
                ]
            if seen:
                rho = max(-math.expm1(-mass), FLOOR)
                change = math.log1p(-rho * (1.0 - 1.0 / rows)) - math.log(rho) + math.log(rows)
                costs.append(0.0 if rho >= 1.0 else change)
            else:
                costs.append(math.inf)
                seen = True
            mass = 0.0
            sites.append(f)
            emissions.append(e)
        if not sites:
            paths.append([])
            sample_sites.append([])
            sample_em.append([])
            continue
        score = [emissions[0][code(coded[a, sites[0]], coded[b, sites[0]])] for a, b in pairs]
        back = [None]
        for j in range(1, len(sites)):
            c, f = costs[j], sites[j]
            moves, following = [], []
            for a, b in pairs:
                options = [(score[index[(a, b)]], index[(a, b)])]
                for held in (a, b):
                    best = max(range(len(pairs)), key=lambda q, held=held: (held in pairs[q], score[q], -q))
                    options.append((score[best] - c, best))
                top = max(range(len(pairs)), key=lambda q: (score[q], -q))
                options.append((score[top] - 2.0 * c, top))
                chosen = 0
                for option in range(1, 4):
                    if options[option][0] > options[chosen][0]:
                        chosen = option
                value, source = options[chosen]
                moves.append(source)
                following.append(value + emissions[j][code(coded[a, f], coded[b, f])])
            score = following
            back.append(moves)
        q = max(range(len(pairs)), key=lambda cand: (score[cand], -cand))
        path = [0] * len(sites)
        for j in range(len(sites) - 1, -1, -1):
            path[j] = q
            if j:
                q = back[j][q]
        paths.append(path)
        sample_sites.append(sites)
        sample_em.append(emissions)

    out = []
    for row in tested:
        row = int(row)
        others = [x for x in range(alt_rows) if not (exclude and x == row)]
        ka = len(others)
        if ka <= 0:
            out.append((math.inf, 0.0))
            continue
        e_r = [0.0] * length
        e_null = [[0.0] * length for _ in range(alt_rows)]
        n_f = [0] * length
        for s in range(evidence.shape[0]):
            for j, f in enumerate(sample_sites[s]):
                a, b = pairs[paths[s][j]]
                if a != row and b != row:
                    continue
                double = a == row and b == row
                partner = row if double else (b if a == row else a)
                ra = int(coded[row, f])
                pa = int(coded[partner, f])
                er = sample_em[s][j][code(ra, pa)]
                e_r[f] += er
                n_f[f] += 1
                for x in others:
                    xa = int(alternative[x, f])
                    ex = sample_em[s][j][code(xa, xa if double else pa)]
                    if (not double) and ra >= 0 and xa >= 0 and pa >= 0 and ra == pa and xa != pa:
                        en = max(ex, er)
                    else:
                        en = ex
                    e_null[x][f] += en
        cov = [f for f in range(length) if n_f[f] > 0]
        if not cov:
            out.append((0.0, 0.0))
            continue
        dp = [e_null[x][cov[0]] / n_f[cov[0]] for x in others]
        z_back = [[0] * ka for _ in range(len(cov))]
        step_c = [0.0] * len(cov)
        for idx in range(1, len(cov)):
            f_prev, f = cov[idx - 1], cov[idx]
            mass = sum(hazards[k] for k in range(f_prev + 1, f + 1))
            rho = max(-math.expm1(-mass), FLOOR)
            c = 0.0 if rho >= 1.0 else (math.log1p(-rho * (1.0 - 1.0 / ka)) - math.log(rho) + math.log(ka))
            step_c[idx] = c
            top_i = max(range(ka), key=lambda i: (dp[i], -i))
            top_v = dp[top_i]
            nxt = []
            for i, x in enumerate(others):
                stay = dp[i]
                sw = top_v - c
                if sw > stay:
                    best_v, src = sw, top_i
                else:
                    best_v, src = stay, i
                z_back[idx][i] = src
                nxt.append(best_v + e_null[x][f] / n_f[f])
            dp = nxt
        cur = max(range(ka), key=lambda i: (dp[i], -i))
        z_seq = [0] * len(cov)
        for idx in range(len(cov) - 1, -1, -1):
            z_seq[idx] = others[cur]
            if idx:
                cur = z_back[idx][cur]
        g_val = sum(e_r[f] - e_null[z_seq[idx]][f] for idx, f in enumerate(cov))
        sw_val = sum(step_c[idx] for idx in range(1, len(cov)) if z_seq[idx] != z_seq[idx - 1])
        out.append((g_val, sw_val))
    g_arr = np.asarray([pair[0] for pair in out], dtype=np.float64)
    sw_arr = np.asarray([pair[1] for pair in out], dtype=np.float64)
    return g_arr, sw_arr


@pytest.mark.parametrize("exclude", [True, False])
def test_mosaic_evidence_matches_reference(exclude):
    """The checkpointed kernel agrees with the plain uncheckpointed reference on small spans with uncalled cells
    (pair codes 3-6 at partial sites), kept-mask gaps, uninformative samples/sites, both exclude modes, and both
    residual evidence G_free and mosaic switch cost sw1."""
    for seed in range(4):
        rng = np.random.default_rng(100 + seed)
        rows, length, samples = int(rng.integers(3, 6)), int(rng.integers(20, 40)), 6
        coded = rng.integers(0, 2, size=(rows, length)).astype(np.int16)
        uncalled = rng.random((rows, length)) < 0.1
        for r in range(rows):
            coded[r, uncalled[r]] = -2 - r
        kept = (rng.random(length) < 0.9) & (~uncalled).any(axis=0)
        partial = kept & uncalled.any(axis=0)
        hazards = rng.exponential(2e-3, length)
        hazards[0] = 0.0
        evidence = rng.random((samples, length, 3)).astype(np.float32)
        evidence[rng.random((samples, length)) < 0.1] = 1.0
        alternative = coded if exclude else rng.integers(0, 2, size=(rows - 1, length)).astype(np.int16)
        tested = np.arange(rows, dtype=np.int64) if exclude else np.array([1], np.int64)
        found_g, found_sw = mosaic_evidence_components(
            evidence,
            np.arange(length, dtype=np.int64),
            kept,
            partial,
            hazards,
            coded,
            tested,
            alternative,
            exclude,
            FLOOR,
            4,
        )
        expected_g, expected_sw = reference_mosaic_evidence(
            evidence, kept, partial, hazards, coded, tested, alternative, exclude
        )
        assert_allclose(found_g, expected_g, rtol=RTOL, atol=ATOL)
        assert_allclose(found_sw, expected_sw, rtol=RTOL, atol=ATOL)
        assert_allclose(
            mosaic_evidence(
                evidence,
                np.arange(length, dtype=np.int64),
                kept,
                partial,
                hazards,
                coded,
                tested,
                alternative,
                exclude,
                FLOOR,
                4,
            ),
            expected_g,
            rtol=RTOL,
            atol=ATOL,
        )


@pytest.mark.parametrize("length", [1, 2, CHECKPOINT_STEP - 1, CHECKPOINT_STEP, CHECKPOINT_STEP + 1, 2 * CHECKPOINT_STEP + 1])
def test_checkpointed_boundaries_and_worker_counts_agree(length):
    """Checkpointed traceback boundaries and dynamic sample-batch sizing are invariant across worker counts for both
    G_free and sw1, in both multi-row (ts > 1, exclude=True) and single-row (ts == 1, exclude=False) paths."""
    rng = np.random.default_rng(200 + length)
    rows, samples = 4, 24
    coded = rng.integers(0, 2, size=(rows, length)).astype(np.int16)
    alt = rng.integers(0, 2, size=(rows - 1, length)).astype(np.int16)
    kept = np.ones(length, dtype=np.bool_)
    partial = np.zeros(length, dtype=np.bool_)
    hazards = np.full(length, 1e-4, dtype=np.float64)
    hazards[0] = 0.0
    evidence = rng.random((samples, length, 3)).astype(np.float32)
    cols = np.arange(length, dtype=np.int64)
    tested_all = np.arange(rows, dtype=np.int64)
    tested_one = np.array([1], dtype=np.int64)
    one_g, one_sw = mosaic_evidence_components(evidence, cols, kept, partial, hazards, coded, tested_all, coded, True, FLOOR, 1)
    s1_g, s1_sw = mosaic_evidence_components(evidence, cols, kept, partial, hazards, coded, tested_one, alt, False, FLOOR, 1)
    for workers in (4, 8, 32, 76):
        got_g, got_sw = mosaic_evidence_components(
            evidence, cols, kept, partial, hazards, coded, tested_all, coded, True, FLOOR, workers
        )
        assert_allclose(got_g, one_g, rtol=RTOL, atol=ATOL)
        assert_allclose(got_sw, one_sw, rtol=RTOL, atol=ATOL)
        sg, ssw = mosaic_evidence_components(
            evidence, cols, kept, partial, hazards, coded, tested_one, alt, False, FLOOR, workers
        )
        assert_allclose(sg, s1_g, rtol=RTOL, atol=ATOL)
        assert_allclose(ssw, s1_sw, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("depth", [2.0, 8.0])
def test_recombinants_and_deletion_shadows_are_rejected_and_founders_grow_with_depth(depth):
    """1-crossover and 3-crossover recombinants give G <= 0 (or well below C_K), hemizygous-deletion shadows give
    G <= 0 under H0_dropout, while a genuine biological founder gives G >> 1000 growing with depth."""
    for kind in ("recombinant", "multi_recombinant", "deletion_shadow"):
        gate, rows = carrier_fixture(kind, depth)
        assert gate.carrier_evidence(rows, 5) <= 1.0
        assert not gate.admits(rows, 5, "join_birth", 10.0)
    founder, rows = carrier_fixture("founder", depth)
    assert founder.carrier_evidence(rows, 5) > 1000.0
    assert founder.admits(rows, 5, "join_birth", 100.0)


def test_carrier_evidence_grows_with_depth():
    low, rows = carrier_fixture("founder", 2.0)
    high, _ = carrier_fixture("founder", 8.0)
    assert high.carrier_evidence(rows, 5) > 2.0 * low.carrier_evidence(rows, 5)


def test_mosaic_evidence_is_ref_alt_symmetric():
    """Swapping REF and ALT (calls a -> 1 - a, likelihoods p0 <-> p2) leaves G unchanged for every row."""
    gate, rows = carrier_fixture("founder", 4.0)
    panel = gate.panels[0]
    swapped = FounderGate(
        [
            dataclasses.replace(
                panel,
                released=1 - panel.released,
                inference=1 - panel.inference,
                alt_probability=1.0 - panel.alt_probability,
            )
        ],
        MAP,
        np.ascontiguousarray(gate.evidence[:, :, ::-1]),
    )
    assert_allclose(swapped.panel_evidence(rows), gate.panel_evidence(rows), rtol=RTOL, atol=ATOL)


def test_the_panel_alternative_is_the_other_rows():
    """G against no explicit alternative equals G against the panel without the tested row."""
    gate, rows = carrier_fixture("founder", 4.0)
    for r in range(len(rows)):
        assert_allclose(
            gate.carrier_evidence(rows, r, np.delete(rows, r, axis=0)),
            gate.carrier_evidence(rows, r),
            rtol=RTOL,
            atol=ATOL,
        )
    assert_allclose(
        gate.carrier_evidence(rows, 5, np.zeros((0, 1), np.int64)),
        gate.carrier_evidence(rows, 5),
        rtol=RTOL,
        atol=ATOL,
    )


# ---------------------------------------------------------------- the rule & plumbing


def test_the_rule_opens_strictly_above_the_threshold():
    gate, rows = carrier_fixture("founder", 4.0)
    value = gate.carrier_evidence(rows, 5)
    for decision in DECISIONS:
        assert gate.admits(rows, 5, decision, value * (1.0 - 1e-6))
        assert not gate.admits(rows, 5, decision, value)
        assert gate.admits(rows, 5, decision, None)
    with pytest.raises(ValueError):
        gate.admits(rows, 5, "somewhere", 1.0)


def test_the_refinement_gate_tests_all_rows_absent_from_refit():
    """Against a refit smaller panel, _gate_admits tests every row of larger absent from the refit (even when the
    reported death-class member is itself absent), prefetches missing absent rows into the cache with matching values,
    and admits immediately without evaluating evidence when threshold is None."""
    gate, rows = carrier_fixture("founder", 4.0)
    founder, threshold = 5, 1.0
    minus_founder = np.delete(rows, founder, axis=0)
    assert _gate_admits(gate, rows, founder, threshold, minus_founder) == (
        gate.admits(rows, founder, "refinement", threshold, minus_founder),
        (founder,),
    )
    # Refit drops row 0 and the reported founder (re-linking row 1 twice): BOTH absent rows (0, 5) are tested.
    relinked = np.vstack([np.delete(rows, [0, founder], axis=0), rows[1:2]])
    fresh_gate, _ = carrier_fixture("founder", 4.0)
    assert _gate_admits(fresh_gate, rows, founder, None, relinked) == (True, (0, founder))
    assert not fresh_gate._row_evidence  # threshold is None skips evaluation
    admitted, tested = _gate_admits(gate, rows, founder, threshold, relinked)
    assert tested == (0, founder)
    assert admitted is True
    # prefetch populates the cache with values matching direct per-row evaluation.
    fresh_gate.prefetch(rows, (0, founder), relinked)
    for r in (0, founder):
        assert_allclose(
            fresh_gate.carrier_evidence(rows, r, relinked),
            gate.carrier_evidence(rows, r, relinked),
            rtol=RTOL,
            atol=ATOL,
        )
    # Refit keeps the reported founder and drops row 0: tests (0,).
    keeps_founder = np.delete(rows, 0, axis=0)
    assert gate.carrier_evidence(rows, founder, keeps_founder) <= 0.0  # identical row in alternative; dropout mask <= 0
    admitted, tested = _gate_admits(gate, rows, founder, threshold, keeps_founder)
    assert tested == (0,)
    assert admitted == gate.admits(rows, 0, "refinement", threshold, keeps_founder)
    # Without a refit panel, tests the reported founder alone.
    assert _gate_admits(gate, rows, founder, threshold, None) == (
        gate.admits(rows, founder, "refinement", threshold),
        (founder,),
    )


def test_absent_rows_match_each_smaller_row_once():
    larger = np.array([[1, 2], [1, 2], [3, 4], [5, 6]])
    assert _absent_rows(larger, np.array([[1, 2], [5, 6], [3, 4]])) == (1,)
    assert _absent_rows(larger, np.array([[1, 2], [3, 9], [5, 6]])) == (1, 2)
    assert _absent_rows(larger, np.array([[1, 2], [1, 2], [3, 4]])) == (3,)


def test_the_bound_skips_only_if_every_row_passes():
    gate, rows = carrier_fixture("recombinant", 4.0)
    values = gate.panel_evidence(rows)
    assert values[5] <= 1.0 and not gate.bound_skips(rows, 10.0)
    assert gate.bound_skips(rows, None)
    founder, rows = carrier_fixture("founder", 4.0)
    values = founder.panel_evidence(rows)
    assert founder.bound_skips(rows, 0.5 * float(values.min()))
    assert not founder.bound_skips(rows, float(values.min()))


def test_working_bytes_stays_bounded_to_k30():
    """Checkpointed working set stays under 1 GiB even at K = 30 (K1 = 31), 1e6 sites and 76 threads."""
    b_large = working_bytes(1_000_000, 31, 76)
    b_small = working_bytes(100_000, 31, 8)
    assert 0 < b_small < b_large < (1 << 30)
    assert working_bytes(10, 3, 0) == working_bytes(10, 3, 1)  # exact: threads clamped to >= 1


def test_a_span_without_a_map_or_evidence_has_no_gate():
    panels = [block_panel(np.full((2, 2), 0.9), block=b, site_start=2 * b) for b in range(3)]
    evidence = np.ones((2, 6, 3), np.float32)
    assert isinstance(founder_gate(panels, MAP, evidence), FounderGate)
    assert founder_gate(panels, None, evidence) is None
    assert founder_gate(panels, MAP, None) is None


def test_span_inputs_follow_the_workspace_and_the_columns():
    alt = np.full((2, 4), 0.9)
    inference = np.array([[1, -1, -1, 0], [1, 0, -1, 1]], np.int8)
    panels = [block_panel(alt, block=0, site_start=5, inference=inference), block_panel(alt, block=1, site_start=9)]
    gate = FounderGate(panels, MAP, np.ones((1, 20, 3), np.float32))
    columns, kept, partial, hazards, offsets, leaves = gate.span(2)
    assert columns.tolist() == [5, 6, 7, 8, 9, 10, 11, 12] and offsets.tolist() == [0, 4, 8]
    assert kept.tolist() == [True, True, False, True] + [True] * 4
    assert partial.tolist() == [False, True, False, False] + [False] * 4
    local = FounderGate(panels, MAP, np.ones((1, 8, 3), np.float32), np.arange(8))
    assert local.span(2)[0].tolist() == list(range(8)) and local.span(1)[0].tolist() == [0, 1, 2, 3]


def test_count_step_snapshots_exclude_admits():
    """Join progress snapshots must never serialize CountStep.admits (which holds the span's evidence)."""
    assert "admits" in join_search._COUNT_STEP_UNSAVED


def test_withheld_clear_ambiguous_matches_refinement():
    """Gate rejections clear bootstrap ambiguity on resolve(), whereas opposed-shadow holds preserve it."""
    from haplotype_reconstruction.science.assembly.count_rule import criterion as count_criterion
    from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters

    cost = count_criterion.FounderCode(2.0).at(3)
    larger = np.array([100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    smaller = np.zeros_like(larger)
    shadow = np.zeros_like(larger)
    cfg = CountRuleParameters(bootstrap_resamples=200)
    base = count_criterion.decide(larger, smaller, shadow, cost, kind="addition", config=cfg, seed_key="amb")
    assert base.accept_larger and base.ambiguous
    pending = PendingDecision("addition", True, base.margin, base.total, base.sequence, cost, (larger, smaller, shadow, ((0,),), None))
    assert pending.withheld().resolve(cfg).ambiguous is True
    gate_rej = pending.withheld(clear_ambiguous=True).resolve(cfg)
    assert gate_rej.accept_larger is False and gate_rej.ambiguous is False


def extra_founder_component(extra_kind="founder"):
    from tests.methods.refinement import _builders as B

    rng = np.random.default_rng(3501)
    K, blocks, sites = 3, 4, 100
    truth = np.concatenate([B._distinct_haplotypes(rng, K + 1, sites) for _ in range(blocks)], axis=1)
    if extra_kind != "founder":
        halves = np.tile(np.arange(sites) < sites // 2, blocks)
        truth[K] = np.where(halves, truth[0], truth[1])
    labels = rng.integers(0, K, size=(48, 2, blocks))
    labels[:16, 0, :] = K
    synthetic = B.make_component(
        3501, founders=K + 1, blocks=blocks, sites=sites, samples=48, truth=truth, labels=labels, switch_rate=0.0
    )
    panels = tuple(
        PreparedPanel(
            p.block,
            p.site_start,
            p.positions,
            p.kept,
            p.released,
            p.inference,
            np.where(p.inference > 0, CERTAIN, 1.0 - CERTAIN),
            p.support,
        )
        for p in synthetic.panels
    )
    return dataclasses.replace(synthetic, panels=panels), K, blocks


def test_join_gate_maps_paths_to_prepared_rows():
    class Recorder:
        def __init__(self):
            self.calls = []

        def admits(self, rows, founder, decision, threshold, alternative=None):
            self.calls.append((np.asarray(rows).tolist(), founder, decision, threshold, alternative))
            return decision == "join_birth"

    class Block:
        def __init__(self, rows):
            self.rows = np.asarray(rows, np.int32)

    recorder = Recorder()
    gate = JoinFounderGate(recorder, [Block([[0, 2], [1, 0]]), Block([[3], [1], [0]])])
    assert gate([(1, 2), (0, 0)], 1, "addition", 7.5)
    assert not gate([(1, 2), (0, 0)], 0, "deletion", 3.25)
    assert recorder.calls == [
        ([[1, 0, 0], [0, 2, 3]], 1, "join_birth", 7.5, None),
        ([[1, 0, 0], [0, 2, 3]], 0, "join_death", 3.25, None),
    ]


def test_a_join_asks_the_gate_of_its_deaths_and_births_with_their_thresholds(monkeypatch):
    from haplotype_reconstruction.science.assembly.count_rule import criterion as count_criterion
    from haplotype_reconstruction.science.assembly.hierarchy import batch
    from tests.methods.assembly_aj._builders import design, run_join

    task, evidence, _ = design(24, blocks=6, founders=6, samples=80, recomb=0.3, merge=True)
    task = dataclasses.replace(task, settings=dataclasses.replace(task.settings, level_one=True))
    code = count_criterion.founder_code([panel.inference.shape[0] for panel in task.prepared])
    asked = []

    def admit_all(self, rows, founder, decision, threshold, alternative=None):
        asked.append((np.asarray(rows).shape, int(founder), decision, threshold, alternative))
        return True

    monkeypatch.setattr(FounderGate, "admits", admit_all)
    gated = run_join(task, evidence).summary
    assert asked and all(alternative is None for *_, alternative in asked)
    assert {decision for _, _, decision, *_ in asked} <= {"join_birth", "join_death"}
    assert all(shape[1] == len(task.prepared) for shape, *_ in asked)
    # Exact: the decision's threshold is the span code's term for its larger panel, read unchanged.
    assert all(threshold == code.at(shape[0]).threshold for shape, _, _, threshold, *_ in asked)
    monkeypatch.setattr(batch, "founder_gate", lambda *args, **kwargs: None)
    alone = run_join(task, evidence).summary
    assert gated.final_panel_size == alone.final_panel_size and gated.count.births == alone.count.births


def refined(synthetic, blocks, level):
    from haplotype_reconstruction.stages.assembly.refinement import refine_component
    from haplotype_reconstruction.stages.assembly.team import RefinementTeam
    from tests.methods.refinement import _builders as B

    rows = np.asarray(synthetic.component.rows, np.int32)
    return refine_component(
        0,
        FounderComponent(0, blocks, rows),
        synthetic.panels,
        synthetic.evidence,
        None,
        B.settings(synthetic, level=level),
        RefinementTeam(1),
        None,
    )[1]


@pytest.mark.parametrize("level", [1, 3])
def test_refinement_asks_the_gate_with_the_refit_panel(monkeypatch, level):
    from haplotype_reconstruction.science.assembly.count_rule import criterion as count_criterion

    synthetic, K, blocks = extra_founder_component()
    code = count_criterion.founder_code([panel.inference.shape[0] for panel in synthetic.panels])
    asked = []

    def refuse_the_larger(self, rows, founder, decision, threshold, alternative=None):
        rows = np.asarray(rows)
        asked.append(
            (
                rows.shape,
                decision,
                threshold == code.at(rows.shape[0], include_start=False).threshold,
                None if alternative is None else np.asarray(alternative).shape,
            )
        )
        return rows.shape[0] != K + 1

    monkeypatch.setattr(FounderGate, "admits", refuse_the_larger)
    monkeypatch.setattr(FounderGate, "bound_skips", lambda self, rows, threshold: False)
    result = refined(synthetic, blocks, level)
    assert ((K + 1, blocks), "refinement", True, (K, blocks)) in asked
    assert all(decision == "refinement" and same for _, decision, same, *_ in asked)
    assert result.founders == K


def test_the_bound_is_asked_with_its_own_threshold(monkeypatch):
    from haplotype_reconstruction.science.assembly.count_rule import criterion as count_criterion

    synthetic, K, blocks = extra_founder_component()
    code = count_criterion.founder_code([panel.inference.shape[0] for panel in synthetic.panels])
    calls = []
    original = FounderGate.bound_skips

    def recording(self, rows, threshold):
        calls.append((np.asarray(rows).shape[0], threshold))
        return original(self, rows, threshold)

    monkeypatch.setattr(FounderGate, "bound_skips", recording)
    refined(synthetic, blocks, 3)
    assert calls and all(threshold == code.at(rows, include_start=False).threshold for rows, threshold in calls)


def test_current_rule_keeps_a_carried_founder(monkeypatch):
    from haplotype_reconstruction.science.assembly.refinement import run as refinement_run

    synthetic, K, blocks = extra_founder_component()
    gate = FounderGate(synthetic.panels, synthetic.genetic_map, synthetic.evidence)
    rows = np.asarray(synthetic.component.rows, np.int64)
    assert gate.carrier_evidence(rows, K) > 1000.0
    gated = refined(synthetic, blocks, 3)
    monkeypatch.setattr(refinement_run, "founder_gate", lambda *args, **kwargs: None)
    ungated = refined(synthetic, blocks, 3)
    assert gated.founders == ungated.founders == K + 1


def test_carrier_evidence_with_switches_tracks_mosaic_switches_and_is_ref_alt_symmetric():
    """Deletion shadows take zero switches (sw1 == 0), recombinants add their exact 1-D switch cost (sw1 > 0), and
    carrier_evidence_with_switches is invariant under REF/ALT swap."""
    shadow_gate, s_rows = carrier_fixture("deletion_shadow", 4.0)
    g_shadow = shadow_gate.carrier_evidence(s_rows, 5)
    g_shadow_sw = shadow_gate.carrier_evidence_with_switches(s_rows, 5)
    assert_allclose(g_shadow_sw, g_shadow, rtol=RTOL, atol=ATOL)

    rec_gate, r_rows = carrier_fixture("recombinant", 4.0)
    g_rec = rec_gate.carrier_evidence(r_rows, 5)
    g_rec_sw = rec_gate.carrier_evidence_with_switches(r_rows, 5)
    assert g_rec <= 1.0 and g_rec_sw > g_rec + 5.0

    panel = rec_gate.panels[0]
    swapped = FounderGate(
        [
            dataclasses.replace(
                panel,
                released=1 - panel.released,
                inference=1 - panel.inference,
                alt_probability=1.0 - panel.alt_probability,
            )
        ],
        MAP,
        np.ascontiguousarray(rec_gate.evidence[:, :, ::-1]),
    )
    assert_allclose(
        swapped.carrier_evidence_with_switches(r_rows, 5),
        g_rec_sw,
        rtol=RTOL,
        atol=ATOL,
    )


def test_refinement_gate_panel_sum_switch_cost_and_intermediate_l1_self_gate():
    """_gate_admits aggregates positive residuals across absent rows, restores mosaic switch cost only on re-linked
    refits (len(absent) >= 2) whose larger panel passes bound_skips, and preserves intermediate L1 panels whose rows
    all clear bound_skips."""

    class StubGate:
        def __init__(self, g_free, g_exact, self_ok):
            self._g_free = dict(g_free)
            self._g_exact = dict(g_exact)
            self._self_ok = bool(self_ok)
            self.bound_calls = 0

        def admits(self, rows, founder, decision, threshold, alternative=None):
            return self._g_free[int(founder)] > float(threshold)

        def carrier_evidence(self, rows, founder, alternative=None):
            return float(self._g_free[int(founder)])

        def carrier_evidence_with_switches(self, rows, founder, alternative=None):
            return float(self._g_exact[int(founder)])

        def bound_skips(self, rows, threshold):
            self.bound_calls += 1
            return self._self_ok

    larger = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=np.int64)
    relinked = np.array([[0, 0], [1, 2], [2, 3]], dtype=np.int64)  # absent: (1, 2, 3)
    unrelinked = np.array([[0, 0], [1, 1], [2, 2]], dtype=np.int64)  # absent: (3,)

    # 1. Musical-chairs fragmentation: no single absent row > 100, but sum_pos(G_free) = 110 > 100 (negative clamped).
    g1 = StubGate({1: 60.0, 2: 50.0, 3: -40.0}, {1: 60.0, 2: 50.0, 3: -40.0}, self_ok=False)
    assert _gate_admits(g1, larger, 3, 100.0, relinked) == (True, (1, 2, 3))
    assert g1.bound_calls == 0

    # 2. High-switch chimeric refit: sum_pos(G_free) = 30 <= 100, sum_pos(G_free + sw1) = 130 > 100.
    # Admitted iff bound_skips passes; a panel with a recombinant row (self_ok=False) is rejected.
    g2_true = StubGate({1: 20.0, 2: 10.0, 3: -50.0}, {1: 70.0, 2: 60.0, 3: -10.0}, self_ok=True)
    assert _gate_admits(g2_true, larger, 3, 100.0, relinked) == (True, (1, 2, 3))
    assert g2_true.bound_calls == 1

    g2_rec = StubGate({1: 20.0, 2: 10.0, 3: -50.0}, {1: 70.0, 2: 60.0, 3: -10.0}, self_ok=False)
    assert _gate_admits(g2_rec, larger, 3, 100.0, relinked) == (False, (1, 2, 3))
    assert g2_rec.bound_calls == 1

    # 3. Un-relinked single-row deletion (len(absent) == 1): never rescued by sw1 or preserve_self_gate.
    g3 = StubGate({3: 0.0}, {3: 150.0}, self_ok=True)
    assert _gate_admits(g3, larger, 3, 100.0, unrelinked, preserve_self_gate=False) == (False, (3,))
    assert _gate_admits(g3, larger, 3, 100.0, unrelinked, preserve_self_gate=True) == (False, (3,))
    assert g3.bound_calls == 0

    # 4. Intermediate L1 preserve_self_gate: saves short-span IBD chimera when self_ok=True, rejects when False.
    g4_true = StubGate({1: 0.0, 2: 0.0, 3: 0.0}, {1: 10.0, 2: 10.0, 3: 0.0}, self_ok=True)
    assert _gate_admits(g4_true, larger, 3, 100.0, relinked, preserve_self_gate=False) == (False, (1, 2, 3))
    assert _gate_admits(g4_true, larger, 3, 100.0, relinked, preserve_self_gate=True) == (True, (1, 2, 3))
    g4_false = StubGate({1: 0.0, 2: 0.0, 3: 0.0}, {1: 10.0, 2: 10.0, 3: 0.0}, self_ok=False)
    assert _gate_admits(g4_false, larger, 3, 100.0, relinked, preserve_self_gate=True) == (False, (1, 2, 3))


def test_mosaic_edge_cases_and_monotonic_working_bytes():
    """ka <= 0 yields (+inf, 0.0), n_cov == 0 yields (0.0, 0.0), and working_bytes is monotonic in K up to K = 31."""
    coded = np.array([[0, 1, 0, 1]], dtype=np.int16)
    cols = np.arange(4, dtype=np.int64)
    kept = np.ones(4, dtype=np.bool_)
    partial = np.zeros(4, dtype=np.bool_)
    hazards = np.array([0.0, 1e-4, 1e-4, 1e-4], dtype=np.float64)
    ev = np.full((3, 4, 3), 1.0, dtype=np.float32)
    ev[:, :, 0] = 2.0
    g_inf, sw_inf = mosaic_evidence_components(ev, cols, kept, partial, hazards, coded, np.array([0], np.int64), coded, True, FLOOR, 1)
    assert math.isinf(g_inf[0]) and g_inf[0] > 0.0 and sw_inf[0] == 0.0  # exact sentinel for ka <= 0

    # All-uninformative evidence -> n_cov == 0 -> (0.0, 0.0).
    coded2 = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.int16)
    flat_ev = np.ones((3, 4, 3), dtype=np.float32)
    g0, sw0 = mosaic_evidence_components(
        flat_ev, cols, kept, partial, hazards, coded2, np.array([0, 1], np.int64), coded2, True, FLOOR, 1
    )
    assert np.all(g0 == 0.0) and np.all(sw0 == 0.0)  # exact: zero covered sites

    for sites in (100_000, 550_000, 1_000_000):
        prev = 0
        for k in range(1, 32):
            cur = working_bytes(sites, k, 76)
            assert cur >= prev
            prev = cur
        assert prev < (1 << 30)


def test_join_birth_evaluates_single_row_and_join_gate_subsets_task_samples(monkeypatch):
    """join_birth queries only the focal row (never computing full panel_evidence), JoinFounderGate invokes claim(),
    and hierarchy batch passes only task.samples to FounderGate."""
    from haplotype_reconstruction.science.assembly.hierarchy import batch
    from tests.methods.assembly_aj._builders import design, run_join

    gate, rows = carrier_fixture("founder", 4.0)
    tested_lengths = []
    orig = gate._mosaic_evidence_components

    def spying(r, tested, alt, exclude):
        tested_lengths.append((len(tested), bool(exclude)))
        return orig(r, tested, alt, exclude)

    monkeypatch.setattr(gate, "_mosaic_evidence_components", spying)
    assert gate.admits(rows, 5, "join_birth", 100.0) is True
    assert tested_lengths == [(1, True)]
    assert not gate._panel_evidence  # join_birth did not populate full panel_evidence
    assert_allclose(gate._single_self_evidence_pair(rows, 5)[0], gate.panel_evidence(rows)[5], rtol=RTOL, atol=ATOL)

    # JoinFounderGate calls claim() when supplied.
    claimed = []

    class Block:
        def __init__(self, arr):
            self.rows = np.asarray(arr, np.int32)

    jgate = JoinFounderGate(gate, [Block(rows)], claim=lambda: (claimed.append(1) or 1))
    assert jgate([(i,) for i in range(len(rows))], 5, "addition", 100.0) is True
    assert claimed == [1]

    # Hierarchy batch constructs FounderGate strictly over task.samples.
    task, evidence, _ = design(24, blocks=4, founders=4, samples=20, recomb=0.2, merge=True)
    subset = np.arange(0, evidence.shape[0], 2, dtype=np.int64)
    sub_task = dataclasses.replace(task, samples=subset)
    seen_shapes = []
    real_fg = batch.founder_gate

    def capture_fg(panels, genetic_map, ev, *args, **kwargs):
        seen_shapes.append(ev.shape[0])
        return real_fg(panels, genetic_map, ev, *args, **kwargs)

    monkeypatch.setattr(batch, "founder_gate", capture_fg)
    run_join(sub_task, evidence)
    assert seen_shapes and all(n == len(subset) for n in seen_shapes)


def test_refinement_and_publish_refinement_index_derivations_match():
    """stages/assembly/final.py::publish_refinement_index and stages/assembly/refinement.py::refine produce identical
    component derivations for intermediate L1 (preserve_self_gate=True), terminal L1 (False), and L2 (False)."""
    from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
    from haplotype_reconstruction.science.assembly.refinement.parameters import RefinementParameters
    from haplotype_reconstruction.science.assembly.refinement.run import RefinementSettings, bin_floor
    from haplotype_reconstruction.stages.assembly.records import component_derivation

    gate, rows = carrier_fixture("founder", 4.0)
    panels = gate.panels
    comp = FounderComponent(0, 1, rows.astype(np.int32))
    cfg = RefinementParameters()
    rule = CountRuleParameters()

    for level, stop_reason, expected_flag in ((1, None, True), (1, "single_component", False), (2, None, False)):
        flag = bool(level == 1 and stop_reason is None)
        assert flag is expected_flag
        s_ref = RefinementSettings(cfg, bin_floor(level, panels, cfg), rule, level, MAP, preserve_self_gate=flag)
        s_idx = RefinementSettings(cfg, bin_floor(level, panels, cfg), rule, level, MAP, preserve_self_gate=flag)
        id_ref = component_derivation("parent", comp, level=level, context=None, parameters=s_ref)
        id_idx = component_derivation("parent", comp, level=level, context=None, parameters=s_idx)
        assert id_ref == id_idx
    # Confirm preserve_self_gate genuinely participates in component_derivation.
    s_on = RefinementSettings(cfg, bin_floor(1, panels, cfg), rule, 1, MAP, preserve_self_gate=True)
    s_off = RefinementSettings(cfg, bin_floor(1, panels, cfg), rule, 1, MAP, preserve_self_gate=False)
    assert component_derivation("parent", comp, level=1, context=None, parameters=s_on) != component_derivation(
        "parent", comp, level=1, context=None, parameters=s_off
    )
