"""Wave 5 scientific tests for painting, contamination, and founder refit fixes:
- B-064: exact reversible Poisson-occupancy foreign-read Markov chain
- B-065: robust_z zero-MAD behavior & population_flags likelihood-ratio support on all paths
- B-072: contamination cells, pooling, and correction in consistent input coding across mixed search_alleles_reversed
- B-074: general bipartite component masking (size >= 2) & ref_scale exclusion in yield_loss
- B-194: symmetric Q_BINS = 257 / Q_CENTRES / q_bin under 0/1 REF/ALT swap
- B-196: decide() gates donor naming on excess alpha, likelihood-ratio statistic, and residual
- B-205: post-relabelling copying model refit, c{i}/relabelled_model progress key, and model_sink
- B-271: science/painting/states.py shares symmetry helpers from science/shared/symmetry.py
"""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.evidence import (
    ContigEvidence,
    EvidenceDecisions,
    FixedFitDetails,
    ReadModelDecision,
    ReadModelFit,
    SiteQualityDecision,
    SiteQualityFit,
    TieCounts,
)
from haplotype_reconstruction.science.evidence.run import PreparedEvidence
from haplotype_reconstruction.science.painting import contamination as contam
from haplotype_reconstruction.science.painting import read_operator, states
from haplotype_reconstruction.science.painting.diagnostics import summarise as summarise_painting
from haplotype_reconstruction.science.painting.parameters import (
    CONTAMINATION_ALPHA_FLOOR,
    CONTAMINATION_DONOR_RESIDUAL,
    CONTAMINATION_Z_FLOOR,
)
from haplotype_reconstruction.science.refit import yield_loss as refit_yl
from haplotype_reconstruction.science.shared import symmetry
from haplotype_reconstruction.stages.evidence import records as evidence_records
from haplotype_reconstruction.stages.painting import compute as painting_compute
from haplotype_reconstruction.stages.painting import contamination as contam_stage
from haplotype_reconstruction.stages.painting import contamination_records as contam_records
from haplotype_reconstruction.stages.painting import records as painting_records
from haplotype_reconstruction.stages.painting.tasks import _Progress
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.protocol import NumericalPolicy, resume
from haplotype_reconstruction.store.store import CheckpointStore
from tests.methods.painting import _builders as pb
from tests.methods.painting.test_continuity_and_sharing import _exchange

# Continuous comparisons: rtol=1e-9, atol=1e-10 sits far above float64 ULP drift and below any meaningful scale.
RTOL = 1e-9
ATOL = 1e-10


# --------------------------------------------------------------------------- B-064: exact reversible foreign chain


@pytest.mark.parametrize("m", [0.0, 1e-12, 0.01, 0.5, 1.0, 5.0])
@pytest.mark.parametrize("phi", [0.0, 0.25, 0.5, 0.99, 1.0])
def test_b064_foreign_chain_multistep_stationarity_and_reversibility(m: float, phi: float):
    """Exact Poisson occupancy chain preserves (p0 * pi, p1) over multi-step powers and reverses any path."""
    rng = np.random.default_rng(6401)
    own = 4
    law = rng.dirichlet(np.ones(own), size=(1, 1))
    # Reversible own-class transition matrix: T = (1 - a) * I + a * (1 * law^T)
    T = 0.3 * law[:, :, None, :] + 0.7 * np.eye(own)[None, None]
    chain, chain_law = read_operator.foreign_chain(
        T, law, np.array([[phi]], dtype=np.float64), np.array([m], dtype=np.float64)
    )
    P = chain[0, 0]
    pi = chain_law[0, 0]
    p0 = float(np.exp(-m))
    p1 = float(-np.expm1(-m))

    assert_allclose(pi[:own], p0 * law[0, 0], rtol=RTOL, atol=ATOL)
    assert_allclose(pi[own], p1, rtol=RTOL, atol=ATOL)
    # Multi-step invariance: pi @ P^5 == pi and detailed balance pi_a P_{a,b} == pi_b P_{b,a}.
    P5 = np.linalg.matrix_power(P, 5)
    assert_allclose(pi @ P5, pi, rtol=RTOL, atol=ATOL)
    flux = pi[:, None] * P
    assert_allclose(flux, flux.T, rtol=RTOL, atol=ATOL)
    # Path reversal invariance for a 4-step trajectory crossing own <-> foreign states.
    path = (0, own, own, 2)
    fwd = pi[path[0]] * P[path[0], path[1]] * P[path[1], path[2]] * P[path[2], path[3]]
    rev = pi[path[3]] * P[path[3], path[2]] * P[path[2], path[1]] * P[path[1], path[0]]
    assert_allclose(fwd, rev, rtol=RTOL, atol=ATOL)


def test_b064_small_m_limit_has_no_cancellation():
    """At tiny positive foreign depth m = 1e-12, exit probability matches limit 1 - phi without cancellation."""
    law = np.array([[[0.2, 0.3, 0.5]]], dtype=np.float64)
    T = np.broadcast_to(np.eye(3), (1, 1, 3, 3)).copy()
    for phi in (0.0, 0.25, 0.5, 0.99, 1.0):
        chain, _ = read_operator.foreign_chain(T, law, np.array([[phi]]), np.array([1e-12]))
        leave = float(chain[0, 0, 3, :3].sum())
        assert_allclose(leave, 1.0 - phi, rtol=1e-9, atol=1e-10)


# --------------------------------------------------------------------------- B-194: symmetric Q_BINS = 257


def test_b194_q_bin_and_centres_exact_reflection_symmetry():
    """Q_BINS = 257 with Q_CENTRES = arange(257) / 256 satisfies q_bin(1 - q) == 256 - q_bin(q) everywhere."""
    assert contam.Q_BINS == 257
    assert contam.Q_CENTRES.shape == (257,)
    assert contam.Q_CENTRES[0] == 0.0
    assert contam.Q_CENTRES[128] == 0.5
    assert contam.Q_CENTRES[256] == 1.0
    assert_array_equal(contam.Q_CENTRES[::-1], 1.0 - contam.Q_CENTRES)

    # Exact endpoints, midpoint, exact grid points, half-integer tie boundaries (both even and odd k), and randoms.
    rng = np.random.default_rng(19401)
    grid = np.arange(257, dtype=np.float64) / 256.0
    halfs = (np.arange(256, dtype=np.float64) + 0.5) / 256.0
    qs = np.concatenate((grid, halfs, rng.uniform(0.0, 1.0, 5000)))
    b = contam.q_bin(qs)
    b_swap = contam.q_bin(1.0 - qs)
    assert_array_equal(b_swap, (contam.Q_BINS - 1) - b)
    assert_allclose(contam.Q_CENTRES[b_swap], 1.0 - contam.Q_CENTRES[b], rtol=RTOL, atol=ATOL)


def test_b194_population_fit_exact_swap_invariance_with_asymmetric_het():
    """0/1 REF/ALT swap (alt -> depth - alt, q -> 1 - q, law -> law[:, ::-1], h -> 1 - h) leaves fit_population
    invariant across both single-dosage cells and soft split-dosage sites."""
    rng = np.random.default_rng(19402)
    n_sites = 1200
    h = 0.42
    alpha_true = 0.12
    err_true = 0.003
    q = rng.uniform(0.0, 1.0, n_sites)
    # Include exact 0, 0.5, 1.0 and half-integer tie boundaries.
    q[:5] = [0.0, 0.5, 1.0, 0.5 / 256.0, 127.5 / 256.0]
    g = rng.integers(0, 3, n_sites)
    theta = np.array([err_true, h, 1.0 - err_true])[g]
    depth = rng.integers(2, 16, n_sites)
    alt = rng.binomial(depth, (1.0 - alpha_true) * theta + alpha_true * q)
    # Mix single-dosage and soft split-dosage laws.
    law = np.zeros((n_sites, 3), dtype=np.float64)
    law[:800][np.arange(800), g[:800]] = rng.uniform(0.6, 1.0, 800)
    law[800:] = rng.dirichlet(np.ones(3), n_sites - 800) * 0.9

    a1, r1, s1 = contam.population_cells(alt, depth, law, q)
    a2, r2, s2 = contam.population_cells(depth - alt, depth, law[:, ::-1], 1.0 - q)
    assert_allclose(a2, r1[::-1, ::-1], rtol=RTOL, atol=ATOL)
    assert_allclose(r2, a1[::-1, ::-1], rtol=RTOL, atol=ATOL)
    assert_array_equal(s2.bins, (contam.Q_BINS - 1) - s1.bins)

    fit1 = contam.fit_population(a1, r1, h, s1)
    fit2 = contam.fit_population(a2, r2, 1.0 - h, s2)
    # Both parameters are continuous. Compare well above iterative and floating point noise,
    # orders of magnitude below CONTAMINATION_ALPHA_FLOOR (8e-3).
    assert_allclose(fit2.alpha, fit1.alpha, rtol=1e-6, atol=1e-7)
    assert_allclose(fit2.error, fit1.error, rtol=1e-9, atol=1e-10)
    assert_allclose(fit2.log_likelihood, fit1.log_likelihood, rtol=RTOL, atol=ATOL)
    assert_allclose(fit2.log_likelihood_null, fit1.log_likelihood_null, rtol=RTOL, atol=ATOL)
    assert_allclose(fit2.zero_alpha_support, fit1.zero_alpha_support, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- B-065: robust_z & population_flags


def _make_fit(alpha: float, stat: float, support: float = 0.0, error: float = 1e-3) -> contam.AlphaFit:
    return contam.AlphaFit(
        alpha=alpha,
        error=error,
        log_likelihood=0.5 * stat,
        log_likelihood_null=0.0,
        zero_alpha_support=support,
    )


def test_b065_robust_z_zero_mad_returns_zeros_without_positive_min_inflation():
    """robust_z returns zeros whenever MAD == 0 (never dividing by smallest positive deviation)."""
    assert_array_equal(contam.robust_z(np.array([], dtype=np.float64)), np.zeros(0, dtype=np.float64))
    assert_array_equal(contam.robust_z(np.zeros(10)), np.zeros(10))
    # 10 zeros + 1 tiny perturbation (1e-6) + 1 moderate value (0.02): MAD == 0 -> all zeros, never ~13500!
    assert_array_equal(contam.robust_z(np.array([0.0] * 10 + [1e-6, 0.02])), np.zeros(12))
    # Positive median (0.02) with >50% tied (MAD == 0) + tiny deviation: still all zeros!
    assert_array_equal(contam.robust_z(np.array([0.02] * 8 + [0.02 + 1e-7, 0.05])), np.zeros(10))


def test_b065_population_flags_requires_stat_on_all_paths_and_no_zero_mad_bypass():
    """population_flags enforces stat >= z_floor**2 on both MAD > 0 and MAD == 0 paths and removes the |= bypass."""
    af = CONTAMINATION_ALPHA_FLOOR  # 0.008
    zf = CONTAMINATION_Z_FLOOR      # 4.0 -> z_floor**2 = 16.0

    # 1. MAD > 0: high alpha & high z, but insufficient likelihood-ratio stat (< 16) -> NOT flagged!
    # v4.52.0 D08-01: zero_alpha_support is enforced on all paths (MAD > 0 and MAD == 0) with no regime switch.
    base = [_make_fit(0.001 + 0.0005 * i, stat=0.5, support=0.5) for i in range(10)]
    low_stat = _make_fit(0.20, stat=10.0, support=25.0)
    high_stat = _make_fit(0.20, stat=25.0, support=25.0)
    _, z1, f1 = contam.population_flags(base + [low_stat, high_stat], alpha_floor=af, z_floor=zf)
    assert z1[-2] >= zf and z1[-1] >= zf
    assert not f1[-2]
    assert f1[-1]

    # 2. MAD == 0, centre == 0: the library's own likelihood decides at the alpha floor (4.50): tiny noise (1e-5)
    # stays unflagged, a moderate excess (0.02) with statistic and support flags, and neither alone is enough.
    zeros = [_make_fit(0.0, stat=0.0) for _ in range(10)]
    tiny = _make_fit(1e-5, stat=50.0, support=50.0)
    moderate = _make_fit(0.02, stat=50.0, support=50.0)
    large_no_stat = _make_fit(0.10, stat=10.0, support=50.0)
    large_no_supp = _make_fit(0.10, stat=50.0, support=10.0)
    large_ok = _make_fit(0.10, stat=50.0, support=50.0)
    _, z2, f2 = contam.population_flags(
        zeros + [tiny, moderate, large_no_stat, large_no_supp, large_ok], alpha_floor=af, z_floor=zf
    )
    assert_array_equal(z2, np.zeros(15))
    assert_array_equal(f2, [False] * 11 + [True, False, False, True])

    # 3. MAD == 0, positive centre (0.02): the excess is alpha - centre, against the alpha floor (0.008).
    tied = [_make_fit(0.02, stat=20.0, support=20.0) for _ in range(8)]
    small_excess = _make_fit(0.025, stat=50.0, support=50.0)  # alpha above the floor, alpha - centre = 0.005 below
    big_excess = _make_fit(0.10, stat=50.0, support=50.0)     # alpha - centre = 0.08
    _, z3, f3 = contam.population_flags(tied + [small_excess, big_excess], alpha_floor=af, z_floor=zf)
    assert_array_equal(z3, np.zeros(10))
    assert_array_equal(f3, [False] * 9 + [True])


# --------------------------------------------------------------------------- B-196: decide() donor naming gate


def test_b196_decide_gates_donor_naming_on_alpha_excess_and_statistic():
    """decide() preserves diagnostic residual[i] while refusing to name a donor with weak alpha excess or statistic."""
    af = CONTAMINATION_ALPHA_FLOOR  # 0.008
    zf = CONTAMINATION_Z_FLOOR      # 4.0 -> z_floor**2 = 16.0
    res_cap = CONTAMINATION_DONOR_RESIDUAL  # 0.04

    # Cohort with median = 0.005 (MAD > 0) and four flagged libraries at indices 10..13.
    clean = [_make_fit(0.003 + 0.0005 * i, stat=1.0, support=1.0) for i in range(10)]
    flagged_pop = [_make_fit(0.20, stat=200.0, support=200.0, error=0.002) for _ in range(4)]
    pop = clean + flagged_pop
    centre = float(np.median([f.alpha for f in pop]))

    donors = [None] * 10 + [
        # 10: tiny donor alpha (alpha - centre < alpha_floor), clean residual -> MUST NOT name donor!
        (1, _make_fit(centre + af * 0.5, stat=100.0, error=0.001), 0.001),
        # 11: adequate donor alpha, weak statistic (< z_floor**2), clean residual -> MUST NOT name donor!
        (2, _make_fit(0.18, stat=zf**2 - 1.0, error=0.001), 0.001),
        # 12: adequate donor alpha & stat, bad residual (> donor_residual) -> MUST NOT name donor!
        (3, _make_fit(0.18, stat=150.0, error=0.001), 0.001 + 0.18 * (res_cap + 0.05)),
        # 13: adequate donor alpha, stat, AND clean residual -> MUST name donor 4!
        (4, _make_fit(0.18, stat=150.0, error=0.001), 0.001),
    ]
    out = contam.decide(pop, donors, alpha_floor=af, z_floor=zf, donor_residual=res_cap, baseline=0.001)
    assert_array_equal(out.flagged, [False] * 10 + [True] * 4)
    # Residuals and donor statistics are recorded as diagnostics for all four scanned libraries.
    assert np.all(np.isfinite(out.residual[10:]))
    assert_allclose(out.residual[10], 0.0, rtol=RTOL, atol=ATOL)
    assert_allclose(out.residual[11], 0.0, rtol=RTOL, atol=ATOL)
    assert out.residual[12] > res_cap
    assert_allclose(out.residual[13], 0.0, rtol=RTOL, atol=ATOL)
    # Only index 13 clears all three gates.
    assert_array_equal(out.donor[10:], [-1, -1, -1, 4])
    assert_array_equal(out.donor_alpha[10:13], [0.0, 0.0, 0.0])
    assert_array_equal(out.donor_error[10:13], [0.0, 0.0, 0.0])
    assert out.donor_alpha[13] == 0.18
    assert out.donor_error[13] == 0.001


# --------------------------------------------------------------------------- B-072: consistent input coding across contigs


def _build_two_contig_store(
    tmp_path,
    *,
    counts: np.ndarray,
    named_alleles: np.ndarray,
    pair_states: np.ndarray,
    pair_masses: np.ndarray,
    heterozygote: np.ndarray,
    error: np.ndarray,
    c2_reversed: bool,
    swap_all_alleles: bool = False,
):
    """Create a real CheckpointStore with contigs c1 (reflect=False) and c2 (reflect=c2_reversed)."""
    n_samples, n_sites, _ = counts.shape
    sample_ids = tuple(f"s{i}" for i in range(n_samples))
    positions = (np.arange(n_sites, dtype=np.int64) + 1) * 1000

    use_counts = counts[..., ::-1].copy() if swap_all_alleles else counts.copy()
    use_het = (1.0 - heterozygote) if swap_all_alleles else heterozygote.copy()
    use_named = np.where(named_alleles >= 0, 1 - named_alleles, -1).astype(np.int8) if swap_all_alleles else named_alleles.copy()

    # Build raw GLs in input coding from use_counts + (error, use_het).
    ref_c = use_counts[..., 0].astype(np.float64)
    alt_c = use_counts[..., 1].astype(np.float64)
    e = error[:, None]
    h = use_het[:, None]
    ll0 = alt_c * np.log(e) + ref_c * np.log1p(-e)
    ll1 = alt_c * np.log(h) + ref_c * np.log1p(-h)
    ll2 = ref_c * np.log(e) + alt_c * np.log1p(-e)
    top = np.maximum(ll0, np.maximum(ll1, ll2))
    gl = np.stack((np.exp(ll0 - top), np.exp(ll1 - top), np.exp(ll2 - top)), axis=-1)
    gl /= gl.sum(axis=-1, keepdims=True)
    gl[(ref_c + alt_c) == 0] = 1.0 / 3.0
    observed = (use_counts.sum(axis=-1) > 0)

    # Cohort frequencies in input coding.
    alt_f = np.divide(alt_c, ref_c + alt_c, out=np.full_like(alt_c, 0.5), where=(ref_c + alt_c) > 0)
    p_site = alt_f.mean(axis=0)
    cohort_freq = np.stack(((1.0 - p_site) ** 2, p_site**2), axis=-1)
    loo_freq = np.broadcast_to(cohort_freq[None, :, :], (n_samples, n_sites, 2)).copy()

    # Fit object storing error_logit and balance_logit matching (error, use_het).
    err_logit = np.log(error / (1.0 - error))
    bal = np.clip((use_het - error) / (1.0 - 2.0 * error), 1e-6, 1.0 - 1e-6)
    bal_logit = np.log(bal / (1.0 - bal))
    rm_fit = ReadModelFit(
        name="betabinomial",
        error_logit=err_logit,
        balance_logit=bal_logit,
        log_concentration=None,
        mixing=np.zeros((n_samples, 2), dtype=np.float64),
        success=True,
        details=FixedFitDetails(error=0.002),
    )
    rm_dec = ReadModelDecision(
        applied=True,
        selected="betabinomial",
        fallback_reason=None,
        fold_observations=(n_sites,),
        observations_used=n_sites,
        high_depth_excluded=0,
        candidates={"betabinomial": rm_fit},
        scores={"betabinomial": (0.0, 0.0)},
        tie_events=TieCounts(()),
    )
    sq_dec = SiteQualityDecision(
        enabled=False,
        applied=False,
        reason="off",
        kept=np.ones(n_sites, dtype=bool),
        flagged={},
        removed_only_by={},
        parameters=SiteQualityFit(tie_events=TieCounts(())),
    )
    ev_decisions = EvidenceDecisions(
        contig="c1",
        input_positions=positions,
        dropped={},
        site_quality=sq_dec,
        sample_quality=None,
        read_model=rm_dec,
    )

    store_dir = tmp_path / ("swapped" if swap_all_alleles else "orig")
    store = CheckpointStore(store_dir)
    store.bind_layout()
    manifest = {
        "schema": 1,
        "sample_ids": list(sample_ids),
        "contigs": ["c1", "c2"],
        "analysis": {"excluded_contigs": []},
        "numerical_policy": asdict(NumericalPolicy.current()),
    }
    store.bind_manifest("run", manifest)

    # Painting contract (1 component covering all sites in 1 bin).
    panel = pb.make_panel(use_named, positions=positions)
    states_obj = states.build_states(positions, use_named, np.ones(n_sites, dtype=bool))

    from haplotype_reconstruction.contracts.painting import ComponentPainting, LabelContinuity, Painting, PaintingBins
    from haplotype_reconstruction.science.painting.parameters import PaintingParameters
    from haplotype_reconstruction.science.painting.transitions import PaintingTransitions

    real_bins = PaintingBins(
        starts=np.array([0], dtype=np.int64),
        stops=np.array([n_sites], dtype=np.int64),
        centers=np.array([float(positions.mean())], dtype=np.float64),
        edges=np.array([positions[0], positions[-1] + 1], dtype=np.int64),
        window_index=np.array([0], dtype=np.int64),
    )
    n_st = states_obj.n_states
    transitions = PaintingTransitions(
        n_states=n_st,
        reset=np.zeros(0, dtype=np.float64),
        destination=np.full(n_st, 1.0 / n_st, dtype=np.float64),
        switch_rate=1.0,
        error_share=0.001,
        error_rate=0.001,
        site_correlation=0.0,
    )
    comp = ComponentPainting(
        panel=panel,
        states=states_obj,
        bins=real_bins,
        transitions=transitions,
        local_keys=np.tile(np.arange(n_st, dtype=np.int32), (1, 1)),
        eligible=np.ones(n_samples, dtype=bool),
        labels=np.zeros((n_samples, 2, 1), dtype=np.int32),
        classes=np.zeros((n_samples, 2, 1), dtype=np.int32),
        status=np.zeros((n_samples, 2, 1), dtype=np.uint8),
        direct=np.ones((n_samples, 2, 1), dtype=bool),
        member_ids=np.zeros((n_samples, 2, 1), dtype=np.int32),
        member_sets=tuple((i,) for i in range(states_obj.n_classes)),
        switch_counts=np.zeros((n_samples, 2), dtype=np.int32),
        pair_states=pair_states,
        pair_masses=pair_masses,
        genotype_laws=None,
    )
    ev_identities = {}
    pt_identities = {}
    ev_objects = {}
    for idx, (cname, rev) in enumerate((("c1", False), ("c2", c2_reversed))):
        ev_id = f"{idx + 1}" * 64
        pt_id = f"{idx + 3}" * 64
        ev = ContigEvidence(
            payload_identity=ev_id,
            contig=cname,
            sample_ids=sample_ids,
            positions=positions,
            counts=use_counts,
            likelihoods=gl,
            observed=observed,
            discovery_sites=np.ones(n_sites, dtype=bool),
            founder_excluded=np.zeros(n_samples, dtype=bool),
            site_information=np.ones(n_sites, dtype=np.float64),
            cohort_frequencies=cohort_freq,
            loo_frequencies=loo_freq,
            search_alleles_reversed=rev,
        )
        ev_objects[cname] = ev
        dec = replace(ev_decisions, contig=cname)
        ev_identities[cname] = ev_id
        pt_identities[cname] = pt_id
        evidence_records.write(
            store.contig(cname),
            PreparedEvidence(evidence=ev, decisions=dec, read_sharing=None),
            ev_id,
            payload_identity=ev_id,
        )
        painting = Painting(
            contig=cname,
            sample_ids=sample_ids,
            components=(comp,),
            label_continuity=(
                LabelContinuity(
                    accepted=False,
                    reason="no_links",
                    link_points=0,
                    movable_rows=0,
                    switch_unit_nats=0.0,
                    switches_before=0,
                    switches_after=0,
                    candidate_checks=0,
                    moves=(),
                    row_maps=np.arange(states_obj.n_classes, dtype=np.int64)[None, :],
                    tie_events=TieCounts(()),
                ),
            ),
            parameters=PaintingParameters(),
            robustness_epsilon=0.01,
            emission_divisor=1.0,
            path_divisor=1.0,
            allele_misread=0.0,
        )
        summary = summarise_painting(painting)
        painting_records.write(store.contig(cname), pt_id, painting, summary, evidence_identity=ev_id)
    return store_dir, store, manifest, ev_identities, pt_identities, ev_objects


def test_b072_mixed_search_alleles_reversed_contigs_and_full_swap_invariance(tmp_path, monkeypatch):
    """B-072: contigs with opposite search_alleles_reversed stay in consistent input coding during cells_run,
    run pooling, and corrected_evidence_with_rows; full 0/1 swap is exactly equivariant."""
    rng = np.random.default_rng(7201)
    n_samples, n_sites = 12, 800
    # 5 founder haplotypes: founder 4 is unique to donor 0 so donor 0 is uniquely identifiable, even with 1 - W = 0.1!
    named = rng.integers(0, 2, size=(5, n_sites), dtype=np.int8)
    carrier_pairs = [(4, 4)] + [(i % 4, (i + 1) % 4) if i % 3 else (i % 4, i % 4) for i in range(1, n_samples)]
    # Make sample 10 contaminated by sequenced donor 0 (alpha=0.22), sample 11 by unsequenced population (alpha=0.20).
    pair_states = np.zeros((n_samples, 1, 4, 2), dtype=np.uint8)
    pair_masses = np.zeros((n_samples, 1, 4), dtype=np.float32)
    for i, (a, b) in enumerate(carrier_pairs):
        pair_states[i, 0, 0] = [a, b]
        # Give donor 0 a nonzero unnamed mass (1 - W = 0.1) so donor_frequency also exercises its raw-GL fallback path!
        pair_masses[i, 0, 0] = 0.9 if i == 0 else 1.0

    # Asymmetric heterozygote ALT mean (h = 0.35 != 0.5) exposes any unintended 1 - h flip across contigs!
    het_true = np.full(n_samples, 0.35, dtype=np.float64)
    err_true = np.full(n_samples, 0.002, dtype=np.float64)
    dosage = np.array([named[a] + named[b] for a, b in carrier_pairs], dtype=np.int64)
    own_p = np.where(dosage == 0, err_true[:, None], np.where(dosage == 1, het_true[:, None], 1.0 - err_true[:, None]))

    # Sample 10 contaminated by donor 0 (alpha = 0.22); sample 11 contaminated by cohort average (alpha = 0.20).
    donor0_p = np.where(dosage[0] == 0, err_true[0], np.where(dosage[0] == 1, 0.5, 1.0 - err_true[0]))
    pop_q = (dosage[:10] / 2.0).mean(axis=0)
    mix_p = own_p.copy()
    mix_p[10] = 0.78 * own_p[10] + 0.22 * donor0_p
    mix_p[11] = 0.80 * own_p[11] + 0.20 * pop_q

    depth = rng.integers(8, 16, size=(n_samples, n_sites))
    alt = rng.binomial(depth, mix_p)
    counts = np.stack((depth - alt, alt), axis=-1).astype(np.int32)

    def _run_scenario(swap_all: bool):
        store_dir, store, manifest, ev_ids, pt_ids, ev_objs = _build_two_contig_store(
            tmp_path,
            counts=counts,
            named_alleles=named,
            pair_states=pair_states,
            pair_masses=pair_masses,
            heterozygote=het_true,
            error=err_true,
            c2_reversed=True,
            swap_all_alleles=swap_all,
        )

        # Patch record expectation helpers to return the bound test identities cleanly.
        def fake_ev_expected(_store, _manifest, *, product, contig, **_kw):
            return evidence_records.Reader(ev_ids[contig], product)

        def fake_pt_expected(_store, _manifest, *, product, contig, **_kw):
            return painting_records.Reader(pt_ids[contig], product)

        monkeypatch.setattr(evidence_records, "expected", fake_ev_expected)
        monkeypatch.setattr(evidence_records, "result_reader", fake_ev_expected)
        monkeypatch.setattr(painting_records, "expected", fake_pt_expected)
        monkeypatch.setattr(painting_records, "result_reader", fake_pt_expected)
        contam_records._EXPECTED.clear()

        id_c1 = contam_stage.cells_run(str(store_dir), "c1", resolved=None)
        id_c2 = contam_stage.cells_run(str(store_dir), "c2", resolved=None)
        dec_id = contam_stage.run(str(store_dir), resolved=None)

        cells_c1 = resume(store.contig("c1"), contam_records.CELLS, id_c1).payload
        cells_c2 = resume(store.contig("c2"), contam_records.CELLS, id_c2).payload
        dec = resume(store.run, contam_records.CONTAMINATION, dec_id).payload
        corr_c1, rows_c1 = contam_stage.corrected_evidence_with_rows(
            store, manifest, "c1", ev_objs["c1"], evidence_identity=ev_ids["c1"]
        )
        corr_c2, rows_c2 = contam_stage.corrected_evidence_with_rows(
            store, manifest, "c2", ev_objs["c2"], evidence_identity=ev_ids["c2"]
        )
        return cells_c1, cells_c2, dec, corr_c1, rows_c1, corr_c2, rows_c2

    c1, c2, dec, corr_c1, rows_c1, corr_c2, rows_c2 = _run_scenario(swap_all=False)
    # 1. Identical biological data on c1 (reflect=False) and c2 (reflect=True) MUST give identical cells & heterozygote!
    for field in ("population_alt", "population_ref", "pooled_donor_alt", "pooled_donor_ref", "heterozygote", "fraction_sum"):
        assert_allclose(c2[field], c1[field], rtol=RTOL, atol=ATOL, err_msg=field)
    assert_array_equal(c2["observed_count"], c1["observed_count"])
    # Pooled heterozygote remains 0.35 (never cancelled to 0.50 by opposite reflect flags!).
    assert_allclose(dec["heterozygote"], 0.35, rtol=RTOL, atol=ATOL)
    assert dec["flagged"][10] and dec["flagged"][11] and not dec["flagged"][:10].any()
    assert dec["donor"][10] == 0
    assert dec["donor"][11] == -1
    assert rows_c1 == rows_c2 == (10, 11)
    assert_allclose(corr_c2.likelihoods.materialise(), corr_c1.likelihoods.materialise(), rtol=RTOL, atol=ATOL)

    # 2. Full 0/1 REF/ALT swap of the dataset gives identical decision and reversed [..., ::-1] corrected GLs!
    _, _, dec_sw, corr_sw, rows_sw, _, _ = _run_scenario(swap_all=True)
    assert rows_sw == rows_c1
    assert_array_equal(dec_sw["flagged"], dec["flagged"])
    assert_array_equal(dec_sw["donor"], dec["donor"])
    # Golden-section argmax resolves a smooth 1D likelihood peak to ~sqrt(eps) ~ 1e-7; rtol=1e-6, atol=1e-7 sits well
    # above iterative argmax noise and orders of magnitude below any meaningful contamination share or GL shift.
    assert_allclose(dec_sw["alpha"], dec["alpha"], rtol=1e-6, atol=1e-7)
    assert_allclose(dec_sw["donor_alpha"], dec["donor_alpha"], rtol=1e-6, atol=1e-7)
    assert_allclose(dec_sw["heterozygote"], 1.0 - dec["heterozygote"], rtol=RTOL, atol=ATOL)
    assert_allclose(
        corr_sw.likelihoods.materialise(),
        corr_c1.likelihoods.materialise()[..., ::-1],
        rtol=1e-5,
        atol=1e-6,
    )


# --------------------------------------------------------------------------- B-205: post-relabelling model refit


def test_b205_post_relabelling_refits_model_saves_progress_and_notifies_model_sink(tmp_path):
    """B-205: accepted label-continuity repair refits the path copying model on painted under
    c{i}/relabelled_model, delivers that post-relabelling model to model_sink, and resumes without rebuilding."""
    panel, source, alleles, parameters, _ = _exchange()
    clean_panel = pb.make_panel(alleles, positions=panel.positions, offsets=(0, 30))

    file = CheckpointFile(tmp_path / "c1.ckpt", name="c1", kind="contig")
    progress = _Progress(file, "w5-b205-identity")
    sunk_scrambled = []
    repaired = painting_compute.paint_chromosome(
        (panel,), source, parameters, pb.genetic_map(),
        reverse=False, robustness_epsilon=0.001, site_correlation=0.0,
        batch_samples=8, progress=progress, copy_mass=pb.COPY_MASS,
        model_sink=lambda idx, m: sunk_scrambled.append((idx, m)),
    )
    assert repaired.label_continuity[0].accepted

    # Both pre-relabel and post-relabel models are persisted; post-relabel has strictly lower copying rate!
    pre_saved = progress.load("c0/model")
    post_saved = progress.load("c0/relabelled_model")
    assert pre_saved is not None and post_saved is not None
    assert post_saved["model"]["rate"] < pre_saved["model"]["rate"]

    # model_sink received the post-relabelling model (not the stale pre-relabelling model).
    assert len(sunk_scrambled) == 1
    assert sunk_scrambled[0][0] == 0
    assert_allclose(sunk_scrambled[0][1].rate, post_saved["model"]["rate"], rtol=RTOL, atol=ATOL)
    assert_allclose(
        repaired.components[0].transitions.switch_rate, post_saved["model"]["rate"], rtol=RTOL, atol=ATOL
    )

    # Painting the already-unscrambled panel directly does NOT create c0/relabelled_model and matches the post-relabel rate.
    clean_file = CheckpointFile(tmp_path / "clean.ckpt", name="clean", kind="contig")
    clean_progress = _Progress(clean_file, "w5-b205-clean")
    sunk_clean = []
    direct = painting_compute.paint_chromosome(
        (clean_panel,), source, parameters, pb.genetic_map(),
        reverse=False, robustness_epsilon=0.001, site_correlation=0.0,
        batch_samples=8, progress=clean_progress, copy_mass=pb.COPY_MASS,
        model_sink=lambda idx, m: sunk_clean.append((idx, m)),
    )
    assert not direct.label_continuity[0].accepted
    assert clean_progress.load("c0/relabelled_model") is None
    assert_allclose(sunk_scrambled[0][1].rate, sunk_clean[0][1].rate, rtol=RTOL, atol=ATOL)
    assert_allclose(
        repaired.components[0].transitions.reset, direct.components[0].transitions.reset, rtol=RTOL, atol=ATOL
    )

    # Resume from saved progress loads c0/relabelled_model without calling emission_builder and feeds model_sink.
    resumed_sunk = []
    resumed = painting_compute.paint_chromosome(
        (panel,), source, parameters, pb.genetic_map(),
        reverse=False, robustness_epsilon=0.001, site_correlation=0.0,
        batch_samples=2, progress=_Progress(file, progress.identity), copy_mass=pb.COPY_MASS,
        emission_builder=lambda *a, **k: pytest.fail("resumed painting rebuilt emissions"),
        model_sink=lambda idx, m: resumed_sunk.append((idx, m)),
    )
    assert len(resumed_sunk) == 1
    assert_allclose(resumed_sunk[0][1].rate, post_saved["model"]["rate"], rtol=RTOL, atol=ATOL)
    assert_array_equal(resumed.components[0].labels, repaired.components[0].labels)


# --------------------------------------------------------------------------- B-074: general bipartite masking & ref_scale


@pytest.mark.parametrize(
    "name,K,pairs",
    [
        ("K_1_3_star", 4, [(0, 1)] * 20 + [(0, 2)] * 20 + [(0, 3)] * 20),
        ("K_2_2_cycle", 4, [(0, 2)] * 15 + [(0, 3)] * 15 + [(1, 2)] * 15 + [(1, 3)] * 15),
        ("C_6_even_cycle", 6, [(0, 1)] * 10 + [(1, 2)] * 10 + [(2, 3)] * 10 + [(3, 4)] * 10 + [(4, 5)] * 10 + [(5, 0)] * 10),
    ],
)
def test_b074_all_bipartite_components_size_ge_2_are_masked(name: str, K: int, pairs: list[tuple[int, int]]):
    """B-074: every bipartite component of size >= 2 (K_{1,3}, K_{2,2}, C_6) has iso_bip_pair == True and pins
    rho_loss to 1.0 (active_sites == [])."""
    rng = np.random.default_rng(7401)
    n_sites = 120
    N = len(pairs)
    x0 = np.array([[a] for a, _ in pairs], dtype=np.int64)
    x1 = np.array([[c] for _, c in pairs], dtype=np.int64)
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 50
    bin_edges = np.array([positions[0], positions[-1] + 1], dtype=np.int64)
    excluded = np.zeros(N, dtype=np.bool_)

    ym = np.ones((K, n_sites), dtype=np.float64)
    ym[0, 40:80] = 0.05  # strong deletion inside the bipartite component
    dp = rng.poisson(14.0 * 0.5 * (ym[x0[:, 0]] + ym[x1[:, 0]])).astype(np.int32)
    alt = rng.binomial(dp, 0.5).astype(np.int32)
    counts = np.ascontiguousarray(np.stack([dp - alt, alt], axis=-1), dtype=np.int32)
    mu, sdp, den = refit_yl.contig_depth_profile(counts, excluded)

    site_idx_ro = refit_yl._frozen(np.arange(n_sites, dtype=np.int64), np.int64)
    pos_ro = refit_yl._frozen(positions, np.int64)
    W_C, kish, _ = refit_yl._laplace_site_stats(site_idx_ro, refit_yl._frozen(sdp, np.int64), float(den), pos_ro, 150)
    W_O = refit_yl._laplace_dp_from_counts(
        refit_yl._frozen(counts, np.int32), site_idx_ro, refit_yl._frozen(kish, np.float64), pos_ro, 150
    )
    _, _, _, _, _, _, iso = refit_yl._founder_yield_em(
        refit_yl._frozen(W_O, np.float64),
        refit_yl._frozen(mu, np.float64),
        refit_yl._frozen(W_C, np.float64),
        refit_yl._frozen(x0, np.int64),
        refit_yl._frozen(x1, np.int64),
        refit_yl._frozen(np.zeros(n_sites, dtype=np.int64), np.int64),
        refit_yl._frozen(excluded, np.bool_),
        K,
        refit_yl.YIELD_EM_ITERS,
        refit_yl.YIELD_PRIOR_ALPHA,
    )
    assert np.all(iso), f"{name} must mark every bipartite vertex as unidentifiable"
    est = refit_yl.estimate_component_yields(
        counts, np.arange(n_sites, dtype=np.int64), positions, x0, x1, bin_edges, excluded, K, mu, sdp, den
    )
    assert len(est.active_sites) == 0, f"{name} must produce no active loss sites"


def test_b074_bipartite_component_excluded_from_ref_scale():
    """B-074: gauge-drifting founders in a K_{1,3} bipartite component do not skew ref_scale for an identifiable
    non-bipartite triangle in the same component."""
    # Founders 0..3 form K_{1,3} (bipartite); founders 4, 5, 6 form a triangle (identifiable).
    # Deterministic depths so ref_scale isolation is exact and noise-free.
    K = 7
    pairs = (
        [(0, 1)] * 12 + [(0, 2)] * 12 + [(0, 3)] * 12
        + [(4, 5)] * 12 + [(5, 6)] * 12 + [(6, 4)] * 12
    )
    N = len(pairs)
    x0 = np.array([[a] for a, _ in pairs], dtype=np.int64)
    x1 = np.array([[c] for _, c in pairs], dtype=np.int64)
    positions = np.array([1000], dtype=np.int64)
    bin_edges = np.array([1000, 1001], dtype=np.int64)
    excluded = np.zeros(N, dtype=np.bool_)
    mu = np.ones(N, dtype=np.float64)

    def _run_with_bip_yield(bip_r):
        # Triangle yields: founder 4 deleted (0.1), founders 5 and 6 intact (1.0).
        r_vec = np.array([*bip_r, 0.1, 1.0, 1.0], dtype=np.float64)
        dp = np.rint(20.0 * 0.5 * (r_vec[x0[:, 0]] + r_vec[x1[:, 0]])).astype(np.int32)
        counts = np.zeros((N, 1, 2), dtype=np.int32)
        counts[:, 0, 0] = dp // 2
        counts[:, 0, 1] = dp - counts[:, 0, 0]
        site_dp = np.array([int(dp.sum())], dtype=np.int64)
        return refit_yl.estimate_component_yields(
            counts, np.array([0], dtype=np.int64), positions, x0, x1, bin_edges,
            excluded, K, mu, site_dp, float(N), windows_bp=(0,),
        )

    est_calm = _run_with_bip_yield((1.0, 1.0, 1.0, 1.0))
    # Huge 8x duplication on the bipartite star (would blow up the 75th-percentile ref_scale if not excluded!).
    est_skew = _run_with_bip_yield((8.0, 8.0, 8.0, 8.0))

    assert_array_equal(est_calm.active_sites, [0])
    assert_array_equal(est_skew.active_sites, [0])
    # Bipartite founders 0..3 stay pinned to 1.0 in both runs.
    assert_array_equal(est_calm.rho_loss[:4, 0], np.ones(4))
    assert_array_equal(est_skew.rho_loss[:4, 0], np.ones(4))
    # Identifiable intact triangle founders 5, 6 remain near 1.0 (NOT dragged down to ~0.125 by the 8x bipartite star!),
    # and deleted founder 4 remains cleanly below the loss threshold.
    assert est_skew.rho_loss[4, 0] < refit_yl.YIELD_LOSS_THRESHOLD
    assert np.all(est_skew.rho_loss[5:, 0] > 0.9)
    assert_allclose(est_skew.rho_loss[5:, 0], est_calm.rho_loss[5:, 0], rtol=1e-2, atol=1e-2)


# --------------------------------------------------------------------------- B-271: states.py symmetry dedup


def test_b271_painting_states_uses_shared_symmetry_helpers():
    """B-271: science.painting.states imports shared symmetry helpers without duplicating definitions."""
    # v4.53.0 D08-15: painting.states uses center-anchored grid split instead of _ceil_snap.
    assert states._split_center_anchored is symmetry.split_center_anchored
    assert states._split_symmetric_distances is symmetry.split_symmetric_distances
    assert states._symmetric_site_cap_split is symmetry.symmetric_site_cap_split
