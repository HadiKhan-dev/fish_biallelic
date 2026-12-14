"""Focused tests for Release 4.44.0 D-proc(b), A-misc, and C-rate parameterization, deduplication & provenance.

Verifies:
1. Shared constants UNIFORM_HOMOZYGOTE = 0.25 and UNKNOWN_ALLELE_PRIOR = 0.5 are declared, exported, and wired cleanly.
2. PhaseParameters.prior_bounds == PRIOR_BOUNDS == (0.01, 0.99) satisfies the release-budget invariant and validates.
3. Retired dead RelationshipParameters fields failure_region_rate / failure_region_length are absent.
4. Generated parameter reference catalog captures direct quantitative provenance for every updated parameter (never
   falling back to a module docstring for TRACT_LENGTH_BP, FAILURE_LENGTH, or PRIOR_BOUNDS).
5. Numba kernels using UNKNOWN_ALLELE_PRIOR (emissions.predictive_likelihood, founder_gate._site_emissions via
   mosaic_evidence_components, observation.pilot.decode_units, painting.read_pairs.ordered_pair_terms) compile cleanly
   with zero undeclared overloads and exact numerical agreement.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from haplotype_reconstruction.contracts.payload import from_payload, to_payload
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.science.assembly.count_rule import founder_gate
from haplotype_reconstruction.science.observation.parameters import ObservationParameters
from haplotype_reconstruction.science.observation.pilot import _decode as pilot_decode_kernel
from haplotype_reconstruction.science.observation.pilot import decode_units
from haplotype_reconstruction.science.painting.read_pairs import ORDERED_CODES, ordered_pair_terms
from haplotype_reconstruction.science.pedigree.relationship_parameters import RelationshipParameters
from haplotype_reconstruction.science.phase.parameters import PRIOR_BOUNDS, PhaseParameters
from haplotype_reconstruction.science.shared import emissions, misfit
from haplotype_reconstruction.science.shared import parameters as shared_params
from haplotype_reconstruction.science.shared.parameters import (
    COPYING_RATE,
    FAILURE_LENGTH,
    FAILURE_RATE,
    RELEASE_ERROR,
    RELEASE_LOG_ODDS,
    TRACT_LENGTH_BP,
    TRACT_SHARE,
    UNIFORM_HOMOZYGOTE,
    UNKNOWN_ALLELE_PRIOR,
)

pytestmark = pytest.mark.method_unit("observation:ux01", "phase:fp02", "phase:fp14", "core:ec35")

# Elementary float64 probabilities / log likelihoods; far above ULP drift, far below any meaningful scale.
RTOL = 1e-9
ATOL = 1e-10


def test_shared_uniform_and_unknown_allele_constants():
    # Exact stored constants in science.shared.parameters and re-exported in misfit.
    assert UNIFORM_HOMOZYGOTE == 0.25
    assert UNKNOWN_ALLELE_PRIOR == 0.5
    assert misfit.UNIFORM_HOMOZYGOTE == UNIFORM_HOMOZYGOTE
    assert "UNIFORM_HOMOZYGOTE" in shared_params.__all__
    assert "UNKNOWN_ALLELE_PRIOR" in shared_params.__all__

    # cohort_law(None, ...) fills with UNIFORM_HOMOZYGOTE.
    law = misfit.cohort_law(None, (3, 4))
    np.testing.assert_array_equal(law, np.full((3, 4, 2), UNIFORM_HOMOZYGOTE))


def test_phase_prior_bounds_release_budget_invariant_and_validation():
    params = PhaseParameters()
    # Exact stored constants.
    assert PRIOR_BOUNDS == (0.01, 0.99)
    assert params.prior_bounds == PRIOR_BOUNDS

    lo, hi = params.prior_bounds
    # 0.01 = 10 * RELEASE_ERROR guarantees |logit_prior| <= 4.595 < 6.907 = RELEASE_LOG_ODDS.
    np.testing.assert_allclose(lo, 10.0 * RELEASE_ERROR, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(lo + hi, 1.0, rtol=RTOL, atol=ATOL)
    max_abs_logit = math.log(hi / lo)
    assert max_abs_logit < RELEASE_LOG_ODDS
    assert RELEASE_LOG_ODDS - max_abs_logit > 2.0

    # Round-trip payload serialization preserves prior_bounds.
    restored = from_payload(PhaseParameters, to_payload(params))
    assert restored == params

    for bad in (
        (0.0, 0.99),
        (0.01, 1.0),
        (0.6, 0.4),
        (0.5, 0.5),
        (float("nan"), 0.99),
        (0.01, float("inf")),
        (0.01,),
    ):
        with pytest.raises(SettingsError):
            PhaseParameters(prior_bounds=bad)  # type: ignore[arg-type]


def test_relationship_parameters_dead_failure_fields_removed():
    rel = RelationshipParameters()
    assert not hasattr(rel, "failure_region_rate")
    assert not hasattr(rel, "failure_region_length")
    assert from_payload(RelationshipParameters, to_payload(rel)) == rel


def test_parameter_catalog_has_direct_quantitative_provenance():
    docs_dir = Path(__file__).resolve().parents[3] / "docs"
    if str(docs_dir) not in sys.path:
        sys.path.insert(0, str(docs_dir))
    import generate_references

    catalog = generate_references.parameter_catalog()
    by_key = {(row["module"], row["owner"], row["name"]): row for row in catalog}

    shared_module_doc = "Constants that every stage shares:"
    for name in (
        "COPYING_RATE",
        "TRACT_SHARE",
        "TRACT_LENGTH_BP",
        "FAILURE_RATE",
        "FAILURE_LENGTH",
        "UNIFORM_HOMOZYGOTE",
        "UNKNOWN_ALLELE_PRIOR",
    ):
        row = by_key[("science.shared.parameters", "", name)]
        assert not row["provenance"].startswith(shared_module_doc), f"{name} fell back to module docstring"
        assert "lab444" in row["provenance"], f"{name} missing lab444 quantitative provenance"

    # Stale pedigree relationship-model reference must be absent from FAILURE_RATE provenance.
    assert "relationship model" not in by_key[("science.shared.parameters", "", "FAILURE_RATE")]["provenance"].lower()
    # Section banner must not be concatenated into UNIFORM_HOMOZYGOTE's provenance cell.
    assert not by_key[("science.shared.parameters", "", "UNIFORM_HOMOZYGOTE")]["provenance"].startswith("---")

    # PRIOR_BOUNDS (module constant) and PhaseParameters.prior_bounds both carry direct RELEASE_ERROR provenance.
    phase_doc = "Family-phase model, solver and release constants."
    for owner, name in (("", "PRIOR_BOUNDS"), ("PhaseParameters", "prior_bounds")):
        row = by_key[("science.phase.parameters", owner, name)]
        assert not row["provenance"].startswith(phase_doc), f"{owner}.{name} fell back to module docstring"
        assert "RELEASE_ERROR" in row["provenance"]
        assert "RELEASE_LOG_ODDS" in row["provenance"]

    # Dead fields must not appear in RelationshipParameters catalog rows.
    assert ("science.pedigree.relationship_parameters", "RelationshipParameters", "failure_region_rate") not in by_key
    assert ("science.pedigree.relationship_parameters", "RelationshipParameters", "failure_region_length") not in by_key

    # ObservationParameters carries lab444 A-misc provenance on strict_outlier_rate and grid fields.
    obs = ObservationParameters()
    assert obs.strict_outlier_rate == 1e-6
    assert (obs.grid_low, obs.grid_high, obs.grid_points) == (1e-7, 0.3, 31)
    for name in ("strict_outlier_rate", "grid_low", "grid_high", "grid_points"):
        row = by_key[("science.observation.parameters", "ObservationParameters", name)]
        assert "lab444 A-misc" in row["provenance"]

    # Relatedness parameters carry lab444 A-misc provenance on source_clip, source_state_error, and error_rates.
    for owner, name in (
        ("FamilyParameters", "source_clip"),
        ("FamilyParameters", "source_state_error"),
        ("RateParameters", "error_rates"),
    ):
        row = by_key[("science.relatedness.parameters", owner, name)]
        assert "lab444 A-misc" in row["provenance"], f"{owner}.{name} missing lab444 A-misc provenance"

    # Shared default scalar values remain untouched.
    assert (COPYING_RATE, TRACT_SHARE, TRACT_LENGTH_BP, FAILURE_RATE, FAILURE_LENGTH) == (
        2.0,
        0.001,
        20000.0,
        0.2,
        0.0025,
    )


def test_emissions_predictive_likelihood_numba_and_symmetry():
    rng = np.random.default_rng(44401)
    triples = rng.uniform(0.05, 3.0, size=(12, 3))
    p_unk = UNKNOWN_ALLELE_PRIOR
    p_hom = p_unk * p_unk
    for dtype, tol in ((np.float64, RTOL), (np.float32, 1e-6)):
        for row in triples.astype(dtype):
            p0, p1, p2 = dtype(row[0]), dtype(row[1]), dtype(row[2])
            expected = [
                float(p0),
                float(p1),
                float(p2),
                p_unk * (float(p0) + float(p1)),
                p_unk * (float(p1) + float(p2)),
                p_hom * (float(p0) + float(p2)) + p_unk * float(p1),
                p_unk * (float(p0) + float(p2)),
            ]
            for code, want in enumerate(expected):
                got8 = float(emissions.predictive_likelihood(p0, p1, p2, np.int8(code)))
                got64 = float(emissions.predictive_likelihood(p0, p1, p2, np.int64(code)))
                np.testing.assert_allclose(got8, want, rtol=tol, atol=tol)
                np.testing.assert_allclose(got64, want, rtol=tol, atol=tol)
            # REF/ALT swap symmetry (AGENTS.md §2.6): computed Numba float outputs compare within tol
            # (1e-9 float64, 1e-6 float32) — far above ULP/FMA/SIMD drift, far below any meaningful scale.
            np.testing.assert_allclose(
                float(emissions.predictive_likelihood(p0, p1, p2, np.int64(3))),
                float(emissions.predictive_likelihood(p2, p1, p0, np.int64(4))),
                rtol=tol,
                atol=tol,
            )
            np.testing.assert_allclose(
                float(emissions.predictive_likelihood(p0, p1, p2, np.int64(4))),
                float(emissions.predictive_likelihood(p2, p1, p0, np.int64(3))),
                rtol=tol,
                atol=tol,
            )
            np.testing.assert_allclose(
                float(emissions.predictive_likelihood(p0, p1, p2, np.int64(5))),
                float(emissions.predictive_likelihood(p2, p1, p0, np.int64(5))),
                rtol=tol,
                atol=tol,
            )
            np.testing.assert_allclose(
                float(emissions.predictive_likelihood(p0, p1, p2, np.int64(6))),
                float(emissions.predictive_likelihood(p2, p1, p0, np.int64(6))),
                rtol=tol,
                atol=tol,
            )

    declared = set(emissions.predictive_likelihood.kernel_declaration.overloads)
    assert set(emissions.predictive_likelihood.overloads).issubset(declared)


def test_founder_gate_site_emissions_uses_shared_predictive_likelihood():
    rng = np.random.default_rng(44402)
    n_samples, n_sites, k_rows = 6, 10, 3
    evidence = rng.uniform(0.2, 2.5, size=(n_samples, n_sites, 3)).astype(np.float32)
    columns = np.arange(n_sites, dtype=np.int64)
    kept = np.ones(n_sites, dtype=np.bool_)
    partial = np.ones(n_sites, dtype=np.bool_)
    hazards = np.full(n_sites, 1e-3, dtype=np.float64)
    coded = np.array(
        [
            [0, 0, 1, 1, -1, 0, 1, -1, 0, 1],
            [1, 1, 0, 0, 1, -1, 0, -1, 1, 0],
            [0, 1, 0, 1, -1, -1, 1, 0, -1, 1],
        ],
        dtype=np.int16,
    )
    tested = np.array([2], dtype=np.int64)
    g_fwd, sw_fwd = founder_gate.mosaic_evidence_components(
        evidence, columns, kept, partial, hazards, coded, tested, coded, True, 1e-12, 1
    )
    # REF/ALT swap must preserve G_free and sw1 (checks code 3 <-> 4, code 5 and 6 symmetry in _site_emissions).
    ev_swap = np.ascontiguousarray(evidence[..., ::-1])
    coded_swap = np.where(coded >= 0, 1 - coded, coded).astype(np.int16)
    g_swap, sw_swap = founder_gate.mosaic_evidence_components(
        ev_swap, columns, kept, partial, hazards, coded_swap, tested, coded_swap, True, 1e-12, 1
    )
    assert np.all(np.isfinite(g_fwd)) and np.all(np.isfinite(sw_fwd))
    np.testing.assert_allclose(g_swap, g_fwd, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(sw_swap, sw_fwd, rtol=RTOL, atol=ATOL)
    declared = set(emissions.predictive_likelihood.kernel_declaration.overloads)
    assert set(emissions.predictive_likelihood.overloads).issubset(declared)
    fg_kernel = founder_gate._mosaic_evidence_components_kernel
    assert set(fg_kernel.overloads).issubset(set(fg_kernel.kernel_declaration.overloads))


def test_pilot_decode_units_handles_uncalled_founder_allele_with_unknown_prior():
    # 1 founder row with uncalled allele (-1) at site 0 and called REF (0) at site 1.
    likelihoods = np.array([[[0.7, 0.2, 0.1], [0.8, 0.15, 0.05]]], dtype=np.float64)
    cohort = np.array([[[0.3, 0.2], [0.4, 0.1]]], dtype=np.float64)
    q0, q2 = cohort[..., 0], cohort[..., 1]
    q1 = 1.0 - q0 - q2
    background = q0 * likelihoods[..., 0] + q1 * likelihoods[..., 1] + q2 * likelihoods[..., 2]
    observed = np.ones((1, 2), dtype=np.bool_)
    latent = np.array([[-1, 0]], dtype=np.int8)
    grid = np.array([1e-6, 1e-3, 1e-1], dtype=np.float64)
    decode_rate = 1e-6

    # (a) Known pair (0, 0) wins with uncalled site 0 (code 6 -> 0.5*(l0+l2)) and called REF site 1 (code 0 -> l0).
    unit_ll, unit_cells = decode_units(
        likelihoods,
        background,
        observed,
        latent,
        snps_per_bin=2,
        cohort=cohort,
        switch_penalty=5.0,
        unknown_entry=0.0,
        decode_rate=decode_rate,
        grid=grid,
    )
    assert unit_ll.shape == (1, 3) and unit_cells.shape == (1,)
    assert np.all(np.isfinite(unit_ll))
    assert int(unit_cells[0]) == 2
    p_site0 = UNKNOWN_ALLELE_PRIOR * (likelihoods[0, 0, 0] + likelihoods[0, 0, 2])
    p_site1 = likelihoods[0, 1, 0]
    expected_ll = np.log((1.0 - grid) * p_site0 + grid * background[0, 0]) + np.log(
        (1.0 - grid) * p_site1 + grid * background[0, 1]
    )
    np.testing.assert_allclose(unit_ll[0], expected_ll, rtol=RTOL, atol=ATOL)

    # (b) Verify exact u_cnt == 1 score using UNKNOWN_ALLELE_PRIOR * (with_ref + with_alt) on an uncalled site:
    # compute the exact unknown_entry indifference threshold between state (0, unk) and (0, 0) on a single uncalled site.
    l_one = np.array([[[0.15, 0.75, 0.10]]], dtype=np.float64)
    c_one = np.array([[[0.30, 0.20]]], dtype=np.float64)
    b_one = np.array([[0.30 * 0.15 + 0.50 * 0.75 + 0.20 * 0.10]], dtype=np.float64)
    lat_one = np.array([[-1]], dtype=np.int8)
    obs_one = np.ones((1, 1), dtype=np.bool_)
    f_alt = 0.20 + 0.5 * 0.50
    f_ref = 0.30 + 0.5 * 0.50
    with_ref = f_ref * l_one[0, 0, 0] + f_alt * l_one[0, 0, 1]
    with_alt = f_ref * l_one[0, 0, 1] + f_alt * l_one[0, 0, 2]
    p_u1 = UNKNOWN_ALLELE_PRIOR * (with_ref + with_alt)
    p_k0 = UNKNOWN_ALLELE_PRIOR * (l_one[0, 0, 0] + l_one[0, 0, 2])
    ll_u1 = math.log((1.0 - decode_rate) * p_u1 + decode_rate * b_one[0, 0])
    ll_k0 = math.log((1.0 - decode_rate) * p_k0 + decode_rate * b_one[0, 0])
    threshold = ll_u1 - ll_k0
    assert threshold > 0.5

    _, cells_u1 = decode_units(
        l_one, b_one, obs_one, lat_one, snps_per_bin=1, cohort=c_one,
        switch_penalty=5.0, unknown_entry=threshold - 1e-4, decode_rate=decode_rate, grid=grid,
    )
    _, cells_k0 = decode_units(
        l_one, b_one, obs_one, lat_one, snps_per_bin=1, cohort=c_one,
        switch_penalty=5.0, unknown_entry=threshold + 1e-4, decode_rate=decode_rate, grid=grid,
    )
    assert int(cells_u1[0]) == 0
    assert int(cells_k0[0]) == 1
    assert set(pilot_decode_kernel.overloads).issubset(set(pilot_decode_kernel.kernel_declaration.overloads))


def test_read_pairs_ordered_pair_terms_matches_unknown_allele_prior():
    rng = np.random.default_rng(44403)
    n, sites, classes = 2, 4, 2
    active = np.ones((n, sites), dtype=np.bool_)
    bypass = np.array([True, False], dtype=np.bool_)
    operators = np.broadcast_to(np.eye(classes, dtype=np.float64), (sites, n, classes, classes)).copy()
    laws = np.full((sites, n, classes), 1.0 / classes, dtype=np.float64)
    likelihoods = rng.uniform(0.3, 1.5, size=(n, sites, 4, classes)).astype(np.float64)
    gl = rng.uniform(0.05, 1.0, size=(n, sites, 3)).astype(np.float64)
    loo = np.full((n, sites, 2), 0.25, dtype=np.float32)
    eps = 0.01

    terms = np.zeros((n, sites, ORDERED_CODES, classes), dtype=np.float64)
    edges = np.zeros((n, sites, classes, classes), dtype=np.float64)
    initial = np.zeros((n, classes), dtype=np.float64)
    site_laws = np.zeros((n, sites, classes), dtype=np.float64)
    ordered_pair_terms(
        active, bypass, operators, laws, likelihoods, gl, loo, eps, 0.0, terms, edges, initial, site_laws
    )

    # Verify bypassed sample (sample 0, class 0) for uncalled codes: 2=(0,unk), 5=(1,unk), 8=(unk,unk diff), 9=(unk same).
    p = UNKNOWN_ALLELE_PRIOR
    for s in range(sites):
        g0, g1, g2 = gl[0, s]
        bg = 0.25 * g0 + 0.5 * g1 + 0.25 * g2
        expected_pairs = {
            2: (1.0 - p) * g0 + p * g1,
            5: (1.0 - p) * g1 + p * g2,
            6: (1.0 - p) * g0 + p * g1,
            7: (1.0 - p) * g1 + p * g2,
            8: (1.0 - p) * (1.0 - p) * g0 + 2.0 * p * (1.0 - p) * g1 + p * p * g2,
            9: (1.0 - p) * g0 + p * g2,
        }
        for code, pair_prob in expected_pairs.items():
            want = math.log(((1.0 - eps) * pair_prob + eps * bg) / bg)
            np.testing.assert_allclose(terms[0, s, code, 0], want, rtol=RTOL, atol=ATOL)

    assert np.all(np.isfinite(terms[1]))
    assert set(ordered_pair_terms.overloads).issubset(set(ordered_pair_terms.kernel_declaration.overloads))
