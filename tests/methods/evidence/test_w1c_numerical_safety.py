"""Wave 1C numerical-safety regression tests across shared, evidence, observation, relatedness and discovery.

Covers: B-006, B-022, B-134, B-023, B-273, B-012, B-013, B-272, B-131, B-132, B-133,
B-017, B-019, B-021, B-274, B-141, B-145, B-146, B-276, B-278.
"""

from __future__ import annotations

from types import SimpleNamespace

import numba
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import GeneticMapSet
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.core.ties import TieCounter, TieSettings
from haplotype_reconstruction.science.discovery import moves as discovery_moves
from haplotype_reconstruction.science.discovery import search as discovery_search
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters, SearchParameters
from haplotype_reconstruction.science.discovery.run import BlockEvidence
from haplotype_reconstruction.science.evidence.quality import site_quality
from haplotype_reconstruction.science.evidence.quality.parameters import SampleQualityParameters, SiteQualityParameters
from haplotype_reconstruction.science.evidence.read_model import calibrate as read_calibrate
from haplotype_reconstruction.science.evidence.read_model import fit as read_fit
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters
from haplotype_reconstruction.science.observation.estimate import rate_grid as obs_rate_grid
from haplotype_reconstruction.science.observation.estimate import two_level_rate
from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
from haplotype_reconstruction.science.relatedness import class_kernels
from haplotype_reconstruction.science.relatedness import rate as rate_module
from haplotype_reconstruction.science.relatedness.parameters import RateParameters
from haplotype_reconstruction.science.relatedness.run import ContigTerms, concatenate_terms
from haplotype_reconstruction.science.relatedness.terms import family_terms, scaled_likelihoods
from haplotype_reconstruction.science.shared import calibration as shared_calibration
from haplotype_reconstruction.science.shared import copying_model, reads
from haplotype_reconstruction.stages.discovery import tasks as discovery_tasks
from haplotype_reconstruction.stages.framework import ALL_CORES, RecordKey, TaskKey
from haplotype_reconstruction.stages.observation import records as observation_records
from haplotype_reconstruction.stages.observation import tasks as observation_tasks
from haplotype_reconstruction.stages.relatedness import tasks as relatedness_tasks
from haplotype_reconstruction.store.namespace import StoreLocation
from haplotype_reconstruction.store.protocol import bind_payload_identity
from haplotype_reconstruction.store.store import CheckpointStore


# ---------------------------------------------------------------------------------------------
# B-006: short-gap depth jump (0 -> 55 at 0 bp / 1 bp) never zero-collapses read-state chain
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("gap_bp,carry_bp,loss", [(0, 30_000.0, 0.05), (1, 100_000.0, 0.05), (0, 30_000.0, 0.0)])
def test_b006_short_gap_depth_jump_preserves_nondegenerate_chain(gap_bp, carry_bp, loss):
    """Extreme short-gap depth jump (0 -> 55 at 0 or 1 bp) must not zero-collapse posteriors, operators or site_laws."""
    n_sites = 20
    depth = np.full((2, n_sites), 4, dtype=np.int64)
    depth[0, 9] = 0
    depth[0, 10] = 55  # 0 -> 55 extreme jump
    depth[1, 9] = 0
    depth[1, 10] = 47  # 0 -> 47 extreme jump
    gaps = np.full(n_sites, 500, dtype=np.int64)
    gaps[0] = 0
    gaps[10] = gap_bp
    covering = np.array([0.5, 2.0])
    law = reads.ReadSurvival(
        np.array([100.0, 50_000.0]),
        np.array([0.0, 1.0 / 50_000.0]),
        loss,
        "fitted",
        carry_bp=carry_bp,
    )
    params = ReadStateParameters(offsets=3)
    nmax = reads.table_depth(depth, 1, params)
    tables = reads.build_tables(gaps, law, covering, nmax, 1, params)

    post_ref, pair_ref, cd_ref = reads.offset_posteriors(depth, covering, loss, tables)
    post_fast, pair_fast, cd_fast = reads.offset_posteriors_fast(depth, covering, loss, tables)
    ops_ref = reads.class_operators(pair_ref, cd_ref, tables)
    ops_fast = reads.class_operators_fast(pair_fast, cd_fast, tables)
    post_op, ops_fused, cd_op = reads.offset_operators_fast(depth, covering, loss, tables)

    # All tolerances >= 1e-9 / 1e-10 per AGENTS.md §2.6 (float reduction order across reference vs Numba).
    assert_allclose(post_fast, post_ref, rtol=1e-9, atol=1e-10)
    assert_allclose(pair_fast, pair_ref, rtol=1e-9, atol=1e-10)
    assert_allclose(ops_fast, ops_ref, rtol=1e-9, atol=1e-10)
    assert_allclose(post_op, post_ref, rtol=1e-9, atol=1e-10)
    assert_allclose(ops_fused, ops_ref, rtol=1e-9, atol=1e-10)
    assert_array_equal(cd_fast, cd_ref)
    assert_array_equal(cd_op, cd_ref)

    # Zero-collapse checks: every site posterior, edge pairwise law, operator row and site law sums to 1.
    assert np.all(np.isfinite(post_fast))
    assert np.all(np.isfinite(ops_fast))
    assert_allclose(post_fast.sum(axis=2), 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(pair_fast[1:].sum(axis=(2, 3)), 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(ops_fast[1:].sum(axis=3), 1.0, rtol=1e-9, atol=1e-10)
    sl = reads.site_laws(post_fast, cd_fast, tables)
    assert_allclose(sl.sum(axis=2), 1.0, rtol=1e-9, atol=1e-10)
    # Class-law conservation: site_law[l - 1] @ T_l == site_law[l] across the entire contig, jump included.
    assert_allclose(np.einsum("lsx,lsxy->lsy", sl[:-1], ops_fast[1:]), sl[1:], rtol=1e-9, atol=1e-10)

    # Adaptive pilot path also remains non-degenerate when loss > 0.
    if loss > 0.0:
        pilot_width = reads.offset_pilot_width(covering, loss, params)
        pilot_params = ReadStateParameters(offsets=pilot_width)
        pilot_tables = reads.build_tables(gaps, law, covering, reads.table_depth(depth, 1, pilot_params), 1, pilot_params)
        p_adapt, ops_adapt, cd_adapt = reads.adaptive_offset_operators(depth, covering, loss, pilot_tables, params)
        assert_allclose(p_adapt.sum(axis=2), 1.0, rtol=1e-9, atol=1e-10)
        assert_allclose(ops_adapt[1:].sum(axis=3), 1.0, rtol=1e-9, atol=1e-10)
        sl_adapt = reads.site_laws(p_adapt, cd_adapt, pilot_tables)
        assert_allclose(sl_adapt.sum(axis=2), 1.0, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------------------------
# B-022 & B-134: deep-site log-shift (n >= 2500) & library_groups zero-SE contrast mask
# ---------------------------------------------------------------------------------------------


def test_b022_deep_site_high_depth_spike_no_underflow():
    """High-depth spikes (n >= 2500) must shift by max log-likelihood so balanced class does not underflow."""
    # At n=4000, a=800, e=0.01: raw Bin(800; 4000, 0.5) ~ exp(-771) == 0.0 while tail is exp(-1715) == 0.0.
    # At n=2500, a=1250, e=0.01: balanced dominates overwhelmingly.
    # At n=2500, a=100, e=0.01: tail class dominates over balanced (exp(-120) vs exp(-1300)).
    ref = np.array([[3200, 1250, 2400]], dtype=np.int64)
    alt = np.array([[800, 1250, 100]], dtype=np.int64)
    depth = ref + alt
    errors = np.array([0.01])
    covering = np.array([10.0])
    gaps = np.array([0, 500, 500], dtype=np.int64)
    law = reads.ReadSurvival(np.array([100.0]), np.array([0.01]), 0.0, "fitted", carry_bp=1000.0)
    params = ReadStateParameters(offsets=3)
    nmax = reads.table_depth(depth, 1, params)
    tables = reads.build_tables(gaps, law, covering, nmax, 1, params)
    post, _, _ = reads.offset_posteriors_fast(depth, covering, 0.0, tables)

    lik_ref = reads.class_likelihoods(ref, alt, errors, post, tables)
    lik_fast = reads.class_likelihoods_fast(ref, alt, errors, post, tables)
    lik_site = reads.class_likelihoods_sitewise(ref, alt, errors, post, tables)

    assert_allclose(lik_fast, lik_ref, rtol=1e-9, atol=1e-10)
    assert_allclose(lik_site, lik_ref, rtol=1e-9, atol=1e-10)
    assert np.all(np.isfinite(lik_fast))
    assert np.all((0.0 <= lik_fast) & (lik_fast <= 1.0 + 1e-10))

    # Site 0 (n=4000, a=800): het balanced class must be 1.0 (not 0.0 from raw exp(-771) underflow).
    assert_allclose(lik_fast[0, 0, 1, 0], 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(lik_fast[0, 0, 2, 0], 1.0, rtol=1e-9, atol=1e-10)
    # Site 1 (n=2500, a=1250): balanced class is 1.0; homozygous configs are neutral (all 1.0 across classes).
    assert_allclose(lik_fast[0, 1, 1, 0], 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(lik_fast[0, 1, 0, :], 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(lik_fast[0, 1, 3, :], 1.0, rtol=1e-9, atol=1e-10)
    # Site 2 (n=2500, a=100): tail class 1+minor (j=1 ALT read from hom2) dominates for (0, 1);
    # class minor+2+minor dominates for (1, 0).
    assert_allclose(lik_fast[0, 2, 1, 1 + tables.minor], 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(lik_fast[0, 2, 2, tables.minor + 2 + tables.minor], 1.0, rtol=1e-9, atol=1e-10)


def test_b134_library_groups_ignores_zero_se_bins():
    """Zero-SE lag bins must be masked out of the contrast z instead of exploding to ~1e150."""
    rng = np.random.default_rng(134)
    n_samples, n_sites = 12, 80
    positions = np.arange(n_sites, dtype=np.int64) * 100
    # Construct two distinct depth-correlation profiles so two-means splits cleanly into 6 vs 6.
    depths = np.empty((n_samples, n_sites), dtype=np.int64)
    depths[:6] = rng.poisson(5, size=(6, n_sites))
    base = rng.poisson(5, size=(6, n_sites // 4))
    depths[6:] = np.repeat(base, 4, axis=1)

    edges = np.array([1, 200, 1000, 5000], dtype=np.int64)
    call_idx = [0]

    def fake_estimator(sub_depth, pos, contig):
        call_idx[0] += 1
        # Bin 0 has zero SE with different excess -> previously exploded z to ~1e150.
        if call_idx[0] % 2 == 1:
            return SimpleNamespace(
                edges=edges,
                excess=np.array([0.8, 0.20, 0.05]),
                standard_error=np.array([0.0, 0.10, 0.10]),
                pairs=np.array([50, 50, 50]),
            )
        return SimpleNamespace(
            edges=edges,
            excess=np.array([0.1, 0.21, 0.06]),
            standard_error=np.array([0.0, 0.10, 0.10]),
            pairs=np.array([50, 50, 50]),
        )

    params = ReadStateParameters(
        library_minimum_samples=4,
        library_lags_bp=(100, 300, 600),
        library_seed_lag_bp=100,
        library_levels=1,
        minimum_sharing_bins=2,
    )
    library, _, log, _ = reads.library_groups(depths, positions, "chr1", params, fake_estimator, z=3.0)
    assert len(log) == 1
    assert log[0]["z"] < 1.0  # contrast on bins 1 & 2 is tiny (~0.07), NOT ~1e150 from zero-SE bin 0
    assert not log[0]["accepted"]
    assert_array_equal(library, np.zeros(n_samples, dtype=np.int64))


# ---------------------------------------------------------------------------------------------
# B-023: copying_model.release_statistics guards zero posterior normaliser cleanly
# ---------------------------------------------------------------------------------------------


def test_b023_release_statistics_raises_path_model_invariant_on_zero_denominator():
    """Zero posterior normaliser in _release_samples must raise PathModelInvariantError, never ZeroDivisionError."""
    # 3 sites, 2 founders [0,0,0] and [1,1,1]; rate=1e-100 gives finite forward ll (~-462)
    # while backward site 1 has mass = prior * backward * emission = 1e-200 * 1e-150 = 0.0.
    panel = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int64)
    gl = np.array(
        [[[1.0, 0.0, 0.0], [1e-150, 0.0, 1e-150], [0.0, 0.0, 1.0]]],
        dtype=np.float64,
    )
    observed = np.ones((1, 3), dtype=np.bool_)
    # Choose interval so redraw rate = 1 - exp(-1 * interval) == 1e-100.
    intervals = np.array([1e-100, 1e-100], dtype=np.float64)
    prepared = copying_model.PreparedBlock(gl, observed, intervals, redraw_rate=1.0, unknown_mass=0.0)
    frequencies = np.array([0.5, 0.5], dtype=np.float64)

    with pytest.raises(copying_model.PathModelInvariantError) as exc:
        copying_model.release_statistics(panel, frequencies, prepared, favourable_margin=0.1, unknown_count_band=0.1)
    assert exc.value.kind == "zero_posterior_normaliser"
    assert exc.value.offending == {"samples": [0]}


# ---------------------------------------------------------------------------------------------
# B-273: calibration._failure_rate guards +inf / -inf / NaN cleanly
# ---------------------------------------------------------------------------------------------


def test_b273_failure_rate_handles_nonfinite_llr():
    """_failure_rate must not return NaN on +inf, -inf or NaN site_llr entries."""
    mixed = np.array([np.inf, -10.0, -5.0, -8.0, 2.0, -np.inf, np.nan])
    rate = shared_calibration._failure_rate(mixed)
    assert np.isfinite(rate)
    assert shared_calibration._FAILURE_BOUNDS[0] <= rate <= shared_calibration._FAILURE_BOUNDS[1]

    all_posinf = shared_calibration._failure_rate(np.array([np.inf, np.inf]))
    assert all_posinf == shared_calibration._FAILURE_BOUNDS[1]  # exact clipped upper bound

    all_nan = shared_calibration._failure_rate(np.array([np.nan, np.nan]))
    assert all_nan == 0.0  # empty after filtering NaN: exact by construction

    # Finite inputs agree with the standard EM fixed point.
    finite_llr = np.array([-6.0, -5.0, -4.0, 8.0, -7.0, 9.0, -3.0, -8.0, -5.5, -4.5])
    s = shared_calibration._failure_rate(finite_llr)
    assert 0.1 < s < 0.3


# ---------------------------------------------------------------------------------------------
# B-012: read_model.fit._polish_joint holds degenerate samples instead of aborting all N
# ---------------------------------------------------------------------------------------------


def test_b012_polish_joint_holds_zero_read_sample_and_polishes_others():
    """A sample with zero training reads must be held by curvature floor while healthy samples still polish."""
    rng = np.random.default_rng(12)
    # 4 samples: sample 0 has 0 training reads; samples 1..3 have rich binomial+beta-binomial data.
    depth = np.array([10, 10, 10, 20, 20, 20], dtype=np.int64)
    alt = np.array([0, 5, 10, 0, 10, 20], dtype=np.int64)
    hist = np.zeros((4, len(depth)), dtype=np.float64)
    for s in range(1, 4):
        hist[s] = rng.integers(80, 160, size=len(depth)).astype(np.float64)
    # Include a slight heterozygote count spread so kappa is identified.
    depth = np.concatenate([depth, np.array([20, 20, 20, 20], dtype=np.int64)])
    alt = np.concatenate([alt, np.array([1, 8, 12, 19], dtype=np.int64)])
    extra = np.zeros((4, 4), dtype=np.float64)
    extra[1:, :] = np.array([[15.0, 30.0, 30.0, 15.0]])
    hist = np.concatenate([hist, extra], axis=1)

    config = ReadModelParameters()
    shared = read_fit.fit_shared(hist, depth, alt, config)
    pooled = read_fit.fit_pooled_samples(hist, depth, alt, shared)
    joint = read_fit.fit_joint(hist, depth, alt, pooled, config)

    assert joint.details.polish_converged
    assert joint.details.polish_steps >= 1
    assert np.all(np.isfinite(joint.error_logit))
    assert np.all(np.isfinite(joint.balance_logit))
    assert np.all(np.isfinite(joint.mixing))
    assert np.isfinite(joint.log_concentration)


# ---------------------------------------------------------------------------------------------
# B-013: site_quality search_alleles_reversed=True stays C-contiguous on declared overloads
# ---------------------------------------------------------------------------------------------


def test_b013_filter_sites_reversed_keeps_c_contiguous_declared_overloads():
    """search_alleles_reversed=True must dispatch only declared C-contiguous overloads of _genotype_counts_into."""
    rng = np.random.default_rng(13)
    n_samples, n_sites = 12, 600
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 500
    gt = rng.choice([0, 1, 2], size=(n_samples, n_sites), p=[0.4, 0.3, 0.3])
    dep = rng.poisson(10, size=(n_samples, n_sites)).astype(np.int32)
    p = np.where(gt == 0, 0.005, np.where(gt == 2, 0.995, 0.47))
    alt = rng.binomial(dep, p).astype(np.int32)
    ref = (dep - alt).astype(np.int32)
    counts = np.ascontiguousarray(np.stack([ref, alt], axis=-1), dtype=np.int32)
    swapped = np.ascontiguousarray(counts[..., ::-1], dtype=np.int32)

    sq_cfg = SiteQualityParameters(minimum_calibration_sites=100)
    qc_off = SampleQualityParameters(enabled=False)

    direct, _, _ = site_quality.filter_sites(positions, counts, sq_cfg, qc_off, team=1, search_alleles_reversed=False)
    rev, _, _ = site_quality.filter_sites(positions, swapped, sq_cfg, qc_off, team=1, search_alleles_reversed=True)
    # Also exercise readonly C-contiguous counts with search_alleles_reversed=True.
    swapped_ro = swapped.copy()
    swapped_ro.flags.writeable = False
    rev_ro, _, _ = site_quality.filter_sites(positions, swapped_ro, sq_cfg, qc_off, team=1, search_alleles_reversed=True)

    assert_array_equal(direct.kept, rev.kept)
    assert_array_equal(direct.rule_bits, rev.rule_bits)
    assert_array_equal(rev.kept, rev_ro.kept)
    assert_allclose(rev.parameters.balance.h0, 1.0 - direct.parameters.balance.h0, rtol=1e-9, atol=1e-10)

    # Every compiled signature of _genotype_counts_into must be in its declared C-contiguous overloads.
    kernel = site_quality._genotype_counts_into
    declared = set(kernel.kernel_declaration.overloads)
    compiled = {tuple(sig) for sig in kernel.signatures}
    assert compiled and compiled <= declared, compiled - declared
    for sig in compiled:
        assert sig[0].layout == "C"


# ---------------------------------------------------------------------------------------------
# B-272: calibrate._step z guard on error == 0 & gain < 0
# ---------------------------------------------------------------------------------------------


def test_b272_calibrate_step_zero_error_negative_gain_returns_neg_inf():
    """Unanimous negative stretch gains (error == 0, gain < 0) must yield z == -inf, not 0.0."""
    cfg = ReadModelParameters()
    gain, err, z, accepted = read_calibrate._step(np.array([-2.0, -2.0, -2.0]), cfg)
    assert gain == -6.0 and err == 0.0 and z == float("-inf") and not accepted

    gain, err, z, accepted = read_calibrate._step(np.array([2.0, 2.0, 2.0]), cfg)
    assert gain == 6.0 and err == 0.0 and z == float("inf") and accepted

    gain, err, z, accepted = read_calibrate._step(np.array([0.0, 0.0, 0.0]), cfg)
    assert gain == 0.0 and err == 0.0 and z == 0.0 and not accepted

    # Single stretch: SE is NaN -> z must be NaN (not +inf or 0.0).
    gain, err, z, accepted = read_calibrate._step(np.array([-3.0]), cfg)
    assert np.isnan(err) and np.isnan(z) and not accepted


# ---------------------------------------------------------------------------------------------
# B-131, B-132, B-133: Observation cache key, missing-evidence fail-fast, two_level_rate floor
# ---------------------------------------------------------------------------------------------


def test_b131_observation_identities_cache_distinguishes_location_and_payload(tmp_path):
    """Observation _CACHE must key on store.location, bound_payload_identity, and pin_generation()."""
    from haplotype_reconstruction.contracts.payload import to_payload
    from haplotype_reconstruction.core.digest import json_digest
    from haplotype_reconstruction.science.evidence.parameters import EvidenceParameters
    from haplotype_reconstruction.store.container import forget_index
    from haplotype_reconstruction.store.identity import package_sources, pin_stage_sources
    from haplotype_reconstruction.store.protocol import NumericalPolicy

    maps = GeneticMapSet(default_rate_cm_per_mb=2.0)
    manifest = {
        "contigs": ["c1"],
        "excluded_contigs": [],
        "sample_ids": ["s0", "s1"],
        "parameters": {
            "evidence": to_payload(EvidenceParameters()),
            "discovery": to_payload(DiscoveryParameters()),
        },
        "numerical_policy": to_payload(NumericalPolicy.current()),
        "ties": {"reverse": False, "keep": []},
        "map_identities": {"c1": json_digest(maps.identity("c1"))},
    }
    root = str(tmp_path / "run")
    store_a = CheckpointStore(root)
    bind_payload_identity(store_a.contig("c1"), "payload-A")
    ids_a = observation_records.identities(store_a, manifest)

    # Re-create store at the exact same root with a different payload binding -> must NOT return stale cache.
    root_b = tmp_path / "run"
    for child in (root_b / "contigs").iterdir():
        child.unlink()
        forget_index(child)
    store_b = CheckpointStore(root)
    bind_payload_identity(store_b.contig("c1"), "payload-B")
    ids_b = observation_records.identities(store_b, manifest)
    assert ids_a[("observation", None)] != ids_b[("observation", None)]

    # Different StoreLocation namespaces at the same root must also remain distinct in the cache.
    loc1 = StoreLocation(root=root, namespace="ns1", keys=("input/payload",), manifest_fields={"tag": 1})
    loc2 = StoreLocation(root=root, namespace="ns2", keys=("input/payload",), manifest_fields={"tag": 2})
    ns_store1 = CheckpointStore(loc1)
    ns_store2 = CheckpointStore(loc2)
    bind_payload_identity(ns_store1.contig("c1"), "payload-NS1")
    bind_payload_identity(ns_store2.contig("c1"), "payload-NS2")
    assert (
        observation_records.identities(ns_store1, manifest)[("observation", None)]
        != observation_records.identities(ns_store2, manifest)[("observation", None)]
    )

    # Pinning stage sources mid-process must invalidate cached observation identities via pin_generation().
    before_pin = observation_records.identities(store_b, manifest)
    snap = dict(package_sources())
    snap["stages/observation/tasks.py"] = snap["stages/observation/tasks.py"] + b"\n# pinned\n"
    try:
        pin_stage_sources({"observation": snap})
        during_pin = observation_records.identities(store_b, manifest)
    finally:
        pin_stage_sources({})
    assert before_pin[("observation", None)] != during_pin[("observation", None)]


def test_b132_contig_block_spans_fails_fast_when_evidence_missing(tmp_path):
    """_contig_block_spans must raise InvariantError when expected contig evidence is absent."""
    from haplotype_reconstruction.contracts.payload import to_payload
    from haplotype_reconstruction.core.digest import json_digest
    from haplotype_reconstruction.science.evidence.parameters import EvidenceParameters
    from haplotype_reconstruction.store.protocol import NumericalPolicy

    maps = GeneticMapSet(default_rate_cm_per_mb=2.0)
    manifest = {
        "contigs": ["c1"],
        "excluded_contigs": [],
        "sample_ids": ["s0", "s1"],
        "parameters": {
            "evidence": to_payload(EvidenceParameters()),
            "discovery": to_payload(DiscoveryParameters()),
        },
        "numerical_policy": to_payload(NumericalPolicy.current()),
        "ties": {"reverse": False, "keep": []},
        "map_identities": {"c1": json_digest(maps.identity("c1"))},
    }
    store = CheckpointStore(str(tmp_path / "run"))
    bind_payload_identity(store.contig("c1"), "payload-missing-ev")
    with pytest.raises(InvariantError, match="expected evidence record is missing"):
        observation_tasks._contig_block_spans(store, manifest, "c1", DiscoveryParameters(), maps.for_contig("c1"))


def test_b133_two_level_rate_zero_cells_fallback_and_floor_clamping():
    """two_level_rate returns fallback when cells <= 0 (even with nonempty units) and clamps floor to grid[-1]."""
    grid = obs_rate_grid(1e-6, 0.1, 15)
    # Non-empty units array but cells == 0 -> must return fallback cleanly.
    est_zero = two_level_rate(np.zeros((3, len(grid)), dtype=np.float64), 0, grid, fallback=2e-4)
    assert est_zero.outlier_rate == 2e-4  # exact fallback literal
    assert est_zero.cells == 0 and est_zero.units == 0 and est_zero.gain == 0.0

    # Tiny positive cells (cells == 1 -> 0.5 / 1 = 0.5 > grid[-1] = 0.1) -> floor clamped to grid[-1].
    est_tiny = two_level_rate(np.zeros((2, len(grid)), dtype=np.float64), 1, grid, fallback=2e-4)
    assert_allclose(est_tiny.floor, float(grid[-1]), rtol=1e-9, atol=1e-10)
    assert_allclose(est_tiny.outlier_rate, float(grid[-1]), rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------------------------
# B-017, B-019, B-021, B-274: Relatedness rate, bootstrap order, class_kernels log fallback, task inputs
# ---------------------------------------------------------------------------------------------


def test_b017_chain_loglik_no_zero_division_at_duplicate_pos_rho0_eps0():
    """_chain_loglik at d == 0, rho == 0, eps == 0 with contradictory emissions returns -inf without ZeroDivisionError."""
    # Two sites at the exact same position (d == 0) with opposite definite emissions, followed by a second unit.
    em_xor = np.array(
        [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]],
        dtype=np.float64,
    )
    x = np.array([1000.0, 1000.0, 2000.0, 3000.0], dtype=np.float64)
    u = np.array([0, 0, 1, 1], dtype=np.int64)
    out = np.zeros(2, dtype=np.float64)
    ll = rate_module._chain_loglik(em_xor, x, u, 4, 1e-8, 0.0, 20_000.0, True, 0.0, out)
    assert ll == -np.inf and out[0] == -np.inf and out[1] == -np.inf

    # Same for the 4-state (two-indicator) chain.
    em_4 = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25]],
        dtype=np.float64,
    )
    out4 = np.zeros(2, dtype=np.float64)
    ll4 = rate_module._chain_loglik(em_4, x, u, 4, 1e-8, 0.0, 20_000.0, False, 0.0, out4)
    assert ll4 == -np.inf and out4[0] == -np.inf and out4[1] == -np.inf

    # _exclude_inconsistent handles -inf at (e=0, a=0) without producing (-inf) - (-inf) = NaN.
    fams = []
    for fid in range(3):
        tab = np.full((1, 2, 1, 5), -10.0 - fid, dtype=np.float64)
        tab[:, 0, 0, :] = -np.inf
        tab[:, 1, 0, 2] = -1.0
        fams.append(rate_module._Family(fid, 4, "xor", 6, tab, 100.0, tab))
    kept, dropped = rate_module._exclude_inconsistent(fams, 10.0)
    assert len(kept) == 3 and dropped == {}


def test_b019_rate_bootstrap_is_invariant_to_sample_and_family_order():
    """Bootstrap interval in rate.py must be invariant under arbitrary permutations of family order / sample order."""
    rng = np.random.default_rng(19)
    params = RateParameters(rate_points=24, bootstrap_replicates=100, minimum_interval_units=5)
    grid = rate_module.rate_grid(params)
    # Build 4 distinct families across 6 units with different peaks and weights.
    peaks = [1.5, 3.0, 4.5, 8.0]
    X = np.stack([
        -(np.log(grid) - np.log(p)) ** 2 * rng.uniform(0.8, 2.5, size=(6, 1, 1, 1))
        for p in peaks
    ])
    base_interval, base_kind = rate_module._bootstrap(X, grid, params)
    assert base_kind == "family_unit"
    for perm in ([3, 1, 0, 2], [2, 0, 3, 1], [1, 2, 3, 0]):
        perm_interval, perm_kind = rate_module._bootstrap(X[perm], grid, params)
        assert perm_kind == base_kind
        assert_allclose(perm_interval, base_interval, rtol=1e-9, atol=1e-10)

    # Full estimate_rate sample-order permutation invariance (including arbitrary renamed sample_ids).
    def _build_two_family_terms():
        n_kids = 6
        n = 4 + 2 * n_kids
        parts = []
        for _ in range(5):
            positions = np.sort(rng.choice(np.arange(1, 40_000_000), size=250, replace=False)).astype(np.float64)
            genos = []
            for fam_rate in (2.5, 5.5):
                parents = rng.binomial(1, 0.5, (2, 2, 250))
                genos.extend([parents[0].sum(0), parents[1].sum(0)])
                for _ in range(n_kids):
                    child = np.zeros(250, dtype=np.int64)
                    for par in parents:
                        sw = rng.random(249) < 0.5 * (1.0 - np.exp(-2.0 * np.diff(positions) * fam_rate * 1e-8))
                        copy = (rng.integers(2) + np.concatenate(([0], np.cumsum(sw)))) % 2
                        child += par[copy, np.arange(250)]
                    genos.append(child)
            gl = np.full((n, 250, 3), 0.01)
            np.put_along_axis(gl, np.asarray(genos)[:, :, None], 1.0, axis=2)
            obs = np.ones((n, 250), dtype=bool)
            p = np.clip(np.asarray(genos).mean(0) / 2.0, 0.05, 0.95)
            ct, prior, post = family_terms(gl, obs, p)
            parts.append(ContigTerms(ct, prior, post, positions * 5e-8, positions,
                                     scaled_likelihoods(gl, obs).astype(np.float32), obs))
        return parts

    parts = _build_two_family_terms()
    n = 16
    fast = RateParameters(rate_points=20, artefacts=((0.0, 20.0),), error_rates=(0.0, 0.01), bootstrap_replicates=80)
    terms_orig = concatenate_terms(tuple(f"s{i}" for i in range(n)), tuple(f"c{c}" for c in range(5)), tuple(parts))
    fam_orig = np.array([-1, -1] + [0] * 6 + [-1, -1] + [1] * 6, dtype=np.int64)
    par_orig = np.array([[0, 1], [8, 9]], dtype=np.int64)
    fit_orig = rate_module.estimate_rate(terms_orig, fam_orig, par_orig, fast)

    # Permute samples and swap family IDs 0 <-> 1, with completely different sample names.
    perm = rng.permutation(n)
    inv = np.argsort(perm)
    perm_parts = tuple(
        ContigTerms(
            p.child[perm], p.log_prior, p.log_posterior[perm], p.coordinates, p.positions,
            p.scaled[perm], p.observed[perm],
        )
        for p in parts
    )
    terms_perm = concatenate_terms(tuple(f"renamed_{i}" for i in range(n)), tuple(f"c{c}" for c in range(5)), perm_parts)
    fam_perm = np.where(fam_orig[perm] == 0, 1, np.where(fam_orig[perm] == 1, 0, -1)).astype(np.int64)
    par_perm = np.array([[inv[8], inv[9]], [inv[0], inv[1]]], dtype=np.int64)
    fit_perm = rate_module.estimate_rate(terms_perm, fam_perm, par_perm, fast)

    assert_allclose(fit_perm.estimate, fit_orig.estimate, rtol=1e-9, atol=1e-10)
    assert_allclose(fit_perm.interval, fit_orig.interval, rtol=1e-9, atol=1e-10)
    assert fit_perm.interval_kind == fit_orig.interval_kind


def test_b021_class_kernels_170_sib_exact_log_fallback():
    """With 170 sibs where shifted linear terms underflow (< exp(-745)), class_kernels match exact log-domain math."""
    rng = np.random.default_rng(21)
    n_classes, M, G = 3, 6, 4
    # Simulate 170 full sibs: sum of 170 child log-likelihoods puts competing parental configs ~850-1500 nats below top.
    n_sibs = 170
    per_sib_f = rng.uniform(-9.0, -5.0, size=(M, G * G))
    per_sib_f[:, 0] = -0.1  # config (0, 0) strongly favoured
    per_sib_g = rng.uniform(-9.0, -5.0, size=(M, G * G))
    per_sib_g[:, 0] = -0.1
    Sf = np.ascontiguousarray(n_sibs * per_sib_f, dtype=np.float64)
    Sg = np.ascontiguousarray(n_sibs * per_sib_g, dtype=np.float64)
    zeros = np.zeros_like(Sf)

    # Class 0 puts mass on g=0; classes 1 & 2 put ZERO mass on g=0 so their linear product is 0.0 (exp(-900) == 0).
    laws = np.zeros((n_classes, M, G), dtype=np.float64)
    laws[0, :, :] = np.array([0.8, 0.1, 0.05, 0.05])
    laws[1, :, :] = np.array([0.0, 0.5, 0.3, 0.2])
    laws[2, :, :] = np.array([0.0, 0.1, 0.2, 0.7])
    slot_laws = np.log(np.clip(laws[:1], 1e-300, 1.0))  # sequenced slot test

    # 1. class_family_table (latent x latent and sequenced x latent).
    got_ll = np.empty((n_classes, n_classes), dtype=np.float64)
    class_kernels.class_family_table(Sf, zeros, 0.0, -1, -1, laws, slot_laws, 0, M, got_ll)

    # Direct exact log-domain reference in Python/NumPy.
    ref_ll = np.zeros((n_classes, n_classes), dtype=np.float64)
    for i in range(M):
        for a in range(n_classes):
            for b in range(n_classes):
                terms = []
                for g in range(G):
                    if laws[a, i, g] <= 0.0:
                        continue
                    for h in range(G):
                        if laws[b, i, h] <= 0.0:
                            continue
                        terms.append(np.log(laws[a, i, g]) + np.log(laws[b, i, h]) + Sf[i, G * g + h])
                t = np.asarray(terms)
                m = t.max()
                ref_ll[a, b] += m + np.log(np.exp(t - m).sum())

    assert_allclose(got_ll, ref_ll, rtol=1e-9, atol=1e-10)
    # Confirm classes (1, 1) and (2, 2) were genuinely below -750*M (not clamped to log(1e-300)!) and separated.
    assert got_ll[1, 1] < -750.0 * M
    assert abs(got_ll[1, 1] - got_ll[2, 2]) > 1.0

    # 1b. Sequenced-slot branches (u=0, v=-1 and u=-1, v=0) under deep underflow.
    seq_slot = np.log(np.clip(laws[1:2], 1e-300, 1.0))  # zero mass on g=0 forces underflow fallback
    seq_slot[laws[1:2] <= 0.0] = -1e300
    got_uv = np.empty((1, n_classes), dtype=np.float64)
    class_kernels.class_family_table(Sf, zeros, 0.0, 0, -1, laws, seq_slot, 0, M, got_uv)
    assert_allclose(got_uv[0], ref_ll[1], rtol=1e-9, atol=1e-10)
    got_vu = np.empty((n_classes, 1), dtype=np.float64)
    class_kernels.class_family_table(Sf, zeros, 0.0, -1, 0, laws, seq_slot, 0, M, got_vu)
    assert_allclose(got_vu[:, 0], ref_ll[:, 1], rtol=1e-9, atol=1e-10)

    # 1c. -inf entry with change=Sf, sign=0.0 (as called by class_family_tasks FAMILY / rate._class_weights) must not yield NaN.
    Sf_inf = Sf.copy()
    Sf_inf[0, 0] = -np.inf
    got_inf = np.empty((n_classes, n_classes), dtype=np.float64)
    class_kernels.class_family_table(Sf_inf, Sf_inf, 0.0, -1, -1, laws, slot_laws, 0, M, got_inf)
    assert np.all(np.isfinite(got_inf))
    S_inf_list = numba.typed.List([Sf_inf])
    out_fam = np.empty((1, n_classes, n_classes), dtype=np.float64)
    class_kernels.class_family_tasks(
        S_inf_list,
        S_inf_list,
        np.array([class_kernels.FAMILY], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([0.0], dtype=np.float64),
        np.array([-1], dtype=np.int64),
        np.array([-1], dtype=np.int64),
        laws,
        slot_laws,
        0,
        M,
        out_fam,
    )
    assert np.all(np.isfinite(out_fam))
    assert_allclose(out_fam[0], got_inf, rtol=1e-9, atol=1e-10)

    # 2. class_half_sib_tasks with 170 sibs in both families.
    S_list = numba.typed.List([Sf, Sg])
    out_hs = np.empty((1, n_classes, n_classes, n_classes), dtype=np.float64)
    class_kernels.class_half_sib_tasks(
        S_list, np.array([0], dtype=np.int64), np.array([1], dtype=np.int64), laws, 0, M, out_hs
    )
    ref_hs = np.zeros((n_classes, n_classes, n_classes), dtype=np.float64)
    for i in range(M):
        for a in range(n_classes):
            for b in range(n_classes):
                for c in range(n_classes):
                    g_terms = []
                    for g in range(G):
                        if laws[a, i, g] <= 0.0:
                            continue
                        ft = [np.log(laws[b, i, h]) + Sf[i, G * g + h] for h in range(G) if laws[b, i, h] > 0.0]
                        gt = [np.log(laws[c, i, w]) + Sg[i, G * g + w] for w in range(G) if laws[c, i, w] > 0.0]
                        ft_a, gt_a = np.asarray(ft), np.asarray(gt)
                        mf, mg = ft_a.max(), gt_a.max()
                        lrf = mf + np.log(np.exp(ft_a - mf).sum())
                        lrg = mg + np.log(np.exp(gt_a - mg).sum())
                        g_terms.append(np.log(laws[a, i, g]) + lrf + lrg)
                    ga = np.asarray(g_terms)
                    m = ga.max()
                    ref_hs[a, b, c] += m + np.log(np.exp(ga - m).sum())

    assert_allclose(out_hs[0], ref_hs, rtol=1e-9, atol=1e-10)
    assert out_hs[0, 1, 1, 1] < -1500.0 * M


def test_b274_relatedness_task_declares_observation_input():
    """stages.relatedness.tasks.task must declare RecordKey('run', 'observation') in Task.inputs."""
    ctx = SimpleNamespace(
        root="/tmp/unused",
        resolved=SimpleNamespace(contigs=("c1", "c2")),
        maps=None,
        manifest={"ties": {"reverse": False}},
        cores=4,
    )
    t = relatedness_tasks.task(TaskKey("relatedness", "families", "run"), ctx)
    assert RecordKey("run", "observation") in t.inputs
    assert RecordKey("c1", "evidence") in t.inputs
    assert RecordKey("c2", "evidence") in t.inputs


# ---------------------------------------------------------------------------------------------
# B-276, B-141, B-145, B-146, B-278: Discovery numerical safety & conventions
# ---------------------------------------------------------------------------------------------


def test_b276_discovery_all_missing_block_does_not_crash():
    """An all-missing block (0 active samples) must not crash _most_decisive_class or search_block."""
    from haplotype_reconstruction.science.discovery.run import search_block

    n_samples, n_sites = 6, 12
    likelihood = np.full((n_samples, n_sites, 3), 1.0 / 3.0, dtype=np.float64)
    observed = np.zeros((n_samples, n_sites), dtype=np.bool_)
    result = search_block(
        likelihood, observed, DiscoveryParameters(), bin_reset=0.01
    )
    assert result.selected is None
    assert result.summary.unresolved
    assert result.summary.stop_reason == "no_incumbent_search_limited"


def test_b141_screen_starts_does_not_double_reverse(monkeypatch):
    """_screen_starts passes content= into tie_classes so reverse=True reverses once regardless of input order."""
    # Construct 5 starts with identical fixed-row NLL so the leading tie class exceeds 2 * width (width=1 -> keep 2).
    starts = [np.array([[i % 2, (i >> 1) % 2, (i >> 2) % 2, 0]], dtype=np.int64) for i in range(5)]
    starts_sorted = sorted(starts, key=lambda s: np.ascontiguousarray(s, dtype=np.int8).tobytes())
    starts_rev_input = list(reversed(starts_sorted))

    monkeypatch.setattr(
        discovery_moves,
        "fit_starts",
        lambda ws, items, max_it: [(None, None, None, None, None, 10.0) for _ in items],
    )
    quanta = SimpleNamespace(nll=1e-6)
    ws_fwd = SimpleNamespace(reverse=False, quanta=quanta)
    ws_rev = SimpleNamespace(reverse=True, quanta=quanta)

    # Under reverse=False, keeps the 2 smallest content keys regardless of incoming list order.
    kept_fwd_a = discovery_moves._screen_starts(ws_fwd, starts_sorted, 1, "gauge", [])
    kept_fwd_b = discovery_moves._screen_starts(ws_fwd, starts_rev_input, 1, "gauge", [])
    fwd_keys = {s.astype(np.int8).tobytes() for s in kept_fwd_a}
    assert fwd_keys == {s.astype(np.int8).tobytes() for s in kept_fwd_b}
    assert fwd_keys == {s.astype(np.int8).tobytes() for s in starts_sorted[:2]}

    # Under reverse=True, keeps the 2 LARGEST content keys regardless of incoming list order (never double-reversed!).
    kept_rev_a = discovery_moves._screen_starts(ws_rev, starts_sorted, 1, "gauge", [])
    kept_rev_b = discovery_moves._screen_starts(ws_rev, starts_rev_input, 1, "gauge", [])
    rev_keys = {s.astype(np.int8).tobytes() for s in kept_rev_a}
    assert rev_keys == {s.astype(np.int8).tobytes() for s in kept_rev_b}
    assert rev_keys == {s.astype(np.int8).tobytes() for s in starts_sorted[-2:]}


def test_b145_archive_add_respects_reverse_on_twin_tiebreak():
    """_Archive.add must choose larger key for equivalent twins when reverse=True and smaller key when reverse=False."""
    # Site 1 is unobserved for all samples, so panels differing only at site 1 share the same known_key.
    observed = np.array([[True, False], [True, False]], dtype=np.bool_)
    assignments = np.zeros((2, 2), dtype=np.int64)
    h_small = np.array([[0, 0]], dtype=np.int64)
    h_large = np.array([[0, 1]], dtype=np.int64)
    sol_small = SimpleNamespace(
        k=1, haplotypes=h_small, key=h_small.astype(np.int8).tobytes(), nll=5.0,
        assignments=assignments, bin_assignments=None, tie_offsets=None, tie_states=None,
    )
    sol_large = SimpleNamespace(
        k=1, haplotypes=h_large, key=h_large.astype(np.int8).tobytes(), nll=5.0,
        assignments=assignments, bin_assignments=None, tie_offsets=None, tie_states=None,
    )
    quanta = SimpleNamespace(nll=1e-6)

    arch_fwd = discovery_search._Archive(4, quanta, lambda s: s.key, TieCounter(), observed, reverse=False)
    arch_fwd.add([sol_small, sol_large])
    assert len(arch_fwd.beams[1]) == 1 and arch_fwd.beams[1][0].key == sol_small.key

    arch_rev = discovery_search._Archive(4, quanta, lambda s: s.key, TieCounter(), observed, reverse=True)
    arch_rev.add([sol_small, sol_large])
    assert len(arch_rev.beams[1]) == 1 and arch_rev.beams[1][0].key == sol_large.key


def test_b146_search_state_snapshot_excludes_cohort_and_unknown_copy_mass():
    """SearchState.snapshot must omit cohort and unknown_copy_mass, and restore keeps freshly built values intact."""
    rng = np.random.default_rng(146)
    n_samples, n_sites = 6, 10
    likelihood = rng.uniform(0.05, 1.0, size=(n_samples, n_sites, 3))
    likelihood /= likelihood.max(axis=2, keepdims=True)
    observed = np.ones((n_samples, n_sites), dtype=np.bool_)
    cfg = DiscoveryParameters(search=SearchParameters(beam_width=2))

    state = discovery_search.SearchState(likelihood, observed, cfg, bin_reset=0.01)
    state.start()
    snap = state.snapshot()
    assert "cohort" not in snap["state"]
    assert "unknown_copy_mass" not in snap["state"]

    restored = discovery_search.SearchState(likelihood, observed, cfg, bin_reset=0.01)
    expected_cohort = restored.cohort.copy()
    expected_mass = restored.unknown_copy_mass
    restored.restore(snap)
    assert_array_equal(restored.cohort, expected_cohort)
    assert restored.unknown_copy_mass == expected_mass


def test_b278_discovery_block_task_bytes_scales_with_threads(tmp_path):
    """block_task_bytes includes threads= and discovery_tasks passes max_cores (while guarding ALL_CORES)."""
    from haplotype_reconstruction.stages.discovery import records as discovery_records

    n_samples, n_sites = 40, 200
    ev = BlockEvidence(
        block=0,
        site_start=0,
        positions=np.arange(n_sites, dtype=np.int64) * 100,
        likelihoods=np.ones((n_samples, n_sites, 3), dtype=np.float64),
        observed=np.ones((n_samples, n_sites), dtype=np.bool_),
        kept=np.ones(n_sites, dtype=np.bool_),
        cohort=np.full((n_samples, n_sites, 2), 0.25, dtype=np.float64),
    )
    cfg = DiscoveryParameters()
    b_low = discovery_tasks.block_task_bytes(ev, cfg, founders=32, threads=1)
    b_high = discovery_tasks.block_task_bytes(ev, cfg, founders=32, threads=64)
    assert b_high > b_low

    chk = CheckpointStore(str(tmp_path / "run")).contig("c1")
    identities = {discovery_records.PLAN: "pid", discovery_records.block_key(0): "bid"}
    tasks_64 = discovery_tasks.discovery_tasks(
        "c1", [ev], cfg, file=chk, identities=identities, outlier_rate=1e-3,
        bin_resets=[0.01], intervals=[np.full(n_sites - 1, 1e-4)], max_cores=64,
    )
    block_task_64 = [t for t in tasks_64 if t.key.unit == "block"][0]
    assert block_task_64.resources.working_set_bytes == b_high

    # Sentinel ALL_CORES must NOT multiply dp_scratch by 65536.
    tasks_all = discovery_tasks.discovery_tasks(
        "c1", [ev], cfg, file=chk, identities=identities, outlier_rate=1e-3,
        bin_resets=[0.01], intervals=[np.full(n_sites - 1, 1e-4)], max_cores=ALL_CORES,
    )
    block_task_all = [t for t in tasks_all if t.key.unit == "block"][0]
    assert block_task_all.resources.working_set_bytes < 100 * b_high
