"""Cavity-zipper unmasking and 1-carrier refit inside selection's context_refit (M-B)."""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.selection import context_refit
from haplotype_reconstruction.science.selection.parameters import ContextRefitParameters
from haplotype_reconstruction.science.shared.alleles import complement_calls
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE
from tests.methods.assembly_u.test_gap_refit import _build_stretch_fixture


def _task_from_fixture(fx):
    k, total_sites = fx["h_inf"].shape
    blocks = len(fx["starts"])
    return context_refit.ContextRefitTask(
        index=0,
        members=tuple(range(blocks)),
        h=fx["h_inf"],
        columns=np.arange(total_sites, dtype=np.int64),
        starts=fx["starts"],
        stops=fx["stops"],
        intervals_morgans=fx["intervals"],
        rate=COPYING_RATE,
        config=ContextRefitParameters(posterior_threshold=0.99, min_support=2.0),
        unknown_mass=0.01,
        census_key=None,
        template=fx["h_rel"],
        block_ids=tuple(range(blocks)),
        carriers=np.ones(k, dtype=np.float64),
        search_alleles_reversed=False,
    )


def test_context_refit_recovers_single_carrier_stretch_and_suppresses_chimeric_template_fallback():
    """M-B unmasks duplicated 1-carrier stretch blocks in context_refit, emits witnessed calls,
    and never falls back to the chimeric duplicate template in finish_component."""
    fx = _build_stretch_fixture(seed=43811, mode="single_carrier")
    task = _task_from_fixture(fx)
    outputs = context_refit.refit_component(
        task.h, fx["gl"], fx["obs"], task.starts, task.stops, task.intervals_morgans,
        task.rate, task.config, task.unknown_mass, cohort=fx["cohort"], reverse=False,
    )
    result, q, support, slots, report, released = outputs
    assert report["gap_refit_unmasked_blocks"] == 2
    assert report["gap_refit_recovered_blocks"] == 2

    index, proposals, changes, fills, sites, founders, clean_report = context_refit.finish_component(
        task, outputs, fx["obs"]
    )
    assert "_gap_refit_unmasked" not in clean_report
    assert clean_report["gap_refit_recovered_blocks"] == 2

    for b in (4, 5):
        prop = proposals[b]
        lo, hi = int(fx["starts"][b]), int(fx["stops"][b])
        # The recovered 1-carrier founder row must appear as its own distinct witnessed row (4 distinct rows, not 3).
        assert prop.calls.shape[0] == 4
        # Find the row closest to true founder 3.
        matches = [
            ri for ri in range(len(prop.calls))
            if int((prop.calls[ri] >= 0).sum()) >= 28
            and int(np.count_nonzero((prop.calls[ri] >= 0) & (prop.calls[ri] != fx["h_true"][3, lo:hi]))) == 0
        ]
        assert len(matches) == 1
        ri = matches[0]
        assert int(prop.multiplicity[ri]) == 1
        assert_array_equal(prop.witnessed[ri], prop.calls[ri] >= 0)


def test_context_refit_deletion_shadow_stays_uncalled_without_template_fallback():
    """M-B wipes a deletion-shadow duplicate and suppresses template fallback so no false alleles enter proposals."""
    fx = _build_stretch_fixture(seed=43812, mode="deletion_shadow")
    task = _task_from_fixture(fx)
    outputs = context_refit.refit_component(
        task.h, fx["gl"], fx["obs"], task.starts, task.stops, task.intervals_morgans,
        task.rate, task.config, task.unknown_mass, cohort=fx["cohort"], reverse=False,
    )
    _, proposals, *_ = context_refit.finish_component(task, outputs, fx["obs"])
    prop4 = proposals[4]
    # Wiped founder 3 becomes an all-(-1) distinct row (not falling back to founder 1's template).
    all_uncalled = [ri for ri in range(len(prop4.calls)) if np.all(prop4.calls[ri] < 0)]
    assert len(all_uncalled) == 1
    assert not np.any(prop4.witnessed[all_uncalled[0]])


def test_context_refit_gap_zipper_is_ref_alt_swap_equivariant():
    """M-B in context_refit is strictly 0/1 REF/ALT swap equivariant."""
    fx = _build_stretch_fixture(seed=43813, mode="single_carrier")
    cfg = ContextRefitParameters(posterior_threshold=0.99, min_support=2.0)
    res0, q0, sup0, slots0, rep0, rel0 = context_refit.refit_component(
        fx["h_inf"], fx["gl"], fx["obs"], fx["starts"], fx["stops"], fx["intervals"],
        COPYING_RATE, cfg, 0.01, cohort=fx["cohort"], reverse=False,
    )
    res1, q1, sup1, slots1, rep1, rel1 = context_refit.refit_component(
        complement_calls(fx["h_inf"]),
        np.ascontiguousarray(fx["gl"][..., ::-1]),
        fx["obs"],
        fx["starts"],
        fx["stops"],
        fx["intervals"],
        COPYING_RATE,
        cfg,
        0.01,
        cohort=np.ascontiguousarray(fx["cohort"][..., ::-1]),
        reverse=False,
    )
    assert_array_equal(complement_calls(res1), res0)
    assert_array_equal(rel1, rel0)
    assert_array_equal(slots1, slots0)
    assert rep1["gap_refit_unmasked_blocks"] == rep0["gap_refit_unmasked_blocks"]
    assert rep1["gap_refit_recovered_blocks"] == rep0["gap_refit_recovered_blocks"]
    # Continuous site posteriors and carrier support match well below any threshold.
    assert_allclose(1.0 - q1, q0, rtol=1e-9, atol=1e-10)
    assert_allclose(sup1, sup0, rtol=1e-9, atol=1e-10)


def test_context_refit_preserves_multicarrier_calls_on_unmasked_wrong_duplicate():
    """BLOCKER-2 regression: when an unmasked duplicated block has >= 2 carriers (above single_carrier_max_mass),
    _refit_sites's multi-carrier alleles are preserved while withheld sites still never fall back to the template."""
    rng = np.random.default_rng(43814)
    k, blocks, sites_per_block, samples = 4, 8, 32, 16
    total_sites = blocks * sites_per_block
    starts = np.arange(0, total_sites, sites_per_block, dtype=np.int64)
    stops = starts + sites_per_block
    intervals = np.full(blocks - 1, 0.005, dtype=np.float64)

    h_true = rng.integers(0, 2, size=(k, total_sites), dtype=np.int8)
    for b in range(blocks):
        lo = int(starts[b])
        for f in range(k):
            h_true[f, lo : lo + 4] = (f >> np.arange(4)) & 1

    # Samples 0..2 carry (0, 3) across ALL blocks (3 carriers of founder 3 on blocks 3..4 too!).
    pairs = np.zeros((samples, blocks, 2), dtype=np.int64)
    for s in range(3):
        pairs[s, :, 0] = 0
        pairs[s, :, 1] = 3
    for s in range(3, samples):
        pairs[s, :, 0] = s % (k - 1)
        pairs[s, :, 1] = (s + 1) % (k - 1)

    dosage = np.zeros((samples, total_sites), dtype=np.int64)
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        for s in range(samples):
            dosage[s, lo:hi] = h_true[pairs[s, b, 0], lo:hi] + h_true[pairs[s, b, 1], lo:hi]

    from tests.methods.assembly_u.test_gap_refit import _gl_from_dosage

    gl, obs, cohort = _gl_from_dosage(rng, dosage, depth=12.0)
    # Hide site 5 of block 3 across all 3 carriers of founder 3 so _refit_sites must withhold that site.
    withheld_site = int(starts[3]) + 5
    obs[:3, withheld_site] = False
    gl[:3, withheld_site, :] = 1.0 / 3.0

    # Assembly wrongly duplicated founder 1 into founder 3 on blocks 3..4 despite 3 true carriers.
    h_inf = h_true.copy()
    h_inf[3, starts[3] : stops[4]] = h_true[1, starts[3] : stops[4]]

    task = context_refit.ContextRefitTask(
        index=0,
        members=tuple(range(blocks)),
        h=h_inf,
        columns=np.arange(total_sites, dtype=np.int64),
        starts=starts,
        stops=stops,
        intervals_morgans=intervals,
        rate=COPYING_RATE,
        config=ContextRefitParameters(posterior_threshold=0.99, min_support=2.0),
        unknown_mass=0.01,
        census_key=None,
        template=h_inf.copy(),
        block_ids=tuple(range(blocks)),
        carriers=np.ones(k, dtype=np.float64),
        search_alleles_reversed=False,
    )
    outputs = context_refit.refit_component(
        task.h, gl, obs, task.starts, task.stops, task.intervals_morgans,
        task.rate, task.config, task.unknown_mass, cohort=cohort, reverse=False,
    )
    result, _q, _sup, _slots, report, released = outputs
    assert report["gap_refit_unmasked_blocks"] == 2
    assert report["gap_refit_recovered_blocks"] == 0  # multi-carrier block handled by _refit_sites, not 1-carrier gate

    # Multi-carrier calls on blocks 3..4 must be preserved (NOT overwritten to -1!), while withheld_site stays -1.
    for b in (3, 4):
        lo, hi = int(starts[b]), int(stops[b])
        called = result[3, lo:hi] >= 0
        assert int(called.sum()) >= 28
        assert int(np.count_nonzero(called & (result[3, lo:hi] != h_true[3, lo:hi]))) == 0
    assert int(result[3, withheld_site]) == -1
    assert not bool(released[3, withheld_site])

    # finish_component must keep the withheld site at -1 (no template fallback) and emit all 4 distinct rows.
    _, proposals, *_ = context_refit.finish_component(task, outputs, obs)
    prop3 = proposals[3]
    assert prop3.calls.shape[0] == 4
    lo3, hi3 = int(starts[3]), int(stops[3])
    matches = [
        ri for ri in range(len(prop3.calls))
        if int((prop3.calls[ri] >= 0).sum()) >= 28
        and int(np.count_nonzero((prop3.calls[ri] >= 0) & (prop3.calls[ri] != h_true[3, lo3:hi3]))) == 0
    ]
    assert len(matches) == 1
    assert int(prop3.calls[matches[0], 5]) == -1


def test_context_refit_zero_samples_with_duplicates_does_not_crash():
    """MAJOR-1 regression: N == 0 with mult >= 2 duplicates takes the fallback path cleanly without AssertionError."""
    fx = _build_stretch_fixture(seed=43815, mode="single_carrier")
    total_sites = fx["h_inf"].shape[1]
    gl0 = np.empty((0, total_sites, 3), dtype=np.float64)
    obs0 = np.empty((0, total_sites), dtype=np.bool_)
    cfg = ContextRefitParameters(posterior_threshold=0.99, min_support=2.0)

    result, q, sup, slots, report, released = context_refit.refit_component(
        fx["h_inf"], gl0, obs0, fx["starts"], fx["stops"], fx["intervals"],
        COPYING_RATE, cfg, 0.01, cohort=None, reverse=False,
    )
    assert_array_equal(result, fx["h_inf"])
    assert not np.any(released)
    assert slots.shape == (0, len(fx["starts"]))
    assert "_gap_refit_unmasked" not in report


def test_context_refit_retains_single_carrier_witnessing_across_rounds_and_rejects_deletion_shadow():
    """Round-l2 regression: an already-intact established 1-carrier block (mult == 1, not unmasked)
    must retain single-carrier witnessing across subsequent selection rounds (instead of wiping to
    unwitnessed/EMPTY), while a deletion-shadow intact 1-carrier block stays unwitnessed, and both
    remain strictly 0/1 REF/ALT swap equivariant."""
    cfg = ContextRefitParameters(posterior_threshold=0.99, min_support=2.0)

    # 1. Genuine already-intact 1-carrier stretch (h == h_true everywhere -> mult == 1, zero unmasked).
    fx = _build_stretch_fixture(seed=43825, mode="single_carrier")
    h_intact = fx["h_true"].copy()
    result, _q, _sup, _slots, _report, released = context_refit.refit_component(
        h_intact, fx["gl"], fx["obs"], fx["starts"], fx["stops"], fx["intervals"],
        COPYING_RATE, cfg, 0.01, cohort=fx["cohort"], reverse=False,
    )
    for b in (4, 5):
        lo, hi = int(fx["starts"][b]), int(fx["stops"][b])
        wit = released[3, lo:hi]
        assert int(wit.sum()) >= 24, f"block {b} lost single-carrier witnessing ({int(wit.sum())})"
        assert int(np.count_nonzero(wit & (result[3, lo:hi] != fx["h_true"][3, lo:hi]))) == 0

    # Exact 0/1 REF/ALT swap equivariance on the intact 1-carrier witness path.
    res_s, _qs, _ss, _sls, _rs, rel_s = context_refit.refit_component(
        complement_calls(h_intact),
        np.ascontiguousarray(fx["gl"][..., ::-1]),
        fx["obs"],
        fx["starts"],
        fx["stops"],
        fx["intervals"],
        COPYING_RATE,
        cfg,
        0.01,
        cohort=np.ascontiguousarray(fx["cohort"][..., ::-1]),
        reverse=True,
    )
    assert_array_equal(rel_s, released)
    assert_array_equal(complement_calls(res_s), result)

    # 2. Deletion shadow on an intact 1-carrier block (reads come solely from partner -> HET_over_HOM == 0):
    #    must NOT receive single-carrier witnessing on the deleted block (block 4), even when partner
    #    h_del[0] carries a stale assembly error site that disagrees with its refit posterior q_blk[0].
    fx_del = _build_stretch_fixture(seed=43826, mode="deletion_shadow")
    h_del = fx_del["h_true"].copy()
    lo4, hi4 = int(fx_del["starts"][4]), int(fx_del["stops"][4])
    h_del[3, lo4:hi4] = fx_del["h_true"][0, lo4:hi4]
    h_del[3, lo4] = 1 - h_del[3, lo4]
    # Inject a stale 1-site assembly error in partner row 0 (other carriers pin q_blk[0] to true allele).
    h_del[0, lo4 + 2] = 1 - h_del[0, lo4 + 2]
    _res_d, _qd, _sd, _sld, _rd, rel_d = context_refit.refit_component(
        h_del, fx_del["gl"], fx_del["obs"], fx_del["starts"], fx_del["stops"], fx_del["intervals"],
        COPYING_RATE, cfg, 0.01, cohort=fx_del["cohort"], reverse=False,
    )
    assert not np.any(rel_d[3, lo4:hi4])

    # 3. Homozygous (r, r) single-carrier intact block: _hom_over_het_llr passes for true homozygote
    #    and rejects a balanced-het (r, other) recombinant block where q_r == 0.5 at het sites.
    from haplotype_reconstruction.science.assembly.alleles.gap_refit import single_carrier_block_calls
    from haplotype_reconstruction.science.assembly.alleles.parameters import SitePosteriorParameters

    k_h, length_h = 3, 24
    h_hom = np.zeros((k_h, length_h), dtype=np.int8)
    h_hom[1, 1::2] = 1
    h_hom[2, :12] = 1
    cav_hom = np.zeros((2, k_h + 1, k_h + 1), dtype=np.float64)
    cav_hom[0, 2, 2] = 1.0  # sample 0 is homozygous single carrier (2, 2)
    cav_hom[1, 0, 1] = 1.0
    obs_hom = np.ones((2, length_h), dtype=np.bool_)
    multi_hom = np.zeros(length_h, dtype=np.bool_)
    q_hom = np.full((k_h, length_h), 0.5, dtype=np.float64)
    q_hom[2] = np.where(h_hom[2] == 1, 0.999, 0.001)
    shell_hom = np.zeros((k_h, length_h), dtype=np.float64)
    settings_hom = SitePosteriorParameters().vector(False)
    unm_zero = np.zeros(k_h, dtype=np.bool_)
    intact_two = np.array([False, False, True], dtype=np.bool_)

    # True homozygous (2, 2) reads: strongly hom at every site -> passes!
    gl_true_hom = np.full((2, length_h, 3), 1.0 / 3.0, dtype=np.float64)
    for off in range(length_h):
        gl_true_hom[0, off] = [0.001, 0.019, 0.98] if h_hom[2, off] == 1 else [0.98, 0.019, 0.001]
    calls_h, passed_h, nd_h, _ = single_carrier_block_calls(
        h_hom, unm_zero, gl_true_hom, obs_hom, cav_hom, q_hom, shell_hom, multi_hom, settings_hom,
        intact_blk=intact_two,
    )
    assert bool(passed_h[2]) and float(nd_h[2]) > 0.0
    assert_array_equal(calls_h[2], h_hom[2])

    # Balanced-het (2, other) recombinant reads: mostly 1/1 balanced het (gl=[0.01, 0.98, 0.01], q_r=0.5)
    # with only 2 homozygous sites -> must be REJECTED (nd_llr < 0) rather than dropping het sites!
    gl_het_rec = np.full((2, length_h, 3), 1.0 / 3.0, dtype=np.float64)
    gl_het_rec[0, :] = [0.01, 0.98, 0.01]
    gl_het_rec[0, 0] = [0.001, 0.019, 0.98]
    gl_het_rec[0, 1] = [0.98, 0.019, 0.001]
    q_het = np.full((k_h, length_h), 0.5, dtype=np.float64)
    q_het[2, 0] = 0.999
    q_het[2, 1] = 0.001
    _calls_r, passed_r, nd_r, _ = single_carrier_block_calls(
        h_hom, unm_zero, gl_het_rec, obs_hom, cav_hom, q_het, shell_hom, multi_hom, settings_hom,
        intact_blk=intact_two,
    )
    assert not bool(passed_r[2]) and float(nd_r[2]) < 0.0

    # 4. Foreign single-carrier without multi-carrier flanks: established == False -> unwitnessed!
    fx_for = _build_stretch_fixture(seed=43827, mode="foreign_single")
    _res_f, _qf, _sf, _slf, _rf, rel_f = context_refit.refit_component(
        fx_for["h_true"].copy(), fx_for["gl"], fx_for["obs"], fx_for["starts"], fx_for["stops"],
        fx_for["intervals"], COPYING_RATE, cfg, 0.01, cohort=fx_for["cohort"], reverse=False,
    )
    assert not np.any(rel_f[3])


def test_p3_context_refit_defers_cavity_copy_and_reuses_cohort_law(monkeypatch):
    """P3: context_refit passes copy=False to cohort_law and skips contiguous cavity slice copies
    on blocks with neither unmasked nor intact_1c rows (both single-bin and sub-binned)."""
    cfg = ContextRefitParameters(posterior_threshold=0.99, min_support=2.0)

    # 1. Clean multi-carrier component (every founder >= 4 carriers in every block, mult == 1):
    #    zero unmasked and zero intact_1c blocks -> ZERO cavity contiguous copies!
    fx_clean = _build_stretch_fixture(seed=44110, mode="ibd")
    # Make block 4..5 distinct so mult == 1 everywhere too (still >= 4 carriers per founder per block).
    rng = np.random.default_rng(44111)
    h_clean = fx_clean["h_true"].copy()
    lo4, hi5 = int(fx_clean["starts"][4]), int(fx_clean["stops"][5])
    h_clean[3, lo4:hi5] = 1 - h_clean[2, lo4:hi5]
    coh_clean = np.ascontiguousarray(fx_clean["cohort"], dtype=np.float64)
    n_samples = fx_clean["gl"].shape[0]
    k_rows = h_clean.shape[0]
    s_states = k_rows + 1

    orig_ascontig = np.ascontiguousarray
    orig_cohort_law = context_refit.cohort_law
    cavity_copy_shapes: list[tuple[int, ...]] = []
    cohort_calls: list[tuple[bool, bool]] = []

    def spy_ascontig(a, dtype=None):
        arr = np.asarray(a)
        if (arr.ndim == 3 and arr.shape == (n_samples, s_states, s_states)) or (
            arr.ndim == 4 and arr.shape[0] == n_samples and arr.shape[2:] == (s_states, s_states)
        ):
            cavity_copy_shapes.append(arr.shape)
        return orig_ascontig(a, dtype=dtype)

    def spy_cohort_law(cohort, shape, *, copy=True):
        out = orig_cohort_law(cohort, shape, copy=copy)
        cohort_calls.append((copy, out is cohort))
        return out

    monkeypatch.setattr(context_refit.np, "ascontiguousarray", spy_ascontig)
    monkeypatch.setattr(context_refit, "cohort_law", spy_cohort_law)

    # Test both single-bin (site_morgans=None) and sub-binned (wide site_morgans) clean components.
    site_morgans = np.linspace(0.0, 0.12, h_clean.shape[1], dtype=np.float64)
    for sm in (None, site_morgans):
        cavity_copy_shapes.clear()
        cohort_calls.clear()
        context_refit.refit_component(
            h_clean, fx_clean["gl"], fx_clean["obs"], fx_clean["starts"], fx_clean["stops"],
            fx_clean["intervals"], COPYING_RATE, cfg, 0.01, cohort=coh_clean, reverse=False,
            site_morgans=sm,
        )
        assert cavity_copy_shapes == []
        assert cohort_calls == [(False, True)]

    # 2. Component with active single-carrier blocks: with B-154 upfront transpose into (B_sub, N, S, S),
    #    single-bin active blocks already have C-contiguous (N, S, S) slices (0 per-block ascontiguousarray copies),
    #    while sub-binned active blocks copy only active blocks (< len(starts)).
    fx_act = _build_stretch_fixture(seed=44112, mode="single_carrier")
    cavity_copy_shapes.clear()
    context_refit.refit_component(
        fx_act["h_inf"], fx_act["gl"], fx_act["obs"], fx_act["starts"], fx_act["stops"],
        fx_act["intervals"], COPYING_RATE, cfg, 0.01, cohort=fx_act["cohort"], reverse=False,
    )
    assert cavity_copy_shapes == []

    cavity_copy_shapes.clear()
    sm_act = np.linspace(0.0, 0.12, fx_act["h_inf"].shape[1], dtype=np.float64)
    context_refit.refit_component(
        fx_act["h_inf"], fx_act["gl"], fx_act["obs"], fx_act["starts"], fx_act["stops"],
        fx_act["intervals"], COPYING_RATE, cfg, 0.01, cohort=fx_act["cohort"], reverse=False,
        site_morgans=sm_act,
    )
    assert 1 <= len(cavity_copy_shapes) < len(fx_act["starts"])


def test_c14a_context_refit_zero_call_pass_and_multi_founder_same_block():
    """C14a: context_refit distinguishes unmasked/nondrop_passed/recovered cells vs blocks and
    reports exact gap_refit_called_alleles (requiring cell_called > 0 for recovered)."""
    from tests.methods.assembly_u.test_gap_refit import _build_two_founder_same_block_fixture

    # 1. Zero-call nondrop pass: strict posterior_threshold yields nondrop_passed > 0, called == 0, recovered == 0.
    fx1 = _build_stretch_fixture(seed=44113, mode="single_carrier")
    strict_cfg = ContextRefitParameters(posterior_threshold=0.999999999, min_support=2.0)
    _res1, _q1, _sup1, _sl1, rep1, _rel1 = context_refit.refit_component(
        fx1["h_inf"], fx1["gl"], fx1["obs"], fx1["starts"], fx1["stops"],
        fx1["intervals"], COPYING_RATE, strict_cfg, 0.01, cohort=fx1["cohort"], reverse=False,
    )
    assert rep1["gap_refit_unmasked_cells"] == 2
    assert rep1["gap_refit_unmasked_blocks"] == 2
    assert rep1["gap_refit_nondrop_passed_cells"] == 2
    assert rep1["gap_refit_nondrop_passed_blocks"] == 2
    assert rep1["gap_refit_recovered_cells"] == 0
    assert rep1["gap_refit_recovered_blocks"] == 0
    assert rep1["gap_refit_called_alleles"] == 0

    # 2. Multi-founder same block: founders 3 and 4 both unmasked & recovered in block 4 -> cells=2, blocks=1.
    fx2 = _build_two_founder_same_block_fixture(seed=44114)
    task2 = _task_from_fixture(fx2)
    outputs2 = context_refit.refit_component(
        task2.h, fx2["gl"], fx2["obs"], task2.starts, task2.stops, task2.intervals_morgans,
        task2.rate, task2.config, task2.unknown_mass, cohort=fx2["cohort"], reverse=False,
    )
    _res2, _q2, _sup2, _sl2, rep2, rel2 = outputs2
    assert rep2["gap_refit_unmasked_cells"] == 2
    assert rep2["gap_refit_unmasked_blocks"] == 1
    assert rep2["gap_refit_nondrop_passed_cells"] == 2
    assert rep2["gap_refit_nondrop_passed_blocks"] == 1
    assert rep2["gap_refit_recovered_cells"] == 2
    assert rep2["gap_refit_recovered_blocks"] == 1
    lo4, hi4 = int(fx2["starts"][4]), int(fx2["stops"][4])
    expected_calls = int(rel2[3, lo4:hi4].sum() + rel2[4, lo4:hi4].sum())
    assert rep2["gap_refit_called_alleles"] == expected_calls > 0

    *_, clean_rep2 = context_refit.finish_component(task2, outputs2, fx2["obs"])
    assert "_gap_refit_unmasked" not in clean_rep2
    for key in (
        "gap_refit_unmasked_cells",
        "gap_refit_unmasked_blocks",
        "gap_refit_nondrop_passed_cells",
        "gap_refit_nondrop_passed_blocks",
        "gap_refit_recovered_cells",
        "gap_refit_recovered_blocks",
        "gap_refit_called_alleles",
    ):
        assert clean_rep2[key] == rep2[key]
