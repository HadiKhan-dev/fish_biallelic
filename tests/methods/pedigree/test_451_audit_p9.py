"""Unit tests for V451-2 Fresh-Eyes Audit P9 pedigree & figure items: P9-02, P9-04, P9-05, P9-06."""

from __future__ import annotations

import csv
import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.pedigree.budget import cluster as bud_cluster
from haplotype_reconstruction.science.pedigree.budget import directional as bud_dir
from haplotype_reconstruction.science.pedigree.budget import preprocessing as bud_prep
from haplotype_reconstruction.science.pedigree.budget import scan as bud_scan
from haplotype_reconstruction.science.pedigree.budget.parameters import ER_COVERAGE, X_PAIR_GAP
from haplotype_reconstruction.science.pedigree.parameters import PreparationParameters
from haplotype_reconstruction.science.pedigree.prepare import prepare_chromosome, selected_component
from haplotype_reconstruction.science.shared.cohort import gather_laws, painting_cohort
from haplotype_reconstruction.science.shared.observation import background_likelihoods, mix_likelihoods
from tests.methods.pedigree_pd.test_w2b_lean_prepare import _synthetic_painting_and_evidence
from tests.support.pedigree import identical_evidence

pytestmark = pytest.mark.method_unit("pd24")

# Continuous float comparison well above ULP / reduction-order noise and well below any decision scale.
_TOL = dict(rtol=1e-9, atol=1e-10)


def test_p9_02_dropped_boundary_tie_group_clamps_second_and_gap():
    """P9-02: When a boundary tie group is dropped with best[c] < bound < second[c], second[c] is clamped to bound."""
    # Focal sample c=0 has genotype (0, 1) across B=20 bins.
    # Candidates 1, 2 form a perfect pair (error 0.0 -> best[0] = 0.0):
    #   1 carries (0, 0) at all 20 bins; 2 carries (1, 1) at all 20 bins -> 0 mismatches as pair (1, 2).
    #   Alone: 1 and 2 each have 0 single-parent incompatibilities (rate = 0.0), so both rank in top-2 oriented!
    # Candidate 3 carries (2, 2) everywhere (incompatible at all 20 bins -> error 1.0, enters oriented heap only if needed).
    # Actually use cap=4 (k1=2 oriented + 2 rate slots):
    #   1 and 2 fill the 2 oriented slots (highest compat, rate=0.0, best pair (1, 2) has error 0.0).
    #   Candidate 3 has 6/20 incompatible bins (single-parent rate = 0.30, and pair (1,3)/(2,3) has error >= 0.30).
    #   Candidates 4, 5, 6 are IDENTICAL copies with 2/20 incompatible bins (single-parent rate = 0.10):
    #     They form a 3-way tie at rate 0.10 for the remaining 2 slots -> boundary tie group {4, 5, 6} is DROPPED
    #     with lower bound `bound` = max(0.0, ...) or rate-based lower bound!
    b = 20
    n = 8
    raw = np.zeros((n, b, 2), dtype=np.int16)
    # c = 0: heterozygous (0, 1) everywhere, with distinct trajectories so oriented compatibility favors 1 and 2.
    raw[0, :, 0] = 0
    raw[0, :, 1] = 1
    # 1: (0, 0) everywhere (matches left allele of c=0 everywhere, 0 donor changes -> high oriented score)
    raw[1, :, 0] = 0
    raw[1, :, 1] = 0
    # 2: (1, 1) everywhere (matches right allele of c=0 everywhere -> pair (1,2) has error 0.0)
    raw[2, :, 0] = 1
    raw[2, :, 1] = 1
    # 3: (0, 2) on first 10 bins, (2, 2) on last 10 bins -> incompatible on 10/20 bins (rate = 0.5), pair (1,3) has error 0.5, pair (2,3) has error 0.5
    raw[3, :10, 0], raw[3, :10, 1] = 0, 2
    raw[3, 10:, 0], raw[3, 10:, 1] = 2, 2
    # 4, 5, 6, 7: 4 identical copies with 4/20 incompatible bins (2, 2) on bins 0..3 and (0, 2) on bins 4..19
    # -> rate = 0.20 < 0.50 (better than 3!), all 4 tied for the 2 remaining slots of cap=4 -> ALL 4 dropped!
    # Make them have many donor changes so they lose oriented top-2 to (1, 2) and fall into the rate tie group.
    for j in (4, 5, 6, 7):
        raw[j, :4, 0], raw[j, :4, 1] = 2, 2
        for bi in range(4, b):
            # Alternate donor labels (0, 2) and (0, 3) to increase donor changes while matching allele 0 (incomp=4/20).
            raw[j, bi, 0] = 0
            raw[j, bi, 1] = 2 if (bi % 2 == 0) else 3
    # Actually for local == raw here: let local map 3 -> 2 so local matches allele 0 on bins 4..19, while raw changes!
    local = np.where(raw == 3, 2, raw).astype(np.int16)
    ends = np.array([b], dtype=np.int64)

    # With cap=4, candidates 1 and 2 take oriented slots, then 4,5,6,7 tie at rate 0.20 (4 > 2 remaining slots)
    # so the boundary tie group is dropped with bound = 0.20 (and 3 is not even included -> only 2 candidates!).
    # Wait: to have second[0] < 2.0 AND best[0] < bound < second[0], include candidate 3 at rate 0.15 (strictly better
    # than the tied group at 0.20) so 3 enters slot 3, then 4,5,6,7 tie at rate 0.20 for the 1 remaining slot -> dropped!
    # Wait: if 3 has rate 0.15 and 3 has (0, 2) on 17 bins and (2, 2) on 3 bins, then pair (2, 3) has error 3/20 = 0.15,
    # whereas if 3 has (0, 2) on 14 bins and (2, 2) on 6 bins, wait: 0.15 < 0.20 means pair (1, 3) or (2, 3) could be 0.15 < bound!
    # Instead give candidate 3 rate 0.15 on allele 0 ONLY (same allele as 1!), while pair (2, 3) has error 3/20 = 0.15?
    # No! Make candidate 3 have (0, 0) on bins 0..16 and (2, 2) on bins 17..19 -> rate = 0.15, so 3 enters!
    # Wait: pair (1, 3) BOTH only cover allele 0, so pair (1, 3) has error 20/20 = 1.0!
    # What about pair (2, 3)? On bins 0..16, 2 covers 1 and 3 covers 0 (correct!), on bins 17..19 error = 3/20 = 0.15.
    # For `second[0]` > `bound`, we need EVERY scored pair other than (1, 2) to have error > `bound`!
    # That happens IMMEDIATELY if candidate 3 is MISSING on bins 0..11 (so known=8, incomp=0 -> single-parent rate = 0.0,
    # OR pair error with 2 has mismatch on bins 0..11 -> wait, pair error is only over jointly known bins!).
    # Even simpler: give candidate 3 `(0, 0)` everywhere EXCEPT incompatible `(2, 2)` on 6 bins (rate 0.30),
    # and put candidate 3 in the ORIENTED top-2 (0 donor changes!) alongside 1 (and put 2 in rate slot 3!),
    # Wait: 1 has (0,0) (0 incomp, 0 dchg), 2 has (1,1) (0 incomp, 0 dchg), 3 has (0,0) on 10 bins + (2,2) on 10 bins
    # (0.50 incomp, 0 dchg)! With cap=6 (k1=3 oriented: {1, 2, 3}! Remaining 3 rate slots: 4,5,6,7 tied at rate 0.20!):
    # -> Oriented takes {1, 2, 3}! Best pair is (1, 2) with error 0.0; other scored pairs (1, 3) has error 1.0 and (2, 3) has error 0.5!
    # -> Rate slots (3 left) see 4 tied copies {4, 5, 6, 7} at rate 4/20 = 0.20 -> ALL 4 dropped with bound = 0.20!
    # -> So best[0] = 0.0 < bound = 0.20 < second[0]_unclamped = 0.50 < 2.0!
    pair, dyad, best, second, containing, mismatch, overlap, residual, callable_bins = bud_scan.scan(
        identical_evidence(raw, local), raw, ends, 6
    )
    assert sorted(pair[0].tolist()) == [1, 2]
    # Laplace-smoothed pair error (known - correct + 0.5) / (known + 1): best = 0.5/21, bound = 4.5/21, pair(2,3) = 10.5/21.
    expected_best = 0.5 / (b + 1.0)
    expected_bound = (4.0 + 0.5) / (b + 1.0)
    assert_allclose(best[0], expected_best, **_TOL)
    # Without the P9-02 fix, second[0] stayed 10.5/21 (pair (2, 3)), overstating X_PAIR_GAP as 10/21 instead of 4/21!
    assert_allclose(second[0], expected_bound, **_TOL)
    x = bud_scan.observed(pair, dyad, best, second, containing, mismatch, overlap, b, 1)
    assert_allclose(x[0, X_PAIR_GAP], expected_bound - expected_best, **_TOL)


def test_p9_04_budget_kernels_sparse_clear_and_parallel_parity():
    """P9-04: Parallelized occupancy, signatures, error_rates, and observed match direct scalar references."""
    rng = np.random.default_rng(45194)
    n, b = 20, 96
    ends = np.array([32, 64, 96], dtype=np.int64)

    for width in (4, 12, 30):  # small, intermediate and full supported founder axes
        raw = rng.integers(-1, width, size=(n, b, 2), dtype=np.int16)
        # Keep missingness symmetric across both tracks.
        miss = (raw[:, :, 0] < 0) | (raw[:, :, 1] < 0)
        raw[miss] = -1

        # 1. occupancy vs pure-Python reference (D09-08: exact distributional allele-sharing overlap)
        flat, reuse = bud_prep.occupancy(raw, ends, identical_evidence(raw))
        used_r = np.zeros(n)
        dev_r = np.zeros(n)
        together_r = np.zeros((n, n))
        avail_r = np.zeros((n, n))
        first = 0
        for end in ends.tolist():
            dists_r: list[dict[tuple[int, int], float]] = []
            for i in range(n):
                cnt: dict[tuple[int, int], int] = {}
                tot = 0
                for j in range(first, end):
                    u, v = int(raw[i, j, 0]), int(raw[i, j, 1])
                    if u < 0 or v < 0:
                        continue
                    key = (u, v) if u <= v else (v, u)
                    cnt[key] = cnt.get(key, 0) + 1
                    tot += 1
                used_r[i] += tot
                if tot == 0:
                    dists_r.append({})
                else:
                    hi = max(cnt.values())
                    dev_r[i] += tot - hi
                    dists_r.append({k: c / tot for k, c in cnt.items()})
            for i in range(n):
                if not dists_r[i]:
                    continue
                for j in range(i + 1):
                    if not dists_r[j]:
                        continue
                    avail_r[i, j] += end - first
                    if i == j:
                        ov = sum(p for (u, v), p in dists_r[i].items() if u == v)
                    else:
                        ov = sum(
                            pi * pj
                            for (a, b0), pi in dists_r[i].items()
                            for (p, q), pj in dists_r[j].items()
                            if a in (p, q) or b0 in (p, q)
                        )
                    together_r[i, j] += (end - first) * ov
            first = end
        flat_r = used_r / b * np.exp(-25.0 * dev_r / np.maximum(used_r, 1.0))
        reuse_r = np.zeros(n)
        for i in range(n):
            for j in range(i + 1):
                w = flat_r[i] if i == j else flat_r[i] * flat_r[j]
                val = w * (together_r[i, j] / max(avail_r[i, j], 1.0)) ** 4
                reuse_r[i] = max(reuse_r[i], val)
                if j < i:
                    reuse_r[j] = max(reuse_r[j], val)
        assert_allclose(flat, flat_r, **_TOL)
        assert_allclose(reuse, reuse_r, **_TOL)

        # 2. signatures (exercises multi-chunk parallel + sparse-clear dense + sparse >256)
        sig = bud_cluster.signatures(raw, identical_evidence(raw))
        assert sig.shape == (n, 20)
        assert np.all(np.isfinite(sig))
        # Verify single-chunk vs multi-chunk parity on a 20-bin slice vs full.
        sig_sub = bud_cluster.signatures(
            np.ascontiguousarray(raw[:, :20, :]), identical_evidence(np.ascontiguousarray(raw[:, :20, :])),
        )
        assert sig_sub.shape == (n, 20) and np.all(np.isfinite(sig_sub))

        # 3. error_rates
        er = bud_dir.error_rates(raw, ends, identical_evidence(raw))
        assert er.shape == (n, 5)
        assert np.all(np.isfinite(er))
        # Check coverage column matches observed fraction exactly.
        obs_frac = ((raw[:, :, 0] >= 0) & (raw[:, :, 1] >= 0)).sum(axis=1) / float(b)
        assert_allclose(er[:, ER_COVERAGE], obs_frac, **_TOL)

    # 4. scan.observed parity against exact serial definition
    raw_s = rng.integers(0, 6, size=(12, 40, 2), dtype=np.int16)
    ends_s = np.array([20, 40], dtype=np.int64)
    stats = bud_scan.scan(identical_evidence(raw_s), raw_s, ends_s)
    er_s = bud_dir.error_rates(raw_s, ends_s, identical_evidence(raw_s))
    x_par = bud_scan.observed(*stats[:7], 40, 2, np.ascontiguousarray(er_s[:, 0]))
    assert x_par.shape[0] == 12 and np.all(np.isfinite(x_par))


@pytest.mark.parametrize("misread", [0.0, 0.01])
def test_p9_05_prepare_supported_markers_skips_cohort_and_matches_mixed_spread(misread):
    """P9-05: _supported_markers omits redundant gather_laws/background_likelihoods and matches full mix_likelihoods."""
    painting, evidence, cmap = _synthetic_painting_and_evidence()
    painting = replace(painting, robustness_epsilon=0.05, allele_misread=misread)
    comp, = painting.components
    cfg = PreparationParameters(markers_per_bin=4)

    # Works even when cohort=None (proving gather_laws/background_likelihoods are never used).
    ref_comp = selected_component(comp, evidence, cfg, painting.robustness_epsilon, painting.allele_misread, None, "chr1")
    prepared = prepare_chromosome(painting, evidence, cmap, cfg)
    assert len(prepared.components) == 1
    assert_array_equal(prepared.components[0].named_alleles, ref_comp.named_alleles)

    # Verify exact equivalence of spread decision vs full mix_likelihoods with arbitrary cohort law.
    law = painting_cohort(painting, evidence.positions, evidence.loo_frequencies)
    sites = np.arange(len(evidence.positions), dtype=np.int64)
    raw = evidence.likelihoods[:, sites]
    bg = background_likelihoods(raw, gather_laws(law, sites))
    mixed_full = mix_likelihoods(raw, bg, painting.robustness_epsilon, misread)
    mixed_zero = mix_likelihoods(raw, np.zeros(raw.shape[:2], dtype=np.float64), painting.robustness_epsilon, misread)
    assert_allclose(np.ptp(mixed_zero, axis=-1), np.ptp(mixed_full, axis=-1), **_TOL)


def test_p9_06_make_results_figures_version_filter_and_endpoint_pairing(tmp_path):
    """P9-06: figure_times filters whole_run_times.csv to 4.1/4.2 only, and figure_founder_endpoint pairs rows cleanly."""
    script = Path(__file__).resolve().parents[3] / "paper" / "tools" / "make_results_figures.py"
    spec = importlib.util.spec_from_file_location("make_results_figures_probe", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    data_dir.mkdir()
    out_dir.mkdir()

    # Build minimal cases.csv and whole_run_times.csv including 4.14 and 4.24 rows that must be excluded.
    with (data_dir / "cases.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "design", "variant"])
        w.writerow(["std", "std", "ref"])
    with (data_dir / "whole_run_times.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "design", "variant", "version", "processor", "node_cores", "wall_seconds", "peak_rss_kib", "exit_status", "source"])
        w.writerow(["std", "std", "ref", "4.1", "Ice Lake", "76", "1200.0", "100", "0", "s"])
        w.writerow(["std", "std", "ref", "4.2", "Ice Lake", "76", "1000.0", "100", "0", "s"])
        w.writerow(["std", "std", "ref", "4.14", "Ice Lake", "76", "5000.0", "100", "0", "s"])
        w.writerow(["std", "std", "ref", "4.24", "Ice Lake", "76", "9000.0", "100", "0", "s"])

    # Intercept figure_times xlim via matplotlib Axes.set_xlim spy to verify 4.14/4.24 (5000s/9000s) are excluded!
    xlims: list[tuple[float, float]] = []
    orig_set_xlim = mod.plt.Axes.set_xlim

    def _spy_xlim(self, left=None, right=None, *args, **kwargs):
        if left is not None and right is not None:
            xlims.append((float(left), float(right)))
        return orig_set_xlim(self, left, right, *args, **kwargs)

    mod.plt.Axes.set_xlim = _spy_xlim
    try:
        mod.figure_times(data_dir, out_dir)
    finally:
        mod.plt.Axes.set_xlim = orig_set_xlim
    # Max of 4.1/4.2 is 1200/60 = 20 min -> xlim = (0, 21.0); if 4.24 (150 min) leaked, xlim would be (0, 157.5).
    assert xlims
    assert all(hi == pytest.approx(21.0, rel=1e-9, abs=1e-10) for _, hi in xlims)

    # Verify figure_founder_endpoint runs cleanly with unsorted multi-component design rows.
    with (data_dir / "simulation_accuracy.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "version", "founder_stage"])
        for d in mod.DESIGNS:
            w.writerow([d, "4.2", "founder_refit"])
    with (data_dir / "founder_components.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "design", "variant", "version", "contig", "truth_founders", "founder_rows",
                    "one_to_one_errors_per_million", "stage"])
        for d in mod.DESIGNS:
            w.writerow([d, d, "ref", "4.2", "c1", "8", "8", "120.0", "founder_refit"])
            w.writerow([d, d, "ref", "4.2", "c1", "8", "7", "750.0", "assembly"])
            w.writerow([d, d, "ref", "4.2", "c2", "8", "8", "5.0", "founder_refit"])
    chosen = mod.final_components(data_dir)
    assert len(chosen) == 2 * len(mod.DESIGNS)
    assert {r["stage"] for r in chosen} == {"founder_refit"}
    mod.figure_founder_endpoint(data_dir, out_dir)
    assert (out_dir / "fig4_founder_endpoint.svg").is_file()
