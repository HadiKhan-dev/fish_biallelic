"""Unit tests for stages.inputs.calibration.calibrated_panels wiring (Wave 3B-B audit item #1).

Verifies that:
1. ``calibrated_panels`` slices ``founder_view`` by each panel's own ``(panel.site_start, panel.site_start + len(panel.positions))``
   span rather than ``founder_view.block_spans[panel.block]`` (essential once H1/H2 discovery blocks decouple from
   legacy evidence spans).
2. Mismatched panel positions still raise ``InvariantError``.
3. ``calibrated_panels`` forwards ``positions=panel.positions[kept]`` and ``genetic_map`` into
   ``science.shared.calibration.block_terms`` so Option 4B switch-aware calibration is live on wide blocks.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.evidence import ContigEvidence
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import LocalPanel
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.stages.inputs.calibration import calibrated_panels


def _synthetic_wide_contig(seed: int = 44031, *, n_samples: int = 48, n_sites: int = 120, k_founders: int = 3):
    """Build a synthetic contig with wide blocks where half the samples recombine mid-block."""
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, 2, size=(k_founders, n_sites), dtype=np.int8)
    for j in range(0, n_sites, 4):
        truth[0, j] = 0
        truth[1, j] = 1
        truth[2, j] = (j // 4) % 2

    # Site 0..n_sites-1 spaced every 100 kb -> 10 cM per 60-site block at 1.67 cM/Mb.
    positions = (np.arange(n_sites, dtype=np.int64) + 1) * 100_000
    # Mark every 10th site as non-discovery to verify `kept` masking on `positions[kept]`.
    discovery_sites = np.ones(n_sites, dtype=bool)
    discovery_sites[5::10] = False

    # Construct two custom H2-style panels [10, 65) and [65, 115) independent of any fixed site width.
    panel_spans = [(10, 65), (65, 115)]
    likelihoods = np.empty((n_samples, n_sites, 3), dtype=np.float64)
    error = 0.005
    alt_share = np.array([error, 0.5, 1.0 - error])
    for s in range(n_samples):
        fa = s % k_founders
        fb_left = (s + 1) % k_founders
        fb_right = (s + 2) % k_founders
        # Half of samples switch right in the middle of each panel span.
        b_row = np.full(n_sites, fb_left, dtype=np.int64)
        if s % 2 == 1:
            for lo, hi in panel_spans:
                mid = (lo + hi) // 2
                b_row[mid:hi] = fb_right
        dosage = truth[fa].astype(np.int64) + truth[b_row, np.arange(n_sites)].astype(np.int64)
        depth = 10
        alt = rng.binomial(depth, alt_share[dosage])
        gl = (alt_share[None, :] ** alt[:, None]) * ((1.0 - alt_share[None, :]) ** (depth - alt)[:, None])
        gl /= gl.sum(axis=1, keepdims=True)
        likelihoods[s] = gl

    observed = np.ones((n_samples, n_sites), dtype=bool)
    cohort = np.full((n_samples, n_sites, 2), 0.25, dtype=np.float32)
    evidence = ContigEvidence(
        payload_identity="test-calibrated-panels",
        contig="chr1",
        sample_ids=tuple(f"s{i:02d}" for i in range(n_samples)),
        positions=positions,
        counts=np.zeros((n_samples, n_sites, 2), dtype=np.int32),
        likelihoods=likelihoods,
        observed=observed,
        discovery_sites=discovery_sites,
        founder_excluded=np.zeros(n_samples, dtype=bool),
        site_information=np.where(discovery_sites, 0.5, 0.0).astype(np.float64),
        cohort_frequencies=np.full((n_sites, 3), [0.25, 0.5, 0.25], dtype=np.float64),
        loo_frequencies=cohort,
    )

    panels = []
    for block_idx, (lo, hi) in enumerate(panel_spans):
        kept = discovery_sites[lo:hi].copy()
        alt_prob = np.where(truth[:, lo:hi] == 1, 0.999, 0.001).astype(np.float64)
        alt_prob[:, ~kept] = 0.5
        calls = np.where(kept[None, :], truth[:, lo:hi], -1).astype(np.int8)
        panels.append(
            LocalPanel(
                block=block_idx,
                site_start=lo,
                positions=positions[lo:hi].copy(),
                kept=kept,
                calls=calls,
                alt_probability=alt_prob,
                support=np.where(kept[None, :], 10.0, 0.0),
                has_depth=np.ones(n_samples, dtype=bool),
                unknown_slots=np.zeros(n_samples, dtype=np.int8),
                unknown_mass=0.0,
            )
        )
    return evidence, tuple(panels)


def test_calibrated_panels_uses_panel_span_and_wires_genetic_map(monkeypatch):
    from haplotype_reconstruction.science.shared import calibration as shared_cal
    from haplotype_reconstruction.stages.discovery import records as discovery_records
    from haplotype_reconstruction.stages.observation import records as observation_records

    evidence, panels = _synthetic_wide_contig()
    founder_view = evidence.founder_view()
    gmap = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=2.0)  # 0.2 cM between adjacent sites -> multi-bin

    monkeypatch.setattr(
        observation_records,
        "load",
        lambda store, manifest: {"outlier_rate_blocks": 1e-4, "allele_misread": 0.0},
    )
    monkeypatch.setattr(
        discovery_records,
        "copy_mass",
        lambda store, manifest, contig: SimpleNamespace(mass=0.01),
    )

    seen_calls: dict[int, tuple[np.ndarray, object]] = {}
    real_block_terms = shared_cal.block_terms

    def spy_block_terms(*args, **kwargs):
        pos_arg = kwargs.get("positions")
        if pos_arg is not None and len(pos_arg):
            seen_calls[int(pos_arg[0])] = (np.asarray(pos_arg, dtype=np.int64).copy(), kwargs.get("genetic_map"))
        return real_block_terms(*args, **kwargs)

    monkeypatch.setattr(shared_cal, "block_terms", spy_block_terms)

    # Panel spans [10, 65) and [65, 115) intentionally differ from evidence.block_spans [[0, 40], [40, 80], [80, 120]].
    calibrated_sw, fit_sw = calibrated_panels(
        store=None, manifest={}, contig="chr1", panels=panels, founder_view=founder_view, genetic_map=gmap, threads=2
    )
    assert len(calibrated_sw) == len(panels)
    assert len(seen_calls) == len(panels)
    for panel in panels:
        expected_pos = np.asarray(panel.positions, dtype=np.int64)[panel.kept]
        pos_arg, map_arg = seen_calls[int(expected_pos[0])]
        assert np.array_equal(pos_arg, expected_pos)
        assert map_arg is gmap

    # Compare switch-aware calibration (genetic_map=gmap) against legacy whole-block calibration (genetic_map=None):
    # without the genetic map, the 24 mid-block recombinant samples drop one homologue into the unexplained-copy
    # state (losing >30% of carrier observations), whereas switch-aware calibration tracks every crossover and
    # recovers >98% of 2 * N * L_kept held-out carrier observations (only withholding ~1% exact crossover-boundary
    # bin ties where switching before vs after an identical-row bin scores identically under symmetric tie-band meet).
    _, fit_flat = calibrated_panels(
        store=None, manifest={}, contig="chr1", panels=panels, founder_view=founder_view, genetic_map=None, threads=2
    )
    kept_total = sum(int(panel.kept.sum()) for panel in panels)
    expected_carriers = 2 * len(evidence.sample_ids) * kept_total
    assert fit_sw.carriers >= 0.98 * float(expected_carriers)
    assert fit_sw.carriers <= float(expected_carriers)
    assert fit_flat.carriers < 0.75 * fit_sw.carriers
    assert fit_sw.failure_rate < 1e-6

    # Released calls and non-kept sites are never modified by calibration.
    for orig, cal in zip(panels, calibrated_sw, strict=True):
        assert np.array_equal(cal.calls, orig.calls)
        assert np.array_equal(cal.alt_probability[:, ~orig.kept], orig.alt_probability[:, ~orig.kept])

    # A panel whose positions do not match founder_view at [site_start, site_start + L) still raises InvariantError.
    bad_positions = panels[0].positions.copy()
    bad_positions[0] += 1
    bad_panel = LocalPanel(
        block=panels[0].block,
        site_start=panels[0].site_start,
        positions=bad_positions,
        kept=panels[0].kept,
        calls=panels[0].calls,
        alt_probability=panels[0].alt_probability,
        support=panels[0].support,
        has_depth=panels[0].has_depth,
        unknown_slots=panels[0].unknown_slots,
        unknown_mass=panels[0].unknown_mass,
    )
    with pytest.raises(InvariantError, match="sites are not its block's"):
        calibrated_panels(
            store=None, manifest={}, contig="chr1", panels=(bad_panel,), founder_view=founder_view, genetic_map=gmap
        )
