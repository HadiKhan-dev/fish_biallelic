"""Calibrate a contig's local panels where a consumer reads their posterior (science.shared.calibration).

One fit per contig and set of panels: every block's terms (its panel's MAP rows, the founder view's evidence on the
block mixed with the run's outlier rate and allele misread, as discovery reads it, the contig's unexplained-copy mass)
are pooled, the confidence map and failed-site share are fitted, and every panel's kept cells are mapped. The panels'
calls are not changed. The blocks' terms are computed in parallel on the caller's threads.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np


def calibrated_panels(
    store,
    manifest,
    contig: str,
    panels,
    founder_view,
    *,
    genetic_map=None,
    threads: int = 1,
    label: str = "",
):
    """(panels with calibrated alt_probability, CalibrationFit) for one contig's LocalPanels.

    founder_view: the contig's founder-view ContigEvidence (ContigEvidence.founder_view()); genetic_map: the contig's
    working ChromosomeGeneticMap so wide blocks run Option 4B switch-aware calibration; threads: the CPUs the
    caller may use for the blocks' terms. Each panel's positions must match its slice of founder_view (raises
    otherwise)."""
    from ...contracts.likelihoods import gather_likelihoods
    from ...contracts.observations import dense_observed
    from ...core.errors import InvariantError
    from ...core.ties import BlockQuanta
    from ...engine.cpu import CpuBudget
    from ...science.discovery.run import block_evidence
    from ...science.shared.calibration import block_terms, calibrate_rows, fit_calibration, pooled_terms
    from ...science.shared.misfit import cohort_law
    from ...science.shared.observation import background_likelihoods, mix_likelihoods
    from ..discovery import records as discovery_records
    from ..observation import records as observation_records

    observation = observation_records.load(store, manifest)
    epsilon, misread = float(observation["outlier_rate_blocks"]), float(observation["allele_misread"])
    mass = float(discovery_records.copy_mass(store, manifest, contig).mass)
    tie = float(BlockQuanta.floors().cell)
    panels = tuple(panels)

    def terms(panel):
        start = int(panel.site_start)
        evidence = block_evidence(founder_view, int(panel.block), span=(start, start + len(panel.positions)))
        if not np.array_equal(np.asarray(evidence.positions), np.asarray(panel.positions)):
            raise InvariantError(f"{contig}: block {panel.block}: the panel's sites are not its block's")
        kept = np.asarray(panel.kept, dtype=bool)
        likelihoods = evidence.likelihoods
        if not isinstance(likelihoods, np.ndarray):
            likelihoods = gather_likelihoods(likelihoods, slice(None))
        likelihoods = np.ascontiguousarray(np.asarray(likelihoods, dtype=np.float64)[:, kept])
        observed = np.asarray(dense_observed(evidence.observed), dtype=bool)[:, kept]
        cohort = cohort_law(None if evidence.cohort is None else np.asarray(evidence.cohort)[:, kept],
                            observed.shape)
        if epsilon > 0.0 or misread > 0.0:
            likelihoods = mix_likelihoods(likelihoods, background_likelihoods(likelihoods, cohort), epsilon, misread)
        return block_terms(
            likelihoods,
            observed,
            cohort,
            np.asarray(panel.alt_probability)[:, kept],
            mass,
            tie,
            positions=np.asarray(panel.positions, dtype=np.int64)[kept],
            genetic_map=genetic_map,
        )

    blocks = CpuBudget.fixed(max(1, int(threads))).thread_map(terms, panels, label=f"calibration{label}")
    fit = fit_calibration(*pooled_terms(blocks))
    calibrated = tuple(
        replace(panel, alt_probability=calibrate_rows(panel.alt_probability, panel.kept, block, fit))
        for panel, block in zip(panels, blocks)
    )
    return calibrated, fit
