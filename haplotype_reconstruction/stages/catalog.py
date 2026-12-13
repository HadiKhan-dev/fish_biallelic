"""Describe stage owners, published spellings and workflow membership as plain data."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    """Static ownership; task factories and codecs retain all executable policy."""

    tasks: str
    records: str | None
    product: str
    owners: tuple[str, ...] = ()
    kernel_roots: tuple[str, ...] = ()
    kernels: tuple[str, ...] = ()
    steps: tuple[str, ...] = ()
    prefix: str = ""
    status: bool = False
    panels: tuple[str, ...] = ()
    evaluation: tuple[str, ...] = ()


# Module paths keep catalog reads independent of scientific imports.
# Numerical roots scope compile waits; task owners retain the complete input/record identity and preload closure.
# Record prefixes and evaluation labels are serialized public spellings. Keeping them here preserves existing
# record keys and filenames while graph/task stage names stay unambiguous.
STAGES = {
    "init": Stage(
        "stages.init.tasks",
        None,
        "configuration/resolved",
        steps=("init",),
    ),
    "evidence": Stage(
        "stages.evidence.tasks",
        "stages.evidence.records",
        "evidence",
        owners=("stages.evidence.tasks",),
        kernel_roots=("science.evidence.run", "science.evidence.likelihoods", "science.shared.information"),
        kernels=("evidence", "shared.information"),
        steps=("evidence",),
        prefix="evidence",
        status=True,
    ),
    "observation_counts": Stage(
        "stages.observation.tasks", "stages.observation.records", "counts",
        owners=("stages.observation.tasks",),
        kernel_roots=("science.discovery.blocks", "science.shared.information"),
        kernels=("shared.information",),
        steps=("relatedness",), prefix="observation",
    ),
    "observation_fits": Stage(
        "stages.observation.tasks", "stages.observation.records", "fits",
        owners=("stages.observation.tasks",),
        kernel_roots=("science.observation.run", "science.evidence.likelihoods", "science.discovery.blocks"),
        kernels=("observation", "discovery", "shared.observation", "shared.emissions", "shared.information"),
        steps=("relatedness",), prefix="observation",
    ),
    "observation": Stage(
        "stages.observation.tasks", "stages.observation.records", "observation",
        owners=("stages.observation.tasks",),
        kernel_roots=("science.observation.estimate",),
        kernels=("observation",),
        steps=("relatedness",), prefix="observation",
    ),
    "relatedness": Stage(
        "stages.relatedness.tasks",
        "stages.relatedness.families_records",
        "families",
        owners=("stages.relatedness.families_task",),
        kernel_roots=("science.relatedness.run", "science.relatedness.rate", "science.evidence.likelihoods"),
        kernels=("relatedness", "shared.observation"),
        steps=("relatedness",),
        prefix="relatedness",
    ),
    "discovery": Stage(
        "stages.discovery.tasks",
        "stages.discovery.records",
        "discovery",
        owners=("stages.discovery.tasks",),
        kernel_roots=("science.discovery.run", "science.evidence.likelihoods", "science.discovery.blocks"),
        kernels=("discovery", "shared.observation", "shared.information"),
        steps=("reconstruct",),
        prefix="discovery",
        status=True,
        panels=("discovery",),
    ),
    "selection": Stage(
        "stages.selection.tasks",
        "stages.selection.records",
        "selected",
        owners=("stages.selection.tasks",),
        kernel_roots=(
            "science.selection.run",
            "science.assembly.run",
            "science.evidence.likelihoods",
            "contracts.painting",
            "science.selection.context_refit",
            "science.assembly.alleles",
            "science.shared.emissions",
        ),
        kernels=("selection", "assembly", "shared.emissions", "shared.observation"),
        steps=("reconstruct",),
        prefix="selection",
        status=True,
        panels=("local_selection_initial", "local_selection_l1", "local_selection_l2"),
    ),
    "assembly": Stage(
        "stages.assembly.tasks",
        "stages.assembly.records",
        "assembly",
        owners=("stages.assembly.tasks", "stages.assembly.final"),
        kernel_roots=(
            "stages.assembly.final",
            "science.assembly.kernel_inventory",
            "science.evidence.likelihoods",
            "contracts.painting",
            "science.painting",  # the tail exchange's read model (stages.assembly.tail_exchange)
            "science.shared.calibration",
        ),
        kernels=("assembly", "shared.emissions", "shared.observation", "shared.calibration", "painting"),
        steps=("reconstruct",),
        prefix="assembly",
        status=True,
        panels=("assembly_l1", "assembly_l2", "assembly_l3", "assembly_l4", "founder_refinement"),
    ),
    "calibration_read_setup": Stage(
        "stages.painting.calibration_tasks", "stages.painting.calibration_records", "read_setup",
        owners=("stages.painting.calibration_tasks",),
        kernel_roots=("science.painting", "science.evidence.likelihoods"), kernels=("painting",),
        steps=("calibrate",), prefix="painting/calibration",
    ),
    "calibration_reference": Stage(
        "stages.painting.calibration_tasks", "stages.painting.calibration_records", "reference",
        owners=("stages.painting.calibration_tasks",),
        kernel_roots=("science.painting", "science.evidence.likelihoods"), kernels=("painting",),
        steps=("calibrate",), prefix="painting/calibration",
    ),
    "calibration_outlier": Stage(
        "stages.painting.calibration_tasks", "stages.painting.calibration_records", "outlier",
        owners=("stages.painting.calibration_tasks",),
        kernel_roots=("science.painting", "science.evidence.likelihoods"), kernels=("painting",),
        steps=("calibrate",), prefix="painting/calibration",
    ),
    "calibration_divisor_fit": Stage(
        "stages.painting.calibration_tasks", "stages.painting.calibration_records", "divisor_fit",
        owners=("stages.painting.calibration_tasks",),
        kernel_roots=("science.painting", "science.evidence.likelihoods"), kernels=("painting",),
        prefix="painting/calibration/divisor_fit",
    ),
    "calibration_divisor": Stage(
        "stages.painting.calibration_tasks", "stages.painting.calibration_records", "divisor",
        owners=("stages.painting.calibration_tasks",),
        kernel_roots=("science.painting", "science.evidence.likelihoods"), kernels=("painting",),
        steps=("calibrate",), prefix="painting/calibration",
    ),
    "calibration": Stage(
        "stages.painting.calibration_tasks", "stages.painting.calibration_records", "calibration",
        owners=("stages.painting.calibration_tasks",),
        kernel_roots=("science.painting", "science.evidence.likelihoods"), kernels=("painting",),
        steps=("calibrate",), prefix="painting/calibration",
    ),
    "painting": Stage(
        "stages.painting.tasks",
        "stages.painting.records",
        "painting",
        owners=("stages.painting.tasks",),
        kernel_roots=("stages.painting.compute", "science.evidence.likelihoods", "science.painting.held_out"),
        kernels=("painting",),
        steps=("reconstruct",),
        prefix="painting",
        status=True,
        panels=("painting",),
    ),
    # 4.34: a contig's site allele-loss profile after its painting (reconstruct; the carriers are the fine painting's
    # leave-one-site-out carriers, painting.held_out), then the run's site-class fit (pedigree step), read by the
    # refit's histogram and moves and by every later stage (science.refit.miss)
    "miss_profile": Stage(
        "stages.refit.tasks",
        "stages.refit.records",
        "miss_profile",
        owners=("stages.refit.tasks",),
        kernel_roots=("science.refit.miss", "science.evidence.likelihoods"),
        kernels=("refit", "shared.observation"),
        steps=("reconstruct",),
        prefix="founder_refit",
    ),
    "miss_fit": Stage(
        "stages.refit.tasks",
        "stages.refit.records",
        "miss_fit",
        owners=("stages.refit.tasks",),
        kernel_roots=("science.refit.miss",),
        kernels=("refit",),
        steps=("pedigree",),
        prefix="founder_refit",
    ),
    # 4.21 A7 (N0run, frozen by gate G7'): a contig's gain histogram (after the run's site allele-loss fit, 4.34), the
    # run's class priors over every analysed contig, then the contigs' moves; all in the run-wide pedigree step
    "refit_histogram": Stage(
        "stages.refit.tasks",
        "stages.refit.records",
        "histogram",
        owners=("stages.refit.tasks",),
        kernel_roots=("science.refit.run", "science.evidence.likelihoods", "core.numerics"),
        kernels=("refit",),
        steps=("pedigree",),
        prefix="founder_refit",
    ),
    "refit_priors": Stage(
        "stages.refit.tasks",
        "stages.refit.records",
        "priors",
        owners=("stages.refit.tasks",),
        kernel_roots=("science.refit.run",),
        kernels=("refit",),
        steps=("pedigree",),
        prefix="founder_refit",
    ),
    # 4.22 QC A: per-library contamination. A contig's sufficient statistics after its painting (reconstruct), the
    # run's decision over every analysed contig (pedigree step), read by the repaint, the pedigree and family phase
    "contamination_cells": Stage(
        "stages.painting.contamination",
        "stages.painting.contamination_records",
        "cells",
        owners=("stages.painting.contamination",),
        kernel_roots=("science.painting.contamination",),
        kernels=("painting.contamination",),
        steps=("reconstruct",),
        prefix="painting",
    ),
    "contamination": Stage(
        "stages.painting.contamination",
        "stages.painting.contamination_records",
        "contamination",
        owners=("stages.painting.contamination",),
        kernel_roots=("science.painting.contamination",),
        kernels=("painting.contamination",),
        steps=("pedigree",),
        prefix="painting",
    ),
    "refit": Stage(
        "stages.refit.tasks",
        "stages.refit.records",
        "refit",
        owners=("stages.refit.tasks",),
        kernel_roots=("science.refit.run", "science.evidence.likelihoods", "core.numerics"),
        kernels=("refit", "shared.yield_loss"),
        steps=("pedigree",),
        prefix="founder_refit",
        status=True,
        panels=("founder_refit",),
    ),
    # 4.21 P (B1): the reference painting decoded again on the refit founders; the pedigree reads this one. The
    # refit keeps the original painting as its input: painting -> refit -> repaint -> pedigree, no cycle.
    "repaint": Stage(
        "stages.painting.repaint",
        "stages.painting.repaint",
        "refit_reference",
        owners=("stages.painting.repaint",),
        kernel_roots=("stages.painting.compute", "science.evidence.likelihoods"),
        kernels=("painting",),
        steps=("pedigree",),
        prefix="painting",
    ),
    "pedigree": Stage(
        "stages.pedigree.tasks",
        "stages.pedigree.records",
        "pedigree",
        owners=("stages.pedigree.prepare", "stages.pedigree.map_scale", "stages.pedigree.decision"),
        kernel_roots=("science.pedigree", "science.pedigree.budget", "science.painting", "science.evidence.likelihoods"),
        kernels=("pedigree", "painting", "shared.recombination"),
        steps=("pedigree",),
        prefix="pedigree",
        evaluation=("pedigree",),
    ),
    "phase": Stage(
        "stages.phase.tasks",
        "stages.phase.records",
        "phase",
        owners=("stages.phase.tasks",),
        kernel_roots=("science.phase", "science.painting", "science.evidence.likelihoods"),
        kernels=("phase", "painting", "shared.observation", "shared.recombination", "shared.yield_loss"),
        steps=("phase",),
        prefix="phase",
        status=True,
        evaluation=("family_phase",),
    ),
    "recombination": Stage(
        "stages.recombination.tasks",
        "stages.recombination.records",
        "recombination",
        owners=("stages.recombination.tasks",),
        kernel_roots=(
            "science.recombination",
            "science.evidence.likelihoods",
            "contracts.painting",
            "core.numerics",
            "contracts.likelihoods",
        ),
        kernels=("recombination", "shared.recombination"),
        steps=("phase", "recombination"),
        prefix="recombination",
        status=True,
        evaluation=("recombination",),
    ),
    "sites": Stage(
        "stages.sites.tasks",
        "stages.sites.records",
        "sites",
        owners=("stages.sites.tasks",),
        kernel_roots=("science.evidence.run", "engine.workers", "science.evidence.likelihoods"),
        kernels=("evidence", "shared.information"),
        steps=("phase",),
        prefix="sites",
    ),
    "release": Stage(
        "stages.release.tasks",
        "stages.release.records",
        "release",
        owners=("stages.release.tasks", "stages.release.compute"),
        kernel_roots=(
            "stages.release.compute",
            "science.painting",
            "science.evidence.likelihoods",
            "engine.workers",
        ),
        kernels=("discovery", "evidence", "painting", "refit", "selection"),
        steps=("phase",),
        prefix="release",
    ),
    "export": Stage(
        "stages.export.tasks",
        "stages.export.records",
        "export",
        owners=("stages.export.tasks", "outputs.export.task"),
        kernel_roots=("outputs.export.formatting", "engine.workers"),
        kernels=(),
        steps=("phase",),
        prefix="outputs/export",
    ),
    "report": Stage(
        "",
        None,
        "report",
        owners=("outputs.reports.tasks",),
        kernel_roots=(
            "outputs.reports.tasks",
            "science.painting",
            "science.evidence.likelihoods",
            "engine.workers",
        ),
        kernels=("discovery", "evidence", "painting", "pedigree", "refit", "selection", "shared.recombination"),
        steps=("report",),
    ),
}
