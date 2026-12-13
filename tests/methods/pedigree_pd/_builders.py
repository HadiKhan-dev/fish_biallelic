"""Shared helpers for the live pedigree_pd method tests (budget release, slots, and views)."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from haplotype_reconstruction.contracts.pedigree import ChromosomeSummaryView
from haplotype_reconstruction.science.pedigree import budget, budget_release
from haplotype_reconstruction.science.pedigree.parameters import PedigreeParameters
from haplotype_reconstruction.science.pedigree.regimes import MaterialAxis


def fast_parameters(**groups) -> PedigreeParameters:
    """Default pedigree parameters with small Monte Carlo counts for fast unit fixtures."""
    base = PedigreeParameters()
    base = replace(
        base,
        order=replace(base.order, burn_in_sweeps=20, resample_sweeps=60, full_sweeps=500),
        resampling=replace(base.resampling, bootstrap_replicates=40),
    )
    return replace(base, **groups) if groups else base


def published_budget(morgans: float = 0.8, reverse: bool = False, second: tuple[int, ...] = ()):
    """All assertion types. The individual edge goes to phase even when the count is undetermined."""
    ids = ("a", "b", "x", "y", "z")
    kinds = np.array([1, -1, 0, 2, 3], dtype=np.int32)
    parents = np.array([[-1, -1], [-1, -1], [0, 1], [0, -1], [1, -1]], dtype=np.int32)
    risk = np.ones((5, 4))
    called = np.flatnonzero(kinds >= 0)
    risk[called, kinds[called]] = budget.RELEASE_ERROR / 4
    second_set = np.zeros((5, 5), dtype=np.bool_)
    second_set[4, list(second)] = True
    set_risk = np.ones(5)
    if second:
        set_risk[4] = budget.RELEASE_ERROR / 2
    claims = SimpleNamespace(kind=kinds, edges=parents, risks=risk, second_set=second_set, set_risk=set_risk)
    summary = (ChromosomeSummaryView("one", 1, 1, 6, None, morgans),)
    axis = MaterialAxis(("one",), (0.0,), (morgans,), morgans, round(morgans))
    params = replace(fast_parameters(), reverse_conventions=reverse)
    return budget_release.assemble(ids, summary, axis, None, params, claims, np.array([[12, 15, 13, 10, 11]]))
