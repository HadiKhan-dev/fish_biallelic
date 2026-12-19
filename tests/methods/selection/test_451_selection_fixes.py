"""v4.51.0 regression tests for science/selection fixes (BH02-04)."""

from __future__ import annotations

import numpy as np

from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.selection import bank
from haplotype_reconstruction.science.selection.parameters import CandidateBankParameters


def test_bh02_04_save_trimmed_release_retains_converged_endpoints_for_duplicate_sources(monkeypatch):
    """BH02-04: when _FULL_SOLUTION_CACHE_BYTES trims a converged endpoint of a source whose signature appears
    again later in sources (and starts_by_key overflows), _save_trimmed_release keeps its release so no KeyError
    is raised when the duplicate source resurfaces the trimmed endpoint."""
    n_samples, n_sites = 12, 8
    # True founders: all-0 and all-1.
    gl = np.empty((n_samples, n_sites, 3), dtype=np.float64)
    gl[:6] = np.array([0.98, 0.015, 0.005])
    gl[6:] = np.array([0.005, 0.015, 0.98])
    obs = np.ones((n_samples, n_sites), dtype=np.bool_)

    # Source 0 is noisy and converges to a DIFFERENT endpoint ([0..0], [1..1]) than its raw rows.
    src_noisy = np.array([[0, 0, 0, 0, 1, 0, 0, 0], [1, 1, 1, 1, 0, 1, 1, 1]], dtype=np.int64)
    # Distinct intermediate proposals push starts_by_key past BANK_TIE_SET_CAP (monkeypatched to 1)
    # and force _trim_scored (monkeypatched _FULL_SOLUTION_CACHE_BYTES = 0) to trim src_noisy's converged endpoint.
    # A duplicate of src_noisy at the end resurfaces its trimmed converged endpoint via endpoint_keys[sig].
    alt1 = np.array([[0, 1, 0, 1, 0, 1, 0, 1]], dtype=np.int64)
    alt2 = np.array([[1, 0, 1, 0, 1, 0, 1, 0]], dtype=np.int64)
    monkeypatch.setattr(bank, "_FULL_SOLUTION_CACHE_BYTES", 0)
    monkeypatch.setattr(bank, "BANK_TIE_SET_CAP", 1)

    starts, rows, summary = bank.candidate_bank(
        gl,
        obs,
        src_noisy,
        (alt1, alt2, src_noisy.copy()),
        DiscoveryParameters(),
        CandidateBankParameters(),
        reverse=False,
        bin_reset=1e-4,
        unknown_mass=0.01,
    )
    assert summary is not None
    assert len(starts) >= 1
    assert summary.starts == len(starts)
    assert len(rows) >= 1
