"""v4.53.0 Tier-3A Discontinuity Smoothing tests for selection (G2: D04-22)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import selection_ls_builders as B
from haplotype_reconstruction.core.ties import BlockQuanta
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.selection import bank
from haplotype_reconstruction.science.selection.parameters import CandidateBankParameters


@pytest.mark.method_unit("ls19")
def test_d04_22_race_progressive_halving_retains_late_converging_winner(monkeypatch):
    """Two-stage progressive halving (3 -> 9 iters) keeps a late-converging global optimum that
    ranks outside top-keep at 3 iterations but wins cleanly by 9 iterations."""
    rng = np.random.default_rng(45322)
    n_starts = 48
    keep = 16
    starts = [B.distinct_rows(rng, 2, 12) for _ in range(n_starts)]
    keys = [st.astype(np.int8).tobytes() for st in starts]
    seen_iters: list[tuple[int, int]] = []

    def fake_fit(_ws, cur_starts, n_iters, with_families=True, omissions=None):
        seen_iters.append((len(cur_starts), int(n_iters)))
        sols = [SimpleNamespace(key=st.astype(np.int8).tobytes(), n_iters=int(n_iters)) for st in cur_starts]
        return sols, [], [(s.key,) for s in sols]

    # Candidate 20 starts at rank 21 at 3 iters (would be dropped by single-stage keep=16!)
    # but sits inside the top half (24/48) so Stage 1 preserves it and Stage 2 (9 iters) ranks it #1!
    key_idx = {k: i for i, k in enumerate(keys)}

    def score_fn(entry):
        idx = key_idx[entry.solution.key]
        if idx == 20:
            return -20.0 if entry.solution.n_iters <= bank.RACE_PROBE_ITERATIONS else -1.0
        return -10.0 - 0.5 * idx

    monkeypatch.setattr(bank, "fit_panels", fake_fit)
    ws = SimpleNamespace(quanta=BlockQuanta.floors())
    kept = bank._race(ws, starts, score_fn, keep=keep, quantum=ws.quanta.nll, reverse=False)
    kept_keys = {st.astype(np.int8).tobytes() for st in kept}
    assert len(seen_iters) == 2
    assert seen_iters[0] == (48, bank.RACE_PROBE_ITERATIONS)
    assert seen_iters[1][1] == 3 * bank.RACE_PROBE_ITERATIONS
    assert keys[20] in kept_keys


@pytest.mark.method_unit("ls19")
def test_d04_22_race_unscored_backstop_uses_calibrated_nll_proxy_not_neg_inf(monkeypatch):
    """When score_backstop binds during racing, unscored probes receive calibrated -nll+offset scores
    instead of collapsing to -np.inf."""
    rng = np.random.default_rng(45323)
    founders = B.distinct_rows(rng, 3, 16)
    sim = B.simulate_block(rng, founders=founders, copies=rng.integers(0, 3, (12, 2)), depth=4.0)
    # Build > race_min_starts(3) = 24 proposal panels with tiny score_backstop so racing hits the backstop.
    proposals = tuple(B.distinct_rows(rng, 3, 16) for _ in range(12))
    bank_cfg = CandidateBankParameters(
        score_backstop_base=8,
        score_backstop_per_founder=0,
        start_backstop_base=64,
        start_backstop_per_founder=0,
    )
    disc_cfg = DiscoveryParameters()
    orig_race = bank._race
    observed_scores: list[float] = []

    def spy_race(ws, starts, selection_score, **kwargs):
        def wrapped_score(entry):
            val = float(selection_score(entry))
            observed_scores.append(val)
            return val

        return orig_race(ws, starts, wrapped_score, **kwargs)

    monkeypatch.setattr(bank, "_race", spy_race)
    chosen, _starts, summary = bank._bank_search(
        sim["gl"],
        sim["observed"],
        founders,
        proposals,
        disc_cfg,
        bank_cfg,
        reverse=False,
        bin_reset=0.001,
        intervals=B.intervals(rng, 16),
        unknown_mass=0.01,
    )
    assert len(chosen) >= 1
    assert all(np.isfinite(sol.nll) for sol in chosen)
    assert len(observed_scores) > 0
    assert all(np.isfinite(v) for v in observed_scores)
    assert summary.budget_bound is True


@pytest.mark.method_unit("ls19")
def test_race_quota_changes_one_at_a_time_and_keeps_a_common_final_depth(monkeypatch):
    for k in (2, 8, 9, 20, 30):
        counts = np.arange(1, 4 * bank.race_min_starts(k))
        target = np.array([bank._race_target(k, int(n)) for n in counts])
        assert np.all(np.abs(np.diff(target)) <= 1)
        assert target[bank.race_min_starts(k)] == bank.race_min_starts(k)
        assert target[-1] == bank.race_keep(k)
    seen = []

    def fit(ws, starts, n_iters, **kwargs):
        seen.append(n_iters)
        sols = [SimpleNamespace(key=x.tobytes()) for x in starts]
        return sols, [], [(s.key,) for s in sols]

    monkeypatch.setattr(bank, "fit_panels", fit)
    for count in (31, 32, 33, 34):
        starts = [np.array([[i]], np.int8) for i in range(count)]
        bank._race(SimpleNamespace(quanta=BlockQuanta.floors()), starts, lambda e: -e.solution.key[0], keep=16)
        assert seen[-1] == 3 * bank.RACE_PROBE_ITERATIONS
