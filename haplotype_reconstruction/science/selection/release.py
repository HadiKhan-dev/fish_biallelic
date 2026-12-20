"""Release selected founder alleles using direct support and context witness evidence.

Owns LS21-LS22: conditional one-bit probability, favourable-carrier support,
context witness rescue and the assembly-facing LocalPanel. Must not fit a panel,
read records, schedule work or inspect process state.
Method: docs/methods/selection.md#ls21.
Probability must pass min_call_probability; support is the maximum of carrier
count and mass. A matching context founder's actually released witness can
rescue insufficient direct support. Completion-filled calls are never witnesses.
Unknown-copy summaries preserve the no-depth slot and unknown_count_band policy.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.special import expit

from ...contracts.panels import LocalPanel, unknown_copy_mass
from ...contracts.selection import PathFit, PathRelease
from ...core.ties import TieCounter, census, census_enabled
from .diagnostics import CensusSink
from .objective import ContextFounders
from .parameters import FAVOURABLE_CENSUS_WINDOW, UNKNOWN_CENSUS_WINDOW, PathReleaseParameters
from ..shared.copying_model import PreparedBlock, release_statistics
from ..shared.misfit import row_code

__all__ = ["context_witnessed", "context_witness_weight", "release", "release_with_witness", "local_panel"]

# Smooth C^1 supermajority witness-credit ramp: ties (<= 0.5) contribute 0 credit while unambiguous
# exact/dominant matches (>= 0.95, covering multi-founder exact matches with small off-diagonal
# Boltzmann tails) contribute full 1.0 credit so direct_sup == 0 rescues cleanly (M1 / D04-29, D04-53).
_WITNESS_CREDIT_LO = 0.5
_WITNESS_CREDIT_HI = 0.95


def _witness_rescue_credit(w_wit: np.ndarray) -> np.ndarray:
    """Map continuous witness weight in [0, 1] via C^1 Hermite ramp on [0.5, 0.95] to rescue credit in [0, 1]."""
    u = np.clip((np.asarray(w_wit, dtype=np.float64) - _WITNESS_CREDIT_LO) / (_WITNESS_CREDIT_HI - _WITNESS_CREDIT_LO), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _exact_match_ceiling(
    row_codes: np.ndarray,
    *,
    temperature: float = 0.5,
) -> np.ndarray:
    """Exact O(1) 1-on-1 partial-Sinkhorn ceiling ``1 - 2 / (1 + sqrt(1 + 4 exp(log_k)))`` per row (M1a).

    Uses shift-safe factorizations for both ``log_k >= 0`` (via ``exp(-0.5 * log_k)``) and
    ``log_k < 0`` (via rationalized ``4 * exp(log_k) / (1 + sqrt(1 + 4 * exp(log_k)))^2``)
    so there is neither overflow at large ``L`` nor cancellation at negative ``log_k``.
    """
    tau = max(float(temperature), 1e-6)
    log_k = np.asarray(row_codes, dtype=np.float64) / tau
    pos = log_k >= 0.0
    z = np.exp(np.where(pos, -0.5 * log_k, 0.0))
    p_pos = 1.0 - (2.0 * z) / (z + np.sqrt(z * z + 4.0))
    w = np.exp(np.where(pos, 0.0, log_k))
    s = 1.0 + np.sqrt(1.0 + 4.0 * w)
    p_neg = (4.0 * w) / (s * s)
    return np.where(pos, p_pos, p_neg)


def context_witness_weight(
    panel: np.ndarray,
    context: ContextFounders,
    witness: np.ndarray,
    *,
    temperature: float = 0.5,
) -> np.ndarray:
    """float64[K, L]: smooth entropic context-witness support weight in [0, 1] per panel cell (D04-29, D04-53).

    Aggregates partial-Sinkhorn claimer probabilities ``P[f, r]`` over context founders whose called
    allele matches ``panel[r, l]`` and was released by the context refit (``witness``), normalized
    against ``max(P_exact(0, row_code, temperature), sum_f P[f, r])`` so 1-on-1 exact matches achieve
    ``1.0`` continuously at every block length ``L``, 50/50 tied disagreeing claimers stay at exact
    ``0.5``, and unclaimed rows remain scaled by their Sinkhorn claim mass. Strictly equivariant
    under row permutation, founder permutation, 0/1 REF/ALT swap, and chromosome mirror.
    """
    panel = np.asarray(panel, dtype=np.int64)
    k, length = panel.shape
    out = np.zeros((k, length), dtype=np.float64)
    if k == 0 or length == 0 or not len(context):
        return out
    p_mat = context.soft_claimer_weights(panel, temperature=temperature)
    p_exact = _exact_match_ceiling(row_code(panel, context.site_frequency), temperature=temperature)
    wit = np.asarray(witness, dtype=np.bool_)
    f_wit = np.empty((len(context), length), dtype=np.bool_)
    for f in range(len(context)):
        f_wit[f] = wit[context.members[f]].any(axis=0)
    for r in range(k):
        pr = p_mat[:, r]
        active_f = np.flatnonzero(pr > 1e-15)
        if active_f.size == 0:
            continue
        agree = (context.founders[active_f] == panel[r : r + 1]) & f_wit[active_f]
        denom = max(float(p_exact[r]), float(pr.sum()), 1e-15)
        out[r] = np.clip((pr[active_f] @ agree.astype(np.float64)) / denom, 0.0, 1.0)
    return out


def context_witnessed(panel: np.ndarray, context: ContextFounders, witness: np.ndarray) -> np.ndarray:
    """bool[K, L]: cells whose allele equals the call of every context founder claiming the row across all
    equal-cost shortest-description matchings (requiring the row to be claimed in every optimal matching),
    where the context refit released that call for at least one input founder merged into each such claimer
    (``witness``: one row per assembled founder, aligned with the founders ``context`` was built from)."""
    panel = np.asarray(panel, dtype=np.int64)
    out = np.zeros(panel.shape, dtype=np.bool_)
    always_claimed, claimers = context.optimal_claimers(panel)
    for row, founders in enumerate(claimers):
        if not always_claimed[row] or not founders:
            continue
        agreed = np.ones(panel.shape[1], dtype=np.bool_)
        for founder in founders:
            agreed &= (panel[row] == context.founders[founder]) & witness[context.members[founder]].any(axis=0)
        out[row] = agreed
    return out


def release(
    fit: PathFit,
    prepared: PreparedBlock,
    config: PathReleaseParameters,
    ties: TieCounter | None = None,
    census_key: str | None = None,
    context: ContextFounders | None = None,
    witness: np.ndarray | None = None,
    *,
    census_sink: CensusSink | None = None,
) -> PathRelease:
    """The PathRelease of a selected fit. ``ties`` (core.ties.TieCounter) counts the favourable band
    and the unknown-count band (one decision per release each; inside: some observed carrier cell's
    gain in the favourable band, some observed site's count lowered by the unknown-count band);
    ``census_key`` records the carrier cells' gains within FAVOURABLE_CENSUS_WINDOW of zero and the
    samples' smallest count gaps within UNKNOWN_CENSUS_WINDOW when the census is on. ``context``
    (objective.ContextFounders) and ``witness`` (the context refit's released mask per assembled founder) enable
    the context-witness rescue of the module docstring."""
    collect = census_key is not None and census_enabled(sink=census_sink)
    statistics = release_statistics(
        fit.panel, fit.frequencies, prepared, config.favourable_margin, config.unknown_count_band, keep_gains=collect
    )
    if ties is not None:
        # One decision per release; inside the tie when some observed carrier cell's gain lies in the
        # band (their number is PathRelease.favourable_band_cells).
        ties.note("ls.favourable.band", inside_tie=statistics["band_cells"] > 0)
        ties.note("ls.unknown.band", inside_tie=statistics["unknown_band_sites"] > 0)
    if collect:
        gains = statistics["sample_gains"]
        for sample, founder, site in np.argwhere(np.abs(gains) <= FAVOURABLE_CENSUS_WINDOW):
            census(
                "ls.favourable.band",
                f"{census_key}/n{sample}/a{founder}/s{site}",
                (0.0, float(gains[sample, founder, site])),
                sink=census_sink,
            )
        for sample in np.flatnonzero(statistics["unknown_gaps"] <= UNKNOWN_CENSUS_WINDOW):
            census(
                "ls.unknown.band",
                f"{census_key}/n{sample}",
                (0.0, float(statistics["unknown_gaps"][sample])),
                sink=census_sink,
            )
    probability = expit(-statistics["conditional_flip_gains"])
    supporters = statistics["supporters"]
    direct_sup = statistics["direct_support"]
    confident = (probability >= config.min_call_probability) & (direct_sup >= config.min_supporters)
    context_cells = 0
    need = (probability >= config.min_call_probability) & ~confident
    if need.any() and context is not None and witness is not None and len(context):
        # Smooth continuous combination of direct support and soft entropic witness credit (D04-29, D04-53).
        w_credit = _witness_rescue_credit(context_witness_weight(fit.panel, context, witness))
        eff_sup = direct_sup + w_credit * float(config.min_supporters)
        rescue = (eff_sup >= float(config.min_supporters) - 1e-12) & (w_credit > 0.0) & need
        context_cells = int(rescue.sum())
        confident |= rescue
    occupancy = statistics["occupancy"]
    has_depth = statistics["has_depth"]
    slots = statistics["unknown_slots"]
    return PathRelease(
        calls=np.where(confident, fit.panel, -1).astype(np.int8),
        probability=probability,
        supporters=supporters,
        unknown_copy_fraction=float(occupancy[-1].sum()) / float(occupancy.sum()),
        has_depth=has_depth,
        unknown_slots=slots,
        unknown_mass=unknown_copy_mass(slots, has_depth),
        favourable_band_cells=int(statistics["band_cells"]),
        context_cells=context_cells,
        direct_support=direct_sup,
    )


def release_with_witness(
    fit: PathFit,
    base: PathRelease,
    config: PathReleaseParameters,
    context: ContextFounders | None = None,
    witness: np.ndarray | None = None,
) -> PathRelease:
    """Apply entropic context-witness rescue onto a direct (context_cells == 0) PathRelease without
    recomputing the O(N*L*K^2) release E-step. Returns ``base`` unchanged when no cell is rescued (D04-29, D04-53)."""
    if context is None or witness is None or not len(context):
        return base
    need = (base.probability >= config.min_call_probability) & (base.calls < 0)
    if not need.any():
        return base
    w_credit = _witness_rescue_credit(context_witness_weight(fit.panel, context, witness))
    direct_sup = base.supporters if base.direct_support is None else base.direct_support
    eff_sup = direct_sup + w_credit * float(config.min_supporters)
    rescue = (eff_sup >= float(config.min_supporters) - 1e-12) & (w_credit > 0.0) & need
    context_cells = int(rescue.sum())
    if context_cells == 0:
        return base
    return replace(
        base,
        calls=np.where(rescue, fit.panel, base.calls).astype(np.int8),
        context_cells=context_cells,
    )


def local_panel(
    block: int, site_start: int, positions: np.ndarray, kept: np.ndarray, fit: PathFit, path_release: PathRelease
) -> LocalPanel:
    """The LocalPanel of a selected fit: released calls, the fit's allele probabilities and the
    favourable carrier counts at the discovery sites; -1 / 0.5 / 0 elsewhere."""
    k = len(fit.panel)
    length = len(positions)
    calls = np.full((k, length), -1, dtype=np.int8)
    calls[:, kept] = path_release.calls
    alt_probability = np.full((k, length), 0.5)
    alt_probability[:, kept] = fit.allele_probability
    support = np.zeros((k, length))
    support[:, kept] = path_release.supporters
    return LocalPanel(
        block=int(block),
        site_start=int(site_start),
        positions=np.ascontiguousarray(positions, dtype=np.int64),
        kept=np.ascontiguousarray(kept, dtype=np.bool_),
        calls=calls,
        alt_probability=alt_probability,
        support=support,
        has_depth=path_release.has_depth,
        unknown_slots=path_release.unknown_slots,
        unknown_mass=path_release.unknown_mass,
    )
