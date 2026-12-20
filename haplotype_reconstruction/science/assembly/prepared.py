"""The prepared panels that assembly starts from: local selection's panels, read from their posterior at the release
level without the supporter rule, with graded likelihoods around that level.

Local selection releases an allele when its posterior reaches the release level (PathReleaseParameters.
min_call_probability) AND enough carriers support it (min_supporters, or a context witness). Assembly reads each
allele of a local panel from the posterior local selection stored (LocalPanel.alt_probability, the fitted path model's
one-bit conditional posterior) at the same level, and the supporter rule is not applied (``read_alleles``): ALT when
P(ALT) reaches the level, REF when P(REF) does, unknown otherwise. The level is the release's own declared setting,
passed in; nothing is declared here.

Why the supporter rule is left out of what assembly reads: a cell with a confident posterior and a single carrier is
informative for linking, and treating it as unknown costs links where few samples carry a founder. On known truth
(the 236 wrong-link events of 30 simulated designs) the refinement objective prefers the repair of 14 events with the
released calls and of 44 with perfect alleles; of the 30 events that only perfect alleles turn, 15 turn when the
withheld cells alone are filled. Reading the withheld cells whose posterior reaches the level gives 17 of 110 events
against 11 (12 designs) with none lost and no planted error preferred, and a replay of the last refinement on 24
chromosomes with this reading leaves 34,030 founder allele errors against 35,357 with no chromosome-scale change.

A reading at three levels (REF / unknown / ALT, so a call from posterior 3/4) was built
and rejected: it adds the cells of confidence 0.75 to 0.85, whose posterior is overconfident (about 29 % wrong), and
with them the search took exchanges that no other reading took (one chromosome of 8,066 errors went to 37,382 in the
replay and to 37,061 in a whole run; another gained 10,112 errors with long phase switches 6 to 13; a shared test run
went from 387 to 502 founder errors and misses). The graded likelihoods instead marginalise
over nine levels. Two copies of the same row share the same latent allele. Structural edits and the
founder mutation gate retain binary readings.

The released calls stay what local selection released (``PreparedPanel.released``): they are what the stages after
assembly read (contracts.panels.materialise_released: the painting, the context refit, the founder refit, the pedigree
and the phase read the released calls of the rows the final assembly linked) and what is published.

Until 4.31 a completion step filled unknown founder alleles before assembly (a cross-fitted carrier EM, whole-bin
leave-out "cavity" fills, boundary links between blocks and an occupancy gate that released the fills of demonstrably
occupied rows). 4.32 removed it (model audit, section F). Its fill posterior was not calibrated: on known truth, fills
it called at a posterior of at least 0.999 were wrong 0.5 to 46 % of the time where the gate released them and 17 to
55 % where the gate withheld them (four simulated designs), far above the error budget of a released call
(science.shared.parameters.RELEASE_ERROR); a wrong fill typically copied another founder of the panel. The gate's
seven thresholds and the links' three costs did not make the fills sound. Releasing no fill left founder allele
errors, sample genotypes, phase and parent edges unchanged on four designs (lab432 arm n). No allele is estimated
here: the reading uses only the posterior local selection stored; the founder refit fills an allele later from the
painted carriers when its posterior reaches the budget (science.refit).

Owns the prepared-panel boundary (U03). Must not read files, clocks or environment.
Method: docs/methods/assembly.md#prepared-panels.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ...contracts.panels import LocalPanel, PreparedPanel
from ...core.kernels import kernel
from ..shared.emissions import pair_code, predictive_likelihood


_SOFT_CERTAINTY_BAND = 0.05


# Nine equally spaced probabilities keep all 45 unordered pair laws and
# seven shared non-deterministic alleles in one signed byte. The first seven
# codes are unchanged, so a fully called site still costs just three logs.
ASSEMBLY_CODES = 52
_GRID = np.array([0.0, 1.0, 0.5, 0.125, 0.25, 0.375, 0.625, 0.75, 0.875])


def _pair_coefficients():
    rows = []
    for b in range(3, len(_GRID)):
        for a in range(b + 1):
            x, y = _GRID[a], _GRID[b]
            rows.append(((1.0 - x) * (1.0 - y), x * (1.0 - y) + y * (1.0 - x), x * y))
    for x in _GRID[3:]:
        rows.append((1.0 - x, 0.0, x))
    return np.asarray(rows)


_PAIR_COEFFICIENTS = _pair_coefficients()


def scoring_alleles(panel):
    """Codes 0/1 for confident alleles, -1 for unknown, 2..7 for graded evidence.

    Centre the transition on the panel's configured posterior threshold.
    The shoulder on each side spans two certainty bands where possible.
    Do not treat a threshold-crossing allele as either certain or absent.
    The underlying local calls and the published panel stay unchanged.
    """
    level = panel.reading_level
    if level is None:
        return np.ascontiguousarray(panel.inference, dtype=np.int8)
    width = min(2 * _SOFT_CERTAINTY_BAND, level - 0.5, 1.0 - level)
    if width <= 0.0:
        return np.ascontiguousarray(panel.inference, dtype=np.int8)
    p = np.asarray(panel.alt_probability)
    conf = np.maximum(p, 1.0 - p)
    eligible = (conf >= level - width) & (conf < level + width) & np.asarray(panel.kept)[None, :]
    out = np.array(panel.inference, dtype=np.int8, copy=True, order="C")
    if np.any(eligible):
        # Round confidence, then reflect the grade. Equal physical inputs
        # in opposite encodings cannot be rounded in opposite directions.
        strength = np.floor(2.5 + 2.0 * (conf[eligible] - level) / width + 1e-12).astype(np.int8)
        row = np.where(p[eligible] > 0.5, 4 + strength, 4 - strength)
        out[eligible] = np.array([0, 2, 3, 4, -1, 5, 6, 7, 1], np.int8)[row]
    return out


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def assembly_pair_code(a, b, shared):
    if a < 2 and b < 2:
        return pair_code(a, b, shared)
    i = 2 if a < 0 else (a if a < 2 else a + 1)
    j = 2 if b < 0 else (b if b < 2 else b + 1)
    if shared and i == j:
        return 46 + i - 3
    hi = max(i, j)
    return 1 + hi * (hi + 1) // 2 + min(i, j)


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def assembly_likelihood(p0, p1, p2, code):
    if code < 7:
        return predictive_likelihood(p0, p1, p2, code)
    row = code - 7
    return (_PAIR_COEFFICIENTS[row, 0] * p0 + _PAIR_COEFFICIENTS[row, 2] * p2) + _PAIR_COEFFICIENTS[row, 1] * p1


def allele_certainty(alt_probability: ArrayLike, kept: ArrayLike, release_level: float) -> NDArray[np.float64]:
    """float64[R, L] smooth C^1 allele certainty weight in [0, 1] across ``release_level`` (D05-07).

    Strictly REF/ALT symmetric (p -> 1 - p invariant), exact 0 at not-kept/NaN/p=0.5 and for low-confidence
    cells below ``release_level - band`` (avoiding overconfident 0.75-0.85 hard calls), smooth C^1 ramp on
    ``[release_level - band, release_level]``, and exact 1 for ``max(p, 1 - p) >= release_level``.
    """
    probability = np.asarray(alt_probability, dtype=np.float64)
    level = float(release_level)
    if not 0.5 < level <= 1.0:
        raise ValueError("the release level of a founder allele lies in (1/2, 1]")
    # A graded row first leaves the unknown level at 3/4 of the
    # shoulder below the centre. Never schedule or weight an earlier site.
    band = min(_SOFT_CERTAINTY_BAND, 0.75 * (level - 0.5), 0.75 * (1.0 - level))
    conf = np.maximum(probability, 1.0 - probability)
    valid = np.isfinite(probability) & (probability >= 0.0) & (probability <= 1.0)
    if band == 0.0:
        u = (valid & (conf >= level)).astype(np.float64)
    else:
        u = np.clip(np.where(valid, (conf - (level - band)) / band, 0.0), 0.0, 1.0)
    cert = u * u * (3.0 - 2.0 * u)
    cert[:, ~np.asarray(kept, dtype=bool)] = 0.0
    return cert


def soft_alt_probability(alt_probability: ArrayLike, kept: ArrayLike, release_level: float) -> NDArray[np.float64]:
    """float64[R, L] smooth posterior ALT probability shrunk continuously to 0.5 below ``release_level`` (D05-07)."""
    probability = np.asarray(alt_probability, dtype=np.float64)
    cert = allele_certainty(probability, kept, release_level)
    safe_p = np.where(np.isfinite(probability), np.clip(probability, 0.0, 1.0), 0.5)
    return 0.5 + cert * (safe_p - 0.5)


def site_informativity(alt_probability: ArrayLike, kept: ArrayLike, release_level: float) -> NDArray[np.float64]:
    """float64[L] continuous site-level informativity weight in [0, 1] (max certainty across rows, D05-07)."""
    cert = allele_certainty(alt_probability, kept, release_level)
    if cert.shape[0] == 0:
        return np.zeros(cert.shape[1], dtype=np.float64)
    return np.max(cert, axis=0)


def soft_pair_genotype_law(p_a: ArrayLike, p_b: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Continuous diploid genotype probabilities (P(G=0), P(G=1), P(G=2)) from soft founder ALT probabilities (D05-07)."""
    pa = np.clip(np.asarray(p_a, dtype=np.float64), 0.0, 1.0)
    pb = np.clip(np.asarray(p_b, dtype=np.float64), 0.0, 1.0)
    g0 = (1.0 - pa) * (1.0 - pb)
    g2 = pa * pb
    g1 = pa * (1.0 - pb) + (1.0 - pa) * pb
    return g0, g1, g2


def read_alleles(alt_probability: ArrayLike, kept: ArrayLike, release_level: float) -> NDArray[np.int8]:
    """int8[R, L]: the allele assembly reads for every cell of a local panel (0, 1, or -1 = unknown).

    alt_probability: float[R, L] posterior P(ALT) of each founder allele; kept: bool[L] discovery sites;
    release_level: the posterior at which local selection releases an allele (its min_call_probability). A cell is
    ALT when P(ALT) >= release_level, REF when 1 - P(ALT) >= release_level, unknown otherwise and at every not-kept
    site. No supporter count enters. The rule is unchanged by exchanging REF and ALT (p -> 1 - p exchanges the two
    calls); a posterior exactly at the level is a call, as in the release."""
    probability = np.asarray(alt_probability, dtype=np.float64)
    level = float(release_level)
    if not 0.5 < level <= 1.0:
        raise ValueError("the release level of a founder allele lies in (1/2, 1]")
    alleles = np.full(probability.shape, -1, dtype=np.int8)
    alleles[1.0 - probability >= level] = 0
    alleles[probability >= level] = 1
    alleles[:, ~np.asarray(kept, dtype=bool)] = -1
    return alleles


def prepare_panels(panels: Sequence[LocalPanel], release_level: float) -> tuple[PreparedPanel, ...]:
    """Each block's PreparedPanel: ``released`` = local selection's calls (what the later stages read and what is
    published); ``inference`` = ``read_alleles`` of local selection's posterior at ``release_level`` for structural edits
    and count geometry. Graded scoring uses the stored reading level together with the ALT probabilities
    and supporters as local selection stored them. Inputs are not mutated; outputs are new arrays."""
    prepared = []
    for panel in panels:
        prepared.append(
            PreparedPanel(
                block=int(panel.block),
                reading_level=float(release_level),
                site_start=int(panel.site_start),
                positions=panel.positions,
                kept=panel.kept,
                released=np.array(panel.calls, dtype=np.int8),
                inference=read_alleles(panel.alt_probability, panel.kept, release_level),
                alt_probability=np.array(panel.alt_probability, dtype=np.float64),
                support=panel.support,
            )
        )
    return tuple(prepared)


__all__ = [
    "ASSEMBLY_CODES",
    "assembly_likelihood",
    "assembly_pair_code",
    "scoring_alleles",
    "allele_certainty",
    "prepare_panels",
    "read_alleles",
    "site_informativity",
    "soft_alt_probability",
    "soft_pair_genotype_law",
]
