"""Diploid evaluation after simulation, with observations bound to private truth."""

import math
from dataclasses import dataclass, fields

import numpy as np

from ._arrays import check_entries
from .experiment import SimulationTruth, observation_id
from .scoring import DiploidScore, score_diploids
from .simulator import VerifiedSimulation, _check_alleles


@dataclass(frozen=True)
class SimulationScore:
    """Counts on the retained sample and marker axes of one contig.

    The unqualified missed and injected counts include non-diploids.
    Their scored counterparts count only cells with two primary copies.
    An injection counts even when the replacement equals the original.
    score is None when there are no diploid cells to evaluate.
    """

    contig: str
    target: str
    samples: int
    markers: int
    total_cells: int
    excluded_non_diploid: int
    missed_cells: int
    injected_cells: int
    scored_missed_cells: int
    scored_injected_cells: int
    score: DiploidScore | None


def _aligned(obs, truth):
    check_entries((obs.positions_bp, obs.ad))
    bp = np.asarray(obs.positions_bp)
    if bp.ndim != 1 or bp.dtype.kind not in "iu" or np.asarray(obs.ad).dtype.kind not in "iu":
        raise ValueError("expected integer marker positions and allele depths")
    if isinstance(truth, SimulationTruth):
        _check_alleles(obs)
        if (obs.contig != truth.panel.axis.contig or not np.array_equal(bp, truth.panel.positions)
                or observation_id(obs) != truth.observation_id):
            raise ValueError("expected the complete original observations, including sample order and counts")
        reads = truth.reads
        return truth.alleles, truth.present, reads.injected, reads.replaced, reads.missed
    if isinstance(truth, VerifiedSimulation):
        data = truth.truth_for(obs)
        return data["alleles"], data.get("present"), data.get("injected"), data.get("replaced"), data.get("missed")
    raise ValueError("supply SimulationTruth from the draw or a VerifiedSimulation")


def _sum_rows(parts):
    """The diploid score consists entirely of additive sample totals."""
    if not parts:
        return None
    totals = {}
    for field in fields(DiploidScore):
        add = math.fsum if field.name == "genotype_brier_sum" else sum
        totals[field.name] = add(getattr(row, field.name) for row in parts)
    return DiploidScore(**totals)


def score_observations(observations, truth, *, calls, genotype_weights, phased, breaks, target="biological"):
    """Evaluate one chromosome on the supplied observations' ordered axes.

    Pass the full Observations with their SimulationTruth, or pass retained
    observations and a VerifiedSimulation to check against its BCF. Use the
    entire retained chromosome together to preserve phase comparisons.
    The predictions have the score_diploids axes [N,L,2], [N,L,3], [N,L]
    and [N,L-1]. The last axis of calls indexes copies and that of weights
    indexes ALT dosage. A -1 withholds a genotype. Its posterior still counts.

    Biological truth precedes injection. The "injected" target follows
    replacement and precedes own-read misreading. It equals biological
    truth with injection disabled. Zero depth, missed variants and spurious
    sites remain in scope. Exclude cells missing either primary copy from
    every denominator, retaining any phase boundary across excluded sites.
    Extra copies contribute reads without changing the primary genotype.
    Invalid axes, mismatched observations and unknown targets raise ValueError.
    """
    if target not in ("biological", "injected"):
        raise ValueError("target must be biological or injected")
    biological, present, injected, replaced, missed = _aligned(observations, truth)
    alleles = injected if target == "injected" and injected is not None else biological
    n, sites = alleles.shape[:2]
    check_entries((calls, genotype_weights, phased, breaks), allow_flags=True)
    c, w, phase, cuts = map(np.asarray, (calls, genotype_weights, phased, breaks))
    if (c.shape != (n, sites, 2) or w.shape != (n, sites, 3) or phase.shape != (n, sites)
            or cuts.shape != (n, max(0, sites - 1))):
        raise ValueError("prediction axes must match observed samples, markers and gaps")
    missed_total = 0 if missed is None else int(np.count_nonzero(missed))
    injected_total = 0 if replaced is None else int(np.count_nonzero(replaced))
    scored_missed, scored_injected = missed_total, injected_total
    if not n or not sites:
        score = None
    elif present is None or present.all():
        score = score_diploids(alleles, c, w, phase, cuts)
    else:
        if not np.all((cuts == 0) | (cuts == 1)):
            raise ValueError("phase breaks must be binary")
        parts = []
        scored_missed = scored_injected = 0
        # Each row can have a different marker grid after structural
        # exclusions. Gather one at a time to keep extra storage linear in L.
        for i in range(n):
            keep = present[i, :, 0] & present[i, :, 1]
            if not keep.any():
                continue
            if missed is not None:
                scored_missed += int(np.count_nonzero(missed[i, keep]))
            if replaced is not None:
                scored_injected += int(np.count_nonzero(replaced[i, keep]))
            # Count phase boundaries on the original axis before filtering.
            groups = np.empty(sites, np.int64)
            groups[0] = 0
            np.cumsum(cuts[i], out=groups[1:])
            selected = groups[keep]
            boundaries = selected[1:] != selected[:-1]
            parts.append(score_diploids(alleles[i, keep][None], c[i, keep][None], w[i, keep][None],
                                        phase[i, keep][None], boundaries[None]))
        score = _sum_rows(parts)
    excluded = n * sites - (score.genotypes if score is not None else 0)
    return SimulationScore(observations.contig, target, n, sites, n * sites, excluded, missed_total,
                           injected_total, scored_missed, scored_injected, score)
