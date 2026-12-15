"""The unexplained copy (model audit section D, release 4.30): one law for a sample copy that no panel row explains.

A sample copy that copies no panel row draws its allele at a site from the cohort: ALT with the site's leave-one-out
cohort ALT frequency f = q2 + q1 / 2, where (q0, q1, q2) are the cohort genotype shares that the observation model's
cell redraw already uses (science.shared.observation, science.shared.cohort). Two unexplained copies of one sample
draw the cohort genotype itself, (q0, q1, q2): a wholly unexplained sample is a random member of the cohort, the null
against which every centred score is measured.
"""

from __future__ import annotations

import math

import numpy as np

from .parameters import UNIFORM_HOMOZYGOTE

__all__ = [
    "UNIFORM_HOMOZYGOTE",
    "cohort_law",
    "alt_frequency",
    "site_frequency",
    "row_code",
    "set_code",
    "start_copy_mass",
    "copy_mass_estimate",
]


def start_copy_mass(samples: int) -> float:
    """The unexplained copy's mass w where no estimate exists yet (discovery's fits and the observation pilot, which
    run before the contig's estimate): 1 / (2N) for a cohort of N samples, one copy among its 2N homologues. Derived,
    not declared (science.shared.parameters, "The unexplained stretch")."""
    return 1.0 / (2.0 * max(int(samples), 1))


def copy_mass_estimate(unknown_copies: float, copies: int) -> float:
    """The contig's estimate of the unexplained copy's mass w: (x + 1/2) / (n + 1) over the x unknown copies among the
    n copies with depth of its discovered blocks (the Jeffreys estimate of a binomial share; 1/2 without copies). It
    depends on neither K nor the allele coding: a copy is unknown when no panel row explains it."""
    from ...contracts.discovery import UnexplainedCopyEstimate

    return UnexplainedCopyEstimate(float(unknown_copies), int(copies)).mass


def cohort_law(cohort: np.ndarray | None, shape: tuple[int, int], *, copy: bool = True) -> np.ndarray:
    """float64[N, L, 2] C-contiguous, writable: the cells' cohort homozygote shares (q0, q2). ``cohort`` float[N, L, 2]
    or None (the uniform allele law at every cell). With ``copy=False`` an existing C-contiguous writable float64 array
    of the expected shape is validated and returned directly."""
    if cohort is None:
        return np.full((*shape, 2), UNIFORM_HOMOZYGOTE, dtype=np.float64)
    if (
        not copy
        and isinstance(cohort, np.ndarray)
        and cohort.dtype == np.float64
        and cohort.flags.c_contiguous
        and cohort.flags.writeable
    ):
        if cohort.shape != (*shape, 2):
            raise ValueError(f"cohort law has shape {cohort.shape}, expected {(*shape, 2)}")
        return cohort
    out = np.array(cohort, dtype=np.float64, order="C", copy=True)
    if out.shape != (*shape, 2):
        raise ValueError(f"cohort law has shape {out.shape}, expected {(*shape, 2)}")
    return out


_SITE_FREQUENCY_FLOOR = 1e-12


def alt_frequency(cohort: np.ndarray) -> np.ndarray:
    """float64[...]: the ALT allele frequency q2 + q1 / 2 of homozygote shares (q0, q2) on the last axis."""
    q0, q2 = cohort[..., 0], cohort[..., 1]
    return q2 + 0.5 * np.maximum(0.0, 1.0 - (q0 + q2))


def site_frequency(law: np.ndarray) -> np.ndarray:
    """float64[L]: the sites' cohort ALT allele frequency, the mean over samples of alt_frequency(law) for homozygote
    shares ``law`` float64[N, L, 2] (one number per site: a founder row is no sample's copy)."""
    if law.shape[0] == 0:
        return np.full(law.shape[1], 0.5, dtype=np.float64)
    freq = np.mean(alt_frequency(law), axis=0)
    return np.ascontiguousarray(np.clip(freq, _SITE_FREQUENCY_FLOOR, 1.0 - _SITE_FREQUENCY_FLOOR))


def row_code(rows: np.ndarray, frequency: np.ndarray, undetermined: np.ndarray | None = None) -> np.ndarray:
    """float64[K]: the code length (nats) of each binary row int[K, L] as a haplotype drawn from the cohort, the sum
    over sites of -log f for an ALT allele and -log(1 - f) for a REF allele (``frequency`` float64[L]). The founder
    prior: a founder row and an unexplained copy are the same object, a haplotype the cohort law generates.
    ``undetermined`` bool[K, L]: alleles the data do not determine (no observed carrier); they (and uncalled ``< 0``
    entries) are priced at the cohort's more frequent allele, -log max(f, 1 - f), whatever value the fit left there."""
    rows = np.asarray(rows)
    log_alt, log_ref = np.log(frequency), np.log1p(-frequency)
    cost = -np.where(rows == 1, log_alt[None, :], log_ref[None, :])
    uncalled = rows < 0
    if undetermined is not None:
        uncalled = uncalled | np.asarray(undetermined, dtype=bool)
    if np.any(uncalled):
        cost = np.where(uncalled, -np.maximum(log_alt, log_ref)[None, :], cost)
    return cost.sum(axis=1)


def set_code(rows: np.ndarray, frequency: np.ndarray, undetermined: np.ndarray | None = None) -> float:
    """The code length (nats) of an unordered set of K rows drawn independently from the cohort law: the sum of their
    row codes minus log K! (the K! orders of one set). With f = 1/2 at every site this is K L log 2 - log K!, the
    code of K arbitrary binary rows."""
    rows = np.asarray(rows)
    return float(math.fsum(row_code(rows, frequency, undetermined).tolist()) - math.lgamma(len(rows) + 1.0))
