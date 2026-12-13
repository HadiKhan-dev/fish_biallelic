"""Sample-count precheck for the pedigree stage."""

from __future__ import annotations

from ...contracts.pedigree import PedigreePrecheck
from ...core.errors import InputError

__all__ = ["precheck"]


def precheck(n_samples: int, *, basis: str = "informative") -> PedigreePrecheck:
    """Reject N < 3. Material (never a count of contigs) is stated by the run's MaterialReach."""
    if n_samples < 3:
        raise InputError(f"pedigree requires at least 3 samples; received {n_samples}")
    return PedigreePrecheck(n_samples, basis)
