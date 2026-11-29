"""Shared small decisions for the PD unit tests: one constructed nuclear family (s0 x s1 -> s2, s3, s4; s5 unrelated),
decided once per worker process through the pure decision chain (no pipeline run)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

# The page-local builders, registered under a name no other test folder uses (test modules import
# ``pedigree_pd_builders``; a bare ``_builders`` could collide with another folder's in one process).
if "pedigree_pd_builders" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("pedigree_pd_builders", Path(__file__).with_name("_builders.py"))
    _module = importlib.util.module_from_spec(_spec)
    sys.modules["pedigree_pd_builders"] = _module
    _spec.loader.exec_module(_module)

import pedigree_pd_builders as builders  # noqa: E402


@pytest.fixture(scope="session")
def family_parameters():
    return builders.fast_parameters()


@pytest.fixture(scope="session")
def family_scores(family_parameters):
    return builders.pedigree_scores(parameters=family_parameters)


@pytest.fixture(scope="session")
def family_decision(family_scores, family_parameters):
    return builders.decide(family_scores, family_parameters)


@pytest.fixture(scope="session")
def family_release(family_decision, family_parameters):
    """(released decision, request, relatedness, relationship records, transmission records, observed counts)."""
    from haplotype_reconstruction.science.pedigree import run

    decided = family_decision
    ids = decided.scores.sample_ids
    relatedness = builders.family_relatedness(ids, {2: 0, 3: 0, 4: 0})
    request = run.exclusion_request(decided, ("chr1",), relatedness, family_parameters, [14.0])
    records = builders.relationship_records(request.relationship)
    observed = np.full((1, len(ids)), 100, dtype=np.int64)
    transmission, _ = run.transmission_request(decided, request, relatedness, observed, family_parameters,
                                               relationship_evidence=records)
    transmitted = builders.transmission_records(transmission, ("chr1",))
    released = run.release_decision(decided, request, (), relatedness, observed, family_parameters,
                                    relationship_evidence=records, transmission_evidence=transmitted)
    return dict(released=released, request=request, relatedness=relatedness, records=records,
                transmitted=transmitted, observed=observed)
