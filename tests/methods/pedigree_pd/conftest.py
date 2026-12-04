"""Shared small decisions for the PD unit tests: one constructed nuclear family (s0 x s1 -> s2, s3, s4; s5 unrelated),
decided once per worker process through the pure decision chain (no pipeline run)."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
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
from haplotype_reconstruction.science.pedigree.order_parameters import OrderParameters  # noqa: E402


@pytest.fixture(scope="session")
def family_parameters():
    parameters = builders.fast_parameters()
    # The half-count smoothing caps orientation at log(2 * full_sweeps + 1).
    # Use the production full-data sweep count so clear edges can pass the release budget.
    return replace(parameters, order=replace(parameters.order, full_sweeps=OrderParameters().full_sweeps))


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
    assert request.relationship.dyads.size > 0, "the synthetic family must produce relationship requests"
    records = builders.relationship_records(request.relationship)
    observed = np.full((1, len(ids)), 100, dtype=np.int64)
    transmission, _ = run.transmission_request(decided, request, relatedness, observed, family_parameters,
                                               relationship_evidence=records)
    transmitted = builders.transmission_records(transmission, ("chr1",))
    released = run.release_decision(decided, request, (), relatedness, observed, family_parameters,
                                    relationship_evidence=records, transmission_evidence=transmitted)
    return dict(released=released, request=request, relatedness=relatedness, records=records,
                transmitted=transmitted, observed=observed)
