"""REL01: one declared error budget for every release (4.32)."""

import math

import pytest

from haplotype_reconstruction.science.assembly.alleles import site_posterior as sp
from haplotype_reconstruction.science.assembly.alleles.parameters import SitePosteriorParameters
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from haplotype_reconstruction.science.shared import parameters as shared

pytestmark = pytest.mark.method_unit("rel01")


def test_the_budget_and_its_derived_thresholds():
    assert shared.RELEASE_ERROR == 0.001
    # Derived values: tolerance above float ULP/FMA/SIMD drift, well below any decision scale.
    assert math.isclose(shared.RELEASE_POSTERIOR, 0.999, rel_tol=1e-9, abs_tol=1e-10)
    assert math.isclose(shared.RELEASE_LOG_ODDS, math.log(999.0), rel_tol=1e-9, abs_tol=1e-10)


def test_family_phase_releases_at_the_budget():
    phase = PhaseParameters()
    assert phase.genotype_posterior == shared.RELEASE_POSTERIOR  # the same object's value: exact by construction
    assert phase.phase_posterior == shared.RELEASE_POSTERIOR
    assert phase.set_posterior == shared.RELEASE_POSTERIOR
    assert phase.junction_pin_nats == shared.RELEASE_LOG_ODDS


def test_founder_site_posterior_abstains_within_the_release_log_odds_and_keeps_its_numerical_tolerance():
    vector = sp.settings(SitePosteriorParameters())
    assert vector[sp.SETTING_MULTIMODAL_NATS] == shared.RELEASE_LOG_ODDS  # copied value: exact
    assert vector[sp.SETTING_CERTAIN_NATS] == 20.0  # a numerical tolerance (marginal error ~2e-9), not a release level
