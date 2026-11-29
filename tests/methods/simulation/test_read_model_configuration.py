"""Sampling-specific settings catch configurations that would silently change the truth design."""

import pytest

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.simulation.design import ReadModel


@pytest.mark.parametrize(
    ("settings", "reason"),
    [
        (dict(long_read_mean_bp=6_000, reference_bias=0.10), "positive reference_bias_window_bp"),
        (dict(exogenous_read_share=0.03, exogenous_window_fraction=0.0), "positive exogenous_window_fraction"),
        (dict(contamination_samples=("fish-1",), contamination_shares=(0.1,), contamination_donors=("fish-1",)),
         "cannot be its own donor"),
        (dict(contamination_samples=("fish-1", "fish-2"), contamination_shares=(0.1,)), "one value per"),
        (dict(contamination_samples=("fish-1",), contamination_shares=(0.1,), contamination_share=0.10),
         "set either contamination_samples"),
    ],
)
def test_incompatible_read_model_settings_identify_the_conflict(settings, reason):
    with pytest.raises(SettingsError, match=reason):
        ReadModel(**settings)


def test_explicit_contamination_keeps_each_share_with_its_recipient_and_donor():
    explicit = ReadModel(contamination_samples=["fish-2", "fish-1"], contamination_shares=[0.1, 0.25],
                         contamination_donors=["donor-a", "donor-b"])
    assert explicit.contamination_samples == ("fish-2", "fish-1")
    assert explicit.contamination_donors == ("donor-a", "donor-b")
    assert explicit.contamination_shares == (0.1, 0.25)  # values copied into immutable settings
