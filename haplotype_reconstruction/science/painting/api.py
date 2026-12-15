"""Expose painting emissions, state probabilities, bins, the panel-error chain's edge table and the read state's class
swap and bin weights to pedigree and phase.

Pure numerical operations only. Transition tables and released grids are consumed
through contracts.painting; no storage, environment or execution state enters here.
"""

from .emissions import (
    binned_emissions,
    confidence_scale,
    design_effect,
    gather_sites,
    informative_sites,
    mix_window,
    read_design_effect,
    state_alt_probabilities,
    unpack_emissions,
    window_bin_starts,
    window_design_effect,
    window_read_de_symmetric,
)
from .fidelity import fidelity_table
from .read_factor import configuration_weights, donor_ratio, swap_classes
from .read_inputs import design_weights
from .read_operator import apply_bin
from .states import (
    background_alt_frequency,
    build_bins,
    build_calibration_fold_blocks,
    build_reference_windows,
    build_states,
)

__all__ = [
    "binned_emissions",
    "confidence_scale",
    "design_effect",
    "window_bin_starts",
    "window_design_effect",
    "window_read_de_symmetric",
    "read_design_effect",
    "gather_sites",
    "mix_window",
    "informative_sites",
    "unpack_emissions",
    "state_alt_probabilities",
    "background_alt_frequency",
    "build_states",
    "build_bins",
    "build_reference_windows",
    "build_calibration_fold_blocks",
    "swap_classes",
    "configuration_weights",
    "donor_ratio",
    "design_weights",
    "apply_bin",
    "fidelity_table",
]
