"""Pedigree exposure, direction, selection, resampling and release parameters."""

from __future__ import annotations
from dataclasses import dataclass, field

import numpy as np

from ..shared.parameters import RELEASE_ERROR


@dataclass(frozen=True)
class ExposureParameters:
    """Hard exposure gate: a configuration is testable only on enough exposed evidence."""

    minimum_edge_exposed_bins: float = field(
        default=1.0,
        metadata={
            "provenance": "PD05; require at least 1 posterior-expected exposed painting bin for an edge.",
        },
    )
    minimum_pair_exposed_bins: float = field(
        default=1.0,
        metadata={
            "provenance": "PD05; require at least 1 posterior-expected exposed painting bin for a parent pair.",
        },
    )
    # Exposed Morgan-weighted nominal bins / total Morgan-weighted nominal bins of the fit's units.
    minimum_exposed_fraction: float = field(
        default=0.1,
        metadata={
            "provenance": "PD05/H13; require a Morgan-weighted exposed fraction of at least 0.1 across the fit's units.",
        },
    )
    nominal_bin_morgans: float = field(
        default=0.002,
        metadata={
            "units": "Morgan",
            "provenance": (
                "H13; genetic span (0.20 cM = 0.002 M, matching H12 reference_window_morgans) defining one nominal "
                "exposure bin when Morgan-weighting painting bins in exposure.bin_morgan_weights, so ΔM = 0 coldspot "
                "bins carry zero weight while normal 0.20 cM windows carry weight 1.0."
            ),
        },
    )
    # Material units (MaterialParameters: 1-Morgan units of the working map) a fit's exposed units must number
    # (bootstrap draws count once). Every unit counts one, whatever chromosome or component it lies on; the
    # low-material band (U < MaterialParameters.standard_morgans) needs one.
    minimum_exposed_units: float = field(
        default=3.0,
        metadata={
            "provenance": (
                "PD05 / DESIGN_417 D2; require 3 exposed material units (1-Morgan units of the working map) in the "
                "standard regime; 1 in the low-material band. Checked inside every bootstrap/LOBO fit (so LOBO at "
                "0.8 requires >= 4 exposed units). Sparse-exposure truth check (k = 2 exposed units): relaxing both "
                "minimum_exposed_units and minimum_informative_units to 1 caused 4 false edges and 5/21 state errors "
                "on parent-free f3c2, 2/57 wrong states (1 wrong M0) on bc8, and 5/19 wrong states (1 wrong M0) on "
                "adq; restoring either 3-unit gate gives 0 false edges and 0 state errors at k = 2."
            ),
        },
    )
    # Report-only thresholds of the C/X compatibility diagnostics (never gate a decision).
    report_edge_coverage: float = field(
        default=0.95,
        metadata={
            "provenance": "PD05; fraction 0.95 labels the edge-coverage diagnostic; does not gate decisions.",
        },
    )
    report_pair_explainability: float = field(
        default=0.95,
        metadata={
            "provenance": "PD05; fraction 0.95 labels the pair-explainability diagnostic; does not gate decisions.",
        },
    )


@dataclass(frozen=True)
class DirectionParameters:
    """Joint-transmission orientation and its pair-level failure mixture (the birth-order layer reads both)."""

    mismatch_probability: float = field(
        default=0.01,
        metadata={
            "provenance": (
                "PS19/PD06; the FLOOR (4.21, ADVICE2 11.1) of the per-bin probability that a meiotic copy has a "
                "different painted local class: the direction kernels use min(1/2, max(0.01, v_child + v_parent)), "
                "v the reference painting's per-track label error; the family transmission vote (4.22 R4b) bounds "
                "each error pattern of a member's two labels below by its independence value at this floor (one "
                "wrong label 0.01 (1 - 0.01), both 0.01^2) and gives a wrong label's whole mass to whichever class a "
                "hypothesis needs, so an over-confident posterior is never more decisive than 4.20 in either. "
                "Decision replays at 0.001, 0.01 and 0.1, all with the 4.21 vote algebra (before R4b), agreed on "
                "released calls for a real multi-generation cross, the TroMau cross and large known-truth "
                "simulations; 0.1 "
                "added false full-fit edges in a 30-founder known-truth simulation. Since 4.35 the value in force is "
                "the run's own (science.pedigree.allowances: the direction kernel's own mismatch on "
                "the pairs the neutral fit links, 1.4e-5 to 1.7e-2 on the validation designs); this declared value "
                "is read only by a run that links no pair, and names the stored grid's slice kept in the piece "
                "record."
            ),
        },
    )

    # The probability that one unit's junction comparison of a pair is painting failure is not a parameter here:
    # it follows from the relationship model's two-state failure process (RelationshipParameters
    # failure_region_rate and failure_region_length) and the unit's working length (orientation.unit_failure,
    # DESIGN_417 D8). It protects against short failures only; the window cap below bounds long ones.
    # The reliability of a decisive unit contrast and the share of linked pairs whose units are fair coins are not
    # parameters either: each run estimates them from its own linked pairs (orientation.direction_model: posterior
    # means under uniform priors; no constant of this record enters except pair_failure_probability, which bounds
    # the structural orientation used as the orientation prior).
    window_morgans: float = field(
        default=0.0,
        metadata={
            "units": "Morgan",
            "provenance": (
                "DESIGN_417 rev 4; width W of the direction windows (consecutive windows of W working Morgans of "
                "the unit axis) whose summed direction log odds are capped at window_cap; 0 (default) turns the "
                "cap off. A count-free bound on a long (chromosome-wide) painting failure's votes, measured in V5 "
                "with a positive control before the owner chooses W."
            ),
        },
    )
    window_cap: float = field(
        default=float(np.log(39.0)),
        metadata={
            "units": "nats",
            "provenance": (
                "DESIGN_417 rev 4; ln 39 = 3.66 nats, 4.16.1's per-chromosome cap (failure probability 0.05), "
                "below RELEASE_LOG_ODDS, so one window cannot orient an edge alone."
            ),
        },
    )
    # Pair-level painting-failure mixture bounding the orientation correction to
    # [log(epsilon), log(2 - epsilon)]; the same probability bounds the structural orientation that serves as the
    # orientation prior of the run's direction model (orientation.structural_prior).
    pair_failure_probability: float = field(
        default=0.02,
        metadata={
            "provenance": (
                "PD06; pair-level failure probability 0.02 bounds the orientation correction (cap 4.60 nats, "
                "[-3.91, +0.68]), and the orientation prior that the run's direction model reads from the "
                "direction-free fit (within [0.01, 0.99]). Kept declared: structurally unidentifiable (0/538 true "
                "pairs consistently reversed across 6 simulated designs); joint empirical-Bayes (rho, eta, e) fails "
                "the consistently-reversed-loop check via O(1/P) collapse on large clean cohorts (e_hat = 0.0030 at "
                "P = 400, cap 6.51 nats), blindness when S0 <= 0, and confounding by neutral S0 errors on "
                "contaminated long reads (adq: e_hat = 0.072-0.085 with 0 true reversals)."
            ),
        },
    )


@dataclass(frozen=True)
class SelectionParameters:
    """Marginal parent-state priors."""

    state_priors: tuple[float, float, float] = field(
        default=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        metadata={
            "provenance": (
                "PD12/PD13; dimensionless M0/M1/M2 probabilities of one third each before evidence."
            ),
        },
    )


@dataclass(frozen=True)
class ResamplingParameters:
    """Material-unit bootstrap (seeded) and leave-one-unit-out (LOBO) fits."""

    bootstrap_replicates: int = field(
        default=1000,
        metadata={
            "provenance": "PD16; 1000 unit-bootstrap draws for configuration and parent support fractions.",
        },
    )
    bootstrap_seed: int = field(
        default=20260725,
        metadata={
            "provenance": "PD16; integer seed 20260725 fixes the unit-bootstrap random stream.",
        },
    )


@dataclass(frozen=True)
class ReleaseThresholds:
    """Pedigree release cut-offs (fractions of resampled fits)."""

    configuration_bootstrap: float = field(
        metadata={
            "provenance": "PD18; minimum fraction of bootstrap fits selecting the configuration for release.",
        },
    )
    parent_bootstrap: float = field(
        metadata={
            "provenance": (
                "PD18; minimum fraction of bootstrap fits selecting the parent identity for release."
            ),
        },
    )
    lobo_fraction: float = field(
        metadata={
            "provenance": "PD18; minimum fraction of leave-one-unit-out (LOBO) fits supporting release.",
        },
    )


@dataclass(frozen=True)
class ReleaseParameters:
    """Unified pedigree release rules for both assessable material regimes."""

    # A release call needs the child's own per-unit state evidence to pick a unique winner on at least this many
    # material units (1 in the low-material band).
    minimum_informative_units: float = field(
        default=3.0,
        metadata={
            "provenance": (
                "PD18/PD20/PD21 / DESIGN_417 D2; require 3 material units with a unique child-evidence state winner "
                "(checked on full data, admitting k = 3 cleanly). Active sparse-exposure safety gate: dropping both "
                "unit gates to 1 at k = 2 exposed units caused 4 false edges and 5/21 state errors on parent-free "
                "f3c2, 2/57 wrong states on bc8, and 5/19 on adq; minimum_informative_units = 3 eliminates all k = 2 "
                "errors."
            ),
        },
    )
    thresholds: ReleaseThresholds = field(
        default_factory=lambda: ReleaseThresholds(0.7, 0.7, 0.8),
        metadata={
            "provenance": (
                "PD18/PD20/PD21; configuration-bootstrap, parent-bootstrap and leave-one-out release cutoffs "
                "(0.7, 0.7, 0.8) in the standard material regime (the low-material regime uses "
                "MaterialParameters.low_bootstrap / low_leave_one_out). Resampling stability cannot be replaced by "
                "a single calibrated posterior (P >= 0.999 without resampling gave 14 false edges and 46/51 state "
                "errors on parent-free f3c2, where two full sibs in M2 beat single-donor alternatives by up to "
                "+58.8 nats), nor by global variance scaling or Student-t / Bayesian-bootstrap calibrators (adq "
                "recall collapsed to 0-18/98); at RELEASE_POSTERIOR they withheld every true edge of adq (lab433 "
                "arm s1, 33 -> 0); a single unified 0.90/0.95 cutoff dropped rc2_tromau (72 -> 62) and adq "
                "(98 -> 92)."
            ),
        },
    )
    orientation_reversal_probability: float = field(
        default=RELEASE_ERROR,
        metadata={
            "provenance": (
                "The release error budget (science/shared/parameters.py): a released edge needs full-data "
                "orientation log odds >= RELEASE_LOG_ODDS. No released edge on the test designs lay between "
                "the former ln 49 and ln 999 (lab433 arm o: byte-identical outputs on tc, tc3, ti2, ti10, adq)."
            ),
        },
    )
    # Candidate sets carry this much empirical bootstrap configuration support mass within the called state.
    support_set_coverage: float = field(
        default=0.95,
        metadata={
            "provenance": (
                "PD18/PD20/PD21; empirical bootstrap configuration-support mass 0.95 retained within the called "
                "state (falling back to finite full-data softmax only when bootstrap counts in that state are all "
                "zero), including boundary ties. Untempered full-data softmax collapsed onto 1-2 rows with 0/3 "
                "truth coverage on ambiguous simulated calls."
            ),
        },
    )
