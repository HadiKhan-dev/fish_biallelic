"""Parameters for the painting-based map scale estimate."""

from __future__ import annotations
from ..shared.parameters import RELEASE_LOG_ODDS

from dataclasses import dataclass, field

import numpy as np

from ...core.errors import SettingsError

# [genetic_map] rate_estimate: what the estimated recombination rates may change (DESIGN_RELEASE section 1).
RATE_ESTIMATE_MODES = ("veto", "ignore", "adopt")


@dataclass(frozen=True)
class MapScaleParameters:
    """The painting-based genome-wide recombination rate and its use by the material rule (4.19, DESIGN_MAPSCALE
    rev 5, DESIGN_RELEASE).

    One rate in cM/Mb (Morgans per bp = rate 1e-8) for the fallback stretches of the working map (contigs without a
    map file, stretches beyond a file's knots), estimated after painting from per-sib transmission frames of the
    relatedness families (error-run chain on the painting's own emissions). It never changes the working map of any
    stage; it decides only which material regime the pedigree applies (``mode``). Grids and guard constants are the
    rev-5 frozen estimator's (md5 404a44b6); the gate replaces rev 5's contig rule by information and material
    criteria (owner, 13 Nov: no count of chromosomes decides).
    """

    mode: str = field(
        default="veto",
        metadata={
            "provenance": (
                "Owner, 14 Nov 2026 ([genetic_map] rate_estimate): veto (default) releases only what both the working "
                "map's and the estimated map's regimes release; ignore reports the estimate only; adopt uses the "
                "estimated map's regime alone when its interval excludes the working rate (test-agree, review3 "
                "MUST-FIX 2), else both."
            ),
        },
    )
    guard_nats: float = field(
        default=RELEASE_LOG_ODDS,
        metadata={
            "units": "nats",
            "provenance": (
                "The release budget as log odds. The former cutoffs were 10 nats for the map-scale guard "
                "and ln 1000 for sibling withholding."
            ),
        },
    )
    target_share: float = field(
        default=0.2,
        metadata={
            "units": "fraction",
            "provenance": (
                "Rev 4 G4 (ii): a target is removed only when at least 20 % of its frames are posterior non-full-sib; "
                "the share criterion prevents selection on crossover counts (review R4 note 1)."
            ),
        },
    )
    target_iterations: int = field(
        default=12,
        metadata={"provenance": "Rev 4: at most 12 target-test rounds (one removal per family and round)."},
    )
    rate_grid: tuple[float, float, int] = field(
        default=(0.1, 50.0, 141),
        metadata={
            "units": "cM/Mb",
            "provenance": (
                "Rev 2-5: log-spaced rate grid (low, high, points) of the misfit-weight fit; the error-run chain "
                "uses every second point (71, log step 0.089) with 3-point parabolic refinement matching continuous "
                "1D MLE within 0.033%-0.135% (<= 0.14%) across all 7 fitted runs with 0 route or CI changes. An "
                "estimate at either end is at the grid edge."
            ),
        },
    )
    coarse_rate_grid_spec: tuple[float, float, int] = field(
        default=(0.2, 50.0, 29),
        metadata={
            "units": "cM/Mb",
            "provenance": (
                "Rev 4: the coarse log grid (low, high, points) of the relationship tests' nuisance rate; refining "
                "with pair_error_rates to 31 x 61 (eps in [1e-4, 0.45], r in [0.05, 100]) changes 0/8 runs' "
                "exclusions."
            ),
        },
    )
    misfit_weights: tuple[float, ...] = field(
        default=(0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 0.03, 0.1, 0.3),
        metadata={
            "units": "probability",
            "provenance": (
                "Rev 3: weight delta of the misfit column (mean over all state pairs: panel or painting misfit) "
                "mixed into each frame emission; profiled by maximum likelihood (strictly interior on all "
                "multi-unit runs, delta in {3e-4, 1e-3, 1e-2}; forcing delta = 0 or painting.robustness_epsilon "
                "induces -8.8% on f3c2 to +6.2% on famhsd and adq)."
            ),
        },
    )
    pair_error_rates: tuple[float, ...] = field(
        default=(0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2),
        metadata={
            "units": "probability",
            "provenance": (
                "Rev 2: observation error grid of the pair-test chains; refining to 31 x 61 changes 0/8 runs' "
                "exclusions, whereas replacing with painting.robustness_epsilon alters exclusions on 3/8 runs "
                "(k8_2x: 1, d3p_f0: 5, famhsd: 2; painted-track mismatch on TroMau is 0.05 vs "
                "robustness_epsilon 0.0025)."
            ),
        },
    )
    target_entry_rates: tuple[float, ...] = field(
        default=(0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1),
        metadata={
            "units": "probability per frame",
            "provenance": (
                "Rev 4 G4 (ii): entry grid of a track leaving its parents' classes (0 = the full-sib chain); "
                "widening/refining entry x exit to 11 x 10 gives 8/8 identical pass-0 target removals."
            ),
        },
    )
    target_exit_rates: tuple[float, ...] = field(
        default=(3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3),
        metadata={
            "units": "probability per frame",
            "provenance": (
                "Rev 4 G4 (ii): exit grid of such an excursion; widening/refining entry x exit to 11 x 10 gives "
                "8/8 identical pass-0 target removals."
            ),
        },
    )
    error_run_starts: tuple[float, ...] = field(
        default=(0.0, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2),
        metadata={
            "units": "probability per frame",
            "provenance": (
                "Rev 4 er: start probability eps of an error run (the shown state leaves the true transmission "
                "state); eps = 0 is the 4-state chain; profiled by maximum likelihood."
            ),
        },
    )
    error_run_ends: tuple[float, ...] = field(
        default=(0.02, 0.1, 0.4),
        metadata={
            "units": "probability per frame",
            "provenance": (
                "Rev 4 er: end probability xi of an error run (mean length <= 50 frames); extending below 0.02 "
                "(to 0.005) absorbs true crossovers, biasing f3c2 down -18.7% (1.153 -> 0.937 cM/Mb) and widening "
                "TroMau's lower CI (0.325 -> 0.270)."
            ),
        },
    )
    consistency_alpha: float = field(
        default=0.01,
        metadata={
            "units": "probability",
            "provenance": (
                "Rev 5 R5.2: family-wise level of the family-consistency goodness-of-fit diagnostic (Bonferroni "
                "over active families, t(df) reference of the quasi-likelihood z on material units; distinct from "
                "RELEASE_ERROR = 0.001 because Type I error falls back safely to working_map). Null calibration: "
                "1 of 65 development genomes and 1 of 126 simulated genomes refused (0.0%-0.9% null refusal; all 7 "
                "fitted validation runs have max|z| <= 1.91 vs z_crit >= 3.22, min p = 0.062). Tightening to 0.001 "
                "raises missed 2x-2.5x outlier families 2.9x-6.6x in 1,000-rep MC (6.1% -> 23.5% at U = 15, F = 4) and "
                "collapses 2-family outlier refusal (adq 4x: 85.7% -> 4.8%; d3p_f0 3x: 60.0% -> 0.0%)."
            ),
        },
    )
    drop_margin: float = field(
        default=1.25,
        metadata={
            "provenance": (
                "Rev 4/5: with three or more families the most deviant family is dropped when |z| exceeds 1.25 "
                "z_crit (an identifiable outlier, e.g. a guard failure), and the test repeats. In 1,000-rep MC "
                "1.25 cuts silent clean-family drops 10x vs 1.0 under overdispersed null (1.0% -> 0.1%) while "
                "beating 1.5 on outlier recovery (77.2% vs 48.9%) and RMSE (0.1017 vs 0.1088)."
            ),
        },
    )
    bootstrap_replicates: int = field(
        default=2000,
        metadata={"provenance": "Rev 5 B_J: percentile-bootstrap replicates of the joint interval (count)."},
    )
    minimum_interval_units: int = field(
        default=5,
        metadata={
            "provenance": (
                "The joint interval needs at least five equal-material units (working Morgans of frame axis) and two "
                "families: a percentile bootstrap over fewer units is degenerate. The same minimum as the relatedness "
                "estimate's (RateParameters.minimum_interval_units) and the pedigree's assessable material; it "
                "replaces rev 5's >= 5 contigs (owner, 13 Nov 2026). On the 195 lab genomes no adopted or usable "
                "estimate had fewer than 5 units (matrix f3: 3 units, refused by R2 and the usable floor)."
            ),
        },
    )
    bootstrap_seed: int = field(
        default=20261114,
        metadata={"provenance": "Fixed seed of the joint bootstrap (integer, rev 5's); the interval is reproducible."},
    )
    minimum_events: float = field(
        default=60.0,
        metadata={
            "units": "expected crossovers",
            "provenance": (
                "Rev 4/5 R2: adoption needs 60 expected crossovers on the kept families (2 x frame span x rate): "
                "about a 25 % half-width (R3) at Poisson precision; the information criterion that replaces rev 5's "
                ">= 5 contigs together with the material-unit interval (DESIGN_RELEASE section 4)."
            ),
        },
    )
    maximum_half_width: float = field(
        default=0.25,
        metadata={
            "units": "fraction",
            "provenance": "Rev 4/5 R3: adoption needs a joint 95 % interval half-width of at most 25 % of the estimate.",
        },
    )
    usable_minimum_events: float = field(
        default=20.0,
        metadata={
            "units": "expected crossovers",
            "provenance": (
                "Review3 SHOULD-FIX 4: a non-adopted estimate may still take part in the veto only with 20 expected "
                "crossovers and an interval whose lower end lies above the grid floor; every dev and held-out "
                "fallback had >= 46, the two V5 scaffold cells that decided on 19 and 4 events (interval lower end on "
                "the floor) are refused."
            ),
        },
    )

    def __post_init__(self) -> None:
        if self.mode not in RATE_ESTIMATE_MODES:
            raise SettingsError(f"rate_estimate must be one of {', '.join(RATE_ESTIMATE_MODES)}")

    def rate_grid_values(self) -> np.ndarray:
        """The fine log grid (cM/Mb)."""
        low, high, points = self.rate_grid
        return np.exp(np.linspace(np.log(low), np.log(high), int(points)))

    def error_run_grid(self) -> np.ndarray:
        """The error-run chain's rate grid: every second fine point (cM/Mb), contiguous."""
        return np.ascontiguousarray(self.rate_grid_values()[::2])

    def coarse_rate_grid(self) -> np.ndarray:
        """The relationship tests' coarse log grid (cM/Mb)."""
        low, high, points = self.coarse_rate_grid_spec
        return np.exp(np.linspace(np.log(low), np.log(high), int(points)))
