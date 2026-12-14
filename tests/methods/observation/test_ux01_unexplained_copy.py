"""UX01 (docs/methods/observation.md): the unexplained copy. One law (the cohort's alleles) for a sample copy that no
panel row explains, read by discovery's fit, its panel score, local selection and the pilot; one mass, one tract
process and one painting-failure process shared by the stages that price a stretch."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.ties import block_scale
from haplotype_reconstruction.science.discovery.marginal import ScoreWorkspace
from haplotype_reconstruction.science.discovery.fixed_k.fit import prepare_workspace
from haplotype_reconstruction.science.discovery.parameters import FixedKModelParameters
from haplotype_reconstruction.science.shared.copying_model import PreparedBlock
from haplotype_reconstruction.contracts.discovery import UnexplainedCopyEstimate
from haplotype_reconstruction.contracts.payload import from_payload, to_payload
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.science.shared.misfit import (
    alt_frequency, cohort_law, copy_mass_estimate, row_code, set_code, site_frequency, start_copy_mass,
)
from haplotype_reconstruction.science.shared.parameters import (
    FAILURE_LENGTH,
    FAILURE_RATE,
    TRACT_LENGTH_BP,
    TRACT_SHARE,
)

pytestmark = pytest.mark.method_unit("ux01")

# Logs and products of a handful of float64 probabilities of order 1e-3..1: 1e-9 relative (1e-10 absolute near zero)
# is far above rounding and far below a thousandth of a nat.
RTOL = 1e-9
ATOL = 1e-10


def _block(seed=3, n=14, sites=36):
    rng = np.random.default_rng(seed)
    likelihoods = rng.dirichlet((1.0, 1.0, 1.0), (n, sites))
    observed = rng.random((n, sites)) > 0.25
    observed[0] = False  # a sample without any observed site
    likelihoods[~observed] = 1.0 / 3.0
    shares = rng.dirichlet((2.0, 2.0, 2.0), (n, sites))
    cohort = np.ascontiguousarray(shares[..., [0, 2]])
    return likelihoods, observed, cohort


def _laws(likelihoods, cohort):
    q0, q2 = cohort[..., 0], cohort[..., 1]
    q1 = 1.0 - q0 - q2
    f = q2 + 0.5 * q1
    g0, g1, g2 = likelihoods[..., 0], likelihoods[..., 1], likelihoods[..., 2]
    return (1.0 - f) * g0 + f * g1, (1.0 - f) * g1 + f * g2, q0 * g0 + q1 * g1 + q2 * g2


def test_cohort_law_is_the_supplied_shares_or_the_uniform_allele_law():
    likelihoods, _observed, cohort = _block()
    law = cohort_law(cohort, likelihoods.shape[:2])
    assert_array_equal(law, cohort)  # an unchanged float64 copy
    assert law is not cohort and law.flags.writeable and law.flags.c_contiguous
    uniform = cohort_law(None, (3, 5))
    assert_array_equal(uniform, np.full((3, 5, 2), 0.25))  # stored constants
    assert_allclose(alt_frequency(uniform), 0.5, rtol=RTOL, atol=ATOL)
    assert_allclose(alt_frequency(cohort), cohort[..., 1] + 0.5 * (1.0 - cohort.sum(axis=-1)), rtol=RTOL, atol=ATOL)
    with pytest.raises(ValueError):
        cohort_law(cohort, (2, 2))


def test_discovery_fit_prices_unknown_copies_by_the_cohort_and_charges_nothing_unobserved():
    likelihoods, observed, cohort = _block()
    workspace = prepare_workspace(likelihoods, observed, FixedKModelParameters(), bin_reset=0.002, cohort=cohort)
    with_ref, with_alt, both = _laws(likelihoods, cohort)
    # Two unknown copies: the cell under the cohort genotype law; nothing at an unobserved cell.
    assert_allclose(workspace.cost_ww[observed], -np.log(both[observed]), rtol=RTOL, atol=ATOL)
    assert_array_equal(workspace.cost_ww[~observed], 0.0)  # exact: assigned zeros
    # A known allele beside one unknown copy: the copy's allele drawn from the cohort; no cap.
    unknown_cost = np.asarray(workspace.unknown_cost_by_sample).transpose(0, 2, 1)
    expected = -np.log(np.stack((with_ref, with_alt), axis=2))
    assert_allclose(unknown_cost[observed], expected[observed], rtol=RTOL, atol=ATOL)
    assert_array_equal(unknown_cost[~observed], 0.0)
    # The block's null (every sample wholly unexplained) is the sum of those cell costs.
    assert_allclose(block_scale(likelihoods, observed, cohort), workspace.cost_ww.sum(), rtol=RTOL, atol=ATOL)
    assert_allclose(workspace.ww_total_cost, workspace.cost_ww.sum(axis=1), rtol=RTOL, atol=ATOL)


def test_without_a_cohort_the_unknown_copy_is_a_fair_allele():
    likelihoods, observed, _cohort = _block(seed=5)
    workspace = prepare_workspace(likelihoods, observed, FixedKModelParameters(), bin_reset=0.002)
    g0, g1, g2 = likelihoods[..., 0], likelihoods[..., 1], likelihoods[..., 2]
    assert_allclose(workspace.cost_ww[observed], -np.log(0.25 * g0 + 0.5 * g1 + 0.25 * g2)[observed], rtol=RTOL, atol=ATOL)


def test_panel_score_and_selection_read_the_same_three_cell_likelihoods():
    likelihoods, observed, cohort = _block(seed=7)
    with_ref, with_alt, both = _laws(likelihoods, cohort)
    intervals = np.full(likelihoods.shape[1] - 1, 1e-4)
    prepared = PreparedBlock(likelihoods, observed, intervals, 2.0, 0.01, cohort=cohort)
    emissions = prepared.emissions  # [N, L, 3, 3], index 2 = an unknown copy
    assert_allclose(emissions[observed][:, 2, 2], both[observed], rtol=RTOL, atol=ATOL)
    assert_allclose(emissions[observed][:, 0, 2], with_ref[observed], rtol=RTOL, atol=ATOL)
    assert_allclose(emissions[observed][:, 2, 1], with_alt[observed], rtol=RTOL, atol=ATOL)
    assert_allclose(emissions[observed][:, 1, 1], likelihoods[observed][:, 2], rtol=RTOL, atol=ATOL)
    assert_array_equal(emissions[~observed], 1.0)  # exact: assigned ones
    # Discovery's panel score is the same copying model on the same cells (one law, one table).
    score = ScoreWorkspace(likelihoods, observed, intervals, 0.01, cohort=cohort)
    assert_array_equal(score.prepared.emissions, emissions)  # exact: the same construction from the same inputs


def test_the_copying_prior_gives_each_copy_the_shared_mass_independently():
    """The state prior pi = ((1 - w) f, w) of each homologue: a sample's two copies are unexplained independently,
    one with probability 2 w (1 - w), both with w^2."""
    w = 0.01  # a fixture mass
    likelihoods, observed, cohort = _block(seed=3)
    prepared = PreparedBlock(likelihoods, observed, np.full(likelihoods.shape[1] - 1, 1e-4), 2.0, w, cohort=cohort)
    for k in (1, 4, 9):
        pi = prepared.state_prior(np.arange(1.0, k + 1.0))
        assert_allclose(pi.sum(), 1.0, rtol=RTOL, atol=ATOL)
        assert_allclose(pi[-1], w, rtol=RTOL, atol=ATOL)
        pair = np.outer(pi, pi)
        assert_allclose(pair[-1, -1], w * w, rtol=RTOL, atol=ATOL)
        assert_allclose(pair[-1, :-1].sum() + pair[:-1, -1].sum(), 2.0 * w * (1.0 - w), rtol=RTOL, atol=ATOL)


def test_a_founder_row_is_a_haplotype_drawn_from_the_cohort():
    """The founder prior: a row's code is minus the summed log probability of its alleles at the sites' cohort ALT
    frequency (the samples' mean), a panel of K rows the sum of its rows minus log K!; an allele the data do not
    determine costs the more frequent allele's code whatever its value."""
    rng = np.random.default_rng(11)
    _likelihoods, _observed, cohort = _block(seed=11)
    frequency = site_frequency(cohort)
    assert_allclose(frequency, alt_frequency(cohort).mean(axis=0), rtol=RTOL, atol=ATOL)
    rows = rng.integers(0, 2, (3, cohort.shape[1]))
    expected = np.array([sum(-math.log(f if a else 1.0 - f) for a, f in zip(row, frequency)) for row in rows])
    assert_allclose(row_code(rows, frequency), expected, rtol=RTOL, atol=ATOL)
    assert_allclose(set_code(rows, frequency), expected.sum() - math.log(6.0), rtol=RTOL, atol=ATOL)
    # the fair allele law: K L log 2 - log K!
    assert_allclose(set_code(rows, np.full(rows.shape[1], 0.5)), 3 * rows.shape[1] * math.log(2.0) - math.log(6.0), rtol=RTOL)
    undetermined = rng.random(rows.shape) < 0.3
    mode = np.array([-math.log(max(f, 1.0 - f)) for f in frequency])
    with_mode = np.where(undetermined, mode[None, :], -np.where(rows == 1, np.log(frequency), np.log1p(-frequency)))
    assert_allclose(row_code(rows, frequency, undetermined), with_mode.sum(axis=1), rtol=RTOL, atol=ATOL)
    assert_allclose(row_code(rows ^ undetermined, frequency, undetermined), with_mode.sum(axis=1), rtol=RTOL, atol=ATOL)
    assert np.all(row_code(rows, frequency, undetermined) <= row_code(rows, frequency) + ATOL)  # the mode is the cheaper allele


def test_selection_adds_the_founder_priors_log_odds_to_its_one_bit_gains():
    """A flip of a row's allele changes the row's code by the cohort log odds of the site: local selection adds that
    change to the data's gain, so an allele the data do not inform moves to the more frequent allele."""
    from haplotype_reconstruction.science.shared.copying_model import FLIPS, PathWorkspace

    likelihoods, observed, cohort = _block(seed=13, n=10, sites=12)
    prepared = PreparedBlock(likelihoods, observed, np.full(11, 1e-4), 2.0, 0.01, cohort=cohort)
    frequency = site_frequency(cohort)
    assert_allclose(prepared.site_frequency, frequency, rtol=RTOL, atol=ATOL)
    assert_allclose(prepared.prior_log_odds, np.log(frequency / (1.0 - frequency)), rtol=RTOL, atol=ATOL)
    panel = np.random.default_rng(13).integers(0, 2, (2, 12)).astype(np.int64)
    panel[1] = 1 - panel[0]
    state = PathWorkspace(2, prepared).state(panel, np.array([0.5, 0.5]), FLIPS)
    change = (1.0 - 2.0 * panel) * prepared.prior_log_odds[None, :]  # REF -> ALT gains the log odds, ALT -> REF loses them
    assert_allclose(state["flip_gains"] - state["data_flip_gains"], change, rtol=RTOL, atol=1e-9)
    # the same change in the row codes: code(row) - code(row with the bit flipped)
    for row in range(2):
        for site in range(12):
            flipped = panel[row].copy()
            flipped[site] ^= 1
            difference = row_code(panel[row][None, :], frequency)[0] - row_code(flipped[None, :], frequency)[0]
            assert_allclose(change[row, site], difference, rtol=1e-9, atol=1e-9)


def test_every_stage_reads_the_shared_mass_tract_and_failure_process():
    from haplotype_reconstruction.science.assembly.parameters import LinkerParameters
    from haplotype_reconstruction.science.pedigree.relationship_parameters import RelationshipParameters
    from haplotype_reconstruction.science.phase.parameters import PhaseParameters
    from haplotype_reconstruction.science.selection.parameters import PathModelParameters

    # the unexplained copy's mass is no setting of any stage: estimated per contig (contracts.discovery
    # UnexplainedCopyEstimate) and read with discovery's records
    assert not hasattr(PathModelParameters(), "unknown_mass")
    linker = LinkerParameters()
    assert linker.error_fraction == TRACT_SHARE and linker.error_tract_bp == TRACT_LENGTH_BP
    phase = PhaseParameters()
    assert phase.failure_rate == FAILURE_RATE and phase.failure_length == FAILURE_LENGTH
    relationship = RelationshipParameters()
    assert not hasattr(relationship, "failure_region_rate")
    assert not hasattr(relationship, "failure_region_length")
    assert 0.0 < TRACT_SHARE < 0.5 and TRACT_LENGTH_BP > 0.0
    assert FAILURE_RATE > 0.0 and FAILURE_LENGTH > 0.0


def test_the_start_is_one_copy_among_the_cohorts_homologues():
    """Discovery and the observation pilot start from w = 1 / (2N) (no declared value): the workspace's default."""
    for samples in (1, 7, 320):
        assert start_copy_mass(samples) == 1.0 / (2.0 * samples)  # exact: one division
    likelihoods, observed, cohort = _block()
    workspace = prepare_workspace(likelihoods, observed, FixedKModelParameters(), bin_reset=0.002, cohort=cohort)
    assert workspace.unknown_copy_mass == start_copy_mass(likelihoods.shape[0])  # exact: the same expression
    explicit = prepare_workspace(likelihoods, observed, FixedKModelParameters(), bin_reset=0.002, unknown_copy_mass=0.03)
    assert explicit.unknown_copy_mass == 0.03  # exact: stored as given
    with pytest.raises(ValueError):
        prepare_workspace(likelihoods, observed, FixedKModelParameters(), bin_reset=0.002, unknown_copy_mass=0.0)


def test_the_contig_estimate_is_the_jeffreys_share_of_unknown_copies_and_round_trips():
    """(x + 1/2) / (n + 1) over the blocks' fractional unknown copies x of their copies with depth n; uninformative
    blocks (None) count nothing; the record round-trips through its payload and rejects invalid bounds."""
    from types import SimpleNamespace

    blocks = [SimpleNamespace(unknown_copies=3, copies=100), None, SimpleNamespace(unknown_copies=1, copies=60)]
    estimate = UnexplainedCopyEstimate.of(blocks)
    assert estimate.copies == 160
    assert_allclose(estimate.unknown_copies, 4.0, rtol=RTOL, atol=ATOL)
    assert_allclose(estimate.mass, 4.5 / 161.0, rtol=RTOL, atol=ATOL)
    assert_allclose(copy_mass_estimate(4.0, 160), estimate.mass, rtol=RTOL, atol=ATOL)
    assert UnexplainedCopyEstimate(0.0, 0).mass == 0.5  # exact: no copies, the prior's centre
    assert from_payload(UnexplainedCopyEstimate, to_payload(estimate)) == estimate

    # Fractional numerators are preserved with math.fsum rather than rounded per block.
    frac_blocks = [
        SimpleNamespace(unknown_copies=0.4, copies=20),
        None,
        SimpleNamespace(unknown_copies=0.4, copies=20),
    ]
    frac = UnexplainedCopyEstimate.of(frac_blocks)
    assert frac.copies == 40
    assert_allclose(frac.unknown_copies, 0.8, rtol=RTOL, atol=ATOL)
    assert_allclose(frac.mass, 1.3 / 41.0, rtol=RTOL, atol=ATOL)
    assert_allclose(copy_mass_estimate(0.8, 40), 1.3 / 41.0, rtol=RTOL, atol=ATOL)
    assert from_payload(UnexplainedCopyEstimate, to_payload(frac)) == frac

    for bad_u, bad_c in ((5.0, 4), (-1e-9, 4), (float("nan"), 4), (float("inf"), 4), (0.0, -1)):
        with pytest.raises(InvariantError):
            UnexplainedCopyEstimate(bad_u, bad_c)
