"""LS07: context snaps, selection-aware one-bit steps after the GEM (docs/methods/selection.md#ls07).

Spec: build exact one-bit gains, exclude flips that would collide rows, examine the matched context pairs; a
proposal's bound is its exact likelihood gain plus the matched pair's edit-code saving; stop if the largest bound does
not clear the decision tolerance; accept only a real selection improvement; frequencies are refitted once a run of
steps leaves no proposal; a fit with snaps is not a conditional fixed point.
"""

import math

import numpy as np
import pytest

import selection_ls_builders as B
from haplotype_reconstruction.science.selection.fit import fit_fixed
from haplotype_reconstruction.science.selection.objective import ContextFounders, coded_regularizer, regularizer
from haplotype_reconstruction.science.selection.parameters import PathSearchParameters

pytestmark = pytest.mark.method_unit("ls07")

CONFIG = PathSearchParameters()


def _data(seed, blind=(3, 7), length=12):
    """K = 2 data where the sites in ``blind`` are observed in no sample (their alleles carry no likelihood)."""
    rng = np.random.default_rng(400 + seed)
    d = B.simulate_block(rng, n=24, length=length, k=2, depth=5.0)
    d["observed"][:, list(blind)] = False
    d["gl"][:, list(blind)] = 1.0 / 3.0
    d["prepared"] = B.prepared(d["gl"], d["observed"], B.intervals(rng, length))
    return d


def _fit(start, d, founders):
    context = ContextFounders(founders)
    selection = lambda p, f, ll: ll + coded_regularizer(p, f, context)  # noqa: E731
    return fit_fixed(start, None, d["prepared"], CONFIG, selection=selection, context=context), context


def test_uninformed_alleles_snap_to_the_claiming_founder():
    """The GEM leaves alleles at sites without data wherever the start put them; the selection objective prefers the
    claiming context founder's calls there, by the edit-code saving."""
    d = _data(0)
    truth = d["founders"]
    start = truth.copy()
    start[0, [3, 7]] ^= 1  # wrong at both blind sites
    fit, context = _fit(start, d, truth[:1].copy())
    np.testing.assert_array_equal(fit.panel, truth)
    assert fit.context_snaps == 2
    assert not fit.converged
    _claimed, free, description = context.claims(fit.panel)
    # row 0 now an exact copy of its founder (edit code 0): the description is the one free row's own code
    assert free == 1
    np.testing.assert_allclose(description, fit.panel.shape[1] * math.log(2.0), rtol=1e-9)
    np.testing.assert_allclose(
        fit.selected_selection, fit.log_likelihood + regularizer(fit.panel, fit.frequencies, description), rtol=1e-9
    )


def test_flips_that_would_make_rows_equal_are_not_proposed():
    """Rows r1 and r2 differ only at a blind site; two context founders equal to r1 claim both rows (the duplicate
    claims r2 at one edit). Snapping r2 to its founder would duplicate r1, so no snap is taken."""
    rng = np.random.default_rng(401)
    r1 = rng.integers(0, 2, size=12)
    d = B.simulate_block(rng, founders=r1[None, :], copies=np.zeros((24, 2), dtype=np.int64), depth=5.0)
    d["observed"][:, 5] = False
    d["gl"][:, 5] = 1.0 / 3.0
    d["prepared"] = B.prepared(d["gl"], d["observed"], B.intervals(rng, 12))
    r2 = r1.copy()
    r2[5] ^= 1
    start = np.vstack([r1, r2])
    fit, _context = _fit(start, d, np.vstack([r1, r1]))
    assert fit.context_snaps == 0
    assert {row.tobytes() for row in fit.panel} == {r1.tobytes(), r2.tobytes()}


def test_no_snap_when_the_data_outweigh_the_code_saving():
    """A context founder differing from a row at well-observed sites where the data support the row: every bound is
    negative (likelihood loss far above the edit saving), so the largest does not clear the decision tolerance."""
    d = _data(2)
    truth = d["founders"]
    observed_sites = np.flatnonzero(d["observed"].sum(axis=0) >= 20)[:2]
    founder = truth[:1].copy()
    founder[0, observed_sites] ^= 1
    fit, _context = _fit(truth, d, founder)
    assert fit.context_snaps == 0
    np.testing.assert_array_equal(fit.panel, truth)


def test_a_snap_is_bounded_by_the_data_gain_not_the_free_rows_prior():
    """A claimed row's own code is not part of the description, so a snap's bound is the exact data gain plus the
    edit-code saving. Row 01 (site 1 ALT on strong evidence, site 0 without data, where the context-free fit leaves
    the cohort's more frequent allele), context founder 11, cohort ALT frequencies 0.05 and 0.01: the founder claims
    the row (log 3 nats of edit code against 4.7 nats as a free row), and snapping site 0 to the founder's call gains
    log 3 nats (log V(2, 1) - log V(2, 0)); the free-row prior's change (log 0.05 / 0.95, about -2.9 nats) must not
    block it."""
    from haplotype_reconstruction.science.shared.copying_model import PreparedBlock

    n, length = 6, 2
    gl = np.full((n, length, 3), 1.0 / 3.0)
    gl[:, 1] = [1e-6, 1e-6, 1.0 - 2e-6]  # every sample reads ALT/ALT at site 1
    observed = np.zeros((n, length), dtype=bool)
    observed[:, 1] = True
    f = np.array([0.05, 0.01])
    cohort = np.ascontiguousarray(np.broadcast_to(np.stack([(1 - f) ** 2, f**2], axis=-1), (n, length, 2)))
    prepared = PreparedBlock(gl, observed, np.full(length - 1, 1e-4), 2.0, 0.01, cohort=cohort)
    context = ContextFounders(np.array([[1, 1]]), site_frequency=prepared.site_frequency)
    selection = lambda p, fr, ll: ll + coded_regularizer(p, fr, context)  # noqa: E731
    fit = fit_fixed(np.array([[0, 1]]), None, prepared, CONFIG, selection=selection, context=context)
    np.testing.assert_array_equal(fit.panel, [[1, 1]])
    assert fit.context_snaps == 1
