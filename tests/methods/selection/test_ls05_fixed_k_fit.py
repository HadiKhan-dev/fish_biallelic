"""LS05: fixed-K GEM fit (docs/methods/selection.md#ls05).

Spec: canonicalise the start; the first update is a frequency step; joint GEM steps flip at most one founder per site;
exact one-bit escapes at stationary points; a flip that would make two rows equal stops the fit (a K change belongs to
the outer search); the update backstop is reported; the stopping rule requires no improving one-bit flip and no
frequency gain above the tolerance; the endpoint is returned in canonical (lexicographic) row order with frequencies
and posteriors permuted together; reported allele probabilities are the exact one-bit conditional posteriors.
"""

import numpy as np
import pytest

import selection_ls_builders as B
from haplotype_reconstruction.science.selection.fit import canonical, fit_fixed
from haplotype_reconstruction.science.selection.objective import regularizer
from haplotype_reconstruction.science.selection.parameters import PathSearchParameters
from haplotype_reconstruction.science.shared.copying_model import EXACT, PathWorkspace, log_likelihood

pytestmark = pytest.mark.method_unit("ls05")

CONFIG = PathSearchParameters()


def _data(seed, k=3, n=40, length=20, depth=6.0):
    rng = np.random.default_rng(200 + seed)
    d = B.simulate_block(rng, n=n, length=length, k=k, depth=depth)
    d["intervals"] = B.intervals(rng, length)
    d["prepared"] = B.prepared(d["gl"], d["observed"], d["intervals"])
    start = d["founders"].copy()
    cells = rng.choice(start.size, size=3, replace=False)
    start.flat[cells] ^= 1
    d["start"] = start
    return d


def _map_step(panel, f, d):
    """One MAP EM frequency step of the reference E-step (one extra count spread uniformly; the regularizer's
    shrinkage is its log prior)."""
    rates = B.redraw_probabilities(d["intervals"], 3.0)
    ref = B.forward_backward(panel, f, d["gl"], d["observed"], rates, 0.01)
    counts = (B.occupancy(ref["posterior"])[:, 0] + ref["destinations"])[:-1]
    return (counts + 1.0 / len(panel)) / (counts.sum() + 1.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fit_recovers_the_truth_from_a_perturbed_start(seed):
    d = _data(seed)
    fit = fit_fixed(d["start"], None, d["prepared"], CONFIG)
    np.testing.assert_array_equal(fit.panel, d["founders"])  # simulated founders are already in canonical order
    assert fit.converged and fit.termination == "conditional_fixed_point"
    assert fit.selected == "endpoint"


@pytest.mark.parametrize("seed", [0, 1])
def test_endpoint_is_a_conditional_fixed_point_with_canonical_rows(seed):
    d = _data(seed)
    perm = np.array([2, 0, 1])
    fit = fit_fixed(d["start"], None, d["prepared"], CONFIG)
    again = fit_fixed(d["start"][perm], None, d["prepared"], CONFIG)
    # The start is canonicalised first, so start row order cannot matter (the same computation: exact).
    np.testing.assert_array_equal(again.panel, fit.panel)
    np.testing.assert_array_equal(again.frequencies, fit.frequencies)
    assert np.all(np.diff([int("".join(map(str, row)), 2) for row in fit.panel]) > 0)  # lexicographic rows
    np.testing.assert_allclose(fit.frequencies.sum(), 1.0, rtol=1e-9)
    # No improving one-bit flip at the endpoint...
    exact = PathWorkspace(3, d["prepared"]).state(fit.panel, fit.frequencies, EXACT)["conditional_flip_gains"]
    assert exact.max() <= CONFIG.tolerance
    # ...and no frequency step gaining more than a few tolerances (EM gains shrink geometrically near the fixed point).
    step = _map_step(fit.panel, fit.frequencies, d)
    gain = log_likelihood(fit.panel, step, d["prepared"]) + regularizer(fit.panel, step) - fit.objective
    assert gain <= 10 * CONFIG.tolerance
    # The fit never lowers the objective of its canonical start (beyond accumulated tolerances).
    rows, mass = canonical(d["start"])
    start_objective = log_likelihood(rows, mass, d["prepared"]) + regularizer(rows, mass)
    assert fit.objective >= start_objective - 1e-4


def test_reported_posteriors_are_the_exact_one_bit_conditionals():
    d = _data(3, k=2, n=14, length=8, depth=2.0)
    fit = fit_fixed(d["start"][:2], None, d["prepared"], CONFIG)
    rates = B.redraw_probabilities(d["intervals"], 3.0)
    gains = B.exact_flip_gains(fit.panel, fit.frequencies, d["gl"], d["observed"], rates, 0.01)
    current = 1.0 / (1.0 + np.exp(gains))  # P(current allele) = L / (L + L_flipped)
    expected_alt = np.where(fit.panel == 1, current, 1.0 - current)
    # Probabilities from sums of O(10) logs: 1e-9 absolute is far above rounding.
    np.testing.assert_allclose(fit.allele_probability, expected_alt, rtol=1e-9, atol=1e-9)
    ref = B.forward_backward(fit.panel, fit.frequencies, d["gl"], d["observed"], rates, 0.01)
    np.testing.assert_allclose(fit.occupancy, B.occupancy(ref["posterior"])[:-1], rtol=1e-9, atol=1e-9)


def test_flip_making_rows_equal_stops_the_fit():
    """All samples copy one founder r. A start [r, r'] with r' = r except at one site wants to flip r' to r, which
    would duplicate a row: the fit stops (K changes belong to the outer search), unconverged, with K = 2 kept."""
    rng = np.random.default_rng(5)
    length = 12
    r = rng.integers(0, 2, size=length)
    d = B.simulate_block(rng, founders=r[None, :], copies=np.zeros((20, 2), dtype=np.int64), depth=1.5)
    other = r.copy()
    site = int(np.argmax(d["observed"].sum(axis=0)))
    other[site] ^= 1
    prepared = B.prepared(d["gl"], d["observed"], B.intervals(rng, length))
    fit = fit_fixed(np.vstack([r, other]), None, prepared, CONFIG)
    assert fit.termination == "row_collision_requires_outer_selection"
    assert not fit.converged
    assert len(fit.panel) == 2 and not np.array_equal(fit.panel[0], fit.panel[1])


def test_update_backstop_is_reported():
    d = _data(4)
    rng = np.random.default_rng(1)
    start = B.distinct_rows(rng, 3, d["founders"].shape[1])
    tight = PathSearchParameters(update_backstop_base=1, update_backstop_per_founder=0, update_backstop_per_site=0)
    fit = fit_fixed(start, None, d["prepared"], tight)
    assert fit.termination == "update_backstop" and fit.update_backstop
    assert not fit.converged
    np.testing.assert_array_equal(fit.panel, canonical(start)[0])  # one update: the frequency step only
    assert CONFIG.update_backstop(3, 20) == 20 + 4 * 2 + 2 * 5  # documented backstop 20 + 4*ceil(log2(max(2, K))) + 2*ceil(log2(max(2, L)))


def test_sample_order_and_allele_coding_do_not_change_the_endpoint():
    d = _data(6)
    fit = fit_fixed(d["start"], None, d["prepared"], CONFIG)
    perm = np.random.default_rng(2).permutation(len(d["gl"]))
    shuffled = fit_fixed(d["start"], None, B.prepared(d["gl"][perm], d["observed"][perm], d["intervals"]), CONFIG)
    np.testing.assert_array_equal(shuffled.panel, fit.panel)
    # Tolerance above float ULP/FMA/SIMD drift across sample/allele reordering, well below objective decision scale.
    np.testing.assert_allclose(shuffled.log_likelihood, fit.log_likelihood, rtol=1e-9, atol=1e-10)
    swapped = fit_fixed(1 - d["start"], None, B.prepared(d["gl"][..., ::-1], d["observed"], d["intervals"]), CONFIG)
    np.testing.assert_array_equal(swapped.panel, canonical(1 - fit.panel)[0])
    np.testing.assert_allclose(swapped.objective, fit.objective, rtol=1e-9, atol=1e-10)
