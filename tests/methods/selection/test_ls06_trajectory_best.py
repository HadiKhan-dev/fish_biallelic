"""LS06: trajectory-best selection with frequency-only refit (docs/methods/selection.md#ls06).

Spec: track the earliest strictly best selection state along the fit trajectory and adopt it only if it clears the
endpoint by the decision tolerance; refit frequencies with the panel fixed, stopping where one EM step would not rise
by more than the tolerance (or at the cap), accelerated by SQUAREM whose fixed points are EM's; the returned model
objective and the context selection objective stay separate.
"""

import numpy as np
import pytest

import selection_ls_builders as B
from haplotype_reconstruction.science.selection.fit import canonical, fit_fixed, refit_frequencies
from haplotype_reconstruction.science.selection.objective import regularizer
from haplotype_reconstruction.science.selection.parameters import PathSearchParameters
from haplotype_reconstruction.science.selection.path_model import COUNTS, PathWorkspace, log_likelihood

pytestmark = pytest.mark.method_unit("ls06")

CONFIG = PathSearchParameters()


def _data(seed, k=3, n=30, length=14, depth=1.0):
    rng = np.random.default_rng(300 + seed)
    d = B.simulate_block(rng, n=n, length=length, k=k, depth=depth, frequencies=[0.6, 0.3, 0.1][:k])
    d["intervals"] = B.intervals(rng, length)
    d["prepared"] = B.prepared(d["gl"], d["observed"], d["intervals"])
    d["rates"] = B.redraw_probabilities(d["intervals"], 3.0)
    return d


def _em_step(panel, f, d):
    ref = B.forward_backward(panel, f, d["gl"], d["observed"], d["rates"], 0.01)
    counts = (B.occupancy(ref["posterior"])[:, 0] + ref["destinations"])[:-1]
    return (counts + 1.0 / len(panel)) / (counts.sum() + 1.0)


def _value(panel, f, d):
    return B.loglik(panel, f, d["gl"], d["observed"], d["rates"], 0.01).sum() + regularizer(panel, f)


@pytest.mark.parametrize("seed", [0, 1])
def test_frequency_refit_stops_at_the_em_fixed_point(seed):
    """Low depth (1x), where EM converges slowly and SQUAREM extrapolates. The refit ends where one plain EM step
    rises by at most the tolerance, at the fixed point plain EM reaches."""
    d = _data(seed)
    panel = d["founders"]
    workspace = PathWorkspace(len(panel), d["prepared"])
    f0 = np.full(len(panel), 1.0 / len(panel))
    score0 = workspace.state(panel, f0, COUNTS)["log_likelihood"]
    tolerance = 1e-9
    value_of = lambda f, s: s + regularizer(panel, f)  # noqa: E731
    f, score, value, accepted = refit_frequencies(panel, f0, score0, value_of, workspace, tolerance, 1000)
    assert accepted > 0 and value >= value_of(f0, score0)
    np.testing.assert_allclose(score, log_likelihood(panel, f, d["prepared"]), rtol=1e-9)
    # Stopping rule: one plain EM step from the result does not rise by more than the tolerance (1e-9 nats; the
    # values are O(100) nats, whose rounding is ~1e-13).
    step = _em_step(panel, f, d)
    assert _value(panel, step, d) - _value(panel, f, d) <= tolerance + 1e-10
    # Plain EM iterated to convergence reaches the same frequencies (EM's fixed point; 1e-5 is far above the residual
    # left by a 1e-9-nat stop on these slowly converging chains and far below any meaningful frequency change).
    plain = f0
    for _ in range(3000):
        new = _em_step(panel, plain, d)
        if np.max(np.abs(new - plain)) < 1e-13:
            break
        plain = new
    np.testing.assert_allclose(f, plain, atol=1e-5)


def test_trajectory_best_not_adopted_inside_the_decision_tolerance():
    """With the fit's own objective as the selection objective the GEM ascent never leaves a state better by more
    than the decision tolerance, so the endpoint is returned (a conditional fixed point)."""
    d = _data(2, depth=4.0)
    start = d["founders"].copy()
    start[0, :3] ^= 1
    selection = lambda p, f, ll: ll + regularizer(p, f)  # noqa: E731
    fit = fit_fixed(start, None, d["prepared"], CONFIG, selection=selection)
    assert fit.selected == "endpoint" and fit.selected_update == -1
    assert fit.converged
    np.testing.assert_allclose(fit.endpoint_selection, fit.objective, rtol=1e-9)
    np.testing.assert_allclose(fit.selected_selection, fit.objective, rtol=1e-9)


def test_trajectory_best_adopted_and_refitted_when_decisively_better():
    """A selection objective that pays a bonus for the start's panel prefers the start's panel (visited before the
    first flips) by far more than the decision tolerance: that state is returned, its frequencies refitted at the fixed
    panel, not converged; the model objective stays log likelihood + regularizer."""
    d = _data(3, depth=4.0)
    start = d["founders"].copy()
    start[1, :4] ^= 1
    start_rows, _ = canonical(start)
    key = start_rows.tobytes()
    bonus = 1e4  # far above the start's likelihood deficit (hundreds of nats)
    selection = lambda p, f, ll: ll + regularizer(p, f) + (bonus if canonical(p)[0].tobytes() == key else 0.0)  # noqa: E731
    fit = fit_fixed(start, None, d["prepared"], CONFIG, selection=selection)
    assert fit.selected == "trajectory_best"
    assert not fit.converged
    np.testing.assert_array_equal(fit.panel, start_rows)
    assert fit.selected_update <= 0  # the start (-1) or its first frequency step (0): before any flip
    assert fit.selected_selection > fit.endpoint_selection + CONFIG.decision_tolerance
    # Separate objectives: the model objective has no bonus; the selection value has it.
    np.testing.assert_allclose(fit.objective, fit.log_likelihood + regularizer(fit.panel, fit.frequencies), rtol=1e-9)
    np.testing.assert_allclose(fit.selected_selection, fit.objective + bonus, rtol=1e-9)
    # Refitted frequencies: one EM step does not raise the selection value by more than the fit tolerance (a few
    # tolerances of slack for EM's geometric tail; values are O(100) nats).
    step = _em_step(fit.panel, fit.frequencies, d)
    assert _value(fit.panel, step, d) - _value(fit.panel, fit.frequencies, d) <= 10 * CONFIG.tolerance
