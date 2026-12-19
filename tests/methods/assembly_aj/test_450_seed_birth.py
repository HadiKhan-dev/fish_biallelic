"""4.50 (review finding 17-02): a duplicate-seed refit that ends with more paths than the incumbent is a birth.

Its settled panel is tested by ``settle`` only against its own deletions, which is not the incumbent once the refit has
moved other paths. The join now also tests it against the incumbent: the total gain must pay the path code and the
start term of every path it adds (``CountStep.growth_test``)."""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.join import count_step

from tests.methods.assembly_aj.test_aj12_aj28_search import install_panel, make_search

DOSAGES = ((0, 0),) * 4 + ((0, 2),) * 8 + ((2, 2),) * 4


def _seed_step(monkeypatch, gain_of):
    """One count step whose only route is a duplicate seed that settles at two paths, every sample gaining
    ``gain_of(charge per sample)`` nats over the one-path incumbent. Returns (search, changed, charge)."""
    search = make_search(dosages=DOSAGES)
    install_panel(search, [(0, 0)])
    base = search.baseline_scores.copy()
    cost = search.counter.code.at(2)
    charge = cost.start * len(base) + cost.threshold  # S t_2 + C_2, nats
    better = base + gain_of(charge / len(base))
    monkeypatch.setattr(
        search.counter,
        "birth",
        lambda panel, pool, forwards, scores, key=None: (
            dict(kind="birth", panel_size=len(panel), pool=len(pool), novel=0, survivors=0, exact=0, accepted=None,
                 trap_indicators=1, traps_confirmed=1),
            None,
            None,
            1,
        ),
    )
    monkeypatch.setattr(
        count_step, "refit_seeds", lambda srch, chosen, memo: [([(0, 0), (1, 1)], better, float(better.sum()), [])]
    )
    monkeypatch.setattr(
        search.counter,
        "settle",
        lambda panel, scores, key=None: (panel, scores, dict(removed_pure=0, decided=dict(ambiguous=False)), True),
    )
    changed = count_step.count_step(search, search.panel_forwards(search.selected), seeds=True)
    return search, changed, charge


@pytest.mark.method_unit("aj23")
def test_a_larger_seed_endpoint_that_does_not_pay_its_code_against_the_incumbent_is_refused(monkeypatch):
    search, changed, charge = _seed_step(monkeypatch, lambda per_sample: per_sample - 0.05)
    assert changed is False
    assert search.selected == [(0, 0)]
    assert search.count["seed_births"] == 0 and search.count["births"] == 0
    (event,) = [e for e in search.events if e.get("stage") == "count_seed"]
    # The refit improves the likelihood and its own death test passes, but the incumbent growth test refuses it
    # (BH03-05: seed_record["survives"] reflects the post-incumbent-test verdict, False).
    assert event["survives"] is False and event["likelihood_change"] > 0.0
    test = event["incumbent_test"]
    assert test["passes"] is False
    # margin = sum of gains - S t_2 - C_2 = -0.05 S; sums of 16 doubles, so far looser than rounding and far tighter
    # than the 0.05 nats per sample that decide the test.
    np.testing.assert_allclose(test["margin"], -0.05 * len(DOSAGES), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(test["sum"], charge - 0.05 * len(DOSAGES), rtol=1e-9, atol=1e-9)


@pytest.mark.method_unit("aj23")
def test_a_larger_seed_endpoint_that_pays_its_code_against_the_incumbent_is_a_birth(monkeypatch):
    search, changed, _ = _seed_step(monkeypatch, lambda per_sample: per_sample + 0.05)
    assert changed is True
    assert search.selected == [(0, 0), (1, 1)]
    assert search.count["seed_births"] == 1
    (event,) = [e for e in search.events if e.get("stage") == "count_seed"]
    assert event["incumbent_test"]["passes"] is True
    np.testing.assert_allclose(event["incumbent_test"]["margin"], 0.05 * len(DOSAGES), rtol=1e-9, atol=1e-9)


@pytest.mark.method_unit("aj23")
def test_the_incumbent_test_charges_every_added_path():
    search = make_search(dosages=DOSAGES)
    install_panel(search, [(0, 0)])
    base = search.baseline_scores.copy()
    terms = [search.counter.code.at(k) for k in (2, 3)]
    charge = sum(t.start * len(base) + t.threshold for t in terms)
    test = search.counter.growth_test(base + 1.0, base, size=3, incumbent=1)
    # One nat per sample against the code of two added paths (K = 2 and K = 3 terms): sums of 16 doubles.
    np.testing.assert_allclose(test.margin, len(base) - charge, rtol=1e-9, atol=1e-9)
    assert test.passes == (len(base) > charge)
