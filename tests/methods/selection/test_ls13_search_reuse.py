"""LS13 (accretion): whole-search reuse and block-scoped memoisation (docs/methods/selection.md#ls13).

Spec: a whole search is reused when the retained key of start, candidate bank, genotype likelihoods, observation
mask, rates, founders, unknown mass and search settings agrees; the key excludes the incumbent and memo history, and
a hit returns the incumbent before continuation; memoised fits are restored from packed state and complete their
posterior arrays by the same exact E-step.
"""

from dataclasses import replace

import numpy as np
import pytest

import selection_ls_builders as B
from haplotype_reconstruction.science.selection.parameters import PathSearchParameters
from haplotype_reconstruction.science.selection.search import LikelihoodMemo, search_input_key, search_panel

pytestmark = pytest.mark.method_unit("ls13")

CONFIG = PathSearchParameters()


@pytest.fixture(scope="module")
def case():
    rng = np.random.default_rng(900)
    d = B.simulate_block(rng, n=24, length=12, k=3, depth=4.0)
    d["intervals"] = B.intervals(rng, 12)
    d["prepared"] = B.prepared(d["gl"], d["observed"], d["intervals"])
    start = d["founders"].copy()
    start[0, :2] ^= 1
    d["start"] = start
    return d


def test_identical_inputs_reuse_the_whole_search(case):
    first = search_panel(case["start"], case["founders"], case["prepared"], CONFIG, reverse=False)
    again = search_panel(case["start"], case["founders"], case["prepared"], CONFIG, incumbent=first, reverse=False)
    assert again.search_start == "reused"
    assert again.work == (("reused_previous_search", 1),)
    assert again.fit is first.fit and again.input_key == first.input_key


def _key(case, **change):
    start, bank, founders = case["start"], case["founders"], None
    gl, observed, intervals = case["gl"], case["observed"], case["intervals"]
    unknown_mass, config, reverse = 0.01, CONFIG, False
    if "start" in change:
        start = change["start"]
    if "bank" in change:
        bank = change["bank"]
    if "gl" in change:
        gl = change["gl"]
    if "observed" in change:
        observed = change["observed"]
    if "intervals" in change:
        intervals = change["intervals"]
    if "founders" in change:
        founders = change["founders"]
    if "unknown_mass" in change:
        unknown_mass = change["unknown_mass"]
    if "config" in change:
        config = change["config"]
    prepared = B.prepared(gl, observed, intervals, unknown_mass=unknown_mass)
    return search_input_key(start, bank, prepared, config, founders, reverse)


def test_reuse_key_covers_every_declared_input(case):
    base = _key(case)
    assert _key(case) == base  # deterministic
    gl = case["gl"].copy()
    gl[0, 0, 0] *= 0.5
    observed = case["observed"].copy()
    observed[0, 0] = not observed[0, 0]
    changes = dict(
        start=case["founders"],
        bank=case["founders"][:2],
        gl=gl,
        observed=observed,
        intervals=case["intervals"] * 2.0,
        founders=case["founders"][:1].astype(np.int8),
        unknown_mass=0.02,
        config=replace(CONFIG, refits_per_kind=4),
    )
    keys = {name: _key(case, **{name: value}) for name, value in changes.items()}
    for name, key in keys.items():
        assert key != base, name


def test_key_excludes_incumbent_and_memo_history(case):
    """The key is a function of the declared inputs only: a search with a full memo and an incumbent records the same
    input key as a cold search."""
    cold = search_panel(case["start"], case["founders"], case["prepared"], CONFIG, reverse=False)
    memo = LikelihoodMemo()
    warm_up = search_panel(case["founders"], case["founders"], case["prepared"], CONFIG, memo=memo, reverse=False)
    warm = search_panel(case["start"], case["founders"], case["prepared"], CONFIG, memo=memo, incumbent=warm_up,
                        reverse=False)
    assert warm.input_key == cold.input_key
    assert warm_up.input_key != cold.input_key and warm.search_start != "reused"


def test_restored_memo_gives_the_same_outcome(case):
    memo = LikelihoodMemo()
    first = search_panel(case["start"], case["founders"], case["prepared"], CONFIG, memo=memo, reverse=False)
    restored = LikelihoodMemo(memo.state())
    second = search_panel(case["start"], case["founders"], case["prepared"], CONFIG, memo=restored, reverse=False)
    assert restored.hits["fits"] > 0  # the restored fits were used
    np.testing.assert_array_equal(second.fit.panel, first.fit.panel)
    np.testing.assert_array_equal(second.fit.frequencies, first.fit.frequencies)  # stored and read back (exact)
    np.testing.assert_allclose(second.selection_objective, first.selection_objective, rtol=1e-9)
    # Completion recomputes the posterior arrays by the E-step; tolerance above float ULP/FMA/SIMD drift, well below call scale.
    np.testing.assert_allclose(second.fit.allele_probability, first.fit.allele_probability, rtol=1e-9, atol=1e-10)
    # Packed memo state round-trips exactly.
    state = memo.state()
    again = LikelihoodMemo(state).state()
    assert set(again.fits) == set(state.fits) and again.scores == state.scores
    for key, fit in state.fits.items():
        np.testing.assert_array_equal(again.fits[key].panel.rows, fit.panel.rows)
        np.testing.assert_array_equal(again.fits[key].frequencies, fit.frequencies)
