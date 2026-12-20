"""rl20 conditional two-source selection and bounded bootstrap replay."""

import numpy as np
import pytest

from haplotype_reconstruction.science.relatedness import ancestry, rate
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters, RateParameters
from haplotype_reconstruction.science.relatedness.run import ContigTerms, concatenate_terms
from haplotype_reconstruction.science.relatedness.terms import family_terms, scaled_likelihoods

pytestmark = pytest.mark.method_unit("rl20")


def _backcross(seed, n, sites=320):
    """Known AB × AA at 4 cM/Mb, two sequenced parents, source frequencies and membership fixed."""
    rng = np.random.default_rng(seed)
    pos = np.arange(sites, dtype=np.float64) * 500_000.0
    coord = pos * 4e-8
    def transmitted_copy():
        flips = rng.random((n, sites - 1)) < -0.5 * np.expm1(-2 * np.diff(coord))
        return np.concatenate((rng.integers(2, size=(n, 1)), flips), axis=1).cumsum(axis=1) % 2

    active = transmitted_copy()
    freq = np.repeat([[0.01], [0.99]], sites, axis=1)
    u = rng.binomial(1, freq)
    v = rng.binomial(1, freq[[0, 0]])
    kids = u[active, np.arange(sites)] + v[transmitted_copy(), np.arange(sites)]
    geno = np.vstack((u.sum(axis=0), v.sum(axis=0), kids))
    gl = np.full((n + 2, sites, 3), 1e-5)
    np.put_along_axis(gl, geno[..., None], 1.0, axis=2)
    observed = np.ones_like(geno, dtype=np.bool_)
    child, lp, lpo = family_terms(gl, observed, np.full(sites, 0.5))
    raw = ContigTerms(child, lp, lpo, coord, pos, scaled_likelihoods(gl, observed), observed)
    params = FamilyParameters(source_populations=2)
    shares = np.array(params.source_shares)
    classes = ancestry.class_types(shares)
    mix = ancestry.class_shares(shares, classes)
    model = ancestry.SourceModel(shares, classes, (freq,), mix[[2, 0] + [1] * n], 0., (), 0, sites)
    terms = ancestry.apply_sources((raw,), model, params)
    return concatenate_terms(tuple(map(str, range(n + 2))), ("a",), terms, params, model)


def _pair_table(terms, *, hold_out, params):
    rows = np.arange(2, len(terms.child), dtype=np.int64)
    slots = (0, 1)
    plans = [(0, rows, slots, "two_indicator", np.array([[2, 3]], dtype=np.int64))]
    fitting = rows[2:] if hold_out else rows
    weights = {0: rate._class_weights(terms, fitting, slots)}
    tables, _, sites = rate._tabulate_plans(
        terms, plans, weights, np.zeros(len(terms.positions), dtype=np.int64), 1, params, 1, include_units=False,
    )
    return tables[0][0], float(sites[0][0])


def test_two_source_rate_gate_conditions_on_the_all_sibling_fit():
    terms = _backcross(44817, 2)
    params = RateParameters(error_rates=(0.,), artefacts=((0., 20.),))
    current, count = _pair_table(terms, hold_out=False, params=params)
    _, held_count = _pair_table(terms, hold_out=True, params=params)
    assert count > len(terms.positions) // 2
    assert held_count == 0
    # The production fit uses those all-member class weights even with zero other siblings.
    fitted = rate._family_tables(terms, np.array([-1, -1, 0, 0]), np.array([[0, 1]]), params, 1)
    # Soft site weighting yields continuous effective site count matching single-pair tabulation.
    np.testing.assert_allclose(fitted[0].sites, count, rtol=1e-9, atol=1e-10)
    # Unit summation can reorder floating additions while retaining the same rate profile.
    np.testing.assert_allclose(fitted[0].table[0], current, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("budget", [128, 384])
def test_anonymous_rate_tables_remove_full_chain_replays(monkeypatch, tmp_path, budget):
    import errno
    import os
    import tempfile

    from haplotype_reconstruction.stages.relatedness import families_task

    terms = _backcross(44817, 2)
    params = RateParameters(
        rate_points=12, error_rates=(0., 0.01), artefacts=((0., 20.),), minimum_interval_units=2,
        minimum_determined_sites=20., bootstrap_replicates=30,
    )
    args = terms, np.array([-1, -1, 0, 0]), np.array([[0, 1]]), params
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(rate, "_UNIT_TABLE_BUDGET_BYTES", budget)
    tabulate = rate._tabulate_plans
    calls = []

    def counted(*a, **kwargs):
        calls.append(kwargs.get("unit_window"))
        return tabulate(*a, **kwargs)

    monkeypatch.setattr(rate, "_tabulate_plans", counted)
    ref = rate.estimate_rate(*args)
    replays = len(calls)
    assert replays > 2 and ref.interval_kind == "family_unit"
    calls.clear()
    mapped = rate.estimate_rate(*args, unit_workspace=families_task._rate_scratch)
    assert len(calls) == 2  # point fit plus one tabulation over all estimated units

    def no_space(*_):
        raise OSError(errno.ENOSPC, "no reservation")

    monkeypatch.setattr(os, "posix_fallocate", no_space)
    calls.clear()
    fallback = rate.estimate_rate(*args, unit_workspace=families_task._rate_scratch)
    assert len(calls) == replays
    for got in (mapped, fallback):
        assert (got.status, got.interval_kind, got.gate_passed) == (ref.status, ref.interval_kind, ref.gate_passed)
        # Equivalent table sums can differ by rounding from different chunking.
        np.testing.assert_allclose(got.estimate, ref.estimate, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(got.interval, ref.interval, rtol=1e-9, atol=1e-10)
    assert not list(tmp_path.iterdir())


def test_canonical_ties_do_not_trigger_extra_mapped_tabulations(monkeypatch):
    from haplotype_reconstruction.stages.relatedness import families_task

    # Repeated families and units, equal summary profiles with distinct sorted rows.
    x = np.array([[1., -2., 2., 4.], [4., 2., -2., 1.]])
    values = np.tile(np.stack([x, x[:, [0, 2, 1, 3]]], axis=1), (2, 4, 1)).reshape(4, 8, 1, 1, 4)
    params = RateParameters(
        rate_points=4, error_rates=(0.,), artefacts=((0., 20.),), minimum_interval_units=3,
        bootstrap_replicates=8,
    )
    grid = rate.rate_grid(params)
    ref, kind = rate._bootstrap(values, grid, params)
    monkeypatch.setattr(rate, "_UNIT_TABLE_BUDGET_BYTES", 600)  # same RNG draws
    calls = []

    def fill(*args, unit_output, **kwargs):
        calls.append(unit_output[0].shape)
        unit_output[0][:] = values

    monkeypatch.setattr(rate, "_tabulate_plans", fill)
    got, got_kind, occupied = rate._bootstrap_streamed(
        None, [(f,) for f in range(4)], {}, None, 8, values.sum(axis=1, keepdims=True),
        grid, params, 1, None, unit_workspace=families_task._rate_scratch,
    )
    assert calls == [values.shape] and got_kind == kind and occupied == 8
    # Bootstrap sums can be associated differently in the two implementations.
    np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-10)
