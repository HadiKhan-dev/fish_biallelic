"""rl20: the shipped pair-table kernel against the plain chain oracle.

``rate._pair_tables_window`` is the only chain kernel the rate estimator runs (hoisted exponentials, offsets into
genome-wide arrays, a window of material units). ``tests/support/rate_reference.py`` holds the direct form: one pair's
selected-site emissions, then one forward and one reverse pass per grid point. These tests hold the shipped kernel to
it on both chain models, both float widths of the likelihood array, zero distances, the switched-off artefact process,
a contig read at an offset, a unit window narrower than the contig, and the contradictory zero-distance pair.
"""

import math

import numpy as np
import pytest
from support import rate_reference

pytestmark = pytest.mark.method_unit("rl20")

# Both sides add the same per-site log increments (values of order 1 to 1e2 per unit); they differ only in where the
# exponentials are evaluated and in the order of a few additions, so they agree to about 1e-13. 1e-9 relative and
# 1e-10 absolute is far above that and far below any difference that could move the fitted rate.
TOL = dict(rtol=1e-9, atol=1e-10)

RATES = np.array([1e-8, 5e-8, 2e-7])  # Morgans per bp
# Artefact process (start rate per bp, mean length bp): off through rho == 0 with a finite, a zero and an infinite
# length, off through a zero length with rho > 0, and on twice.
RHOS = np.array([0.0, 0.0, 0.0, 1e-6, 1e-6, 4e-6])
ELLS = np.array([20e3, 0.0, math.inf, 0.0, 200e3, 30e3])
EPSS = np.array([0.0, 0.03])


def _contig(seed, samples=5, sites=48, units=4, favoured=None):
    """Random family terms on one contig: parental law ``base`` peaked on one genotype pair per site (``favoured``, or a
    random pair, so that some sites fail the heterozygous-parent rule); the both-latent law ``kids`` peaked elsewhere
    at about a third of the sites (they fail the segregation rule); child terms, scaled likelihoods, a tenth of the
    cells unobserved, sorted positions with two exact repeats, and material units of equal length."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(-10.0, 0.0, (sites, 9))
    peak = np.full(sites, favoured) if favoured is not None else rng.integers(0, 9, sites)
    base[np.arange(sites), peak] += 30.0
    kids = base + rng.uniform(-2.0, 2.0, (sites, 9))
    elsewhere = np.flatnonzero(rng.random(sites) < 0.3)
    kids[elsewhere, rng.integers(0, 9, len(elsewhere))] += 60.0
    child = rng.uniform(-1.0, 0.0, (samples, sites, 9))
    scaled = rng.uniform(0.1, 1.0, (samples, sites, 3))
    observed = rng.random((samples, sites)) > 0.1
    pos = np.sort(rng.uniform(0.0, 20e6, sites))
    pos[7] = pos[6]
    pos[30] = pos[29]
    unit = np.minimum((pos / (20e6 / units)).astype(np.int64), units - 1)
    pairs = np.array([[0, 1], [2, 3], [1, 4]], dtype=np.int64)
    return base, kids, child, scaled, observed, pos, unit, pairs


@pytest.mark.parametrize("xor", [False, True])
@pytest.mark.parametrize("width", [np.float32, np.float64])
def test_window_tables_equal_plain_chain(xor, width):
    units = 4
    base, kids, child, scaled, observed, pos, unit, pairs = _contig(45001 + int(xor), favoured=4 if xor else None)
    scaled = scaled.astype(width)
    tau, tau_kids = (0.5, 0.0) if xor else (0.5, 0.3)
    want, want_sites = rate_reference.pair_tables(
        xor, base, kids, child, scaled, observed, pos, unit, pairs, RATES, RHOS, ELLS, EPSS, tau, tau_kids, units
    )
    assert want_sites.min() >= 8  # the fixture selects sites for every pair
    if not xor:
        assert want_sites.max() < len(pos) * 0.9  # and the selection rules reject some
    got, got_sites = rate_reference.production_tables(
        xor, base, kids, child, scaled, observed, pos, unit, pairs, RATES, RHOS, ELLS, EPSS, tau, tau_kids, units
    )
    np.testing.assert_allclose(got_sites, want_sites, **TOL)  # continuous effective site weights (D03-30)
    assert np.all(np.isfinite(want))
    np.testing.assert_allclose(got, want, **TOL)
    # rho == 0 and a zero length both switch the artefact process off, whatever the other value is.
    for a in (1, 2, 3):
        np.testing.assert_allclose(got[:, :, a], got[:, :, 0], **TOL)

    # The same contig read at an offset inside longer genome arrays (the estimator's zero-copy route).
    pad = 11
    rng = np.random.default_rng(45090)
    child_g = np.concatenate([rng.uniform(-1.0, 0.0, (len(child), pad, 9)), child, child[:, :3]], axis=1)
    scaled_g = np.concatenate(
        [rng.uniform(0.1, 1.0, (len(child), pad, 3)).astype(width), scaled, scaled[:, :3]], axis=1
    )
    observed_g = np.concatenate([np.ones((len(child), pad), np.bool_), observed, observed[:, :3]], axis=1)
    shifted, shifted_sites = rate_reference.production_tables(
        xor, base, kids, child_g, scaled_g, observed_g, pos, unit, pairs, RATES, RHOS, ELLS, EPSS, tau, tau_kids, units,
        offset=pad,
    )
    np.testing.assert_allclose(shifted_sites, want_sites, **TOL)
    np.testing.assert_allclose(shifted, want, **TOL)


@pytest.mark.parametrize("xor", [False, True])
def test_unit_window_records_its_units_of_the_whole_chain(xor):
    units = 5
    base, kids, child, scaled, observed, pos, unit, pairs = _contig(45010 + int(xor), units=units, favoured=4)
    tau, tau_kids = 0.5, 0.0
    want, want_sites = rate_reference.pair_tables(
        xor, base, kids, child, scaled, observed, pos, unit, pairs, RATES, RHOS, ELLS, EPSS, tau, tau_kids, units
    )
    for lo, hi in ((0, 2), (1, 4), (3, 5), (2, 3)):
        got, got_sites = rate_reference.production_tables(
            xor, base, kids, child, scaled, observed, pos, unit - lo, pairs, RATES, RHOS, ELLS, EPSS, tau, tau_kids,
            hi - lo,
        )
        # The chain runs over the whole contig; only the window's units are recorded, and the count is the contig's.
        np.testing.assert_allclose(got_sites, want_sites, **TOL)
        np.testing.assert_allclose(got, want[..., lo:hi], **TOL)


@pytest.mark.parametrize("xor", [False, True])
def test_mirrored_contig_gives_mirrored_units(xor):
    units = 4
    base, kids, child, scaled, observed, pos, unit, pairs = _contig(45020 + int(xor), units=units, favoured=4)
    forward, sites_f = rate_reference.production_tables(
        xor, base, kids, child, scaled, observed, pos, unit, pairs, RATES, RHOS, ELLS, EPSS, 0.5, 0.0, units
    )
    back = slice(None, None, -1)
    mirrored, sites_m = rate_reference.production_tables(
        xor, base[back], kids[back], child[:, back], scaled[:, back], observed[:, back],
        pos[-1] + pos[0] - pos[back], (units - 1) - unit[back], pairs, RATES, RHOS, ELLS, EPSS, 0.5, 0.0, units,
    )
    np.testing.assert_allclose(sites_f, sites_m, **TOL)
    # Each unit's term is the mean of its forward and reverse increments, so mirroring only reorders the additions.
    np.testing.assert_allclose(mirrored[..., back], forward, **TOL)


@pytest.mark.parametrize("xor", [False, True])
def test_contradictory_pair_at_zero_distance_is_minus_infinity(xor):
    """Two sites at one position whose emissions exclude each other, no artefact process and no error mixture: the
    predictive mass is exactly zero, and every unit holding a selected site records -inf (no division by zero)."""
    sites = 4
    base = np.full((sites, 9), -2000.0)  # the parental law is exactly (het, het): exp(-2000) is 0
    base[:, 4] = 0.0
    child = np.zeros((2, sites, 9))
    # Site 0: the pair are opposite homozygotes (different copies from both parents). Site 1, same position: the same
    # homozygote (the same copy from both parents). Sites 2 and 3 are uninformative and lie in the second unit.
    scaled = np.array(
        [
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]],
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]],
        ]
    )
    observed = np.ones((2, sites), np.bool_)
    pos = np.array([1000.0, 1000.0, 2000.0, 3000.0])
    unit = np.array([0, 0, 1, 1], dtype=np.int64)
    pairs = np.array([[0, 1]], dtype=np.int64)
    rhos = np.array([0.0, 1e-6])
    ells = np.array([20e3, 20e3])
    args = (xor, base, base, child, scaled, observed, pos, unit, pairs, RATES, rhos, ells, EPSS, 0.5, 0.0, 2)
    want, want_sites = rate_reference.pair_tables(*args)
    got, got_sites = rate_reference.production_tables(*args)
    assert got_sites[0] == want_sites[0] == sites
    assert np.all(np.isneginf(got[0, 0, 0]))  # eps == 0, rho == 0: every rate, both units
    exact = np.zeros(got.shape, np.bool_)
    exact[0, 0, 0] = True
    assert np.all(np.isfinite(got[~exact]))  # an error mixture or an artefact stretch explains the pair
    np.testing.assert_array_equal(np.isneginf(got), np.isneginf(want))
    np.testing.assert_allclose(got[~exact], want[~exact], **TOL)
