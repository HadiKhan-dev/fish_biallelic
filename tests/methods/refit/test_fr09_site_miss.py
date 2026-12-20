"""Site allele-loss rates after the painting (fr09): the refit's posterior carriers with their held-out masses (4.36),
count profiles under the deployed read law (a carrier of mass w scored as w lambda + (1 - w) B), the run's site mixture
over both allele directions and its share fit (a log-barrier Newton path to the maximum of the concave share
likelihood), its equivariance under swapping REF and ALT, and the refit cell's composition with the carrier weights
(fr08).
Continuous values compare at rtol 1e-9 / atol 1e-10 (AGENTS 2.6), discrete calls exactly."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.refit import SiteMiss
from haplotype_reconstruction.science.evidence.likelihoods import likelihoods_by_sample
from haplotype_reconstruction.science.refit.miss import (
    CLASSES,
    PROFILE_TABLES,
    SiteProfiles,
    _count_profiles,
    _het_tables,
    _shares,
    fit_site_classes,
    site_rates,
)
from haplotype_reconstruction.science.refit.parameters import (
    MISS_ALLELE_SWEEPS,
    MISS_BALANCE_GRID,
    MISS_CONVERSION_GRID,
    MISS_MISFIT_GRID,
    MISS_RATE_GRID,
    MISS_SHARE_TOLERANCE,
)
from haplotype_reconstruction.science.shared.observation import misread_matrix, miss_likelihoods
from haplotype_reconstruction.science.shared.parameters import RELEASE_POSTERIOR

GRIDS = [np.asarray(g, dtype=np.float64) for g in (MISS_RATE_GRID, MISS_CONVERSION_GRID, MISS_MISFIT_GRID,
                                                    MISS_BALANCE_GRID)]


@pytest.mark.method_unit("fr09")
def test_carriers_are_the_refits_posterior_carriers_at_the_selected_sites(monkeypatch):
    """posterior_carriers reads the refit's carriers (science.refit.weights: the decoded pair path, no release gate)
    at each component's selected sites' evidence columns, each cell with its pair's held-out mass; a cell with one
    track unnamed has no carrier and weight 0."""
    import haplotype_reconstruction.science.refit.weights as weights
    from haplotype_reconstruction.science.refit.miss import posterior_carriers

    positions = np.array([10, 20, 30, 40, 50])
    states = SimpleNamespace(site_indices=np.array([0, 2, 3, 4, 6]), positions=positions)
    panel = SimpleNamespace(site_indices=lambda: np.arange(100, 107))
    labels = np.zeros((2, 2, 5), dtype=np.int16)
    labels[0, 0] = [0, 1, 2, 3, 4]
    labels[1, 1] = -1                                     # sample 1: one track unnamed everywhere
    masses = np.random.default_rng(3).uniform(0.2, 1.0, size=(2, 7, 3))
    seen = {}

    def carrier_masses(painting, component, panel_, gl, observed, sites, cohort):
        seen["sites"] = np.array(sites)
        return masses

    monkeypatch.setattr(weights, "carrier_labels", lambda component, where: labels)
    monkeypatch.setattr(weights, "carrier_masses", carrier_masses)
    component = SimpleNamespace(panel=panel, states=states, labels=np.zeros((2, 2, 1)))
    evidence = SimpleNamespace(likelihoods=np.full((2, 107, 3), 1.0 / 3.0), observed=np.ones((2, 107), bool))
    evidence.founder_view = lambda: evidence
    (columns, first, second, weight), = posterior_carriers(SimpleNamespace(components=[component]), evidence, None)
    assert_array_equal(columns, [100, 102, 103, 104, 106])
    assert_array_equal(seen["sites"], np.arange(100, 107))
    assert_array_equal(first[0], [0, 1, 2, 3, 4])
    assert np.all(first[1] == -1) and np.all(second[1] == -1)
    assert_array_equal(weight[0], masses[0, [0, 2, 3, 4, 6], 0])     # exact: the pair masses, copied
    assert np.all(weight[1] == 0.0)


@pytest.mark.method_unit("fr09")
def test_a_carrier_of_mass_w_scores_its_law_with_w_and_a_cohort_draw_with_one_minus_w():
    """_count_profiles: every class's cell law is w lambda + (1 - w) B, B = sum_g q(g) lambda(g) the cohort draw of the
    same class law. Weight 1 is the carrier's law bit for bit; weight 0 is the cohort draw alone, so the profile no
    longer depends on which rows the carriers copy (what a doubtful carrier says about the founder alleles is
    discounted by its mass), while with weight 1 it does."""
    data = _synthetic(4, hard_sites=20)
    full = _profile(data)
    same = _profile(data, weight=np.ones(data["scored"].shape))
    for name in PROFILE_TABLES:
        assert_array_equal(getattr(same, name), getattr(full, name))    # exact: x 1.0 + 0.0
    moved = dict(data, first=np.ascontiguousarray((data["first"] + 1) % 4),
                 second=np.ascontiguousarray((data["second"] + 2) % 4))
    zero = np.zeros(data["scored"].shape)
    for name in PROFILE_TABLES:
        # With w = 0 the cell is 0 x (carrier law) + B, independent of the rows, so the profile agrees up to
        # pair-aggregation summation order (AGENTS 2.6: well above ULP drift and far below any meaningful scale).
        assert_allclose(
            getattr(_profile(moved, weight=zero), name),
            getattr(_profile(data, weight=zero), name),
            rtol=1e-9,
            atol=1e-10,
        )
    assert not np.allclose(_profile(moved).ordinary, full.ordinary, rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("fr09")
def test_the_paintings_held_out_labels_replace_the_released_labels_at_held_out_cells():
    """held_out_labels: the released labels of each site's bin with the held-out cells' rows (the fine painting's
    leave-one-site-out carriers)."""
    from haplotype_reconstruction.contracts.painting import ComponentPainting

    positions = np.array([10, 20, 30, 40, 50])
    states = SimpleNamespace(site_indices=np.array([0, 2, 3, 4, 6]), positions=positions)
    bins = SimpleNamespace(n_bins=2, edges=np.array([0, 25, 60]))
    released = np.full((2, 2, 2), 7, dtype=np.int32)
    painting = SimpleNamespace(states=states, bins=bins, eligible=np.ones(2, bool), labels=released,
                               held_out_cells=np.array([[0, 1], [1, 4]], dtype=np.int32),
                               held_out_rows=np.array([[-1, -1], [3, 5]], dtype=np.int16))
    painting.site_labels = lambda where: ComponentPainting.site_labels(painting, where)
    held = ComponentPainting.held_out_labels(painting)
    assert held[0, 0, 1] == -1 and held[0, 1, 1] == -1    # a released carrier withheld without the site
    assert held[1, 0, 4] == 3 and held[1, 1, 4] == 5      # a withheld one released without it
    assert np.all(held[0, :, [0, 2, 3, 4]] == 7)


def _read_model(samples, rng):
    error = rng.uniform(0.003, 0.02, samples)
    heterozygote = error + (1 - 2 * error) * rng.uniform(0.45, 0.5, samples)
    return error, heterozygote


def _synthetic(seed, hard_sites, conversion_sites=0, misfit_sites=0, rate=0.9, conversion=0.12, samples=120,
               sites=300, rows=4, depth=10, inverse=0.0):
    rng = np.random.default_rng(seed)
    error, heterozygote = _read_model(samples, rng)
    alleles = (rng.random((rows, sites)) < 0.4).astype(np.int64)
    alleles[0, alleles.sum(0) == 0] = 1
    first = rng.integers(0, rows, (samples, 1)).repeat(sites, axis=1)   # each sample copies one pair along the contig
    second = rng.integers(0, rows, (samples, 1)).repeat(sites, axis=1)
    dosage = alleles[first, np.arange(sites)] + alleles[second, np.arange(sites)]
    total = rng.poisson(depth, (samples, sites)) + 1
    kinds = rng.permutation(sites)
    hard = np.zeros(sites, bool)
    hard[kinds[:hard_sites]] = True
    converted = np.zeros(sites, bool)
    converted[kinds[hard_sites:hard_sites + conversion_sites]] = True
    misfit = np.zeros(sites, bool)
    misfit[kinds[hard_sites + conversion_sites:hard_sites + conversion_sites + misfit_sites]] = True
    wrong = misfit[None, :] & (rng.random((samples, sites)) < 0.3)   # a misfit site: a third of carriers wrong
    shown = np.where(wrong, rng.integers(0, 3, (samples, sites)), dosage)
    p = np.stack([error, heterozygote, 1 - error], 1)[np.arange(samples)[:, None], shown]
    p = np.where(converted[None, :], p + (1 - p) * conversion, p)
    alt = rng.binomial(total, p)
    missed = hard[None, :] & (shown == 1) & (rng.random((samples, sites)) < rate)
    alt[missed] = rng.binomial(total[missed], error[np.nonzero(missed)[0]])  # the lost branch reads as hom-REF
    counts = np.ascontiguousarray(np.stack([total - alt, alt], 2), dtype=np.int32)
    frequency = dosage.mean(0) / 2
    laws = np.ascontiguousarray(np.stack([(1 - frequency) ** 2, frequency**2], -1)[None].repeat(samples, 0))
    start = alleles.astype(np.int8).copy()
    for j in np.flatnonzero(hard):    # discovery's characteristic error at hard sites: an ALT founder allele as REF
        start[np.flatnonzero(alleles[:, j])[:1], j] = 0
    return dict(counts=counts, laws=laws, scored=np.ones((samples, sites), bool), first=np.ascontiguousarray(first),
                second=np.ascontiguousarray(second), start=np.ascontiguousarray(start), error=error,
                heterozygote=heterozygote, inverse=inverse, hard=hard, converted=converted, misfit=misfit)


def _tables(counts, het, inverse):
    """The heterozygote prefix tables in _count_profiles' order (science.refit.miss.CountLaw)."""
    means = np.vstack([het[None]] + [(het + (1 - het) * c)[None] for c in GRIDS[1]]
                      + [(het * (1 - c))[None] for c in GRIDS[1]] + [np.full((1, len(het)), b) for b in GRIDS[3]]
                      + [np.full((1, len(het)), 1 - b) for b in GRIDS[3]])
    tables = np.empty((means.shape[0], means.shape[1], 3, int(counts.sum(2).max()) + 1))
    _het_tables(np.ascontiguousarray(means), float(inverse), tables)
    return tables


def _profile(data, epsilon=0.01, misread=0.001, sweeps=MISS_ALLELE_SWEEPS, weight=None):
    counts = data["counts"]
    sites = counts.shape[1]
    het = data["heterozygote"]
    tables = _tables(counts, het, data["inverse"])
    widths = [1, len(GRIDS[0]), len(GRIDS[0]), len(GRIDS[1]), len(GRIDS[1]), len(GRIDS[2]), len(GRIDS[3]),
              len(GRIDS[3])]
    out = [np.empty(sites) if i == 0 else np.empty((sites, w)) for i, w in enumerate(widths)]
    start = np.ascontiguousarray(data["start"], dtype=np.int8)
    weight = np.ones(data["scored"].shape) if weight is None else np.ascontiguousarray(weight, dtype=np.float64)
    _count_profiles(counts, data["laws"], data["scored"], weight, data["first"], data["second"], start, start,
                    np.zeros(sites, dtype=np.bool_), data["error"], het, tables, float(data["inverse"]), epsilon,
                    misread, 0.0, *GRIDS, sweeps, *out)
    return SiteProfiles(np.arange(sites, dtype=np.int64), data["scored"].sum(0).astype(np.int64), *out, *GRIDS)


def _swapped(data):
    """The same data with the allele labels exchanged: REF and ALT counts, the cohort law's homozygotes, the start
    alleles, the heterozygote ALT means (h -> 1 - h; the hom error is the same either way)."""
    out = dict(data)
    out["counts"] = np.ascontiguousarray(data["counts"][..., ::-1])
    out["laws"] = np.ascontiguousarray(data["laws"][..., ::-1])
    out["start"] = np.ascontiguousarray(1 - data["start"]).astype(np.int8)
    out["heterozygote"] = 1 - data["heterozygote"]
    return out


@pytest.mark.method_unit("fr09")
@pytest.mark.parametrize("inverse", [0.0, 0.05])
def test_ordinary_and_loss_cells_are_the_deployed_likelihoods_up_to_a_per_cell_constant(inverse):
    """One-cell sites with fixed alleles (no sweep): the ordinary, ALT-loss and REF-loss profiles minus the deployed
    mixture on the evidence stage's own genotype likelihoods (and their L_m, either direction) is one constant per
    cell, for every dosage."""
    rng = np.random.default_rng(11)
    cells = 9
    error, heterozygote = _read_model(1, rng)
    counts = np.zeros((1, 3 * cells, 2), dtype=np.int32)
    depth = rng.integers(1, 30, cells)
    alt = rng.integers(0, depth + 1)
    for g in range(3):                                   # each cell three times: dosages 0, 1, 2
        counts[0, g * cells:(g + 1) * cells] = np.stack([depth - alt, alt], 1)
    rows = np.array([[0, 0], [0, 1], [1, 1]])
    start = np.zeros((2, 3 * cells), dtype=np.int8)
    start[1] = 1
    first = np.repeat(rows[:, 0], cells)[None, :].astype(np.int64)
    second = np.repeat(rows[:, 1], cells)[None, :].astype(np.int64)
    laws = np.full((1, 3 * cells, 2), [0.3, 0.2])
    data = dict(counts=counts, laws=laws, scored=np.ones((1, 3 * cells), bool), first=first, second=second,
                start=start, error=error, heterozygote=heterozygote, inverse=inverse)
    epsilon, misread = 0.02, 0.003
    profile = _profile(data, epsilon, misread, sweeps=0)
    deployed = likelihoods_by_sample(counts, error, heterozygote, inverse, 64)[0]   # the evidence stage's L
    q = np.array([0.3, 0.5, 0.2])
    for column, rate in [(None, 0.0)] + list(enumerate(MISS_RATE_GRID[:2])) + [(c, -r) for c, r in
                                                                                  enumerate(MISS_RATE_GRID[:2])]:
        law = miss_likelihoods(deployed[None], np.full(3 * cells, rate))[0] if rate else deployed
        mixed = (1 - epsilon) * law @ misread_matrix(misread).T + epsilon * (law @ q)[:, None]
        dosage = np.repeat([0, 1, 2], cells)
        reference = np.log(mixed[np.arange(3 * cells), dosage])
        scored = (profile.ordinary if column is None else profile.alt_loss[:, column] if rate > 0
                  else profile.ref_loss[:, column])
        offset = (scored - reference).reshape(3, cells)
        assert_allclose(offset, np.repeat(offset[:1], 3, axis=0), rtol=1e-9, atol=1e-9)  # one constant per cell


@pytest.mark.method_unit("fr09")
def test_the_mixture_recovers_hard_sites_against_conversion_and_misfit_sites():
    data = _synthetic(5, hard_sites=12, conversion_sites=12, misfit_sites=12)
    hard = data["hard"]
    profile = _profile(data)
    fit, (weight,) = fit_site_classes([profile])
    called = weight[:, 0] >= RELEASE_POSTERIOR          # ALT loss
    assert not np.any(weight[:, 1] >= RELEASE_POSTERIOR)  # no REF-loss call in ALT-loss data
    assert np.count_nonzero(called & ~hard) == 0       # no ordinary, conversion or misfit site called hard
    assert not np.any(called & (data["converted"] | data["misfit"]))
    assert np.count_nonzero(called & hard) >= 10       # most hard sites recovered
    sites, rates = site_rates(profile, weight, fit.component_shares)
    assert_array_equal(sites, np.flatnonzero(called))
    # The conditional mean can round one ULP beyond the grid endpoint.
    assert np.all((rates >= 0.7 - 1e-10) & (rates <= 0.9 + 1e-10))  # truth 0.9, ALT loss
    assert len(fit.shares) == len(CLASSES) and abs(sum(fit.shares) - 1.0) < 1e-9
    assert fit.eligible_sites == len(hard) and fit.direction_sites == (np.count_nonzero(called), 0)


@pytest.mark.method_unit("fr09")
def test_ordinary_sites_stay_at_zero_without_hard_sites():
    data = _synthetic(6, hard_sites=0, conversion_sites=10, misfit_sites=10)
    profile = _profile(data)
    fit, (weight,) = fit_site_classes([profile])
    assert not np.any(weight >= RELEASE_POSTERIOR)
    sites, rates = site_rates(profile, weight, fit.component_shares)
    assert len(sites) == 0 and len(rates) == 0
    assert SiteMiss(sites, rates).dense(300) is None


@pytest.mark.method_unit("fr09")
def test_sites_without_scored_cells_never_enter_the_fit():
    data = _synthetic(7, hard_sites=8)
    scored = data["scored"].copy()
    scored[:, :50] = False
    data["scored"] = np.ascontiguousarray(scored)
    profile = _profile(data)
    assert np.all(profile.ordinary[:50] == 0.0) and np.all(profile.alt_loss[:50] == 0.0)  # exact: an empty sum
    fit, (weight,) = fit_site_classes([profile])
    assert np.all(weight[:50] == 0.0)
    assert fit.eligible_sites == 250


@pytest.mark.method_unit("fr09")
def test_graded_classes_are_mixtures_over_their_grids_without_a_per_site_bonus():
    """Every grid rate of the conversion, misfit and balance classes is a component with its own share; a class's
    weight and share are its components' sums. Pure noise in a graded class's columns (each rate's site log likelihood
    N(-1, 1) against an ordinary 0) would win most sites under a per-site maximum over the grid; as a mixture over its
    rates the class keeps a small share and no site is called hard."""
    rng = np.random.default_rng(21)
    sites = 3000
    grids = dict(loss_grid=GRIDS[0], conversion_grid=GRIDS[1], misfit_grid=GRIDS[2], balance_grid=GRIDS[3])
    low = np.full((sites, len(GRIDS[0])), -20.0)
    profile = SiteProfiles(
        sites=np.arange(sites, dtype=np.int64), cells=np.full(sites, 5, dtype=np.int64), ordinary=np.zeros(sites),
        alt_loss=low, ref_loss=low, ref_to_alt=rng.normal(-1.0, 1.0, (sites, len(GRIDS[1]))),
        alt_to_ref=np.full((sites, len(GRIDS[1])), -20.0), misfit=np.full((sites, len(GRIDS[2])), -20.0),
        alt_deficit=np.full((sites, len(GRIDS[3])), -20.0), ref_deficit=np.full((sites, len(GRIDS[3])), -20.0),
        **grids)
    fit, (weight,) = fit_site_classes([profile])
    # v4.52.0 D08-08: loss_grid is fit jointly as 2 * len(GRIDS[0]) mixture components alongside conversion/misfit/balance.
    sizes = [1, 2 * len(GRIDS[0]), 2 * len(GRIDS[1]), len(GRIDS[2]), 2 * len(GRIDS[3])]
    assert len(fit.component_shares) == sum(sizes)
    edges = np.cumsum([0] + sizes)
    assert_allclose(fit.shares, [sum(fit.component_shares[a:b]) for a, b in zip(edges[:-1], edges[1:])],
                    rtol=1e-9, atol=1e-10)
    assert_allclose(sum(fit.shares), 1.0, rtol=1e-9, atol=1e-10)
    assert np.mean(profile.ref_to_alt.max(axis=1) > 0.0) > 0.5   # a per-site maximum would beat ordinary here
    assert fit.shares[2] < 0.1                                    # the mixture over rates does not
    assert not np.any(weight >= RELEASE_POSTERIOR)


def _constrained_maximum(table, steps=200001):
    """An independent maximum of sum log(sum_k w_k pi_k) on the face pi_0 = 0 of the three-class simplex (grid)."""
    w = np.exp(table - table.max(1, keepdims=True))
    x = np.linspace(0.0, 1.0, steps)
    values = np.log(np.outer(x, w[:, 1]) + np.outer(1 - x, w[:, 2])).sum(1)
    best = int(np.argmax(values))
    return x[best], values[best] + table.max(1).sum()


def _plain_em(table, groups, start, updates):
    """The simplex EM over share groups (a group's share <- the mean of its members' summed weights), as reference."""
    w = np.exp(table - table.max(1, keepdims=True))
    n = int(groups.max()) + 1
    size = np.bincount(groups, minlength=n).astype(float)
    x = start.copy()
    for _ in range(updates):
        share = x[groups] / size[groups]
        r = w * share / (w @ share)[:, None]
        x = np.bincount(groups, weights=r.sum(0), minlength=n) / len(table)
        x /= x.sum()
    return x[groups] / size[groups]


def _em_moved(table, share, groups=None):
    """The largest move of a component share in one plain EM update over the share groups from ``share``."""
    groups = np.arange(table.shape[1]) if groups is None else groups
    w = np.exp(table - table.max(1, keepdims=True))
    size = np.bincount(groups).astype(float)
    group = np.bincount(groups, weights=(w * share / (w @ share)[:, None]).mean(0))
    updated = group[groups] / size[groups]
    return float(np.max(np.abs(updated / updated.sum() - share)))


@pytest.mark.method_unit("fr09")
def test_the_share_fit_reaches_the_ems_maximum_and_stops_at_the_ems_rule():
    """A random five-component mixture with two share groups of two (the allele-direction pairs): the Newton path
    ends where a long plain EM run ends (same shares, same log likelihood), and a plain EM update from its shares
    moves no share by more than MISS_SHARE_TOLERANCE."""
    rng = np.random.default_rng(3)
    true = np.array([0.6, 0.1, 0.1, 0.15, 0.05])
    means = rng.normal(0.0, 1.5, (5, 4))
    labels = rng.choice(5, size=3000, p=true)
    points = rng.normal(0.0, 1.0, (3000, 4)) + means[labels]
    table = -0.5 * ((points[:, None, :] - means[None]) ** 2).sum(2)          # Gaussian log likelihoods
    groups = np.array([0, 1, 1, 2, 3])
    share, total, steps, kkt, capped = _shares(table, groups)
    start = np.array([1.0 - 3e-3, 1e-3, 1e-3, 1e-3])
    reference = _plain_em(table, groups, start, 20000)
    assert_allclose(share, reference, rtol=0, atol=1e-7)             # the EM's own fixed point (its slow tail)
    assert_allclose(share[1], share[2], rtol=1e-9, atol=1e-10)        # a group's members carry one share
    w = np.exp(table - table.max(1, keepdims=True))
    assert_allclose(total, np.log(w @ share).sum() + table.max(1).sum(), rtol=1e-9, atol=1e-6)
    assert total >= np.log(w @ reference).sum() + table.max(1).sum() - 1e-6
    assert _em_moved(table, share, groups) <= MISS_SHARE_TOLERANCE
    assert 0 < steps < 200 and not capped
    assert kkt <= 1e-9                                                # the simplex KKT gap: at the maximum


@pytest.mark.method_unit("fr09")
def test_the_share_fit_reaches_a_strict_face_of_nearly_identical_classes():
    """Sol review C finding 3 (its fixture): 1,000 sites with relative likelihoods (1, 1 + 1e-10). The objective rises
    strictly towards (0, 1), its unique maximum; an EM move below the tolerance is reached near (0.5, 0.5) already. The
    barrier taken to the objective's floating-point resolution ends at the face, with no KKT gap."""
    table = np.log(np.array([[1.0, 1.0 + 1e-10]] * 1000))
    share, total, steps, kkt, capped = _shares(table)
    assert share[0] < 1e-6 and not capped
    assert kkt <= 1e-9
    endpoint = np.log1p(1e-10) * 1000                                  # the maximum, all mass on the second class
    assert total >= endpoint - 1e-9


@pytest.mark.method_unit("fr09")
def test_the_share_fit_moves_to_an_active_face():
    """Six sites proportional to (.001, 1, .001) and four to (.001, .001, 1): the ordinary share goes to its face and
    the mass divides between the other two classes at the constrained maximum."""
    table = np.log(np.array([[0.001, 1.0, 0.001]] * 6 + [[0.001, 0.001, 1.0]] * 4))
    share, total, steps, kkt, capped = _shares(table)
    x, best = _constrained_maximum(table)
    assert share[0] < 1e-4
    assert_allclose(share[1:] / share[1:].sum(), [x, 1 - x], rtol=0, atol=1e-3)
    assert total >= best - 1e-6                          # within the grid's resolution of the constrained maximum
    assert _em_moved(table, share) <= MISS_SHARE_TOLERANCE
    assert steps < 20000


@pytest.mark.method_unit("fr09")
def test_the_share_fit_is_deterministic_when_classes_cannot_be_told_apart():
    """Identical ordinary and loss columns (homozygous carriers, f = 0): the share likelihood is flat along their split,
    so the maximum is a face; the fit is deterministic and ends at the face's analytic centre (the tie rule: equal
    shares), whatever the start's ratio."""
    rng = np.random.default_rng(12)
    column = rng.normal(-5.0, 1.0, 40)
    table = np.stack([column, column, column - 3.0], 1)
    share, total, _, _, _ = _shares(table)
    again, total_again, _, _, _ = _shares(table.copy())
    # deterministic: the same inputs give the same fit (a scientific tolerance, AGENTS 2.6)
    assert_allclose(share, again, rtol=1e-9, atol=1e-10)
    assert_allclose(total, total_again, rtol=1e-9, atol=1e-9)
    # the split is fixed by the barrier term alone, whose weight is tiny at the end: equal to that term's
    # floating-point resolution (1e-8 here), far below any effect on a site's class weight
    assert_allclose(share[0], share[1], rtol=0, atol=1e-6)
    assert share[2] < 1e-3
    assert _em_moved(table, share) <= MISS_SHARE_TOLERANCE


@pytest.mark.method_unit("fr09")
def test_the_refit_cell_composes_the_channel_with_the_carrier_weights(monkeypatch):
    """With rates and carrier weights (fr08) a carrier cell is w P'_m + (1 - w) B_m: the mixed likelihoods and the
    redraw on L_m; the weight is computed from the raw likelihoods (the painting's own factor, at m = 0)."""
    from types import SimpleNamespace

    import haplotype_reconstruction.science.refit.run as refit_run
    from haplotype_reconstruction.science.refit.parameters import RefitParameters
    from haplotype_reconstruction.science.shared.observation import (
        background_likelihoods,
        miss_likelihoods,
        mix_likelihoods,
    )

    rng = np.random.default_rng(10)
    samples, sites = 5, 7
    raw = rng.dirichlet(np.ones(3), size=(samples, sites))
    laws = rng.dirichlet(np.ones(3), size=(samples, sites))[..., [0, 2]].astype(np.float32)
    rates = np.array([0.0, 0.9, 0.0, -0.4, 0.0, 0.0, 0.97])              # a REF-loss site at 0.4
    seen = {}

    def weights(painting, component, panel, gl, observed, columns, cohort):
        seen["gl"] = np.array(gl)
        return np.linspace(0.1, 1.0, samples * sites).reshape(samples, sites)[:, :, None].repeat(3, axis=2)

    monkeypatch.setattr(refit_run, "carrier_masses", weights)
    monkeypatch.setattr(refit_run, "carrier_labels", lambda component, positions: np.zeros((samples, 2, sites),
                                                                                            np.int16))
    panel = SimpleNamespace(site_indices=lambda: np.arange(sites), positions=np.arange(sites) * 10 + 1)
    component = SimpleNamespace(panel=panel, genotype_laws=None)
    painting = SimpleNamespace(components=[component], robustness_epsilon=0.02, allele_misread=0.003)
    evidence = SimpleNamespace(likelihoods=raw, observed=np.ones((samples, sites), bool), loo_frequencies=laws,
                               positions=panel.positions, n_sites=sites)
    evidence.founder_view = lambda: evidence
    site_miss = SiteMiss(np.flatnonzero(rates).astype(np.int64), rates[rates != 0])
    units, inputs = refit_run._components(painting, evidence, RefitParameters(), site_miss, emission_cohort=laws)
    _, cell, _, _ = inputs(component, panel, np.arange(sites))
    assert_array_equal(seen["gl"], raw)                     # exact: the weights read the raw rows
    lm = miss_likelihoods(raw, rates)
    background = background_likelihoods(lm, laws)
    w = np.linspace(0.1, 1.0, samples * sites).reshape(samples, sites)
    expected = w[..., None] * mix_likelihoods(lm, background, 0.02, 0.003) + ((1 - w) * background)[..., None]
    # the same operations on the same values: rounding-level agreement
    assert_allclose(cell, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("fr09")
def test_the_estimator_is_equivariant_under_swapping_ref_and_alt():
    """Swapping the allele labels (REF/ALT counts, the cohort law's homozygotes, the start alleles, h -> 1 - h) swaps
    every directed table (ALT loss <-> REF loss, REF -> ALT <-> ALT -> REF, ALT deficit <-> REF deficit), leaves the
    ordinary and misfit tables, gives the same shares and hard sites, and the same rates with their signs reversed."""
    data = _synthetic(5, hard_sites=12, conversion_sites=12, misfit_sites=12)
    profile, mirror = _profile(data), _profile(_swapped(data))
    pairs = {"ordinary": "ordinary", "alt_loss": "ref_loss", "ref_loss": "alt_loss", "ref_to_alt": "alt_to_ref",
             "alt_to_ref": "ref_to_alt", "misfit": "misfit", "alt_deficit": "ref_deficit", "ref_deficit": "alt_deficit"}
    assert set(pairs) == set(PROFILE_TABLES)
    for name, image in pairs.items():
        # the same sums in another order (h computed as 1 - (1 - h), mirrored conversion means): rounding only
        assert_allclose(getattr(mirror, name), getattr(profile, image), rtol=1e-9, atol=1e-9)
    fit, (weight,) = fit_site_classes([profile])
    fit_mirror, (weight_mirror,) = fit_site_classes([mirror])
    # The joint fit sums mirrored columns in a different order.
    assert_allclose(fit.hard_rate, fit_mirror.hard_rate, rtol=1e-9, atol=1e-10)
    assert fit.hard_sites == fit_mirror.hard_sites > 0
    assert fit_mirror.direction_sites == fit.direction_sites[::-1]
    assert_allclose(fit_mirror.shares, fit.shares, rtol=1e-9, atol=1e-10)
    assert_allclose(weight_mirror, weight[:, ::-1], rtol=1e-9, atol=1e-10)
    sites, rates = site_rates(profile, weight, fit.component_shares)
    mirror_sites, mirror_rates = site_rates(mirror, weight_mirror, fit_mirror.component_shares)
    assert_array_equal(mirror_sites, sites)
    # v4.52.0 D08-18: posterior-mean rates are continuous float64; mirror agrees up to ULP drift (AGENTS.md §2.6).
    assert_allclose(mirror_rates, -rates, rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("fr09")
def test_the_refit_cell_is_equivariant_under_swapping_ref_and_alt(monkeypatch):
    """The refit's carrier cell (channel, background, misread, redraw and carrier weights) on swapped likelihoods,
    cohort law and reversed rates is the original cell with the dosage axis reversed: with the panel alleles
    complemented the refit scores the same law, so it takes the same decisions."""
    import haplotype_reconstruction.science.refit.run as refit_run
    from haplotype_reconstruction.science.refit.parameters import RefitParameters

    rng = np.random.default_rng(43)
    samples, sites = 5, 7
    raw = rng.dirichlet(np.ones(3), size=(samples, sites))
    laws = rng.dirichlet(np.ones(3), size=(samples, sites))[..., [0, 2]].astype(np.float32)
    rates = np.array([0.0, 0.9, 0.0, -0.4, 0.0, 0.6, -0.97])
    w = np.linspace(0.1, 1.0, samples * sites).reshape(samples, sites)
    monkeypatch.setattr(refit_run, "carrier_masses", lambda *args: w[:, :, None].repeat(3, axis=2))
    monkeypatch.setattr(refit_run, "carrier_labels", lambda component, positions: np.zeros((samples, 2, sites),
                                                                                            np.int16))
    panel = SimpleNamespace(site_indices=lambda: np.arange(sites), positions=np.arange(sites) * 10 + 1)
    component = SimpleNamespace(panel=panel, genotype_laws=None)
    painting = SimpleNamespace(components=[component], robustness_epsilon=0.02, allele_misread=0.003)
    cells = []
    for gl, law, signed in ((raw, laws, rates), (raw[..., ::-1].copy(), laws[..., ::-1].copy(), -rates)):
        evidence = SimpleNamespace(likelihoods=gl, observed=np.ones((samples, sites), bool), loo_frequencies=law,
                                   positions=panel.positions, n_sites=sites)
        evidence.founder_view = lambda evidence=evidence: evidence
        site_miss = SiteMiss(np.flatnonzero(signed).astype(np.int64), signed[signed != 0])
        _, inputs = refit_run._components(painting, evidence, RefitParameters(), site_miss, emission_cohort=law)
        cells.append(inputs(component, panel, np.arange(sites))[1])
    # the same operations on mirrored values: rounding-level agreement
    assert_allclose(cells[1], cells[0][..., ::-1], rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("fr09")
def test_the_founder_search_start_is_equivariant_under_swapping_ref_and_alt():
    """Released alleles start as released; an uncalled one (-1) at the site's majority allele under the latent cohort
    law (the sign of the summed homozygote difference), so the allele-swapped panel and cohort law give the
    complemented start; at an exactly balanced site both complementary starts are searched, and they exchange."""
    from haplotype_reconstruction.science.refit.miss import _start_alleles

    rng = np.random.default_rng(47)
    released = rng.integers(-1, 2, (6, 9)).astype(np.int8)
    laws = rng.dirichlet(np.ones(3), size=(12, 9))[..., [0, 2]]
    laws[:, 4] = 0.25                                    # site 4: an exactly balanced cohort
    released[0, 4] = -1
    start, alternate, balanced = _start_alleles(released, laws)
    assert_array_equal(start[released >= 0], released[released >= 0])
    mirrored = np.where(released >= 0, 1 - released, -1).astype(np.int8)
    start_m, alternate_m, balanced_m = _start_alleles(mirrored, laws[..., ::-1])
    assert_array_equal(balanced, balanced_m)
    # v4.52.0 D08-30: dual [0, 1] starts run unconditionally at every site with an uncalled founder row,
    # eliminating the diff == 0 sign-flip discontinuity; mirrored starts exchange cleanly across all dual sites.
    assert_array_equal(balanced, (released < 0).any(axis=0))
    assert balanced[4]
    keep = ~balanced
    assert_array_equal(start_m[:, keep], 1 - start[:, keep])
    assert_array_equal(start_m[:, balanced], 1 - alternate[:, balanced])
    assert_array_equal(alternate_m[:, balanced], 1 - start[:, balanced])


@pytest.mark.method_unit("fr09")
def test_profiles_are_equivariant_at_an_exactly_balanced_cohort():
    """Sol review C finding 1 (its reproducer): six samples, three founders with one called and two uncalled rows, an
    exactly balanced cohort law at every site. The allele-swapped counts and panel give the profiles of the mirrored
    classes (the start search is equivariant: both complementary starts at a balanced site); before the fix 84 of 200
    sites moved by up to 13 nats."""
    from haplotype_reconstruction.science.refit.miss import _start_alleles

    rng = np.random.default_rng(19)
    n, s, k = 6, 200, 3
    counts = rng.integers(0, 12, (n, s, 2), dtype=np.int32)
    first = rng.integers(0, k, (n, s))
    second = rng.integers(0, k, (n, s))
    scored = counts.sum(axis=-1) > 0
    laws = np.full((n, s, 2), .25)
    released = np.full((k, s), -1, np.int8)
    released[2] = rng.integers(0, 2, s)
    rate, conv, mis, bal = np.array([.4, .9]), np.array([.07]), np.array([.1]), np.array([.25])
    e, f = np.full(n, .02), np.full(n, .5)

    def run(counts_, released_, laws_, het):
        tables = np.empty((5, n, 3, 30))
        _het_tables(np.ascontiguousarray([het, het + (1 - het) * conv[0], het * (1 - conv[0]),
                                          np.full(n, bal[0]), np.full(n, 1 - bal[0])]), .02, tables)
        out = [np.empty(s)] + [np.empty((s, w)) for w in (2, 2, 1, 1, 1, 1, 1)]
        start, alternate, balanced = _start_alleles(released_, laws_)
        _count_profiles(counts_, laws_, scored, np.ones((n, s)), first, second, start, alternate, balanced, e, het,
                        tables, .02, .025, .01, 0., rate, conv, mis, bal, 2, *out)
        return out

    a = run(counts, released, laws, f)
    b = run(np.ascontiguousarray(counts[..., ::-1]), np.where(released < 0, -1, 1 - released).astype(np.int8),
            np.ascontiguousarray(laws[..., ::-1]), 1 - f)
    for i, j in enumerate([0, 2, 1, 4, 3, 5, 7, 6]):    # each table against its mirror image
        assert_allclose(b[j], a[i], rtol=1e-9, atol=1e-9)


@pytest.mark.method_unit("fr09")
def test_founder_search_runs_to_convergence_past_two_sweeps():
    """Coordinate ascent stops only when a sweep changes nothing (MISS_ALLELE_SWEEPS is a guard, not a 2-sweep cap):
    a 4-row domino chain starting from [1, 0, 1, 0] with pinned (3, 3) hom-ALT and weighted het links (2, 3) > (1, 2)
    > (0, 1) flips row 3 on sweep 1, row 2 on sweep 2, row 1 on sweep 3 and row 0 on sweep 4, so the default guard
    strictly beats two sweeps and matches a generous guard."""
    assert MISS_ALLELE_SWEEPS >= 8
    rows = [(3, 3, (0, 20), 40), (2, 3, (10, 10), 20), (1, 2, (10, 10), 10), (0, 1, (10, 10), 5)]
    first = np.array([a for a, _, _, m in rows for _ in range(m)], dtype=np.int64)[:, None]
    second = np.array([b for _, b, _, m in rows for _ in range(m)], dtype=np.int64)[:, None]
    counts = np.array([c for _, _, c, m in rows for _ in range(m)], dtype=np.int32)[:, None, :]
    n = len(first)
    data = dict(
        counts=np.ascontiguousarray(counts),
        laws=np.full((n, 1, 2), 0.25, dtype=np.float64),
        scored=np.ones((n, 1), dtype=bool),
        first=np.ascontiguousarray(first),
        second=np.ascontiguousarray(second),
        start=np.array([[1], [0], [1], [0]], dtype=np.int8),
        error=np.full(n, 0.01),
        heterozygote=np.full(n, 0.5),
        inverse=0.0,
    )
    at_two = _profile(data, sweeps=2).ordinary[0]
    at_default = _profile(data).ordinary[0]
    at_many = _profile(data, sweeps=100).ordinary[0]
    assert at_default > at_two + 1.0
    assert_allclose(at_default, at_many, rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("fr09")
def test_the_share_fit_handles_collinear_and_noise_floor_without_capping():
    """Review D defect 3: (a) a large exact-collinear flat face must finish at the analytic centre without
    LinAlgError; (b) a 4095-site 5-group table where site-sum float64 drift exceeds 1*eps must not raise
    InvariantError or cap at 20,000 steps."""
    rng = np.random.default_rng(77)
    s = 20000
    c0 = rng.normal(-2.0, 1.0, s)
    c1 = rng.normal(-3.0, 1.0, s)
    c2 = rng.normal(-2.5, 1.0, s)
    collinear = np.column_stack([c0, c1, c1, c1, c2])
    share, _, steps, kkt, capped = _shares(collinear)
    assert not capped and steps < 500
    assert kkt <= 1e-9
    assert _em_moved(collinear, share) <= MISS_SHARE_TOLERANCE
    assert_allclose(share[1], share[2], rtol=1e-6, atol=1e-6)
    assert_allclose(share[2], share[3], rtol=1e-6, atol=1e-6)

    # Interior noise-floor stress table (s = 4095, g = 5)
    for seed in (21, 26, 37):
        r = np.random.default_rng(seed)
        table = r.normal(-1.0, 0.3, (4095, 5))
        sh, _, st, k, cap = _shares(table)
        assert not cap and st < 2000
        assert k <= 1e-9
        assert _em_moved(table, sh) <= MISS_SHARE_TOLERANCE

