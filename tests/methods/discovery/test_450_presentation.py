"""Release 4.50 (review findings X2-01, X2-02): the canonical presentation of a discovery block
(docs/methods/discovery.md#di01).

Which allele the input calls REF and in which direction a block is written are not information about the cross. The
block search runs on a presentation that the evidence determines (science/discovery/presentation.py): every site
coded with its cohort-major allele as 0, the sites read in the canonical direction, the samples in canonical order.
These tests check the two rules behind it and their consequence:

- the ALT fractions of the seed rules are those of the normalised likelihoods (the search's likelihoods are
  outlier-mixed and do not sum to 1), and a cell's lean is exactly negated by an exchange of its alleles;
- the presentation of a block and of the same block with any subset of sites exchanged, mirrored, or both, is the
  same arrays bit for bit, including at exactly balanced sites and sites that no cell orients;
- so ``discover_block`` returns the exchanged / mirrored result: the same founder count, row order, paths, support
  and ambiguity flags, and the complemented / mirrored alleles.

Discrete outputs compare exactly. Continuous ones compare at rtol 1e-9 / atol 1e-10: the presented inputs are
bit-identical, so only the restoring ``1 - p`` of an ALT probability can differ, by rounding.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import _discovery_builders as B
from haplotype_reconstruction.science.discovery import moves
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.discovery.presentation import BlockPresentation, block_presentation
from haplotype_reconstruction.science.discovery.residual_births import HALF_BAND, allele_lean, cell_alt_fraction
from haplotype_reconstruction.science.discovery.run import discover_block, search_block
from haplotype_reconstruction.science.shared.observation import background_likelihoods, mix_likelihoods

pytestmark = pytest.mark.method_unit("di01")

# Computed probabilities and likelihood sums of identical presented inputs; see the module docstring.
TOL = dict(rtol=1e-9, atol=1e-10)
BALANCED, UNORIENTED = 2, 5  # sites of _block with an exactly balanced cohort / with no cell that leans


def _block(seed, n=14, length=18, k=3, depth=1.5):
    """A low-depth block (many unobserved cells) with one exactly balanced site and one site that no cell orients:
    (likelihoods [n, L, 3], observed [n, L], cohort law float32 [n, L, 2], intervals [L - 1], names)."""
    sim = B.simulate_block(seed, n=n, length=length, k=k, depth=depth)
    gl, obs = sim.likelihoods.copy(), sim.observed.copy()
    rng = np.random.default_rng(5000 + seed)
    cohort = B.random_cohort(rng, n, length).astype(np.float32)
    # Exactly balanced cohort: two mirror-image cells (their leans cancel exactly), every other cell unobserved.
    gl[:, BALANCED], obs[:, BALANCED] = 1.0 / 3.0, False
    gl[3, BALANCED], gl[8, BALANCED] = (0.9, 0.09, 0.01), (0.01, 0.09, 0.9)
    obs[[3, 8], BALANCED] = True
    # No cell distinguishes the alleles: unobserved cells and three exactly symmetric heterozygotes (enough carriers
    # for the release rule's two supporters). Its cohort law is
    # symmetric too (a law fitted to allele-symmetric cells), so the site is the same data in both codings.
    gl[:, UNORIENTED], obs[:, UNORIENTED] = 1.0 / 3.0, False
    gl[[1, 6, 11], UNORIENTED], obs[[1, 6, 11], UNORIENTED] = (0.05, 0.9, 0.05), True
    cohort[:, UNORIENTED, 1] = cohort[:, UNORIENTED, 0]
    intervals = rng.uniform(1e-5, 4e-4, length - 1)
    return gl, obs, cohort, intervals, sim.sample_ids


def _transformed(gl, obs, cohort, intervals, exchange, mirror):
    """The same evidence with REF and ALT exchanged at the ``exchange`` sites and, with ``mirror``, the sites (and
    the intervals between them) reversed. Exact: values are moved, never recomputed."""
    gl, cohort = gl.copy(), cohort.copy()
    gl[:, exchange] = gl[:, exchange, ::-1]
    cohort[:, exchange] = cohort[:, exchange, ::-1]
    if mirror:
        gl, obs, cohort, intervals = gl[:, ::-1], obs[:, ::-1], cohort[:, ::-1], intervals[::-1]
    return tuple(np.ascontiguousarray(a) for a in (gl, obs, cohort, intervals))


def _cases(seed, length):
    """(exchange mask, mirror) of the transformations checked: a random subset, one site, every site, the mirror, and
    the mirror with a random subset."""
    rng = np.random.default_rng(900 + seed)
    one = np.zeros(length, dtype=bool)
    one[BALANCED] = True
    none = np.zeros(length, dtype=bool)
    return (
        (rng.random(length) < 0.5, False),
        (one, False),
        (np.ones(length, dtype=bool), False),
        (none, True),
        (rng.random(length) < 0.5, True),
    )


def _back(values, exchange, mirror, *, alleles=False, probability=False):
    """A [K, L] product array of a transformed block in the original site order and allele coding."""
    values = np.asarray(values)
    if mirror:
        values = values[:, ::-1]
    if alleles:
        values = np.where(exchange[None, :] & (values >= 0), 1 - values, values)
    if probability:
        values = np.where(exchange[None, :], 1.0 - values, values)
    return values


def test_alt_fractions_are_normalised_and_a_cell_lean_is_exactly_antisymmetric():
    rng = np.random.default_rng(450)
    gl = rng.uniform(1e-3, 1.0, (7, 11, 3))
    scale = rng.uniform(0.2, 3.0, (7, 11, 1))
    expected = (0.5 * gl[..., 1] + gl[..., 2]) / gl.sum(axis=2)
    assert_allclose(cell_alt_fraction(gl), expected, **TOL)  # the same fraction in another order of operations
    assert_allclose(cell_alt_fraction(gl * scale), expected, **TOL)  # the scale of a cell's likelihoods cancels
    # Exact by construction: the exchange hands the same operands to the same operations, with one sign changed.
    assert_array_equal(allele_lean(np.ascontiguousarray(gl[..., ::-1])), -allele_lean(gl))
    assert_array_equal(allele_lean(np.full((2, 3, 3), 1.0 / 3.0)), np.zeros((2, 3)))  # exact: L2 - L0 is 0
    # One REF and one ALT read (Codex's check of X2-01): GL (0.0099, 0.25, 0.0099) normalised, mixed with 1 % of a
    # background at allele frequency 0.05. The mixed cell sums to 0.9936; 4.49 read 0.5 L1 + L2 = 0.49682 in both
    # codings. The cell leans to neither allele: its normalised fraction is exactly 1/2 (L0 == L2).
    cell = np.array([0.0099, 0.25, 0.0099])
    cell /= cell.sum()
    law = np.array([0.95**2, 0.05**2])
    mixed = mix_likelihoods(cell[None, None, :], background_likelihoods(cell[None, None, :], law[None, None, :]), 0.01)
    assert abs(mixed.sum() - 1.0) > 1e-3
    assert abs((0.5 * mixed[..., 1] + mixed[..., 2]).item() - 0.5) > 100 * HALF_BAND
    assert cell_alt_fraction(mixed).item() == 0.5  # exact: lean 0
    assert_array_equal(cell_alt_fraction(mixed[..., ::-1]), cell_alt_fraction(mixed))


def test_the_cohort_major_allele_is_coded_zero_and_a_balanced_site_follows_its_first_leaning_sample():
    ref, alt, het, none = (0.98, 0.01, 0.01), (0.01, 0.01, 0.98), (0.05, 0.9, 0.05), (1 / 3, 1 / 3, 1 / 3)
    weak_ref, weak_alt = (0.3334, 0.3333, 0.3333), (0.3333, 0.3333, 0.3334)  # leans of 5e-5 > HALF_BAND
    columns = [
        (ref, ref, alt, none),  # REF is the major allele: kept
        (alt, het, alt, ref),  # ALT is the major allele: exchanged
        (alt, ref, none, none),  # balanced; the first leaning sample leans to ALT: exchanged
        (none, ref, alt, het),  # balanced; the first leaning sample leans to REF: kept
        (het, none, none, het),  # no cell distinguishes the alleles: the supplied coding
        (weak_alt, weak_ref, none, none),  # balanced by two weak leans: the first decides
    ]
    gl = np.ascontiguousarray(np.array(columns, dtype=np.float64).transpose(1, 0, 2))
    obs = ~np.all(gl == 1 / 3, axis=2)
    assert 5e-5 > HALF_BAND
    for supplied in (False, True):
        shown = block_presentation(gl, obs, supplied_exchange=supplied)
        assert_array_equal(shown.exchanged, [False, True, True, False, supplied, True])
        assert_array_equal(shown.unoriented, [False, False, False, False, True, False])
    # Names decide the canonical sample order: with the first two samples' names exchanged, the other sample decides
    # the balanced sites, and nothing else changes.
    renamed = block_presentation(gl, obs, sample_ids=("b", "a", "c", "d"))
    assert_array_equal(renamed.exchanged, [False, True, False, False, False, False])
    # A lean inside the band does not decide while another sample leans by more than the band.
    gl[0, 2] = (0.33334, 0.33333, 0.33333)  # lean 5e-6 to REF
    gl[1, 2], gl[2, 2] = alt, ref
    obs[:3, 2] = True
    assert abs(allele_lean(gl)[0, 2]) < HALF_BAND
    assert bool(block_presentation(gl, obs).exchanged[2])
    # ... and decides when no sample does: the exact rule orients every site that any cell orients.
    gl[1, 2], gl[2, 2] = none, none
    obs[1:3, 2] = False
    assert not bool(block_presentation(gl, obs).exchanged[2])


@pytest.mark.parametrize("seed", range(6))
def test_every_labelling_and_direction_of_a_block_is_presented_as_the_same_arrays(seed):
    gl, obs, cohort, intervals, names = _block(seed)
    length = gl.shape[1]
    base = block_presentation(gl, obs, sample_ids=names)
    shown = base.present(gl, obs, cohort, intervals)
    lean = allele_lean(gl)
    oriented = np.any(lean != 0.0, axis=0)
    assert not oriented[UNORIENTED] and oriented[BALANCED] and abs(lean[:, BALANCED].sum()) == 0.0
    # The major allele is 0: no presented site has a cohort ALT fraction above 1/2 beyond the band.
    presented_lean = np.where(shown[1], allele_lean(shown[0]), 0.0).sum(axis=0) / np.maximum(shown[1].sum(axis=0), 1)
    assert np.all(presented_lean <= HALF_BAND)
    for exchange, mirror in _cases(seed, length):
        twin_inputs = _transformed(gl, obs, cohort, intervals, exchange, mirror)
        twin = block_presentation(twin_inputs[0], twin_inputs[1], sample_ids=names)
        expected = base.exchanged ^ (exchange & oriented)
        assert_array_equal(twin.exchanged, expected[::-1] if mirror else expected)
        assert_array_equal(twin.unoriented, ~oriented[::-1] if mirror else ~oriented)
        assert twin.reversed_sites == (base.reversed_sites != mirror)
        # Bitwise: exchanges and reversals move values; nothing is recomputed (exact by construction).
        for mine, theirs in zip(twin.present(*twin_inputs), shown, strict=True):
            assert_array_equal(mine, theirs)
    # The canonical sample order is by name: permuting the input rows changes nothing.
    order = np.random.default_rng(70 + seed).permutation(len(names))
    permuted = block_presentation(gl[order], obs[order], sample_ids=tuple(names[i] for i in order))
    assert_array_equal(permuted.exchanged, base.exchanged)
    assert permuted.reversed_sites == base.reversed_sites


def test_a_block_with_palindromic_cohort_keys_takes_its_direction_from_the_first_asymmetric_sample():
    ref, alt, none = (0.98, 0.01, 0.01), (0.01, 0.01, 0.98), (1 / 3, 1 / 3, 1 / 3)
    # Every site: one REF/REF cell and nothing else, so the cohort keys (1 observed cell, the same |lean|) are a
    # palindrome; the samples' rows are not.
    rows = [(ref, none, none, none), (none, none, ref, none), (none, ref, none, ref)]
    gl = np.array(rows, dtype=np.float64)
    obs = ~np.all(gl == 1 / 3, axis=2)
    base = block_presentation(gl, obs)
    mirrored = block_presentation(np.ascontiguousarray(gl[:, ::-1]), np.ascontiguousarray(obs[:, ::-1]))
    assert base.reversed_sites != mirrored.reversed_sites
    assert_array_equal(base.present(gl, obs)[0], mirrored.present(gl[:, ::-1], obs[:, ::-1])[0])
    # A block that is its own mirror image has no direction and keeps the input order, under either convention.
    palindrome = np.array([(ref, alt, ref), (none, ref, none)], dtype=np.float64)
    seen = ~np.all(palindrome == 1 / 3, axis=2)
    assert not block_presentation(palindrome, seen).reversed_sites
    assert not block_presentation(palindrome, seen, reverse=True).reversed_sites
    # The direction is an arbitrary convention: reversed with the conventions unless it is kept.
    assert block_presentation(gl, obs, reverse=True).reversed_sites != base.reversed_sites
    kept = block_presentation(gl, obs, reverse=True, keep=("discovery.direction",))
    assert kept.reversed_sites == base.reversed_sites


def test_restore_returns_alleles_probabilities_and_sites_to_the_input_coding():
    from haplotype_reconstruction.science.discovery.release import materialise
    from haplotype_reconstruction.science.discovery.search import BlockSearch

    sim = B.simulate_block(3, n=12, length=9, k=2, depth=6.0)
    kept = np.array([1, 1, 0, 1, 1, 1, 0, 1, 1], dtype=bool)
    positions = np.arange(1, 10, dtype=np.int64) * 100
    gl, obs = sim.likelihoods[:, kept], sim.observed[:, kept]
    config = DiscoveryParameters()
    plain = search_block(gl, obs, config, bin_reset=B.BIN_RESET)
    reference = materialise(0, 0, positions, kept, gl, obs, plain, config, kept_only=True)
    shown = BlockPresentation(
        exchanged=np.array([0, 1, 1, 0, 0, 1, 0], dtype=bool), unoriented=np.zeros(7, dtype=bool), reversed_sites=True
    )
    gl_shown, obs_shown, _, _ = shown.present(gl, obs)
    found = search_block(gl_shown, obs_shown, config, bin_reset=B.BIN_RESET)
    assert isinstance(found, BlockSearch) and found.selected is not None
    product = materialise(
        0, 0, shown.sites(positions), shown.sites(kept), gl_shown, obs_shown, found, config, kept_only=True
    )
    restored = shown.restore(product, positions, kept)
    assert_array_equal(restored.positions, positions)
    assert_array_equal(restored.kept, kept)
    # A well-identified block (depth 6): the same two founders whatever the presentation; rows may be ordered
    # differently, so compare the founders as a set.
    assert restored.founders == reference.founders == 2
    assert B.rows_as_set(restored.latent) == B.rows_as_set(reference.latent)
    assert B.rows_as_set(restored.calls) == B.rows_as_set(reference.calls)
    assert np.all(restored.calls[:, ~kept] == -1) and np.all(restored.alt_probability[:, ~kept] == 0.5)
    order = [int(np.flatnonzero((reference.latent == row).all(axis=1))[0]) for row in restored.latent]
    assert_allclose(restored.alt_probability, reference.alt_probability[order], **TOL)
    assert_array_equal(restored.support, reference.support[order])
    # No call is released at a site that no cell orients (kept site 2 = block site 3); nothing else changes.
    marked = np.zeros(7, dtype=bool)
    marked[2] = True
    withheld = BlockPresentation(shown.exchanged, marked, shown.reversed_sites).restore(product, positions, kept)
    assert np.any(restored.calls[:, 3] >= 0) and np.all(withheld.calls[:, 3] == -1)
    assert np.all(withheld.alt_probability[:, 3] == 0.5)  # exact: the stored constant
    others = np.arange(9) != 3
    assert_array_equal(withheld.calls[:, others], restored.calls[:, others])
    assert_array_equal(withheld.alt_probability[:, others], restored.alt_probability[:, others])  # exact: same values
    assert_array_equal(withheld.latent, restored.latent)


def test_tied_cell_and_population_families_are_the_same_rows_in_every_labelling():
    """X2-01a: 4.49's "lowest dosage at every tied cell" was REF/REF at every unobserved cell, so exchanging one site
    produced a seed row that neither family held (000/022 against 020/002). In the presentation "low" is the
    cohort-major homozygote of its own site, which an exchange does not move."""
    gl, obs, _, _, names = _block(2)
    length = gl.shape[1]
    exchange = np.random.default_rng(12).random(length) < 0.5
    exchange[[BALANCED, UNORIENTED]] = True
    swapped = gl.copy()
    swapped[:, exchange] = swapped[:, exchange, ::-1]
    families = []
    for likelihoods in (gl, swapped):
        shown = block_presentation(likelihoods, obs, sample_ids=names)
        coded, seen, _, _ = shown.present(likelihoods, obs)
        growth = moves.growth_inputs(coded, seen)
        families.append((growth.dosages, growth.seed_rows, shown.exchanged, shown.reversed_sites))
    (dosages, seeds, flags, mirrored), (dosages_s, seeds_s, flags_s, _) = families
    assert len(dosages) == len(dosages_s) == 2 and len(seeds) == len(seeds_s)
    for mine, theirs in zip(dosages + seeds, dosages_s + seeds_s, strict=True):
        assert_array_equal(mine, theirs)  # the same rows in the search's coding
    # In the input codings they are the exchanged rows: dosage d becomes 2 - d at the exchanged sites.
    oriented = np.any(allele_lean(gl) != 0.0, axis=0)
    assert_array_equal(flags_s, flags ^ (exchange & oriented))
    low = dosages[0][:, ::-1] if mirrored else dosages[0]  # the search's site order back to the input's
    major = np.where(flags, 2, 0)  # the cohort-major homozygote of each site in the input coding
    in_input_coding = np.where(flags[None, :], 2 - low, low)
    unobserved_oriented = ~obs & oriented[None, :]
    assert_array_equal(in_input_coding[unobserved_oriented], np.broadcast_to(major, obs.shape)[unobserved_oriented])


@pytest.mark.parametrize("seed", [1, 4, 6])
def test_discover_block_commutes_with_site_exchanges_mirroring_and_row_permutation(seed):
    gl, obs, cohort, intervals, names = _block(seed)
    length = gl.shape[1]
    config = DiscoveryParameters()

    def run(likelihoods, observed, law, gaps, ids=names):
        # Outlier mixing with allele misreads: mixing after the presentation keeps the inputs bit-identical.
        return discover_block(
            B.block_evidence(likelihoods, observed, ids, cohort=law), config, outlier_rate=0.01,
            allele_misread=0.005, bin_reset=B.BIN_RESET, intervals=gaps,
        )

    base = run(gl, obs, cohort, intervals)
    assert base is not None and base.founders >= 1
    oriented = np.any(allele_lean(gl) != 0.0, axis=0)
    # No cell distinguishes the alleles of the unoriented site: nothing is released there in any labelling.
    assert np.all(base.calls[:, UNORIENTED] == -1)
    twins = [(run(*_transformed(gl, obs, cohort, intervals, exchange, mirror)), exchange, mirror)
             for exchange, mirror in _cases(seed, length)]
    order = np.random.default_rng(70 + seed).permutation(len(names))
    permuted = run(gl[order], obs[order], cohort[order], intervals, tuple(names[i] for i in order))
    twins.append((permuted, np.zeros(length, dtype=bool), False))
    for twin, exchange, mirror in twins:
        assert twin is not None and twin.founders == base.founders
        calls = _back(twin.calls, exchange, mirror, alleles=True)
        assert_array_equal(calls, base.calls)  # the same founders in the same row order
        latent = _back(twin.latent, exchange, mirror, alleles=True)
        # The binary placeholder of a site that no cell orients is a convention; everywhere else it is the founder.
        assert_array_equal(latent[:, oriented], base.latent[:, oriented])
        assert_array_equal(_back(twin.support, exchange, mirror), base.support)
        assert_array_equal(_back(twin.latent_unknown, exchange, mirror), base.latent_unknown)
        assert_allclose(_back(twin.alt_probability, exchange, mirror, probability=True), base.alt_probability, **TOL)
        assert len(twin.tied_panels) == len(base.tied_panels)
        for mine, theirs in zip(twin.tied_panels, base.tied_panels, strict=True):
            mine = _back(mine, exchange, mirror, alleles=True)
            assert_array_equal(mine[:, oriented], theirs[:, oriented])
        assert (twin.ambiguous, twin.tied_alternatives, twin.unresolved) == (
            base.ambiguous, base.tied_alternatives, base.unresolved)
        assert twin.copies == base.copies
        assert_array_equal(twin.search.k_values, base.search.k_values)
        assert (twin.search.stop_reason, twin.search.limits, twin.search.certified, twin.search.shadow_merged) == (
            base.search.stop_reason, base.search.limits, base.search.certified, base.search.shadow_merged)
        assert_allclose(twin.nll, base.nll, **TOL)
        assert_allclose(twin.unknown_copies, base.unknown_copies, **TOL)
        assert_allclose(twin.search.k_log_scores, base.search.k_log_scores, **TOL)
        assert_allclose(twin.search.score_margin, base.search.score_margin, **TOL)


def test_the_selected_paths_are_identical_in_every_labelling_and_direction():
    gl, obs, _, intervals, names = _block(4)
    config = DiscoveryParameters()

    def paths(likelihoods, observed, gaps):
        shown = block_presentation(likelihoods, observed, sample_ids=names)
        coded, seen, _, spaced = shown.present(likelihoods, observed, None, gaps)
        found = search_block(coded, seen, config, bin_reset=B.BIN_RESET, intervals=spaced, sample_ids=names).selected
        assert found is not None
        segments = found.bin_assignments
        return (found.haplotypes, found.assignments, segments.seg_offsets, segments.seg_bstart, segments.seg_bstop,
                segments.seg_a, segments.seg_b)

    base = paths(gl, obs, intervals)
    none = np.zeros((gl.shape[0], gl.shape[1], 2), dtype=np.float32)
    for exchange, mirror in _cases(4, gl.shape[1]):
        twin_gl, twin_obs, _, twin_gaps = _transformed(gl, obs, none, intervals, exchange, mirror)
        for mine, theirs in zip(paths(twin_gl, twin_obs, twin_gaps), base, strict=True):
            assert_array_equal(mine, theirs)
