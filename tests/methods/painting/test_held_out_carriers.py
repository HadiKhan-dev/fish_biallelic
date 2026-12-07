"""Leave-one-site-out carriers of the painting's posterior (painting.held_out; refit fr09).

The kernel's held-out carrier of every sample and selected site equals an independent recomputation: the release
chain (the production read_decode.chain_statistics / fidelity.chain_statistics) run on the same emissions with that
site's evidence removed for that sample (its read-state factors one, its genotype-likelihood term out of the scalar
emission, the bin's read matrices recompiled with the tempering correction held at its full-data value). Decisions
compare exactly; masses within 1e-6 (the production chain multiplies float32 read matrices: rounding of that order,
far below the release gate's scale). The release masses of the pass equal those without the held-out request.
"""

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import fidelity, read_operator
from haplotype_reconstruction.science.painting.held_out import _gl_term
from haplotype_reconstruction.science.painting.read_decode import ReadEmissions, chain_statistics, release_posteriors

from . import _builders as B

pytestmark = pytest.mark.method_unit("pr12")

OWN, NAMED, TAU, FLOOR = 5, 3, 0.9, float(np.log(1e-6))
SIZES = (6, 9, 7)


def _inputs(seed):
    rng = np.random.default_rng(seed)
    samples, count = 4, sum(SIZES)
    law = rng.dirichlet(np.ones(OWN), size=(count, samples))
    transition = 0.1 * law[:, :, None] + 0.9 * np.eye(OWN)[None, None]
    counts = rng.integers(0, 5, (samples, count, 2)).astype(float)
    observed = rng.random((samples, count)) < 0.85
    gl = rng.dirichlet(np.full(3, 0.6), size=(samples, count))
    cohort = rng.dirichlet(np.ones(3), size=(samples, count))
    alt = np.vstack((rng.integers(0, 2, (NAMED, count)).astype(float), rng.uniform(0.1, 0.9, count)))
    bypass = np.array([False, False, True, False])
    starts, stops = np.cumsum([0, *SIZES[:-1]]), np.cumsum(SIZES)
    tape, entry = read_operator.site_tape(
        (transition, law, rng.random((samples, count, 4, OWN))), observed, alt, gl, (gl * cohort).sum(axis=2), 0.01,
        starts, stops, np.empty((0, 0, 0)), np.full(samples, 0.01), np.empty(0), np.zeros(samples), bypass, 0.0, None,
    )
    weight = rng.uniform(0.3, 1.0, (samples, len(SIZES)))
    matrices, logs = read_operator.bin_matrices(tape, entry, weight)
    n_labels = NAMED + 1
    raw = rng.normal(0.0, 2.0, (samples, n_labels * n_labels, len(SIZES)))
    raw = 0.5 * (raw + raw.reshape(samples, n_labels, n_labels, -1).transpose(0, 2, 1, 3).reshape(raw.shape))
    raw[:2, 0 * n_labels + 1] += 12.0                  # samples 0 and 1 favour founders (0, 1) strongly
    raw[:2, 1 * n_labels + 0] += 12.0
    candidate = observed & (counts.sum(axis=2) > 0)
    capable = np.array([1, 1, 1, 0])
    theta = B.random_transition(rng, n_labels, len(SIZES) - 1)
    model = B.chain_model(theta, 0.03, 0.25, n_labels)
    return dict(tape=tape, entry=entry, weight=weight, matrices=matrices, logs=logs, raw=raw, gl=gl, alt=alt,
                candidate=candidate, capable=capable, model=model, starts=starts, stops=stops, samples=samples)


def _named_best(faithful, n_labels):
    named = np.array([True] * NAMED + [False])
    best, best_mass = None, -1.0
    for a in range(n_labels):
        for b in range(a, n_labels):
            if named[a] and named[b]:
                m = faithful[a, b] + (faithful[b, a] if b != a else 0.0)
                if m > best_mass:
                    best, best_mass = (a, b), m
    return best, best_mass


def _recompute_read(p, mixed, sample, site):
    """The named-pair best mass at the site's bin with the site's evidence removed for ``sample`` (module docstring)."""
    tape, weight = p["tape"], p["weight"]
    one = slice(sample, sample + 1)
    starts, stops, first, second, codes, alt, transition, law, bypass, factors = tape
    sub = (starts, stops, first, second, codes, alt, np.ascontiguousarray(transition[:, one]),
           np.ascontiguousarray(law[:, one]), np.ascontiguousarray(bypass[one]), np.ascontiguousarray(factors[one]))
    w1 = np.ascontiguousarray(weight[one])
    representative = read_operator._representatives(sub)

    def gauge_of(tape_):
        tempered, exponent = read_operator._tempered_tape(tape_, w1)
        matrices = np.empty((1, len(first), len(starts), p["entry"].shape[1], p["entry"].shape[1]), dtype=np.float32)
        scale = np.empty((1, len(first), len(starts)))
        read_operator._compile_bins(tempered, exponent, representative, matrices, scale)
        return matrices, scale

    _, gauge = gauge_of(sub)
    hidden = np.array(sub[-1], copy=True)
    hidden[0, site] = 1.0
    matrices, hidden_gauge = gauge_of(sub[:-1] + (hidden,))
    read_log = hidden_gauge + (p["logs"][one] - gauge)          # the tempering correction held
    b = int(np.searchsorted(stops, site, side="right"))
    n_labels = NAMED + 1
    raw = np.array(p["raw"][one], copy=True)
    for x in range(n_labels):
        for y in range(n_labels):
            raw[0, x * n_labels + y, b] -= weight[sample, b] * _gl_term(alt, x, y, site, x == y and x < NAMED, mixed,
                                                                        sample, site, FLOOR)
    emissions = ReadEmissions(raw, matrices, read_log, np.ascontiguousarray(p["entry"][one]), 1,
                              bypass=np.ascontiguousarray(bypass[one]))
    tracks = fidelity.track_states(p["capable"])
    model = p["model"]
    *_, masses = chain_statistics(emissions, tracks, p["capable"], model.transition, model.fidelity, model.share,
                                  np.ones(1, dtype=np.bool_), model.destination, want_masses=True, need_stats=False)
    return _named_best(masses[0, :n_labels * n_labels, b].reshape(n_labels, n_labels), n_labels)


def _release(p, mixed, held_out):
    emissions = ReadEmissions(p["raw"], p["matrices"], p["logs"], p["entry"], 1, bypass=p["tape"][8],
                              held_out_at=lambda strength: (p["tape"], p["weight"], mixed, p["candidate"]))
    n_labels = NAMED + 1
    paths = np.zeros((p["samples"], 2, len(SIZES)), dtype=np.int32)
    return release_posteriors(emissions, p["model"], p["capable"], paths, paths, np.arange(n_labels, dtype=np.int64),
                              np.zeros((len(SIZES), n_labels), dtype=np.int32), held_out=held_out)


@pytest.mark.parametrize("seed", [3, 11])
def test_read_state_held_out_carriers_equal_a_recomputation_without_the_site(seed):
    p = _inputs(seed)
    mixed = np.ascontiguousarray(p["gl"])
    named = np.array([True] * NAMED + [False])
    plain = _release(p, mixed, None)
    first, second, route, mass = _release(p, mixed, (named, TAU, FLOOR, True))[-1]    # every exact cell complete
    production = _release(p, mixed, (named, TAU, FLOOR, False))
    # the same release masses as without the request (the same arithmetic; a tolerance per AGENTS 2.6)
    np.testing.assert_allclose(production[0], plain[0], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(production[1], plain[1], rtol=1e-9, atol=1e-10)
    np.testing.assert_array_equal(production[-1][0], first)                      # pruning changes no decision
    np.testing.assert_array_equal(production[-1][1], second)
    assert set(np.unique(route)) >= {0, 2}
    for sample in range(p["samples"]):
        for site in range(sum(SIZES)):
            if not p["candidate"][sample, site]:
                assert route[sample, site] == 0
                continue
            best, best_mass = _recompute_read(p, mixed, sample, site)
            expected = best if best_mass >= TAU else None
            got = (int(first[sample, site]), int(second[sample, site])) if first[sample, site] >= 0 else None
            assert got == expected, (sample, site, got, expected, best_mass)
            if route[sample, site] == 2:
                np.testing.assert_allclose(mass[sample, site], best_mass, rtol=0, atol=1e-6)


def test_genotype_likelihood_route_held_out_carriers_equal_a_recomputation_without_the_site():
    p = _inputs(5)
    n_labels = NAMED + 1
    tracks = fidelity.track_states(p["capable"])
    mixed = np.ascontiguousarray(p["gl"])
    named = np.array([True] * NAMED + [False])
    site_bin = np.repeat(np.arange(len(SIZES)), SIZES)
    paths = np.zeros((p["samples"], 2, len(SIZES)), dtype=np.int32)
    inputs = (p["alt"], mixed, p["weight"], p["candidate"], p["starts"], p["stops"])
    out = fidelity.release_posteriors(p["raw"], p["model"], p["capable"], paths, paths,
                                      np.arange(n_labels, dtype=np.int64), np.zeros((len(SIZES), n_labels), dtype=np.int32),
                                      genotypes=(site_bin, p["alt"]), held_out=(named, TAU, FLOOR, True, inputs))
    first, second, route, mass = out[-1]
    model = p["model"]
    for sample in range(p["samples"]):
        for site in range(sum(SIZES)):
            if not p["candidate"][sample, site]:
                continue
            b = site_bin[site]
            raw = np.array(p["raw"][sample:sample + 1], copy=True)
            for x in range(n_labels):
                for y in range(n_labels):
                    raw[0, x * n_labels + y, b] -= p["weight"][sample, b] * _gl_term(
                        p["alt"], x, y, site, x == y and x < NAMED, mixed, sample, site, FLOOR)
            *_, masses = fidelity.chain_statistics(
                fidelity.structured_emissions(raw, tracks), tracks, p["capable"], model.transition, model.fidelity,
                model.share, np.ones(1, dtype=np.bool_), model.destination, want_masses=True)
            best, best_mass = _named_best(masses[0, :n_labels * n_labels, b].reshape(n_labels, n_labels), n_labels)
            expected = best if best_mass >= TAU else None
            got = (int(first[sample, site]), int(second[sample, site])) if first[sample, site] >= 0 else None
            assert got == expected, (sample, site, got, expected, best_mass)
            # both routes are float64 here: the masses agree to summation-order rounding
            np.testing.assert_allclose(mass[sample, site], best_mass, rtol=1e-9, atol=1e-10)


def test_the_fine_painting_carries_its_held_out_carriers_through_a_partial_restore(tmp_path):
    """paint_chromosome(held_out=True) on the genotype-likelihood route: the product's held-out cells are where the
    held-out carrier differs from the release (held_out_labels), every eligible cell has one route, and a partial
    progress restore (one sample block decoded again with another batch size) gives the same cells."""
    from haplotype_reconstruction.stages.painting.compute import PROGRESS_BLOCK_SAMPLES, paint_chromosome
    from haplotype_reconstruction.stages.painting.tasks import _Progress
    from haplotype_reconstruction.store.container import CheckpointFile

    from .test_pr19_pair_summary_records import _Partial, _case

    panel, source, params = _case(n_samples=PROGRESS_BLOCK_SAMPLES + 6)
    file = CheckpointFile(tmp_path / "c1.ckpt", name="c1", kind="contig")
    progress = _Progress(file, "held-out-identity")

    def paint(**kwargs):
        return paint_chromosome((panel,), source, params, B.genetic_map(), reverse=False, robustness_epsilon=0.001,
                                site_correlation=0.0, held_out=True, copy_mass=B.COPY_MASS, **kwargs).components[0]

    whole = paint(batch_samples=8, progress=progress)
    resumed = paint(batch_samples=3, progress=_Partial(_Progress(file, progress.identity)))
    assert whole.held_out_cells is not None and whole.held_out_cells.shape[1] == 2
    assert int(np.sum(whole.held_out_routes)) == int(whole.eligible.sum()) * whole.states.n_sites
    np.testing.assert_array_equal(resumed.held_out_cells, whole.held_out_cells)
    np.testing.assert_array_equal(resumed.held_out_rows, whole.held_out_rows)
    labels = whole.held_out_labels()
    released = whole.site_labels(np.asarray(whole.states.positions))
    differs = np.zeros(labels.shape[::2], dtype=bool)
    differs[whole.held_out_cells[:, 0], whole.held_out_cells[:, 1]] = True
    same = np.all(labels == released, axis=1)
    assert np.all(same[~differs])                        # every other cell keeps the release


def test_held_out_read_kernel_resists_cancellation_and_prunes_unreachable_classes():
    """Guard against numerical and pruning regressions in ``held_out_read_kernel``:
    (a) extreme ratio on one pair must not cancel remaining bounds in Step (c);
    (b) an unreachable foreign class (zero entry mass and diagonal self-loop only) must not disable Step (b)
    certification; (c) an asymmetric ``read_init`` under swapped pair ``perm`` must index ``entering`` by the
    permuted class."""
    from haplotype_reconstruction.science.painting.held_out import held_out_read_kernel
    from haplotype_reconstruction.science.painting.read_chain import track_pair_maps

    # (a) Cancellation fixture: pair (1, 1) has tiny fmin -> huge high_ratio; pruned must agree with complete
    n_labels = 3
    capable = np.array([True, True, False])
    tracks = fidelity.track_states(capable)
    n_tracks = len(tracks.labels)
    n_pairs = n_tracks * n_tracks
    n_classes = 2
    em_label = np.where(tracks.fidelity == 1, n_labels - 1, tracks.labels).astype(np.int64)
    unordered, swap = track_pair_maps(tracks.labels, em_label, n_labels)
    u_count = n_labels * (n_labels + 1) // 2
    first_label, second_label = (np.ascontiguousarray(a, dtype=np.int64) for a in np.triu_indices(n_labels))
    emissions = np.full((1, n_pairs, 1), -20.0)
    # give (0, 0) mass ~0.9 and (1, 1) mass ~0.09, rest ~0.01
    p00 = int(np.flatnonzero((tracks.labels[:, None] == 0) & (tracks.labels[None, :] == 0)
                             & (tracks.fidelity[:, None] == 0) & (tracks.fidelity[None, :] == 0))[0])
    p11 = int(np.flatnonzero((tracks.labels[:, None] == 1) & (tracks.labels[None, :] == 1)
                             & (tracks.fidelity[:, None] == 0) & (tracks.fidelity[None, :] == 0))[0])
    p01 = int(np.flatnonzero((tracks.labels[:, None] == 0) & (tracks.labels[None, :] == 1)
                             & (tracks.fidelity[:, None] == 0) & (tracks.fidelity[None, :] == 0))[0])
    emissions[0, p00, 0] = 0.0
    emissions[0, p11, 0] = np.log(0.1)
    emissions[0, p01, 0] = np.log(0.01)
    read = np.zeros((1, u_count, 1, n_classes, n_classes), dtype=np.float32)
    read[..., 0, 0] = 1.0
    read[..., 1, 1] = 1.0
    read_log = np.zeros((1, u_count, 1))
    perm = np.arange(n_classes, dtype=np.int64)
    read_init = np.array([[0.5, 0.5]])
    initial = np.zeros(n_tracks)
    transition = np.zeros((0, 2, n_labels))
    fidelity_edges = np.zeros((0, 2, 2))
    starts, stops = np.array([0], dtype=np.int64), np.array([1], dtype=np.int64)
    codes = np.empty((0, 0), dtype=np.int64)
    alt = np.array([[0.01], [0.99], [0.5]])
    tape_transition = np.zeros((1, 1, n_classes, n_classes))
    tape_transition[0, 0] = np.eye(n_classes)
    factors = np.ones((1, 1, u_count, n_classes))
    u11 = int(unordered[p11])
    u01 = int(unordered[p01])
    factors[0, 0, u11, 0] = 1.0
    factors[0, 0, u11, 1] = 2.0 ** -60       # huge high_ratio on (1, 1), moderate exact_ratio
    factors[0, 0, u01, 0] = 0.01
    factors[0, 0, u01, 1] = 0.01             # exact_ratio ~ 100 on (0, 1) -> pushes (0, 0) well below 0.9
    mixed = np.array([[[0.98, 0.01, 0.01]]])
    weight = np.ones((1, 1))
    candidate = np.ones((1, 1), dtype=np.bool_)
    named = np.array([True, True, False], dtype=np.bool_)
    args = (emissions, read, read_log, unordered, swap, perm, read_init, tracks.labels, tracks.fidelity,
            tracks.error_of, capable.astype(np.int64), initial, transition, fidelity_edges, 0.05,
            np.ones(1, dtype=np.bool_), False, False, False, starts, stops, first_label, second_label,
            codes, alt, tape_transition, factors, np.zeros(1, dtype=np.bool_), weight, mixed, candidate, named,
            0.9, -50.0)
    pruned = held_out_read_kernel(*args, False)
    exact = held_out_read_kernel(*args, True)
    assert (int(pruned[1][0, 0]), int(pruned[2][0, 0])) == (int(exact[1][0, 0]), int(exact[2][0, 0])) == (-1, -1)
    np.testing.assert_allclose(pruned[4][0, 0], exact[4][0, 0], rtol=1e-9, atol=1e-10)

    # (b) Unreachable foreign class (read_init[:, 1] == 0, self-loop only, factors[..., 1] == 0): Step (b) certifies!
    factors_f = np.ones((1, 1, u_count, n_classes))
    factors_f[0, 0, :, 1] = 0.0
    read_init_f = np.array([[1.0, 0.0]])
    em_f = np.full((1, n_pairs, 1), -30.0)
    em_f[0, p00, 0] = 0.0
    res_f = held_out_read_kernel(
        em_f, read, read_log, unordered, swap, perm, read_init_f, tracks.labels, tracks.fidelity,
        tracks.error_of, capable.astype(np.int64), initial, transition, fidelity_edges, 0.05,
        np.ones(1, dtype=np.bool_), False, False, False, starts, stops, first_label, second_label,
        codes, alt, tape_transition, factors_f, np.zeros(1, dtype=np.bool_), weight,
        np.array([[[0.5, 0.25, 0.25]]]), candidate, named, 0.9, -50.0, False,
    )
    assert int(res_f[3][0, 0]) == 1 and (int(res_f[1][0, 0]), int(res_f[2][0, 0])) == (0, 0)

    # (c) Perm-asymmetric read_init on a swapped pair (p10): entering must index perm[c] when pair_swap[p] is True.
    p10 = int(np.flatnonzero((tracks.labels[:, None] == 1) & (tracks.labels[None, :] == 0)
                             & (tracks.fidelity[:, None] == 0) & (tracks.fidelity[None, :] == 0))[0])
    assert bool(swap[p10])
    n_c3 = 3
    read3 = np.zeros((1, u_count, 1, n_c3, n_c3), dtype=np.float32)
    for ci in range(n_c3):
        read3[..., ci, ci] = 1.0
    perm3 = np.array([0, 2, 1], dtype=np.int64)
    read_init_asym = np.array([[0.0, 1.0, 0.0]])
    em_p = np.full((1, n_pairs, 1), -50.0)
    em_p[0, p00, 0] = np.log(9.5)
    em_p[0, p10, 0] = 0.0
    tape3 = np.zeros((1, 1, n_c3, n_c3))
    tape3[0, 0] = np.eye(n_c3)
    factors_p = np.ones((1, 1, u_count, n_c3))
    factors_p[0, 0, int(unordered[p10]), 2] = 2.0 ** -50  # only p10 enters class 2 via perm3[2] = 1
    pruned_p = held_out_read_kernel(
        em_p, read3, read_log, unordered, swap, perm3, read_init_asym, tracks.labels, tracks.fidelity,
        tracks.error_of, capable.astype(np.int64), initial, transition, fidelity_edges, 0.05,
        np.ones(1, dtype=np.bool_), False, False, False, starts, stops, first_label, second_label,
        codes, alt, tape3, factors_p, np.zeros(1, dtype=np.bool_), weight,
        np.array([[[0.98, 0.01, 0.01]]]), candidate, named, 0.9, -50.0, False,
    )
    exact_p = held_out_read_kernel(
        em_p, read3, read_log, unordered, swap, perm3, read_init_asym, tracks.labels, tracks.fidelity,
        tracks.error_of, capable.astype(np.int64), initial, transition, fidelity_edges, 0.05,
        np.ones(1, dtype=np.bool_), False, False, False, starts, stops, first_label, second_label,
        codes, alt, tape3, factors_p, np.zeros(1, dtype=np.bool_), weight,
        np.array([[[0.98, 0.01, 0.01]]]), candidate, named, 0.9, -50.0, True,
    )
    assert (int(pruned_p[1][0, 0]), int(pruned_p[2][0, 0])) == (int(exact_p[1][0, 0]), int(exact_p[2][0, 0])) == (0, 1)
    np.testing.assert_allclose(pruned_p[4][0, 0], exact_p[4][0, 0], rtol=1e-9, atol=1e-10)


