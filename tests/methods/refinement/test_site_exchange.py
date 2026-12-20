"""Site exchanges of prepared founder rows under the final refinement objective."""

from dataclasses import replace
from types import SimpleNamespace

import numba
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import AssemblyProduct, ReleaseAxes, ReleaseFamily
from haplotype_reconstruction.contracts.panels import materialise
from haplotype_reconstruction.science.assembly import exchange
from haplotype_reconstruction.science.assembly.exchange import (
    _price_cut,
    _site_trial,
    coded_alleles,
    pair_tables,
    site_exchange_coarse_grid,
    site_exchange_pass,
    site_exchange_prices,
)
from haplotype_reconstruction.science.assembly.refinement.parameters import ACCEPTANCE_GAIN_FLOOR
from haplotype_reconstruction.science.assembly.refinement.work_limit import WindowWorkLimit
from haplotype_reconstruction.science.assembly.release import release_founders
from haplotype_reconstruction.stages.assembly import exchange as stage, final, records
from haplotype_reconstruction.stages.assembly.exchange import (
    _EQUAL_F,
    _site_eligible,
    apply_exchange,
    encode_exchange,
    exchange_components,
    has_candidates,
    latent_identities,
)
from tests.methods.refinement import _builders as B


def _component(cut=None, second=None):
    """Twenty-four straight carriers, sixteen of rows 0 and 1 with partners in rows 2 and 3."""
    diplotypes = np.tile([(0, 2), (1, 2), (0, 3), (1, 3), (2, 2), (3, 3)], (4, 1))
    labels = np.repeat(diplotypes[:, :, None], 6, axis=2)
    truth = np.random.default_rng(428).integers(0, 2, size=(4, 240), dtype=np.int8)
    cuts = [site for site in (cut, second) if site is not None]
    for junction in cuts:
        # The two founders disagree on both sides of the junction, pinning the maximum-gain cut.
        truth[0, junction - 1 : junction + 1] = 0
        truth[1, junction - 1 : junction + 1] = 1
    simulated = B.make_component(428, founders=4, blocks=6, sites=40, samples=24, truth=truth, labels=labels)
    if not cuts:
        return simulated
    panels = list(simulated.panels)
    rows = simulated.component.rows.copy()
    for junction in cuts:
        block, site = divmod(junction, 40)
        if site:
            called = panels[block].inference.copy()
            a, b = rows[:2, block]
            called[[a, b], site:] = called[[b, a], site:]
            panels[block] = replace(
                panels[block], inference=called, released=called.copy(), alt_probability=called.astype(np.float64)
            )
        rows[[0, 1], block + bool(site) :] = rows[[1, 0], block + bool(site) :]
    return replace(simulated, panels=tuple(panels), component=replace(simulated.component, rows=rows))


def _exchange(simulated, families=()):
    settings = B.settings(simulated)
    components, record, remaining = exchange_components(
        (simulated.component,), simulated.panels, simulated.evidence,
        (None,), settings, families, B.team(min(2, numba.config.NUMBA_NUM_THREADS)),
    )
    return components[0], record, remaining, record["report"]["components"][0]


def _called(component, panels):
    return np.concatenate([panel.inference[component.rows[:, b]] for b, panel in enumerate(panels)], axis=1)


def test_repairs_a_planted_exchange_inside_a_block():
    cut = 93
    simulated = _component(cut)
    component, record, _, report = _exchange(simulated)
    assert report["commitments"] == 1
    passed, terminal = report["passes"]
    assert terminal["accepted"] == terminal["site_exchange"]["accepted"] == []
    assert not passed["polish"]["changed"]
    assert passed["accepted"] == []
    accepted, = passed["site_exchange"]["accepted"]
    assert accepted["block"] == 2
    assert accepted["site"] == cut
    assert accepted["block_site"] == cut % 40
    assert accepted["rows"] == [0, 1]
    assert accepted["samples"] == 16
    assert accepted["gain_without_top"] > ACCEPTANCE_GAIN_FLOOR
    assert accepted["F_after"] > accepted["F_before"] + ACCEPTANCE_GAIN_FLOOR
    assert_array_equal(record["block"], [2, 2])
    assert_array_equal(_called(component, apply_exchange(simulated.panels, record)), simulated.founders_true)
    # Rebuilding the scorer or summing in the fit can round scores differently at scales far below the decision.
    assert_allclose(accepted["F_recheck"], accepted["F_after"], rtol=1e-9, atol=1e-8)
    assert_allclose(passed["polish"]["F_before"], accepted["F_after"], rtol=1e-9, atol=1e-8)
    # Forward/backward pricing joins the same float64 terms in a different order from the exact scorer.
    assert_allclose(accepted["priced_gain"], accepted["gain"], rtol=1e-6, atol=1e-6)
    assert_allclose(accepted["priced_gain_without_top"], accepted["gain_without_top"], rtol=1e-6, atol=1e-6)
    assert passed["site_exchange"]["rounds"][0]["pricing_disagreements"] == []
    assert passed["polish"]["F_after"] >= passed["polish"]["F_before"] - ACCEPTANCE_GAIN_FLOOR


def test_leaves_a_correct_panel_and_its_record_unchanged():
    simulated = _component()
    component, record, _, report = _exchange(simulated)
    assert component is simulated.component
    assert report["commitments"] == 0
    passed, = report["passes"]
    assert all(round_["passing"] == 0 for round_ in passed["site_exchange"]["rounds"])
    for field, empty in encode_exchange([]).items():
        assert_array_equal(record[field], empty)
    assert all(a is b for a, b in zip(apply_exchange(simulated.panels, record), simulated.panels, strict=True))


def test_repairs_a_block_boundary_without_appending_rows():
    simulated = _component(80)
    nominal = simulated.component.rows[:, 2:4]
    family = ReleaseFamily.from_mapping(dict(start=2, stop=4, panels=(nominal,), reason="ambiguous_k"))
    component, record, remaining, report = _exchange(simulated, (family,))
    assert report["commitments"] == 1
    passed, terminal = report["passes"]
    assert terminal["site_exchange"]["accepted"] == []
    accepted, = passed["site_exchange"]["accepted"]
    assert (accepted["block"], accepted["block_site"], accepted["rows"]) == (2, 0, [0, 1])
    assert passed["polish"] is not None
    assert len(record["block"]) == 0
    assert remaining[0] is family
    assert_array_equal(_called(component, simulated.panels), simulated.founders_true)


def _pricing_inputs():
    rng = np.random.default_rng(428)
    founders, sites, samples = 4, 31, 13
    # Allow shared latent alleles as well as called and private uncalled alleles.
    haps = rng.choice(np.array([-4, -3, -2, 0, 1], np.int16), size=(founders, sites))
    evidence = rng.lognormal(0, 0.8, (samples, sites, 3)).astype(np.float32)
    kept = rng.random(sites) > 0.2
    kept[[0, -1]] = True
    evidence[rng.random((samples, sites)) < 0.25] = 1.0
    evidence[0, 1:] = evidence[1, :-1] = 1.0  # No informative site on one side of any cut.
    evidence[2] = 1.0
    hazards = rng.uniform(0.0, 0.8, sites)
    hazards[1::5] = 0.0
    return haps, evidence, kept, hazards


def _dense_scorer(haps, evidence, kept, hazards):
    """Direct replication of the ordered two-homologue model, without cut messages or paint."""
    founders = len(haps)
    first = np.repeat(np.arange(founders), founders)
    second = np.tile(np.arange(founders), founders)
    changes = (first[:, None] != first).astype(np.int64) + (second[:, None] != second)
    emissions = B.emission_table(evidence)
    sample_sites = [np.flatnonzero(row) for row in B.informative(evidence, kept)]
    kernels = []
    for sites in sample_sites:
        transitions = []
        for left, right in zip(sites[:-1], sites[1:], strict=True):
            rho = -np.expm1(-hazards[left + 1:right + 1].sum())
            stay, move = 1.0 - rho + rho / founders, rho / founders
            with np.errstate(divide="ignore", invalid="ignore"):
                cost = np.float32(-np.log(move / stay))
                transitions.append(np.where(changes == 0, 0.0, -float(cost) * changes))
        kernels.append(transitions)

    def score(panel):
        codes = B.pair_code(panel[first], panel[second]).T
        result = np.zeros(len(evidence))
        for s, (sites, transitions) in enumerate(zip(sample_sites, kernels, strict=True)):
            if not len(sites):
                continue
            path = emissions[s, sites[0], codes[sites[0]]]
            for site, transition in zip(sites[1:], transitions, strict=True):
                path = np.max(path[:, None] + transition, axis=0) + emissions[s, site, codes[site]]
            result[s] = np.max(path)
        return result

    return score


def test_prices_equal_direct_scores_at_every_cut_and_pair():
    haps, evidence, kept, hazards = _pricing_inputs()
    objective = np.flatnonzero(kept)
    score = _dense_scorer(haps, evidence, kept, hazards)
    baseline = score(haps)
    pa, pb = np.triu_indices(len(haps), 1)
    expected = np.zeros((len(objective), len(pa), len(evidence)))
    for cut, site in enumerate(objective[1:], 1):
        for p, (a, b) in enumerate(zip(pa, pb, strict=True)):
            panel = haps.copy()
            panel[[a, b], site:] = haps[[b, a], site:]
            expected[cut, p] = score(panel) - baseline
    for stride in (1, 3, 10):
        total, strongest = site_exchange_prices(haps, evidence, kept, hazards, stride)
        # Ordered dense and unordered factored recursions add the same terms in different orders.
        assert_allclose(total, expected[::stride].sum(axis=-1), rtol=1e-9, atol=1e-10)
        assert_allclose(strongest, expected[::stride].max(axis=-1), rtol=1e-9, atol=1e-10)
    coarse = site_exchange_coarse_grid(kept, hazards)
    total, strongest = site_exchange_prices(haps, evidence, kept, hazards, cuts=coarse)
    assert_allclose(total, expected[coarse].sum(axis=-1), rtol=1e-9, atol=1e-10)
    assert_allclose(strongest, expected[coarse].max(axis=-1), rtol=1e-9, atol=1e-10)


def test_cut_maxima_equal_plain_state_enumeration():
    rng = np.random.default_rng(28)
    for founders in (2, 3, 4, 9, 30):
        first, second = pair_tables(founders)
        index = np.empty((founders, founders), np.int64)
        index[first, second] = index[second, first] = np.arange(len(first))
        pa, pb = np.triu_indices(founders, 1)
        trials = np.arange(len(pa), dtype=np.int64)
        for _ in range(4):
            # Integer-valued draws create ties in the unchanged-state and swapped-state maxima.
            forward, backward = rng.integers(-20, 21, (2, len(first))).astype(np.float64)
            gains = np.empty(len(pa))
            _price_cut(forward, backward, index, pa, pb, trials, gains)
            expected = np.empty_like(gains)
            for p, (a, b) in enumerate(zip(pa, pb, strict=True)):
                swap = np.arange(founders)
                swap[[a, b]] = swap[[b, a]]
                expected[p] = np.max(forward + backward[index[swap[first], swap[second]]])
            # The two scans maximise the same sums; the tolerance is well below the acceptance quantum.
            assert_allclose(gains + np.max(forward + backward), expected, rtol=1e-9, atol=1e-10)


def test_prices_are_independent_of_threads_and_chunk_boundaries(monkeypatch):
    inputs = _pricing_inputs()
    with B.team(1).scope():
        expected = site_exchange_prices(*inputs, stride=1)
    monkeypatch.setattr(exchange, "_SITE_PRICE_CHUNK_BYTES", 128 * 6 * 3)
    monkeypatch.setattr(exchange, "_SITE_GAIN_BATCH_BYTES", 8 * 6 * 3 * 2)
    with B.team(min(4, numba.config.NUMBA_NUM_THREADS)).scope():
        actual = site_exchange_prices(*inputs, stride=1)
    for a, b in zip(actual, expected, strict=True):
        # Both schedules sum samples in the same order; allow harmless platform differences.
        assert_allclose(a, b, rtol=1e-9, atol=1e-10)
    floor = ACCEPTANCE_GAIN_FLOOR
    assert_array_equal(
        (actual[0] > floor) & (actual[0] - actual[1] > floor),
        (expected[0] > floor) & (expected[0] - expected[1] > floor),
    )


def _builder(panels, evidence, kept, hazards):
    offsets = np.array([0, *np.cumsum([p.sites for p in panels])], dtype=np.int64)

    def build(prepared, latent):
        partial = kept & np.concatenate([np.any(p.inference < 0, axis=0) for p in prepared])
        windows = stage._windows(evidence, kept, partial, hazards)
        # Fixed-K map normalisers cancel from every gain.
        return stage._ExchangeScorer(prepared, latent, offsets, len(evidence), windows, lambda k, t: 0.0)

    return build


def _resume(component, prepared, panels, record, latent):
    product = AssemblyProduct((component,), (), (), tuple(panels), record)
    payload = records.encode_product(product)
    recovered = final.completed(
        SimpleNamespace(role=final.Role.FINAL, records=SimpleNamespace(load=lambda key: payload)),
        SimpleNamespace(prepared=prepared),
    )
    assert_array_equal(recovered.components[0].rows, component.rows)
    for panel, replay in zip(panels, recovered.prepared, strict=True):
        for name in ("inference", "released", "alt_probability", "support"):
            assert_array_equal(getattr(panel, name), getattr(replay, name))
    for owner, replay in zip(latent, latent_identities(prepared, recovered.exchange), strict=True):
        if owner is None:
            assert replay is None
        else:
            assert_array_equal(owner, replay)
    painted, = materialise(recovered.components, recovered.prepared)
    assert_array_equal(painted.released, np.concatenate([
        panel.released[component.rows[:, b]] for b, panel in enumerate(panels)
    ], axis=1))


def test_splice_preserves_shared_unknown_completion_and_non_objective_call():
    cut, block, site = 93, 2, 13
    simulated = _component(cut)
    prepared = list(simulated.panels)
    panel = prepared[block]
    inference, released, probability, support = (
        getattr(panel, name).copy() for name in ("inference", "released", "alt_probability", "support")
    )
    block_kept = panel.kept.copy()
    block_kept[site + 2] = False
    inference[1, site + 1:site + 3] = -1
    released[1, site + 1:site + 3] = [0, 1]
    probability[1, site + 1:site + 3] = [0.25, 0.75]
    support[1, site + 1:site + 3] = [3.0, 7.0]
    prepared[block] = replace(
        panel, inference=inference, released=released, alt_probability=probability, support=support, kept=block_kept,
    )
    first = (block, 1, 21, 40, -1, inference[2, 21:], inference[2, 21:])
    first_record = encode_exchange([first])
    panels, latent = apply_exchange(prepared, first_record), latent_identities(prepared, first_record)
    source = simulated.component.rows.copy()
    source[2, block] = 4  # Shares row 1's uncalled owner before the diplotype edit.
    pure = coded_alleles(panels, source, latent).copy()
    pure[[0, 1], cut:] = pure[[1, 0], cut:]
    evidence = simulated.evidence.copy()
    dosage = np.maximum(pure[[0, 2]], 0).sum(axis=0)[None, :]
    dosage[0, cut + 1] = 1
    evidence[0] = B.centred_evidence(dosage, None)[0]
    kept, _ = B.objective_sites(prepared)
    hazards = B.reference_hazards(simulated.positions, simulated.genetic_map)
    build = _builder(panels, evidence, kept, hazards)
    team = B.team(1)
    with team.scope():
        rows, built, owners, entries, report = site_exchange_pass(
            source, panels, latent, evidence, kept, hazards, kept, build, team,
        )
    accepted, = report["accepted"]
    assert (accepted["site"], accepted["rows"]) == (cut, [0, 1])
    actual = coded_alleles(built, rows, owners)
    assert_array_equal(actual[:, cut + 1], [-3, 1, -3, 0])
    assert_array_equal(actual, pure)
    assert_array_equal(built[block].released[5, site + 1:site + 3], [0, 1])
    assert_array_equal(built[block].inference[5, site + 1:site + 3], [-1, -1])
    for index, (source_id, donor_id) in enumerate(((0, 1), (1, 0)), 5):
        for name in ("inference", "released", "alt_probability", "support"):
            field = getattr(panels[block], name)
            expected = np.r_[field[source_id, :site], field[donor_id, site:]]
            assert_array_equal(getattr(built[block], name)[index], expected)
    # Splitting the forward and backward sums changes rounding well below one micro-nat per sample.
    for name in ("gain", "gain_without_top"):
        assert_allclose(accepted["priced_" + name] / len(evidence), accepted[name] / len(evidence),
                        rtol=1e-9, atol=1e-6)
    record = encode_exchange([first, *entries])
    assert_array_equal(record["source"], [1, 0, 1])
    assert_array_equal(record["donor"], [-1, 1, 0])
    assert record["donor"].dtype == np.int64
    assert_array_equal(record["alleles"], first[-1])
    _resume(replace(simulated.component, rows=rows), prepared, built, record, owners)


def test_second_commitment_replays_appended_sources_and_donors():
    simulated = _component(93, 107)
    kept, _ = B.objective_sites(simulated.panels)
    hazards = B.reference_hazards(simulated.positions, simulated.genetic_map)
    build = _builder(simulated.panels, simulated.evidence, kept, hazards)
    team = B.team(1)
    with team.scope():
        rows, panels, owners, entries, report = site_exchange_pass(
            simulated.component.rows, simulated.panels, (None,) * 6, simulated.evidence, kept, hazards, kept,
            build, team,
        )
    assert sorted([move["site"] for move in report["accepted"]]) == [93, 107]
    record = encode_exchange(entries)
    assert_array_equal(record["block"], [2, 2, 2, 2])
    assert_array_equal(record["source"], [0, 1, 4, 5])
    assert_array_equal(record["donor"], [1, 0, 5, 4])
    assert not len(record["alleles"])
    component = replace(simulated.component, rows=rows)
    assert_array_equal(_called(component, panels), simulated.founders_true)
    _resume(component, simulated.panels, panels, record, owners)


def test_cut_inside_the_first_block_of_a_release_family_is_not_offered():
    simulated = _component(93)
    family = ReleaseFamily.from_mapping(dict(start=2, stop=4, panels=(simulated.component.rows[:, 2:4],)))
    flag = ReleaseFamily.from_mapping(dict(start=0, stop=6, panels=()))
    families = (family, flag)
    eligible = _site_eligible(families, simulated.component, np.arange(0, 241, 40))
    assert_array_equal(np.flatnonzero(~eligible), np.arange(81, 160))
    component, record, remaining, report = _exchange(simulated, families)
    assert component is simulated.component
    assert remaining[0] is family and remaining[1] is flag
    assert len(record["block"]) == 0
    round_, = report["passes"][0]["site_exchange"]["rounds"]
    assert (round_["offered"], round_["scored"]) == (0, 0)
    assert round_["skipped_family"] > 0


def test_equal_f_family_spanning_component_allows_exchange():
    simulated = _component(93)
    family = ReleaseFamily.from_mapping(dict(
        start=0, stop=6, panels=(simulated.component.rows,), reason=_EQUAL_F,
    ))
    eligible = _site_eligible((family,), simulated.component, np.arange(0, 241, 40))
    assert eligible.all()
    component, record, remaining, report = _exchange(simulated, (family,))
    assert report["commitments"] == 1
    accepted, = report["passes"][0]["site_exchange"]["accepted"]
    assert (accepted["site"], accepted["rows"]) == (93, [0, 1])
    assert all(other is not family for other in remaining)
    assert_array_equal(_called(component, apply_exchange(simulated.panels, record)), simulated.founders_true)


def test_interior_cut_needs_two_free_rows():
    simulated = _component(93)
    kept, _ = B.objective_sites(simulated.panels)
    hazards = B.reference_hazards(simulated.positions, simulated.genetic_map)
    team = B.team(1)
    with team.scope():
        rows, _, _, entries, report = site_exchange_pass(
            simulated.component.rows, simulated.panels, (None,) * 6, simulated.evidence, kept, hazards, kept,
            None, team, row_capacity=5,
        )
    assert_array_equal(rows, simulated.component.rows)
    assert entries == []
    round_, = report["rounds"]
    assert (round_["offered"], round_["scored"]) == (0, 0)
    assert round_["skipped_capacity"] > 0


def test_two_founders_can_exchange_in_one_block():
    sites, cut = 19, 13
    truth = np.random.default_rng(428).integers(0, 2, size=(2, sites), dtype=np.int8)
    truth[0, cut - 1 : cut + 1] = 0
    truth[1, cut - 1 : cut + 1] = 1
    labels = np.repeat([[[0], [0]], [[1], [1]], [[0], [1]]], 8, axis=0)
    simulated = B.make_component(428, founders=2, blocks=1, sites=sites, samples=24, truth=truth, labels=labels)
    dosage = simulated.founders_true[simulated.diplotypes[:, 0], np.arange(sites)].copy()
    dosage += simulated.founders_true[simulated.diplotypes[:, 1], np.arange(sites)]
    # Straight homozygotes support the exchange despite heterozygotes that cross over at the junction.
    dosage[16:, cut:] = 2 * truth[0, cut:]
    evidence = B.centred_evidence(dosage, np.random.default_rng(428))
    panel = simulated.panels[0]
    called = panel.inference.copy()
    called[[0, 1], cut:] = called[[1, 0], cut:]
    panel = replace(panel, inference=called, released=called.copy(), alt_probability=called.astype(np.float64))
    simulated = replace(simulated, panels=(panel,), evidence=evidence)

    assert has_candidates(simulated.component, simulated.panels)
    # Fewer than two objective sites leave no interior cut, even when the physical block is wider.
    short = replace(panel, kept=np.arange(sites) < 1)
    assert not has_candidates(simulated.component, (short,))
    empty = site_exchange_pass(
        simulated.component.rows, (short,), (None,), evidence, short.kept, np.zeros(sites), short.kept, None, None,
    )
    assert empty[-1]["rounds"] == []
    component, record, _, report = _exchange(simulated)
    assert report["commitments"] == 1
    accepted, = report["passes"][0]["site_exchange"]["accepted"]
    assert (accepted["block_site"], accepted["rows"]) == (cut, [0, 1])
    assert_array_equal(_called(component, apply_exchange(simulated.panels, record)), truth)


def _release(component, panels, families):
    painted, = materialise((component,), panels)
    axes = ReleaseAxes(painted.start, painted.stop, painted.rows, painted.atomic_offsets)
    return release_founders(
        (axes,), ((painted.positions, painted.released),), families,
        nominal_components=(component,), prepared_alleles=tuple(panel.released for panel in panels),
    )


def _spans(released):
    return [(segment.block_start, segment.block_stop) for segment in released.segments]


def _assert_same_release(expected, actual):
    assert _spans(actual) == _spans(expected)
    for before, after in zip(expected.segments, actual.segments, strict=True):
        assert_array_equal(after.calls, before.calls)
        assert after.withheld_ambiguous_alleles == before.withheld_ambiguous_alleles
        assert after.r5_withheld_rows == before.r5_withheld_rows


def _equal_f_family(rows):
    alt = rows.copy()
    alt[[0, 1], 5:] = alt[[1, 0], 5:]
    return ReleaseFamily.from_mapping(dict(start=0, stop=6, panels=(rows, alt), reason=_EQUAL_F))


def test_work_limit_reverts_site_commitment_and_preserves_release_spans(monkeypatch):
    simulated = _component(93)
    simulated.evidence[:, 160:] = 1
    family = _equal_f_family(simulated.component.rows)
    expected = _release(simulated.component, simulated.panels, (family,))
    assert _spans(expected) == [(0, 5), (5, 6)]

    def stop(*args, **kwargs):
        raise WindowWorkLimit("injected at the post-exchange fit")

    diagnostics = []
    monkeypatch.setattr(stage.SweepEngine, "converge", stop)
    monkeypatch.setattr(stage, "record_diagnostic", diagnostics.append)
    component, record, families, report = _exchange(simulated, (family,))
    assert report["commitments"] == 0
    passed, = report["passes"]
    assert passed["reverted"] == "window work limit"
    assert passed["polish"]["window_work_limit"]
    assert [move["site"] for move in passed["site_exchange"]["accepted"]] == [93]
    assert component is simulated.component and families[0] is family
    assert not len(record["block"])
    line, = diagnostics
    assert "component 0" in line and "site rows [0, 1] at 93" in line and "nats" in line
    _assert_same_release(expected, _release(component, apply_exchange(simulated.panels, record), families))


def _with_fifth_row(simulated):
    panels = list(simulated.panels)
    panel = panels[3]
    calls = panel.inference.copy()
    good = calls[0].copy()
    calls[0, :8] ^= 1
    calls = np.vstack((calls, good))
    panels[3] = replace(
        panel, inference=calls, released=calls.copy(), alt_probability=calls.astype(float),
        support=np.ones(calls.shape),
    )
    return replace(simulated, panels=tuple(panels))


@pytest.mark.parametrize("cut", [80, 93])
def test_only_converged_fit_publishes_site_commitment(monkeypatch, cut):
    simulated = _with_fifth_row(_component(cut))
    # The final block is uninformative, so the incoming alternative is an equal-F tie.
    simulated.evidence[:, 200:] = 1
    initial = _equal_f_family(simulated.component.rows)
    diagnostics = []
    monkeypatch.setattr(stage, "record_diagnostic", diagnostics.append)

    for limit in (1, 10):
        components, record, families = exchange_components(
            (simulated.component,), simulated.panels, simulated.evidence,
            (None,), B.settings(simulated, sweep_limit=limit), (initial,),
            B.team(min(2, numba.config.NUMBA_NUM_THREADS)),
        )
        component, = components
        report, = record["report"]["components"]
        first = report["passes"][0]
        assert [move["site"] for move in first["site_exchange"]["accepted"]] == [cut]
        polish = first["polish"]
        assert polish["changed"]
        assert polish["F_after"] > polish["F_before"] + ACCEPTANCE_GAIN_FLOOR
        assert polish["converged"] is (limit > 1)

        if limit == 1:
            assert first["reverted"] == "fit did not converge"
            assert len(report["passes"]) == 1
            assert report["commitments"] == record["report"]["commitments"] == 0
            assert component is simulated.component
            family, = families
            assert family is initial
            assert not stage.exchange_rows(record)
            line, = diagnostics
            assert f"reverted (fit did not converge): site rows [0, 1] at {cut}" in line
            assert "nats" in line and "without strongest" in line
        else:
            assert "reverted" not in first
            assert report["commitments"] == record["report"]["commitments"] == 1
            assert 4 in component.rows[:, 3]
            assert_array_equal(record["block"], [2, 2] if cut == 93 else [])
            assert all(family is not initial for family in families)


@pytest.mark.parametrize("overflow", [False, True])
def test_fit_over_family_reverts_boundary_commitment_and_release_changes(monkeypatch, overflow):
    simulated = _with_fifth_row(_component(80))
    nominal = simulated.component.rows[:, 2:4]
    if overflow:
        alt = nominal.copy()
        alt[[0, 1], 1:] = alt[[1, 0], 1:]
        family = ReleaseFamily.from_mapping(dict(
            start=2, stop=4, panels=(nominal, alt), reason="unresolved_joint_budget", unresolved_search=True,
        ))
    else:
        family = ReleaseFamily.from_mapping(dict(
            start=2, stop=4, panels=(nominal, np.vstack((nominal, [2, 2]))),
            reason="ambiguous_k", unresolved_search=False,
        ))
    expected = _release(simulated.component, simulated.panels, (family,))
    if overflow:
        assert _spans(expected) == [(0, 3), (3, 6)]
    else:
        assert sum(segment.withheld_ambiguous_alleles for segment in expected.segments) == 80
        assert [len(segment.r5_withheld_rows) for segment in expected.segments if segment.r5_withheld_rows] == [1, 1]

    chosen_panels = []
    terminal_family = stage._terminal_family

    def capture(*args, **kwargs):
        chosen, scores, live = terminal_family(*args, **kwargs)
        chosen_panels.append(chosen.rows)
        return chosen, scores, live

    diagnostics = []
    monkeypatch.setattr(stage, "_terminal_family", capture)
    monkeypatch.setattr(stage, "record_diagnostic", diagnostics.append)
    component, record, families, report = _exchange(simulated, (family,))
    assert report["commitments"] == 0
    passed, = report["passes"]
    assert [move["site"] for move in passed["site_exchange"]["accepted"]] == [80]
    assert stage.orders.panel_key(np.asarray(passed["rows_committed"])[:, 2:4]) == stage.orders.panel_key(nominal)
    chosen, = chosen_panels
    assert 4 in chosen[:, 3]  # The real fit selected the fifth prepared row.
    assert passed["polish"]["changed"]
    assert passed["reverted"] == "release family rows changed"
    assert component is simulated.component and families[0] is family
    assert not len(record["block"])
    line, = diagnostics
    assert "component 0" in line and "site rows [0, 1] at 80" in line and "nats" in line
    _assert_same_release(expected, _release(component, apply_exchange(simulated.panels, record), families))


def test_second_iteration_work_limit_keeps_first_fit_rows_and_equal_f_family(monkeypatch):
    simulated = _component(93, 147)
    simulated.evidence[:, 200:] = 1
    initial = _equal_f_family(simulated.component.rows)
    converge = stage.SweepEngine.converge
    terminal_family = stage._terminal_family
    first_fit = []

    def stop_second(engine, rows, label, *args, **kwargs):
        if label == "exchange.polish2":
            raise WindowWorkLimit("injected at the second post-exchange fit")
        return converge(engine, rows, label, *args, **kwargs)

    def publish_family(*args, **kwargs):
        chosen, scores, _ = terminal_family(*args, **kwargs)
        first_fit.append(chosen.rows.copy())
        # Supply an equal-F tie on the uninformative suffix independently of which ties the fitter found.
        return chosen, scores, [dict(_equal_f_family(chosen.rows))]

    def first_cut_then_second(rows, panels, latent, evidence, kept, hazards, eligible, build, team, **kwargs):
        if panels[2].rows == 4:
            first = np.zeros_like(eligible)
            first[90:94] = eligible[90:94]
            # The fixture gives the first pass room for only one interior commitment.
            return site_exchange_pass(
                rows, panels, latent, evidence, kept, hazards, first, build, team, row_capacity=6, **kwargs,
            )
        return site_exchange_pass(rows, panels, latent, evidence, kept, hazards, eligible, build, team, **kwargs)

    monkeypatch.setattr(stage.SweepEngine, "converge", stop_second)
    monkeypatch.setattr(stage, "_terminal_family", publish_family)
    monkeypatch.setattr(stage, "site_exchange_pass", first_cut_then_second)
    component, record, families, report = _exchange(simulated, (initial,))
    first, second = report["passes"]
    assert not first["polish"]["changed"]
    assert [move["site"] for move in first["site_exchange"]["accepted"]] == [93]
    assert [move["site"] for move in second["site_exchange"]["accepted"]] == [147]
    assert second["reverted"] == "window work limit"
    assert report["commitments"] == report["families"]["equal_F"] == 1
    assert_array_equal(record["start"], [13, 13])
    assert_array_equal(record["donor"], [1, 0])
    chosen, = first_fit
    assert stage.orders.panel_key(component.rows) == stage.orders.panel_key(chosen)
    family, = families
    assert family is not initial and family.reason == _EQUAL_F
    assert_array_equal(family.panels[0], chosen)
    panels = apply_exchange(simulated.panels, record)
    result = _release(component, panels, families)
    assert _spans(result) == [(0, 5), (5, 6)]


def _map_floor_case(samples, *, threshold):
    sites, cut = 100, 50
    truth = np.repeat([[0], [1]], sites, axis=1).astype(np.int8)
    start = truth.copy()
    start[[0, 1], cut:] = start[[1, 0], cut:]
    sim = B.make_component(62, founders=2, sites=sites, blocks=1, samples=samples, truth=start)
    dosage = np.zeros((samples, sites), dtype=np.int8)
    if threshold:
        dosage[1, cut:] = 2
    evidence = B.centred_evidence(dosage, None)
    kept = np.ones(sites, dtype=bool)
    hazards = np.full(sites, -np.log1p(-1e-15))
    hazards[0] = 0
    if threshold:
        evidence[2:, :31] = 1
        rho = -np.expm1(-hazards[cut])
        cost = -np.log((rho / 2) / (1 - rho / 2))
        emission_floor = -2.0 + np.log(3.0)
        regular = np.log(float(evidence[2, 32, 0])) - emission_floor
        # Place the deletion gain between the comparisons made with the two switch-cost precisions.
        evidence[2:, 31, 0] = np.exp(
            emission_floor + (cost + float(np.float32(cost)) + ACCEPTANCE_GAIN_FLOOR) / 2 - 18 * regular
        )
    team = B.team(min(4, numba.config.NUMBA_NUM_THREADS))
    build = _builder(sim.panels, evidence, kept, hazards)
    trial_rows, trial_panels, latent, _ = _site_trial(sim.component.rows, sim.panels, (None,), 0, 1, 0, cut)
    coarse = site_exchange_coarse_grid(kept, hazards)
    with team.scope():
        total, strongest = site_exchange_prices(start, evidence, kept, hazards, cuts=coarse)
        exact = build(trial_panels, latent).per_sample(trial_rows, team)
        delta = exact - build(sim.panels, (None,)).per_sample(sim.component.rows, team)
        if threshold:
            offered, _, _ = exchange._priced_site_candidates(start, evidence, kept, hazards, kept, kept)
            assert (0, 1, cut) in [candidate[:3] for candidate in offered]
    row = int(np.flatnonzero(coarse == cut)[0])
    expected = np.array([delta.sum(), delta.sum() - delta.max()])
    priced = np.array([total[row, 0], total[row, 0] - strongest[row, 0]])
    # One micro-nat per sample leaves room for the different order of the same score terms.
    assert_allclose(priced / samples, expected / samples, rtol=1e-9, atol=1e-6)
    if threshold:
        assert expected[1] > ACCEPTANCE_GAIN_FLOOR and priced[1] > ACCEPTANCE_GAIN_FLOOR


def test_prices_use_window_switch_cost_for_a_large_cohort():
    _map_floor_case(2503, threshold=False)


def test_four_sample_cut_above_exact_deletion_floor_is_offered():
    _map_floor_case(4, threshold=True)


def test_eligibility_splits_groups_and_filters_before_shortlist(monkeypatch):
    sites = 100
    haps = np.zeros((2, sites), dtype=np.int16)
    evidence = np.zeros((1, sites, 3), dtype=np.float32)
    kept = np.ones(sites, dtype=bool)
    # 0.0025 cM per edge (hazard = 5e-5 at rate 2.0) -> coarse grid at [10, 20, 30, 40, 50, 60, 70, 80, 90].
    hazards = np.full(sites, 5e-5)
    hazards[0] = 0.0
    assert_array_equal(site_exchange_coarse_grid(kept, hazards), np.arange(10, 100, 10))
    family, capacity = kept.copy(), kept.copy()
    family[[20, 35]] = False  # 35 splits two otherwise adjacent passing coarse cuts (30 and 40).
    capacity[80] = False
    coarse = np.array([8, 100, 7, 6, 0, 1, 0, 99, 5], dtype=np.float64)[:, None]
    exact = np.zeros(sites)
    exact[[9, 30, 34, 35, 41, 60, 80, 88]] = [8, 7, 7, 100, 6, 1, 99, 5]

    def prices(*args, **kwargs):
        return coarse, np.zeros_like(coarse)

    def requests(dosages, founders, evidence, kept, hazards, cuts, offsets, trials):
        assert np.all(family[cuts] & capacity[cuts])
        assert len(cuts) <= 3  # Force windows to straddle request chunks.
        return exact[cuts], np.zeros(len(cuts))

    monkeypatch.setattr(exchange, "site_exchange_prices", prices)
    monkeypatch.setattr(exchange, "_price_requests", requests)
    monkeypatch.setattr(exchange, "_SITE_PRICE_CHUNK_BYTES", 3 * 128)
    offered, skipped_family, skipped_capacity = exchange._priced_site_candidates(
        haps, evidence, kept, hazards, family, capacity
    )
    # B-043: exact[30] == exact[34] == 7 ties on sites=100; mirror-symmetric tie-breaking selects center-closest 34.
    assert [candidate[2] for candidate in offered] == [9, 34, 41, 88]
    assert (skipped_family, skipped_capacity) == (1, 1)


def test_backward_message_limit_counts_all_active_workers(monkeypatch):
    monkeypatch.setattr(exchange, "get_num_threads", lambda: 76)
    founders, sites = 30, 330_000
    cuts = exchange._pricing_chunk_cuts(founders, 100)
    message_bytes = 8 * (founders * (founders + 1) // 2) * 76
    assert cuts < sites
    assert cuts * message_bytes <= exchange._SITE_PRICE_CHUNK_BYTES < (cuts + 1) * message_bytes


def test_refinement_prices_are_independent_of_request_chunks(monkeypatch):
    simulated = _component(93)
    kept, _ = B.objective_sites(simulated.panels)
    hazards = B.reference_hazards(simulated.positions, simulated.genetic_map)
    haps = coded_alleles(simulated.panels, simulated.component.rows, (None,) * 6)
    inputs = haps, simulated.evidence, kept, hazards, kept, kept
    with B.team(1).scope():
        expected, *expected_skips = exchange._priced_site_candidates(*inputs)
    monkeypatch.setattr(exchange, "_SITE_PRICE_CHUNK_BYTES", 128 * 6 * 3)
    with B.team(min(4, numba.config.NUMBA_NUM_THREADS)).scope():
        actual, *actual_skips = exchange._priced_site_candidates(*inputs)
    assert expected and actual_skips == expected_skips
    assert_array_equal([item[:3] for item in actual], [item[:3] for item in expected])
    # Both schedules add samples in the same order, with tolerance for rounding far below the decision.
    assert_allclose([item[3:] for item in actual], [item[3:] for item in expected], rtol=1e-9, atol=1e-10)


def test_polish_limit_retries_a_shorter_converged_prefix(monkeypatch):
    simulated = _component(93, 147)
    converge = stage.SweepEngine.converge
    attempts = []

    def limited(self, rows, *args, **kwargs):
        attempts.append(rows.copy())
        if len(attempts) == 1:
            raise WindowWorkLimit("injected for the initial multi-move fit")
        return converge(self, rows, *args, **kwargs)

    monkeypatch.setattr(stage.SweepEngine, "converge", limited)
    component, record, families, report = _exchange(simulated)
    first, retry = report["passes"][:2]
    assert len(first["site_exchange"]["accepted"]) == 2
    assert first["reverted"] == "window work limit"
    assert retry["retry_max_moves"] == 1 and retry["polish"]["converged"]
    assert len(retry["site_exchange"]["accepted"]) == 1
    assert report["commitments"] == 2
    assert_array_equal(_called(component, apply_exchange(simulated.panels, record)), simulated.founders_true)
