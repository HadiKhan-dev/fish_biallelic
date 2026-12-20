"""Checks for the trajectory and the tie-width guard in local selection."""

from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.core.ties import TieCounter
from haplotype_reconstruction.science.selection import rounds
from haplotype_reconstruction.science.selection.parameters import SelectionParameters


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("gap", [0.7, 0.9])
def test_starts_and_outcomes_share_the_width_guard(monkeypatch, reverse, gap):
    cfg = SelectionParameters()
    q = cfg.search.decision_tolerance
    values = -np.arange(6) * gap * q
    outcomes = []
    starts = []
    for index, score in enumerate(values):
        k = 3 if index == 5 else 4
        panel = np.eye(k, 10, k=index, dtype=np.int64)
        fit = SimpleNamespace(panel=panel, frequencies=np.full(k, 1 / k), score=score)
        starts.append(panel)
        outcomes.append(SimpleNamespace(fit=fit, selection_objective=score))
    by_key = {x.fit.panel.tobytes(): x.fit for x in outcomes}
    monkeypatch.setattr(rounds, "fitted_start", lambda p, *args, **kwargs: by_key[p.tobytes()])
    monkeypatch.setattr(rounds, "selection_objective", lambda fit, context: fit.score)
    ties = TieCounter()
    chosen = rounds._searched_starts(starts, None, cfg, None, None, ties, reverse, None)
    # Leader-anchored bands (D01-02 / D04-30): only starts within q of leader 0.0 (indices 0, 1) join class 0;
    # neither gap chains down to index 5 (no 4q -> 0 snap, wide == 0).
    assert len(chosen) == 2
    assert {p.tobytes() for p in chosen} == {starts[0].tobytes(), starts[1].tobytes()}
    winner, alternatives = rounds._best_outcome(outcomes, q, ties, reverse=reverse)
    assert {o.fit.panel.tobytes() for o in (winner, *alternatives)} == {starts[0].tobytes(), starts[1].tobytes()}
    assert all(e.wide == 0 for e in ties.record().entries)


def test_frequencies_can_open_a_flip_during_an_em_tail():
    from haplotype_reconstruction.science.selection.fit import fit_fixed
    from haplotype_reconstruction.science.shared.copying_model import PreparedBlock

    # With counts-only tails this weak-GL fit ran out of updates at -851.4543 nats.
    # Checking each iterate permits one extra allele change and reaches a fixed point.
    rng = np.random.default_rng(34)
    gl = rng.dirichlet([2., 2., 2.], size=(32, 23))
    panel = rng.integers(0, 2, size=(7, 23), dtype=np.int64)
    data = PreparedBlock(gl, np.ones((32, 23), bool), np.full(22, 1e-4), 2.0, 0.01)
    fit = fit_fixed(panel, None, data, SelectionParameters().search, with_posteriors=False)
    assert fit.converged and fit.termination == "conditional_fixed_point"
    assert fit.objective > -851.2


def test_component_projection_handles_omitted_uninformative_blocks():
    from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
    from haplotype_reconstruction.science.selection.context_refit import refit_tasks

    positions = np.arange(10, 151, 10, dtype=np.int64)
    panels = [
        SimpleNamespace(positions=positions[i:i + 3], block=i // 3, sites=3) for i in (0, 6, 12)
    ]
    components = [
        SimpleNamespace(
            positions=np.concatenate([panels[j].positions for j in group]),
            inference=np.zeros((1, 3 * len(group)), np.int8), released=np.zeros((1, 3 * len(group)), np.int8)
        ) for group in ((0, 1), (2,))
    ]
    tasks, skipped = refit_tasks(
        panels, components, np.ones((2, 15), bool), positions,
        ChromosomeGeneticMap("c1", default_rate_cm_per_mb=1), SelectionParameters(), unknown_mass=0.01
    )
    assert skipped == 0
    np.testing.assert_array_equal(tasks[0].columns, [0, 1, 2, 6, 7, 8])
    np.testing.assert_array_equal(tasks[1].columns, [12, 13, 14])
