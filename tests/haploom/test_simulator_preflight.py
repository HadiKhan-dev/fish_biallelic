"""A malformed design must leave the same destination available for a fresh draw."""

from copy import deepcopy
from fractions import Fraction

import numpy as np
import pytest

from haploom.experiment import Experiment
from haploom.simulator import VerifiedSimulation, simulate_to_directory, simulation_status


def _design():
    # Every generation-zero copy is selected. All four listed sites have
    # separating branches even on the flat map, including the final bp of y.
    return dict(seed=47, depth=2, cohorts=[3], generating_rate_cm_per_mb=0,
                genome=dict(contigs=["x", "y"], length_bp={"x": 40, "y": 20}),
                source=dict(kind="coalescent", populations={"p": {"size": 30}}),
                stocks=dict(base=dict(population="p", founders=2, size=2, generations=0)),
                founders={"base": 2}, sites=dict(positions=[1, 5, 11, 20]))


def _reject_then_publish(root, valid, invalid):
    target = root / "draw"
    inputs = dict(kind="simulation", contigs=["x", "y"])
    delivered = []
    for malformed, message in invalid:
        with pytest.raises(ValueError, match=message):
            simulate_to_directory(dict(input=inputs, simulation=malformed), target, cpus=1, progress=delivered.append)
        assert not delivered
        assert not target.exists() and not (root / ".draw.simulating").exists()
    # No resume flag or cleanup. The corrected input must publish both axes.
    simulate_to_directory(dict(input=inputs, simulation=valid), target, cpus=1, progress=delivered.append)
    assert delivered == ["x", "y"]
    assert simulation_status(target)["state"] == "complete"
    with VerifiedSimulation(target) as package:
        for name in delivered:
            np.testing.assert_array_equal(package.truth(name)["positions_bp"], [1, 5, 11, 20])


def test_stock_parent_workspace_is_admitted_before_drawing(tmp_path, monkeypatch):
    from haploom import simulator
    from haploom.resources import NodeBudget

    design = _design()
    design["stocks"]["base"].update(size=5000, generations=200)
    settings = dict(input=dict(kind="simulation", contigs=["x", "y"]), simulation=design)
    node = NodeBudget(1, 6 << 20, resident_bytes=0)
    monkeypatch.setattr(simulator, "Experiment", lambda *a, **kw: pytest.fail("unadmitted parent array"))
    with pytest.raises(MemoryError):
        simulate_to_directory(settings, tmp_path/"draw", budget=node, cpus=1)
    assert node.snapshot().reserved_bytes == 0 and not simulator._work(tmp_path/"draw").exists()


def test_numeric_stock_truth_and_listed_sites_survive_reuse(tmp_path):
    from haploom.sites import listed_count, listed_positions

    path = tmp_path/"sites.txt"
    # One token straddles the bounded text reader's buffer boundary.
    path.write_text("1 5 " + " "*16379 + "11  20")
    assert listed_count(path) == 4
    np.testing.assert_array_equal(listed_positions(path), [1, 5, 11, 20])
    design = _design()
    design["stocks"]["base"].update(size=32, generations=3)
    design["sites"]["positions"] = str(path)
    settings = dict(input=dict(kind="simulation", contigs=["x", "y"]), simulation=design)
    expected = Experiment(design).stocks.stocks[0].parents
    directory = simulate_to_directory(settings, tmp_path/"generated", cpus=1)
    reused = simulate_to_directory(settings, tmp_path/"reused", cpus=1, reuse=directory)
    for package in (directory, reused):
        with VerifiedSimulation(package) as source:
            assert source.manifest["stocks"][0]["parents"] == "stock_0"
            assert source.stock_parents("base").dtype == np.int32
            np.testing.assert_array_equal(source.stock_parents("base"), expected)
            with pytest.raises(ValueError, match="unknown stock"):
                source.stock_parents("absent")


def test_bad_bcf_contig_name_keeps_the_same_destination_reusable(tmp_path):
    invalid = _design()
    invalid["genome"] = dict(contigs=["x", "LG 1"], length_bp={"x": 40, "LG 1": 20})
    target = tmp_path / "sim"
    with pytest.raises(ValueError, match="contig name"):
        simulate_to_directory(dict(input=dict(kind="simulation", contigs=["x", "LG 1"]), simulation=invalid),
                              target, cpus=1)
    assert not (tmp_path / ".sim.simulating").exists()
    simulate_to_directory(dict(input=dict(kind="simulation", contigs=["x", "y"]), simulation=_design()),
                          target, cpus=1)
    assert simulation_status(target)["state"] == "complete"


def test_second_contig_layout_is_checked_before_first_contig_is_saved(tmp_path):
    valid = _design()
    # The two y intervals touch at 9. A half-open end of 21 is legal on y,
    # and the four source copies have indices 0 through 3.
    valid["structure"] = dict(enabled=True, variants=[
        dict(contig="x", kind="inversion", start=4, end=22, carriers=[0]),
        dict(contig="y", kind="inversion", start=4, end=9, carriers=[0]),
        dict(contig="y", kind="inversion", start=9, end=21, carriers=[3]),
    ])
    invalid = []
    for changes, message in ((dict(end=22), "outside contig"), (dict(start=8), "overlap"),
                             (dict(carriers=[4]), "carriers"), (dict(carriers=[3, 3]), "carriers")):
        bad = deepcopy(valid)
        bad["structure"]["variants"][-1].update(changes)
        invalid.append((bad, message))
    _reject_then_publish(tmp_path, valid, invalid)


def test_marker_bounds_order_and_incompatible_profiles_are_rejected(tmp_path):
    valid = _design()
    designs = [
        (dict(positions=[1, 21]), "within the chromosome"),  # In bounds on x alone.
        (dict(positions=[1, 12, 7]), "increasing"),
        (dict(positions=[1, 7, 7]), "increasing"),
        (dict(positions=[1, 7], profile="cascade"), "profile"),
        (dict(count=4, profile="unknown"), "profile"),
        (dict(count=4, profile="cascade", sigmas=[1, 1, 1, 1]), "sigmas"),
    ]
    _reject_then_publish(tmp_path, valid, [(valid | dict(sites=sites), message) for sites, message in designs])


def test_invalid_population_graph_and_source_labels_are_rejected(tmp_path):
    valid = _design()
    invalid = []
    for populations, message in (
        ({"p": {"size": 0}}, "population size"),
        ({"p": {"size": 30}, "q": {"size": 30}}, "one root"),
        ({"p": {"size": 30, "parent": "missing", "split_generations": 1}}, "population parent"),
        ({"q": {"size": 30}}, "population"),  # Stock names p as its source.
    ):
        source = dict(kind="coalescent", populations=populations)
        invalid.append((valid | dict(source=source), message))
    invalid.append((valid | dict(source=valid["source"] | dict(reference_population="missing")), "population"))
    _reject_then_publish(tmp_path, valid, invalid)


@pytest.mark.parametrize("reference", [True, False])
def test_spurious_sites_have_space_outside_the_complete_list(tmp_path, reference):
    valid = _design()
    invalid = deepcopy(valid)
    invalid["genome"]["length_bp"]["y"] = 4
    invalid["sites"] = dict(positions=[1, 2, 3, 4], spurious_fraction=.5,
                            variant_against="reference" if reference else "cohort")
    _reject_then_publish(tmp_path, valid, [(invalid, "unlisted positions")])


def test_exact_half_up_spurious_count_for_a_python_fraction():
    settings = _design() | dict(sites=dict(positions=[1], spurious_fraction=Fraction(1, 3)))
    obs, truth = Experiment(settings).draw("x")
    assert obs.ad.shape[1] == 2 and truth.panel.spurious.sum() == 1


def test_density_and_cascade_budget_with_exact_fractions():
    sites = dict(per_mb=20_000, profile="cascade", spurious_fraction=Fraction(1, 3),
                 masked_fraction=Fraction(1, 10))
    settings = _design() | dict(genome=dict(contigs=["x"], length_bp=40_000), sites=sites)
    obs, truth = Experiment(settings).draw("x")
    extra = int(truth.panel.spurious.sum())
    # One spurious marker per two biological sites, rounding halves up.
    real = len(obs.positions_bp) - extra
    assert real > 0 and extra == (real + 1) // 2


def test_capacity_depends_on_selected_stock_lineages(tmp_path):
    first = _design()
    first["stocks"]["base"]["generations"] = 1
    first["sites"] = dict(positions=[1, 2, 3, 4], spurious_fraction=.5)
    first["genome"]["length_bp"]["y"] = 4
    two = deepcopy(first)
    two["stocks"]["base"]["generations"] = 150
    two["stocks"]["other"] = dict(two["stocks"]["base"])
    two["founders"] = dict(base=1, other=1)
    # Both designs guarantee at least two different source leaves.
    _reject_then_publish(tmp_path, _design(), [(s, "unlisted positions") for s in (first, two)])

    # A single old stock can have fixed, freeing it of any obligation
    # to supply spurious sites. An unused fresh stock cannot change that.
    fixed = deepcopy(two)
    fixed["founders"] = dict(base=2)
    fixed["stocks"]["other"]["generations"] = 0
    plan = Experiment(fixed)
    obs, truth = plan.draw("y")
    assert len({int(path[1][0]) for path in truth.panel.founders}) == 1
    assert obs.ad.shape == (3, 0, 2)
