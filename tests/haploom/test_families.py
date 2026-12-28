"""A shared pedigree and restricted visibility for synthetic crosses."""

import numpy as np
import pytest

from haploom.pedigree import read_pedigree
from haploom.replicates import run_replicates
from haploom.simulation import simulate_cross

_GRID = dict(seed=73, contig="lg1", positions_bp=[1, 176, 351], intervals_morgans=[0, 0.8], error_rate=0)
_FOUNDERS = {
    "private-C": [[1, 1], [0, 0], [1, 1]],
    "private-A": [[0, 0], [1, 1], [0, 0]],
    "private-B": [[0, 1], [1, 0], [0, 1]],
}
_MIX = [{"depth": 5, "read_bp": 150, "fragment_bp": 500}, {"depth": 3, "read_bp": 120_000}]


def _same_inheritance(a, b):
    assert a.individuals == b.individuals and a.parents == b.parents
    np.testing.assert_array_equal(a.start_copy, b.start_copy)
    np.testing.assert_array_equal(a.origins, b.origins)
    np.testing.assert_array_equal(a.alleles, b.alleles)
    for pair, other in zip(a.crossovers_morgans, b.crossovers_morgans, strict=True):
        for events, again in zip(pair, other, strict=True):
            # Coordinate rounding much smaller than the 0.8 M interval is immaterial.
            np.testing.assert_allclose(events, again, rtol=1e-9, atol=1e-10)


def _check_public(obs, truth):
    assert set(vars(obs)) == {"contig", "samples", "positions_bp", "ad"}
    assert len(set(obs.samples)) == len(obs.samples) == len(truth.observed_rows)
    assert set(obs.samples).isdisjoint(truth.individuals)
    assert all("private-" not in name and "stock-" not in name for name in obs.samples)


def test_two_founders_and_two_siblings_leave_only_one_unordered_pair_per_generation():
    founders = {k: _FOUNDERS[k] for k in ("private-B", "private-A")}
    obs, truth = simulate_cross(**_GRID, replicate=2, founders=founders, cohorts=dict(sizes=[2, 2], depths=[0, 0]))
    assert truth.individuals[:2] == tuple(founders)
    assert all(set(pair) == set(founders) for pair in truth.parents[:2])
    assert all(set(pair) == set(truth.individuals[2:4]) for pair in truth.parents[2:])
    np.testing.assert_array_equal(truth.observed_rows, [2, 3, 4, 5])
    assert not obs.ad.any()
    _check_public(obs, truth)


@pytest.mark.parametrize("options", [
    {}, dict(backcross_fraction=1), dict(backcross_fraction=1, backcross_start_cohort=2),
    dict(backcross_fraction=0.5, backcross_start_cohort=3),
])
def test_backcross_uses_a_recorded_parent_even_after_repeated_backcrosses(options):
    sizes = [4, 5, 24, 16]
    cohorts = dict(sizes=sizes, depths=[0] * len(sizes), **options)
    _, truth = simulate_cross(**_GRID, replicate=6, founders=_FOUNDERS, cohorts=cohorts)
    f = len(_FOUNDERS)
    assert truth.individuals[:f] == tuple(_FOUNDERS)
    assert len(set(truth.individuals)) == f + sum(sizes)
    parents = dict(zip(truth.individuals[f:], truth.parents, strict=True))
    previous = set(_FOUNDERS)
    start = options.get("backcross_start_cohort", 3)
    offset, backcrosses = f, 0
    for generation, size in enumerate(sizes, 1):
        cohort = truth.individuals[offset:offset + size]
        for child in cohort:
            first, second = parents[child]
            assert first in previous and first != second
            if second not in previous:
                assert generation >= start
                assert second in parents[first]
                backcrosses += 1
        previous = set(cohort)
        offset += size
    eligible = sum(sizes[start - 1:])
    probability = options.get("backcross_fraction", 0)
    if probability in (0, 1):
        assert backcrosses == probability * eligible
    else:
        # All 40 independent fair choices agreeing has probability 2**-39.
        assert 0 < backcrosses < eligible

    # The first site precedes every crossover. Rebuild each child's two
    # founder labels from its ordered parent IDs and starting homologues.
    rows = {name: i for i, name in enumerate(truth.individuals)}
    donors = np.array([[rows[a], rows[b]] for a, b in truth.parents])
    np.testing.assert_array_equal(truth.origins[f:, 0], truth.origins[donors, 0, truth.start_copy])
    np.testing.assert_array_equal(truth.alleles[f:, 0], truth.alleles[donors, 0, truth.start_copy])


def test_aliases_do_not_expose_hidden_counts_or_reuse_private_founder_ids():
    small = dict(sizes=[3], depths=[0])
    hidden = dict(sizes=[11, 7, 3], depths=[None, None, 0])
    obs, _ = simulate_cross(**_GRID, replicate=4, founders=_FOUNDERS, cohorts=small)
    other, truth = simulate_cross(**_GRID, replicate=4, founders=_FOUNDERS, cohorts=hidden)
    _check_public(other, truth)
    assert set(other.samples) == set(obs.samples)

    # Any string is a legal private ID, including the default public names.
    founders = dict(zip(obs.samples, _FOUNDERS.values(), strict=True))
    changed, collision = simulate_cross(**_GRID, replicate=4, founders=founders, cohorts=small)
    _check_public(changed, collision)


def test_private_numbered_table_names_do_not_offset_public_numbers(tmp_path):
    def samples(hidden):
        text = _HEADER + "".join(f"S{i}\t\t\t\t\t{int(i > hidden)}\n" for i in range(1, hidden + 4))
        table = _table(tmp_path, text, f"hidden-{hidden}.tsv")
        founders = dict.fromkeys(table.founders, _FOUNDERS["private-A"])
        design = table.design(founders, 2)
        return tuple(alias for _, alias, _ in design["observed"])

    assert samples(1) == samples(100)


def test_hidden_cohort_pooled_decimal_floor_and_library_assignment():
    design = dict(**_GRID, founders=_FOUNDERS, replicate=8)
    family = dict(sizes=[21, 4, 29], backcross_fraction=0.5)
    full, truth = simulate_cross(**design, cohorts=dict(**family, depths=[_MIX, 7, 0]))
    sampled = dict(**family, depths=[_MIX, None, 0], observed_fraction=0.58)
    subset, partial = simulate_cross(**design, cohorts=sampled)
    _same_inheritance(truth, partial)
    _check_public(subset, partial)

    # 50 × 0.58 gives 29, while flooring each cohort separately gives 28.
    # A hidden F2 still contributes parents. Zero-depth F3 is eligible.
    rows = partial.observed_rows
    assert len(rows) == 29 and (np.diff(rows) > 0).all()
    assert np.isin(rows, np.r_[3:24, 28:57]).all()
    np.testing.assert_array_equal(truth.observed_rows, np.arange(3, 57))
    np.testing.assert_array_equal(subset.ad, full.ad[rows - 3])
    assert not full.ad[-29:].any()

    # Replay the graph as an explicit design with private IDs taken from
    # the draw. The fixed-library and scalar paths must reach the right rows.
    children = truth.individuals[3:]
    offspring = [(child, *pair) for child, pair in zip(children, truth.parents, strict=True)]
    profiles = [_MIX] * 21 + [7] * 4 + [0] * 29
    observed = [(child, str(i), profiles[i]) for i, child in enumerate(children)]
    replay, _ = simulate_cross(**design, offspring=offspring, observed=observed)
    np.testing.assert_array_equal(full.ad, replay.ad)

    # Swap the two eligible cohorts' profiles without changing eligibility.
    changed, again = simulate_cross(**design, cohorts=sampled | dict(depths=[0, None, _MIX]))
    _same_inheritance(partial, again)
    np.testing.assert_array_equal(rows, again.observed_rows)
    assert subset.samples == changed.samples
    assert not changed.ad[rows < 24].any()
    # Each of 29 rows has mean depth eight in exactly one draw. Even at
    # the first marker alone, a tie needs all 29 counts zero (exp(-232)).
    assert not np.array_equal(subset.ad, changed.ad)


def test_sampled_pedigree_and_aliases_are_shared_across_contigs_and_marker_grids():
    family = dict(sizes=[5, 8, 12], depths=[None, 8, 12], observed_fraction=0.61, backcross_fraction=0.4)
    design = dict(**_GRID, replicate=17, founders=_FOUNDERS, cohorts=family)
    obs, truth = simulate_cross(**design)
    assert len(obs.samples) == 12
    for change in (dict(contig="lg2"),
                   dict(positions_bp=[11], intervals_morgans=[], founders={k: v[:1] for k, v in _FOUNDERS.items()})):
        other, again = simulate_cross(**(design | change))
        assert again.individuals == truth.individuals and again.parents == truth.parents
        assert other.samples == obs.samples
        np.testing.assert_array_equal(again.observed_rows, truth.observed_rows)


@pytest.mark.parametrize("override", [
    dict(sizes=[]), dict(sizes=[1, 4]), dict(sizes=[2.5, 4]), dict(depths=[5]),
    dict(depths=[None, None]), dict(depths=[-1, 0]), dict(depths=[[], 5]),
    dict(depths=[[{"depth": 2, "read_bp": 0}], 5]), dict(depths=[None, 2], observed_fraction=0.74),
    dict(observed_fraction=0), dict(observed_fraction=1.1), dict(observed_fraction=True),
    dict(backcross_fraction=-0.2), dict(backcross_fraction=np.nan), dict(backcross_fraction=1.1),
    dict(backcross_start_cohort=1), dict(backcross_start_cohort=2.5), dict(unknown=3),
])
def test_invalid_random_design(override):
    cohorts = dict(sizes=[3, 4], depths=[3, 4]) | override
    with pytest.raises(ValueError):
        simulate_cross(**_GRID, replicate=0, founders=_FOUNDERS, cohorts=cohorts)


@pytest.mark.parametrize("change", [
    dict(founders={"private-A": _FOUNDERS["private-A"]}),
    dict(founders={1: _FOUNDERS["private-A"], 2: _FOUNDERS["private-B"]}),
    dict(offspring=[]), dict(observed=[("private-A", "alias", 1)]),
])
def test_random_design_needs_two_founders_and_excludes_explicit_rows(change):
    design = dict(**_GRID, replicate=0, founders=_FOUNDERS, cohorts=dict(sizes=[3], depths=[0]))
    with pytest.raises(ValueError):
        simulate_cross(**(design | change))


_TABLE = (
    "observed\tparent2\tnote\tsample\tsex\tparent1\tgeneration\tstock\n"
    "TRUE\t\tone\tprivate-B\tmale\t\tbase\tstock-east\n"
    "0\t\ttwo\tprivate-A\tfemale\t\tbase\tstock-west\n"
    "false\t\tthree\tprivate-C\tfemale\t\tbase\n"
    "0\tprivate-B\t\tH\tfemale\tprivate-A\tearly\n"
    "1\tH\t\tK\tmale\tprivate-B\tlate\n"
    "0\tprivate-C\t\tJ\tmale\tprivate-A\tearly\n"
    "true\tJ\t\tM\tmale\tH\tlate\n"
    "1\tJ\t\tN\tfemale\tH\tlate\n"
)


def _table(tmp_path, text, name="family.tsv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return read_pedigree(path)


def test_table_orders_founders_and_hidden_half_sibs_and_ignores_descriptions(tmp_path):
    table = _table(tmp_path, _TABLE)
    assert table.founders == ("private-B", "private-A", "private-C")
    assert table.stocks == ("stock-east", "stock-west", "")
    # H and J are hidden half-siblings. Their two children share both
    # parents. K precedes J despite being a generation further from founders.
    assert table.offspring == (
        ("H", "private-A", "private-B"), ("K", "private-B", "H"), ("J", "private-A", "private-C"),
        ("M", "H", "J"), ("N", "H", "J"),
    )
    assert table.observed == ("private-B", "K", "M", "N")
    depths = {"N": 9, "M": _MIX, "K": 0, "private-B": 7}
    design = table.design(_FOUNDERS, depths)
    assert tuple(design["founders"]) == table.founders
    obs, truth = simulate_cross(**_GRID, replicate=5, **design)
    _check_public(obs, truth)
    assert truth.individuals == (*table.founders, "H", "K", "J", "M", "N")
    assert truth.parents == tuple(row[1:] for row in table.offspring)
    np.testing.assert_array_equal(truth.alleles[:3], [_FOUNDERS[k] for k in table.founders])
    np.testing.assert_array_equal(truth.observed_rows, [0, 4, 6, 7])
    assert not obs.ad[1].any()
    observed = [(name, str(i), depths[name]) for i, name in enumerate(table.observed)]
    manual, _ = simulate_cross(**_GRID, replicate=5, founders=design["founders"], offspring=table.offspring,
                               observed=observed)
    np.testing.assert_array_equal(obs.ad, manual.ad)

    changed = _TABLE.replace("early", "late").replace("female", "unknown").replace("stock-west", "stock-east")
    renamed = _table(tmp_path, changed, "descriptions.tsv")
    other, again = simulate_cross(**_GRID, replicate=5, **renamed.design(_FOUNDERS, depths))
    _same_inheritance(truth, again)
    assert obs.samples == other.samples
    np.testing.assert_array_equal(obs.ad, other.ad)


_HEADER = "sample\tparent1\tparent2\tsex\tgeneration\tobserved\n"
_ROOTS = _HEADER + "A\t\t\t\t\t1\nB\t\t\t\t\t0\n"


@pytest.mark.parametrize("depth", [0, _MIX])
def test_table_with_one_observed_founder_and_no_children(tmp_path, depth):
    table = _table(tmp_path, _ROOTS)
    assert table.stocks == ("", "") and table.observed == ("A",)
    genomes = {"B": _FOUNDERS["private-B"], "A": _FOUNDERS["private-A"]}
    obs, truth = simulate_cross(**_GRID, replicate=3, **table.design(genomes, depth))
    assert truth.individuals == ("A", "B") and not truth.parents
    np.testing.assert_array_equal(truth.observed_rows, [0])
    manual, _ = simulate_cross(**_GRID, replicate=3, founders=genomes, offspring=[], observed=[("A", "x", depth)])
    np.testing.assert_array_equal(obs.ad, manual.ad)


@pytest.mark.parametrize("text", [
    "", _HEADER, _ROOTS.replace("sex", "extra"), _ROOTS.replace("observed", "observed\tobserved"),
    _ROOTS.replace("1\n", "yes\n"), _ROOTS.replace("1\n", "0\n"), _ROOTS.replace("A\t", " \t"),
    _ROOTS + "A\t\t\t\t\t1\n", _ROOTS + "C\tA\tA\t\t\t1\n", _ROOTS + "C\tA\t\t\t\t1\n",
    _ROOTS + "C\tA\tD\t\t\t1\nD\tA\tB\t\t\t1\n", _ROOTS + "C\tA\tB\t\t\t1\nD\t\t\t\t\t1\n",
])
def test_invalid_table(tmp_path, text):
    with pytest.raises(ValueError):
        _table(tmp_path, text)


@pytest.mark.parametrize("keys, depth", [
    ("A", 1), ("AC", 1), ("ABC", 1), ("AB", {"B": 1}), ("AB", {"A": 1, "B": 1}),
    ("AB", {"A": -1}), ("AB", [{"read_bp": 5}]),
])
def test_table_requires_matching_founders_and_depths(tmp_path, keys, depth):
    table = _table(tmp_path, _ROOTS)
    with pytest.raises(ValueError):
        table.design({key: _FOUNDERS["private-" + key] for key in keys}, depth)


def test_cohort_memory_floor_counts_hidden_truth_and_selected_ad_before_reading_ids():
    family = dict(sizes=[21, 4, 29], depths=[_MIX, None, 0], observed_fraction=0.58)
    design = dict(**_GRID, cohorts=family, founders=_FOUNDERS)
    obs, truth = simulate_cross(**design, replicate=11)
    # Use the actual fixed arrays. Variable-length event lists are separate.
    fixed = sum(x.nbytes for record in (obs, truth) for x in vars(record).values() if isinstance(x, np.ndarray))
    options = dict(cpus=1, memory_bytes=256 * 1024**2, timeout_s=5,
                   analyze=pytest.fail, score=pytest.fail, emit=pytest.fail)
    source = (pytest.fail("read an ID before admission") for _ in range(1))
    with pytest.raises(MemoryError):
        run_replicates(design, source, worker_bytes=fixed - 1, **options)
    # Empty input checks the exact boundary without running an underbudget draw.
    assert run_replicates(design, [], worker_bytes=fixed, **options) == 0
