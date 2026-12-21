"""OU25: explicit pedigree table (docs/methods/simulation.md#ou25).

Validation of the table (founders first, two distinct earlier parents, unique names, observed flags), simulation by
ancestry depth with table order inside a depth and no structure-seed draw, gametes sorted by child and slot,
observation from the table flag, and sex/generation as descriptions that change no draw.
"""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.simulation.design import parse_pedigree_table
from haplotype_reconstruction.simulation.haplotypes import founder_mosaic
from haplotype_reconstruction.simulation.parameters import MUTATION_RATE_PER_BP
from haplotype_reconstruction.simulation.pedigree import gamete, pair_founders
from tests.methods.simulation._builders import plan, template

pytestmark = pytest.mark.method_unit("ou25")

HEADER = "sample\tparent1\tparent2\tsex\tgeneration\tobserved\n"
# Founders A, B, C; X and Z of depth 1; Y of depth 2 listed between them (table order is not depth order).
TABLE = HEADER + (
    "A\t\t\tF\tG0\t1\n"
    "B\t\t\tM\tG0\t0\n"
    "C\t\t\tF\tG0\t1\n"
    "X\tA\tB\tF\tF1\t1\n"
    "Y\tX\tC\tM\tF2\t1\n"
    "Z\tC\tA\tM\tF1\t0\n"
)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "sample\tparent1\tparent2\tsex\tgeneration\nA\t\t\tF\tG0\n",  # missing observed column
        HEADER + "A\t\t\tF\tG0\t1\nB\t\t\tM\tG0\t1\nX\tA\tB\tF\tF1\t1\nC\t\t\tF\tG0\t1\n",  # founder after a child
        HEADER + "A\t\t\tF\tG0\t1\nB\t\t\tM\tG0\t1\nX\tA\tA\tF\tF1\t1\n",  # the same parent twice
        HEADER + "A\t\t\tF\tG0\t1\nB\t\t\tM\tG0\t1\nX\tA\t\tF\tF1\t1\n",  # one parent
        HEADER + "A\t\t\tF\tG0\t1\nB\t\t\tM\tG0\t1\nX\tA\tY\tF\tF1\t1\nY\tA\tB\tM\tF1\t1\n",  # later parent
        HEADER + "A\t\t\tF\tG0\t1\nA\t\t\tM\tG0\t1\n",  # duplicate name
        HEADER + "A\t\t\tF\tG0\tyes\nB\t\t\tM\tG0\t1\n",  # observed not 0/1/true/false
        HEADER + "A\t\t\tF\tG0\t0\nB\t\t\tM\tG0\t0\nX\tA\tB\tF\tF1\t0\n",  # no observed individual
    ],
)
def test_invalid_tables_are_refused(text):
    with pytest.raises(InputError):
        parse_pedigree_table(text)


def test_columns_in_any_order_and_extra_columns_are_accepted():
    text = "observed\tnote\tsample\tgeneration\tparent2\tsex\tparent1\ntrue\tx\tA\tG0\t\tF\t\nFALSE\ty\tB\tG0\t\tM\t\n"
    rows = parse_pedigree_table(text)
    assert [(r.sample, r.observed) for r in rows] == [("A", True), ("B", False)]


def _explicit_plan(text, **kwargs):
    rows = parse_pedigree_table(text)
    # The cohort sizes are ignored by the explicit route (they only satisfy the random design's own validation).
    return rows, plan(seed=kwargs.pop("seed", 61), cohorts=(4,), pedigree_rows=rows, **kwargs)


def test_table_order_depths_and_observation():
    rows, result = _explicit_plan(TABLE, contigs=("a", "b"))
    table = result.generated
    assert table.samples == ("A", "B", "C", "X", "Y", "Z")
    assert table.cohorts == (0, 0, 0, 1, 2, 1)  # cohort = ancestry depth; founders 0 with empty parents
    assert table.parent1[:3] == ("", "", "") and table.parent1[3:] == ("A", "X", "C")
    assert result.observed.samples == ("A", "C", "X", "Y")  # the table's observed flag, table order
    # Gametes of analysed children, sorted by child then slot (Y, simulated after Z, still precedes it).
    for task in result.contigs:
        assert task.crossovers.child == ("X", "X", "Y", "Y")
        assert list(task.crossovers.parent_slot) == [0, 1, 0, 1]
        assert task.crossovers.parent == ("A", "B", "X", "C")


def test_depths_draw_seed_blocks_from_the_untouched_master():
    # No structure-seed draw: depth 1 takes the master's first int64 [C, members] block (members X, Z in table order),
    # depth 2 the next; each child's maternal then paternal gamete come from its seed's stream.
    seed, rate = 61, 50.0
    rows, result = _explicit_plan(TABLE, contigs=("a", "b"), seed=seed)
    master = np.random.default_rng(seed)
    depth1 = master.integers(0, 2**63, size=(2, 2), dtype=np.int64)
    for c, task in enumerate(result.contigs):
        founders = pair_founders([founder_mosaic(task.panel.positions[0], int(h), int(h)) for h in task.panel.source_id])
        by_name = dict(zip("ABC", founders, strict=True))
        kwargs = dict(recombination_rate=rate / 1e8, mutation_rate=MUTATION_RATE_PER_BP)
        rng = np.random.default_rng(int(depth1[c, 0]))  # X = A x B
        maternal = gamete(by_name["A"], by_name["A"], task.positions, rng=rng, **kwargs)
        paternal = gamete(by_name["B"], by_name["B"], task.positions, rng=rng, **kwargs)
        x = task.offspring[result.observed.samples.index("X")]
        for slot, expected in enumerate((maternal, paternal)):
            np.testing.assert_array_equal(x[slot].starts, expected[0].starts)
            np.testing.assert_array_equal(x[slot].source, expected[0].source)


def test_sex_and_generation_change_no_draw():
    other = TABLE.replace("\tF\tG0", "\tM\tP0").replace("\tM\tF2", "\tF\tlate")
    _, first = _explicit_plan(TABLE)
    _, second = _explicit_plan(other)
    for a, b in zip(first.contigs, second.contigs, strict=True):
        np.testing.assert_array_equal(a.crossovers.positions, b.crossovers.positions)
        for pa, pb in zip(a.offspring, b.offspring, strict=True):
            for x, y in zip(pa, pb, strict=True):
                np.testing.assert_array_equal(x.starts, y.starts)
                np.testing.assert_array_equal(x.flips, y.flips)


def test_founder_count_must_match_the_templates():
    text = HEADER + "A\t\t\tF\tG0\t1\nB\t\t\tM\tG0\t1\nX\tA\tB\tF\tF1\t1\n"  # two founders, templates have three
    with pytest.raises(InputError):
        _explicit_plan(text)


def test_pedigree_identity_binds_content_not_path(tmp_path):
    # The source identity hashes the table's content: the same table at another path gives the same identity, a
    # changed table another one.
    from haplotype_reconstruction.simulation.design import ReadModel, SimulationConfig, SimulationDesign, SourceSpec
    from haplotype_reconstruction.stages.inputs.simulation import SimulationSource

    source = tmp_path / "templates"
    source.mkdir()
    positions = 1 + 1000 * np.arange(50, dtype=np.int64)
    np.savez(source / "a.npz", positions=positions, alleles=np.random.default_rng(1).integers(0, 2, (6, 50)))

    def identity(name, text):
        path = tmp_path / name
        path.write_text(text)
        config = SimulationConfig(("a",), seed=5, cohorts=(2,), reads=ReadModel(),
                                  design=SimulationDesign(pedigree=path), source=SourceSpec(file=source))
        return SimulationSource(config).identity()

    first = identity("one.tsv", TABLE)
    assert identity("elsewhere.tsv", TABLE) == first
    assert identity("changed.tsv", TABLE.replace("Z\tC\tA", "Z\tA\tC")) != first

def test_tromau_like_example_has_ten_distinct_half_sib_pairs():
    path = Path(__file__).resolve().parents[3] / "configs" / "tromau_like.tsv"
    rows, simulation = _explicit_plan(path.read_text(), templates=[template(2, haplotypes=8)])
    by_name = {row.sample: row for row in rows}
    observed = simulation.observed
    assert Counter(observed.cohorts) == {0: 4, 1: 12, 2: 100}
    pairs = Counter(
        (p, q) for level, p, q in zip(observed.cohorts, observed.parent1, observed.parent2, strict=True) if level == 2
    )
    assert sorted(pairs.values()) == [10] * 10
    assert sum(n for (p, q), n in pairs.items() if not by_name[p].observed and not by_name[q].observed) == 50
    for first, second in pairs:
        mother, father = by_name[first], by_name[second]
        assert mother.observed == father.observed
        assert (mother.sex, father.sex) == ("F", "M")
        assert mother.parent1 != father.parent1
        assert mother.parent2 == father.parent2 == "T1"
