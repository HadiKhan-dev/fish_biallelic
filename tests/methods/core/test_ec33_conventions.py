"""ec33: convention reversal and the conv_* helpers. TieSettings pass into declared convention policies; only
arbitrary content / index / incumbent conventions reverse (model priors and stated preferences never do); the
setting is stored in the derivation; no scientific function reads environment switches."""

import ast
from pathlib import Path

import numpy as np
import pytest

from haplotype_reconstruction.core import ties
from haplotype_reconstruction.store.identity import code_dependency_identity
from haplotype_reconstruction.store.protocol import Derivation, NumericalPolicy

pytestmark = pytest.mark.method_unit("ec33")

PACKAGE = Path(ties.__file__).resolve().parents[1]


def test_named_discovery_conventions_reverse_unless_kept():
    assert ties.rev("x", reverse=True) and not ties.rev("x", reverse=False)
    assert not ties.rev("x", reverse=True, keep=("x",))
    assert ties.rev("y", reverse=True, keep=("x",))
    assert not ties.rev("y", reverse=True, keep=("all",))
    settings = ties.TieSettings(reverse=True, keep=("x",))
    assert not settings.reversed("x") and settings.reversed("y")
    assert not ties.TieSettings().reversed("y")


def test_conv_key_and_conv_sorted_reverse_only_under_the_setting():
    keys = [3, 1, 2, 1]
    assert sorted(keys, key=lambda k: ties.conv_key(k)) == [1, 1, 2, 3]
    assert sorted(keys, key=lambda k: ties.conv_key(k, reverse=True)) == [3, 2, 1, 1]
    items = ["b", "a", "c"]
    assert ties.conv_sorted(items) == ["a", "b", "c"]
    assert ties.conv_sorted(items, reverse=True) == ["c", "b", "a"]
    pairs = [(1, "x"), (0, "y"), (1, "z")]
    # equal keys reverse too: a wholly conventional order is reversed exactly
    assert ties.conv_sorted(pairs, key=lambda p: p[0], reverse=True) == [(1, "z"), (1, "x"), (0, "y")]


def test_conv_argmax_sends_exact_ties_to_the_lowest_or_highest_index():
    values = np.array([[1.0, 5.0], [5.0, 2.0]])
    assert ties.conv_argmax(values) == 1
    assert ties.conv_argmax(values, reverse=True) == 2
    assert ties.conv_argmax([3.0, 4.0, 1.0], reverse=True) == 1  # no tie: the same answer


def test_a_policy_reverses_its_content_convention_only():
    values = [0.0, 2.0**-12, 5.0]
    content = [b"a", b"b", b"c"]
    secondary = [1, 0, 0]
    plain = ties.policy("nll").classes(values, content=content, secondary=secondary)
    flipped = ties.policy("nll", reverse=True).classes(values, content=content, secondary=secondary)
    assert plain.classes.tolist() == flipped.classes.tolist()
    assert plain.order.tolist() == flipped.order.tolist() == [1, 0, 2]  # secondary decides: never reversed
    no_secondary = ties.policy("nll", reverse=True).classes(values, content=content)
    assert no_secondary.order.tolist() == [1, 0, 2]  # content reversed inside the class


def test_unknown_policies_and_bad_fixed_quanta_are_refused():
    with pytest.raises(ValueError):
        ties.policy("made.up.decision")
    assert ties.policy("made.up.decision", kind="cell").kind == "cell"
    assert ties.policy("assembly.join.panel").kind == "join_ll"
    for bad in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            ties.fixed_policy("x", bad, reverse=False)
    fixed = ties.fixed_policy("x", 0.125, reverse=True)
    assert fixed.quantum(1e9) == 0.125 and fixed.motion() is None


def _derivation(**ties_fields):
    return Derivation(code=code_dependency_identity(("core.ties",)), parameters=dict(a=1),
                      numerical_policy=NumericalPolicy.current(), inputs={"x": "y"}, **ties_fields)


def test_the_setting_is_stored_in_the_derivation():
    base = _derivation().identity
    assert base == _derivation(tie_reverse=False, tie_keep=()).identity
    assert _derivation(tie_reverse=True).identity != base
    assert _derivation(tie_reverse=True, tie_keep=("x",)).identity != _derivation(tie_reverse=True).identity
    # the census sink is a TieSettings field with no place in a derivation
    assert "census" not in {f for f in Derivation.__dataclass_fields__}


def _environment_reads(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv", "environb"):
            yield node.lineno
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            if any(alias.name in ("environ", "getenv", "environb") for alias in node.names):
                yield node.lineno


def test_no_scientific_function_reads_the_environment():
    files = sorted((PACKAGE / "science").rglob("*.py")) + [PACKAGE / "core" / "ties.py"]
    assert len(files) > 50
    found = {str(p.relative_to(PACKAGE)): lines for p in files if (lines := list(_environment_reads(p)))}
    assert found == {}
