"""eng-06: stage and code identities.

Spec (docs/methods/execution.md#eng-06): derivation identities come from explicit parameters, upstream bindings,
input construction, the adapter/codec code closure, numerical policy and tie settings; consumed source content is
bound rather than timestamps; the parent-edge conditioning digest is distinct from its product derivation; resource
values, output paths and output selections never enter (checked with the resolved configuration in
test_eng10_settings_mapping); the static code closure follows imports into engine and store modules, so their edits
change derivation identities by design.
"""

import os
import textwrap

import numpy as np
import pytest

from haplotype_reconstruction.core.digest import array_digest, canonical_json, json_digest
from haplotype_reconstruction.store.identity import code_dependency_identity, dependency_closure
from haplotype_reconstruction.store.protocol import Derivation, NumericalPolicy

pytestmark = pytest.mark.method_unit("eng-06")


def _package(tmp_path):
    """A small source tree: a imports b, d through a literal import_module, t only under TYPE_CHECKING; c is
    unreachable."""
    root = tmp_path / "pkgx"
    root.mkdir()
    files = {
        "__init__.py": "",
        "a.py": """
            from typing import TYPE_CHECKING
            import importlib
            from . import b
            if TYPE_CHECKING:
                from . import t
            def load():
                return importlib.import_module("pkgx.d")
        """,
        "b.py": "VALUE = 1\n",
        "c.py": "VALUE = 3\n",
        "d.py": "VALUE = 4\n",
        "t.py": "VALUE = 5\n",
    }
    for name, text in files.items():
        (root / name).write_text(textwrap.dedent(text))
    return root


def test_closure_follows_static_and_literal_imports_only(tmp_path):
    root = _package(tmp_path)
    closure = dependency_closure(["pkgx.a"], package_root=root)
    assert set(closure) == {"pkgx", "pkgx.a", "pkgx.b", "pkgx.d"}


@pytest.mark.parametrize("edited,changes", [("b.py", True), ("d.py", True), ("c.py", False), ("t.py", False)])
def test_identity_changes_exactly_with_reachable_source(tmp_path, edited, changes):
    root = _package(tmp_path)
    before = code_dependency_identity(["pkgx.a"], package_root=root).digest
    path = root / edited
    path.write_text(path.read_text() + "# edited\n")
    after = code_dependency_identity(["pkgx.a"], package_root=root).digest
    assert (before != after) is changes


def test_identity_binds_content_not_timestamps(tmp_path):
    root = _package(tmp_path)
    before = code_dependency_identity(["pkgx.a"], package_root=root).digest
    stat = (root / "b.py").stat()
    os.utime(root / "b.py", ns=(stat.st_atime_ns + 10**12, stat.st_mtime_ns + 10**12))
    assert code_dependency_identity(["pkgx.a"], package_root=root).digest == before


def test_unknown_root_is_refused(tmp_path):
    root = _package(tmp_path)
    with pytest.raises(ValueError, match="no source module"):
        dependency_closure(["pkgx.missing"], package_root=root)


def test_stage_closures_reach_engine_and_store_modules():
    # Scheduling-only engine edits (the contig-lane width in engine.lanes) change stage identities by design.
    for stage_tasks in ("stages.evidence.tasks", "stages.discovery.tasks", "stages.pedigree.tasks"):
        closure = set(dependency_closure(["haplotype_reconstruction." + stage_tasks]))
        assert "haplotype_reconstruction.engine.lanes" in closure, stage_tasks
        assert "haplotype_reconstruction.store.codec" in closure, stage_tasks


def test_version_module_stays_outside_every_stage_and_release_dependency_closure():
    from haplotype_reconstruction.stages.catalog import STAGES

    roots = set()
    for stage in STAGES.values():
        if stage.tasks:
            roots.add(stage.tasks)
        if stage.records:
            roots.add(stage.records)
        roots.update(stage.owners)
    roots.update(
        (
            "core.release",
            "store.releases",
            "engine.records",
            "outputs.export.run",
            "outputs.export.founders",
            "outputs.export.samples",
            "stages.inputs.vcf",
        )
    )
    for root in sorted(roots):
        closure = dependency_closure(["haplotype_reconstruction." + root])
        assert "haplotype_reconstruction._version" not in closure, root


def test_canonical_digest_is_order_free_and_refuses_unrepresentable_values():
    assert json_digest({"a": 1, "b": [1, 2]}) == json_digest({"b": (1, 2), "a": 1})
    assert json_digest({"a": 1}) != json_digest({"a": 1.5})
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'
    with pytest.raises(ValueError):
        json_digest({"x": float("nan")})
    with pytest.raises(TypeError):
        json_digest({"x": np.zeros(3)})  # arrays are digested explicitly, never expanded into JSON


def test_array_digest_binds_dtype_shape_and_values(rng):
    array = rng.integers(0, 100, size=(4, 6)).astype(np.int32)
    reference = array_digest(array)
    assert array_digest(np.asfortranarray(array)) == reference  # C-order bytes, whatever the memory layout
    assert array_digest(array.astype(np.int64)) != reference
    assert array_digest(array.reshape(6, 4)) != reference
    changed = array.copy()
    changed[0, 0] += 1
    assert array_digest(changed) != reference
    assert array_digest(np.zeros((0, 3))) != array_digest(np.zeros((3, 0)))


def _derivation(**changes):
    from haplotype_reconstruction.store.identity import CodeIdentity

    base = dict(
        code=CodeIdentity("c" * 64, ("m.a", "m.b")),
        parameters={"alpha": 0.5, "rounds": 3},
        numerical_policy=NumericalPolicy("3.14", "2.5", "1.18", "0.68", "0.50"),
        inputs={"evidence": "e" * 64, "observation": "o" * 64},
    )
    base.update(changes)
    return Derivation(**base)


@pytest.mark.parametrize(
    "change",
    [
        dict(parameters={"alpha": 0.25, "rounds": 3}),
        dict(inputs={"evidence": "f" * 64, "observation": "o" * 64}),
        dict(numerical_policy=NumericalPolicy("3.14", "2.6", "1.18", "0.68", "0.50")),
        dict(tie_reverse=True),
        dict(tie_keep=("all",)),
    ],
    ids=["parameters", "upstream", "policy", "tie_reverse", "tie_keep"],
)
def test_derivation_identity_binds_each_scientific_input(change):
    assert _derivation(**change).identity != _derivation().identity


def test_derivation_identity_ignores_input_mapping_order():
    swapped = _derivation(inputs={"observation": "o" * 64, "evidence": "e" * 64})
    assert swapped.identity == _derivation().identity


def test_parent_edge_conditioning_digest_is_the_edge_list_only():
    from haplotype_reconstruction.contracts.pedigree import ParentEdges

    def edges(maximum, parents=(0, 0)):
        return ParentEdges(
            sample_ids=("s0", "s1", "s2"),
            parents=np.array(parents, dtype=np.int64),
            children=np.array([1, 2], dtype=np.int64),
            slots=np.array([0, 0], dtype=np.int64),
            observed_parent_minimum=np.array([0, 1, 1], dtype=np.int64),
            observed_parent_maximum=np.array(maximum, dtype=np.int64),
        )

    first, second = edges([2, 2, 2]), edges([0, 1, 2])
    # Product fields other than the edges and the sample axis do not move what conditioning depends on.
    assert first.identity == second.identity
    assert edges([2, 2, 2], parents=(0, 1)).identity != first.identity
