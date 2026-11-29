"""Check package import boundaries from docs/developer/architecture.md."""

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

PACKAGE = "haplotype_reconstruction"
SOURCE = Path(__file__).resolve().parents[2] / PACKAGE
DEPENDENCIES = {
    "_version": set(),
    "core": set(),
    "contracts": {"core"},
    "store": {"core"},
    "science": {"core", "contracts"},
    "engine": {"core", "store"},
    "stages": {"core", "contracts", "store", "science", "engine"},
    "results": {"core", "contracts", "store"},
    "outputs": {"core", "contracts", "results"},
    "simulation": {"core", "contracts"},
    "evaluation": {"core", "contracts", "results"},
    "interface": set(),
}
SCIENCE_APIS = {
    "observation": {"discovery"},
    "selection": {"discovery", "assembly"},
    "pedigree": {"painting"},
    "phase": {"painting"},
}
TASK_TYPES = {"TaskKey", "RecordKey", "ResourceRequest", "ResultRef", "Task"}


def _documented_api_members(area):
    declaration = (SOURCE / "science" / area / "__init__.py").read_text()
    imported = {}
    for line in declaration.splitlines():
        if line.startswith("Uses science."):
            module, members = line.removeprefix("Uses ").split(":", 1)
            imported.setdefault(module, set()).update(value.strip() for value in members.split(","))
    return imported


def _allowed(source, target, imported):
    source_layer, target_layer = source[0], target[0]
    if source_layer == "interface":
        return True
    if source_layer == "science" and source[-1] == "parameters" and target_layer == "contracts":
        return False
    if target_layer in DEPENDENCIES[source_layer]:
        return True
    if target_layer == "science" and source_layer in {"science", "contracts"} and target[-1] == "parameters":
        return True
    if source_layer == target_layer:
        if source_layer != "science":
            return True
        if len(source) < 2 or len(target) < 2:
            return False
        if target[1] in {source[1], "shared"}:
            return True
        if target[1] not in SCIENCE_APIS.get(source[1], ()) or target[2:] != ("api",):
            return False
        documented = _documented_api_members(source[1]).get(".".join(target), ())
        return bool(documented) if imported is None else imported in documented
    if source_layer == "results" and target_layer == "stages":
        return target in {("stages", "catalog"), ("stages", "inputs", "protocol")} or (
            len(target) == 3 and (target[2] == "records" or target[2].endswith("_records"))
        )
    if source_layer == "stages":
        if source[:2] == ("stages", "export"):
            return target == ("results", "reader") or target[:2] == ("outputs", "export")
        if source == ("stages", "configure"):
            return target == ("simulation", "design")
        if source == ("stages", "inputs", "simulation"):
            return target_layer == "simulation"
        if source == ("stages", "inputs", "simulation_records"):
            return target == ("simulation", "truth")
    if source_layer == "outputs":
        return target == ("engine", "graph") and imported in TASK_TYPES
    return source_layer == "evaluation" and target == ("simulation", "truth")


def _imports(tree, package):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name, None
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                if module.partition(".")[0] == PACKAGE:
                    path = SOURCE.joinpath(*module.split(".")[1:], alias.name)
                    if module == PACKAGE or path.with_suffix(".py").is_file() or (path / "__init__.py").is_file():
                        yield node.lineno, f"{module}.{alias.name}", None
                        continue
                yield node.lineno, module, alias.name


def _groups():
    for layer in DEPENDENCIES:
        path = SOURCE / layer
        if layer == "science":
            for area in sorted(item for item in path.iterdir() if item.is_dir() and item.name != "__pycache__"):
                yield area.relative_to(SOURCE).as_posix(), area.rglob("*.py")
            yield layer, path.glob("*.py")
        elif path.is_dir():
            yield layer, path.rglob("*.py")
        else:
            yield layer, (path.with_suffix(".py"),)


@pytest.mark.parametrize("files", [pytest.param(tuple(paths), id=name) for name, paths in _groups()])
def test_imports_follow_package_layers(files):
    assert files
    errors = []
    for path in files:
        relative = path.relative_to(SOURCE)
        source = relative.with_suffix("").parts
        package = ".".join((PACKAGE, *source[:-1]))
        tree = ast.parse(path.read_bytes(), filename=str(relative))
        for line, module, imported in _imports(tree, package):
            if module.partition(".")[0] != PACKAGE:
                continue
            target = tuple(module.split(".")[1:])
            if target and _allowed(source, target, imported):
                continue
            errors.append(f"{relative}:{line}: {module}" + (f" imports {imported}" if imported else ""))
    assert not errors, "\n".join(errors)


def test_source_modules_have_a_defined_layer():
    loose_modules = {path.stem for path in SOURCE.glob("*.py")}
    packages = {path.parent.name for path in SOURCE.glob("*/__init__.py")}
    assert (loose_modules - {"__init__", "__main__"}) | packages == set(DEPENDENCIES)
