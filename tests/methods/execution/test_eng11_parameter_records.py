"""eng-11: stage-configuration constants are declared by name, with provenance, in their owning parameters module.

Spec (docs/methods/execution.md#eng-11): every model, search, release and cost parameter is declared by name with
provenance in the owning parameters module; stage configuration supplies those records explicitly; generated
references expose the defaults (docs/reference/parameters.md) without duplicating them in method prose.
"""

import dataclasses

import pytest

from haplotype_reconstruction.interface.settings.schema import Settings
from haplotype_reconstruction.stages.configure import StageConfigs, stage_configs
from tests.methods.execution._builders import ROOT

pytestmark = pytest.mark.method_unit("eng-11")


def _records():
    """Every parameter record reachable from the default stage configuration: (path, record)."""
    configs = stage_configs(Settings())
    found, seen = [], set()

    def walk(record, path):
        if id(record) in seen:
            return
        seen.add(id(record))
        found.append((path, record))
        for item in dataclasses.fields(record):
            value = getattr(record, item.name)
            if dataclasses.is_dataclass(value) and not isinstance(value, type):
                walk(value, f"{path}.{item.name}")

    for item in dataclasses.fields(StageConfigs):
        value = getattr(configs, item.name)
        if dataclasses.is_dataclass(value):
            walk(value, item.name)
    return found


RECORDS = _records()


def test_every_parameter_field_carries_provenance():
    missing = [
        f"{path}.{item.name}"
        for path, record in RECORDS
        for item in dataclasses.fields(record)
        if not (isinstance(item.metadata.get("provenance"), str) and item.metadata["provenance"].strip())
    ]
    assert missing == []
    assert sum(len(dataclasses.fields(record)) for _, record in RECORDS) > 100


def test_records_are_frozen_and_owned_by_parameter_modules():
    for path, record in RECORDS:
        kind = type(record)
        assert kind.__dataclass_params__.frozen, path
        module = kind.__module__
        # Stage records live in science/<stage>/**/…parameters.py; export's output-only record lives with the
        # configuration mapping, outside the scientific binding.
        assert module.endswith("parameters") or module == "haplotype_reconstruction.stages.configure", (path, module)


def test_every_parameter_with_a_default_is_in_the_generated_reference():
    # The reference has one section per record ("## <module> — <Class>") listing each defaulted field by name. A
    # record whose fields are all required (TierThresholds) shows its values in the owning field's expression;
    # export's output-only record is not a model parameter module.
    text = (ROOT / "docs" / "reference" / "parameters.md").read_text()
    sections = {}
    for part in text.split("\n## ")[1:]:
        head, _, body = part.partition("\n")
        sections[head.strip()] = body
    missing = []
    for path, record in RECORDS:
        kind = type(record)
        module = kind.__module__.removeprefix("haplotype_reconstruction.")
        defaulted = [
            item.name
            for item in dataclasses.fields(record)
            if item.default is not dataclasses.MISSING or item.default_factory is not dataclasses.MISSING
        ]
        if module == "stages.configure" or not defaulted:
            continue
        body = sections.get(f"{module} — {kind.__name__}")
        if body is None:
            missing.append(f"{module} — {kind.__name__}")
            continue
        missing.extend(f"{path}.{name}" for name in defaulted if f"`{name}`" not in body)
    assert missing == []


def test_stage_configuration_supplies_one_record_per_stage():
    configs = stage_configs(Settings())
    for item in dataclasses.fields(StageConfigs):
        value = getattr(configs, item.name)
        if item.name == "estimate_foreign_read_share":
            assert isinstance(value, bool)
        else:
            assert dataclasses.is_dataclass(value), item.name
