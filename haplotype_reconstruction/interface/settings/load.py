"""Loading the run configuration: preset, TOML file, command-line options and `--set` overrides, strictly.

Precedence (later wins): schema defaults < preset (interface/settings/presets/<name>.toml) < TOML file < command-line
options < `--set section.key=value`. Unknown sections and keys are errors naming the valid ones; values are
type-checked by their field kind; relative paths resolve against the working directory. The resolved configuration
is written back as TOML (`settings_text`) to OUTPUT/config.toml and into the run record. The nested simulation.reads
preset is expanded after merging these layers, with every explicit read key taking precedence over its values.
"""

from __future__ import annotations

import json
import math
import os
import re
import tomllib
from bisect import bisect_left, bisect_right
from collections.abc import Sequence, Set
from importlib import resources
from pathlib import Path
from typing import Any

from ...core.errors import SettingsError
from ...core.files import atomic_path
from ...simulation import parameters as generating
from ...simulation.validation import validate_artefact_model, validate_read_model
from .schema import NAMED_SECTIONS, Settings, schema_fields, to_dict

PRESETS = ("tromau", "generic")

_MEMORY_SIZE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(?:([KMGT])(?:I?B)?|B)?\s*$", re.IGNORECASE)
_MEMORY_UNITS = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}


def _section_classes(cls=Settings, prefix=()) -> dict:
    """{section path: section class} of every (nested) section."""
    result = {}
    for item in schema_fields(cls):
        if item.metadata["kind"] == "section":
            path = (*prefix, item.name)
            section_class = type(item.default_factory())
            result[path] = section_class
            result.update(_section_classes(section_class, path))
    return result


_SECTIONS = _section_classes()


def preset_mapping(name: str) -> dict:
    """The TOML mapping of a built-in preset."""
    if name not in PRESETS:
        raise SettingsError(f"unknown preset {name!r}; presets: {', '.join(PRESETS)}")
    text = (
        resources.files("haplotype_reconstruction.interface.settings").joinpath("presets", f"{name}.toml").read_text()
    )
    return tomllib.loads(text)


def _merge(base: dict, update: dict, prefix=()) -> dict:
    """Merge section tables key by key; any other value replaces the earlier one."""
    result = dict(base)
    for key, value in update.items():
        path = (*prefix, key)
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value, path)
        else:
            result[key] = value
    return result


def _given_keys(mapping: dict, prefix=()) -> set:
    """Paths of the settings a mapping gives (sections descended into)."""
    keys = set()
    for key, value in mapping.items():
        path = (*prefix, key)
        if path in _SECTIONS and isinstance(value, dict):
            keys |= _given_keys(value, path)
        else:
            keys.add(path)
    return keys


def _field_kind(path: Sequence[str]) -> str | None:
    """Schema kind for a dotted setting path (descending through nested and named sections), or None if unknown."""
    cls: Any = Settings
    index = 0
    while index < len(path):
        known = {item.name: item for item in schema_fields(cls)}
        item = known.get(path[index])
        if item is None:
            return None
        kind = item.metadata["kind"]
        if index == len(path) - 1:
            return kind
        if kind == "section":
            cls = type(item.default_factory())
            index += 1
        elif kind in NAMED_SECTIONS:
            if index + 1 == len(path) - 1:
                return None
            cls = NAMED_SECTIONS[kind]
            index += 2
        else:
            return None
    return None


def _parse_value(text: str, *, kind: str | None = None):
    """A `--set` value: TOML syntax if it parses (numbers, booleans, arrays, tables, quoted strings), else text."""
    import datetime

    if "\n" in text or "\r" in text:
        raise SettingsError(f"--set value must be a single line, got {text!r}")
    try:
        doc = tomllib.loads(f"value = {text}")
    except tomllib.TOMLDecodeError:
        return text
    if list(doc) != ["value"]:
        raise SettingsError(f"--set value must define one value, got {text!r}")
    parsed = doc["value"]
    if isinstance(parsed, (datetime.date, datetime.time)):
        return text
    if kind in ("str", "path") and isinstance(parsed, (int, float, bool)):
        # Preserve raw scalar tokens (e.g. 2026, 2026_01, true) for str/path targets while
        # still unquoting quoted TOML strings and rejecting non-scalar collections/multiline input.
        return text
    return parsed


def parse_override(text: str) -> tuple[list[str], object]:
    """``section[.sub].key=value`` -> (key path, value)."""
    name, separator, value = text.partition("=")
    if not separator or not name.strip():
        raise SettingsError(f"--set expects section.key=value, got {text!r}")
    path = [part.strip() for part in name.strip().split(".")]
    return path, _parse_value(value.strip(), kind=_field_kind(path))


def _assign(mapping: dict, path: list[str], value) -> None:
    for part in path[:-1]:
        mapping = mapping.setdefault(part, {})
        if not isinstance(mapping, dict):
            raise SettingsError(f"{'.'.join(path)}: {part} is not a section")
    mapping[path[-1]] = value


# Structural-variant tables of [simulation.structure] variants (simulation/structure.py StructuralVariant).
VARIANT_KEYS = ("kind", "contig", "start", "end", "target", "carriers")
VARIANT_KINDS = ("inversion", "deletion", "duplication", "reversed", "moved", "unlinked")
# Generating read presets: name -> preset file (interface/settings/presets).
READ_PRESETS = {
    "realistic": "realistic_reads.toml",
    "realistic_long_reads": "realistic_long_reads.toml",
    "short_read_cohort": "short_read_cohort.toml",
    "long_read_cohort": "long_read_cohort.toml",
}


def _convert(kind: str, value, where: str, choices: tuple, cwd: Path):
    def fail(expected):
        raise SettingsError(f"{where}: expected {expected}, got {value!r}")

    if kind in ("optional_int", "optional_float"):
        if value == "":
            return None
        return _convert(kind.removeprefix("optional_"), value, where, choices, cwd)
    if kind == "floats":
        if not isinstance(value, list) or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value
        ):
            fail("an array of finite numbers")
        return tuple(float(v) for v in value)
    if kind in (*NAMED_SECTIONS, "counts", "lengths"):
        if kind == "lengths" and isinstance(value, int) and not isinstance(value, bool):
            return value
        if not isinstance(value, dict) or any(not isinstance(k, str) or not k for k in value):
            fail("a table with nonempty names")
        if kind in NAMED_SECTIONS:
            return tuple((k, _build(NAMED_SECTIONS[kind], v, (where, k), cwd)) for k, v in value.items())
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in value.values()):
            fail("a table of positive integers")
        return tuple(value.items())
    if kind == "regions":
        if not isinstance(value, list):
            fail("an array of interval tables")
        regions = []
        for r in value:
            if not isinstance(r, dict) or set(r) != {"contig", "start", "end", "factor"}:
                fail("interval tables with contig, start, end, factor")
            regions.append(
                (
                    _convert("str", r["contig"], where, (), cwd),
                    _convert("int", r["start"], where, (), cwd),
                    _convert("int", r["end"], where, (), cwd),
                    _convert("float", r["factor"], where, (), cwd),
                )
            )
        return tuple(regions)
    if kind == "variants":
        if not isinstance(value, list):
            fail("an array of structural-variant tables")
        variants = []
        for r in value:
            required = {"kind", "contig", "start", "end"}
            if not isinstance(r, dict) or not required <= set(r) or set(r) - set(VARIANT_KEYS):
                fail("variant tables with kind, contig, start, end (optional target, carriers)")
            kind_val = _convert("str", r["kind"], where, VARIANT_KINDS, cwd)
            if kind_val in ("duplication", "moved") and "target" not in r:
                fail(f"{kind_val} variant requires target")
            variants.append(
                (
                    kind_val,
                    _convert("str", r["contig"], where, (), cwd),
                    _convert("int", r["start"], where, (), cwd),
                    _convert("int", r["end"], where, (), cwd),
                    _convert("int", r.get("target", 0), where, (), cwd),
                    _convert("ints", r.get("carriers", []), where, (), cwd),
                )
            )
        return tuple(variants)
    if kind == "bool":
        if not isinstance(value, bool):
            fail("true or false")
        return value
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            fail("a nonnegative integer")
        if choices and value not in choices:
            raise SettingsError(f"{where}: {value!r} is not one of {', '.join(repr(c) for c in choices)}")
        return value
    if kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            fail("a finite number")
        return float(value)
    if kind == "str":
        if not isinstance(value, str):
            fail("a string")
        if choices and value not in choices:
            raise SettingsError(f"{where}: {value!r} is not one of {', '.join(repr(c) for c in choices)}")
        return value
    if kind == "path":
        if not isinstance(value, str):
            fail("a path string")
        return None if value == "" else (cwd / Path(value).expanduser()).resolve()
    if kind == "strings":
        if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
            fail("an array of nonempty strings")
        return tuple(value)
    if kind == "ints":
        if not isinstance(value, list) or not all(
            isinstance(item, int) and not isinstance(item, bool) for item in value
        ):
            fail("an array of integers")
        return tuple(value)
    if kind == "cores":
        if value != "auto" and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            fail('"auto" or a positive integer')
        return value
    if kind == "memory":
        if value == "auto" or (isinstance(value, int) and not isinstance(value, bool) and value > 0):
            return value
        match = _MEMORY_SIZE.match(value) if isinstance(value, str) else None
        if match:
            total = float(match.group(1)) * _MEMORY_UNITS[(match.group(2) or "").upper()]
            if math.isfinite(total) and total >= 1:
                return int(total)
        fail('"auto", a positive number of bytes or a size such as "200G" (binary units K, M, G, T)')
    if kind == "seed":
        if value != "random" and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            fail('a nonnegative integer or "random"')
        return value
    raise AssertionError(kind)


def _build(cls, mapping, prefix: tuple, cwd: Path):
    where = f"[{'.'.join(prefix)}]" if prefix else "top level"
    if not isinstance(mapping, dict):
        raise SettingsError(f"{where}: expected a table")
    known = {item.name: item for item in schema_fields(cls)}
    unknown = sorted(set(mapping) - set(known))
    if unknown:
        raise SettingsError(f"{where}: unknown key(s) {', '.join(unknown)}; valid: {', '.join(known)}")
    values = {}
    for name, value in mapping.items():
        item = known[name]
        kind = item.metadata["kind"]
        if kind == "section":
            values[name] = _build(type(item.default_factory()), value, (*prefix, name), cwd)
        else:
            label = f"{where} {name}" if prefix else name
            values[name] = _convert(kind, value, label, item.metadata["choices"], cwd)
    return cls(**values)


def build_settings(mapping: dict, *, cwd: str | Path | None = None) -> Settings:
    """A typed Settings from a merged mapping (paths resolved against ``cwd``); no cross-key validation."""
    simulation = mapping.get("simulation", {})
    artefacts = simulation.get("artefacts", {}) if isinstance(simulation, dict) else {}
    if isinstance(artefacts, dict) and artefacts.get("preset") == "reference_blocks":
        mapping = _merge({"simulation": {"artefacts": {"enabled": True}}}, mapping)
    structure = simulation.get("structure", {}) if isinstance(simulation, dict) else {}
    if isinstance(structure, dict) and structure.get("preset") == "cichlid":
        mapping = _merge({"simulation": {"structure": {"enabled": True}}}, mapping)
    if isinstance(simulation, dict):
        genome = simulation.get("genome", {})
        inputs = mapping.get("input", {})
        if (
            isinstance(genome, dict)
            and genome.get("contigs")
            and isinstance(inputs, dict)
            and not inputs.get("contigs")
        ):
            mapping = _merge(mapping, {"input": {"contigs": genome["contigs"]}})
    reads = simulation.get("reads", {}) if isinstance(simulation, dict) else {}
    if isinstance(reads, dict) and reads.get("preset") in READ_PRESETS:
        text = (
            resources.files("haplotype_reconstruction.interface.settings")
            .joinpath("presets", READ_PRESETS[reads["preset"]])
            .read_text()
        )
        # Expand after all user/CLI layers have merged, so every explicit key wins,
        # including values equal to schema defaults. Resolved TOML records all values.
        mapping = _merge(tomllib.loads(text), mapping)
    settings = _build(Settings, mapping, (), Path.cwd() if cwd is None else Path(cwd))
    if settings.version != 4:
        raise SettingsError(
            f"settings version {settings.version!r} is not 4; current TOML settings require version = 4"
        )
    return settings


def load_settings(
    path: str | Path | None = None,
    *,
    preset: str | None = None,
    options: dict | None = None,
    overrides: Sequence[str] = (),
    cwd: str | Path | None = None,
    fallback_contigs: Sequence[str] | None = None,
    check_files: bool = True,
) -> Settings:
    """Resolve and validate a run configuration (see the module docstring).

    ``path``: TOML file or None; ``preset``: overrides the file's ``preset``; ``options``: {section: {key: value}}
    from command-line flags (TOML-typed values); ``overrides``: `--set` strings.
    ``fallback_contigs`` supplies an initial list only when the merged configuration has none;
    run otherwise uses its CLI contigs as a graph cut over the configured list.
    """
    user = {}
    if path is not None:
        try:
            with open(path, "rb") as handle:
                user = tomllib.load(handle)
        except (OSError, tomllib.TOMLDecodeError) as error:
            raise SettingsError(f"{path}: {error}") from None
    sets: dict[str, Any] = {}
    for text in overrides:
        name, value = parse_override(text)
        _assign(sets, name, value)
    layers = (user, options or {}, sets)
    preset_layers = (user, options or {}, {} if preset is None else {"preset": preset}, sets)
    chosen = next((layer["preset"] for layer in reversed(preset_layers) if layer.get("preset") is not None), "")
    merged = preset_mapping(chosen) if chosen else {}
    given = set()
    for layer in layers:
        merged = _merge(merged, layer)
        given |= _given_keys(layer)
    merged["preset"] = chosen
    config = build_settings(merged, cwd=cwd)
    if fallback_contigs is not None and not config.input.contigs:
        merged = _merge(merged, {"input": {"contigs": list(fallback_contigs)}})  # never mutates a caller's layer
        config = build_settings(merged, cwd=cwd)
    validate(config, given, explicit=_given_keys(options or {}) | _given_keys(sets), check_files=check_files)
    return config


def _finite(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _nonneg_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 0


def validate(
    config: Settings,
    given: Set[tuple[str, ...]] = frozenset(),
    *,
    explicit: Set[tuple[str, ...]] | None = None,
    check_files: bool = True,
) -> None:
    """Cross-key rules that need no input files (input-dependent checks run in the driver before computation).

    ``given``: key paths set by the user (not by the preset or the defaults). ``explicit``: those set by command-line
    options or overrides (default ``given``); a configuration file may be a resolved record of every key
    (settings_text), so its ``serial = false`` does not contradict a ``max_contigs`` that implies serial.
    """
    execution, inputs = config.execution, config.input
    explicit = given if explicit is None else explicit
    share = config.painting.foreign_read_share
    if not (_finite(share) and 0.0 <= share < 1.0):
        raise SettingsError("[painting] foreign_read_share must be in [0, 1)")
    if execution.cores != "auto" and (
        isinstance(execution.cores, bool) or not isinstance(execution.cores, int) or execution.cores < 1
    ):
        raise SettingsError("[execution] cores must be auto or a positive integer")
    if not _nonneg_int(execution.max_contigs):
        raise SettingsError("[execution] max_contigs must be a nonnegative integer")
    if execution.max_contigs and ("execution", "serial") in explicit and not execution.serial:
        raise SettingsError("[execution] max_contigs runs contigs serially; it cannot be combined with serial = false")
    if not _finite(execution.progress_minutes) or execution.progress_minutes < 0:
        raise SettingsError("[execution] progress_minutes must be finite and nonnegative")
    if not _finite(config.genetic_map.rate_cm_per_mb) or config.genetic_map.rate_cm_per_mb < 0:
        raise SettingsError("[genetic_map] rate_cm_per_mb must be finite and nonnegative")
    if config.serial and config.run.stop_after == "discovery":
        raise SettingsError(
            "serial contigs are painted before the next is discovered; they cannot stop after discovery"
        )
    if execution.max_contigs and config.run.stop_after not in ("", "painting"):
        raise SettingsError(
            f"[execution] max_contigs stops after painting; it cannot be combined with "
            f"[run] stop_after = {config.run.stop_after!r}"
        )
    if execution.reuse_records:
        from ..reuse import requested as reuse_requested

        reuse_requested(execution.reuse_records)
    if not inputs.contigs:
        raise SettingsError("[input] contigs is required (unless the preset lists them)")
    if len(set(inputs.contigs)) != len(inputs.contigs):
        raise SettingsError("[input] contigs must be unique")
    for contig in inputs.contigs:
        if (
            not contig
            or contig in {".", "..", "run"}
            or "/" in contig
            or "\\" in contig
            or "\x00" in contig
            or os.sep in contig
            or (os.altsep is not None and os.altsep in contig)
        ):
            raise SettingsError(
                f"[input] contigs contains invalid contig identifier {contig!r} "
                "(must be a nonempty path-component token and must not be 'run')"
            )
    if config.run.exclude_contigs:
        unknown_excluded = set(config.run.exclude_contigs) - set(inputs.contigs)
        if unknown_excluded:
            raise SettingsError(
                f"unknown excluded contigs: {', '.join(sorted(unknown_excluded))}; "
                f"configured contigs: {', '.join(inputs.contigs)}"
            )
        if set(config.run.exclude_contigs) == set(inputs.contigs):
            raise SettingsError("exclude_contigs excludes every configured contig; at least one contig must remain")
    if isinstance(inputs.source_populations, bool) or inputs.source_populations not in (1, 2):
        raise SettingsError("[input] source_populations must be 1 or 2")
    if inputs.kind == "vcf":
        if inputs.vcf is None:
            raise SettingsError('[input] kind = "vcf" needs [input] vcf (or --vcf)')
        stray = sorted(
            ".".join(key) for key in given if key[0] == "simulation" and _value(config, key) != _value(Settings(), key)
        )
        if stray:
            raise SettingsError(f'[simulation] settings need [input] kind = "simulation": {", ".join(stray)}')
    else:
        if config.simulation.source.kind == "file" and config.simulation.source.file is None:
            raise SettingsError(
                '[input] kind = "simulation" needs [simulation.source] kind = "file", file = DIR or kind = "coalescent"'
            )
        if inputs.vcf is not None:
            raise SettingsError("[input] vcf is not read by simulations; configure simulation.source")
    if inputs.kind == "simulation":
        _validate_simulation(config, check_files=check_files)


def _validate_structure(structure, contigs: tuple[str, ...]) -> None:
    """Validate SimulationStructureSection bounds and explicit variant layout without importing NumPy."""
    order_kinds = {"inversion", "reversed", "moved", "unlinked"}
    polymorphic_kinds = {"inversion", "deletion", "duplication"}

    def require(condition, message):
        if not condition:
            raise SettingsError(message)

    require(isinstance(structure.enabled, bool), "structure enabled must be a boolean")
    for name in (
        "inversion_rate",
        "small_inversion_rate_per_mb",
        "deletion_rate_per_mb",
        "duplication_rate_per_mb",
        "misorder_rate_per_mb",
    ):
        value = getattr(structure, name)
        require(_finite(value) and value >= 0, f"structure {name} must be finite and nonnegative")
    for name in (
        "small_inversion_mean_bp",
        "deletion_mean_bp",
        "duplication_mean_bp",
        "misorder_mean_bp",
        "collapsed_mean_bp",
    ):
        value = getattr(structure, name)
        require(_finite(value) and value >= 1, f"structure {name} must be a finite length of at least 1 bp")
    for name in (
        "inversion_span_lo",
        "inversion_span_hi",
        "dispersed_fraction",
        "paralog_divergence",
        "carrier_frequency",
        "collapsed_psv_share",
        "collapsed_carrier_frequency",
    ):
        value = getattr(structure, name)
        require(_finite(value) and 0 <= value <= 1, f"structure {name} must be between zero and one")
    require(
        _finite(structure.collapsed_fraction) and 0 <= structure.collapsed_fraction < 1,
        "structure collapsed_fraction must be in [0, 1)",
    )
    require(
        0 < structure.inversion_span_lo <= structure.inversion_span_hi < 1,
        "structure inversion spans need 0 < inversion_span_lo <= inversion_span_hi < 1",
    )
    contig_set = frozenset(contigs)
    by_contig: dict[str, list[tuple[str, int, int, int]]] = {}
    for variant in structure.variants:
        kind, contig, start, end, target, carriers = variant
        require(kind in VARIANT_KINDS, f"structural variant kind must be one of {', '.join(VARIANT_KINDS)}")
        require(isinstance(contig, str) and bool(contig), "structural variant contig must be a nonempty identifier")
        require(contig in contig_set, "structural variants must name simulated contigs ([input] contigs)")
        require(
            _nonneg_int(start) and _nonneg_int(end) and _nonneg_int(target),
            "structural variant start, end and target must be nonnegative integer bp coordinates",
        )
        require(start < end, "structural variant needs start < end")
        if kind in ("duplication", "moved"):
            require(
                not (start < target < end),
                "a duplication or moved segment's target must lie outside (start, end)",
            )
        if kind == "moved":
            require(target not in (start, end), "a moved segment's target must differ from its own boundaries")
        require(
            all(_nonneg_int(c) for c in carriers) and len(set(carriers)) == len(carriers),
            "structural variant carriers must be distinct nonnegative source haplotype indices",
        )
        if carriers:
            require(
                kind in polymorphic_kinds,
                "reference-misorder variants are carried by every haplotype; give no carriers",
            )
        by_contig.setdefault(contig, []).append((kind, start, end, target))
    for contig, items in by_contig.items():
        order = sorted((s, e) for k, s, e, _ in items if k in order_kinds)
        content = sorted((s, e) for k, s, e, _ in items if k not in order_kinds)
        for group, label in ((order, "inversions and misordered segments"), (content, "deletions and duplications")):
            require(
                not any(a[1] > b[0] for a, b in zip(group, group[1:], strict=False)),
                f"{contig}: structural {label} must not overlap one another",
            )
        deletions = sorted((s, e) for k, s, e, _ in items if k == "deletion")
        del_starts = [a for a, _ in deletions]
        order_starts = [a for a, _ in order]
        order_bps = sorted({p for s, e in order for p in (s, e)} | {t for k, _, _, t in items if k == "moved"})
        for k, s, e, t in items:
            if k == "duplication" and deletions:
                anchor = e - 1 if t == e else t
                idx = bisect_right(del_starts, anchor) - 1
                require(
                    not (idx >= 0 and anchor < deletions[idx][1]),
                    f"{contig}: a duplication's copy cannot lie inside a deletion",
                )
            if k == "moved" and order:
                idx = bisect_left(order_starts, t) - 1
                require(
                    not (idx >= 0 and t < order[idx][1]),
                    f"{contig}: a moved segment's target cannot lie inside an order variant",
                )
            if k not in order_kinds and order_bps:
                bp_idx = bisect_right(order_bps, s)
                require(
                    not (bp_idx < len(order_bps) and order_bps[bp_idx] < e),
                    f"{contig}: deletions and duplications must not straddle an order-variant breakpoint",
                )


def _validate_simulation(config: Settings, *, check_files: bool = True) -> None:
    """Structural generating constraints without importing numerical libraries.

    Input-dependent file panels/pedigrees are checked by the source preflight;
    typed generating records recheck their own constraints at the stage boundary.
    No seed is realised by either validation pass.
    """
    sim = config.simulation
    source, sites, genome, reads, artefacts = sim.source, sim.sites, sim.genome, sim.reads, sim.artefacts
    stocks, populations = dict(sim.stocks), dict(source.populations)

    def require(condition, message):
        if not condition:
            raise SettingsError(message)

    require(_finite(sites.spurious_fraction) and 0 <= sites.spurious_fraction < 1, "spurious_fraction must be in [0, 1)")
    require(_finite(sim.depth) and sim.depth > 0, "simulation depth must be finite and positive")
    require(
        _finite(sim.generating_rate_cm_per_mb) and sim.generating_rate_cm_per_mb >= 0,
        "generating_rate_cm_per_mb must be finite and nonnegative",
    )
    require(_finite(sim.backcross_fraction) and 0 <= sim.backcross_fraction <= 1, "backcross_fraction must be between zero and one")
    require(sim.backcross_start_cohort >= 2, "backcrosses need a generated individual and one actual parent")
    require(_finite(sim.observed_fraction) and 0 < sim.observed_fraction <= 1, "observed_fraction must be in (0, 1]")
    require(
        len(set(sim.observe_cohorts)) == len(sim.observe_cohorts) and all(c >= 1 for c in sim.observe_cohorts),
        "observe_cohorts must be unique positive cohort numbers",
    )
    if sim.pedigree is not None:
        require(not sim.founders, "explicit pedigree sets its own founder stocks; omit founders")
        require(
            not sim.backcross_fraction and not sim.observe_cohorts and sim.observed_fraction == 1,
            "an explicit pedigree sets matings and observation itself; leave observation options at defaults",
        )
    else:
        require(
            sim.cohorts and all(n >= 2 for n in sim.cohorts), "each generated cohort must have at least two individuals"
        )
        require(
            not sim.observe_cohorts or max(sim.observe_cohorts) <= len(sim.cohorts),
            "an observed cohort was not generated",
        )
        eligible = sum(n for c, n in enumerate(sim.cohorts, 1) if not sim.observe_cohorts or c in sim.observe_cohorts)
        require(
            min(eligible, int(math.floor(eligible * sim.observed_fraction + 1e-12))) >= 3,
            "observation selection retains fewer than three individuals",
        )

    require(
        not genome.contigs or genome.contigs == config.input.contigs,
        "simulation.genome.contigs and input.contigs must have the same order",
    )
    if source.kind == "file":
        require(
            not populations and not source.reference_population, "file source cannot configure coalescent populations"
        )
        require(
            not genome.contigs and not genome.length_bp and sites == type(sites)(),
            "file sources fix their sites and extent; genome and sites settings do not apply",
        )
    else:
        require(
            source.file is None and source.unknown == "refuse", "coalescent source cannot configure file or unknown"
        )
        require(bool(populations), "coalescent populations must have unique nonempty names")
        require(
            not source.reference_population or source.reference_population in populations,
            "unknown source reference_population",
        )
        require(sum(not p.parent for p in populations.values()) == 1, "population tree requires exactly one root")
        for name, pop in populations.items():
            require(_finite(pop.size) and pop.size > 0, "population sizes must be finite positive diploid individuals")
            if pop.parent:
                require(pop.parent in populations, "unknown source population parent")
                require(
                    pop.split_generations is not None and _finite(pop.split_generations) and pop.split_generations >= 0,
                    "each non-root population needs finite nonnegative split_generations",
                )
                parent = populations[pop.parent]
                if parent.parent:
                    require(
                        parent.split_generations is not None and pop.split_generations <= parent.split_generations,
                        "child split must not exceed parent split",
                    )
            else:
                require(pop.split_generations is None, "the root population has no split_generations")
            visited = set()
            current = name
            while current:
                require(current not in visited, "population tree contains a cycle")
                require(current in populations, "unknown source population parent")
                visited.add(current)
                current = populations[current].parent
        require(
            bool(stocks) and all(stock.population in populations for stock in stocks.values()),
            "coalescent stocks must name known source populations",
        )
        if isinstance(genome.length_bp, int):
            lengths = [genome.length_bp]
        else:
            lengths_by_name = dict(genome.length_bp)
            require(
                set(lengths_by_name) == set(config.input.contigs),
                "genome length_bp must name exactly the configured contigs",
            )
            lengths = list(lengths_by_name.values())
        require(all(length >= 1 for length in lengths), "genome length_bp must be a positive integer")
        require(
            sum(v is not None for v in (sites.count, sites.per_mb, sites.positions)) == 1,
            "exactly one of count, per_mb or positions is required",
        )
        if sites.count is not None:
            require(
                1 <= sites.count <= min(lengths), "count must be positive and cannot exceed integer genome positions"
            )
        if sites.per_mb is not None:
            require(
                _finite(sites.per_mb) and 0 < sites.per_mb < 1e6,
                "per_mb target must be positive and below integer genome capacity",
            )
        require(
            len(sites.sigmas) == 5 and all(_finite(v) and v >= 0 for v in sites.sigmas),
            "profile sigmas must be five finite nonnegative log-intensity standard deviations",
        )
        require(_finite(sites.masked_fraction) and 0 <= sites.masked_fraction < 1, "masked_fraction must be in [0, 1)")
        require(
            _finite(sites.masked_mean_bp) and sites.masked_mean_bp >= 1.0,
            "masked_mean_bp must be finite and at least 1 bp",
        )
        if sites.positions is not None:
            require(sites.profile == "none", "positions requires profile = none")
            if check_files:
                try:
                    positions = [int(v) for v in sites.positions.read_text().split()]
                except (OSError, ValueError) as error:
                    raise SettingsError(f"cannot read integer site positions: {error}") from error
                require(bool(positions), "site positions file must contain at least one integer bp position")
                require(
                    all(1 <= value <= min(lengths) for value in positions),
                    "site positions must lie in the generated genome extent",
                )
                require(
                    all(a < b for a, b in zip(positions, positions[1:], strict=False)),
                    "positions must be sorted unique integer bp values",
                )

    for name, stock in stocks.items():
        require(
            stock.founders >= 2 and stock.size >= 2, f"stock {name}: founders and size must be at least two individuals"
        )
    if sim.pedigree is None and stocks:
        requests = dict(sim.founders)
        require(
            bool(requests) and set(requests) <= set(stocks),
            "random cohorts require founders = {STOCK = positive integer} for known stocks",
        )
        require(sum(requests.values()) >= 2, "the cross requires at least two founder individuals")
        for name, count in requests.items():
            stock = stocks[name]
            available = stock.size if stock.generations else stock.founders
            require(count <= available, f"stock {name}: requested {count} individuals, available {available}")
    elif not stocks:
        require(not sim.founders, "founders requires configured stocks")

    validate_read_model(reads)
    validate_artefact_model(artefacts)
    with_reads = bool(reads.long_read_mean_bp or reads.read_length_bp)
    require(not (with_reads and artefacts.enabled and artefacts.balance_dispersion), generating.BALANCE_WITH_READS)
    _validate_structure(sim.structure, config.input.contigs)


def _value(config, path):
    value = config
    for part in path:
        value = getattr(value, part, None)
    return value


def default_output(config: Settings) -> Path:
    """work/runs/<preset or input kind>[_seed<seed>] under the working directory."""
    name = config.preset or config.input.kind
    if config.input.kind == "simulation":
        name += f"_seed{config.simulation.seed}"
    return (Path.cwd() / "work" / "runs" / name).resolve()


def _toml_value(value) -> str:
    if value is None:
        return '""'
    if isinstance(value, dict):
        return "{ " + ", ".join(_toml_value(str(k)) + " = " + _toml_value(v) for k, v in value.items()) + " }"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        text = repr(value)
        return text if any(c in text for c in ".e") else text + ".0"
    if isinstance(value, str):
        # TOML requires Unicode scalars, whereas ASCII-only JSON encodes
        # supplementary characters as surrogate pairs. DEL must stay escaped.
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise TypeError(f"no TOML form for {type(value).__name__}")


def settings_text(config: Settings) -> str:
    """The complete resolved configuration as TOML (loadable again by load_settings)."""
    plain = to_dict(config)
    lines = [f"version = {plain['version']}", f"preset = {_toml_value(plain['preset'])}"]

    def emit(name, section, values):
        lines.extend(("", f"[{name}]"))
        nested = []
        for item in schema_fields(type(section)):
            if item.metadata["kind"] == "section":
                nested.append((f"{name}.{item.name}", getattr(section, item.name), values[item.name]))
            else:
                lines.append(f"{item.name} = {_toml_value(values[item.name])}")
        for sub, sub_section, sub_values in nested:
            emit(sub, sub_section, sub_values)

    for item in schema_fields(Settings):
        if item.metadata["kind"] == "section":
            emit(item.name, getattr(config, item.name), plain[item.name])
    return "\n".join(lines) + "\n"


def write_settings(config: Settings, path: str | Path) -> Path:
    """Write the resolved configuration atomically; return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as temporary:
        temporary.write_text(settings_text(config), encoding="utf-8")
    return path


__all__ = [
    "SettingsError",
    "PRESETS",
    "preset_mapping",
    "parse_override",
    "build_settings",
    "load_settings",
    "validate",
    "default_output",
    "settings_text",
    "write_settings",
]
