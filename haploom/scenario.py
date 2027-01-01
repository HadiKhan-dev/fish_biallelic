"""Load an experiment without drawing any material or reading hidden truth."""

import json
import math
from numbers import Integral
from pathlib import Path

from .resources import parse_memory

_SECTIONS = {
    "simulation", "execution", "input", "run", "quality", "genetic_map",
    "discovery", "assembly", "painting", "family_phase", "recombination", "export",
}
_SCHEMA_VERSION = 4  # The input schema used by the repository's synthetic designs.
RUN_STOPS = ("init", "evidence", "quality", "relatedness", "discovery", "assembly")
INFERENCE_TABLES = (
    ("genetic_map", "file", "genetic_map.tsv"),
    ("family_phase", "protected_intervals", "protected_intervals.tsv"),
    ("recombination", "order_breakpoints", "order_breakpoints.tsv"),
)
_VALID_READ_CLASSES = (1, 3, 5, 7, 9)
DEFAULT_FEEDBACK_ROUNDS = 2
DEFAULT_DISCOVERY_CM = 0.25


def discovery_morgans(target_cm):
    """Convert the public discovery target once at the numerical boundary."""
    if type(target_cm) not in (int, float) or not 0. < target_cm / 100. < math.inf:
        raise ValueError("discovery.target_cm must be a finite positive number of centimorgans")
    return target_cm / 100.


def discovery_target(settings):
    """One choice shared by the strict pilot and the fitted chromosome."""
    return settings.get("discovery", {}).get("target_cm", DEFAULT_DISCOVERY_CM)


def _normalize_feedback_rounds(value):
    """Validate and canonicalize feedback_rounds without importing numerical modules."""
    if isinstance(value, bool):
        raise ValueError(f"feedback_rounds must be 0, 1, 2, or 'auto', got {value!r}")
    if isinstance(value, int):
        if value in (0, 1, 2):
            return int(value)
        raise ValueError(f"feedback_rounds must be 0, 1, 2, or 'auto', got {value!r}")
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "auto":
            return DEFAULT_FEEDBACK_ROUNDS
        if text in ("0", "1", "2"):
            return int(text)
    raise ValueError(f"feedback_rounds must be 0, 1, 2, or 'auto', got {value!r}")


def _normalize_read_classes(value):
    """Validate assembly.read_classes without importing numerical modules."""
    if isinstance(value, bool) or not isinstance(value, int) or value not in _VALID_READ_CLASSES:
        raise ValueError(f"read_classes must be one of {_VALID_READ_CLASSES}, got {value!r}")
    return int(value)


def _input_path(directory, value):
    if not isinstance(value, str) or not value:
        raise ValueError("expected a nonempty input path")
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path.resolve())
    local = (directory / path).resolve()
    working = path.resolve()
    if working != local and working.exists():
        if local.exists() and not local.samefile(working):
            raise ValueError(f"ambiguous input {value!r} in working and settings directories, use an absolute path")
        return str(working)
    return str(local)


def validate_controls(settings):
    """Normalize a fresh TOML mapping before applying invocation overrides.

    A portable inference package clears transient paths and stops with
    empty strings. Empty reuse preserves the recorded choice. An empty
    exclusion list explicitly restores all chromosomes.
    """
    version = settings.pop("version", _SCHEMA_VERSION)
    if type(version) is not int or version != _SCHEMA_VERSION:
        raise ValueError(f"expected settings version = {_SCHEMA_VERSION}")
    if settings.pop("preset", "") != "":
        raise ValueError("set generating presets under simulation.reads, simulation.artefacts or simulation.structure")
    unknown = settings.keys() - _SECTIONS
    if unknown or any(not isinstance(section, dict) for section in settings.values()):
        raise ValueError(f"expected run settings tables, unknown keys {sorted(unknown)}")
    for section, keys in (
        ("input", "kind vcf contigs source_populations"),
        ("run", "output checkpoints exclude_contigs stop_after"),
        ("execution", "cores memory_limit contig_lanes scratch profile progress_minutes reuse_records"),
        ("discovery", "target_cm"),
        ("assembly", "read_classes feedback_rounds"),
    ):
        extra = settings.get(section, {}).keys() - keys.split()
        if extra:
            raise ValueError(f"unsupported {section} settings {sorted(extra)}")

    run = settings.get("run", {})
    execution = settings.get("execution", {})
    for section, key in ((run, "output"), (run, "checkpoints"), (execution, "scratch")):
        if key in section:
            path = section[key]
            if not isinstance(path, str):
                raise ValueError(f"expected a path string for {key}")
            if path:
                section[key] = str(Path(path).expanduser().resolve())
            else:
                del section[key]
    for section, key in ((run, "exclude_contigs"), (execution, "reuse_records")):
        names = section.get(key, [])
        if not isinstance(names, list) or not all(isinstance(name, str) and name for name in names):
            raise ValueError(f"expected a list of nonempty strings for {key}")
    if execution.get("reuse_records") == []:
        del execution["reuse_records"]
    if run.get("stop_after") == "":
        del run["stop_after"]
    if "stop_after" in run and run["stop_after"] not in RUN_STOPS:
        raise ValueError(f"run.stop_after must be one of {RUN_STOPS}")
    if "profile" in execution and not isinstance(execution["profile"], bool):
        raise ValueError("execution.profile must be true or false")
    if "progress_minutes" in execution:
        minutes = execution["progress_minutes"]
        if type(minutes) not in (int, float) or not 0 <= minutes < math.inf:
            raise ValueError("execution.progress_minutes must be finite and nonnegative")

    for key in ("cores", "memory_limit", "contig_lanes"):
        if key not in execution:
            continue
        value = execution[key]
        if value == "auto":
            del execution[key]
            continue
        if key == "memory_limit":
            value = parse_memory(value)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"expected positive execution.{key} or auto")
        execution[key] = value

    discovery_morgans(discovery_target(settings))
    assembly = settings.get("assembly", {})
    if assembly:
        if "read_classes" in assembly:
            assembly["read_classes"] = _normalize_read_classes(assembly["read_classes"])
        if "feedback_rounds" in assembly:
            assembly["feedback_rounds"] = _normalize_feedback_rounds(assembly["feedback_rounds"])


def _toml(path):
    # The standalone JSON examples also import the parser on Python 3.10.
    import tomllib

    return tomllib.loads(path.read_text(encoding="utf-8-sig"))


def read_inference(directory):
    """Read only the portable analysis inputs, resolving paths after relocation."""
    root = Path(directory).resolve()
    sections = _toml(root / "inference.toml")
    sections["input"]["vcf"] = str(root / sections["input"]["vcf"])
    for name, key, _ in INFERENCE_TABLES:
        source = sections.get(name, {}).get(key)
        if isinstance(source, dict):
            sections[name][key] = {contig: str(root / file) for contig, file in source.items()}
        elif source == "":
            # An unset optional path uses TOML's empty string. In memory
            # load_map(None, ...) selects the declared fallback throughout.
            sections[name][key] = None
        elif source:
            sections[name][key] = str(root / source)
    return sections


def read_scenario(path):
    """Read a simulation design for Experiment and write_inference."""
    settings = read_run_config(path)
    if settings["input"]["kind"] != "simulation":
        raise ValueError("expected input.kind = simulation without input.vcf")
    return settings


def read_run_config(path):
    """Load a TOML file or portable directory without opening observations.

    A portable directory owns all its inputs, even after relocation.

    Existing inputs relative to the caller's working directory support
    repository examples. Otherwise resolve beside the TOML. If both paths
    exist and identify different inputs, supply an absolute path. The
    execution memory_limit is returned in bytes, with binary K/M/G/T
    suffixes accepted on input. For VCF input, omission of input.contigs
    means header order. Resolve that axis under the run's resource grant.
    """
    path = Path(path).expanduser().resolve()
    settings = read_inference(path) if path.is_dir() else _toml(path)
    validate_controls(settings)
    inputs = settings.setdefault("input", {})
    sim = settings.get("simulation", {})
    if inputs.setdefault("kind", "simulation") == "vcf":
        if "simulation" in settings:
            raise ValueError("VCF input cannot include simulation settings")
        inputs["vcf"] = _input_path(path.parent, inputs.get("vcf"))
        if "contigs" in inputs:
            names = inputs["contigs"]
            if (not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names)
                    or len(names) != len(set(names))):
                raise ValueError("supply distinct nonempty names in input.contigs")
        source = sites = {}
    else:
        if inputs["kind"] != "simulation" or inputs.get("vcf"):
            raise ValueError("expected input.kind = simulation without input.vcf, or input.kind = vcf")
        if "simulation" not in settings:
            raise ValueError("supply a simulation section")
        genome, source, sites = (sim.get(key, {}) for key in ("genome", "source", "sites"))
        if not all(isinstance(table, dict) for table in (genome, source, sites)):
            raise ValueError("simulation genome, source and sites must be tables")
        names = inputs.setdefault("contigs", genome.get("contigs"))
        if not isinstance(names, list) or not names or names != genome.get("contigs", names):
            raise ValueError("supply matching ordered contigs in input or simulation.genome")
        if "file" in source:
            source.setdefault("kind", "file")
    for section, key in (
        (source, "file"), (sites, "positions"), (sim, "pedigree"), (sim, "generating_map"),
        *((settings.get(name, {}), key) for name, key, _ in INFERENCE_TABLES),
    ):
        if key not in section or (key == "positions" and isinstance(section[key], list)):
            continue
        value = section[key]
        if value in ("", None):
            del section[key]
        elif isinstance(value, dict) and (key == "generating_map" or section is settings.get("genetic_map")):
            section[key] = {name: _input_path(path.parent, file) for name, file in value.items()}
        else:
            section[key] = _input_path(path.parent, value)
    return settings


def write_example(directory, *, seed=400, contigs=2, sites=1000, length_bp=1_000_000):
    """Write a standalone paired-read simulation.toml into a new or empty directory."""
    for key, value in (("seed", seed), ("contigs", contigs), ("sites", sites), ("length_bp", length_bp)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < (0 if key == "seed" else 1):
            raise ValueError(f"invalid integer {key}")
    if sites > length_bp or length_bp > 2**31 - 1:
        raise ValueError("site count and chromosome bounds must fit the signed 32-bit BCF extent")
    root = Path(directory).expanduser().resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("example directory must be new or empty")
    names = json.dumps(["x", "y"][:contigs] + [f"chr{i}" for i in range(3, contigs + 1)])
    text = f"""# Three diploid founders and three successive cohorts at mean depth 5.
# Run with bin/haploom simulate CONFIG.toml --output NEW_DIR
# Use this file as CONFIG.toml and choose a new output directory.

[input]
kind = "simulation"
contigs = {names}

[execution]
cores = 2
memory_limit = 2_147_483_648  # bytes, 2 GiB

[simulation]
seed = {seed}
depth = 5.0
cohorts = [20, 30, 30]
founders = {{ base = 3 }}

[simulation.genome]
contigs = {names}
length_bp = {length_bp}

[simulation.sites]
count = {sites}  # distinct markers on each contig

[simulation.source]
kind = "coalescent"
reference_population = "ancestral"

[simulation.source.populations.ancestral]
size = 500.0  # diploid effective population size

[simulation.stocks.base]
population = "ancestral"
founders = 3
size = 3
generations = 0

[simulation.reads]
read_length_bp = 150  # length of each mate in a paired fragment
fragment_mean_bp = 375.0
fragment_sd_bp = 150.0
error_rate = 0.01
"""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "simulation.toml"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)
    return path
