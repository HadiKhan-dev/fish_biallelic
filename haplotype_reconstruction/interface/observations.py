"""Command functions for frozen observations and explicit truth-sidecar evaluation.

CLI registration is owned by the application integrator. These functions can also
be called directly with resolved Settings or a configuration filename.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from ..core.errors import InputError, SettingsError


def inference_configuration(settings, output):
    """Expand the simulation's effective inference choices: every setting outside [simulation].

    Auto filters are resolved for the simulation source before switching the input
    kind. External inference maps/intervals are copied into the frozen package.
    Returns rendered TOML and the files the output writer must copy.
    """
    from .settings.load import _toml_value
    from .settings.schema import ExecutionSection, to_dict

    output = Path(output).expanduser().resolve()
    mapping = to_dict(settings)
    sections = {section: dict(values) for section, values in mapping.items() if isinstance(values, dict)}
    sections.pop("simulation")
    sections["input"].update(kind="vcf", vcf=str(output / "observations.bcf"))
    sections["run"].update(output="", checkpoints="", stop_after="")
    # Strip transient machine/execution limits (--cores, memory_limit, scratch, etc.) from hash-bound inference.toml.
    sections["execution"] = to_dict(ExecutionSection())
    for key in ("site_filter", "sample_filter"):
        if sections["quality"][key] == "auto":
            sections["quality"][key] = "off"
    copies = {}
    for section, key, filename in (
        ("genetic_map", "file", "genetic_map.tsv"),
        ("family_phase", "protected_intervals", "protected_intervals.tsv"),
        ("recombination", "order_breakpoints", "order_breakpoints.tsv"),
    ):
        source = getattr(getattr(settings, section), key)
        if source is not None:
            copies[filename] = Path(source)
            sections[section][key] = str(output / filename)
    lines = [
        "version = 4",
        'preset = ""',
        "# After moving, use --set input.vcf=PATH/observations.bcf; paths resolve against the working directory.",
    ]
    for section, values in sections.items():
        lines.extend(("", f"[{section}]"))
        lines.extend(f"{key} = {_toml_value(value)}" for key, value in values.items())
    return "\n".join(lines) + "\n", copies


def write_observations(config, output):
    """Materialise one simulation configuration and publish its frozen package."""
    from .. import __version__
    from ..engine.runtime import start_run
    from .run import memory_limit, resolve_cores
    from .settings.load import load_settings, validate
    from .settings.schema import Settings

    settings = config if isinstance(config, Settings) else load_settings(config)
    validate(settings)
    if settings.input.kind != "simulation":
        raise InputError("writing observations requires a simulation configuration")
    output = Path(output).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise InputError("observation output directory must be new or empty")
    text, files = inference_configuration(settings, output)
    cores = resolve_cores(settings)
    # Configure the numerical runtime before importing NumPy/Numba-bearing simulation or store modules.
    start_run(
        cores,
        preload=("haplotype_reconstruction.stages.inputs.simulation",),
        profile=settings.execution.profile,
        memory_limit=memory_limit(settings),
    )
    from ..outputs.observations import ObservationContig, write_package
    from ..stages.configure import simulation
    from ..stages.inputs.simulation import SimulationSource, load_truth
    from ..store.store import CheckpointStore

    parameters = simulation(settings)
    source = SimulationSource(parameters)
    if parameters.design.pedigree is not None and len(source.sample_ids()) < 3:
        raise InputError("observation package requires at least three uniquely named observed samples")
    with tempfile.TemporaryDirectory(prefix="observation-simulation-") as temporary:
        store = CheckpointStore(Path(temporary) / "checkpoints", nthreads=cores)
        manifest = source.materialise(store, cores=cores)

        def load_contig(contig):
            reads = source.reads(contig)
            truth = load_truth(store.contig(contig), source.payload_identity(contig))
            length = (
                parameters.contig_length(contig)
                if parameters.source.kind == "coalescent"
                else int(reads.positions[-1])
                if len(reads.positions)
                else 0
            )
            return ObservationContig(reads, truth, length)

        return write_package(
            output,
            manifest,
            load_contig,
            text,
            generator=dict(version=__version__, truth_schema=2),
            settings_files=files,
            threads=cores,
        )


def evaluate_with_truth(run, truth_dir, *, output=None, stages=("available",), contigs=None, cores: int = 1):
    """Score a VCF-route run of this release with bound truth, through its checked Results.

    Reports go to RUN/evaluation unless an explicit output is given. Truth never
    enters an inference call.
    """
    from ..core.errors import ResourceError
    from ..engine.runtime import affinity_cpus, configure_worker, start_run
    from ..results.paths import RunPaths
    from ..store.identity import fix_installed_sources

    if isinstance(cores, bool) or not isinstance(cores, int) or cores < 1:
        raise SettingsError("evaluate_with_truth cores must be a positive integer")
    available = affinity_cpus()
    if cores > available:
        raise ResourceError(f"evaluate_with_truth cores = {cores} exceeds the CPU affinity ({available})")
    configure_worker(cores)
    fix_installed_sources()
    checkpoints = run.checkpoints if hasattr(run, "checkpoints") else RunPaths.from_directory(run).checkpoints
    from . import reuse

    reused = tuple(reuse.install(checkpoints, None, "read"))
    preload = ("haplotype_reconstruction.evaluation.tasks",)
    if cores > 1:
        hooks = (
            (("haplotype_reconstruction.interface.reuse:worker_install", (str(checkpoints), reused)),)
            if reused
            else ()
        )
        start_run(cores, preload=preload, worker_hooks=hooks)
    # Defer NumPy/Numba-bearing evaluation imports until after the numerical runtime is configured.
    from ..evaluation.evaluate import collect, write_evaluation
    from ..evaluation.tasks import evaluate_task, plan_evaluation
    from ..results.products import RunProducts

    reader = RunProducts(run)
    report, tasks, evaluation_reader = plan_evaluation(reader, truth=truth_dir, stages=stages, contigs=contigs)
    if cores > 1 and len(tasks) > 1:
        from ..engine.graph import ResourceRequest, Task, TaskKey, run_graph

        declarations = tuple(
            Task(
                TaskKey("evaluation", "contig", task.contig),
                evaluate_task,
                args=(task, evaluation_reader),
                resources=ResourceRequest(
                    working_set_bytes=task.working_set_bytes(
                        evaluation_reader.truth_sidecar.decoded_bytes(task.contig),
                        [reader.record_bytes(task.contig, stage) for stage in task.product_names()],
                    )
                ),
            )
            for task in tasks
        )
        result = run_graph(
            declarations,
            cores=min(cores, len(tasks)),
            in_process=False,
            preload=preload,
        )
        evaluated = [result[task.key] for task in declarations]
    else:
        evaluated = [evaluate_task(task, evaluation_reader) for task in tasks]
    components, matches = collect(report, [result.parts() for result in evaluated])
    from ..contracts.contigs import AnalysisContigs
    from ..stages.analysis import output_directory

    analysis = AnalysisContigs.from_manifest(reader.manifest)
    if analysis.excluded:
        report["analysis"] = analysis.document()
    target = (
        Path(output).expanduser().resolve()
        if output is not None
        else output_directory(reader.root, analysis) / "evaluation"
    )
    write_evaluation(target, report, components, matches)
    return report
