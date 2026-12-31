"""Command-line access to Haploom calculations."""

import argparse
import json
import os
import sys
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import __version__, transmission


def _json_float(token):
    """Keep positive support distinct from an intentional zero in the input."""
    value = float(token)
    if value == 0 and not Decimal(token).is_zero():
        raise ValueError("nonzero JSON number too small for binary64, rescale relative weights")
    return value


def _unique_fields(pairs):
    """Duplicate founder IDs would silently replace a whole diploid genome."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field or founder identifier")
    return result


def _check_numeric(value):
    """Reject quoted numbers before array conversion can silently coerce them."""
    if isinstance(value, list):
        for entry in value:
            _check_numeric(entry)
    elif type(value) not in (int, float):
        raise ValueError("expected JSON numbers in numeric arrays")


def _log_likelihood(matrix):
    import numpy as np

    likelihood = np.asarray(matrix, dtype=np.float64)
    if not np.all(np.isfinite(likelihood)) or np.any(likelihood < 0):
        raise ValueError("likelihoods must be finite and nonnegative")
    with np.errstate(divide="ignore"):
        return np.log(likelihood)


def _calculate(command, data):
    if command == "paint":
        from .ancestry import paint

        log_likelihoods = _log_likelihood(data.pop("likelihoods"))
        return vars(paint(log_likelihoods=log_likelihoods, **data))
    if command == "score":
        from .scoring import score_diploids

        return asdict(score_diploids(**data))
    if command == "parents":
        from .parents import parent_support

        likelihood = _log_likelihood(data.pop("likelihood"))
        support = parent_support(likelihood, **data)
        return {key: array.tolist() for key, array in vars(support).items()}
    if command == "continuity":
        from .continuity import compare_paths

        blocks = [_log_likelihood(matrix) for matrix in data.pop("likelihoods")]
        return asdict(compare_paths(blocks, **data))
    return asdict(transmission(**data))


def _inspect(args):
    """Keep one summary per contig and publish only after validation at EOF."""
    import numpy as np

    from .genetic_map import load_map
    from .observation_report import add_summary, gap_totals, pair_flags, summary
    from .variants import read_variants

    working = load_map(args.map_file, fallback_cm_per_mb=args.fallback_cm_per_mb)
    summaries, drops = {}, {}
    for block in read_variants(args.input, genetic_map=working, contigs=args.contigs, drops=drops,
                               indexed=args.indexed):
        if block.previous_bp is None:
            samples = block.samples
            row = summaries[block.contig] = summary()
        ref, alt = block.ad[..., 0], block.ad[..., 1]
        row["sites"] += len(block.positions_bp)
        pairs = tuple(int(np.count_nonzero(flags)) for flags in pair_flags(ref, alt))
        gaps = gap_totals(block.intervals_morgans, block.fallback_bp)
        add_summary(row, block.contig, pairs, gaps)
        del block, ref, alt
    return dict(samples=samples, contigs=summaries, dropped={key: vars(row) for key, row in drops.items()})


def _simulate(args, data):
    from .simulation import _rows, simulate_cross

    if args.pedigree is not None:
        from .pedigree import read_pedigree

        table = read_pedigree(args.pedigree)
        data.update(table.design(data["founders"], data.pop("depth")))
    from .kernels import control_tasks, prepare
    from .resources import NodeBudget

    if "cohorts" not in data:
        _rows(data["observed"], "observed")
        _rows(data["offspring"], "offspring")
    tasks = control_tasks(data)
    if tasks:
        prepare(tasks, NodeBudget.application(1))
    observations, truth = simulate_cross(**data)
    if args.variants is not None and args.variants.resolve() == args.truth.resolve():
        raise ValueError("choose distinct paths for public variants and hidden truth")
    if os.path.lexists(args.truth):
        raise FileExistsError(f"truth file already exists: {args.truth}")
    if args.variants is not None and os.path.lexists(args.variants):
        raise FileExistsError(f"variant file already exists: {args.variants}")
    # Stage the truth before writing public data. Each link is exclusive.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.truth.parent) as stage:
        json.dump(vars(truth), stage, default=lambda a: a.tolist(), allow_nan=False)
        stage.write("\n")
        stage.flush()
        if args.variants is not None:
            from .variants import write_variants

            write_variants(args.variants, observations)
        os.link(stage.name, args.truth)
    return vars(observations) if args.variants is None else None


def _score_package(args, data):
    import numpy as np

    from .simulation import Observations
    from .simulator import VerifiedSimulation
    from .validation import score_observations

    if not isinstance(data["samples"], list) or not all(isinstance(x, str) for x in data["samples"]):
        raise ValueError("expected a list of sample IDs")
    for key in ("ad", "positions_bp"):
        _check_numeric(data[key])
    obs = Observations(data.pop("contig"), tuple(data.pop("samples")),
                       np.asarray(data.pop("positions_bp")), np.asarray(data.pop("ad")))
    return asdict(score_observations(obs, VerifiedSimulation(args.simulation),
                                    target=args.target or "biological", **data))


def _experiment(args):
    if args.command == "example":
        from .scenario import write_example

        path = write_example(args.directory, seed=args.seed, contigs=args.contigs,
                             sites=args.sites, length_bp=args.length_bp)
        return {"configuration": str(path)}

    from .simulator import copy_simulation, simulate_to_directory, simulation_status

    if args.command == "simulation-status":
        return simulation_status(args.directory)
    if args.command == "copy-simulation":
        root = copy_simulation(args.source, args.output)
    else:
        if args.variants or args.pedigree:
            raise ValueError("use the simulation TOML for pedigree input and --output for all products")
        root = simulate_to_directory(args.input, args.output, replicate=args.replicate, cpus=args.cores,
                                     memory_bytes=args.memory_bytes, resume=args.resume, reuse=args.reuse,
                                     timeout_s=600 if args.timeout_s is None else args.timeout_s)
    return {**simulation_status(root), "directory": str(root)}


class _Names(argparse.Action):
    """Collect batches or repeated --contigs=NAME values in input order."""

    def __call__(self, parser, namespace, values, option_string=None):
        result = getattr(namespace, self.dest)
        if result is None:
            result = []
            setattr(namespace, self.dest, result)
        result.extend(values)


def _run_commands(commands):
    from .scenario import RUN_STOPS as run_stops

    for command, help_text in (
        ("init", "Initialize a variant file, native simulation or frozen experiment."),
        ("run", "Initialize or resume through evidence, quality, relatedness, discovery or assembly."),
        ("evidence", "Recover the selected observation checkpoints of an initialized run."),
        ("quality", "Fit or recover quality-controlled evidence from committed observations."),
        ("relatedness", "Infer families and a working map with an optional outlier estimate."),
        ("discovery", "Infer local founder panels on selected chromosomes."),
        ("assembly", "Assemble selected chromosomes. Subsets publish separately. Use report to gather."),
        ("evaluate", "Score completed founder panels against bound simulation truth."),
        ("report", "Rebuild available depth, QC, family, discovery and assembly tables without fitting."),
        ("status", "Show the last recorded attempt and the available chromosome products."),
        ("copy", "Copy a run through the selected stage with its required inputs."),
        ("prepare", "Build or reuse the requested numerical kernels."),
    ):
        task = commands.add_parser(command, help=help_text)
        task.set_defaults(managed=True)
        if command != "prepare":
            task.add_argument("source", type=Path)
        if command in ("run", "init", "copy", "report", "evaluate", "assembly"):
            task.add_argument("--output", type=Path, required=command not in ("run", "init", "assembly"))
        if command != "status":
            task.add_argument("--cores", type=lambda x: x if x == "auto" else int(x))
            task.add_argument("--memory-limit", help="total bytes or a binary size, such as 4GiB")
        if command in ("run", "init", "evidence", "assembly"):
            task.add_argument("--scratch", type=Path, help="directory for temporary mapped chromosome buffers")
            task.add_argument("--progress-minutes", type=float)
        if command in ("run", "init", "evidence"):
            task.add_argument("--checkpoints", type=Path)
            task.add_argument("--exclude", action=_Names, nargs="*", help="analysis exclusions, empty to restore all")
        if command in ("run", "init", "evidence", "quality", "relatedness", "discovery", "assembly"):
            task.add_argument("--profile", action=argparse.BooleanOptionalAction, default=None)
            task.add_argument("--lanes", type=int, help="maximum open chromosome writers")
            task.add_argument("--timeout-s", type=float, default=600)
        if command in ("run", "evidence", "quality", "discovery", "assembly", "report", "status", "copy", "evaluate"):
            task.add_argument("--contigs", action=_Names, nargs="+", required=command == "evidence")
        if command in ("run", "init", "evidence", "report", "quality", "relatedness", "discovery", "assembly"):
            task.add_argument("--reuse-records", nargs="+", help="equivalent stages, all or none")
        if command == "run":
            task.add_argument("--stop-after", choices=run_stops)
        if command in ("run", "relatedness", "discovery", "assembly"):
            task.add_argument("--outlier-rate", type=float,
                              help="supply a genotype outlier probability instead of estimating it")
        if command in ("run", "assembly"):
            task.add_argument("--feedback-rounds", choices=("auto", "0", "1", "2"),
                              help="assembly cavity-feedback rounds (auto, 0, 1 or 2)")
        elif command == "evaluate":
            task.add_argument("--truth", type=Path, help="matching complete simulation package")
            task.add_argument("--stages", nargs="+",
                              choices=("all", "available", "initial", "selected", "assembly", "assembly_released"))
        elif command == "copy":
            task.add_argument("--through", choices=run_stops)
        elif command == "report":
            task.add_argument("--stage", choices=run_stops[1:], help="render only this product")
        elif command == "status":
            task.add_argument("--checkpoints", type=Path)
            task.add_argument("--json", action="store_true")
        elif command == "prepare":
            task.add_argument("tasks", nargs="*")
            task.add_argument("--manifest", type=Path, help="read a previous preparation report")


def _managed(args):
    from . import runs
    from .resources import NodeBudget

    command = args.command
    options = {k: v for k, v in vars(args).items() if k not in ("command", "managed")}
    if command == "status":
        result = runs.status(args.source, contigs=args.contigs, checkpoints=args.checkpoints)
        if args.json:
            return result
        sys.stdout.write(f"Run {result['state']} (stage {result.get('stage', 'init')})\n")
        for name, row in result.get("contigs", {}).items():
            sys.stdout.write(f"{name} {row['state']} {row.get('sites', 'unknown')} sites {row.get('error', '')}\n")
        if result.get("assessed"):
            sys.stdout.write(f"Saved QC for {len(result['assessed'])} contigs\n")
        for name, qc in result.get("quality", {}).items():
            if qc["state"] == "error":
                sys.stdout.write(f"QC {name} error {qc['error']}\n")
        if result.get("family_checkpoint"):
            family = result["relatedness"]
            sys.stdout.write(f"Family checkpoint {family['state']} {family.get('error', '')}\n")
        for name, row in result.get("discovery", {}).items():
            if row["state"] != "missing":
                sys.stdout.write(f"Discovery {name} {row['state']} {row.get('error', '')}\n")
        for name, row in result.get("assembly", {}).items():
            if row["state"] != "missing":
                progress = f", {row['progress_bytes']} bytes of saved progress" if row.get("progress_bytes") else ""
                sys.stdout.write(f"Assembly {name} {row['state']}{progress} {row.get('error', '')}\n")
        if recent := result.get("latest"):
            sys.stdout.write(f"Last recorded invocation {recent['command']} {recent['state']} {recent['updated']}\n")
        return None
    if command in ("prepare", "report", "copy", "evaluate"):
        budget = NodeBudget.application(args.cores, args.memory_limit)
        if command == "evaluate":
            from .evaluation import evaluate

            result = evaluate(args.source, args.output, truth=args.truth, stages=args.stages,
                              contigs=args.contigs, budget=budget)
            return dict(directory=str(args.output), **result)
        if command == "copy":
            return runs.copy_run(args.source, args.output, through=args.through, contigs=args.contigs, budget=budget)
        if command == "report":
            return runs.report(args.source, args.output, budget=budget, contigs=args.contigs,
                               reuse_records=args.reuse_records, stage=args.stage)
        from .kernels import prepare

        manifest = json.loads(args.manifest.read_text()) if args.manifest else None
        if args.manifest and not (isinstance(manifest, dict) and isinstance(manifest.get("overloads"), list)
                                  and all(isinstance(row, dict) for row in manifest["overloads"])):
            raise ValueError("invalid kernel manifest format")
        tasks = args.tasks if args.tasks or args.manifest else ["all"]
        return prepare(tasks, budget, manifest=manifest)
    if command != "run":
        options["stop_after"] = command
    result = runs.run(_command=command, **options)
    if command in ("relatedness", "discovery", "assembly"):
        return result[command]
    if command == "quality":
        return dict(directory=result["directory"], contigs=result["quality"],
                    flagged_libraries=result["flagged_libraries"])
    return result


def main(argv=None, *, standalone=False) -> int:
    parser = argparse.ArgumentParser(prog="haploom", description="Inference for experimental crosses.")
    parser.add_argument("--version", action="version", version=f"haploom {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    _run_commands(commands)
    example = commands.add_parser("example", help="Write a stand-alone simulation TOML without drawing data.")
    example.add_argument("directory", type=Path)
    example.add_argument("--contigs", type=int, default=2)
    example.add_argument("--sites", type=int, default=1000)
    example.add_argument("--length-bp", type=int, default=1_000_000)
    example.add_argument("--seed", type=int, default=400)
    status = commands.add_parser("simulation-status", help="List completed chromosomes and the realized seed.")
    status.add_argument("directory", type=Path)
    copy = commands.add_parser("copy-simulation", help="Copy a verified simulation including all private truth.")
    copy.add_argument("source", type=Path)
    copy.add_argument("--output", type=Path, required=True)
    inspect = commands.add_parser("inspect", help="Check VCF/BCF observations against a working map.")
    inspect.add_argument("input", type=Path, help="sorted multi-sample VCF or BCF")
    inspect.add_argument("--map-file", type=Path, help="combined or PLINK map in cM")
    inspect.add_argument("--fallback-cm-per-mb", type=_json_float, required=True, help="rate outside the map")
    inspect.add_argument("--contigs", action=_Names, nargs="+", help="select exact contig names in one list")
    inspect.add_argument("--indexed", action="store_true", help="use the supplied file index in requested order")
    for name, help_text, fields in (
        ("transmission", "Compare donor panels across independent meioses.",
         ("panels", "intervals_morgans", "likelihoods", "prior")),
        ("continuity", "Compare founder connections for independent diploids.",
         ("panels", "reset", "likelihoods", "prior")),
        ("map", "Project a genetic map onto ordered markers.",
         ("contig", "positions_bp", "fallback_cm_per_mb")),
        ("simulate", "Generate a specified cross or random cohorts with counts or whole molecules.",
         ("seed", "replicate", "contig", "positions_bp", "intervals_morgans", "founders",
          "offspring", "observed", "error_rate")),
        ("paint", "Estimate conditional ancestry on a supplied founder panel.",
         ("panel", "intervals_morgans", "likelihoods", "weights", "rate_per_morgan", "sites")),
        ("score", "Evaluate diploid genotypes and phase against known truth.",
         ("truth", "calls", "genotype_weights", "phased", "breaks")),
        ("parents", "Compare parent counts and identities for one child in one region.",
         ("likelihood", "gametes", "population", "count_prior", "anchor")),
    ):
        command = commands.add_parser(name, help=help_text)
        description = "TOML or controlled cross JSON" if name == "simulate" else "JSON with " + ", ".join(fields)
        command.add_argument("input", type=Path, help=description)
        if name == "score":
            command.add_argument("--simulation", type=Path, help="check predictions and AD against a package")
            command.add_argument("--target", choices=("biological", "injected"), help="simulation scoring target")
        if name == "map":
            command.add_argument("--map-file", type=Path, help="combined or PLINK map in cM")
        if name == "simulate":
            command.add_argument("--pedigree", type=Path,
                                 help="supply a pedigree TSV and replace offspring and observed with depth in JSON")
            mode = command.add_mutually_exclusive_group(required=True)
            mode.add_argument("--truth", type=Path, help="controlled JSON cross, write hidden truth to a new file")
            mode.add_argument("--output", type=Path, help="publish BCF, CSI, settings and private truth from TOML")
            command.add_argument("--cores", type=int, help="maximum CPUs for the simulation")
            command.add_argument("--memory-bytes", type=int, help="total memory grant in bytes")
            command.add_argument("--timeout-s", type=float, help="maximum seconds without progress (default 600)")
            command.add_argument("--replicate", type=int, default=0)
            state = command.add_mutually_exclusive_group()
            state.add_argument("--resume", action="store_true", help="finish an interrupted simulation")
            state.add_argument("--reuse", type=Path, help="reuse a verified matching draw with new analysis settings")
            command.add_argument("--variants", type=Path, help="write a new .vcf or .bcf instead of JSON on stdout")
        command.set_defaults(fields=fields)
    args = parser.parse_args(argv)
    if standalone and args.command != "transmission":
        _startup(args)
    try:
        if getattr(args, "managed", False):
            result = _managed(args)
            if result is not None:
                sys.stdout.write(json.dumps(result, allow_nan=False, indent=2) + "\n")
            return 0
        if args.command in ("example", "simulation-status", "copy-simulation") or (
                args.command == "simulate" and args.output is not None):
            sys.stdout.write(json.dumps(_experiment(args), allow_nan=False, indent=2) + "\n")
            return 0
        if args.command == "simulate" and (args.resume or args.reuse or args.cores is not None
                                            or args.memory_bytes is not None or args.replicate
                                            or args.timeout_s is not None):
            raise ValueError("execution and replicate options require --output and a simulation TOML")
        if args.command == "inspect":
            if standalone:
                from .kernels import variant_tasks

                _warm(variant_tasks(args.input, mapped=bool(args.map_file)))
            sys.stdout.write(json.dumps(_inspect(args), allow_nan=False, indent=2) + "\n")
            return 0
        source = args.input.read_text(encoding="utf-8")
        data = json.loads(source, parse_float=_json_float,
                          object_pairs_hook=_unique_fields if args.command in ("map", "simulate", "paint") else None)
        expected = set(args.fields)
        if args.command == "score":
            if args.simulation is not None:
                expected.remove("truth")
                expected.update(("contig", "samples", "positions_bp", "ad"))
            elif args.target is not None:
                raise ValueError("a simulation target requires --simulation")
        if args.command == "simulate" and isinstance(data, dict):
            if args.pedigree is not None or "cohorts" in data:
                expected -= {"offspring", "observed"}
                expected.add("depth" if args.pedigree is not None else "cohorts")
        if not isinstance(data, dict) or data.keys() != expected:
            raise ValueError("expected a JSON object with " + ", ".join(sorted(expected)))
        if args.command == "simulate":
            # Only probabilities have a distinguished upper endpoint.
            cohorts = data.get("cohorts", {})
            if not isinstance(cohorts, dict):
                raise ValueError("cohorts must be an object with sizes and depths")
            unit = [key for key in ("backcross_fraction", "observed_fraction") if cohorts.get(key) == 1]
            if data["error_rate"] == 1 or unit:
                exact = json.loads(source, parse_float=Decimal)
                if data["error_rate"] == 1 and exact["error_rate"] != 1:
                    raise ValueError("error_rate rounds to one in binary64")
                for key in unit:
                    if exact["cohorts"][key] != 1:
                        raise ValueError(f"{key} rounds to one in binary64")
                del exact
        del source
        if standalone and args.command not in ("simulate", "transmission"):
            _prepare_control(args, data)
        if args.command == "map":
            from .genetic_map import load_map

            maps = load_map(args.map_file, fallback_cm_per_mb=data["fallback_cm_per_mb"])
            result = vars(maps.project(data["contig"], data["positions_bp"]))
        elif args.command == "score" and args.simulation is not None:
            result = _score_package(args, data)
        elif args.command == "simulate":
            result = _simulate(args, data)
            if result is None:
                return 0
        else:
            for value in data.values():
                _check_numeric(value)
            if standalone and args.command == "transmission":
                # Keep the tiny transmission example standard-library only.
                work = len(data["panels"]) * len(data["likelihoods"]) * (len(data["intervals_morgans"]) + 1)
                if work > 16:
                    _startup(args)
                    _warm(("transmission",))
            result = _calculate(args.command, data)
    except (InterruptedError, KeyboardInterrupt):
        parser.exit(130, "Interrupted. Committed records are retained.\n")
    except (ValueError, TypeError, KeyError, OverflowError, InvalidOperation, FileExistsError) as exc:
        parser.error(str(exc))
    except MemoryError as exc:
        parser.exit(4, f"{exc}\n")
    except TimeoutError as exc:
        parser.exit(5, f"{exc}\n")
    except BlockingIOError as exc:
        parser.exit(6, f"{exc}\n")
    except OSError as exc:
        parser.exit(3, f"{exc}\n")
    json.dump(result, sys.stdout, allow_nan=False, indent=2, default=lambda a: a.tolist())
    sys.stdout.write("\n")
    return 0


def _startup(args):
    """Set the numerical policy after parsing, before any numerical imports."""
    import signal

    from .bootstrap import configure

    def stop(signum, frame):
        raise KeyboardInterrupt

    configure()
    signal.signal(signal.SIGTERM, stop)


def _warm(tasks):
    from .kernels import prepare
    from .resources import NodeBudget

    prepare(tasks, NodeBudget.application(1))


def _prepare_control(args, data):
    """Warm only native work, leaving hand examples on their direct routes."""
    if args.command == "paint":
        n = len(data["likelihoods"])
        if n * (len(data["intervals_morgans"]) + 1) * len(data["weights"]) ** 2 > 24:
            _warm(("painting",))
    elif args.command == "parents":
        if len(data["gametes"]) * len(data["population"]) ** 2 > 64:
            _warm(("parents",))
    elif args.command == "score":
        if sum(len(row) for row in data["calls"]) > 5:
            _warm(("scoring",))
    elif args.command == "map":
        if args.map_file:
            _warm(("map",))
    elif args.command == "continuity":
        blocks = data["likelihoods"]
        n = len(next(iter(blocks), []))
        if (any(len(panel)**2 * n * len(blocks) > 24 for panel in data["panels"])
                or any(len(next(iter(block), []))**2 * n > 24 for block in blocks)):
            _warm(("continuity",))


def entry():
    try:
        return main(standalone=True)
    except KeyboardInterrupt:
        return 130
    except ValueError as exc:
        sys.stderr.write(f"{exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(entry())
