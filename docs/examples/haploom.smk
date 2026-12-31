# snakemake -s docs/examples/haploom.smk --cores 2 --resources mem_mb=2048 --config checkout="$PWD"
# Optional --config overrides:
#   design=docs/examples/simulator.toml  run=study
#   outlier_rate=0.001  feedback_rounds=1  truth=/path/to/sim  evaluate=auto
# Use a fresh run=... for a changed experiment, feedback_rounds or supplied outlier_rate.
from functools import lru_cache
import json
from pathlib import Path
from uuid import uuid4

ROOT = Path(config.get("checkout", ".")).resolve()
DESIGN = Path(config.get("design", ROOT / "docs/examples/simulator.toml"))
WORK = Path(config.get("run", "study"))
HAPLOOM = str(ROOT / "bin/haploom")
RUN = str(WORK / "run")
STEPS = WORK / "steps"
TABLES = WORK / "tables"
SCORES = WORK / "scores"
EVIDENCE = str(STEPS / "evidence-{shard}.json")
DISCOVERY = str(STEPS / "discovery-{shard}.json")
ASSEMBLY = str(STEPS / "assembly-{shard}.json")
# Snakemake's mem_mb is decimal. Forward the exact byte grant and the
# threads assigned to this job after any scheduler reductions.
GRANT = "--cores {threads} --memory-limit $(({resources.mem_mb} * 1000000)) > {output:q}"


wildcard_constraints:
    shard="[01]",


@lru_cache(maxsize=1)
def init_receipt():
    with open(checkpoints.initialize.get().output[0], encoding="utf-8") as stream:
        return json.load(stream)


def configured_contigs():
    # Every configured chromosome contributes observations to relatedness.
    return list(init_receipt()["contigs"])


def included_contigs():
    # Discovery and chromosome assembly operate over the active included axis.
    return list(init_receipt()["included"])


def shards(pattern, names):
    # Bound the number of complete configuration and receipt reads.
    return expand(pattern, shard=range(min(2, len(names))))


def members(names, wc):
    return ["--contigs="+name for name in names[int(wc.shard)::2]]


def has_simulation_truth():
    if config.get("truth"):
        return True
    run_root = Path(init_receipt()["directory"])
    storage = run_root / "storage.json"
    if storage.is_file():
        with open(storage, encoding="utf-8") as stream:
            ckpt_root = (run_root / json.load(stream)["checkpoints"]).resolve()
    else:
        ckpt_root = run_root / "checkpoints"
    return (ckpt_root / "input" / "truth").is_dir()


def should_evaluate():
    mode = str(config.get("evaluate", "auto")).strip().lower()
    if mode in ("0", "false", "no", "off"):
        return False
    if mode in ("1", "true", "yes", "on"):
        return True
    return has_simulation_truth()


def outlier_args(wildcards):
    # Omit --outlier-rate by default so relatedness estimates the automatic blind pilot.
    if config.get("outlier_rate") is None or str(config.get("outlier_rate")) == "":
        return []
    return ["--outlier-rate", str(config["outlier_rate"])]


def feedback_args(wildcards):
    if config.get("feedback_rounds") is None or str(config.get("feedback_rounds")) == "":
        return []
    return ["--feedback-rounds", str(config["feedback_rounds"])]


def truth_args(wildcards):
    if not config.get("truth"):
        return []
    return ["--truth", str(Path(config["truth"]).resolve())]


def published(wildcards):
    # Snakemake touches its own outputs. Leave the checked tables and
    # their file stamps under Haploom's control. Use -R report to repair.
    receipt = checkpoints.report.get().output[0]
    outputs = [receipt, *(str(TABLES / name) for name in (
        "contigs.tsv",
        "samples.tsv",
        "sites.tsv",
        "observations.done.json",
        "quality/flagged_libraries.tsv",
        "relatedness/summary.json",
        "assembly/assembly_segments.tsv",
        "assembly/assembly_counts.tsv",
        "assembly/assembly_summary.json",
    ))]
    if should_evaluate():
        eval_receipt = checkpoints.evaluate.get().output[0]
        with open(eval_receipt, encoding="utf-8") as stream:
            scores = Path(json.load(stream)["directory"])
        outputs.extend((eval_receipt, str(scores/"summary.json"), str(scores/"founders.csv")))
    return outputs


rule all:
    input: published


checkpoint initialize:
    input:
        design=str(DESIGN),
        haploom=HAPLOOM
    output: str(STEPS / "init.json")
    threads: 2
    resources: mem_mb=2048
    shell:
        "{input.haploom:q} init {input.design:q} --output {RUN:q} " + GRANT


rule evidence:
    input:
        initialized=str(STEPS / "init.json"),
        haploom=HAPLOOM
    output: EVIDENCE
    params: names=lambda wc: members(configured_contigs(), wc)
    threads: 1
    resources: mem_mb=1024
    shell:
        "{input.haploom:q} evidence {RUN:q} {params.names:q} " + GRANT


rule quality:
    input:
        shards=lambda wc: shards(EVIDENCE, configured_contigs()),
        haploom=HAPLOOM
    output: str(STEPS / "quality.json")
    threads: 2
    resources: mem_mb=2048
    shell:
        "{input.haploom:q} quality {RUN:q} " + GRANT


rule relatedness:
    input:
        quality=rules.quality.output,
        haploom=HAPLOOM
    output: str(STEPS / "relatedness.json")
    params: pilot=outlier_args
    threads: 2
    resources: mem_mb=2048
    shell:
        "{input.haploom:q} relatedness {RUN:q} {params.pilot:q} " + GRANT


rule discovery:
    input:
        families=rules.relatedness.output,
        haploom=HAPLOOM
    output: DISCOVERY
    params: names=lambda wc: members(included_contigs(), wc)
    threads: 1
    resources: mem_mb=1024
    shell:
        "{input.haploom:q} discovery {RUN:q} {params.names:q} " + GRANT


rule assembly:
    input:
        discovery=DISCOVERY,
        families=rules.relatedness.output,
        haploom=HAPLOOM
    output: ASSEMBLY
    params:
        names=lambda wc: members(included_contigs(), wc),
        feedback=feedback_args
    threads: 1
    resources: mem_mb=1024
    shell:
        "{input.haploom:q} assembly {RUN:q} {params.names:q} {params.feedback:q} " + GRANT


checkpoint report:
    input:
        assemblies=lambda wc: shards(ASSEMBLY, included_contigs()),
        haploom=HAPLOOM
    output: str(STEPS / "report.json")
    params: tables=str(TABLES)
    threads: 2
    resources: mem_mb=2048
    shell:
        "{input.haploom:q} report {RUN:q} --output {params.tables:q} " + GRANT


checkpoint evaluate:
    input:
        assemblies=lambda wc: shards(ASSEMBLY, included_contigs()),
        haploom=HAPLOOM
    output: str(STEPS / "evaluate.json")
    params: truth=truth_args
    threads: 2
    resources: mem_mb=2048
    run:
        # Generate the destination only when this job actually runs.
        # The evaluator publishes atomically and refuses to overwrite.
        destination = SCORES / uuid4().hex
        shell("{input.haploom:q} evaluate {RUN:q} --output {destination:q} "
              "--stages all {params.truth:q} " + GRANT)
