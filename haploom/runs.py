"""Run boundaries for variant files, native experiments and frozen inputs.

Initialization is exclusive. The immutable package and per-contig observations
can then be read independently. run.json contains only public identities.
Upstream settings, including paths to generating files, remain in the private
simulation package. An invocation's resource ceilings never select results.
"""

import csv
import errno
import hashlib
import json
import math
import os
import shutil
import warnings
from array import array
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from uuid import uuid4

from .locking import _LOCK, _claim, _lock
from .resources import NodeBudget, _workload
from .scenario import RUN_STOPS

# Record each stage independently of machine location and invocation logs.
_EVIDENCE = "variants genetic_map _arrays records staging".split()


_ASSEMBLY = ("chromosome", "path_data", "path_calibration", "path_sum", "path_search", "path_edit",
             "path_cycle", "path_split", "path_novelty", "path_refit", "path_revision", "path_tract",
             "path_identity", "path_projection", "path_mesh", "path_beam", "path_roster", "path_levels",
             "path_hierarchy", "path_coarse", "path_shadow", "path_profile", "path_donor", "path_directed",
             "path_resolution", "path_transmission", "path_stage", "path_workers", "path_store")
_ASSEMBLY_REPORT = ("path_report", "path_store")


def _assembly_options(settings=None, *, feedback_rounds=None, saved=None):
    """Resolve assembly controls once. A continuation keeps its committed choice."""
    from .scenario import DEFAULT_FEEDBACK_ROUNDS, _normalize_feedback_rounds, _normalize_read_classes

    values = saved if saved is not None else (settings or {}).get("assembly", {})
    rounds = _normalize_feedback_rounds(values.get("feedback_rounds", DEFAULT_FEEDBACK_ROUNDS))
    if feedback_rounds is not None:
        choice = _normalize_feedback_rounds(feedback_rounds)
        if saved is not None and choice != rounds:
            raise ValueError("feedback_rounds conflicts with the saved fit. Copy through discovery to change it.")
        rounds = choice
    # The current assembly law exposes one linked observation process.
    # Its odd class-count spellings therefore identify the same fit.
    classes = _normalize_read_classes(values.get("read_classes", 3))
    return dict(read_classes=1 if classes == 1 else 3, feedback_rounds=rounds)


def _margin_stats(values):
    """Exact finite margin summary shared by local and chromosome reports."""
    import numpy as np

    scores = np.asarray(values, dtype=np.float64)
    # Partition the finite copy in linear time. Never reorder a caller's
    # per-contig measurements while computing the pooled median.
    scores = scores[np.isfinite(scores)]
    return dict(finite=len(scores), below_one=int(np.count_nonzero(scores < 1.)),
                minimum=float(scores.min()) if len(scores) else None,
                median=float(np.median(scores, overwrite_input=True)) if len(scores) else None)


def _parse_finite(text):
    if text in ("", None, "NA"):
        return None
    val = float(text)
    return val if math.isfinite(val) else None


def _assembly_dir(root, home, state, contig=None):
    folder = root / "assembly"
    if contig is None:
        return folder
    return folder / "excluded" / _product(home, state, contig)[0].stem


def _publish_assembly_dir(folder, home, state, names, family, options, budget, timeout_s, *,
                          quality, required=(), verify=False):
    """Select records under one lock and render one chromosome at a time."""
    from . import path_report, path_store, quality_stage, records
    required = set(required)
    folder.mkdir(parents=True, exist_ok=True)
    with _exclusive(folder, timeout_s), _workload(budget, budget.cpus, budget.capacity, timeout_s) as client:
        jobs, workspace = {}, 0
        with client.setup():
            for name in names:
                product = path_store.path(home, state, name)
                key = path_store.key(state, name, family, options)
                item = path_store.info(product, key)
                if not item.complete:
                    if name in required:
                        raise ValueError(f"missing or incomplete assembly checkpoint for {name!r}")
                    continue
                path_store.require_panels(home, state, name, family)
                _, _, expected, source = quality_stage._locations(
                    home, state, name, quality, state["code"]["quality"])
                fit = source/"assessment"
                _, _, size = records.payload_info(fit)
                jobs[name] = key, product, fit, expected
                buffer = 3 * min(16 << 20, max(item.decoded_bytes, size))
                workspace = max(workspace, size*2 + item.decoded_bytes*2 + buffer)
            identity = [(n, row[0]) for n,row in jobs.items()]
            current = quality_stage._table_state(folder, identity, modules=_ASSEMBLY_REPORT)[-1]
        with client.setup(workspace=workspace + (4 << 20)):
            def items():
                for n, (key, product, _, _) in jobs.items():
                    with client.expand(client.maximum, 2 << 20) as threads:
                        result = path_store.read(product, key, threads=threads)
                    yield n, result
                    del result

            def positions(n):
                _, _, fit, expected = jobs[n]
                with client.expand(client.maximum, 2 << 20) as threads:
                    row = quality_stage.read_assessment(fit, expected, threads=threads)
                return row.positions_bp[row.kept]

            if current and verify:
                for _ in items():
                    del _
            quality_stage._tables(folder, identity,
                                  lambda tmp: path_report.write_tables(tmp, items(), positions_bp=positions),
                                  modules=_ASSEMBLY_REPORT)
            summary = _read(folder / "assembly_summary.json")
        return {row["contig"]: row for row in summary["contigs"]}, dict(summary["totals"], n_contigs=len(jobs))


def _assembly_output(root, state, names):
    """Each ordered selection owns its reports. Only a full gather writes the root."""
    parent = root if names == state["included"] else root/"results"/_key(names)
    return parent/"assembly"


def _assemble(home, root, state, names, options, code, budget, timeout_s, lanes, note, progress_minutes,
              linkage):
    """Publish only the requested contigs. Excluded manual shards stay separate."""
    from . import path_stage

    with ExitStack() as writers:
        revision = state["code"].get("assembly", code["assembly"])
        _record_code(home, "assembly", revision, timeout_s, writers)
        with _exclusive(home, timeout_s):
            saved = _state(home)
            if saved.setdefault("assembly_options", options) != options:
                raise ValueError("assembly options conflict with a concurrent writer")
            state["assembly_options"] = options
            # Earlier stages can publish during this same invocation.
            # Use the snapshot under the run lock for all stage identities.
            state["code"] = dict(saved["code"], assembly=revision)
            if saved != _read(home/"run.json"):
                _publish(home/"run.json", saved)
        result = path_stage.publish(home, state, names, options=options, budget=budget, linkage=linkage,
                                    timeout_s=timeout_s, lanes=lanes, note=note, progress_minutes=progress_minutes)
    quality = _quality_options(linkage[0])
    family = linkage[2]
    included = set(state["included"])
    requested = [n for n in names if n in included]
    summary = None
    if requested:
        folder = _assembly_output(root, state, requested)
        _, summary = _publish_assembly_dir(folder, home, state, requested, family,
                                           options, budget, timeout_s, quality=quality, required=requested)
        for n in requested:
            result[n]["output"] = str(folder)
    for name in names:
        if name not in included:
            folder = _assembly_dir(root, home, state, name)
            _publish_assembly_dir(folder, home, state, (name,), family, options, budget, timeout_s,
                                  quality=quality, required=(name,))
            result[name]["output"] = str(folder)
    return result, summary


def _publish_ties(folder, budget, timeout_s, *, quality_dirs=None, fam_dir=None, disc_dirs=None,
                  asm_dir=None, asm_names=(), mirror=None):
    """Select committed inputs under one publication lock, then render both views once.

    Concurrent writers of the same selection see a committed producer.
    Waiting for a directory never consumes a CPU lease.
    """
    from . import quality_stage

    if not (quality_dirs or fam_dir or disc_dirs or asm_dir):
        return None
    with ExitStack() as stack:
        destinations = (folder,) if mirror is None else (folder, mirror)
        for target in destinations:
            target.mkdir(parents=True, exist_ok=True)
            stack.enter_context(_exclusive(target, timeout_s))

        # A managed assembly report can change in place. Take its
        # producer claim after the destinations and before a CPU lease.
        # Writers release it before asking for either ties destination.
        if asm_dir is not None and (asm_dir/"tables.json").is_file():
            stack.enter_context(_exclusive(asm_dir, timeout_s))
        else:
            asm_dir = None

        inputs = []
        def committed(group, name, parent, *files):
            if parent is None or not (parent / "tables.json").is_file():
                return False
            receipt = _read(parent / "tables.json")
            if not receipt.get("key"):
                return False
            stamps = [receipt["files"].get(file) for file in files]
            if not all(quality_stage._table_matches(parent, receipt, file) for file in files):
                raise ValueError(f"stale {group} tables in {parent}, regenerate the {group} report")
            inputs.append((group, name, stamps))
            return True

        client = stack.enter_context(_workload(budget, 1, budget.capacity, timeout_s))
        with client.setup():
            quality = folder.parent / "quality" / "decisions.tsv"
            if quality_dirs:
                if not committed("quality", "", quality.parent, "decisions.tsv") or not all(
                        committed("quality", c, path, "summary.tsv") for c, path in quality_dirs.items()):
                    raise ValueError("stale quality tables, regenerate the quality report")
            family = fam_dir if committed("relatedness", "", fam_dir, "summary.json") else None
            discovery = {c: path for c, path in (disc_dirs or {}).items()
                         if committed("discovery", c, path, "summary.json", "blocks.tsv")}
            if asm_dir is not None and not committed(
                    "assembly", tuple(asm_names), asm_dir, "assembly_summary.json", "assembly_counts.tsv"):
                # After the writer leaves, an ownership claim without a
                # final receipt identifies an interrupted publication.
                raise ValueError(f"incomplete assembly tables in {asm_dir}, regenerate the assembly report")
            if not inputs:
                return None
            # TSV margins need two doubles per block and fit. Allow expansion
            # of small JSON summaries and per-contig Python bookkeeping.
            workspace = (2 << 20) + 8192 * len(inputs)
            for group, _, stamps in inputs:
                workspace += 16 * stamps[0][2]
                if len(stamps) > 1:
                    workspace += stamps[1][2]
        with client.setup(workspace=workspace):
            assembly = None
            if asm_dir is not None:
                from . import path_report
                assembly = path_report.selected_summary(asm_dir, asm_names)
            rows, doc = _tie_rows(quality, quality_dirs, family, discovery, assembly)
            def render(tmp):
                cols = (
                    "scope", "contig", "stage", "group", "kind", "denominator", "convention",
                    "decisions", "inside_tie", "unresolved", "omissions",
                    "margin_finite", "margin_below_one", "margin_min", "margin_median",
                )
                with (tmp / "decisions.tsv").open("x", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream, dialect="excel-tab")
                    writer.writerow(cols)
                    writer.writerows(rows)
                with (tmp / "summary.json").open("x", encoding="utf-8") as stream:
                    json.dump(doc, stream, allow_nan=False, indent=2)
                    stream.write("\n")
                return ["decisions.tsv", "summary.json"]

            for destination in destinations:
                changed = quality_stage._tables(destination, inputs, render, modules=("runs",))
                if destination == folder:
                    rendered = changed
    return dict(output=str(folder), rendered=rendered, stages=list(doc["stages"]), totals=doc["totals"])


def _tie_rows(quality, quality_dirs, fam_dir, disc_dirs, assembly):
    """Keep each producer's decisions, denominators and finite margin samples."""
    from . import local_store

    rows = []
    stages_summary = {}
    totals = dict(decisions=0, inside_tie=0, unresolved=0, omissions=0)

    def _row(scope, contig, stage, group, kind, denom, conv, dec, tied, unres, omit, stats):
        return (
            scope, contig, stage, group, kind, denom, conv, dec, tied, unres, omit,
            stats["finite"], stats["below_one"], stats["minimum"], stats["median"],
        )

    empty_stats = _margin_stats(())
    if quality_dirs:
        # The QC producer already owns the comparison bands, exclusions,
        # per-contig values and pooled denominators. Export totals use a
        # separate sample axis and include the GT fallback.
        by_kind = {}
        with quality.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, dialect="excel-tab"):
                count, tied = int(row["decisions"]), int(row["inside_tie"])
                rows.append(_row(row["scope"], row["contig"], "quality", row["records"], row["kind"],
                                 row["denominator"], row["convention"], count, tied, 0, 0, empty_stats))
                if row["scope"] == "selection":
                    by_kind[row["records"] + "." + row["kind"]] = dict(decisions=count, inside_tie=tied)
        common = ("site_quality", "common_allele", "markers with AD or GT export totals",
                  "unset common allele (-1) at equal totals")
        counts = ties = 0
        for contig, qdir in quality_dirs.items():
            with (qdir / "summary.tsv").open(encoding="utf-8", newline="") as stream:
                rec, = csv.DictReader(stream, dialect="excel-tab")
            tied = int(rec["common_tie"])
            count = int(rec["common_ref"]) + int(rec["common_alt"]) + tied
            if count:
                rows.append(_row("contig", contig, "quality", *common, count, tied, 0, 0, empty_stats))
                counts += count
                ties += tied
        if counts:
            rows.append(_row("selection", "", "quality", *common, counts, ties, 0, 0, empty_stats))
            by_kind["site_quality.common_allele"] = dict(decisions=counts, inside_tie=ties)
        if not by_kind:
            rows.append(_row("selection", "", "quality", "quality_control", "abstained",
                             "quality-assessed contigs", "no QC tie comparisons performed",
                             0, 0, 0, 0, empty_stats))
        q_dec = sum(row["decisions"] for row in by_kind.values())
        q_tie = sum(row["inside_tie"] for row in by_kind.values())
        stages_summary["quality"] = dict(
            decisions=q_dec, inside_tie=q_tie, unresolved=0, omissions=0, by_kind=by_kind,
        )
        totals["decisions"] += q_dec
        totals["inside_tie"] += q_tie

    if fam_dir is not None:
        doc = _read(fam_dir / "summary.json")
        pairs = doc["profile_pairs"]
        changed = doc["search_disagreement_pairs"]
        stats = _margin_stats([doc["search_margin_nats"]])
        # kinship.fit_families counts disagreements between two partitions
        # at any score difference. A disagreement is not a tie decision.
        rows.append(_row("selection", "", "relatedness", "family_search", "partition_comparison",
                         "unordered profile pairs", f"{changed} of {pairs} pairs differ between search orders",
                         None, None, None, None, stats))
        stages_summary["relatedness"] = dict(
            families=doc["families"], profile_pairs=pairs, search_disagreement_pairs=changed, margin_nats=stats,
        )

    if disc_dirs:
        stages = (("initial", "discovery"), ("selected", "selection"))
        def describe(scope, contig, stage, label, group):
            rows.append(_row(scope, contig, label, "local_blocks", f"{stage}_panel", "searched local blocks",
                             "objective tie band includes its boundary below the leader",
                             group["searched"], group["ambiguous"], group["unresolved"],
                             sum(group["omissions"].values()), group["margin_nats"]))

        def parts():
            for contig, ddir in disc_dirs.items():
                groups = _read(ddir / "summary.json")["ambiguity"]
                for sub, label in stages:
                    describe("contig", contig, sub, label, groups[sub])
                    # Reconstruct the two compact vectors from the published
                    # per-block scores. Never pool medians of medians.
                    groups[sub].update(margin_nats=array("d"), count_margin_nats=array("d"))
                with (ddir / "blocks.tsv").open(encoding="utf-8", newline="") as stream:
                    for block in csv.DictReader(stream, dialect="excel-tab"):
                        group = groups[block["stage"]]
                        for field in ("margin_nats", "count_margin_nats"):
                            value = _parse_finite(block[field])
                            if value is not None:
                                group[field].append(value)
                yield groups

        pooled = local_store.ambiguity_summary(parts())
        for sub, label in stages:
            group = stages_summary[label] = pooled[sub]
            describe("selection", "", sub, label, group)
            totals["decisions"] += group["searched"]
            totals["inside_tie"] += group["ambiguous"]
            totals["unresolved"] += group["unresolved"]
            totals["omissions"] += sum(group["omissions"].values())

    if assembly is not None:
        for item in (*assembly["contigs"], assembly["totals"]):
            group = item["ties"]
            name = item.get("contig", "")
            rows.append(_row("contig" if name else "selection", name, "assembly",
                             "component_assembly", "component_count_and_alternatives",
                             "assembled components", assembly["conventions"]["ties"],
                             group["decisions"], group["inside_tie"], group["unresolved"],
                             group["omissions"], group["margin_nats"]))
        stages_summary["assembly"] = assembly["totals"]
        for field in totals:
            totals[field] += assembly["totals"]["ties"][field]

    return rows, dict(
        stages=stages_summary,
        totals=totals,
        conventions=dict(
            median="standard even-sample median of finite margins; null when no finite margin exists",
            scope="Discovery and selection are reported separately. "
                  "Family search differences are excluded from totals.",
            margins="nonfinite margins are excluded from finite counts and serialized as null",
        ),
    )


def _key(value):
    data = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _code(modules):
    return _key([_hash(Path(__file__).with_name(name + ".py")) for name in modules])


def _read(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _publish(path, value):
    # No temporary directory can survive a successful rename. A killed
    # writer can leave only its own uncommitted file alongside the target.
    pending = path.with_name(f".haploom-{path.name}.{uuid4().hex}")
    stage = pending.open("x", encoding="utf-8")
    try:
        with stage:
            json.dump(value, stage, allow_nan=False, separators=(",", ":"))
            stage.write("\n")
            stage.flush()
            os.fsync(stage.fileno())
        os.replace(pending, path)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class _WriterBusy(BlockingIOError):
    """A peer holds this specific publication claim."""

    def __init__(self, root, stamp):
        super().__init__(f"another writer still owns {root}")
        self.stamp = stamp

    def defer(self, waiting, name, timeout):
        """Extend only the contig whose writer has reported progress."""
        now = monotonic()
        first, stamp, last = waiting.get(name, (now, self.stamp, now))
        if stamp != self.stamp:
            last = now
        if now - last >= timeout:
            raise TimeoutError(str(self)) from None
        waiting[name] = first, self.stamp, last


@contextmanager
def _exclusive(root, timeout=None, *, client=None):
    """Bound silence while a peer owns the inode. Never displace a writer.

    A long fit touches its existing empty lock file on actual completions.
    Changes in the peer's timestamp renew the wait without comparing
    clocks between hosts. No CPU slot is held while waiting.
    """
    with _claim(root) as fd:
        start = changed = monotonic()
        stamp = os.fstat(fd).st_mtime_ns
        while True:
            try:
                _lock(fd)
                break
            except BlockingIOError:
                if timeout is None:
                    raise _WriterBusy(root, stamp) from None
                current = os.fstat(fd).st_mtime_ns
                if current != stamp:
                    stamp, changed = current, monotonic()
                    if client is not None:
                        client.progress()
                if monotonic()-changed >= timeout:
                    raise TimeoutError(f"another writer still owns {root}") from None
                sleep(min(.05, timeout/4))

        acquired = monotonic()
        if client is not None:
            # Limit shared filesystem writes. A short fit releases
            # the lock directly without writing any heartbeat.
            interval = min(.5, client.timeout/4)
            outer = client.pulse
            last = acquired

            def publish():
                nonlocal last
                if outer is not None:
                    outer()
                now = monotonic()
                if now-last >= interval:
                    os.utime(fd)
                    last = now

            client.pulse = publish
        try:
            yield acquired-start
        finally:
            if client is not None:
                client.pulse = outer


def _location(directory):
    root = Path(directory).resolve()
    path = root / "storage.json"
    return (root / _read(path)["checkpoints"]).resolve() if path.is_file() else root


def _initial_entries(path, value):
    """Recognize only pending writes of this initializer under its lock."""
    expected = (json.dumps(value, separators=(",", ":")) + "\n").encode()
    for entry in path.parent.iterdir():
        if entry.name == _LOCK:
            continue
        if (entry.name.startswith(f".haploom-{path.name}.") and len(entry.suffix) == 33
                and all(c in "0123456789abcdef" for c in entry.suffix[1:]) and not entry.is_symlink()
                and entry.is_file() and entry.stat().st_size <= len(expected)
                and expected.startswith(entry.read_bytes())):
            continue
        yield entry


def _start(root, checkpoints, timeout):
    if checkpoints is not None:
        checkpoints = Path(checkpoints).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with _exclusive(root, timeout):
        if (root / "storage.json").exists():
            home = _location(root)
            if checkpoints and checkpoints != home:
                raise ValueError(f"checkpoints already bound to {home}")
            return home
        home = checkpoints or root / "checkpoints"
        if home == root or home in root.parents:
            raise ValueError("choose a separate checkpoint directory")
        locator = root / "storage.json"
        binding = {"checkpoints": os.path.relpath(home, root)}
        # On retry only the path leading to the checkpoint may exist.
        directory = root
        while directory != home and directory.is_dir():
            entries = list(_initial_entries(locator, binding) if directory == root else directory.iterdir())
            if not entries:
                break
            if len(entries) != 1 or (entries[0] != home and entries[0] not in home.parents):
                raise FileExistsError(f"use a new or empty run directory, or an existing run: {root}")
            directory = entries[0]
        home.mkdir(parents=True, exist_ok=True)
        with _exclusive(home, timeout):
            # A process may stop between the layout and the output locator.
            # Only resume that exact setup, never another run's checkpoint.
            layout = home / "layout.json"
            initial = {"format": 1, "owner_inode": root.stat().st_ino}
            entries = set(_initial_entries(layout, initial))
            if entries:
                if entries != {layout} or _read(layout) != initial:
                    raise FileExistsError(f"checkpoint destination is occupied: {home}")
            else:
                _publish(layout, initial)
        _publish(locator, binding)
        return home


def _named(values, known, role, *, empty=False):
    if values is None:
        return () if empty else tuple(known)
    if isinstance(values, str):
        raise ValueError(f"supply a list of {role}")
    items = tuple(values)
    if ((not empty and not items) or len(set(items)) != len(items) or set(items) - set(known)):
        raise ValueError(f"expected distinct {role} from {list(known)}")
    return items


def _selection(names, contigs, excluded):
    requested = set(_named(contigs, names, "contigs"))
    remove = set(_named(excluded, names, "exclusions", empty=True))
    use = [n for n in names if n not in remove]
    if not use:
        raise ValueError("the analysis must include a chromosome")
    return [n for n in names if n in requested], use


def _family_settings(settings):
    populations = settings["input"].get("source_populations", 1)
    if type(populations) is not int or populations not in (1, 2):
        raise ValueError("input.source_populations must be 1 or 2")
    rate = settings.get("genetic_map", {}).get("rate_estimate", "veto")
    if rate not in ("adopt", "veto", "ignore"):
        raise ValueError("genetic_map.rate_estimate must be adopt, veto or ignore")
    return dict(populations=populations, rate_estimate=rate)


def _map_settings(settings):
    from .observations import working_map_settings

    options = working_map_settings(settings)
    unknown = options.keys() - {"file", "rate_cm_per_mb", "rate_estimate"}
    if unknown:
        raise ValueError(f"unknown genetic_map settings {sorted(unknown)}")
    return options.get("file"), options["rate_cm_per_mb"]


def _map(settings, *, working_rate=None):
    from .genetic_map import load_map

    files, rate = _map_settings(settings)
    # Same working fallback as the published reference settings. Never
    # substitute the rate or the map that generated the hidden chromosomes.
    return load_map(files, fallback_cm_per_mb=rate if working_rate is None else working_rate)


def _map_bytes(settings):
    from .genetic_map import map_memory

    return map_memory(_map_settings(settings)[0], settings["input"]["contigs"])


def _map_key(settings):
    from .genetic_map import fallback_rate

    files, rate = _map_settings(settings)
    if isinstance(files, dict):
        files = {n: _hash(Path(path)) for n, path in files.items()}
    elif files:
        files = _hash(Path(files))
    return _key([fallback_rate(rate), files or None])


def _freeze(source, target, settings, threads, *, header_order):
    """Import a file or a public package. Never open the source's truth tree."""
    from .observations import write_inference
    from .variant_input import freeze_variants, header, indexed_bounds

    path = Path(settings["input"]["vcf"])
    bundle = source.is_dir()
    if bundle and path.resolve() not in (source / "observations.bcf", source / "observations.vcf.gz"):
        raise ValueError("expected observations.bcf or observations.vcf.gz beside inference.toml")
    names = settings["input"]["contigs"]
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "package"
        stage.mkdir()
        stamp = _stamp(path)
        filename, verbatim = freeze_variants(path, stage, threads)
        write_inference(stage, settings, variant_name=filename)
        private = stage / filename
        lengths, _ = header(private, names)
        # A default header axis or portable package can contain unused
        # scaffolds. Explicit requests on external files require records.
        bounds = indexed_bounds(private, lengths, allow_empty=bundle or header_order)
        files = _inputs(stage)
        # A plain file or ordinary gzip may now be BGZF. Bind explicit
        # source retries to the original and later runs to our saved copy.
        original = files[filename] if verbatim else _hash(path)
        if _stamp(path) != stamp:
            raise ValueError("variant input changed during import")
        _publish(stage / "import.json", dict(files=files, source=original, bundle=bundle,
                                              bounds=bounds, code=_current_code(True)["init"]))
        stage.rename(target)


def _simulation_lengths(lengths, names):
    if tuple(lengths) != tuple(names) or not all(lengths.values()):
        raise ValueError("chromosome order or lengths do not match the experiment")


def _inputs(package):
    # The immutable public payload remains next to the run even when the
    # original design disappears. Analysis choices have separate identities.
    return {p.name: _hash(p) for p in package.iterdir() if p.is_file()}


def _state(home):
    if _read(home / "layout.json").get("format") != 1:
        raise ValueError("unsupported Haploom checkpoint format")
    state = _read(home / "run.json")
    # A crash between the first durable group and the progress callback
    # must not strand the group's code identity. An intent alone is not a
    # successful stage and cannot be selected for reuse.
    if "pending_evidence" in state:
        for name in state["contigs"]:
            row = _snapshot(home, state, [name])[name]
            if row["state"] == "complete" or row.get("sites", 0):
                state["code"]["evidence"] = state.pop("pending_evidence")
                break
    # A fitted product commits by atomic rename. Its recorded revision is
    # usable from that instant, even if the following report was interrupted.
    if "pending_quality" in state and any(
            (_quality_folder(_product(home, state, n)[0]) / "assessment").is_file() for n in state["contigs"]):
        state["code"]["quality"] = state.pop("pending_quality")
    # A first commit owns the revision. Check all other frames on use.
    from .local_store import has_commit
    if "pending_relatedness" in state and ((home / "relatedness" / "families").is_file()
                                           or (home / "relatedness" / "search").is_file()
                                           or has_commit(home / "relatedness" / "pilot")):
        state["code"]["relatedness"] = state.pop("pending_relatedness")
    if "pending_discovery" in state:
        if any(has_commit(p) for p in (home / "discovery").glob("*/panels")):
            state["code"]["discovery"] = state.pop("pending_discovery")
    if "pending_assembly" in state:
        from . import path_store
        if any(has_commit(p, path_store._VERSION) for p in (home/"assembly").glob("*/assembled")):
            state["code"]["assembly"] = state.pop("pending_assembly")
    return state


def _pins(request, state):
    if request is None:
        return state["reuse"]
    if tuple(request) == ("none",):
        return []
    stages = tuple(state["code"])
    if tuple(request) == ("all",):
        return list(stages)
    return list(_named(request, stages, "recorded stages"))


def _product(home, state, name):
    filename = hashlib.sha256(name.encode()).hexdigest() + ".ad"
    code = state["code"].get("evidence", state.get("pending_evidence"))
    return home / filename, _key([state["public"], name, code])


def _quality_folder(ad):
    return ad.parent / "quality" / ad.stem


def _quality_options(settings):
    from .observations import _quality_settings
    from .quality import switches

    return switches(_quality_settings(settings))


def _check_source(settings, package, frozen, names):
    from .observations import read_inference
    from .scenario import discovery_target
    from .simulator import _design, _identity

    saved_settings = read_inference(package)
    if list(names) != settings["input"]["contigs"] or list(names) != saved_settings["input"]["contigs"]:
        raise ValueError("input chromosome order changed")
    if _quality_options(settings) != _quality_options(saved_settings):
        raise ValueError("quality settings changed")
    if _family_settings(settings) != _family_settings(saved_settings):
        raise ValueError("source population count or rate policy changed")
    if _map_key(settings) != _map_key(saved_settings):
        raise ValueError("working map or rate changed")
    # Compare stored configuration values, never measured distances.
    if discovery_target(settings) != discovery_target(saved_settings):
        raise ValueError("discovery.target_cm changed. Use a new run for a different block target")
    if _assembly_options(settings) != _assembly_options(saved_settings):
        raise ValueError("assembly settings changed")
    if frozen:
        source = Path(settings["input"]["vcf"])
        if _hash(source) != _read(package / "import.json")["source"]:
            raise ValueError("different frozen experiment or variant input")
        return
    # An explicit native restart also checks the generating inputs. An
    # archived run without a new config never needs the original files.
    saved = _read(package / "truth" / "manifest.json")
    if _key(_design(settings["simulation"])) != _key(_design(saved["design"])):
        raise ValueError("generating design changed")
    _, inputs = _identity(settings, 0, saved["inputs"])
    if inputs != saved["inputs"]:
        raise ValueError("generating input changed")


def _stamp(path):
    info = path.stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _check_public(package, expected, stamps=None):
    # Files were hashed at import. The run owns the immutable copies.
    # Rehash on a move, a touch or any other metadata change, avoiding a
    # full BCF scan per independent chromosome invocation.
    for name, digest in expected.items():
        path = package / name
        live = _stamp(path)
        if stamps is None or stamps.get(name) != live:
            if _hash(path) != digest:
                raise ValueError(f"saved public file changed: {name}")
            if stamps is not None:
                stamps[name] = live


def _current_code(frozen):
    from . import family_stage, local_stage, quality_stage
    from .simulator import _GENERATORS

    modules = ["observations", "variant_input", "scenario", "variants"] if frozen else _GENERATORS
    return dict(init=_code(modules), evidence=_code(_EVIDENCE),
                quality=_code(quality_stage._MODULES), relatedness=family_stage._revision(),
                discovery=_code(local_stage._MODULES), assembly=_code(_ASSEMBLY))


def _share(claim):
    """Under the run lock, join the writers and detect earlier live shards."""
    try:
        _lock(claim)
        active = False
    except BlockingIOError:
        active = True
    _lock(claim, shared=True)
    return active


def _intent(state, stage, code, active):
    key = "pending_" + stage
    if stage in state["code"]:
        if state["code"][stage] != code:
            raise ValueError(f"{stage} code changed during publication")
    else:
        if active and state.get(key, code) != code:
            raise ValueError(f"{stage} code changed while an earlier writer is still active")
        state[key] = code


def _record_code(home, stage, code, timeout, writers=None):
    """Hold a shared claim for sharded fits. A joint writer already owns its directory."""
    with _exclusive(home, timeout):
        active = False
        if writers is not None:
            folder = home / stage
            folder.mkdir(exist_ok=True)
            active = _share(writers.enter_context(_claim(folder)))
        state = _state(home)
        _intent(state, stage, code, active)
        if state != _read(home / "run.json"):
            _publish(home / "run.json", state)
        return state


def _validate_code(state, pins, through="relatedness"):
    current = _current_code(state["frozen"])
    for stage, digest in current.items():
        if stage in state["code"] and state["code"][stage] != digest and stage not in pins:
            raise ValueError(f"{stage} code changed. Reuse requires an explicit equivalence judgement.")
        if stage == through:
            break
    if pins:
        warnings.warn(f"reusing records under your equivalence judgement for {', '.join(pins)}", stacklevel=2)
    return current


def _initialize(home, source, settings, budget, note, request, contigs, excluded, timeout, claim, through):
    """Only the initializer can choose a seed or bind a newly published package."""
    from .observations import read_inference
    from .simulator import VerifiedSimulation, _identity, _work, manifest_bytes, simulate_to_directory
    from .variant_input import header

    package = home / "input"
    record = home / "run.json"
    with _workload(budget, budget.cpus, budget.capacity, timeout) as client, _exclusive(
            home, timeout, client=client) as delay:
        note.event("init", lock_wait_seconds=delay, state="admitted")
        manifest = package/"truth"/"manifest.json"
        private = manifest_bytes(package) if settings and manifest.is_file() else 0
        with client.setup(workspace=private):
            # The run lock serializes admission. The shared lock
            # spans actual work, so a new revision can replace an empty
            # intent only after all earlier shards have left.
            active = _share(claim)
            state = _state(home) if record.is_file() else None
            if settings:
                inputs = settings["input"]
                frozen = inputs["kind"] == "vcf"
                header_order = frozen and "contigs" not in inputs
                if header_order:
                    declared, _ = header(inputs["vcf"])
                    inputs["contigs"] = list(declared)
            if state is None:
                if not settings:
                    raise ValueError("initialize with a scenario or a frozen experiment first")
                if request and tuple(request) != ("none",):
                    raise ValueError("no recorded stages to reuse")
                names = list(inputs["contigs"])
                _selection(names, contigs, excluded)
                _, map_peak = _map_bytes(settings)
                if package.exists():
                    # The package may have committed just before process exit.
                    _check_source(settings, package, frozen, names)
                    if frozen:
                        imported = _read(package / "import.json")
                        if imported["bundle"] != source.is_dir():
                            raise ValueError("a different source type cannot replace an interrupted run")
                        if imported["code"] != _current_code(True)["init"]:
                            raise ValueError("changed import code after interruption")
                        _check_public(package, imported["files"])
                    else:
                        from .records import _team

                        with (client.expand(len(names), 1 << 20) as slots, _team(slots) as distribute,
                              VerifiedSimulation(package, distribute=distribute) as previous):
                            if previous.manifest["identity"] != _identity(settings, 0)[0]:
                                raise ValueError("changed generation code or input after interruption")
            else:
                if settings:
                    if frozen != state["frozen"] or (frozen and source.is_dir() != state["bundle"]):
                        raise ValueError("a different source type cannot replace an initialized run")
                    _check_source(settings, package, state["frozen"], state["lengths"])
                _check_public(package, state["files"], state["stamps"])

        if state is None:
            with client.setup(workspace=map_peak):
                _map(settings).require_overlap(names)
            if not package.exists():
                if frozen:
                    # Streaming and HTS buffers need about 8 MiB plus
                    # 2 MiB per slot (12.85 MB measured at four slots).
                    with client.setup(budget.cpus, workspace=10 << 20, extra_slot_bytes=2 << 20) as slots:
                        _freeze(source, package, settings, slots, header_order=header_order)
                else:
                    def progress(name):
                        client.progress()
                        note.event("init", contig=name, state="published")

                    # Simulation has its own leases on the same budget.
                    simulate_to_directory(settings, package, resume=_work(package).exists(), budget=budget,
                                          cpus=budget.cpus, memory_bytes=budget.memory_bytes,
                                          progress=progress, timeout_s=timeout)
            with client.setup():
                saved = read_inference(package)
                variant = Path(saved["input"]["vcf"])
                lengths, samples = header(variant, names if frozen else None)
                if frozen:
                    imported = _read(package / "import.json")
                    bounds = imported["bounds"]
                    files = imported["files"] | {"import.json": _hash(package / "import.json")}
                else:
                    _simulation_lengths(lengths, names)
                    bounds, files = lengths, _inputs(package)
                public = _key([files[variant.name], _map_key(saved)])
                stamps = {name: _stamp(package / name) for name in files}
                state = dict(frozen=frozen, bundle=source.is_dir(), contigs=names,
                             lengths=lengths, bounds=bounds, samples=list(samples),
                             public=public, files=files, code={"init": _current_code(frozen)["init"]},
                             reuse=[], included=names, stamps=stamps)
        with client.setup():
            pins = _pins(request, state)
            current = _validate_code(state, pins, through or "quality")
            if excluded is None:
                excluded = set(state["contigs"]) - set(state["included"])
            selected, included = _selection(state["contigs"], contigs, excluded)
            if through in ("relatedness", "discovery", "assembly"):
                selected = state["contigs"]
            elif through == "quality" or (through is None and contigs is None):
                selected = included if contigs is None else list(_named(selected, included, "included contigs"))
            if state["included"] != included:
                if active:
                    raise ValueError("analysis exclusions changed while a writer is active")
                from .local_store import progress_info
                if progress_info(home / "relatedness" / "pilot").bytes:
                    raise ValueError("the saved discovery pilot binds the included chromosomes")
            state["included"] = included
            if through != "init" and "evidence" not in state["code"]:
                _intent(state, "evidence", current["evidence"], active)
            if not record.exists() or state != _read(record):
                _publish(record, state)
            # Apply the equivalence to this attempt. Persist only on success.
            state["reuse"] = pins
            note.event("init", state="complete", public=state["public"], reuse=pins, code=state["code"])
    return state, selected, current


def _evidence(home, state, selected, code, budget, progress_minutes, timeout, saved, lanes):
    from .observations import read_inference
    from .staging import first_reader_bytes, materialize

    package = home / "input"

    with _workload(budget, 1, budget.capacity, timeout) as client:
        with client.setup():
            settings = read_inference(package)
            retained, peak = _map_bytes(settings)
            state["code"].setdefault("evidence", code)
            products = {n: _product(home, state, n) for n in selected}
            if retained:
                peak = max(peak, retained + first_reader_bytes(products, state["samples"]))
        with client.setup(workspace=peak, retain=retained):
            working = _map(settings)
            working.require_overlap(state["lengths"])
        return materialize(Path(settings["input"]["vcf"]), working, products, state["bounds"],
                           tuple(state["samples"]), budget, progress=saved, lanes=lanes,
                           progress_minutes=progress_minutes, timeout_s=timeout, resident_bytes=retained)


def _snapshot(home, state, names):
    from .records import IncompleteObservation, observation_reader

    rows = {}
    started = "evidence" in state["code"] or "pending_evidence" in state
    for name in names:
        path, identity = _product(home, state, name) if started else (None, None)
        if path is None or not path.is_file():
            rows[name] = dict(state="pending", sites=0, bytes=0)
            continue
        size = path.stat().st_size
        try:
            with observation_reader(path, identity, partial=True, metadata_only=True) as reader:
                if reader.contig != name or reader.samples != tuple(state["samples"]):
                    raise ValueError("unexpected observation axes")
                rows[name] = dict(state="complete" if reader.complete else "partial",
                                  sites=reader.sites, bytes=size, key=identity, scanned_bp=reader.scanned_bp,
                                  dropped=dict(zip(("not_snp", "multiallelic", "duplicate"), reader.dropped,
                                                   strict=True)))
        except IncompleteObservation:
            rows[name] = dict(state="partial", sites=0, bytes=size)
        except (OSError, ValueError) as exc:
            rows[name] = dict(state="error", error=str(exc), bytes=size)
    return rows


def _fit_status(root, home, state, names):
    """Check identities and table receipts without reading fitted arrays."""
    from . import family_stage, local_stage, local_store, quality_stage, records

    def inspect(path, folder, expected, *, family=False, discovery=False):
        try:
            if discovery:
                info = local_store.progress_info(path, expected)
                if not info.bytes:
                    return dict(state="missing")
                row = dict(state="complete" if info.complete else "partial", bytes=info.bytes,
                           array_bytes=info.arrays, blocks=info.blocks, initial=info.initial, selected=info.selected)
                if not info.complete:
                    return row
                actual = info.key
            else:
                actual, stored, arrays = records.payload_info(path)
                if family:
                    family_stage._check_key(actual, expected)
                elif actual != expected:
                    raise ValueError("saved product identity differs from the requested fit")
                row = dict(state="complete", bytes=stored, array_bytes=arrays)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return dict(state="error", error=str(exc))
        if family:
            row["pilot_outlier"] = actual[1]
        else:
            row["key"] = actual
        try:
            modules = local_stage._REPORT if discovery else (family_stage._REPORT if family else ("quality_report",))
            row["tables_current"] = quality_stage._table_state(folder, actual, modules=modules)[-1]
        except (OSError, ValueError) as exc:
            row.update(tables_current=False, report_error=str(exc))
        return row

    qc = {name: dict(state="missing") for name in names}
    present = [n for n in names if (_quality_folder(_product(home, state, n)[0])/"assessment").is_file()]
    if present:
        try:
            _, options, code = quality_stage._settings(home, state)
            for name in present:
                _, _, key, folder = quality_stage._locations(home, state, name, options, code)
                qc[name] = inspect(folder/"assessment", folder, key)
        except (OSError, ValueError) as exc:
            for name in present:
                qc[name] = dict(state="error", error=str(exc))
    product = home / "relatedness" / "families"
    joint = dict(state="missing")
    key = None
    if product.is_file():
        try:
            _, _, _, key = family_stage._inputs(home, state, None)
            target = root / "results" / _key(state["contigs"]) / "relatedness"
            joint = inspect(product, target, key, family=True)
        except (OSError, ValueError) as exc:
            joint = dict(state="error", error=str(exc))
    elif (inflight := product.with_name("search")).is_file():
        try:
            _, _, _, key = family_stage._inputs(home, state, None, selected=())
            (saved, phase, sweep), size, arrays = records.payload_info(inflight)
            family_stage._check_key(saved, key)
            joint = dict(state="partial", phase=phase, sweep=sweep, bytes=size,
                         array_bytes=arrays, pilot_outlier=saved[1])
        except FileNotFoundError:
            # Publication can retire the search between stat and open.
            joint = dict(state="partial")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            joint = dict(state="error", error=str(exc))
    local = {name: dict(state="missing") for name in names}
    completed = {c: local_stage._path(home, state, c)/"panels" for c in names}
    completed = {c: path for c, path in completed.items() if path.is_file()}
    if completed:
        try:
            _validate_code(state, state["reuse"], "discovery")
            if joint["state"] != "complete":
                raise ValueError("local panels require a complete family checkpoint")
            family_key = records.payload_info(product)[0]
            for c, path in completed.items():
                expected = local_stage._key(state, c, family_key)
                local[c] = inspect(path, root / "discovery" / path.parent.name, expected,
                                   discovery=True)
        except (ValueError, OSError, KeyError) as exc:
            for c in completed:
                local[c] = dict(state="error", error=str(exc))
    try:
        pilot_path = product.with_name("pilot")
        if key is None and pilot_path.is_file():
            _, _, _, key = family_stage._inputs(home, state, None)
        pilot = local_store.progress_info(pilot_path, key)
        if pilot.bytes:
            joint["pilot"] = dict(state="complete" if pilot.initial == pilot.blocks else "partial",
                                  blocks=pilot.blocks, completed=pilot.initial, bytes=pilot.bytes)
    except (ValueError, OSError) as exc:
        joint["pilot"] = dict(state="error", error=str(exc))
    return qc, joint, local


def status(directory, *, contigs=None, checkpoints=None):
    """Return a read-only, metadata-only snapshot. Large payloads are checked on use."""
    from .invocations import latest
    from .simulator import simulation_status

    home = Path(checkpoints).resolve() if checkpoints is not None else _location(directory)
    recent = latest(directory)
    if not (home / "run.json").is_file():
        if not (home / "layout.json").is_file():
            raise ValueError("no initialized run")
        try:
            started = simulation_status(home / "input")
        except FileNotFoundError:
            started = None
        return dict(state="initializing", simulation=started, latest=recent)
    state = _state(home)
    root = Path(directory).resolve()
    names = _named(contigs, state["contigs"], "contigs")
    rows = _snapshot(home, state, names)
    if "evidence" in state["code"]:
        # Report storage even when the installed reader cannot reuse it.
        # Recovery also inspects unpublished intents via _snapshot, before
        # the owner can choose equivalence, so apply code policy only here.
        try:
            _validate_code(state, state["reuse"], "evidence")
        except ValueError as exc:
            for row in rows.values():
                if row["state"] in ("complete", "partial"):
                    row.update(state="error", error=str(exc))
                    row.pop("key", None)
    qc, family, local = _fit_status(root, home, state, names)
    from . import path_store, quality_stage, records

    assembled = {n: dict(state="missing", complete=False) for n in names}
    requested = set(names)
    included = set(state["included"])
    present = {n: path_store.path(home, state, n) for n in dict.fromkeys((*state["included"], *names))}
    present = {n: path for n,path in present.items() if path.is_file()}
    current = []
    if requested.intersection(present):
        try:
            _validate_code(state, state["reuse"], "assembly")
            if family["state"] != "complete":
                raise ValueError("assembly requires complete family evidence")
            binding = records.payload_info(home/"relatedness"/"families")[0]
            options = _assembly_options(saved=state["assembly_options"])
        except (ValueError, OSError, KeyError) as exc:
            for n in requested.intersection(present):
                assembled[n] = dict(state="error", error=str(exc), complete=False)
        else:
            for n, path in present.items():
                try:
                    key = path_store.key(state, n, binding, options)
                    snapshot = path_store.info(path, key)
                    if snapshot.bytes and n in requested:
                        path_store.require_panels(home, state, n, binding, complete=local[n]["state"] == "complete")
                    if snapshot.complete and n in included:
                        current.append((n, key))
                    if n in requested:
                        assembled[n] = dict(state="complete" if snapshot.complete else "partial",
                                            complete=snapshot.complete, bytes=snapshot.bytes,
                                            components=snapshot.components, key=key if snapshot.complete else None)
                        if not snapshot.complete and (slots := path_store.pending(path)):
                            assembled[n]["progress_bytes"] = sum(size for _, size, _ in slots.values())
                except (OSError, ValueError) as exc:
                    if n in requested:
                        assembled[n] = dict(state="error", error=str(exc), complete=False)
            tables = {}
            for n, item in assembled.items():
                if item["complete"]:
                    folder = _assembly_dir(root, home, state, None if n in included else n)
                    if folder not in tables:
                        identity = current if n in included else [(n, item["key"])]
                        try:
                            ready = quality_stage._table_state(folder, identity, modules=_ASSEMBLY_REPORT)[-1]
                            tables[folder] = dict(tables_current=ready)
                        except (OSError, ValueError) as exc:
                            tables[folder] = dict(tables_current=False, report_error=str(exc))
                    item.update(tables[folder])
            # A scattered report can cover several contigs. Inspect existing
            # selection receipts only on status, never on the shard write path.
            missing = {n for n in requested & included if assembled[n]["complete"]
                       and not assembled[n]["tables_current"]}
            keys = dict(current)
            if missing:
                for folder in (root/"results").glob("*/assembly"):
                    try:
                        scope = _read(folder.parent/"output_selection.json").get("evidence", [])
                        covered = missing.intersection(scope)
                        if not covered or folder != _assembly_output(root, state, scope):
                            continue
                        identity = [(n, keys[n]) for n in scope]
                        ready = quality_stage._table_state(folder, identity, modules=_ASSEMBLY_REPORT)[-1]
                    except (OSError, ValueError, KeyError):
                        continue
                    if ready:
                        for n in covered:
                            assembled[n]["tables_current"] = True
                            assembled[n].pop("report_error", None)
                        missing -= covered
                        if not missing:
                            break
    included_set = set(state["included"])
    req_names = [n for n in names if n in included_set] or list(names)
    rel_entries = [family] + ([family["pilot"]] if "pilot" in family else [])
    stage_checks = (
        ("assembly", list(assembled.values()), [assembled[n] for n in req_names]),
        ("discovery", list(local.values()), [local[n] for n in req_names]),
        ("relatedness", rel_entries, rel_entries),
        ("quality", list(qc.values()), [qc[n] for n in req_names]),
        ("evidence", list(rows.values()), list(rows.values())),
    )
    active_stage = "init"
    active_req = []
    for stage_name, all_rows, req_rows in stage_checks:
        if any(r.get("state") not in ("missing", "pending", None) for r in all_rows):
            active_stage = stage_name
            active_req = req_rows
            break
    all_entries = [r for _, all_rows, _ in stage_checks for r in all_rows]
    if any(r.get("state") in ("error", "stale") for r in all_entries):
        result = "error"
    elif active_stage == "init":
        result = "partial"
    elif all(r.get("state") == "complete" for r in active_req):
        result = "complete"
    else:
        result = "partial"
    fitted = [name for name, row in qc.items() if row["state"] == "complete"]
    return dict(state=result, stage=active_stage, checkpoint_root=str(home), contigs=rows, assessed=fitted,
                quality=qc, relatedness=family, discovery=local, assembly=assembled,
                family_checkpoint=family["state"] != "missing",
                samples=len(state["samples"]), lengths={n: state["lengths"][n] for n in names},
                included=state["included"], code=state["code"],
                reuse=state["reuse"], origin=state.get("origin"), latest=recent)


@contextmanager
def observations(directory, contig, *, partial=False, budget=None, timeout_s=600):
    """Read one recorded observation product without opening the source.

    The caller owns decoded arrays. A shared grant covers the reader
    index and one CPU through the context. Check each chunk on use.
    """
    from .records import estimated_index_bytes, observation_reader

    home = _location(directory)
    node = budget or NodeBudget.application(1)
    with _workload(node, 1, node.capacity, timeout_s) as client:
        with client.setup():
            state = _state(home)
            _validate_code(state, state["reuse"], "evidence")
            _named([contig], state["contigs"], "contigs")
            if "evidence" not in state["code"]:
                raise ValueError("no committed observations")
            path, identity = _product(home, state, contig)
            size = estimated_index_bytes(path)
        with client.setup(workspace=size):
            with observation_reader(path, identity, partial=partial, index_bytes=size) as reader:
                if reader.contig != contig or reader.samples != tuple(state["samples"]):
                    raise ValueError("unexpected observation axes")
                yield reader


def allele_totals(directory, contig, positions, samples=None, *, budget=None, timeout_s=600):
    """Return REF/ALT export totals bound to the archived source and sample set.

    GT can supply called alleles only where the entire original record
    lacks AD. These counts never enter the observation checkpoints.
    """
    from .observations import read_inference
    from .variants import allele_totals as count

    home = _location(directory)
    node = budget or NodeBudget.application(1)
    with _workload(node, 1, node.capacity, timeout_s) as client:
        with client.setup():
            state = _state(home)
            _named([contig], state["contigs"], "contigs")
            _validate_code(state, state["reuse"], "evidence")
            package = home / "input"
            _check_public(package, state["files"], state["stamps"])
            path = read_inference(package)["input"]["vcf"]
            # HTS buffers, one FORMAT row and the selected site order,
            # unique lookup, int64 counts, provenance and return copies.
            workspace = (2 << 20) + 256 * len(state["samples"]) + 160 * len(positions)
        with client.setup(workspace=workspace):
            return count(path, contig, positions, samples, indexed=True)


def report(directory, output, *, budget, contigs=None, reuse_records=None, timeout_s=600, stage=None):
    """Regenerate available complete tables without fitting or changing the source.

    A requested family fit always covers the full configured axis. Per-contig
    reports follow the requested subset of the included analysis.
    """
    from . import family_stage, quality_stage
    from .observation_report import _render

    home = _location(directory)
    target = Path(output).resolve()
    if target.is_relative_to(home):
        raise ValueError("report destination cannot be inside the checkpoint directory")
    if stage not in (None, "evidence", "quality", "relatedness", "discovery", "assembly"):
        raise ValueError("expected evidence, quality, relatedness, discovery or assembly reports")
    with _workload(budget, 1, budget.capacity, timeout_s) as client, client.setup():
        state = _state(home)
        state["reuse"] = _pins(reuse_records, state)
        _validate_code(state, state["reuse"], stage or ("assembly" if "assembly" in state["code"] else "discovery"))
        if "evidence" not in state["code"]:
            raise ValueError("no completed observations")
        axis = state["contigs"] if contigs is not None and stage in ("discovery", "assembly") else state["included"]
        selected = set(_named(contigs, axis, "report contigs"))
        products = {n: _product(home, state, n) for n in axis if n in selected}
        if stage is None and contigs is None:
            # An in-progress scatter can have missing contigs. Surface damage
            # rather than treating a corrupt committed input as an omission.
            rows = _snapshot(home, state, products)
            products = {n: p for n, p in products.items() if rows[n]["state"] not in ("pending", "partial")}
        quality = [n for n, (path, _) in products.items()
                   if stage == "quality" or stage is None and (_quality_folder(path)/"assessment").is_file()]
        from . import local_stage, path_store
        from .observations import read_inference

        family = stage == "relatedness" or stage is None and (home/"relatedness"/"families").is_file()
        discovery = [n for n in products if stage == "discovery"
                     or stage is None and local_stage.local_store.progress_info(
                         local_stage._path(home, state, n)/"panels").complete]
        assembled = [n for n in products if stage == "assembly"
                     or stage is None and path_store.info(path_store.path(home, state, n)).complete]
        # Both outputs depend on one fitted pilot, including its selected
        # chromosomes. The public input alone cannot identify that fit.
        family_key = (family_stage.binding(home, state, stage or "dependent")
                      if family or discovery or assembled else None)
        binding = _key(family_key) if family_key is not None else None
        if assembled:
            settings = read_inference(home / "input")
            asm_opts = _assembly_options(settings, saved=state.get("assembly_options"))
    # One writer owns the complete selection. Wait for this lock
    # without retaining a CPU or workspace needed by another writer.
    target.mkdir(parents=True, exist_ok=True)
    index = target / "output_selection.json"
    with _exclusive(target, timeout_s):
        # A VCF and map can be shared by experiments with different QC laws.
        source = _key([state["public"], state["files"]["inference.toml"]])
        prior = _read(index) if index.is_file() and not index.is_symlink() else {}
        if (index.is_symlink() or (index.exists() and prior.get("public") != source)
                or (binding and prior.get("family_fit", binding) != binding)):
            raise FileExistsError(f"choose a separate report directory for this experiment: {target}")
        # Withdraw affected groups before reselection. A failed publication
        # must never describe new rows with the previous selection.
        previous = {k: v for k, v in prior.items() if k != "ties"}
        kept = {k: v for k, v in previous.items() if k != stage} if stage else {}
        kept["public"] = source
        active = dict(kept)
        if binding:
            active["family_fit"] = binding
        if stage in (None, "evidence"):
            active["evidence"] = list(products)
        if quality:
            active["quality"] = {n: products[n][0].stem for n in quality}
        if family:
            active["relatedness"] = state["contigs"]
        if discovery:
            active["discovery"] = {n: products[n][0].stem for n in discovery}
        if assembled:
            active["assembly"] = {n: products[n][0].stem for n in assembled}
        if previous != active:
            _publish(index, kept)
        result = {}
        if stage in (None, "evidence"):
            result = _render(products, target, budget, timeout_s=timeout_s)
        if quality:
            result["quality"] = quality_stage.render_quality(home, state, quality, target/"quality",
                                                            budget=budget, timeout_s=timeout_s)
        if family:
            result["relatedness"] = family_stage.render_families(home, state, target/"relatedness",
                                                                budget=budget, timeout_s=timeout_s)
        if discovery:
            panels, ambiguity = local_stage._publish(home, state, discovery, target/"discovery",
                                                      budget=budget, timeout_s=timeout_s)
            result.update(discovery=panels, discovery_ambiguity=ambiguity)
        if assembled:
            panels, summary = _publish_assembly_dir(
                target/"assembly", home, state, assembled, family_key, asm_opts,
                budget, timeout_s, quality=_quality_options(settings), required=assembled, verify=True)
            result.update(assembly=panels, assembly_summary=summary)
        # The selection index owns membership. An omitted directory can
        # also hold user notes and remains reusable when the selection grows.
        ties_q = (
            {n: target / "quality" / stem for n, stem in active["quality"].items()}
            if isinstance(active.get("quality"), dict) else None
        )
        ties_f = (target / "relatedness") if active.get("relatedness") else None
        ties_d = (
            {n: target / "discovery" / stem for n, stem in active["discovery"].items()}
            if isinstance(active.get("discovery"), dict) else None
        )
        ties_a = (target / "assembly") if active.get("assembly") else None
        ties_info = _publish_ties(
            target / "ties", budget, timeout_s,
            quality_dirs=ties_q, fam_dir=ties_f, disc_dirs=ties_d, asm_dir=ties_a,
            asm_names=active.get("assembly", ()),
        )
        if ties_info is not None:
            result["ties"] = ties_info
            active["ties"] = list(ties_info["stages"])
        if prior != active:
            _publish(index, active)
        return result


def copy_run(directory, destination, *, through=None, contigs=None, budget=None, timeout_s=600):
    """Snapshot selected products, preserving the full configured experiment.

    By default take all available stages. A published family fit requires
    every configured chromosome's observations and assessment. Earlier
    cuts and runs without a fit keep just the requested committed prefixes.
    The destination appears only after verification.
    """
    if through not in (None, *RUN_STOPS):
        raise ValueError("choose a recorded stage")
    home = _location(directory)
    source, target = Path(directory).resolve(), Path(destination).resolve()
    for original in (home, source):
        if original == target or target in original.parents or original in target.parents:
            raise ValueError("run and copy cannot overlap")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError("copy needs a new or empty directory")
    node = budget or NodeBudget.application(1)
    with _workload(node, node.cpus, node.capacity, timeout_s) as client, ExitStack() as files:
        with client.setup():
            # Snapshot dependents before their inputs. A family publication
            # during the copy belongs to a later snapshot.
            from . import local_stage, path_store
            state = _state(home)
            wanted = set(_named(contigs, state["contigs"], "copy contigs"))
            chosen = [name for name in state["contigs"] if name in wanted]
            assembled = {}
            if through in (None, "assembly"):
                for c in chosen:
                    path = path_store.path(home, state, c)
                    info = path_store.info(path)
                    if info.bytes:
                        assembled[c] = path, info
            panels = {}
            if through in (None, "discovery", "assembly"):
                for c in chosen:
                    path = local_stage._path(home, state, c) / "panels"
                    info = local_stage.local_store.progress_info(path)
                    if info.bytes:
                        panels[c] = path, info
            if through is None:
                through = "assembly" if assembled else ("discovery" if panels else "relatedness")
            family = (_copy_file(home / "relatedness" / "families")
                      if through in ("relatedness", "discovery", "assembly") else None)
            search = None
            if not family and through in ("relatedness", "discovery", "assembly"):
                # Pin this inode. A concurrent sweep can replace it
                # without mixing generations or blocking the copy.
                try:
                    search = files.enter_context((home/"relatedness"/"search").open("rb"))
                except FileNotFoundError:
                    pass
            if (panels or assembled) and not family:
                raise ValueError("local discovery and assembly require the saved family product")
            state = _state(home)
            target.parent.mkdir(parents=True, exist_ok=True)
            plan, payloads, scope, workspace = _copy_plan(
                target, home, state, chosen, through, family, panels, assembled, search)
        if family:
            from .family_stage import saved_plan

            _, family_bytes = saved_plan(client, family[0], state)
            workspace = max(workspace, family_bytes)
        if not state["frozen"]:
            from .simulator import manifest_bytes

            workspace = max(workspace, 2*manifest_bytes(home/"input"))
        # The index or decoded payload coexists with a transfer buffer.
        with client.setup(workspace=workspace + (2 << 20)):
            # A few MiB per lane amortize dispatch. Larger individual
            # products and independent simulation archives can use more.
            largest = max((row[2] for row in plan.values()), default=0)
            largest = max(largest, max((row[1] for row in payloads), default=0))
            width = max(1, (largest + (4 << 20)-1) >> 22)
            if not state["frozen"]:
                width = max(width, len(state["contigs"]))
            with client.expand(width, 2 << 20) as slots:
                return _transfer(source, target, home, state, plan, payloads, scope, threads=slots)


def _copy_file(path):
    """A complete product is published by rename, unlike an appendable AD stream."""
    try:
        return path, path.stat().st_size
    except FileNotFoundError:
        return None


def _copy_plan(target, home, state, chosen, through, family, panels, assembled=None, search=None):
    from .records import IncompleteObservation, observation_reader

    assembled = assembled or {}
    base = home / "input"
    needed = sum(p.stat().st_size for p in base.rglob("*") if p.is_file())
    from . import local_stage, local_store, path_store, records
    pilot_path = home / "relatedness" / "pilot"
    pilot = local_store.progress_info(pilot_path) if through in ("relatedness", "discovery", "assembly") else None
    joint = bool(family or search or (pilot and pilot.bytes))
    names = state["contigs"] if joint else chosen
    plan, completed, largest = {}, [], 0
    fits = {}
    if through != "init" and ("evidence" in state["code"] or "pending_evidence" in state):
        for name in names:
            path, identity = _product(home, state, name)
            if through != "evidence":
                saved = _copy_file(_quality_folder(path) / "assessment")
                if saved:
                    fits[name] = saved
            try:
                with observation_reader(path, identity, partial=True, metadata_only=True) as reader:
                    plan[name] = path, identity, reader.committed_bytes, reader.sites, reader.index_bytes
                    needed += reader.committed_bytes
                    largest = max(largest, reader.index_bytes)
                    if reader.complete:
                        completed.append(name)
            except (FileNotFoundError, IncompleteObservation):
                continue
    ready = set(completed)
    missing = [name for name in fits if name not in ready]
    if missing:
        raise ValueError(f"assessments require complete observations for {missing}")
    # A product can commit before the source records its code. Bind the
    # copy to the actual verified prefix, including any prior reuse choices.
    current = _current_code(state["frozen"])
    for stage, present in (("evidence", plan), ("quality", fits), ("relatedness", joint),
                           ("discovery", panels), ("assembly", assembled)):
        revision = state.pop("pending_" + stage, current[stage])
        if present:
            state["code"].setdefault(stage, revision)
        else:
            state["code"].pop(stage, None)
    # The new copy has its own inode and must verify its family product.
    state.pop("family_summary", None)
    if not assembled:
        state.pop("assembly_options", None)
    state["reuse"] = [stage for stage in state["reuse"] if stage in state["code"]]
    payloads = []
    if joint:
        from .family_stage import _inputs
        from .family_stage import _read as read_families

        if len(fits) != len(names):
            raise ValueError("relatedness requires an assessment for every configured chromosome")
        _, _, locations, family_key = _inputs(home, state, None, through=None)
    elif fits:
        from .quality_stage import _locations, _settings

        _, options, code = _settings(home, state, through=None)
        locations = {n: _locations(home, state, n, options, code) for n in fits}
    if fits:
        from .quality import resident
        from .quality_store import read_assessment

        for name, saved in fits.items():
            payloads.append((*saved, locations[name][2], read_assessment))
            largest = max(largest, resident(len(state["samples"]), plan[name][3], state["bounds"][name]))
    if pilot and pilot.bytes:
        largest = max(largest, local_stage._decoded_space(pilot))
        payloads.append((pilot_path, pilot.bytes, family_key, local_store.verify_progress))
    if search is not None:
        from .family_stage import _metadata_bytes, _read_search

        _, length, arrays = records.payload_info(search)
        largest = max(largest, _metadata_bytes(len(state["samples"]), names) + 2*arrays)
        payloads.append((search, length, family_key, _read_search))
    if family:
        payloads.append((*family, family_key, read_families))
        if panels or assembled:
            actual = records.payload_info(family[0])[0]
        if panels:
            for c, (path, info) in panels.items():
                key = local_stage._key(state, c, actual)
                largest = max(largest, local_stage._decoded_space(info))
                payloads.append((path, info.bytes, key, local_store.verify_progress))
        if assembled:
            options = _assembly_options(saved=state["assembly_options"])
            for c, (path, info) in assembled.items():
                path_store.require_panels(home, state, c, actual, complete=c in panels and panels[c][1].complete)
                key = path_store.key(state, c, actual, options)
                largest = max(largest, (4 << 20) + info.decoded_bytes)
                progress = {} if info.complete else path_store.pending(path)
                for _, size, buffer in progress.values():
                    needed += size
                    largest = max(largest, buffer)
                payloads.append((path, info.bytes, key, partial(path_store.verify, provisional=progress)))
    needed += sum(size for _, size, _, _ in payloads)
    if needed > shutil.disk_usage(target.parent).free:
        raise OSError(errno.ENOSPC, f"copy requires at least {needed} bytes", str(target.parent))
    code_changes = [stage for stage, digest in state["code"].items() if current[stage] != digest]
    code_warnings = [
        f"{stage} code changed across copy cut; continuation requires explicit reuse_records=['{stage}']"
        for stage in code_changes
    ]
    scope = dict(through=through, selected=chosen, complete=completed, assessed=list(fits),
                 relatedness=bool(family), family_search=search is not None,
                 pilot_blocks=pilot.initial if pilot else 0,
                 discovery=list(panels), assembly=list(assembled),
                 code_changes=code_changes, code_warnings=code_warnings)
    return plan, payloads, scope, largest


def _copy_bytes(path, dest, length, *, inode=None, distribute=map):
    """Pin a replaceable progress file or copy the committed prefix of a stream."""
    try:
        stream = path if hasattr(path, "fileno") else path.open("rb")
    except FileNotFoundError:
        if inode is None:
            raise
        return False
    with stream, ExitStack() as stack:
        stream.seek(0)
        if inode is not None:
            current = os.fstat(stream.fileno())
            if (current.st_ino, current.st_size) != (inode, length):
                return False
        new = stack.enter_context(dest.open("xb"))
        size = 1 << 20

        def read(offset):
            length_here = min(size, length-offset)
            data = os.pread(stream.fileno(), length_here, offset)
            if len(data) != length_here:
                raise ValueError(f"truncated checkpoint at {path}")
            return data

        # Consume concurrent reads in file order. Separate positioned
        # writes fought over the same destination on shared storage.
        new.writelines(distribute(read, range(0, length, size)))
        new.flush()
        os.fsync(new.fileno())
    return True


def _transfer(source, target, home, state, plan, payloads, scope, *, threads=1):
    from .records import _team, observation_reader
    from .simulator import copy_simulation

    base = home / "input"
    _check_public(base, state["files"], state["stamps"])
    with TemporaryDirectory(dir=target.parent) as tmp, _team(threads) as distribute:
        root = Path(tmp) / "run"
        out = _start(root, None, 30)
        if state["frozen"]:
            shutil.copytree(base, out / "input")
            _check_public(out / "input", state["files"])
        else:
            copy_simulation(base, out / "input", distribute=distribute)
        state["stamps"] = {n: _stamp(out / "input" / n) for n in state["files"]}
        copied = {}
        for name, (path, identity, length, sites, required) in plan.items():
            dest = out / path.name
            _copy_bytes(path, dest, length, distribute=distribute)
            with observation_reader(dest, identity, partial=True, index_bytes=required) as reader:
                reader.verify(distribute=distribute)
            del reader
            copied[name] = sites
        for path, length, key, read in payloads:
            original = Path(path.name) if hasattr(path, "fileno") else path
            dest = out / original.relative_to(home)
            dest.parent.mkdir(parents=True, exist_ok=True)
            _copy_bytes(path, dest, length, distribute=distribute)
            read(dest, key, threads=threads)
        # A transfer selector limits what is copied, not what can be
        # computed. Preserve the original ordered axes and dependencies.
        requested = set(scope["selected"])
        if "relatedness" not in state["code"] and not requested.intersection(state["included"]):
            state["included"] = list(state["contigs"])
        finished = set(scope["complete"])
        origin = dict(directory=str(source), **scope, sites=copied,
                      dependencies=[n for n in copied if n not in requested],
                      partial=[n for n in copied if n not in finished],
                      pending=[n for n in state["contigs"] if n not in copied],
                      bytes=sum(p.stat().st_size for p in out.rglob("*") if p.is_file()))
        state["origin"] = origin
        _publish(out / "run.json", state)
        root.rename(target)
    return origin


def run(source, *, output=None, checkpoints=None, cores=None, memory_limit=None, stop_after=None,
        contigs=None, exclude=None, lanes=None, scratch=None, progress_minutes=None, timeout_s=600,
        reuse_records=None, profile=None, progress=None, budget=None, outlier_rate=None,
        feedback_rounds=None, _command="run"):
    """Initialize, continue and inspect a native or frozen experiment in this process.

    Supply a VCF/BCF or simulation TOML, or a public package, plus output.
    To continue, pass its directory alone. Stop at init or evidence to
    scatter work. By default gather all included observations, fit the
    read laws and publish per-contig quality tables. A callback receives (contig, sites, complete) after a
    durable write or verified resume. Returned counts are newly written sites.
    For process isolation use haploom.api.run or the command line.
    """
    from .invocations import invocation
    from .observations import read_inference
    from .scenario import read_run_config

    source = Path(source).resolve()
    settings = None
    if source.is_dir() and (source / "storage.json").is_file():
        if output and Path(output).resolve() != source:
            raise ValueError("use copy to continue at a different path")
        root = source
    else:
        settings = read_run_config(source)
        run_options = settings.get("run", {})
        _quality_options(settings)
        _family_settings(settings)
        if exclude is None:
            exclude = run_options.get("exclude_contigs")
        if "contigs" in settings["input"]:
            _selection(settings["input"]["contigs"], contigs, exclude)
        if stop_after is None:
            stop_after = run_options.get("stop_after")
        if output is None:
            output = run_options.get("output")
        if checkpoints is None:
            checkpoints = run_options.get("checkpoints")
        if not output:
            raise ValueError("supply output for a new run")
        root = Path(output).resolve()
        if source == root or source in root.parents or root in source.parents:
            raise ValueError("input and output must not overlap")

    limits = settings.get("execution", {}) if settings else {}
    if progress_minutes is None:
        progress_minutes = limits.get("progress_minutes", 5)
    if profile is None:
        profile = limits.get("profile", False)
    if lanes is None:
        lanes = limits.get("contig_lanes")
    if reuse_records is None:
        reuse_records = limits.get("reuse_records")
    if stop_after is not None and stop_after not in RUN_STOPS:
        raise ValueError("choose a supported stop")
    if outlier_rate is not None:
        from .family_stage import _check_outlier
        if stop_after not in ("relatedness", "discovery", "assembly"):
            raise ValueError("use --outlier-rate with a relatedness, discovery or assembly stop")
        _check_outlier(outlier_rate)
    if feedback_rounds is not None:
        from .scenario import _normalize_feedback_rounds
        if stop_after != "assembly":
            raise ValueError("use --feedback-rounds with an assembly stop")
        feedback_rounds = _normalize_feedback_rounds(feedback_rounds)
    if not 0 <= progress_minutes < math.inf or not 0 < timeout_s < math.inf:
        raise ValueError("expected nonnegative progress minutes and positive timeout seconds")
    if lanes is not None and (not isinstance(lanes, int) or isinstance(lanes, bool) or lanes < 1):
        raise ValueError("lanes must be a positive integer")
    if budget is not None:
        if cores is not None or memory_limit is not None or scratch is not None:
            raise ValueError("supply a shared budget or run limits, not both")
    else:
        budget = NodeBudget.application(cores if cores is not None else limits.get("cores"),
                                        memory_limit if memory_limit is not None else limits.get("memory_limit"),
                                        scratch=scratch if scratch is not None else limits.get("scratch"))
    home = _start(root, checkpoints, timeout_s)
    opts = dict(source=str(source), checkpoints=str(home), stop=stop_after, contigs=contigs, exclude=exclude,
                scratch=str(budget.scratch), outlier_rate=outlier_rate, feedback_rounds=feedback_rounds,
                progress_minutes=progress_minutes, timeout_s=timeout_s, lanes=lanes, profile=profile)
    with invocation(root, _command, budget, options=opts) as note, (home / "layout.json").open("r+b") as claim:
        state, selected, code = _initialize(home, source, settings, budget, note, reuse_records, contigs,
                                            exclude, timeout_s, claim, stop_after)
        report_names = selected if stop_after == "quality" else state["included"]
        shard = False
        if stop_after in ("discovery", "assembly"):
            names = state["included"]
            if contigs is not None:
                requested = set(contigs)  # validated at initialization
                names = [c for c in state["contigs"] if c in requested]
                report_names = [c for c in state["included"] if c in requested]
                # A fresh joint fit still needs every configured chromosome.
                # Only a committed family allows a bounded upstream selection.
                shard = names != state["included"] and (home/"relatedness"/"families").is_file()
                if shard:
                    selected = names
        if stop_after == "assembly":
            asm_settings = settings if settings is not None else read_inference(home/"input")
            assembly_options = _assembly_options(asm_settings, feedback_rounds=feedback_rounds,
                                                 saved=state.get("assembly_options"))
        result = dict(directory=str(root), contigs=selected, included=state["included"], stage="init",
                      state="stopped", written={})

        def saved(name, sites, complete):
            # The durable group header is itself the evidence of progress.
            # No run lock acquisition while the writer owns its CPU and RAM.
            note.event("evidence", contig=name, sites=sites, state="published" if complete else "progress")
            if progress is not None:
                progress(name, sites, complete)

        def completed():
            with _workload(budget, 1, budget.capacity, timeout_s) as client, client.setup():
                rows = _snapshot(home, state, report_names)
                return {name: row for name, row in rows.items() if row["state"] == "complete"}

        if stop_after != "init":
            # The report verifies each included payload even when all
            # its tables are intact. A family fit can also require excluded
            # chromosomes. Check them through the observation reader once.
            gather = stop_after != "evidence"
            family = stop_after in ("relatedness", "discovery", "assembly")
            ready = completed() if gather and "evidence" in state["code"] else {}
            # Only defer verification to a report when this invocation
            # can finish every remaining input. A shard can be partial.
            if set(report_names).difference(ready, selected):
                ready = {}
            remaining = [name for name in selected if name not in ready]
            if remaining:
                start = monotonic()
                written = _evidence(home, state, remaining, code["evidence"], budget, progress_minutes,
                                    timeout_s, saved, lanes or budget.cpus)
                note.event("evidence", state="complete", wall_seconds=monotonic() - start, written=written)
                result.update(written=written, stage="evidence")
            if gather and (len(ready) == len(report_names) or len(completed()) == len(report_names)):
                target = root / "results" / _key(report_names)
                start = monotonic()
                # An excluded-only request has raw checkpoints but no pooled report.
                products = (report(root, target, budget=budget, contigs=report_names,
                                   timeout_s=timeout_s, stage="evidence", reuse_records=state["reuse"] or ["none"])
                            if report_names else dict(files=[], written=0, reused=0))
                if ready:
                    for name in selected:
                        if name in ready:
                            saved(name, ready[name]["sites"], True)
                    if not remaining:
                        note.event("evidence", state="complete", verified_by="report", written={})
                note.event("observations", wall_seconds=monotonic() - start,
                           written=products["written"], reused=products["reused"])
                from . import quality_stage

                assessed = quality_stage._publish(home, root, selected if family else report_names, budget, timeout_s,
                                                  state=state, configured=family, lanes=lanes, note=note,
                                                  flag_names=report_names)
                result.update(stage="quality", state="complete", output=str(target) if report_names else None,
                              reports=products["files"], quality=assessed["contigs"],
                              flagged_libraries=assessed["flagged_libraries"])
                publish_ties = bool(report_names)
                if family:
                    from .family_stage import _fit
                    fit, linkage = _fit(root, state, budget, outlier_rate, assessed, timeout_s, note, shard=shard)
                    result.update(stage="relatedness", relatedness=fit)
                    if stop_after in ("discovery", "assembly"):
                        from . import local_stage

                        panels, ambiguity = local_stage._publish(
                            home, state, names, root / "discovery", budget=budget, linkage=linkage,
                            timeout_s=timeout_s, note=note, lanes=lanes)
                        result.update(stage="discovery", discovery=panels, discovery_ambiguity=ambiguity)
                        if stop_after == "assembly":
                            per, summary = _assemble(home, root, state, names, assembly_options,
                                                     code, budget, timeout_s, lanes, note, progress_minutes, linkage)
                            publish_ties = summary is not None
                            result.update(stage="assembly", assembly=per, assembly_summary=summary)
                if publish_ties:
                    q_dirs = {
                        c: Path(assessed["contigs"][c]["output"]) for c in report_names if c in assessed["contigs"]
                    }
                    # Earlier stops and shard invocations must not replace
                    # a full selection with just this call's completed work.
                    family_dir = root / "results" / _key(state["contigs"]) / "relatedness"
                    discovery_dirs = {c: root / "discovery" / _product(home, state, c)[0].stem
                                      for c in report_names}
                    asm_dir = _assembly_output(root, state, report_names)
                    if stop_after not in ("discovery", "assembly") and not (asm_dir/"tables.json").is_file():
                        asm_dir = root/"assembly"
                    result["ties"] = _publish_ties(
                        target / "ties", budget, timeout_s, quality_dirs=q_dirs, fam_dir=family_dir,
                        disc_dirs=discovery_dirs, asm_dir=asm_dir, asm_names=report_names,
                        mirror=root / "ties" if report_names == state["included"] else None,
                    )
        if reuse_records is not None:
            with _exclusive(home, timeout_s):
                current = _state(home)
                if current["reuse"] != state["reuse"]:
                    current["reuse"] = state["reuse"]
                    _publish(home / "run.json", current)
        note.finish(result["state"], stage=result["stage"], written=result["written"])
        return result


def assembly(source, *, output=None, contigs=None, cores=None, memory_limit=None, lanes=None,
             scratch=None, timeout_s=600, reuse_records=None, outlier_rate=None,
             feedback_rounds=None, progress_minutes=None, budget=None):
    """Assemble the requested chromosomes. Each receipt names its report directory.

    A strict subset publishes independently. Use report for a combined view
    of committed shards or omit contigs to fit and publish the included set.
    """
    return run(source, output=output, contigs=contigs, cores=cores, memory_limit=memory_limit,
               lanes=lanes, scratch=scratch, timeout_s=timeout_s, reuse_records=reuse_records,
               outlier_rate=outlier_rate, feedback_rounds=feedback_rounds, budget=budget,
               progress_minutes=progress_minutes, stop_after="assembly", _command="assembly")["assembly"]
