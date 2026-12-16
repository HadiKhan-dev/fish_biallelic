"""Format released contract records into per-contig files and the export manifest.

Owns founder, sample and manifest formatting; never computes release or reads source observations.
Method: docs/methods/export.md. Products use the input sample order and published column schemas.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

import numpy as np

from ...contracts.assembly import collect_release_tables, compact_continuation_record
from ...contracts.samples import input_rows
from ...core.concurrency import live_threads
from ...core.errors import InvariantError
from ...core.files import staged_path
from ...core.release import writer_release
from ..reports.tables import record_mapping, write_json
from .founders import component_record, write_founder_tracks, write_founder_vcf, write_identity_flags
from .records import COMMON_ALLELE_RULE, FOUNDER_IDENTITY_FILE, RULE_DESCRIPTIONS, ExportConfig, project_sites
from .samples import write_sample_phase
from .vcf import place, suffix

if TYPE_CHECKING:
    from ...contracts.assembly import FounderRelease
    from ...contracts.phase import PhasedSamples
    from ...contracts.release import ReleasedSites

SCHEMA = "released-allele-export-v4"


def _released_alleles(calls: np.ndarray) -> bool:
    """Every entry is -1 (unknown), 0 or 1 (min/max: no temporaries the size of the calls)."""
    return calls.size == 0 or (int(calls.min()) >= -1 and int(calls.max()) <= 1)


def write_manifest(
    destination: Path,
    checkpoint_root,
    *,
    synthetic: bool,
    reference: str | None,
    contigs: list[dict],
    settings: ExportConfig | None = None,
    analysis: dict | None = None,
) -> dict:
    """Write this release's DEST/manifest.json last, atomically, and return it.

    ``settings`` describes optional VCF products; track-only callers may omit it.
    """
    manifest = dict(
        schema=SCHEMA,
        release=writer_release(),
        checkpoint_root=str(Path(checkpoint_root).resolve()),
        coordinate_system="1-based input SNP positions",
        unknown_allele=".",
        founder_identity="chromosome AND release-segment local; H0 across segments is not an identity",
        unobserved_founder_alleles=(
            "released founder alleles that no painted carrier observes (no "
            "sample whose published painting names the founder there has read depth) are '.'; "
            "counts per contig (unobserved_founder_alleles) and component "
            "(withheld_unobserved_alleles)"
        ),
        sample_phase=(
            "PS resets at supported component boundaries and after each undetermined phase "
            "boundary of the sample (family phase); a site whose displayed frame is "
            "undetermined is unphased; no invented phase qualities"
        ),
        synthetic_alleles=synthetic,
        reference_vcf=reference,
        contigs=contigs,
    )
    if analysis is not None:
        manifest["analysis"] = analysis
    if settings is not None:
        manifest.update(
            products=list(settings.products),
            format=settings.file_format,
            site_set=(
                "full length: every input biallelic SNP that reached the site-quality filter (FILTER PASS = "
                "kept, else the applied rules that removed the site)"
                if settings.full_length
                else "the sites the site-quality filter kept (FILTER '.')"
            ),
            omitted_records=(
                "records the loader drops never reach the site filter and are not written: "
                "non-biallelic records (r0) and biallelic SNPs sharing a position"
            ),
            founder_columns=(
                "cC_Hk = founder row k of release segment C of the chromosome; source_component "
                "and segment_index identify its inference component and local segment. A column "
                "has calls only inside its segment's span and is '.' outside it"
            ),
            founder_identity_flags=(
                "founder_identity.csv: junctions where a founder row copies other rows' "
                "prepared local rows on both sides with disjoint partner sets "
                "(local_duplicate_partner_change): no local content of the row's own carries "
                "it across. Diagnostic only: no routing, call, column or break changes; not a "
                "calibrated identity confidence, and absence is no identity certificate"
            ),
            founder_continuity=(
                "live assembly alternatives split founder columns/tracks at unsupported "
                "continuity; unmatched evaluated final local content is withheld. "
                "Computational count overflow is count_unverified; unperformed source continuation is "
                "continuation_unverified. Both preserve calls and record the unperformed scope. "
                "Uncertainty intervals use observed 1-based SNP positions"
            ),
        )
        if settings.full_length:
            manifest["filters"] = dict(PASS="kept by the site-quality filter", **RULE_DESCRIPTIONS)
            manifest["common_allele"] = (
                COMMON_ALLELE_RULE + "; assembly ambiguity additionally withholds "
                "unmatched rows and unexplored source spans, including r5 sites"
            )
    write_json(Path(destination) / "manifest.json", manifest)
    return manifest


SEGMENT_METADATA = (
    "source_component",
    "segment_index",
    "block_start",
    "block_stop",
    "source_founder_rows",
    "withheld_ambiguous_alleles",
    "r5_withheld_rows",
)


def export_records(
    destination: Path,
    contig: str,
    *,
    settings: ExportConfig,
    sites: ReleasedSites | None = None,
    founders: FounderRelease | None = None,
    phase: PhasedSamples | None = None,
    input_sample_ids: Sequence[str] | None = None,
    synthetic: bool = False,
    index: bool = True,
    map_work=None,
    sample_header: str = "",
) -> dict:
    """Render contract records and the product-dependent manifest entry.

    All release calls, identity flags and site decisions already exist. Kept-only
    projection changes only formatting. Raises InvariantError for a missing required
    product or an inconsistent axis. Writes only files under destination.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    products = tuple(settings.products)
    file_format = settings.file_format
    need_founders = bool({"founders", "tracks"} & set(products))
    need_sites = bool({"founders", "samples"} & set(products))
    if (
        (need_founders and founders is None)
        or (need_sites and sites is None)
        or ("samples" in products and phase is None)
    ):
        raise InvariantError(f"{contig}: missing released export record")

    stem = quote(contig, safe="")
    projected = project_sites(sites, full_length=settings.full_length) if need_sites and sites is not None else None
    last_position = int(projected.positions[-1]) if projected is not None and len(projected.positions) else 0

    stage = "founder_refit"
    panels = metadata = withheld = exported_records = None
    vcf_name = stem + ".founders" + suffix(file_format) if "founders" in products else None
    track_name = f"{stem}.tracks.csv.gz" if "tracks" in products else None
    components = []
    if need_founders:
        assert founders is not None
        panels = []
        for segment in founders.segments:
            positions = np.asarray(segment.positions, dtype=np.int64)
            calls = np.asarray(segment.calls, dtype=np.int8)
            if calls.ndim != 2 or calls.shape[1] != len(positions) or not _released_alleles(calls):
                raise InvariantError(f"{contig}: founder call/position axes are inconsistent")
            panels.append((positions, calls))
        tables, seg_indices = collect_release_tables(founders)
        exported_records = {
            "ambiguity": [record_mapping(rec) for rec in tables["ambiguity"]],
            "continuation_unverified": [
                record_mapping(compact_continuation_record(rec)) for rec in tables["continuation_unverified"]
            ],
            "count_unverified": [record_mapping(rec) for rec in tables["count_unverified"]],
        }
        metadata = [
            {
                **{name: record_mapping(getattr(segment, name)) for name in SEGMENT_METADATA},
                "ambiguity_indices": list(amb_idx),
                "continuation_unverified_indices": list(cont_idx),
                "count_unverified_indices": list(cnt_idx),
            }
            for segment, amb_idx, cont_idx, cnt_idx in zip(
                founders.segments,
                seg_indices["ambiguity"],
                seg_indices["continuation_unverified"],
                seg_indices["count_unverified"],
                strict=True,
            )
        ]
        withheld = [segment.withheld_unobserved_alleles for segment in founders.segments]
        for component, (positions, calls) in enumerate(panels):
            components.append(
                component_record(
                    contig,
                    component,
                    positions,
                    calls,
                    stage,
                    track_name,
                    vcf_name,
                    withheld[component],
                    metadata[component],
                )
            )

    def write_founders():
        assert vcf_name is not None and projected is not None
        with staged_path(destination / vcf_name) as temporary:
            write_founder_vcf(
                temporary,
                projected,
                panels,
                stage,
                synthetic=synthetic,
                file_format=file_format,
                withheld=withheld,
                release_segments=metadata,
                release_records=exported_records,
                threads=live_threads(),
            )
            return place(
                temporary,
                destination / vcf_name,
                file_format=file_format,
                last_position=last_position,
                index=index,
                threads=live_threads(),  # re-read: the share may have grown while writing
            )

    def write_tracks():
        assert track_name is not None
        write_founder_tracks(destination / track_name, contig, panels)
        return [track_name]

    def write_samples():
        assert phase is not None and projected is not None
        calls = np.asarray(phase.calls)
        if not _released_alleles(calls):
            raise InvariantError("unexpected final allele encoding")
        filename = stem + ".samples" + suffix(file_format)
        offsets, raw_breaks = phase.phase_break_offsets, phase.phase_breaks
        rows = input_rows(phase.sample_ids, input_sample_ids)
        names = tuple(phase.sample_ids) if rows is None else tuple(map(str, input_sample_ids))
        breaks = (
            None
            if len(raw_breaks) == 0 and len(offsets) - 1 == len(names)
            else [raw_breaks[offsets[row] : offsets[row + 1]] for row in range(len(offsets) - 1)]
        )
        with staged_path(destination / filename) as temporary:
            write_sample_phase(
                temporary,
                projected,
                np.asarray(phase.positions),
                calls,
                np.asarray(phase.component_ids),
                names,
                synthetic=synthetic,
                file_format=file_format,
                sample_rows=rows,
                phase_breaks=breaks,
                frame_undetermined=phase.frame_undetermined,
                threads=live_threads(),
                extra_header=sample_header,
            )
            return place(
                temporary,
                destination / filename,
                file_format=file_format,
                last_position=last_position,
                index=index,
                threads=live_threads(),  # re-read: the share may have grown while writing
            )

    writers = [
        writer
        for product, writer in (("founders", write_founders), ("tracks", write_tracks), ("samples", write_samples))
        if product in products
    ]
    parts = [writer() for writer in writers] if map_work is None else map_work(lambda writer: writer(), writers)
    files = [name for names in parts for name in names]
    entry: dict = dict(contig=contig, files=files, founder_components=components)
    if withheld is not None:
        entry["unobserved_founder_alleles"] = int(sum(withheld))
    if projected is not None:
        entry["sites"] = projected.summary()
    if need_founders:
        assert founders is not None
        entry["refit_ambiguous_alleles"] = int(founders.refit_ambiguous_alleles)
        entry["files"].append(FOUNDER_IDENTITY_FILE)
        entry["founder_identity_flags"] = len(founders.identity_flags)
        entry.update(
            assembly_release_work_counters=dict(founders.work_counters),
            founder_continuity_breaks=int(founders.founder_continuity_breaks),
            assembly_ambiguous_alleles=int(founders.assembly_ambiguous_alleles),
            assembly_ambiguity_metadata=founders.assembly_ambiguity_metadata,
            assembly_continuation_unverified_records=int(founders.assembly_continuation_unverified_records),
            assembly_count_unverified_records=int(founders.assembly_count_unverified_records),
            ambiguity_records=[] if exported_records is None else exported_records["ambiguity"],
            continuation_unverified_records=(
                [] if exported_records is None else exported_records["continuation_unverified"]
            ),
            count_unverified_records=[] if exported_records is None else exported_records["count_unverified"],
        )
    return entry


def _read_identity_flags(results, contig: str):
    """Read only the small identity_flags list from a checked release record when possible."""
    reader = getattr(results, "release_identity_flags", None)
    if reader is not None:
        flags = reader(contig)
        if flags is None:
            raise InvariantError(f"{contig}: missing released founder identity flags")
        return flags
    release = results.release(contig)
    if release is None:
        raise InvariantError(f"{contig}: missing released founder identity flags")
    return release.identity_flags


def write_founder_identity(destination: Path, results, contigs, products, *, collected=None, map_work=None) -> Path | None:
    """Gather the checked release flags for both pipeline export and standalone re-export."""
    if not {"founders", "tracks"}.intersection(products):
        return None

    def record(contig):
        return contig, "founder_refit", _read_identity_flags(results, contig)

    if collected is not None:
        records = collected
    elif map_work is not None:
        records = map_work(record, contigs)
    else:
        records = map(record, contigs)

    return write_identity_flags(Path(destination) / FOUNDER_IDENTITY_FILE, records)
