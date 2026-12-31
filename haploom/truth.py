"""Private simulator evidence on one chromosome, separate from observations.

samples are the public aliases. observed_rows index the full private pedigree
in the experiment manifest. sample_indices and marker_indices always refer to
the original observed axes, even after repeated projections.

The two mosaic tables (source, founder) and the flip table have two rows
per *generated* individual, including hidden parents. Copy 2*i + slot owns
the slice offsets[copy]:offsets[copy+1]. A path uses right-continuous bp
starts and stable, zero-based haploid labels. The first 2*founder_count
source paths are the founder mosaics. A flip toggles the inherited source
base at a marker index on the current grid.

Gamete g = 2*(i - founder_count) + slot has initial_copy.flat[g], physical
crossover events and effective track switches, each with its own offsets.
Empty event lists are retained. gamete_index links an observed child's
gamete to g. gamete_child indexes the current sample axis, gamete_parent
the full pedigree. Slots are zero-based and preserve parent order.
"""

import zipfile

import numpy as np

from ._arrays import marker_positions

_VERSION = 1


def _pack(rows, dtype):
    """Flatten variable-length vectors, preserving empty rows."""
    offsets = np.empty(len(rows) + 1, np.int64)
    offsets[0] = 0
    lengths = np.fromiter(map(len, rows), np.int64, count=len(rows))
    np.cumsum(lengths, out=offsets[1:])
    return offsets, np.concatenate(rows, dtype=dtype) if rows else np.empty(0, dtype)


def _sample_gametes(data):
    rows = data["observed_rows"]
    first = int(data["founder_count"])
    child = np.repeat(np.flatnonzero(rows >= first), 2)
    slot = np.tile(np.array([0, 1], np.int8), len(child) // 2)
    index = 2 * (rows[child] - first) + slot
    data.update(gamete_index=index, gamete_child=child, gamete_slot=slot,
                gamete_parent=data["parent_rows"].ravel()[index], gamete_cohort=data["cohort"][child])


def _inheritance(data, lineage):
    for name, paths in (("source", lineage.sources), ("founder", lineage.founders)):
        starts, labels = zip(*paths, strict=True)
        data[name + "_offsets"], data[name + "_start_bp"] = _pack(starts, np.float64)
        data[name + "_copy"] = np.concatenate(labels, dtype=np.int32)
    data["flip_offsets"], data["flip_markers"] = _pack(lineage.flips, np.int64)
    data["crossover_offsets"], data["crossover_bp"] = _pack(lineage.events, np.float64)
    data["switch_offsets"], data["switch_bp"] = _pack(lineage.switches, np.float64)
    data["initial_copy"] = lineage.starts
    _sample_gametes(data)


def _structure(data, panel, paths):
    layout = panel.structure
    if layout is not None:
        variants = layout.variants
        data["variant_kind"] = np.asarray([v.kind for v in variants], dtype=str)
        for name in ("start", "end", "target"):
            data["variant_" + name + "_bp"] = np.asarray([getattr(v, name) for v in variants], np.int64)
        data["variant_anchor_bp"] = layout.anchor
        data["source_carries"] = layout.carriers
        data["paralog_offsets"], data["paralog_markers"] = panel.paralogs
        # The anchor can fall between observed markers. Use the original
        # physical path even if a later projection drops the entire region.
        founders, rows = int(data["founder_count"]), data["observed_rows"]
        founder = np.empty((2 * founders, len(variants)), bool)
        sample = np.empty((len(rows), 2, len(variants)), bool)
        for h in range(len(founder)):
            founder[h] = layout.carries(paths[h])
        for i, row in enumerate(rows):
            sample[i, 0] = layout.carries(paths[2 * row])
            sample[i, 1] = layout.carries(paths[2 * row + 1])
        data.update(founder_carries=founder, sample_carries=sample)
    collapsed = panel.collapsed
    if collapsed is not None:
        data.update(collapsed_start_bp=collapsed.start, collapsed_end_bp=collapsed.end,
                    collapsed_carriers=collapsed.carriers, psv=panel.psv)


# One Zstandard job per 4 Mi cells of truth, with a controller lease
# per helper. At 60 M and 338 M cells eight jobs were within 0.03 s
# and 0.06 s of sixteen. Leave remaining cores available for BCF.
_CODEC_BYTES = 8 << 20


def compression_lanes(cells):
    from compression.zstd import CompressionParameter

    return min(8, cells >> 22, CompressionParameter.nb_workers.bounds()[1])


def write_truth(path, plan, truth, *, helpers=0):
    """Write a fresh, pickle-free NPZ for a single Experiment.draw result.

    Dense fields use [sample, marker, copy], [sample, marker] for cell
    marks and [source copy, marker] for source_haplotypes. copies contains
    duplicated bases (-1 absent). collapsed holds diploid counts by segment.
    Optional biological and read fields are omitted when unset. Store
    private donor names even when the corresponding sample is unsequenced.
    The caller publishes the file together with the experiment manifest.
    """
    panel = truth.panel
    axis, bp = panel.axis, panel.positions
    factors = plan.reads.factors
    names = (*plan.observed, *plan.reads.extra)
    donors = [names[d] if d >= 0 else "" for d in factors.donor]
    data = dict(
        truth_version=np.int64(_VERSION), contig=axis.contig, first_bp=axis.first, last_bp=axis.last,
        length_morgans=axis.length, positions_bp=bp, positions_morgans=axis.morgans(bp),
        samples=np.asarray(plan.samples, dtype=str), observed_rows=plan.observed_rows,
        sample_indices=np.arange(len(plan.samples)), marker_indices=np.arange(len(bp)),
        cohort=plan.cohort[plan.observed_rows], parent_rows=plan.parent_rows, founder_count=len(plan.founders),
        alleles=truth.alleles, source_haplotypes=panel.alleles,
        source_population=np.asarray(plan.populations, dtype=str),
        source_id=np.arange(len(plan.populations), dtype=np.int32), total_sources=len(plan.populations),
        reference_derived=panel.reference_derived, spurious=panel.spurious, dropped_positions_bp=panel.dropped,
        depth_factor=factors.depth_factor, library_error_factor=factors.error_factor,
        duplicate_rate=factors.duplicate, exogenous_share=factors.exogenous,
        contamination_share=factors.share, contamination_donor=np.asarray(donors, dtype=str),
    )
    for key in ("present", "copies", "collapsed"):
        value = getattr(truth, key)
        if value is not None:
            data[key] = value
    for key in ("injected", "replaced", "systematic", "missed"):
        value = getattr(truth.reads, key)
        if value is not None:
            data[key] = value
    _inheritance(data, truth.lineage)
    _structure(data, panel, truth.lineage.sources)
    # Python 3.14's Zstandard codec keeps the NPZ arrays directly
    # readable by NumPy and bounds time spent packing long chromosomes.
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_ZSTANDARD, compresslevel=1) as archive:
        for key, value in data.items():
            array = np.asarray(value)
            with archive.open(key + ".npy", "w", force_zip64=True) as stream:
                # Python 3.14 exposes the worker option on the codec,
                # but ZipFile only forwards a level. Keep its standard
                # member, CRC and ZIP64 writer. Workers serve one stream.
                workers = min(helpers, array.nbytes // _CODEC_BYTES)
                if workers:
                    from compression.zstd import CompressionParameter as P, ZstdCompressor

                    stream._compressor = ZstdCompressor(options={P.compression_level: 1, P.nb_workers: workers})
                np.lib.format.write_array(stream, array, allow_pickle=False)


def read_truth(path, *, fields=None):
    """Load one private record, or just the requested fields present in it.

    A string requests one field. Always check the version, including for
    an empty selection. Unrequested arrays are never decompressed.
    """
    with np.load(path, allow_pickle=False) as archive:
        version = archive["truth_version"] if "truth_version" in archive.files else None
        if version is None or int(version) != _VERSION:
            raise ValueError("unknown simulator truth version")
        if isinstance(fields, str):
            fields = (fields,)
        wanted = None if fields is None else set(fields)
        return {name: version if name == "truth_version" else archive[name]
                for name in archive.files if wanted is None or name in wanted}


def _retained_markers(data, name, inverse):
    """Remove filtered flip or paralog indices, preserving every owner row."""
    projected = inverse[data[name + "_markers"]]
    keep = projected >= 0
    counts = np.empty(len(keep) + 1, np.int64)
    counts[0] = 0
    np.cumsum(keep, out=counts[1:])
    data[name + "_offsets"] = counts[data[name + "_offsets"]]
    data[name + "_markers"] = projected[keep]


def project_truth(full, samples, positions_bp):
    """Select unique sample aliases in order and an increasing marker subset.

    Return a new mapping. The full record is unchanged and is still the
    founder scoring grid. Invariant arrays may be shared. Physical paths,
    event records, structures and hidden ancestry survive any projection.
    Cell arrays, source alleles, marker indices and observed gamete links
    use the retained axes. Unknown or repeated identifiers raise ValueError.
    """
    names = tuple(samples)
    by_name = {s: i for i, s in enumerate(full["samples"])}
    if len(names) != len(set(names)) or any(s not in by_name for s in names):
        raise ValueError("expected unique sample names present in truth")
    rows = np.array([by_name[s] for s in names], np.int64)
    bp = np.asarray(positions_bp)
    if bp.shape != (0,):
        bp = marker_positions(positions_bp)
    grid = full["positions_bp"]
    columns = np.searchsorted(grid, bp)
    if np.any(columns >= len(grid)) or not np.array_equal(grid[columns], bp):
        raise ValueError("marker positions absent from truth")

    data = dict(full)
    change_rows = names != tuple(full["samples"])
    change_sites = len(columns) != len(grid)
    if change_rows:
        for key in ("samples", "observed_rows", "sample_indices", "cohort", "sample_carries", "collapsed",
                    "depth_factor", "library_error_factor", "duplicate_rate", "exogenous_share",
                    "contamination_share", "contamination_donor"):
            if key in data:
                data[key] = full[key][rows]
        _sample_gametes(data)
    if change_sites:
        for key in ("positions_bp", "positions_morgans", "marker_indices", "reference_derived", "spurious",
                    "systematic", "psv"):
            if key in data:
                data[key] = full[key][columns]
        data["source_haplotypes"] = full["source_haplotypes"][:, columns]
        inverse = np.full(len(grid), -1, np.int64)
        inverse[columns] = np.arange(len(columns))
        _retained_markers(data, "flip", inverse)
        if "paralog_markers" in data:
            _retained_markers(data, "paralog", inverse)
    if change_rows or change_sites:
        # Gather directly into the result, avoiding an intermediate [new N, full L] array.
        cells = np.ix_(rows, columns)
        for key in ("alleles", "present", "copies", "injected", "replaced", "missed"):
            if key in data:
                data[key] = full[key][cells]
    return data


def _path(data, table, copy):
    first, stop = data[table + "_offsets"][copy:copy + 2]
    return data[table + "_start_bp"][first:stop], data[table + "_copy"][first:stop]


def founder_alleles(data):
    """Stock alleles int8[2 * founder_count, sites] in the emitted REF/ALT coding.

    The source panel already accounts for the reference branch. Neither
    mutation in a later transmission nor structural absence recodes a row.
    """
    bp = data["positions_bp"]
    result = np.empty((2 * int(data["founder_count"]), len(bp)), np.int8)
    sites = np.arange(len(bp))
    for copy in range(len(result)):
        starts, labels = _path(data, "source", copy)
        source = labels[np.searchsorted(starts, bp, side="right") - 1]
        result[copy] = data["source_haplotypes"][source, sites]
    return result


def founder_copies(data):
    """Observed primary homologue counts on the founder_alleles axes, int32.

    Count both copies of each observed row, including any sequenced
    founders. A projected record uses its current rows and positions.
    Deletions mask the affected founder cells. Duplications, mutations
    and read depth do not change which primary chromosome was inherited.

    Requires positions_bp, observed_rows, founder_count and the founder
    path table. Include variant_kind, variant_start_bp, variant_end_bp and
    founder_carries when present. No sample-by-marker arrays are needed.
    """
    bp = data["positions_bp"]
    rows = data["observed_rows"]
    counts = np.zeros((2*int(data["founder_count"]), len(bp)), np.int32)

    # Flatten just the selected physical paths, retaining their boundaries.
    # Several switches can land between the same two retained markers.
    copies = (2*rows[:, None] + np.arange(2)).ravel()
    offsets = data["founder_offsets"]
    start = offsets[copies]
    sizes = offsets[copies+1] - start
    first = sizes.cumsum() - sizes
    index = np.repeat(start-first, sizes)
    index += np.arange(len(index))
    labels = data["founder_copy"][index]
    at = np.searchsorted(bp, data["founder_start_bp"][index])
    use = at < len(bp)
    np.add.at(counts, (labels[use], at[use]), 1)
    use[first] = False
    np.subtract.at(counts, (labels[np.flatnonzero(use)-1], at[use]), 1)

    # The same difference array can exclude deleted [start, end) spans.
    # Subtract the full number of observed copies inside each carried
    # deletion. No founder can have more. After the sum, clamping negative
    # counts to zero masks precisely those cells without a dense mask.
    if "variant_kind" in data:
        deleted = np.flatnonzero(data["variant_kind"] == "deletion")
        if len(deleted):
            lo = np.searchsorted(bp, data["variant_start_bp"][deleted])
            hi = np.searchsorted(bp, data["variant_end_bp"][deleted])
            for edge, sign in ((lo, -1), (hi, 1)):
                hit = (lo < hi) & (edge < len(bp))
                carried = data["founder_carries"][:, deleted[hit]]
                np.add.at(counts, (slice(None), edge[hit]),
                          np.multiply(carried, sign*2*len(rows), dtype=np.int32))
    np.cumsum(counts, axis=1, dtype=np.int32, out=counts)
    np.maximum(counts, 0, out=counts)
    return counts


def painting(data, row, *, source=False):
    """Merged diploid chunks for one observed row, in founder or source copies.

    Return half-open marker-index starts and ends and int32 labels[chunks,2].
    Continuous changes between two retained markers need no extra chunk.
    """
    bp = data["positions_bp"]
    first = 2 * data["observed_rows"][row]
    table = "source" if source else "founder"
    paths = [_path(data, table, first + slot) for slot in (0, 1)]
    cuts = np.concatenate([starts for starts, _ in paths])
    begin = np.unique(np.searchsorted(bp, cuts))
    begin = begin[begin < len(bp)]
    labels = np.empty((len(begin), 2), np.int32)
    if not len(begin):
        return begin, begin.copy(), labels
    for slot, (starts, ids) in enumerate(paths):
        labels[:, slot] = ids[np.searchsorted(starts, bp[begin], side="right") - 1]
    changed = np.r_[True, (labels[1:] != labels[:-1]).any(axis=1)]
    begin = begin[changed]
    return begin, np.r_[begin[1:], len(bp)], labels[changed]
