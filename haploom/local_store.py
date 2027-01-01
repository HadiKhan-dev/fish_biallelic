"""Persist and report one chromosome of local founder hypotheses.

Block, column, sample, candidate and founder ordinals are zero-based.
Each block spans [start, stop) on the retained axis. Projected columns
index that axis through LocalResult.indices. Founder rows are local to
one candidate and fit. Neither order nor tied rank implies continuity.
"""

import csv
import fcntl
import json
import os
from array import array
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from io import StringIO
from itertools import repeat
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import records, runs
from .local import ContigPanels, LargerPanel, LocalResult, PanelRoom, archive_rows
from .local_release import Calibration, CalibrationTerms, LocalRelease
from .local_search import LocalCandidate, PanelSearch, _tie
from .observation_law import CopySupport, PilotScores
from .quality_report import _cell
from .quality_store import _metadata, _named

# One binding, B discoveries, B selections and a final calibration. Each
# uses the records codec's payload header and data-before-commit sync.
_VERSION = b"HLLOC011"


def has_commit(path, version=_VERSION) -> bool:
    """The first published frame owns this revision. Validate data on use."""
    try:
        with Path(path).open("rb", buffering=0) as file:
            return file.read(len(version)+1) == version + records._DONE
    except FileNotFoundError:
        return False


@dataclass(frozen=True)
class ProgressInfo:
    """Counts of committed frames. The saved block ordinals may have gaps."""
    key: object = None
    blocks: int = 0
    initial: int = 0
    selected: int = 0
    bytes: int = 0
    complete: bool = False
    arrays: int = 0


def _index(file, entry):
    return json.loads(records._checked(file.fileno(), entry))


def _decode(file, entry, distribute):
    return _unpack(file, _index(file, entry)[1], distribute)


def _unpack(file, packed, distribute):
    return _metadata(records._load(packed, file.fileno(), distribute), writing=False)


def _snapshot(file, key):
    # Walk committed headers exactly once. Only the binding and last
    # committed index need decoding for status, array sizing and copy.
    frames = list(records._frames(file, _VERSION))
    if not frames:
        return ProgressInfo(), (), ()
    end, last = frames[-1]
    if end > os.fstat(file.fileno()).st_size:
        raise ValueError("incomplete local panel checkpoint")
    saved, spans = _decode(file, frames[0][1], map)
    if key is not None and saved != key:
        raise ValueError("local panel identity differs from the requested fit")
    n, count = len(spans), len(frames)-1
    if count > 2*n+1:
        raise ValueError("unexpected frame after local calibration")
    info = ProgressInfo(saved, n, min(count, n), min(n, max(0, count-n)),
                        end, count == 2*n+1, _index(file, last)[0])
    return info, spans, frames[1:]


def progress_info(path, key=None) -> ProgressInfo:
    """Snapshot available bytes without touching compressed data or an unfinished frame."""
    try:
        with Path(path).open("rb") as file:
            return _snapshot(file, key)[0]
    except FileNotFoundError:
        return ProgressInfo()


def verify_progress(path, key, *, threads=1) -> ProgressInfo:
    """Verify a read-only, possibly partial copy, one committed frame at a time."""
    with Path(path).open("rb") as file, records._team(threads) as distribute:
        info, _, frames = _snapshot(file, key)
        if not info.bytes:
            raise ValueError("incomplete local panel checkpoint")
        for _, entry in frames:
            _, packed, *fold = _index(file, entry)
            _unpack(file, packed, distribute)
            if fold:
                for item in fold[0][-2:]:
                    _unpack(file, item, distribute)
        return info


def _release(value):
    if value is None:
        return None
    data = _named(LocalRelease, value)
    search = _named(PanelSearch, data["search"])
    search["candidates"] = tuple(LocalCandidate(*row) for row in search["candidates"])
    data["search"] = PanelSearch(**search)
    data["exposure"] = CopySupport(*data["exposure"])
    if data["failure_probability"] is None:
        # The first and second passes both precede pooled calibration.
        data["failure_probability"] = np.zeros(data["calls"].shape[1])
    return LocalRelease(**data)


def _array_bytes(value):
    if isinstance(value, tuple):
        return sum(map(_array_bytes, value))
    return value.nbytes if isinstance(value, np.ndarray) else 0


class _Writer:
    def __init__(self, file, distribute, info, spans):
        self._file, self._map, self._spans = file, distribute, spans
        self.bytes, self.arrays, self.complete = info.bytes, info.arrays, info.complete
        self._first = None

    @contextmanager
    def batch(self):
        """Share the two syncs across replies already awaiting publication."""
        self._first = self._file.tell()
        try:
            yield
            if self._file.tell() > self._first:
                records._commit_frames(self._file, self._first)
        finally:
            self._first = None

    def _append(self, value, *, fold=None):
        payload = _metadata(value, writing=True)
        arrays = self.arrays + _array_bytes(payload)
        start = records._begin(self._file, _VERSION)
        index = records._store(payload, self._file, self._map)
        extra = []
        if fold is not None:
            # The pilot reopens only scores. Discovery reopens only
            # nominations for a single requested block. One commit binds both.
            name, at, gaps, data = fold
            payload = _metadata(data, writing=True)
            size = _array_bytes(payload)
            arrays += gaps.nbytes + size
            # Charge this fold alone. An unrelated large block may have
            # enlarged its worker's reservation during the pilot.
            room = (max(map(len, data[0])), archive_rows(size, len(at)))
            distances = records._store(gaps, self._file, self._map)
            packed = records._store(payload, self._file, self._map)
            extra.append((name, int(at[0]), int(at[-1]), room, distances, packed))
        records._publish(self._file, start, [arrays, index, *extra], first=self._first)
        self.arrays, self.bytes = arrays, self._file.tell()


class _Pilot(_Writer):
    def __init__(self, file, distribute, info, jobs, frames):
        super().__init__(file, distribute, info, jobs)
        self.scores = {}
        for _, entry in frames:
            job, value = _decode(file, entry, distribute)
            self.scores[job] = None if value is None else PilotScores(*value)

    def append(self, entry):
        job, (score, fold) = entry
        if job in self.scores:
            raise ValueError("duplicate pilot block")
        self._append((job, score), fold=fold)
        self.scores[job] = score


def _terms(values):
    return tuple(CalibrationTerms(*t) for t in values)


@contextmanager
def pilot_folds(path, key, *, unchanged=()):
    """Reopen exact disjoint training fits, keyed by their retained-site endpoints.

    The pilot binding fixes the input, sample order, QC mask and configuration.
    Endpoints then specify every discovery site, even if other blocks moved.
    Only the projected distances can change after fitting the working map.
    """
    with Path(path).open("rb") as file:
        _, _, frames = _snapshot(file, key)
        lookup = {}
        required = None
        for _, entry in frames:
            _, _, *fold = _index(file, entry)
            if fold:
                name, first, last, room = fold[0][:4]
                lookup[name, first, last] = entry
                if name in unchanged:
                    required = PanelRoom(*room).merged(required)

        def read(name, at, data):
            if not len(at):
                return None
            cached = lookup.get((name, at[0], at[-1]))
            if cached is None:
                return None
            room, distances, packed = _index(file, cached)[2][-3:]
            gaps = _unpack(file, distances, map)
            # Byte equality identifies inputs to a cache, never a scientific tie.
            if gaps.tobytes() != data.gaps.tobytes():
                return None
            available = PanelRoom.limits(data.rows)
            rows, archive = room
            if not available.covers(rows, archive):
                raise LargerPanel(rows, archive=archive)
            return _unpack(file, packed, map)

        read.required = required
        yield read


class _Progress(_Writer):
    def __init__(self, file, distribute, info, spans, frames):
        super().__init__(file, distribute, info, spans)
        self.initial, self.selected = {}, {}
        for _, entry in frames[:info.initial]:
            i, at, fit, terms = _decode(file, entry, distribute)
            self.initial[i] = at, _release(fit), _terms(terms)
        for _, entry in frames[info.initial:info.initial+info.selected]:
            i, fit, span = _decode(file, entry, distribute)
            at, first, _ = self.initial[i]
            self.selected[i] = LocalResult(*spans[i], at, first, _release(fit), span)

    def append_initial(self, entry):
        """Commit one completed block immediately, carrying its planned ordinal."""
        i, (at, fit, terms) = entry
        if (i in self.initial or not 0 <= i < len(self._spans)
                or (len(at) and not self._spans[i][0] <= at[0] <= at[-1] < self._spans[i][1])):
            raise ValueError("unexpected initial block")
        self._append((i, at, fit, terms))
        self.initial[i] = at, fit, terms

    def append_selected(self, entry):
        """The selection references its initial release by the same ordinal."""
        i, block = entry
        if (len(self.initial) != len(self._spans) or i not in self.initial or i in self.selected
                or self._spans[i] != (block.start, block.stop)):
            raise ValueError("expected a new selection after all initial blocks")
        fit = block.selected
        if fit is not None:
            fit = replace(fit, failure_probability=None)
        self._append((i, fit, block.span_cm))
        self.selected[i] = block

    def finish(self, result: ContigPanels):
        """Publish only the derived fields and the pooled fit, exactly once."""
        if self.complete or len(self.selected) != len(self._spans) or len(result.blocks) != len(self._spans):
            raise ValueError("expected calibration after the final selected block")
        derived = tuple(None if b.selected is None else b.selected.failure_probability
                        for b in result.blocks)
        self._append((result.unknown, result.exposure, result.mass, result.calibration, derived))
        self.complete = True


def panel_progress(path, key, spans, *, threads=1):
    """Resume the two panel passes on the original ordered retained intervals."""
    return _writer(path, key, tuple((int(a), int(b)) for a, b in spans), threads, _Progress)


def pilot_progress(path, key, jobs):
    """One strict prediction per chosen block. None records a completed abstention."""
    return _writer(path, key, tuple(jobs), 1, _Pilot)


@contextmanager
def _writer(path, key, spans, threads, record):
    """Append only after the last committed frame while holding one writer claim."""
    path = Path(path)
    with records._team(threads) as distribute, os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT, 0o666), "r+b") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info, saved, frames = _snapshot(file, key)
        if info.bytes and saved != spans:
            raise ValueError("local block spans or order differ from the saved plan")
        stream = record(file, distribute, info, spans, frames)
        file.seek(info.bytes)
        if os.fstat(file.fileno()).st_size > info.bytes:
            file.truncate()  # Only the interrupted tail, under exclusive ownership.
        if not info.bytes:
            stream._append((key, spans))
            records._sync_parent(path)
        yield stream


def read_panels(path, key, *, threads=1) -> ContigPanels:
    """Read a complete, matching chromosome without fitting or recalibrating."""
    with Path(path).open("rb") as file, records._team(threads) as distribute:
        info, spans, frames = _snapshot(file, key)
        if not info.complete:
            raise ValueError("incomplete local panel checkpoint")
        stream = _Progress(file, distribute, info, spans, frames)
        unknown, exposure, mass, calibration, derived = _decode(file, frames[-1][1], distribute)
    blocks = []
    for i, failure in enumerate(derived):
        block = stream.selected[i]
        if failure is not None:
            fit = replace(block.selected, failure_probability=failure)
            block = replace(block, selected=fit)
        blocks.append(block)
    return ContigPanels(tuple(blocks), unknown, exposure, mass, Calibration(*calibration))


def write_panels(path, key, result: ContigPanels, *, threads=1) -> int:
    """Write a standalone result atomically in the same ordered format."""
    path = Path(path)
    spans = [(b.start, b.stop) for b in result.blocks]
    with TemporaryDirectory(dir=path.parent) as folder:
        target = Path(folder)/"panels"
        with panel_progress(target, key, spans, threads=threads) as stream:
            for i, block in enumerate(result.blocks):
                stream.append_initial((i, (block.indices, block.initial, ())))
            for i, block in enumerate(result.blocks):
                stream.append_selected((i, block))
            stream.finish(result)
        os.replace(target, path)
        records._sync_parent(path)
    return stream.bytes


_STAGES = ("initial", "selected")


def _groups():
    return {stage: dict(uncovered=0, searched=0, unresolved=0, ambiguous=0, count_ambiguous=0,
                        competing_candidates=0, rejected_candidates=0, rejected_leaders=0,
                        tied_alternatives=0, founder_rows=0, rows_without_calls=0,
                        founder_cells=0, without_agreement=0,
                        with_omissions=0, omissions=Counter(), stop_reasons=Counter(),
                        margin_nats=array("d"), count_margin_nats=array("d"))
            for stage in _STAGES}


def _excluded_leader(search):
    """Best rejected profile strictly ahead of the admissible winner on intact score."""
    if not search.candidates:
        return None
    winner = search.candidates[0]
    best = max(search.candidates, key=lambda c: c.intact)
    if not best.distinguishable and best.intact > winner.objective + _tie(winner.objective):
        return best
    return None


def _without_calls(fit):
    return int(np.count_nonzero(~np.any(fit.calls >= 0, axis=1)))


def ambiguity_counts(result: ContigPanels):
    """Count the recorded decisions, keeping no references to the fitted arrays.

    Each stage gets one entry per searched block, including unresolved
    searches. The two finite margin vectors cost at most 16 bytes per block
    per stage. A selection median cannot be recovered from contig medians.
    """
    groups = _groups()
    for block in result.blocks:
        for stage, group in groups.items():
            fit = getattr(block, stage)
            if fit is None:
                group["uncovered"] += 1
                continue
            search = fit.search
            group["searched"] += 1
            group["unresolved"] += not search.candidates
            rejected = sum(not c.distinguishable for c in search.candidates)
            group["competing_candidates"] += max(0, len(search.candidates)-rejected-1)
            group["rejected_candidates"] += rejected
            group["rejected_leaders"] += int(_excluded_leader(search) is not None)
            if search.tied > 1:
                group["ambiguous"] += 1
                group["tied_alternatives"] += int(search.tied)-1
                k = len(search.candidates[0].panel)
                group["count_ambiguous"] += any(len(c.panel) != k for c in search.candidates[1:search.tied])
            cells = int(fit.agreement.size)
            group["founder_rows"] += len(fit.calls)
            group["rows_without_calls"] += _without_calls(fit)
            group["founder_cells"] += cells
            group["without_agreement"] += cells - int(np.count_nonzero(fit.agreement))
            group["with_omissions"] += bool(search.omitted)
            for reason, number in search.omitted:
                group["omissions"][reason] += int(number)
            group["stop_reasons"][search.stop] += 1
            for name, value in (("margin_nats", fit.margin), ("count_margin_nats", fit.count_margin)):
                if np.isfinite(value):
                    group[name].append(value)
    return groups


def ambiguity_summary(parts):
    """Summarize exactly the supplied contig counts without pooling the two fits."""
    totals = _groups()
    for part in parts:
        for stage, group in totals.items():
            for name, value in part[stage].items():
                # Add numerical counts, combine reason-specific Counters
                # and concatenate the compact margin samples.
                group[name] += value
    for group in totals.values():
        for name in ("margin_nats", "count_margin_nats"):
            group[name] = runs._margin_stats(group[name])
    return totals


def _summary(result, counts):
    calibration = result.calibration
    return dict(blocks=len(result.blocks),
                retained=result.blocks[-1].stop if result.blocks else 0,
                projected=sum(len(b.indices) for b in result.blocks),
                unexplained_copies=float(result.unknown), exposed_copies=float(result.exposure),
                unexplained_mass=float(result.mass),
                calibration=dict(failure_rate=float(calibration.failure_rate),
                                 observed=int(calibration.observed),
                                 supported_sites=int(calibration.sites)),
                ambiguity=ambiguity_summary((counts,)),
                conventions=dict(
                    order="Descending objective, then panel bytes in canonical allele and site order. "
                          "Reported sites and alleles use input coordinates.",
                    tie="The objective band includes its boundary below the leader. Competing candidates "
                        "and tied alternatives exclude the leader and rejected panels. Rejected leaders are "
                        "blocks where a rejected intact score beats the published winner beyond the tie band. "
                        "Count ambiguity requires distinct tied counts.",
                    scope="Founder rows include rows without any released allele. "
                          "Uncovered blocks had no search. Omission counts are specific to each search "
                          "operation. Absence of a recorded omission does not certify a global optimum."),
                interpretation="Candidate zero is the representative. Scores rank visited hypotheses. "
                               "A missing call is -1. Conditional ALT probabilities refer to the printed "
                               "orientation and assume the representative panel and row identity. "
                               "A reversal changes the rows in one orientation group together.")


def _bits(row):
    """Preserve projected column order and leading zeros."""
    return (np.asarray(row, np.uint8) + ord("0")).tobytes().decode("ascii")


_DECISIONS = ("active_samples founders rows_without_calls called withheld unexplained_copies exposed_copies "
              "candidates tied count_limit margin_nats count_margin_nats evaluations stop_reason "
              "objective_tie_band_nats rejected_leader_separation_nats")
_HEADERS = {
    "blocks.tsv": "block stage start stop projected span_cm status " + _DECISIONS,
    "sites.tsv": ("block column retained_index initial_orientation_probability "
                  "selected_orientation_probability selected_failure_probability"),
    "candidates.tsv": ("block stage candidate tied founders origin converged "
                       "log_likelihood_nats count_prior_nats sequence_prior_nats frequency_prior_nats "
                       "sequence_adjustment_nats separation_nats distinguishable observation_modes profile_gain_nats objective_nats"),
    "rows.tsv": "block stage candidate founder frequency latent_bits loss_ambiguous_bits phase_ambiguous_bits",
    "alleles.tsv": ("block stage founder column call conditional_alt calibrated_conditional_alt "
                    "marginal_alt calibrated_marginal_alt supporters carrier_mass unseen agreement "
                    "witness orientation_probability orientation_group"),
    "samples.tsv": "block stage sample_index has_depth unknown_slots",
    "omissions.tsv": "block stage reason omitted",
}
_ABSENT = (None,) * len(_DECISIONS.split())


def _writers(streams):
    return tuple(csv.writer(stream, dialect="excel-tab") for stream in streams)


def _rows(writers, i, block):
    blocks, sites, candidates, rows, alleles, samples, omissions = writers
    width = len(block.indices)
    initial, selected = block.initial, block.selected
    sites.writerows(zip(repeat(i, width), range(width), block.indices.tolist(),
                        initial.orientation_probability.tolist() if initial else repeat(None, width),
                        selected.orientation_probability.tolist() if selected else repeat(None, width),
                        selected.failure_probability.tolist() if selected else repeat(None, width),
                        strict=True))
    for stage in _STAGES:
        fit = getattr(block, stage)
        span = (i, stage, block.start, block.stop, width, block.span_cm)
        if fit is None:
            blocks.writerow((*span, "uncovered", *_ABSENT))
            continue
        search = fit.search
        called = np.count_nonzero(fit.calls >= 0)
        status = "fitted" if search.candidates else "unresolved"
        # Show the actual search band. Membership always comes
        # from search.tied, never from thresholding a report cell.
        band = _tie(search.candidates[0].objective) if search.candidates else None
        excluded = _excluded_leader(search)
        blocks.writerow((*span, status, np.count_nonzero(fit.has_depth), len(fit.calls),
                         _without_calls(fit), called, fit.calls.size-called, fit.unknown_copies, fit.copies,
                         len(search.candidates), search.tied, search.count_limit,
                         _cell(fit.margin), _cell(fit.count_margin), search.evaluations, search.stop,
                         _cell(band), _cell(excluded.separation) if excluded is not None else None))
        omissions.writerows((i, stage, cause, count) for cause, count in search.omitted)
        for j, c in enumerate(search.candidates):
            candidates.writerow((i, stage, j, int(j < search.tied), len(c.panel), c.origin,
                                 int(c.converged), _cell(c.log_likelihood), _cell(c.count_prior),
                                 _cell(c.sequence_prior), _cell(c.frequency_prior),
                                 _cell(c.sequence_adjustment), _cell(c.separation),
                                 int(c.distinguishable), c.profiled_rows or len(c.panel),
                                 _cell(c.objective-c.intact) if c.distinguishable else None, _cell(c.objective)))
            rows.writerows((i, stage, j, k, c.frequency[k], _bits(row),
                            None if c.loss_ambiguous is None else _bits(c.loss_ambiguous[k]),
                            None if c.phase_ambiguous is None else _bits(c.phase_ambiguous[k]))
                           for k, row in enumerate(c.panel))
        n = len(fit.has_depth)
        samples.writerows(zip(repeat(i, n), repeat(stage, n), range(n),
                              fit.has_depth.astype(np.uint8).tolist(),
                              fit.unknown_slots.tolist(), strict=True))
        fields = (fit.calls, fit.alt_probability, fit.calibrated_alt_probability,
                  fit.marginal_alt(calibrated=False), fit.marginal_alt(),
                  fit.supporters, fit.carrier_mass, fit.unseen.astype(np.uint8),
                  fit.agreement.astype(np.uint8), fit.witness.astype(np.uint8),
                  fit.row_orientation, fit.orientation_groups)
        for k in range(len(fit.calls)):
            alleles.writerows(zip(repeat(i, width), repeat(stage, width), repeat(k, width),
                                  range(width), *(a[k].tolist() for a in fields), strict=True))


def format_space(result):
    """Charge the largest block, its serialized input and formatted output."""
    work = peak = 0
    for block in result.blocks:
        size = 0
        for fit in (block.initial, block.selected):
            if fit is None:
                continue
            # Two transfers and the formatter coexist. Include each
            # dense table cell and the candidates' binary row strings.
            size += 1024*fit.calls.size + 256*len(fit.has_depth)
            for c in fit.search.candidates:
                size += 2048 + 384*len(c.panel) + 32*c.panel.size
        peak = max(peak, size)
        work += size
    # Roughly 32k allele rows per formatter amortize cold publication.
    return min(len(result.blocks), work//(32 << 20)), (4 << 20)+peak


def _table_items(items):
    """Only the printed evidence crosses the worker pipe."""
    def strip(fit):
        return replace(fit, tied_evidence=()) if fit is not None and fit.tied_evidence else fit

    for i, block in items:
        yield i, replace(block, initial=strip(block.initial), selected=strip(block.selected))


def _encode(item):
    """A format worker has no publication authority or file handles."""
    streams = [StringIO(newline="") for _ in _HEADERS]
    _rows(_writers(streams), *item)
    return tuple(stream.getvalue() for stream in streams)


def write_tables(folder, result: ContigPanels, *, counts=None, distribute=None) -> list[str]:
    """Publish in ordinal order, using the same serializer for streaming or pooled work."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(f"local output directory is not empty: {folder}")
    with ExitStack() as stack:
        streams = [stack.enter_context((folder/name).open("x", encoding="utf-8", newline=""))
                   for name in _HEADERS]
        writers = _writers(streams)
        for writer, columns in zip(writers, _HEADERS.values(), strict=True):
            writer.writerow(columns.split())
        items = enumerate(result.blocks)
        if distribute is None:
            for item in items:
                _rows(writers, *item)
        else:
            for chunk in distribute(_encode, _table_items(items)):
                for stream, text in zip(streams, chunk, strict=True):
                    stream.write(text)
    if counts is None:
        counts = ambiguity_counts(result)
    with (folder/"summary.json").open("x", encoding="utf-8") as stream:
        json.dump(_summary(result, counts), stream, allow_nan=False, indent=2)
        stream.write("\n")
    return [*_HEADERS, "summary.json"]
