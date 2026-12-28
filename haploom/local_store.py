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
from itertools import repeat
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import records
from .local import ContigPanels, LocalResult
from .local_release import Calibration, CalibrationTerms, LocalRelease
from .local_search import LocalCandidate, PanelSearch, _tie
from .observation_law import CopySupport, PilotScores
from .quality_report import _cell
from .quality_store import _metadata, _named

# One binding, B discoveries, B selections and a final calibration. Each
# uses the records codec's payload header and data-before-commit sync.
_VERSION = b"HLLOC002"


def has_commit(path) -> bool:
    """The first published frame owns this revision. Validate data on use."""
    try:
        with Path(path).open("rb", buffering=0) as file:
            return file.read(len(_VERSION)+1) == _VERSION + records._DONE
    except FileNotFoundError:
        return False


@dataclass(frozen=True)
class ProgressInfo:
    """Committed prefix. arrays counts uncompressed numerical bytes."""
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
    _, packed = _index(file, entry)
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
            _decode(file, entry, distribute)
        return info


def _release(value):
    if value is None:
        return None
    data = _named(LocalRelease, value)
    search = _named(PanelSearch, data["search"])
    search["candidates"] = tuple(LocalCandidate(*row) for row in search["candidates"])
    data["search"] = PanelSearch(**search)
    data["exposure"] = CopySupport(*data["exposure"])
    if data["calibrated_alt_probability"] is None:
        # The first and second passes both precede pooled calibration.
        data["calibrated_alt_probability"] = data["alt_probability"]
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

    def _append(self, value):
        payload = _metadata(value, writing=True)
        arrays = self.arrays + _array_bytes(payload)
        start = records._begin(self._file, _VERSION)
        index = records._store(payload, self._file, self._map)
        records._publish(self._file, start, [arrays, index])
        self.arrays, self.bytes = arrays, self._file.tell()


class _Pilot(_Writer):
    def __init__(self, file, distribute, info, jobs, frames):
        super().__init__(file, distribute, info, jobs)
        self.scores = []
        for _, entry in frames:
            value = _decode(file, entry, distribute)
            self.scores.append(None if value is None else PilotScores(*value))

    def append(self, part):
        self._append(part)
        self.scores.append(part)


class _Progress(_Writer):
    def __init__(self, file, distribute, info, spans, frames):
        super().__init__(file, distribute, info, spans)
        self.initial, self.selected = [], []
        for _, entry in frames[:info.initial]:
            at, fit = _decode(file, entry, distribute)
            self.initial.append((at, _release(fit)))
        for i, (_, entry) in enumerate(frames[info.initial:info.initial+info.selected]):
            fit, terms = _decode(file, entry, distribute)
            block = LocalResult(*spans[i], *self.initial[i], _release(fit))
            self.selected.append((block, tuple(CalibrationTerms(*t) for t in terms)))

    def append_initial(self, item):
        """Commit (absolute retained indices, initial release) in block order."""
        i = len(self.initial)
        at, fit = item
        if i >= len(self._spans) or (len(at) and not self._spans[i][0] <= at[0] <= at[-1] < self._spans[i][1]):
            raise ValueError("expected the next initial block")
        self._append((at, fit))
        self.initial.append(item)

    def append_selected(self, item):
        """Commit (LocalResult, calibration terms) without repeating the initial fit."""
        i = len(self.selected)
        block, terms = item
        if (len(self.initial) != len(self._spans) or i >= len(self._spans)
                or self._spans[i] != (block.start, block.stop)):
            raise ValueError("expected the next selection after all initial blocks")
        fit = block.selected
        if fit is not None:
            fit = replace(fit, calibrated_alt_probability=None, failure_probability=None)
        self._append((fit, terms))
        self.selected.append(item)

    def finish(self, result: ContigPanels):
        """Publish only the derived fields and the pooled fit, exactly once."""
        if self.complete or len(self.selected) != len(self._spans) or len(result.blocks) != len(self._spans):
            raise ValueError("expected calibration after the final selected block")
        derived = tuple(None if b.selected is None else
                        (b.selected.calibrated_alt_probability, b.selected.failure_probability)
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
    for (block, _), fields in zip(stream.selected, derived, strict=True):
        if fields is not None:
            fit = replace(block.selected, calibrated_alt_probability=fields[0], failure_probability=fields[1])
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
            for block in result.blocks:
                stream.append_initial((block.indices, block.initial))
            for block in result.blocks:
                stream.append_selected((block, ()))
            stream.finish(result)
        os.replace(target, path)
        records._sync_parent(path)
    return stream.bytes


_STAGES = ("initial", "selected")


def _groups():
    return {stage: dict(uncovered=0, searched=0, unresolved=0, ambiguous=0, count_ambiguous=0,
                        competing_candidates=0, tied_alternatives=0, founder_cells=0, without_agreement=0,
                        with_omissions=0, omissions=Counter(), stop_reasons=Counter(),
                        margin_nats=array("d"), count_margin_nats=array("d"))
            for stage in _STAGES}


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
            group["competing_candidates"] += max(0, len(search.candidates)-1)
            if search.tied > 1:
                group["ambiguous"] += 1
                group["tied_alternatives"] += int(search.tied)-1
                k = len(search.candidates[0].panel)
                group["count_ambiguous"] += any(len(c.panel) != k for c in search.candidates[1:search.tied])
            cells = int(fit.agreement.size)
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
            scores = np.frombuffer(group[name], dtype=np.float64)
            # One nat is the descriptive 4.58 margin bin. It never affects a call.
            group[name] = dict(finite=len(scores), below_one=int(np.count_nonzero(scores < 1.)),
                               minimum=float(scores.min()) if len(scores) else None,
                               median=float(np.median(scores, overwrite_input=True)) if len(scores) else None)
    return totals


def _summary(result, counts):
    calibration = result.calibration
    return dict(blocks=len(result.blocks),
                retained=result.blocks[-1].stop if result.blocks else 0,
                projected=sum(len(b.indices) for b in result.blocks),
                unexplained_copies=float(result.unknown), exposed_copies=int(result.exposure),
                unexplained_mass=float(result.mass),
                calibration=dict(failure_rate=float(calibration.failure_rate),
                                 observed=int(calibration.observed),
                                 supported_sites=int(calibration.sites)),
                ambiguity=ambiguity_summary((counts,)),
                conventions=dict(
                    order="Descending objective, then panel bytes in canonical allele and site order. "
                          "Reported sites and alleles use input coordinates.",
                    tie="The objective band includes its boundary below the leader. Competing candidates "
                        "and tied alternatives exclude the leader. Count ambiguity requires distinct tied counts.",
                    scope="Uncovered blocks had no search. Omission counts are specific to each search "
                          "operation. Absence of a recorded omission does not certify a global optimum."),
                interpretation="Candidate zero is the representative. Scores rank visited hypotheses. "
                               "A missing call is -1. Conditional ALT probabilities refer to the printed "
                               "orientation. A reversal changes the rows in one orientation group together.")


def _bits(row):
    """Preserve projected column order and leading zeros."""
    return (np.asarray(row, np.uint8) + ord("0")).tobytes().decode("ascii")


def write_tables(folder, result: ContigPanels, *, counts=None) -> list[str]:
    """Render a fresh or reopened result into the caller's empty directory.

    One writer streams each table in block order. Stage names refer to
    initial discovery and selected local panels. A blank numeric field is
    unavailable, including an unbounded margin without a competitor.
    """
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(f"local output directory is not empty: {folder}")
    names = []
    with ExitStack() as streams:
        def table(name, columns):
            stream = streams.enter_context((folder/name).open("x", encoding="utf-8", newline=""))
            writer = csv.writer(stream, dialect="excel-tab")
            writer.writerow(columns.split())
            names.append(name)
            return writer

        decisions = ("active_samples founders called withheld unexplained_copies exposed_copies "
                     "candidates tied count_limit margin_nats count_margin_nats evaluations stop_reason "
                     "objective_tie_band_nats")
        blocks = table("blocks.tsv", "block stage start stop projected status " + decisions)
        absent = (None,)*len(decisions.split())
        sites = table("sites.tsv", "block column retained_index initial_orientation_probability "
                      "selected_orientation_probability selected_failure_probability")
        candidates = table("candidates.tsv", "block stage candidate tied founders origin converged "
                           "log_likelihood_nats count_prior_nats sequence_prior_nats frequency_prior_nats "
                           "objective_nats")
        rows = table("rows.tsv", "block stage candidate founder frequency latent_bits loss_ambiguous_bits")
        alleles = table("alleles.tsv", "block stage founder column call conditional_alt "
                        "calibrated_conditional_alt marginal_alt calibrated_marginal_alt "
                        "supporters carrier_mass unseen agreement witness orientation_probability orientation_group")
        samples = table("samples.tsv", "block stage sample_index has_depth unknown_slots")
        omissions = table("omissions.tsv", "block stage reason omitted")
        for i, block in enumerate(result.blocks):
            width = len(block.indices)
            initial, selected = block.initial, block.selected
            sites.writerows(zip(repeat(i, width), range(width), block.indices.tolist(),
                                initial.orientation_probability.tolist() if initial else repeat(None, width),
                                selected.orientation_probability.tolist() if selected else repeat(None, width),
                                selected.failure_probability.tolist() if selected else repeat(None, width),
                                strict=True))
            for stage in _STAGES:
                fit = getattr(block, stage)
                span = (i, stage, block.start, block.stop, width)
                if fit is None:
                    blocks.writerow((*span, "uncovered", *absent))
                    continue
                search = fit.search
                called = np.count_nonzero(fit.calls >= 0)
                status = "fitted" if search.candidates else "unresolved"
                # Show the actual search band. Membership always comes
                # from search.tied, never from thresholding a report cell.
                band = _tie(search.candidates[0].objective) if search.candidates else None
                blocks.writerow((*span, status, np.count_nonzero(fit.has_depth), len(fit.calls),
                                 called, fit.calls.size-called, fit.unknown_copies, fit.copies,
                                 len(search.candidates), search.tied, len(search.by_count)-1,
                                 _cell(fit.margin), _cell(fit.count_margin), search.evaluations, search.stop,
                                 _cell(band)))
                omissions.writerows((i, stage, cause, count) for cause, count in search.omitted)
                for j, c in enumerate(search.candidates):
                    candidates.writerow((i, stage, j, int(j < search.tied), len(c.panel), c.origin,
                                         int(c.converged), _cell(c.log_likelihood), _cell(c.count_prior),
                                         _cell(c.sequence_prior), _cell(c.frequency_prior), _cell(c.objective)))
                    rows.writerows((i, stage, j, k, c.frequency[k], _bits(row),
                                    None if c.loss_ambiguous is None else _bits(c.loss_ambiguous[k]))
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
    if counts is None:
        counts = ambiguity_counts(result)
    with (folder/"summary.json").open("x", encoding="utf-8") as stream:
        json.dump(_summary(result, counts), stream, allow_nan=False, indent=2)
        stream.write("\n")
    return [*names, "summary.json"]
