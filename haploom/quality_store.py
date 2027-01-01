"""Store a fitted contig without materialising any observation tiles."""

import math
from dataclasses import fields, is_dataclass

import numpy as np

from .emissions import ReadFit, ReadLaw
from .evidence import Assessment
from .library_overlap import LibraryEvidence
from .read_dependence import ReadDependence
from .records import read_payload, write_payload
from .sample_quality import LibraryQuality, PrivateSegment, SampleQuality
from .site_quality import SiteQuality, TailFit


def _metadata(value, *, writing):
    """Visit the small records, leaving every array with the payload codec.

    Record tuples use the current dataclass field order. Optional diagnostics
    can contain nonfinite scalars. Carry those as scalar arrays because the
    JSON part of the payload allows only finite numbers.
    """
    if isinstance(value, np.ndarray):
        return value.item() if not writing and value.ndim == 0 else value
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return np.asarray(value)
    if is_dataclass(value):
        value = tuple(getattr(value, f.name) for f in fields(value))
    if isinstance(value, (tuple, list)):
        return type(value)(_metadata(x, writing=writing) for x in value)
    if isinstance(value, dict):
        return {k: _metadata(x, writing=writing) for k, x in value.items()}
    return value


def write_assessment(path, identity, assessment: Assessment, *, threads=1) -> int:
    """Publish one assessment under the caller's identity, returning file bytes.

    The caller owns the destination, compatibility identity and thread grant.
    Raw counts stay in the observation file referenced by assessment.input_id.
    """
    return write_payload(path, (identity, _metadata(assessment, writing=True)), threads=threads)


def _named(record, values):
    return dict(zip((f.name for f in fields(record)), values, strict=True))


def _segments(values):
    return tuple(PrivateSegment(*segment) for segment in values)


def _library(values):
    row = _named(LibraryQuality, values)
    row["segments"] = _segments(row["segments"])
    return LibraryQuality(**row)


def read_assessment(path, identity, *, threads=1) -> Assessment:
    """Read a matching assessment with fresh arrays and original axis order."""
    saved, value = read_payload(path, threads=threads)
    if saved != identity:
        raise ValueError("assessment identity differs from the requested fit")
    data = _named(Assessment, _metadata(value, writing=False))
    site = _named(SiteQuality, data["sites"])
    site["fits"] = {key: TailFit(*fit) for key, fit in site["fits"].items()}
    data["sites"] = SiteQuality(**site)
    if data["libraries"] is not None:
        sample = _named(SampleQuality, data["libraries"])
        sample["libraries"] = tuple(_library(row) for row in sample["libraries"])
        sample["segments"] = _segments(sample["segments"])
        data["libraries"] = SampleQuality(**sample)
    if data["sharing"] is not None:
        data["sharing"] = ReadDependence(*data["sharing"])
    if data["precision"] is not None:
        data["precision"] = LibraryEvidence(*data["precision"])
    fit = _named(ReadFit, data["fit"])
    fit["models"] = tuple(ReadLaw(*law) for law in fit["models"])
    data["fit"] = ReadFit(**fit)
    return Assessment(**data)
