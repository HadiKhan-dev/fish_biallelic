"""Founder sharing of every sample pair (PR20), computed from a run's published paintings.

A view over the public Results methods: the painting is read through its stage request (its published calls, without
panels or the emission cache) and counted by contracts.pair_sharing. Results never opens input files, so the caller
supplies the run's configured maps; each used contig's map must have the identity the run bound. Lengths are measured
on the run's working map: the configured maps, or, when ``[genetic_map] rate_estimate = "adopt"`` adopted the
relatedness stage's rate estimate (rl20), the same map files with the estimate as fallback rate, as every map consumer
of the run reads them. Nothing is stored and nothing feeds back. This module is kept out of the Results class so that the readers
inside every stage's code identity are unchanged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..contracts.genetic_map import ChromosomeGeneticMap, GeneticMap, GeneticMapSet
from ..contracts.pair_sharing import PairSharing, contig_pair_lengths
from ..contracts.roles import require_schema
from ..core.digest import json_digest
from ..core.errors import InvariantError, SettingsError
from ..store.protocol import read_items

if TYPE_CHECKING:
    from ..contracts.painting import Painting
    from .reader import Results

__all__ = ["painting_calls", "pair_sharing", "verified_working_map", "working_maps"]


def painting_calls(results: Results, contig: str) -> Painting | None:
    """The contig's published painting calls (Painting.published: the release at the shared release posterior; no
    panels, no emission cache); None before painting publishes."""
    request = results.stage_request("painting", contig)
    return None if request is None else results.read(request, contig).published()


def _adopted_rate(results: Results) -> float | None:
    """Return the adopted fallback recombination rate (cM/Mb), reading only the small ``rate`` item when possible."""
    if results.manifest.get("parameters", {}).get("relatedness", {}).get("rate_estimate", "veto") != "adopt":
        return None
    has_fn = getattr(results, "_has", None)
    req_fn = getattr(results, "stage_request", None)
    file_fn = getattr(results, "_file", None)
    if has_fn is not None and req_fn is not None and file_fn is not None:
        if not has_fn(None, "relatedness"):
            raise InvariantError("pair sharing of a run with rate_estimate = adopt needs the published relatedness record")
        request = req_fn("relatedness")
        if request is None:
            raise InvariantError("pair sharing of a run with rate_estimate = adopt needs the published relatedness record")
        saved = read_items(file_fn(None), request.key, request.identity, ("schema", "rate"))
        if saved is None or saved.payload.get("rate") is None:
            raise InvariantError("pair sharing of a run with rate_estimate = adopt needs the published relatedness record")
        require_schema(saved.payload, request.schema)
        raw_rate = saved.payload["rate"]
        if raw_rate.get("decision") != "adopted":
            return None
        return float(raw_rate["working_rate_cm_per_mb"])
    families = results.relatedness()
    if families is None or families.rate is None:
        raise InvariantError("pair sharing of a run with rate_estimate = adopt needs the published relatedness record")
    if families.rate.decision != "adopted":
        return None
    return float(families.rate.working_rate_cm_per_mb)


def working_maps(results: Results, genetic_maps: GeneticMapSet) -> GeneticMapSet:
    """The run's working maps from its configured ``genetic_maps``: unchanged unless rate_estimate = adopt and the
    relatedness stage adopted its estimate, which then is the fallback rate (map-free contigs, beyond every file's
    knots; the rule of stages.relatedness.working_map.working_maps, read here through the public Results surface)."""
    rate = _adopted_rate(results)
    return genetic_maps if rate is None else genetic_maps.with_fallback_rate(rate)


def _contig_map(genetic_maps: GeneticMapSet | ChromosomeGeneticMap, contig: str) -> ChromosomeGeneticMap:
    return genetic_maps.for_contig(contig) if isinstance(genetic_maps, GeneticMapSet) else genetic_maps


def verify_map_identity(results: Results, genetic_maps: GeneticMapSet | ChromosomeGeneticMap, contig: str) -> None:
    """Refuse a genetic map whose identity differs from the contig's bound manifest identity."""
    bound = results.manifest["map_identities"]
    contig_map = _contig_map(genetic_maps, contig)
    if contig not in bound or contig_map.contig != str(contig) or json_digest(contig_map.identity()) != bound[contig]:
        raise SettingsError(f"{contig}: the supplied genetic map is not the run's configured map")


def verified_working_map(
    results: Results, genetic_maps: GeneticMapSet | ChromosomeGeneticMap, contig: str
) -> GeneticMap:
    """Verify ``genetic_maps`` against the run's bound manifest identity and return ``contig``'s working map."""
    verify_map_identity(results, genetic_maps, contig)
    contig_map = _contig_map(genetic_maps, contig)
    rate = _adopted_rate(results)
    return contig_map if rate is None else contig_map.with_fallback_rate(rate)


def pair_sharing(results: Results, genetic_maps: GeneticMapSet, contig: str | None = None) -> PairSharing | None:
    """One included contig's pair sharing, or (``contig`` None) the sum over the included contigs that have a
    painting, in their bound order; None when none has one. ``genetic_maps`` are the run's configured maps."""
    if contig is not None and contig not in results.contigs:
        raise SettingsError(f"{contig}: not an included contig of this run")
    working = None

    def part(name: str) -> PairSharing | None:
        nonlocal working
        painting = painting_calls(results, name)
        if painting is None:
            return None
        verify_map_identity(results, genetic_maps, name)
        working = working_maps(results, genetic_maps) if working is None else working
        return PairSharing(painting.sample_ids, (name,), contig_pair_lengths(painting, working.for_contig(name)))

    return PairSharing.total(
        item for name in (results.contigs if contig is None else (contig,)) if (item := part(name)) is not None
    )
