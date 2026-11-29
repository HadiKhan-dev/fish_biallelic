"""Derivations and readers of the run-level painting calibration.

The calibration's boundary_profile contains nominal independent-cell likelihood limits.
Shared reads can lower coverage substantially, to at most 18.13% in the round-2 stress case.
"""

import threading
from dataclasses import dataclass
from typing import Any

from ...contracts.contigs import AnalysisContigs
from ...core.concurrency import threaded_each
from ...contracts.payload import from_payload
from ...core.errors import InvariantError
from ...contracts.roles import require_schema
from ...science.painting.parameters import PaintingParameters
from ...store.identity import code_dependency_identity
from ...store.protocol import Derivation, NumericalPolicy, read_items

KEYS = dict(
    read_setup="painting/calibration/read_setup",
    reference="painting/calibration/reference",
    reference_fold="painting/calibration/reference_fold",
    outlier="painting/calibration/outlier",
    share="painting/calibration/share",
    divisor_fit="painting/calibration/divisor_fit",
    divisor="painting/calibration/divisor",
    calibration="painting/calibration",
)


@dataclass(frozen=True)
class Reader:
    identity: str
    key: str
    schema: int = 1
    items: tuple | None = None

    def decode(self, payload):
        require_schema(payload, self.schema)
        return dict(payload)


def reference_fold_key(fold):
    return f"{KEYS['reference_fold']}/{int(fold)}"


def fit_round(fold, divisor=None):
    return str(fold) if divisor is None else f"{fold}-{float(divisor)}"


def fit_key(fold, divisor):
    return f"{KEYS['divisor_fit']}/{fit_round(fold, divisor)}"


# The run calibration's derived requests per process: (records.run_binding, code identity) -> (manifest, the
# contigs' bound upstream identities, {request: Reader}). A request's identity is a pure function of
# the manifest, those upstream identities (records.bound_upstream, bound once per process) and the code identity, so
# a hit checks the manifest and the upstream identities equal and returns the same value. Every painting reader
# derives the run calibration's identity, and each derivation digests about four identities per analysed contig over
# all contigs: uncached, one TroMau pedigree preparation derived 12,558 calibration identities (19 s of digests).
_EXPECTED: dict[tuple, tuple[Any, dict[str, str], dict[tuple, Reader]]] = {}
_EXPECTED_GUARD = threading.Lock()


def expected(store, manifest, *, product="calibration", contig=None, fold=None, divisor=None):
    # Pooled over the analysed contigs (the reconstruction axis), like the pedigree.
    contigs = tuple(AnalysisContigs.from_manifest(manifest).included)
    from .records import bound_upstream, run_binding

    inputs = {}
    # each contig's chain (header reads and decodes back to discovery) is independent of the others, and is bound
    # once per process (bound_upstream): every contig's painting reader derives this identity
    for c, bound in zip(contigs, threaded_each(lambda c: bound_upstream(store, manifest, c), contigs), strict=True):
        if bound is None:
            raise InvariantError("painting calibration requires every final assembly and evidence product")
        inputs[c + "/assembly"], inputs[c + "/evidence"], inputs[c + "/map"] = bound[1], bound[3], bound[4]
    code = code_dependency_identity(
        ("science.painting.calibration", "science.painting.genotype_laws", "science.painting.observation_fit",
         "stages.painting.calibration_tasks", "stages.painting.calibration_records")
    )
    binding = (*run_binding(store), code.digest)
    request = (product, contig, fold, None if divisor is None else float(divisor))
    with _EXPECTED_GUARD:
        entry = _EXPECTED.get(binding)
        if entry is not None and (entry[0] is manifest or entry[0] == manifest) and entry[1] == inputs:
            found = entry[2].get(request)
            if found is not None:
                return found
    result = _derive(manifest, contigs, inputs, code, product, contig, fold, divisor)
    with _EXPECTED_GUARD:
        entry = _EXPECTED.get(binding)
        if entry is None or not (entry[0] is manifest or entry[0] == manifest) or entry[1] != inputs:
            entry = _EXPECTED[binding] = (manifest, inputs, {})
        entry[2][request] = result
    return result


def _derive(manifest, contigs, inputs, code, product, contig, fold, divisor):
    """The calibration request ``product`` (expected), derived afresh."""
    params = from_payload(PaintingParameters, manifest["parameters"]["painting"])
    auto = manifest["parameters"].get("estimate_foreign_read_share", False)
    policy = NumericalPolicy(**manifest["numerical_policy"])

    def identity(which, scope=None, upstream=None):
        return Derivation(
            code,
            dict(product=which, contig=scope, contigs=contigs, parameters=params,
                 estimate_foreign_read_share=auto if which == "calibration" else None),
            policy,
            dict(inputs, **(upstream or {})),
            tie_reverse=manifest["ties"]["reverse"],
            tie_keep=tuple(manifest["ties"]["keep"]),
        ).identity

    setups = {c + "/read_setup": identity("read_setup", c) for c in contigs}

    divisors = {c: identity("divisor", c, setups) for c in contigs}

    def fold_identity(c, f):
        return identity(f"reference_fold/{f}", c, divisors)

    def reference_identity(c):
        folds = {f"fold/{f}": fold_identity(c, f) for f in range(params.observation_fit_folds)}
        return identity("reference", c, folds)

    if product == "read_setup":
        result = setups[contig + "/read_setup"]
    elif product == "reference_fold":
        key = reference_fold_key(fold)
        return Reader(fold_identity(contig, fold), key)
    elif product == "divisor_fit":
        key = fit_key(fold, divisor)
        return Reader(identity(key, contig, setups), key)
    elif product == "divisor":
        result = divisors[contig]
    elif product == "reference":
        result = reference_identity(contig)
    else:
        references = {c + "/reference": reference_identity(c) for c in contigs}
        outlier = identity("outlier", upstream={**setups, **references})
        if product == "outlier":
            return Reader(outlier, KEYS["outlier"])
        upstream = dict(outlier=outlier)
        if auto and params.read_classes > 1:
            share_shards = {c + "/share": identity("share", c, upstream) for c in contigs}
            share = identity("share", upstream=dict(share_shards, **upstream))
            if product == "share":
                return Reader(share if contig is None else share_shards[contig + "/share"], KEYS["share"])
            upstream["share"] = share
        elif product == "share":
            raise InvariantError("share estimation requires auto foreign_read_share and multiple read classes")
        result = identity("calibration", upstream=dict(divisors, **upstream))
    return Reader(result, KEYS[product])


def read_setup(store, manifest, contig):
    """Read the fitted library laws from the contig's checked read-setup record."""
    request = expected(store, manifest, product="read_setup", contig=contig)
    record = read_items(store.contig(contig), request.key, request.identity, ("read_setup",))
    return None if record is None else record.payload.get("read_setup")


def reference_law(store, manifest, contig, evidence):
    """Load the held-out painting prediction used by painting's own emissions."""
    from ...science.shared.cohort import GenotypePredictions, PaintingCohort

    request = expected(store, manifest, product="reference", contig=contig)
    found = read_items(store.contig(contig), request.key, request.identity, ("sites", "own", "sums"))
    if found is None:
        raise InvariantError(f"{contig}: missing reference redraw law")
    return PaintingCohort(evidence, (GenotypePredictions(**found.payload),))


def reference_donor_law(store, manifest, contig, panels):
    """Load the foreign class's donor law built from the same held-out fold posteriors as the reference redraw law
    (science.painting.donor_law), in the label order of the contig's assembly ``panels``."""
    from ...science.painting.donor_law import reference_donor_law as donor_law

    request = expected(store, manifest, product="reference", contig=contig)
    names = ("donor_columns", "donor_states", "donor_occupancy")
    found = read_items(store.contig(contig), request.key, request.identity, names)
    if found is None or any(name not in found.payload for name in names):
        raise InvariantError(f"{contig}: missing reference donor law")
    return donor_law(panels, *(found.payload[name] for name in names))


def result_reader(store, manifest, *, product="calibration", contig=None):
    file = store.run if contig is None else store.contig(contig)
    if not file.has(KEYS[product]):
        return None
    request = expected(store, manifest, product=product, contig=contig)
    return request if read_items(file, request.key, request.identity, ("schema",)) is not None else None
