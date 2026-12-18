"""The painting's read-state builder for one contig (PaintingParameters.read_classes > 1; science.shared.reads).

Reads the contig's inputs of the read state from the evidence record: the REF/ALT counts and positions of the dense
evidence, the published read-sharing curve (the all-sample survival fit), the evidence read model's per-sample error
rates, and groups the samples into sequencing libraries (science.shared.reads.library_groups), then wraps the stage's
emission builder in science.painting.read_inputs.ReadEmissionBuilder.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from ...contracts.evidence import EvidenceDecisions
from ...contracts.observations import PairArray
from ...contracts.payload import from_payload, to_payload
from ...core.concurrency import live_threads, threaded_each
from ...core.digest import json_digest, jsonable
from ...core.errors import InvariantError
from ...engine.records import record_diagnostic
from ...science.shared.read_loss import check_zero_loss
from ...science.evidence.read_sharing import read_sharing
from ...science.painting.parameters import PaintingParameters
from ...science.painting.read_inputs import ReadEmissionBuilder, split_minor
from ...science.shared import reads
from ...store import identity as source_identity
from ...store.container import CheckpointFile
from ...store.identity import code_dependency_identity
from ...store.protocol import claim, publish, read_items, resume
from ...store.store import CONTIG_DIRECTORY, RUN_FILE
from ..evidence import records as evidence_records
from ..record_support import DerivationCache, included_contigs, scoped_map, stamp_scope

_DETECTION_CACHE: DerivationCache[dict] = DerivationCache(require_fixed=False, maxsize=128)
_DETECTION_PREFIX = "painting/read_detection/"
_CONTIG_KEYS = ("input/payload", "evidence/read_sharing")
_DETECTION_CODE_ROOTS = (
    "haplotype_reconstruction.science.shared.reads",
    "haplotype_reconstruction.stages.painting.read_state",
)

__all__ = ["stage_builder", "contig_read_libraries", "detection_margins", "read_state_route", "run_detection",
           "with_detection", "effective_painting", "READ_STATE_ON", "READ_STATE_ONE_CLASS"]

# The run's read-state route, recorded by the calibration (painting/calibration outlier and calibration records).
READ_STATE_ON = "on"
READ_STATE_ONE_CLASS = "off: read_classes = 1"


def run_detection(store, manifest, settings) -> dict:
    """The run's family-wise read-sharing detection (ReadStateParameters.sharing_detection_alpha): dict(alpha, tests
    M, z = z*) from every analysed contig's read-sharing record: M counts each contig's all-sample fit and its
    candidate library splits' tests over the contig's structural bins (reads.structural_bins, reads.candidate_splits,
    reads.family_tests; z* by reads.family_z); recorded by the calibration and carried on the paintings' parameters
    (with_detection). Published once to ``store.run`` when every analysed contig has a read-sharing record so
    per-contig tasks and separate processes do not re-scan all C contigs (ACT-45)."""
    included = included_contigs(manifest)
    settings_digest = json_digest(jsonable(to_payload(settings)))
    code_digest: str | None = None

    def _code_digest() -> str:
        nonlocal code_digest
        if code_digest is None:
            code_digest = code_dependency_identity(_DETECTION_CODE_ROOTS).digest
        return code_digest

    def _compute() -> dict:
        with stamp_scope():
            ev_ids = tuple(
                evidence_records.expected(store, manifest, product="evidence", contig=contig).identity
                for contig in included
            )
            det_id = json_digest(
                dict(schema=1, included=included, settings=settings_digest, evidence=ev_ids, code=_code_digest())
            )
            key = _DETECTION_PREFIX + det_id
            run_file = getattr(store, "run", None)
            can_persist = isinstance(run_file, CheckpointFile) and len(included) > 0

            def _decode(payload) -> dict:
                return dict(alpha=float(payload["alpha"]), tests=int(payload["tests"]), z=float(payload["z"]))

            if can_persist:
                try:
                    saved = resume(run_file, key, det_id)
                    if saved is not None:
                        return _decode(saved.payload)
                except (OSError, PermissionError):
                    can_persist = False

            def _scan() -> tuple[dict, bool]:
                def _one(item: tuple[str, str]) -> tuple[int, int, bool]:
                    contig, ev_id = item
                    sharing = evidence_records.load_read_sharing(store.contig(contig), ev_id)
                    if sharing is None:
                        return 0, 0, False
                    return reads.structural_bins(sharing), int(sharing.samples), True

                rows = scoped_map(_one, zip(included, ev_ids, strict=True))
                bins = [row[0] for row in rows]
                samples = max((row[1] for row in rows), default=0)
                all_present = all(row[2] for row in rows)
                tests = reads.family_tests(bins, reads.candidate_splits(samples, settings))
                alpha = float(settings.sharing_detection_alpha)
                return dict(alpha=alpha, tests=tests, z=reads.family_z(alpha, tests)), all_present

            if can_persist:
                try:
                    with claim(run_file, key, det_id, blocking=True) as needed:
                        if not needed:
                            saved = resume(run_file, key, det_id)
                            if saved is not None:
                                return _decode(saved.payload)
                        result, all_present = _scan()
                        if all_present:
                            publish(run_file, key, det_id, dict(schema=1, **result))
                        return result
                except (OSError, PermissionError):
                    pass
            result, _ = _scan()
            return result

    if hasattr(store, "root") and hasattr(store, "run") and hasattr(store.run, "path"):
        found = _DETECTION_CACHE.get_or_compute(
            store,
            manifest,
            ("run_detection",),
            _compute,
            contigs=included,
            contig_keys=_CONTIG_KEYS,
            include_run=False,
            extra=(settings_digest, None if source_identity._SOURCES_FIXED else _code_digest()),
        )
        assert found is not None
        return dict(found)
    return _compute()


def with_detection(parameters: PaintingParameters, detection) -> PaintingParameters:
    """``parameters`` with the run's detection threshold z* (run_detection's ``detection``) on its read state."""
    return replace(parameters, read_state=replace(parameters.read_state, detection_z=float(detection["z"])))


def _count_inputs(file: CheckpointFile, evidence_identity: str):
    arrays = evidence_records.load_arrays(file, ("counts", "positions"), expected_identity=evidence_identity)
    found = read_items(file, "evidence", evidence_identity, ("schema", "contig", "decisions"))
    if found is None:
        raise InvariantError("the painting's read state requires the evidence decisions")
    counts, positions = np.asarray(arrays["counts"]), np.asarray(arrays["positions"])
    # A23-P4: keep depth in int32 (halves RAM vs default int64 sum) and drop arrays wrapper.
    depth = np.add(counts[..., 0], counts[..., 1], dtype=np.int32)
    return found.payload, counts, positions, depth


def _library_laws(file: CheckpointFile, evidence_identity: str, settings):
    """Read the count inputs and fit their library survival laws once per contig."""
    z = settings.detection_z
    if z is None:
        raise InvariantError("the read state's detection threshold is resolved per run (the calibration's "
                             "read_detection, carried on the paintings' parameters)")
    info, counts, positions, depth = _count_inputs(file, evidence_identity)
    sharing = evidence_records.load_read_sharing(file, evidence_identity)
    median_gap = reads.median_evidence_gap(positions)
    survival = reads.fit_survival(sharing, settings, z) if sharing is not None else reads.no_survival(settings)
    library, survivals, splits, strengths = reads.library_groups(
        depth, positions, str(info["contig"]), settings, read_sharing, z, map_work=threaded_each
    )
    laws = [survival if law is None else law for law in survivals]
    whole = reads.bin_summary(sharing) if sharing is not None else dict(max_z=float("nan"), bin_bp=None, usable=0)
    strengths = [whole if s is None else s for s in strengths]
    if sharing is not None:
        lib_arr = np.asarray(library, dtype=np.intp)
        if len(laws) > 1 and len(lib_arr):
            order = np.argsort(lib_arr, kind="stable")
            counts_by_lib = np.bincount(lib_arr, minlength=len(laws))
            ends = np.cumsum(counts_by_lib)
            starts = np.empty_like(ends)
            starts[0] = 0
            starts[1:] = ends[:-1]
            member_groups = [order[starts[i] : ends[i]] for i in range(len(laws))]
        else:
            member_groups = [np.flatnonzero(lib_arr == i) for i in range(len(laws))]
        for index, law in enumerate(laws):
            members = member_groups[index]
            selected, check = check_zero_loss(law, depth, members, positions,
                                              sharing.edges, settings, z, map_work=threaded_each)
            if selected.carry_bp is not None and check is not None and check.get("status") == "corrected":
                # The carry was fitted at zero loss: refit it at the corrected loss on the curve the law was
                # fitted on (the contig's for one library; a split library's own estimate, as reads.library_groups
                # computed it).
                own = sharing if len(laws) == 1 else read_sharing(depth[members], positions, str(info["contig"]))
                selected = replace(selected, carry_bp=reads.refit_carry(own, selected.loss))
            laws[index] = selected
            strengths[index] = dict(strengths[index], zero_loss_check=check, applied_loss=selected.loss,
                                    covariance_loss=law.fitted_loss,
                                    median_gap_survival=None if median_gap is None else float(selected.survival(median_gap)))
            if len(laws) == 1:
                survival = selected
            else:
                survivals[index] = selected
    return info, counts, positions, depth, survival, library, survivals, splits, laws, strengths


def _sample_summary(contig: str, decisions: EvidenceDecisions, depth: np.ndarray) -> dict:
    """Only raw-count statistics and the fitted observation model survive a change of founder panel.

    Whole-contig minima serve the diagnostic only. The read chain still tests depth on each component's
    actual span. For a fixed binomial model, resolve the declared error in the consuming stage as usual.
    """
    n, length = depth.shape
    mean_depth = np.zeros(n, dtype=np.float64)
    minimum_depth = np.zeros(n, dtype=np.int32)
    if length and n:
        def reduce_rows(rows):
            mean_depth[rows] = depth[rows].mean(axis=1, dtype=np.float64)
            minimum_depth[rows] = depth[rows].min(axis=1)

        step = max(1, -(-n // live_threads()))
        threaded_each(reduce_rows, (slice(start, start + step) for start in range(0, n, step)))
    model = decisions.read_model
    fitted = None
    if model.applied and model.selected is not None:
        fit = model.candidates[model.selected]
        error, heterozygote = fit.error_and_heterozygote()
        fitted = (error, heterozygote, float(fit.heterozygote_inverse_concentration))
    return dict(contig=contig, mean_depth=mean_depth, minimum_depth=minimum_depth, fitted=fitted)


def contig_read_libraries(file: CheckpointFile, evidence_identity: str, parameters: PaintingParameters) -> tuple:
    """Library summaries, split diagnostics and fitted setup as grouped by the painting's read state. Each library
    dict(library, samples, status: 'fitted' (shares reads) or 'none', max_z: its largest usable-bin excess / SE,
    bin_bp: that bin's lag interval, usable: its usable bins); each candidate split as reads.library_groups logs it
    (level, sizes, contrast z, survival difference, accepted, the parts' max z and fit status). ``parameters``
    carry the run's z* (with_detection). The last returned item is the fitted library setup for later calibration
    tasks, from exactly the laws used to produce those diagnostics."""
    info, _, _, depth, survival, library, survivals, splits, laws, strengths = _library_laws(
        file, evidence_identity, parameters.read_state,
    )
    lib_arr = np.asarray(library, dtype=np.intp)
    lib_counts = np.bincount(lib_arr, minlength=len(laws)) if len(lib_arr) else np.zeros(len(laws), dtype=np.int64)
    libraries = [dict(library=k, samples=int(lib_counts[k]), status=law.status,
                      max_z=float(strengths[k]["max_z"]),
                      bin_bp=None if strengths[k]["bin_bp"] is None else list(strengths[k]["bin_bp"]),
                      usable=int(strengths[k]["usable"]), applied_loss=strengths[k].get("applied_loss"),
                      covariance_loss=strengths[k].get("covariance_loss"),
                      zero_loss_check=strengths[k].get("zero_loss_check"), carry_bp=law.carry_bp,
                      law="exponential" if law.carry_bp is not None else "none",
                      median_gap_survival=strengths[k].get("median_gap_survival"))
                 for k, law in enumerate(laws)]
    splits = [dict(split, sizes=list(split["sizes"]), parts_max_z=list(split["parts_max_z"]),
                   parts_status=list(split["parts_status"])) for split in splits]

    def law_payload(law):
        return dict(grid=law.grid, weights=law.weights, loss=law.loss, status=law.status, fitted_loss=law.fitted_loss,
                    carry_bp=law.carry_bp)

    setup = dict(
        samples=_sample_summary(info["contig"], from_payload(EvidenceDecisions, info["decisions"]), depth),
        library=library, survival=law_payload(survival),
        survivals=tuple(None if law is None else law_payload(law) for law in survivals), splits=splits,
    )
    return libraries, splits, setup


def detection_margins(contigs, detection, route: str, tolerance: float) -> tuple[list, list, list]:
    """(libraries, splits, warnings) of the run: every analysed contig's libraries and candidate splits (``contigs``:
    [(contig, libraries, splits)] of contig_read_libraries, libraries None where not assessed) with their signed
    margin to z* (statistic - z*) and near_edge, and one run-report warning line per library or split near the edge,
    naming the run's calibration ``route``. A library is near the edge when its largest excess / SE lies within a
    factor of two of z* (reads.near_detection_edge); a candidate split when its contrast does and the contrast
    decides it (its parts' survival laws differ by more than ``tolerance``, library_survival_tolerance: otherwise
    the split fails on the material difference whatever its contrast; on a library that shares reads the
    two-means partition gives contrasts of 4-10 between parts of one law, which the tolerance rejects)."""
    z, tests, alpha = float(detection["z"]), int(detection["tests"]), float(detection["alpha"])
    libraries, splits, warnings = [], [], []
    for contig, rows, candidates in contigs:
        for row in rows or ():
            near = reads.near_detection_edge(row["max_z"], z)
            margin = float(row["max_z"]) - z
            libraries.append(dict(row, contig=contig, margin=margin, near_edge=near))
            if near:
                side = "sharing" if row["status"] == "fitted" else "no sharing"
                where = ("no usable bin" if row["bin_bp"] is None else
                         f"lag bin {row['bin_bp'][0]}-{row['bin_bp'][1]} bp")
                warnings.append(
                    f"read sharing: {contig} library {row['library']} ({row['samples']} samples): {side} detected, "
                    f"largest excess/SE {row['max_z']:.4f} at {where} vs z* {z:.4f} (margin {margin:+.4f}; "
                    f"{row['usable']} usable bins; M {tests} tests, alpha {alpha:g}; calibration route '{route}'): "
                    f"the read-state decision for this library is close to the detection edge.")
        for split in candidates or ():
            near = reads.near_detection_edge(split["z"], z) and float(split["survival_difference"]) > tolerance
            margin = float(split["z"]) - z
            splits.append(dict(split, contig=contig, margin=margin, near_edge=near))
            if near:
                verdict = "accepted" if split["accepted"] else "rejected"
                warnings.append(
                    f"read sharing: {contig} candidate library split {split['sizes'][0]} / {split['sizes'][1]} "
                    f"samples (level {split['level']}): {verdict}, contrast {split['z']:.4f} vs z* {z:.4f} (margin "
                    f"{margin:+.4f}; survival difference {split['survival_difference']:.4f}; parts' largest "
                    f"excess/SE {split['parts_max_z'][0]:.4f} / {split['parts_max_z'][1]:.4f}; calibration route "
                    f"'{route}'): the library grouping is close to the detection edge.")
    return libraries, splits, warnings


def read_state_route(parameters: PaintingParameters) -> str:
    """The run's read-state route: READ_STATE_ON when read_classes > 1, READ_STATE_ONE_CLASS when read_classes = 1.
    Whether any library shares reads does not choose a route: a library without measured sharing is the
    zero-survival case of the same chain (reads.no_survival) and takes the same computation."""
    return READ_STATE_ONE_CLASS if parameters.read_classes == 1 else READ_STATE_ON


def effective_painting(parameters: PaintingParameters, calibration) -> PaintingParameters:
    """The painting parameters the run paints with: ``parameters`` (its declared foreign-read share included) with the
    run's detection threshold z* (the calibration's read_detection; ``calibration``: its payload). The paintings
    carry them, so every consumer of a painting (the pedigree's source chain and map scale included) takes the same
    share and the same threshold."""
    if parameters.read_classes == 1:
        return parameters
    # the run's family-wise detection threshold z*, which every read-state builder of the run uses
    return with_detection(parameters, calibration["read_detection"])


def _manifest_fixed_error(file: CheckpointFile) -> float | None:
    """Read ``parameters.evidence.read_model.fixed_error`` from the contig's sibling run manifest, or None."""
    if getattr(file, "kind", None) != "contig" or not hasattr(file, "path"):
        return None
    contig_dir = os.path.dirname(file.path)
    if os.path.basename(contig_dir) != CONTIG_DIRECTORY:
        return None
    run_path = os.path.join(os.path.dirname(contig_dir), RUN_FILE)
    if not os.path.isfile(run_path):
        return None
    run = CheckpointFile(run_path, kind="run")
    if not run.has("manifest/run"):
        return None
    manifest = run.get("manifest/run")
    try:
        return float(manifest["parameters"]["evidence"]["read_model"]["fixed_error"])
    except (KeyError, TypeError, ValueError):
        return None


def _resident_counts(counts: PairArray) -> np.ndarray:
    """Project the already checked dictionary once for the repeated, contiguous painting kernels."""
    n, sites, _ = counts.shape
    output = np.empty(counts.shape, dtype=np.int32)

    def project(rows):
        output[rows] = counts.gather(rows, slice(None))

    # Bound temporary projections to about 8 MiB per active thread or one row.
    step = max(1, min(-(-n // live_threads()), (8 << 20) // max(1, 8 * sites)))
    threaded_each(project, (slice(start, start + step) for start in range(0, n, step)))
    return output


def stage_builder(
    base: Callable,
    file: CheckpointFile,
    evidence_identity: str,
    cohort: np.ndarray,
    confidence_correlation: float | None,
    parameters: PaintingParameters,
    *,
    unit_batches: bool = False,
    label_correlation: float | None = None,
    read_setup=None,
    corrected_rows: tuple[int, ...] = (),
    allele_misread: float = 0.0,
    fixed_error: float | None = None,
    resident: tuple[object, np.ndarray] | None = None,
) -> Callable:
    """The emission builder of one contig's painting: ``base`` unchanged when ``parameters.read_classes`` is 1 (no read
    state), else the read-state builder with 2 minor + 3 = read_classes classes over ``base``'s emissions. Its inputs
    are the contig's dense counts and positions, the read-sharing record's survival fit, per-library survival fits
    when the samples form several libraries, the evidence read model's fitted per-sample error rates (or the evidence
    stage's configured ``fixed_error`` when the fixed binomial model applied, falling back to ``settings.fallback_error``
    when neither ``fixed_error`` nor a sibling run manifest supplies it), and the samples' covering depths per homologue
    (mean called depth / 2 / (1 - loss)). Samples deep at every site bypass the read state (ReadEmissionBuilder: the
    emission without read state exactly); a library without read sharing (survival status 'none') takes the same
    chain at survival zero.
    ``unit_batches``: a batch whose every sample bypasses is carried with one class (ReadEmissionBuilder; the
    painting's and the calibration's consumers read the class count from the batch; a consumer that assumes
    read_classes classes keeps the default). ``label_correlation``: the label-error strength
    (parameters.LABEL_ERROR_CORRELATION) when an opt-in diagnostic decode of this builder requests the
    label-error statistic, else None (the production default). The projected pilot consumes the
    underlying site tables. Ordinary matrix callers use the bin-level correction
    (science.painting.read_factor). When calibration already fitted the libraries, its robustness
    receipt supplies the same laws, memberships and raw sample summaries through ``read_setup``. Painting can
    project resident dictionary counts once. Phase can supply a lazy resident view for its single pass.
    ``corrected_rows``: the samples whose
    likelihood rows QC A replaced (contamination.corrected_evidence_with_rows, which every consumer of the corrected
    evidence passes here): they carry no uniform foreign class (ReadEmissionBuilder)."""
    if parameters.read_classes == 1:
        return base
    settings = parameters.read_state
    minor = split_minor(parameters.read_classes)
    if read_setup is None:
        info, counts, positions, depth, survival, library, survivals, splits, laws, _ = _library_laws(
            file, evidence_identity, settings
        )
        summary = _sample_summary(info["contig"], from_payload(EvidenceDecisions, info["decisions"]), depth)
        del depth
    else:
        summary = read_setup["samples"]
        if resident is not None:
            counts, positions = resident
            if isinstance(counts, PairArray):
                counts = _resident_counts(counts)
        else:
            arrays = evidence_records.load_arrays(file, ("counts", "positions"), expected_identity=evidence_identity)
            counts, positions = arrays["counts"], arrays["positions"]
        survival = reads.ReadSurvival(**read_setup["survival"])
        library, splits = read_setup["library"], read_setup["splits"]
        survivals = [None if law is None else reads.ReadSurvival(**law) for law in read_setup["survivals"]]
        laws = [survival if law is None else law for law in survivals]
    if summary["fitted"] is None:
        # the evidence stage's fixed binomial model (science.evidence.run: fixed_model(read_model.fixed_error))
        resolved_error = fixed_error if fixed_error is not None else _manifest_fixed_error(file)
        if resolved_error is None:
            resolved_error = settings.fallback_error
        error_rate = np.full(counts.shape[0], float(resolved_error))
        heterozygote = np.full(counts.shape[0], 0.5, dtype=np.float64)
        het_inverse = 0.0
    else:
        error_rate, heterozygote, het_inverse = summary["fitted"]
    lib_arr = np.asarray(library, dtype=np.intp)
    if len(survivals) > 1 and len(lib_arr):
        losses = np.array([law.loss for law in laws], dtype=np.float64)
        loss = losses[lib_arr]
    else:
        loss = np.full(counts.shape[0], survival.loss)
    covering = summary["mean_depth"] / 2.0 / np.maximum(1.0 - loss, 1.0 - settings.maximum_loss)
    deep = summary["minimum_depth"] >= reads.deep_depth(minor, settings.deep_tail)
    z_text = f"{settings.detection_z:.3f}" if settings.detection_z is not None else "none"
    lib_counts = (
        np.bincount(lib_arr, minlength=len(survivals)) if len(lib_arr) else np.zeros(len(survivals), dtype=np.int64)
    )
    record_diagnostic(
        f"{summary['contig']}: painting read state, {parameters.read_classes} classes; libraries "
        f"{[int(lib_counts[k]) for k in range(len(survivals))]} (candidate splits {splits}); "
        f"{int(deep.sum())} of {len(deep)} samples deep at every site; "
        f"{int(sum(int(lib_counts[k]) for k, law in enumerate(laws) if law.status != 'fitted'))} samples in "
        f"libraries without read sharing (survival zero, same chain; detection z* {z_text}); "
        f"covering depth per homologue median "
        f"{float(np.median(covering)) if len(covering) else 0.0:.2f}; "
        f"foreign share {parameters.foreign_read_share:g}"
        + (f" (none for the {len(corrected_rows)} QC A-corrected samples {list(corrected_rows)})"
           if corrected_rows and parameters.foreign_read_share else "")
    )
    # Table chunks use the ordered map. Site kernels use the ambient team.
    operational_share = parameters.foreign_read_share
    return ReadEmissionBuilder(base, counts, positions, survival, error_rate, covering, cohort, minor, settings,
                               confidence_correlation, library, survivals, map_work=threaded_each,
                               unit_batches=unit_batches, label_correlation=label_correlation,
                               foreign_read_share=operational_share,
                               corrected_rows=corrected_rows, allele_misread=allele_misread,
                               heterozygote=heterozygote, het_inverse=het_inverse)
