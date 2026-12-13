"""Self-contained REF/ALT BCF swapper and stage-by-stage equivariance comparator for the standing pipeline swap test.

Continuous outputs are compared at rtol = 1e-6, atol = 1e-9 (AGENTS 2.6): iterative fits (EM, Newton, Brent) under
opposite allele ordering can differ at ~1e-12..1e-10 relative, while 1e-6 stays orders of magnitude below any decision
scale (probabilities, frequencies, rates, logits). Discrete values (calls, decisions, counts, flags, positions, edges)
compare exact. Search and tie diagnostics are excluded.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np

# 1e-6 relative, 1e-9 absolute: accommodates float rounding and iterative-solver tolerance across swapped arithmetic
# while remaining far below any meaningful scale of fitted rates, frequencies or log-odds (AGENTS 2.6).
RTOL = 1e-6
ATOL = 1e-9

_INT = re.compile(r"^[+-]?\d+$")
_PAIR = re.compile(r"([^\t,]*),([^\t,]*)")
_GT_SPLIT = re.compile(r"([/|])")
_INT_END = -2147483647

IGNORED_COLUMNS = frozenset({"elapsed_seconds"})
# Optimizer convergence-step counters are diagnostic: damped Newton / line-search steps can differ by 1-3 iterations
# near floating-point KKT resolution (~1e-14) while fitted shares, KKT gap, site counts, and rates agree.
IGNORED_TABLE_COLUMNS = {
    "founder_refit/site_miss_fit.csv": frozenset({"share_iterations"}),
}
IGNORED_KEYS = frozenset({
    "checkpoint_root", "reference_vcf", "elapsed_seconds", "release_elapsed_seconds", "seconds",
    "timings", "elapsed", "wall_seconds", "cpu_seconds", "fold_seconds", "derivation",
})
DIAGNOSTIC_KEYS = frozenset({"projected_gradient_norm", "gradient_norm", "gradient_max"})
DIAGNOSTIC_PATHS = frozenset({"site_miss/iterations"})

_DIRECTION = {"ALT": "REF", "REF": "ALT"}
SWAP_RULES = {
    "quality/samples.csv": {"heterozygote_fit": "one_minus"},
    "founder_refit/site_miss.csv": {"direction": ("map", _DIRECTION)},
    "founder_refit/site_miss_fit.csv": {"alt_loss_sites": ("pair", "ref_loss_sites")},
}
JSON_SWAP_RULES = {
    "export/manifest.json": [(("contigs", "*", "sites", "common_allele"), ("pair", "ref", "alt"))],
}
ROW_COLUMNS = {
    "painting/sample_segments.csv": {"label": "row", "rows": "rows"},
    "painting/founder_support.csv": {"founder": "row"},
    "painting/founder_support_windows.csv": {"founder": "row"},
}
NON_DIAGNOSTIC_TABLES = [
    ("quality/samples.csv", ("contig", "sample")),
    ("quality/segments.csv", ("contig", "sample", "partner", "start")),
    ("quality/flagged_libraries.csv", None),
    ("relatedness/families.csv", ("sample",)),
    ("relatedness/half_sib_links.csv", ("family_a", "family_b")),
    ("painting/founder_counts.csv", ("contig", "component")),
    ("painting/calibration_divisor.csv", ("contig", "divisor", "fold")),
    ("painting/painting_model.csv", ("contig", "component")),
    ("painting/sample_segments.csv", ("contig", "sample", "component", "track", "start")),
    ("painting/sample_switches.csv", ("contig", "sample")),
    ("painting/founder_support.csv", ("contig", "component", "founder")),
    ("painting/founder_support_windows.csv", ("contig", "component", "founder", "first_variant_1based")),
    ("painting/label_continuity.csv", ("contig", "component", "position")),
    ("painting/pair_sharing.csv", None),
    ("painting/pair_sharing_chromosomes.csv", None),
    ("quality/contamination.csv", ("sample",)),
    ("founder_refit/summary.csv", ("contig",)),
    ("founder_refit/excluded_samples.csv", ("contig", "item")),
    ("founder_refit/site_miss.csv", ("contig", "position")),
    ("founder_refit/site_miss_fit.csv", None),
    ("pedigree/relationships.csv", ("sample",)),
    ("pedigree/partial_relationships.csv", ("sample",)),
    ("pedigree/candidate_sets.csv", ("sample",)),
    ("pedigree/complete_relationships.csv", ("sample",)),
    ("pedigree/parent_state_calls.csv", ("sample",)),
    ("pedigree/call_explanations.csv", ("sample",)),
    ("pedigree/alternative_explanations.csv", ("sample", "parent_state", "parent1", "parent2")),
    ("pedigree/sibling_guard.csv", ("parent", "child")),
    ("pedigree/exclusion_evidence.csv", ("sample", "candidate_parent")),
    ("pedigree/exclusion_diagnostics.csv", ("sample",)),
    ("pedigree/relative_contrasts.csv", ("sample", "candidate_parent")),
    ("pedigree/search_diagnostics.csv", ("sample",)),
    ("pedigree/diagnostics.csv", ("sample",)),
    ("pedigree/cell_items.csv", ("source_table", "sample", "parent", "child", "column", "item")),
    ("pedigree/block_summary.csv", ("contig", "block")),
    ("pedigree/chromosome_summary.csv", ("contig",)),
    ("pedigree/evidence_summary.csv", ("contig",)),
    ("family_phase/summary.csv", ("contig",)),
    ("recombination/crossovers.csv", ("contig", "parent", "child", "parent_slot", "left_bp")),
    ("recombination/meioses.csv", ("contig", "parent", "child", "parent_slot")),
    ("recombination/coverage.csv", ("contig", "parent", "child", "parent_slot", "left_bp")),
    ("recombination/map.csv", ("contig", "left_bp")),
    ("recombination/junctions.csv", ("contig", "locus")),
    ("recombination/junction_members.csv", ("contig", "locus", "column", "item")),
    ("recombination/summary.csv", ("contig",)),
    ("export/founder_identity.csv", ("contig", "column", "block")),
]
NON_DIAGNOSTIC_JSONS = [
    "relatedness/summary.json",
    "painting/calibration.json",
    "pedigree/summary.json",
    "export/manifest.json",
]


# ----------------------------------------------------------------------------------------------------------------------
# Pure-Python + cyvcf2/htslib BCF REF/ALT swapper and decoder check


def _header_numbers(header_lines: list[str]) -> dict[tuple[str, str], str]:
    numbers = {}
    for line in header_lines:
        for kind in ("INFO", "FORMAT"):
            if line.startswith(f"##{kind}=<"):
                body = line[len(kind) + 4:]
                ident = re.search(r"(?:^|,)ID=([^,>]+)", body)
                number = re.search(r"(?:^|,)Number=([^,>]+)", body)
                if ident and number:
                    numbers[(kind, ident.group(1))] = number.group(1)
    return numbers


def _swap_gt(value: str) -> str:
    if value in (".", ""):
        return value
    parts = _GT_SPLIT.split(value)
    for i in range(0, len(parts), 2):
        if parts[i] == "0":
            parts[i] = "1"
        elif parts[i] == "1":
            parts[i] = "0"
    return "".join(parts)


def _reverse_list(value: str) -> str:
    if "," not in value:
        return value
    return ",".join(reversed(value.split(",")))


def _one_minus_decimal(text: str) -> str:
    if text == ".":
        return text
    try:
        return str(Decimal(1) - Decimal(text))
    except InvalidOperation:
        return text


class _RecordTransformer:
    def __init__(self, numbers: dict[tuple[str, str], str]):
        self.numbers = numbers

    def _transform_info(self, text: str) -> str:
        if text == ".":
            return text
        items = text.split(";")
        values = {k: v for item in items if "=" in item for k, v in (item.split("=", 1),)}
        out = []
        for item in items:
            if "=" not in item:
                out.append(item)
                continue
            key, value = item.split("=", 1)
            number = self.numbers.get(("INFO", key))
            if key == "AF" and number == "A":
                out.append(f"AF={_one_minus_decimal(value)}")
            elif key == "AC" and number == "A":
                an = values.get("AN")
                if value == ".":
                    out.append(item)
                elif an is not None and an != ".":
                    out.append(f"AC={int(an) - int(value)}")
            elif number in ("R", "G"):
                out.append(f"{key}={_reverse_list(value)}")
            elif number == "A":
                continue
            else:
                out.append(item)
        return ";".join(out) if out else "."

    def line(self, line: str) -> str:
        fields = line.rstrip("\r\n").split("\t")
        ref, alt = fields[3], fields[4]
        if "," in alt or alt in (".", "*", "") or ref in (".", "") or "<" in alt or "[" in alt or "]" in alt or "<" in ref:
            return "\t".join(fields)
        fields[3], fields[4] = alt, ref
        if len(fields) > 7:
            fields[7] = self._transform_info(fields[7])
        if len(fields) > 9:
            keys = fields[8].split(":")
            if fields[8] == "AD" and self.numbers.get(("FORMAT", "AD")) == "R":
                fields = fields[:9] + [_PAIR.sub(r"\2,\1", "\t".join(fields[9:]))]
            else:
                actions = []
                for key in keys:
                    number = self.numbers.get(("FORMAT", key))
                    if key == "GT":
                        actions.append("gt")
                    elif number in ("R", "G"):
                        actions.append("rev")
                    elif number == "A":
                        actions.append("drop")
                    else:
                        actions.append("keep")
                keep = [i for i, a in enumerate(actions) if a != "drop"]
                new_samples = []
                for sample in fields[9:]:
                    values = sample.split(":")
                    out = []
                    for i in keep:
                        if i >= len(values):
                            break
                        value = values[i]
                        if actions[i] == "gt":
                            value = _swap_gt(value)
                        elif actions[i] == "rev":
                            value = _reverse_list(value)
                        out.append(value)
                    new_samples.append(":".join(out) if out else ".")
                if len(keep) != len(keys):
                    fields[8] = ":".join(keys[i] for i in keep) if keep else "."
                fields = fields[:9] + new_samples
        return "\t".join(fields)


def swap_bcf(source: Path, target: Path) -> Path:
    """Write a REF/ALT-swapped BCF copy of ``source`` to ``target`` (with ``target.csi``)."""
    import cyvcf2

    from haplotype_reconstruction.outputs.export.vcf import RecordWriter, build_index

    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    reader = cyvcf2.VCF(str(source))
    raw_lines = reader.raw_header.splitlines(keepends=True)
    header_meta = [line for line in raw_lines if line.startswith("##")]
    numbers = _header_numbers([line.rstrip("\r\n") for line in header_meta])
    extra = '##swap_ref_alt=<Tool="tests/support/swap.py",Description="REF/ALT exchanged">\n'
    header = "".join(header_meta) + extra + "".join(line for line in raw_lines if not line.startswith("##"))
    transformer = _RecordTransformer(numbers)
    with tempfile.TemporaryDirectory(prefix=".swap-bcf-", dir=str(target.parent)) as temporary:
        partial = Path(temporary) / "swapped.bcf"
        writer = RecordWriter(partial, header, "bcf")
        try:
            for variant in reader:
                writer.write(transformer.line(str(variant)))
        finally:
            writer.close()
            reader.close()
        build_index(partial, Path(f"{partial}.csi"), csi=True)
        os.replace(f"{partial}.csi", f"{target}.csi.tmp")
        os.replace(partial, target)
        os.replace(f"{target}.csi.tmp", f"{target}.csi")
    return target


def _valid_count(row: np.ndarray, is_float: bool) -> int:
    if is_float:
        bits = np.asarray(row, dtype=np.float32).view(np.uint32)
        end = bits == 0x7F800002
    else:
        end = np.asarray(row) == _INT_END
    return int(np.argmax(end)) if end.any() else len(row)


def _reverse_valid(array: np.ndarray) -> np.ndarray:
    out = np.array(array, copy=True)
    is_float = out.dtype.kind == "f"
    for i in range(out.shape[0]):
        k = _valid_count(out[i], is_float)
        out[i, :k] = out[i, :k][::-1]
    return out


def _same_decoded(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return np.array_equal(a.astype(np.float32).view(np.uint32), b.astype(np.float32).view(np.uint32))
    return np.array_equal(a, b)


def verify_bcf_swap(source: Path, target: Path) -> list[str]:
    """Decode ``source`` and ``target`` with cyvcf2 and confirm ``target`` is the exact REF/ALT swap of ``source``."""
    import cyvcf2

    ra, rb = cyvcf2.VCF(str(source)), cyvcf2.VCF(str(target))
    problems: list[str] = []
    try:
        if list(ra.samples) != list(rb.samples):
            return [f"sample axes differ: {len(ra.samples)} vs {len(rb.samples)}"]
        numbers = _header_numbers(ra.raw_header.splitlines())
        ia, ib = iter(ra), iter(rb)
        count = 0
        for a in ia:
            b = next(ib, None)
            if b is None:
                problems.append(f"target missing records starting at {a.CHROM}:{a.POS}")
                break
            count += 1
            ka = (a.CHROM, a.POS, a.ID, a.FILTER)
            kb = (b.CHROM, b.POS, b.ID, b.FILTER)
            if ka != kb:
                problems.append(f"{a.CHROM}:{a.POS} fixed fields differ: {ka} vs {kb}")
            elif len(a.ALT) != 1 or a.ALT[0] in ("*", ".") or a.ALT[0].startswith("<"):
                if a.REF != b.REF or a.ALT != b.ALT:
                    problems.append(f"{a.CHROM}:{a.POS} unswapped record alleles changed")
            else:
                if b.REF != a.ALT[0] or b.ALT != [a.REF]:
                    problems.append(f"{a.CHROM}:{a.POS} REF/ALT not swapped: {(a.REF, a.ALT)} vs {(b.REF, b.ALT)}")
                expected_fmt = [f for f in a.FORMAT if numbers.get(("FORMAT", f)) != "A"]
                if list(b.FORMAT) != expected_fmt:
                    problems.append(f"{a.CHROM}:{a.POS} FORMAT mismatch: {list(b.FORMAT)} != {expected_fmt}")
                else:
                    for field in expected_fmt:
                        if field == "GT":
                            ga, gb = a.genotype.array(), b.genotype.array()
                            flipped = np.where(ga[:, :-1] == 0, 1, np.where(ga[:, :-1] == 1, 0, ga[:, :-1]))
                            if not (np.array_equal(gb[:, :-1], flipped) and np.array_equal(gb[:, -1], ga[:, -1])):
                                problems.append(f"{a.CHROM}:{a.POS} GT mismatch")
                        else:
                            va, vb = a.format(field), b.format(field)
                            expect = _reverse_valid(va) if numbers.get(("FORMAT", field)) in ("R", "G") else va
                            if not _same_decoded(expect, vb):
                                problems.append(f"{a.CHROM}:{a.POS} FORMAT/{field} mismatch")
                info_a, info_b = {k: v for k, v in a.INFO}, {k: v for k, v in b.INFO}
                for key, value in info_a.items():
                    number = numbers.get(("INFO", key))
                    if key == "AF" and number == "A":
                        # BCF encodes float INFO fields in float32.
                        if key not in info_b or abs((1.0 - float(value)) - float(info_b[key])) > 1e-6:
                            problems.append(f"{a.CHROM}:{a.POS} INFO/AF mismatch")
                    elif key == "AC" and number == "A":
                        if "AN" in info_a:
                            if info_b.get(key) != info_a["AN"] - value:
                                problems.append(f"{a.CHROM}:{a.POS} INFO/AC mismatch")
                        elif key in info_b:
                            problems.append(f"{a.CHROM}:{a.POS} INFO/AC kept without AN")
                    elif number in ("R", "G"):
                        expect = tuple(reversed(value)) if isinstance(value, tuple) else value
                        if info_b.get(key) != expect:
                            problems.append(f"{a.CHROM}:{a.POS} INFO/{key} mismatch")
                    elif number == "A":
                        if key in info_b:
                            problems.append(f"{a.CHROM}:{a.POS} INFO/{key} not dropped")
                    elif info_b.get(key) != value:
                        problems.append(f"{a.CHROM}:{a.POS} INFO/{key} mismatch")
                extra = set(info_b) - set(info_a)
                if extra:
                    problems.append(f"{a.CHROM}:{a.POS} INFO extra {sorted(extra)}")
            if len(problems) >= 20:
                break
        if next(ib, None) is not None:
            problems.append("target contains extra trailing records")
        if count == 0:
            problems.append("no records read from BCF")
    finally:
        ra.close()
        rb.close()
    return problems


# ----------------------------------------------------------------------------------------------------------------------
# Numerical / structural comparators


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL) or (math.isnan(a) and math.isnan(b))


def _array_close(a, b) -> bool:
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=RTOL, atol=ATOL, equal_nan=True))


def _float(text: str):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _cell_equal(a: str, b: str) -> bool:
    if a == b:
        return True
    if _INT.match(a) and _INT.match(b):
        return int(a) == int(b)
    fa, fb = _float(a), _float(b)
    if fa is None or fb is None:
        return False
    if math.isnan(fa) and math.isnan(fb):
        return True
    if math.isinf(fa) or math.isinf(fb) or math.isnan(fa) or math.isnan(fb):
        return False
    return abs(fa - fb) <= ATOL + RTOL * max(abs(fa), abs(fb))


def _match_rows(left: np.ndarray, right: np.ndarray) -> dict:
    if left.shape != right.shape:
        return dict(status="shape", shape_a=list(left.shape), shape_b=list(right.shape))
    k = left.shape[0]
    index: dict[bytes, list[int]] = {}
    for j in range(k):
        index.setdefault(right[j].tobytes(), []).append(j)
    perm = []
    for i in range(k):
        candidates = index.get(left[i].tobytes())
        if not candidates:
            break
        perm.append(candidates.pop(0))
    if len(perm) == k:
        return dict(status="identical" if perm == list(range(k)) else "permuted", perm=perm)
    from scipy.optimize import linear_sum_assignment

    cost = np.array([(left[i][None, :] != right).sum(axis=1) for i in range(k)], dtype=np.int64)
    rows, cols = linear_sum_assignment(cost)
    perm = [int(c) for _, c in sorted(zip(rows, cols))]
    rp = right[perm]
    called = (left >= 0) & (rp >= 0)
    return dict(
        status="differs",
        perm=perm,
        allele_mismatch=int(((left != rp) & called).sum()),
        missing_mismatch=int(((left < 0) != (rp < 0)).sum()),
    )


def _flip_calls(calls) -> np.ndarray:
    arr = np.asarray(calls, dtype=np.int8).copy()
    zero, one = arr == 0, arr == 1
    arr[zero], arr[one] = 1, 0
    return arr


def evidence_differences(orig_run: Path, swap_run: Path) -> list[str]:
    """Compare site QC, sample QC, and all fitted read-model candidates modulo REF <-> ALT."""
    from haplotype_reconstruction.interface.api import open_results

    ra, rb = open_results(orig_run), open_results(swap_run)
    if ra.contigs != rb.contigs:
        return [f"contigs differ: {ra.contigs} vs {rb.contigs}"]
    problems: list[str] = []
    max_balance = 0.0
    for contig in ra.contigs:
        ea, eb = ra.evidence_summary(contig), rb.evidence_summary(contig)
        if ea is None or eb is None:
            problems.append(f"{contig}: missing evidence summary")
            continue
        if not np.array_equal(ea.site_quality.kept, eb.site_quality.kept):
            problems.append(f"{contig}: site_quality.kept differs")
        qa, qb = ea.sample_quality, eb.sample_quality
        if (qa is None) != (qb is None):
            problems.append(f"{contig}: sample_quality presence differs")
        elif qa is not None:
            if qa.applied != qb.applied:
                problems.append(f"{contig}: sample_quality.applied {qa.applied} != {qb.applied}")
            if not np.array_equal(qa.flagged, qb.flagged):
                problems.append(f"{contig}: sample_quality.flagged differs")
            if qa.heterozygote_fit is not None and not _array_close(qa.heterozygote_fit, 1.0 - qb.heterozygote_fit):
                problems.append(f"{contig}: sample_quality.heterozygote_fit does not mirror")
        ma, mb = ea.read_model, eb.read_model
        if ma.selected != mb.selected:
            problems.append(f"{contig}: read_model.selected {ma.selected} vs {mb.selected}")
        if set(ma.scores) != set(mb.scores) or any(
            not _close(ma.scores[k][0], mb.scores[k][0]) for k in ma.scores if k in mb.scores
        ):
            problems.append(f"{contig}: read_model.scores differ")
        if set(ma.candidates) != set(mb.candidates):
            problems.append(f"{contig}: read_model candidates differ: {set(ma.candidates)} vs {set(mb.candidates)}")
            continue
        for name, fa in ma.candidates.items():
            fb = mb.candidates[name]
            if not _array_close(fa.error_logit, fb.error_logit):
                problems.append(f"{contig} {name}: error_logit differs")
            if not _array_close(fa.balance_logit, -np.asarray(fb.balance_logit)):
                problems.append(f"{contig} {name}: balance_logit does not negate")
            max_balance = max(max_balance, float(np.max(np.abs(fa.balance_logit), initial=0.0)))
            if (fa.log_concentration is None) != (fb.log_concentration is None):
                problems.append(f"{contig} {name}: log_concentration presence differs")
            elif fa.log_concentration is not None and not _close(fa.log_concentration, fb.log_concentration):
                problems.append(f"{contig} {name}: log_concentration {fa.log_concentration} != {fb.log_concentration}")
            expected_mix = np.column_stack((-fb.mixing[:, 0], fb.mixing[:, 1] - fb.mixing[:, 0]))
            if not _array_close(fa.mixing, expected_mix):
                problems.append(f"{contig} {name}: mixing does not reflect")
            da, db = fa.details, fb.details
            for field in ("identifiable_sample_effects", "polish_failures", "sample_fit_failures",
                          "polish_steps", "polish_converged"):
                va, vb = getattr(da, field, None), getattr(db, field, None)
                if va != vb:
                    problems.append(f"{contig} {name}.{field}: {va} != {vb}")
            if hasattr(da, "hyper_mean") != hasattr(db, "hyper_mean"):
                problems.append(f"{contig} {name}.hyper_mean presence differs")
            elif hasattr(da, "hyper_mean"):
                if not _close(float(da.hyper_mean[0]), float(db.hyper_mean[0])):
                    problems.append(f"{contig} {name}.hyper_mean[0] differs")
                if not _close(float(da.hyper_mean[1]), -float(db.hyper_mean[1])):
                    problems.append(f"{contig} {name}.hyper_mean[1] does not negate")
                if not _array_close(da.hyper_variance, db.hyper_variance):
                    problems.append(f"{contig} {name}.hyper_variance differs")
    if max_balance <= 1e-3:
        problems.append(f"expected reference bias in read model balance_logit, observed max |logit| = {max_balance}")
    return problems


def founder_panel_differences(orig_run: Path, swap_run: Path) -> tuple[list[str], dict[tuple[str, int], dict[int, int]]]:
    """Compare all founder-stage panels modulo REF <-> ALT and row permutations; also return painting row maps."""
    from haplotype_reconstruction.interface.api import open_results
    from haplotype_reconstruction.results.panels import FOUNDER_STAGES

    ra, rb = open_results(orig_run), open_results(swap_run)
    problems: list[str] = []
    painting_maps: dict[tuple[str, int], dict[int, int]] = {}
    for contig in ra.contigs:
        for stage in FOUNDER_STAGES:
            pa, pb = ra.stage_panels(contig, stage), rb.stage_panels(contig, stage)
            if len(pa) != len(pb):
                problems.append(f"{contig} {stage}: component count {len(pa)} != {len(pb)}")
                continue
            for comp, (x, y) in enumerate(zip(pa, pb)):
                if not np.array_equal(x.positions, y.positions):
                    problems.append(f"{contig} {stage} c{comp}: positions differ")
                    continue
                match = _match_rows(np.asarray(x.calls, dtype=np.int8), _flip_calls(y.calls))
                if match["status"] in ("shape", "differs"):
                    problems.append(f"{contig} {stage} c{comp}: {match}")
                elif stage == "painting" and "perm" in match:
                    painting_maps[(contig, comp)] = {int(b): int(a) for a, b in enumerate(match["perm"])}
    return problems, painting_maps


def _read_vcf(path: Path) -> dict:
    import cyvcf2

    reader = cyvcf2.VCF(str(path))
    samples = list(reader.samples)
    positions, filters, gts, ps = [], [], [], []
    has_ps = "PS" in [h["ID"] for h in reader.header_iter() if h["HeaderType"] == "FORMAT"]
    for v in reader:
        positions.append(v.POS)
        filters.append(v.FILTER or "PASS")
        gts.append(v.genotype.array() if samples else np.zeros((0, 3), np.int16))
        if has_ps and samples:
            p = v.format("PS")
            ps.append(p[:, 0] if p is not None else np.full(len(samples), -2147483648))
    comp_headers = [line for line in reader.raw_header.splitlines() if line.startswith("##component=")]
    reader.close()
    stacked_gt = np.stack(gts) if gts else np.zeros((0, len(samples), 3), np.int16)
    return dict(
        samples=samples,
        positions=np.asarray(positions, dtype=np.int64),
        filters=filters,
        gt=stacked_gt,
        ps=np.stack(ps) if ps else None,
        comp_headers=comp_headers,
    )


def vcf_differences(orig_run: Path, swap_run: Path, contigs: tuple[str, ...]) -> list[str]:
    """Compare exported founder and phased-sample VCFs for every contig modulo REF <-> ALT."""
    problems: list[str] = []
    for contig in contigs:
        fa = _read_vcf(orig_run / "export" / f"{contig}.founders.vcf.gz")
        fb = _read_vcf(swap_run / "export" / f"{contig}.founders.vcf.gz")
        if not np.array_equal(fa["positions"], fb["positions"]):
            problems.append(f"{contig}.founders.vcf.gz: site positions differ")
        elif fa["filters"] != fb["filters"]:
            problems.append(f"{contig}.founders.vcf.gz: FILTER values differ")
        elif fa["samples"] != fb["samples"]:
            problems.append(f"{contig}.founders.vcf.gz: founder columns differ")
        elif fa["comp_headers"] != fb["comp_headers"]:
            problems.append(f"{contig}.founders.vcf.gz: component headers differ")
        else:
            segments: dict[str, list[int]] = {}
            for idx, name in enumerate(fa["samples"]):
                segments.setdefault(name.split("_")[0], []).append(idx)
            for seg, cols in segments.items():
                match = _match_rows(fa["gt"][:, cols, 0].T.astype(np.int8), _flip_calls(fb["gt"][:, cols, 0].T))
                if match["status"] in ("shape", "differs"):
                    problems.append(f"{contig}.founders.vcf.gz {seg}: {match}")

        sa = _read_vcf(orig_run / "export" / f"{contig}.samples.vcf.gz")
        sb = _read_vcf(swap_run / "export" / f"{contig}.samples.vcf.gz")
        if not np.array_equal(sa["positions"], sb["positions"]) or sa["samples"] != sb["samples"]:
            problems.append(f"{contig}.samples.vcf.gz: axis differs")
            continue
        if sa["filters"] != sb["filters"]:
            problems.append(f"{contig}.samples.vcf.gz: FILTER values differ")
        ga, gb = sa["gt"], sb["gt"]
        a0, a1, pha = ga[..., 0], ga[..., 1], ga[..., 2].astype(bool)
        b0 = _flip_calls(gb[..., 0])
        b1 = _flip_calls(gb[..., 1])
        phb = gb[..., 2].astype(bool)
        nmiss_a = (a0 < 0).astype(int) + (a1 < 0).astype(int)
        nmiss_b = (b0 < 0).astype(int) + (b1 < 0).astype(int)
        if not np.array_equal(nmiss_a, nmiss_b):
            problems.append(f"{contig}.samples.vcf.gz: missingness differs")
        full = (nmiss_a == 0) & (nmiss_b == 0)
        if np.any(full & ((a0 + a1) != (b0 + b1))):
            problems.append(f"{contig}.samples.vcf.gz: diploid dosages differ")
        partial = (nmiss_a == 1) & (nmiss_b == 1)
        ca, cb = np.where(a0 >= 0, a0, a1), np.where(b0 >= 0, b0, b1)
        if np.any(partial & (ca != cb)):
            problems.append(f"{contig}.samples.vcf.gz: partial calls differ")
        if not np.array_equal(pha, phb):
            problems.append(f"{contig}.samples.vcf.gz: phased flags differ")
        if (sa["ps"] is None) != (sb["ps"] is None):
            problems.append(f"{contig}.samples.vcf.gz: PS presence differs")
        elif sa["ps"] is not None and sb["ps"] is not None:
            if not np.array_equal(sa["ps"], sb["ps"]):
                problems.append(f"{contig}.samples.vcf.gz: phase sets differ")
            both_het = pha & phb & full & (a0 != a1) & (b0 != b1)
            order_diff = both_het & (a0 != b0)
            for s in range(ga.shape[1]):
                sel = both_het[:, s]
                if not sel.any():
                    continue
                ids, diff = sa["ps"][sel, s], order_diff[sel, s]
                for value in np.unique(ids):
                    block = diff[ids == value]
                    if block.any() and not block.all():
                        problems.append(f"{contig}.samples.vcf.gz sample {sa['samples'][s]} PS={value}: partial phase flip")
                        break
    return problems


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or ()), list(reader)


def _apply_csv_rule(value: str, rule) -> str:
    if rule == "one_minus":
        parsed = _float(value)
        if parsed is None or value in ("", "NA"):
            return value
        return repr(1.0 - parsed)
    if isinstance(rule, tuple) and rule[0] == "map":
        return rule[1].get(value, value)
    return value


def _map_row(value: str, mapping: dict[int, int] | None) -> str:
    if value == "" or mapping is None or not _INT.match(value):
        return value
    return str(mapping.get(int(value), f"?{value}"))


def _map_rows(value: str, mapping: dict[int, int] | None) -> str:
    if value == "":
        return value
    try:
        rows = [int(x) for x in value.split(";")]
    except ValueError:
        return value
    if mapping is not None:
        rows = [mapping.get(r, -1 - r) for r in rows]
    return ";".join(str(r) for r in sorted(rows))


def _loss_rate_identifiable(rows_a: list[dict[str, str]], rows_b: list[dict[str, str]]) -> bool:
    for rows in (rows_a, rows_b):
        for row in rows:
            if int(row.get("hard_sites", 0) or 0) > 0:
                return True
            if float(row.get("loss_share", 0.0) or 0.0) > RTOL:
                return True
    return False


def _compare_csv(
    name: str, path_a: Path, path_b: Path, painting_maps: dict, keys: tuple[str, ...] | None = None
) -> list[str]:
    if not path_a.exists() and not path_b.exists():
        return []
    if not path_a.exists() or not path_b.exists():
        return [f"{name}: present in only one run"]
    cols_a, rows_a = _read_csv_rows(path_a)
    cols_b, rows_b = _read_csv_rows(path_b)
    if cols_a != cols_b:
        return [f"{name}: columns differ ({cols_a} != {cols_b})"]
    rules = SWAP_RULES.get(name, {})
    for col, rule in rules.items():
        if isinstance(rule, tuple) and rule[0] == "pair":
            other = rule[1]
            if col in cols_b and other in cols_b:
                for row in rows_b:
                    row[col], row[other] = row[other], row[col]
        elif col in cols_b:
            for row in rows_b:
                row[col] = _apply_csv_rule(row[col], rule)
    if name in ROW_COLUMNS:
        for col, kind in ROW_COLUMNS[name].items():
            if col not in cols_b:
                continue
            fn = _map_row if kind == "row" else _map_rows
            for row in rows_b:
                comp = int(row["component"]) if _INT.match(row["component"]) else None
                row[col] = fn(row[col], painting_maps.get((row["contig"], comp)) if comp is not None else None)
            if kind == "rows":
                for row in rows_a:
                    row[col] = _map_rows(row[col], None)
    if len(rows_a) != len(rows_b):
        return [f"{name}: row count differs ({len(rows_a)} != {len(rows_b)})"]
    if keys is None:
        keys = dict(NON_DIAGNOSTIC_TABLES).get(name)
    if keys is not None and all(k in cols_a for k in keys):
        key_fn = lambda r: tuple(r[k] for k in keys)
        rows_a = sorted(rows_a, key=key_fn)
        rows_b = sorted(rows_b, key=key_fn)
    ignored = IGNORED_COLUMNS | IGNORED_TABLE_COLUMNS.get(name, frozenset())
    # When both runs detect zero allele loss (hard_sites == 0 and loss_share <= RTOL), all rates in
    # MISS_RATE_GRID share a flat likelihood up to floating-point rounding and zero site calls use `hard_rate`.
    if name == "founder_refit/site_miss_fit.csv" and not _loss_rate_identifiable(rows_a, rows_b):
        ignored = ignored | {"hard_rate"}
    columns = [c for c in cols_a if c not in ignored]
    out: list[str] = []
    for idx, (ra, rb) in enumerate(zip(rows_a, rows_b)):
        for col in columns:
            if name == "quality/samples.csv" and col == "heterozygote_fit":
                # formatted to :.3f in outputs/reports/evidence.py (half-ULP ties at 0.xxx5 can differ by 0.001)
                if ra[col] == rb[col]:
                    continue
                try:
                    if abs(float(ra[col]) - float(rb[col])) <= 1e-3 + 1e-9:
                        continue
                except ValueError:
                    pass
            if name == "pedigree/exclusion_evidence.csv" and col in ("log_e", "log_e_lower", "log_e_upper"):
                # Summed multi-thousand-site log-likelihoods (nats) inherit O(1e-7) absolute drift from O(1e-11)
                # iterative robustness_epsilon solver tolerance; 1e-6 nats is ~1e7x below exclusion scale (AGENTS 2.6).
                if ra[col] == rb[col]:
                    continue
                try:
                    if math.isclose(float(ra[col]), float(rb[col]), rel_tol=RTOL, abs_tol=1e-6):
                        continue
                except ValueError:
                    pass
            if not _cell_equal(ra[col], rb[col]):
                out.append(f"{name} row {idx} col {col}: {ra[col]!r} != {rb[col]!r}")
                if len(out) >= 5:
                    return out
    return out


def _match_path(path: tuple[str, ...], pattern: tuple[str, ...]) -> bool:
    return len(path) == len(pattern) and all(p == "*" or p == q for p, q in zip(pattern, path))


def _transform_json(doc, rules, path=()):
    if isinstance(doc, dict):
        out = {k: _transform_json(v, rules, path + (k,)) for k, v in doc.items()}
        for pattern, rule in rules:
            if _match_path(path, pattern) and rule[0] == "pair" and rule[1] in out and rule[2] in out:
                out[rule[1]], out[rule[2]] = out[rule[2]], out[rule[1]]
        return out
    if isinstance(doc, list):
        return [_transform_json(v, rules, path + (str(i),)) for i, v in enumerate(doc)]
    return doc


def _compare_json_values(
    a, b, path: str, out: list[str], *, diagnostic_paths: frozenset[str] = DIAGNOSTIC_PATHS
) -> None:
    if len(out) >= 15:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        keys_a, keys_b = set(a) - IGNORED_KEYS, set(b) - IGNORED_KEYS
        if keys_a != keys_b:
            out.append(f"{path}: keys differ ({sorted(keys_a ^ keys_b)[:5]})")
            return
        for key in sorted(keys_a):
            _compare_json_values(a[key], b[key], f"{path}/{key}", out, diagnostic_paths=diagnostic_paths)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: list length {len(a)} != {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _compare_json_values(x, y, f"{path}/{i}", out, diagnostic_paths=diagnostic_paths)
        return
    if path in diagnostic_paths or path.rsplit("/", 1)[-1] in DIAGNOSTIC_KEYS:
        return
    if isinstance(a, (bool, str)) or isinstance(b, (bool, str)) or a is None or b is None:
        if a != b:
            out.append(f"{path}: {a!r} != {b!r}")
    elif isinstance(a, int) and isinstance(b, int):
        if a != b:
            out.append(f"{path}: {a} != {b}")
    elif not _close(float(a), float(b)):
        out.append(f"{path}: {a!r} != {b!r}")


def _negate_site_miss(doc, g_conv: int = 0):
    if isinstance(doc, dict):
        if "conversion_grid" in doc and isinstance(doc["conversion_grid"], (list, tuple)):
            g_conv = len(doc["conversion_grid"])
        out = {}
        for k, v in doc.items():
            if k == "rates" and isinstance(v, list):
                out[k] = [-x if isinstance(x, (int, float)) else x for x in v]
            elif k == "direction_sites" and isinstance(v, list) and len(v) == 2:
                out[k] = [v[1], v[0]]
            elif k == "class_weights" and isinstance(v, list) and g_conv > 0:
                swapped = []
                for row in v:
                    if isinstance(row, list) and len(row) >= 1 + 2 * g_conv:
                        swapped.append(
                            [row[0]] + row[1 + g_conv : 1 + 2 * g_conv] + row[1 : 1 + g_conv] + row[1 + 2 * g_conv :]
                        )
                    elif isinstance(row, list):
                        swapped.append(list(row))
                    else:
                        swapped.append(row)
                out[k] = swapped
            else:
                out[k] = _negate_site_miss(v, g_conv)
        return out
    if isinstance(doc, list):
        return [_negate_site_miss(v, g_conv) for v in doc]
    return doc


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "__dataclass_fields__"):
        return {k: _jsonable(getattr(value, k)) for k in value.__dataclass_fields__}
    return value


def report_differences(orig_run: Path, swap_run: Path, painting_maps: dict[tuple[str, int], dict[int, int]]) -> list[str]:
    """Compare non-diagnostic CSV tables, JSONs, released pedigree edges, and `site_miss` modulo REF <-> ALT."""
    from haplotype_reconstruction.interface.api import open_results

    problems: list[str] = []
    for name, keys in NON_DIAGNOSTIC_TABLES:
        problems.extend(_compare_csv(name, orig_run / name, swap_run / name, painting_maps, keys=keys))

    for name in NON_DIAGNOSTIC_JSONS:
        pa, pb = orig_run / name, swap_run / name
        if not pa.exists() and not pb.exists():
            continue
        if not pa.exists() or not pb.exists():
            problems.append(f"{name}: present in only one run")
            continue
        a, b = json.loads(pa.read_text()), json.loads(pb.read_text())
        if name in JSON_SWAP_RULES:
            b = _transform_json(b, JSON_SWAP_RULES[name])
        _compare_json_values(a, b, name, problems)

    for rel in ("pedigree/relationships.csv", "pedigree/partial_relationships.csv"):
        edges = {}
        for label, run in (("orig", orig_run), ("swap", swap_run)):
            _, rows = _read_csv_rows(run / rel)
            edges[label] = {(r["sample"], p) for r in rows for p in (r["parent1"], r["parent2"]) if p}
        if edges["orig"] != edges["swap"]:
            problems.append(f"{rel} edges differ: only orig={sorted(edges['orig'] - edges['swap'])[:5]}, "
                            f"only swap={sorted(edges['swap'] - edges['orig'])[:5]}")

    ra, rb = open_results(orig_run), open_results(swap_run)
    ma, mb = ra.site_miss(), rb.site_miss()
    if (ma is None) != (mb is None):
        problems.append("Results.site_miss presence differs")
    elif ma is not None:
        miss_orig, miss_swap = _jsonable(ma), _negate_site_miss(_jsonable(mb))
        diag = DIAGNOSTIC_PATHS
        if (
            int(miss_orig.get("hard_sites", 0) or 0) == 0
            and int(miss_swap.get("hard_sites", 0) or 0) == 0
            and float((miss_orig.get("shares") or (0.0, 0.0))[1]) <= RTOL
            and float((miss_swap.get("shares") or (0.0, 0.0))[1]) <= RTOL
        ):
            diag = diag | {"site_miss/hard_rate"}
        _compare_json_values(miss_orig, miss_swap, "site_miss", problems, diagnostic_paths=diag)

    from haplotype_reconstruction.stages.refit import records as refit_records

    for contig in ra.contigs:
        rfa = ra._read(refit_records, "refit", contig, panels=False)
        rfb = rb._read(refit_records, "refit", contig, panels=False)
        if (rfa is None) != (rfb is None):
            problems.append(f"{contig}: founder_refit presence differs")
            continue
        if rfa is None or rfb is None:
            continue
        if len(rfa.components) != len(rfb.components):
            problems.append(f"{contig}: founder_refit component count differs")
            continue
        for comp_idx, (ca, cb) in enumerate(zip(rfa.components, rfb.components)):
            if (ca.yield_sites is None) != (cb.yield_sites is None):
                problems.append(f"{contig} c{comp_idx}: yield_sites presence differs")
                continue
            if ca.yield_sites is None:
                continue
            if not np.array_equal(ca.yield_sites, cb.yield_sites):
                problems.append(f"{contig} c{comp_idx}: yield_sites differ")
                continue
            rho_b = np.asarray(cb.yield_rho, dtype=np.float64)
            row_map = painting_maps.get((contig, comp_idx))
            if row_map is not None and len(row_map) == rho_b.shape[0]:
                inv_map = {orig_r: swap_r for swap_r, orig_r in row_map.items()}
                perm = [inv_map[orig_r] for orig_r in range(rho_b.shape[0])]
                rho_b = rho_b[perm]
            if ca.yield_rho.shape != rho_b.shape:
                problems.append(f"{contig} c{comp_idx}: yield_rho shape differs ({ca.yield_rho.shape} vs {rho_b.shape})")
                continue
            if not _array_close(ca.yield_rho, rho_b):
                problems.append(f"{contig} c{comp_idx}: yield_rho differs")
    return problems
