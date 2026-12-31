"""End-to-end M1-M7 equivalence, axis isolation, rate adoption, frozen-BCF parity, and REC24 closure tests."""

from __future__ import annotations

from scipy.special import logit
import csv
import json
import math
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pysam
import pytest

from haploom import (
    chromosome,
    family_stage,
    local,
    local_stage,
    open_results,
    path_data,
    path_refit,
    path_search,
    path_store,
    path_sum,
    quality_stage,
    runs,
)
from haploom.observations import read_inference
from haploom.resources import NodeBudget

BASE = Path(__file__).resolve().parents[2]
BIN = BASE / "bin/haploom"
SIMULATOR = BASE / "docs/examples/simulator.toml"

# Compare fitted probabilities and scores above reduction drift and below meaningful differences.
RTOL_F64, ATOL_F64 = 1.e-9, 1.e-10


def _cli(cwd: Path, *args, code: int = 0, parse_json: bool = True):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "NODEQ_", "PYTHONPATH"))}
    env["PYTHONPATH"] = str(BASE)
    result = subprocess.run(
        [str(BIN), *map(str, args)], cwd=cwd, env=env, text=True, capture_output=True, timeout=240,
    )
    assert result.returncode == code, result.stderr
    if code:
        assert not result.stdout
        return result.stderr
    return json.loads(result.stdout) if parse_json else result.stdout


def _sim_toml(
    dst: Path,
    *,
    contigs: list[str] | None = None,
    sites: int = 36,
    length_bp: int = 1_000_000,
    cohorts: list[int] | None = None,
    depth: float = 5.0,
    seed: int = 420,
    extra_sim: str = "",
    extra: str = "",
) -> Path:
    text = (
        SIMULATOR.read_text(encoding="utf-8")
        .replace("count = 1000", f"count = {sites}")
        .replace("length_bp = 1000000", f"length_bp = {length_bp}")
        .replace("depth = 5.0", f"depth = {depth}")
        .replace("seed = 400", f"seed = {seed}")
    )
    if cohorts is not None:
        text = text.replace("[20, 30, 30]", json.dumps(cohorts))
    else:
        text = text.replace("[20, 30, 30]", "[4, 4, 4]")
    if contigs is not None:
        text = text.replace('contigs = ["x", "y"]', f"contigs = {json.dumps(contigs)}")
    if extra_sim:
        text = text.replace("[simulation]", f"[simulation]\n{extra_sim.strip()}", 1)
    if extra:
        text = text.rstrip() + "\n\n" + extra.strip() + "\n"
    dst.write_text(text, encoding="utf-8")
    return dst


def _assert_discovery_parity(root_a: Path, root_b: Path, contigs: list[str]) -> None:
    budget = NodeBudget.application(1, "2GiB")
    for contig in contigs:
        with local_stage.panels(root_a, contig, budget=budget) as pa:
            pass
        with local_stage.panels(root_b, contig, budget=budget) as pb:
            pass
        assert np.isclose(pa.mass, pb.mass, rtol=RTOL_F64, atol=ATOL_F64)
        assert len(pa.blocks) == len(pb.blocks)
        for ba, bb in zip(pa.blocks, pb.blocks, strict=True):
            np.testing.assert_array_equal(ba.indices, bb.indices)
            for stage_name in ("initial", "selected"):
                va, vb = getattr(ba, stage_name), getattr(bb, stage_name)
                assert (va is None) == (vb is None)
                if va is not None:
                    np.testing.assert_array_equal(va.calls, vb.calls)
                    np.testing.assert_allclose(va.alt_probability, vb.alt_probability, rtol=RTOL_F64, atol=ATOL_F64)
                    np.testing.assert_allclose(va.row_orientation, vb.row_orientation, rtol=RTOL_F64, atol=ATOL_F64)


def _assembly_path(root, contig):
    home = runs._location(root)
    return path_store.path(home, runs._state(home), contig)


def _assert_assembly_parity(root_a: Path, root_b: Path, contigs: list[str]) -> None:
    budget = NodeBudget.application(2, "2GiB")
    left, right = (open_results(root, budget=budget) for root in (root_a, root_b))
    tolerance = dict(rtol=RTOL_F64, atol=ATOL_F64, equal_nan=False)
    for contig in contigs:
        with left.quality(contig) as (qa, _), right.quality(contig) as (qb, _):
            np.testing.assert_array_equal(qa.positions_bp[qa.kept], qb.positions_bp[qb.kept])
        with left.assembly(contig) as a, right.assembly(contig) as b:
            assert len(a.components) == len(b.components)
            for ca, cb in zip(a.components, b.components, strict=True):
                for field in ("indices", "blocks", "starts", "paths", "calls", "withheld"):
                    np.testing.assert_array_equal(getattr(ca, field), getattr(cb, field))
                np.testing.assert_allclose(ca.frequency, cb.frequency, **tolerance)
                np.testing.assert_allclose(ca.alt_probability, cb.alt_probability, **tolerance)
                assert ca.verified == cb.verified
                assert ca.breaks == cb.breaks and ca.identity_flags == cb.identity_flags
                for ea, eb in zip(ca.history, cb.history, strict=True):
                    for field in ("operation", "accepted", "count", "iteration", "changed",
                                  "count_ambiguous", "unresolved"):
                        assert ea.get(field) == eb.get(field)
                    for field in ("margin", "score"):
                        if ea.get(field) is not None or eb.get(field) is not None:
                            np.testing.assert_allclose(ea[field], eb[field], **tolerance)
                    for ia, ib in zip(ea.get("intervals", ()), eb.get("intervals", ()), strict=True):
                        for key in ("kind", "first", "last", "cut", "rows", "before", "after"):
                            assert ia.get(key) == ib.get(key)
                        if ia.get("gap") is not None or ib.get("gap") is not None:
                            np.testing.assert_allclose(ia["gap"], ib["gap"], **tolerance)
                for aa, ab in zip(ca.alternatives, cb.alternatives, strict=True):
                    np.testing.assert_array_equal(aa.paths, ab.paths)
                    np.testing.assert_allclose(aa.frequency, ab.frequency, **tolerance)
                    np.testing.assert_allclose(aa.score, ab.score, **tolerance)
            for sa, sb in zip(a.segments, b.segments, strict=True):
                assert sa.component == sb.component
                np.testing.assert_array_equal(sa.indices, sb.indices)
                np.testing.assert_array_equal(sa.calls, sb.calls)


def _assert_eval_parity(ev_a: dict, ev_b: dict, dir_a: Path, dir_b: Path) -> None:
    assert ev_a["stages"] == ev_b["stages"]
    assert ev_a["contigs"] == ev_b["contigs"]
    for stage in ev_a["stages"]:
        ta, tb = ev_a["totals"][stage], ev_b["totals"][stage]
        assert ta.keys() == tb.keys()
        for key, va in ta.items():
            vb = tb[key]
            if va is None or vb is None:
                assert va is None and vb is None, f"{stage}.{key}: {va!r} vs {vb!r}"
            elif isinstance(va, (int, bool)) and isinstance(vb, (int, bool)):
                assert va == vb, f"{stage}.{key}: {va!r} vs {vb!r}"
            elif isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                assert np.isclose(va, vb, rtol=RTOL_F64, atol=ATOL_F64), f"{stage}.{key}: {va!r} vs {vb!r}"
            else:
                assert va == vb, f"{stage}.{key}: {va!r} vs {vb!r}"
    with (dir_a / "founders.csv").open(encoding="utf-8") as fa, (dir_b / "founders.csv").open(encoding="utf-8") as fb:
        rows_a, rows_b = list(csv.DictReader(fa)), list(csv.DictReader(fb))
    assert len(rows_a) == len(rows_b)
    for ra, rb in zip(rows_a, rows_b, strict=True):
        assert ra.keys() == rb.keys()
        for k in ra:
            if ra[k] == rb[k]:
                continue
            assert np.isclose(
                float(ra[k]), float(rb[k]), rtol=RTOL_F64, atol=ATOL_F64,
            ), f"founders.csv {k}: {ra[k]} vs {rb[k]}"


# ===========================================================================
# 1. Monolithic vs Scattered M1-7 Equivalence (ENG03)
# ===========================================================================


def test_monolithic_vs_scattered_m1_m7_equivalence(tmp_path: Path) -> None:
    """ENG03: monolithic `run --stop-after assembly` matches full step-by-step scatter identically."""
    contigs = ["x", "y"]
    cfg = _sim_toml(tmp_path / "sim_equiv.toml", contigs=contigs, sites=36, cohorts=[5, 5, 5], seed=420)

    mono = tmp_path / "mono"
    rec_mono = _cli(
        tmp_path, "run", cfg, "--output", mono, "--stop-after", "assembly",
        "--cores", "2", "--memory-limit", "2GiB",
    )
    assert rec_mono["stage"] == "assembly" and rec_mono["state"] == "complete"
    assert rec_mono["relatedness"]["pilot_source"] == "discovery"

    scat = tmp_path / "scat"
    rec_init = _cli(tmp_path, "init", cfg, "--output", scat, "--cores", "2", "--memory-limit", "2GiB")
    assert rec_init["contigs"] == contigs
    for c in contigs:
        _cli(tmp_path, "evidence", scat, "--contigs", c, "--cores", "1", "--memory-limit", "2GiB")
    _cli(tmp_path, "quality", scat, "--cores", "2", "--memory-limit", "2GiB")
    rec_rel = _cli(tmp_path, "relatedness", scat, "--cores", "2", "--memory-limit", "2GiB")
    assert rec_rel["pilot_source"] == "discovery"
    assert np.isclose(rec_rel["pilot_outlier"], rec_mono["relatedness"]["pilot_outlier"], rtol=RTOL_F64, atol=ATOL_F64)
    assert np.isclose(
        rec_rel["working_rate_cm_per_mb"], rec_mono["relatedness"]["working_rate_cm_per_mb"],
        rtol=RTOL_F64, atol=ATOL_F64,
    )
    assert rec_rel["sites"] == rec_mono["relatedness"]["sites"]
    assert rec_rel["families"] == rec_mono["relatedness"]["families"]

    for c in contigs:
        _cli(tmp_path, "discovery", scat, "--contigs", c, "--cores", "1", "--memory-limit", "2GiB")
    for c in contigs:
        _cli(tmp_path, "assembly", scat, "--contigs", c, "--cores", "1", "--memory-limit", "2GiB")

    _assert_discovery_parity(mono, scat, contigs)
    _assert_assembly_parity(mono, scat, contigs)

    ev_mono_all = tmp_path / "ev_mono_all"
    ev_scat_all = tmp_path / "ev_scat_all"
    res_m_all = _cli(
        tmp_path, "evaluate", mono, "--output", ev_mono_all,
        "--stages", "all", "--cores", "2", "--memory-limit", "2GiB",
    )
    res_s_all = _cli(
        tmp_path, "evaluate", scat, "--output", ev_scat_all,
        "--stages", "all", "--cores", "2", "--memory-limit", "2GiB",
    )
    _assert_eval_parity(res_m_all, res_s_all, ev_mono_all, ev_scat_all)

    ev_mono_rel = tmp_path / "ev_mono_rel"
    ev_scat_rel = tmp_path / "ev_scat_rel"
    res_m_rel = _cli(
        tmp_path, "evaluate", mono, "--output", ev_mono_rel,
        "--stages", "assembly", "assembly_released", "--cores", "2", "--memory-limit", "2GiB",
    )
    res_s_rel = _cli(
        tmp_path, "evaluate", scat, "--output", ev_scat_rel,
        "--stages", "assembly", "assembly_released", "--cores", "2", "--memory-limit", "2GiB",
    )
    _assert_eval_parity(res_m_rel, res_s_rel, ev_mono_rel, ev_scat_rel)


# ===========================================================================
# 2. Excluded-Contig Axis Isolation (CLI04, REC13)
# ===========================================================================


def _write_vcf_with_cleared_contig(src_bcf: Path, dst_vcf: Path, *, clear_contig: str | None) -> None:
    """Copy records from `src_bcf` into a plain VCF, optionally zeroing AD only on `clear_contig`."""
    with pysam.VariantFile(str(src_bcf)) as reader:
        samples = list(reader.header.samples)
        with dst_vcf.open("w", encoding="utf-8") as out:
            out.write("##fileformat=VCFv4.2\n")
            for name, contig in reader.header.contigs.items():
                length = f",length={contig.length}" if contig.length is not None else ""
                out.write(f"##contig=<ID={name}{length}>\n")
            out.write('##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allele depths">\n')
            out.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(samples) + "\n")
            for rec in reader:
                alt = ",".join(rec.alts) if rec.alts else "."
                if clear_contig is not None and rec.chrom == clear_contig:
                    cells = ["0,0"] * len(samples)
                else:
                    cells = []
                    for s in samples:
                        ad = rec.samples[s]["AD"]
                        cells.append(f"{ad[0]},{ad[1]}")
                out.write(f"{rec.chrom}\t{rec.pos}\t.\t{rec.ref}\t{alt}\t.\tPASS\t.\tAD\t" + "\t".join(cells) + "\n")


def test_excluded_contig_axis_isolation_through_assembly(tmp_path: Path) -> None:
    """CLI04/REC13: excluded-contig changes update relatedness while leaving included pilot/discovery/assembly fixed."""
    contigs = ["c1", "c2", "c_excl"]
    sim_cfg = _sim_toml(tmp_path / "sim3.toml", contigs=contigs, sites=36, cohorts=[5, 5, 5], depth=6.0, seed=421)
    sim_init = tmp_path / "sim_init"
    _cli(tmp_path, "init", sim_cfg, "--output", sim_init, "--cores", "2", "--memory-limit", "2GiB")
    src_bcf = sim_init / "checkpoints" / "input" / "observations.bcf"

    vcf_a = tmp_path / "obs_a.vcf"
    vcf_b = tmp_path / "obs_b.vcf"
    _write_vcf_with_cleared_contig(src_bcf, vcf_a, clear_contig=None)
    _write_vcf_with_cleared_contig(src_bcf, vcf_b, clear_contig="c_excl")

    def _vcf_toml(path: Path, vcf: Path) -> Path:
        path.write_text(
            f'[input]\nkind = "vcf"\nvcf = "{vcf}"\ncontigs = {json.dumps(contigs)}\n\n'
            f'[genetic_map]\nrate_cm_per_mb = 2.5\nrate_estimate = "veto"\n\n'
            f'[execution]\ncores = 2\nmemory_limit = "2GiB"\n',
            encoding="utf-8",
        )
        return path

    cfg_a = _vcf_toml(tmp_path / "a.toml", vcf_a)
    cfg_b = _vcf_toml(tmp_path / "b.toml", vcf_b)
    run_a, run_b = tmp_path / "run_a", tmp_path / "run_b"

    rec_a = _cli(
        tmp_path, "run", cfg_a, "--output", run_a, "--exclude", "c_excl",
        "--stop-after", "assembly", "--cores", "2", "--memory-limit", "2GiB",
    )
    rec_b = _cli(
        tmp_path, "run", cfg_b, "--output", run_b, "--exclude", "c_excl",
        "--stop-after", "assembly", "--cores", "2", "--memory-limit", "2GiB",
    )

    assert rec_a["included"] == rec_b["included"] == ["c1", "c2"]
    assert rec_a["relatedness"]["contigs"] == rec_b["relatedness"]["contigs"] == contigs
    assert rec_a["relatedness"]["pilot_source"] == rec_b["relatedness"]["pilot_source"] == "discovery"

    # Relatedness sees all configured chromosomes and reflects the excluded-contig mutation.
    budget = NodeBudget.application(1, "2GiB")
    with family_stage.families(run_a, budget=budget) as fa:
        pass
    with family_stage.families(run_b, budget=budget) as fb:
        pass
    assert len(fa.sites[2].indices) > 0 and len(fb.sites[2].indices) == 0
    np.testing.assert_array_equal(fa.sites[0].indices, fb.sites[0].indices)
    np.testing.assert_array_equal(fa.sites[1].indices, fb.sites[1].indices)
    assert set(fa.pilot["blocks"].keys()) <= {"c1", "c2"}
    assert fa.pilot["blocks"] == fb.pilot["blocks"]
    assert rec_a["relatedness"]["sites"] > rec_b["relatedness"]["sites"]

    # Automatic blind pilot on the included axis is completely isolated from the excluded contig.
    assert np.isclose(
        rec_a["relatedness"]["pilot_outlier"], rec_b["relatedness"]["pilot_outlier"],
        rtol=RTOL_F64, atol=ATOL_F64,
    )
    assert set(rec_a["assembly"].keys()) == set(rec_b["assembly"].keys()) == {"c1", "c2"}
    _assert_discovery_parity(run_a, run_b, ["c1", "c2"])
    _assert_assembly_parity(run_a, run_b, ["c1", "c2"])


# ===========================================================================
# 3. genetic_map.rate_estimate = "adopt" End-to-End (REC04, REC17)
# ===========================================================================


def test_rate_estimate_adopt_with_plateau_copy_and_resume_through_assembly(tmp_path: Path, monkeypatch) -> None:
    """REC04/REC17: adopted rate + d==0 plateau propagates across discovery, assembly, copy, and offline resume."""
    # Generate a 10 Mb mixed panel: "mapped" has a d==0 plateau in working map; "free" is map-free at 15 cM/Mb
    # while the configured fallback is 1.0 cM/Mb so `rate_estimate = "adopt"` reliably adopts a raised rate.
    gen_map = tmp_path / "generating.tsv"
    gen_map.write_text(
        "chromosome position_bp map_cm\n"
        "mapped 1 0.0\n"
        "mapped 4000000 0.0\n"
        "mapped 5000000 2.0\n"
        "mapped 8000000 2.0\n"
        "mapped 10000000 4.0\n"
        "free 1 0.0\n"
        "free 10000000 150.0\n",
        encoding="utf-8",
    )
    work_map = tmp_path / "working.tsv"
    work_map.write_text(
        "chromosome position_bp map_cm\n"
        "mapped 1 0.0\n"
        "mapped 4000000 0.0\n"
        "mapped 5000000 2.0\n"
        "mapped 8000000 2.0\n"
        "mapped 10000000 4.0\n",
        encoding="utf-8",
    )
    cfg = _sim_toml(
        tmp_path / "adopt.toml",
        contigs=["mapped", "free"],
        sites=120,
        length_bp=10_000_000,
        cohorts=[6, 12, 12],
        depth=8.0,
        seed=422,
        extra_sim=f'generating_map = "{gen_map}"',
        extra=(
            f'[genetic_map]\nfile = "{work_map}"\nrate_cm_per_mb = 1.0\nrate_estimate = "adopt"\n\n'
            f"[assembly]\nfeedback_rounds = 1\n"
        ),
    )

    # Observe the actual inputs of the managed numerical fit. Inspecting
    # a fresh projection alone would miss a dropped or reordered map.
    study = tmp_path / "adopt_study"
    from scipy.integrate import quad

    from haploom import working_rate

    received = {}
    assemble = chromosome.assemble
    expected_rate = []
    adjust = working_rate._adjustment

    def integrate(grid, evidence, baseline):
        # Check the actual handoff against independent adaptive integration
        # of the fitted curve, including the prior mass at the supplied rate.
        points = np.log2(grid[grid > 0.]/baseline)
        def density(z):
            return np.exp(np.interp(baseline*2.**z, grid, evidence) - max(evidence) - .5*z*z)
        total = np.sqrt(2.*np.pi)*density(0.) + quad(density, -16., 16., points=points, limit=120)[0]
        first = quad(lambda z: z*density(z), -16., 16., points=points, limit=120)[0]
        expected_rate.append(baseline*2.**(first/total))
        return adjust(grid, evidence, baseline)

    def record(gl, background, observed, bp, gaps, panels, **kwargs):
        received[tuple(bp)] = gaps.copy()
        return assemble(gl, background, observed, bp, gaps, panels, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(chromosome, "assemble", record)
        patch.setattr(working_rate, "_adjustment", integrate)
        rec = runs.run(cfg, output=study, stop_after="assembly", cores=2, memory_limit="2GiB")
    assert rec["stage"] == "assembly" and rec["state"] == "complete"
    assert set(rec["assembly"].keys()) == {"mapped", "free"}

    budget = NodeBudget.application(1, "2GiB")
    home = study / "checkpoints"
    settings = read_inference(home / "input")
    with family_stage.families(study, budget=budget) as fit:
        rate = fit.rate
    assert rate.decision == "adopted", (
        f"expected rate adoption, got decision={rate.decision!r} reason={rate.gate_reason!r}"
    )
    assert rate.map_free_contigs == ("free",)
    adopted_cm_per_mb = float(rate.working_rate_cm_per_mb)
    # A raised rate must reach the consumer. Its size now depends on the
    # complete profile, so compare with the integral instead of a fixed cut.
    expected_value, = expected_rate
    assert expected_value > rate.supplied_rate_cm_per_mb
    np.testing.assert_allclose(adopted_cm_per_mb, expected_value, rtol=RTOL_F64, atol=ATOL_F64)

    working = rate.working_map(runs._map(settings))
    assert len(received) == 2
    for contig in ("mapped", "free"):
        with quality_stage.assessment(study, contig, budget=budget) as (qc, _):
            bp = qc.positions_bp[qc.kept]
        gaps = received[tuple(bp)]
        expected = working.project(contig, bp).intervals_morgans
        np.testing.assert_allclose(gaps, expected, rtol=RTOL_F64, atol=ATOL_F64)
        if contig == "mapped":
            in_plateau = (bp[:-1] >= 1) & (bp[1:] <= 4_000_000)
            assert int(np.count_nonzero(in_plateau)) >= 5
            np.testing.assert_allclose(gaps[in_plateau], 0.0, rtol=RTOL_F64, atol=ATOL_F64)
        else:
            np.testing.assert_allclose(
                gaps, np.diff(bp) * (adopted_cm_per_mb * 1.0e-8), rtol=RTOL_F64, atol=ATOL_F64,
            )

    # Copy through assembly for only "free", relocate original offline, resume "mapped", verify exact parity!
    cloned = tmp_path / "adopt_copy"
    copied = _cli(
        tmp_path, "copy", study, "--through", "assembly", "--contigs", "free",
        "--output", cloned, "--cores", "1", "--memory-limit", "2GiB",
    )
    assert copied["through"] == "assembly" and copied["assembly"] == ["free"] and copied["relatedness"] is True

    offline = tmp_path / "adopt_offline"
    study.rename(offline)
    free_ckpt = _assembly_path(cloned, "free")
    free_stamp = runs._stamp(free_ckpt)

    resumed = _cli(tmp_path, "assembly", cloned, "--cores", "1", "--memory-limit", "2GiB")
    assert resumed["free"]["reused"] is True and runs._stamp(free_ckpt) == free_stamp
    assert resumed["mapped"]["reused"] is False
    with family_stage.families(cloned, budget=budget) as fit_copy:
        assert fit_copy.rate.decision == "adopted"
        assert np.isclose(fit_copy.rate.working_rate_cm_per_mb, adopted_cm_per_mb, rtol=RTOL_F64, atol=ATOL_F64)
    _assert_assembly_parity(cloned, offline, ["mapped", "free"])


# ===========================================================================
# 4. Native vs Relocated Frozen-BCF Eval Parity & Partial Copy (SIM49, SIM50)
# ===========================================================================


def test_native_vs_relocated_frozen_bcf_eval_parity_partial_copy_and_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SIM49/SIM50: active-QC native vs relocated frozen-BCF eval parity, partial copy & --reuse-records."""
    cross_map = tmp_path / "cross_map.tsv"
    cross_map.write_text(
        "chromosome position_bp map_cm\n"
        "c1 1 0.0\n"
        "c1 500000 1.25\n"
        "c1 1000000 2.5\n"
        "c2 1 0.0\n"
        "c2 1000000 3.0\n",
        encoding="utf-8",
    )
    cfg = _sim_toml(
        tmp_path / "qc_sim.toml",
        contigs=["c1", "c2"],
        sites=1050,
        cohorts=[5, 5, 5],
        depth=6.0,
        seed=423,
        extra=(
            f'[genetic_map]\nfile = "{cross_map}"\nrate_cm_per_mb = 2.5\n\n'
            '[quality]\nsite_filter = "on"\nsample_filter = "on"\nread_calibration = true\n\n'
            "[assembly]\nfeedback_rounds = 0\n"
        ),
    )

    native = tmp_path / "native"
    rec_nat = _cli(
        tmp_path, "run", cfg, "--output", native, "--stop-after", "assembly",
        "--cores", "2", "--memory-limit", "2GiB",
    )
    assert rec_nat["stage"] == "assembly" and rec_nat["state"] == "complete"

    # Confirm QC filters and read calibration were genuinely active on both contigs.
    budget = NodeBudget.application(1, "2GiB")
    for contig in ("c1", "c2"):
        with quality_stage.assessment(native, contig, budget=budget) as (fit_q, _):
            assert fit_q.sites.enabled
            assert fit_q.libraries is not None
            assert fit_q.fit.diagnostics["status"] == "fitted"

    eval_nat_dir = tmp_path / "eval_native"
    eval_nat = _cli(
        tmp_path, "evaluate", native, "--output", eval_nat_dir,
        "--stages", "assembly", "assembly_released", "--cores", "2", "--memory-limit", "2GiB",
    )

    # Relocate ONLY public frozen-BCF package files (truth strictly stripped).
    frozen_pkg = tmp_path / "frozen_pkg"
    frozen_pkg.mkdir()
    src_in = native / "checkpoints" / "input"
    for item in src_in.iterdir():
        if item.is_file() and item.name != "manifest.json":
            (frozen_pkg / item.name).write_bytes(item.read_bytes())
    assert not (frozen_pkg / "truth").exists()
    assert (frozen_pkg / "observations.bcf").is_file() and (frozen_pkg / "observations.bcf.csi").is_file()

    blind = tmp_path / "blind"
    rec_blind = _cli(
        tmp_path, "run", frozen_pkg, "--output", blind, "--stop-after", "assembly",
        "--cores", "2", "--memory-limit", "2GiB",
    )
    assert rec_blind["stage"] == "assembly" and rec_blind["state"] == "complete"
    assert not (blind / "checkpoints" / "input" / "truth").exists()

    # Blind evaluation MUST require explicit --truth and MUST match native evaluation exactly.
    err_no_truth = _cli(
        tmp_path, "evaluate", blind, "--output", tmp_path / "eval_no_truth",
        "--stages", "assembly", "assembly_released", "--cores", "1", "--memory-limit", "2GiB", code=2,
    )
    assert "--truth" in err_no_truth
    assert not (tmp_path / "eval_no_truth").exists()

    eval_blind_dir = tmp_path / "eval_blind"
    eval_blind = _cli(
        tmp_path, "evaluate", blind, "--output", eval_blind_dir, "--truth", src_in,
        "--stages", "assembly", "assembly_released", "--cores", "2", "--memory-limit", "2GiB",
    )
    _assert_assembly_parity(native, blind, ["c1", "c2"])
    _assert_eval_parity(eval_nat, eval_blind, eval_nat_dir, eval_blind_dir)

    # Partial copy (`--through assembly --contigs c2`), move native offline, resume & check `--reuse-records`.
    partial_copy = tmp_path / "partial_copy"
    copied = _cli(
        tmp_path, "copy", native, "--through", "assembly", "--contigs", "c2",
        "--output", partial_copy, "--cores", "1", "--memory-limit", "2GiB",
    )
    assert copied["through"] == "assembly"
    assert copied["assembly"] == ["c2"] and copied["discovery"] == ["c2"] and copied["relatedness"] is True

    native_offline = tmp_path / "native_offline"
    native.rename(native_offline)
    c2_ckpt = _assembly_path(partial_copy, "c2")
    c2_stamp = runs._stamp(c2_ckpt)

    resumed = _cli(tmp_path, "assembly", partial_copy, "--cores", "1", "--memory-limit", "2GiB")
    assert resumed["c2"]["reused"] is True and runs._stamp(c2_ckpt) == c2_stamp
    assert resumed["c1"]["reused"] is False
    _assert_assembly_parity(partial_copy, native_offline, ["c1", "c2"])

    # CLI --reuse-records assembly persists reuse selection and reuses committed checkpoints.
    reused_cli = _cli(
        tmp_path, "assembly", partial_copy, "--reuse-records", "assembly",
        "--cores", "1", "--memory-limit", "2GiB",
    )
    assert all(row["reused"] for row in reused_cli.values())
    assert "assembly" in runs.status(partial_copy)["reuse"]

    # Simulated assembly code-hash change: rejected without override, accepted with reuse_records=["assembly"].
    orig_code = runs._current_code
    runs.run(partial_copy, stop_after="init", reuse_records=["none"], budget=budget)
    assert runs.status(partial_copy)["reuse"] == []
    monkeypatch.setattr(
        runs, "_current_code", lambda frozen: orig_code(frozen) | {"assembly": "simulated_new_asm_hash"},
    )
    with pytest.raises(ValueError, match="assembly code changed"):
        runs.report(partial_copy, tmp_path / "rep_rejected", stage="assembly", budget=budget)
    ckpts_before = [
        runs._stamp(_assembly_path(partial_copy, c))
        for c in ("c1", "c2")
    ]
    with pytest.warns(UserWarning, match="equivalence"):
        rep_ok = runs.report(
            partial_copy, tmp_path / "rep_reused", stage="assembly", reuse_records=["assembly"], budget=budget,
        )
    assert rep_ok["assembly_summary"]["n_contigs"] == 2
    assert [
        runs._stamp(_assembly_path(partial_copy, c))
        for c in ("c1", "c2")
    ] == ckpts_before
    with pytest.warns(UserWarning, match="equivalence"):
        res_override = runs.run(
            partial_copy, stop_after="assembly", reuse_records=["assembly"], budget=budget,
        )
    assert all(row["reused"] for row in res_override["assembly"].values())


# REC24. Supply the same fixed carrier problems to the real local, joint
# scoring, selection and release code. These controls isolate those steps
# from the separate problem of proposing the intended chromosome paths.


def _dosage_gl(pairs, haps, *, depth=10, eps=.01):
    """Diploid GLs for deterministic read counts conditional on the planted pairs."""
    first, second = np.asarray(pairs).T
    dosage = haps[first] + haps[second]
    alt = np.where(dosage == 0, 0, np.where(dosage == 2, depth, depth-depth//2))
    ref = depth-alt
    correct, error = math.log1p(-eps), math.log(eps)
    ll = np.stack((ref*correct + alt*error, (ref+alt)*math.log(.5), ref*error + alt*correct), axis=-1)
    return ll - np.max(ll, axis=-1, keepdims=True)


def _scored_panel(grid, paths, frequency):
    # Fit no nuisance parameter on the disputed observations. The score
    # still comes from the production chromosome likelihood, even for ties.
    scores = path_sum.score(*grid.args(paths, frequency))
    return path_search.Panel(paths, frequency, math.fsum(scores), scores, True, 1)


def _problem(catalogs, gl, rows, *, span=.002, observed=None, reach=0, mass=.01, frequency=None, depth=10):
    """Three consecutive blocks with measured flanks and a disputed middle."""
    n, length, _ = gl.shape
    width = length//3
    bp = np.concatenate([base + np.arange(width)*20 for base in (1_000, 200_000, 400_000)])
    morgans = np.linspace(0., span, length)
    if observed is None:
        observed = np.ones((n, length), bool)
    background = np.broadcast_to([.25, .5, .25], gl.shape)
    data = path_data.prepare_data(gl, background, observed, bp, depth=depth*observed, outlier=0.,
                                  gaps=np.diff(morgans))
    if reach:
        # Vary the physical omission radius with the same likelihoods.
        data = replace(data, reach_bp=np.full(n, reach, np.int64))

    blocks = []
    for i, calls in enumerate(catalogs):
        start = i*width
        p = np.where(calls == 1, .999, np.where(calls == 0, .001, .5))
        selected = chromosome._Selected(calls, logit(p), logit(np.ones_like(p)),
                                        np.broadcast_to(np.arange(len(calls))[:, None], p.shape),
                                        np.zeros(width))
        blocks.append(local.LocalResult(start, start+width, np.arange(start, start+width), None, selected))
    grid = path_search.prepare(data, blocks, morgans, mass, map)
    paths = np.asarray(rows, dtype=np.int64).T
    if frequency is None:
        frequency = np.full(paths.shape[1], 1./paths.shape[1])
    panel = _scored_panel(grid, paths, frequency)
    return SimpleNamespace(data=data, blocks=blocks, grid=grid, panel=panel, morgans=morgans,
                           target=slice(width, 2*width))


def _conditional(case):
    return path_refit.feedback(case.data, case.blocks, case.grid, case.panel)


def _release(case, monkeypatch, rivals=()):
    """Fix just the proposal set. Recompute evidence, content, identity and public release."""
    def proposals(grid, blocks, data, morgans, room=None):
        return case.panel, [path_search._record(case.panel, "initial", True)], list(rivals)

    with monkeypatch.context() as patch:
        patch.setattr(path_search, "reconstruct", proposals)
        component = chromosome._assemble(case.data, case.blocks, np.arange(3), case.morgans,
                                         case.grid.mass, map, 0)
    result = chromosome.release((component,))
    np.testing.assert_array_equal(np.concatenate([s.indices for s in result.segments]), component.indices)
    np.testing.assert_array_equal(np.concatenate([s.calls for s in result.segments], axis=1), component.calls)
    return component


@pytest.mark.parametrize("mode, call", [
    ("hole", -1), ("plus-alt", 1), ("plus-ref", 0), ("untagged", 1), ("adjacent", -1)])
def test_conditional_release_prices_the_other_carriers_and_their_read_roles(monkeypatch, mode, call):
    w = 12
    site = 2*w-1
    h = np.repeat(np.arange(2, dtype=np.int8)[:, None], 3*w, axis=1)
    seen = np.ones((8, 3*w), bool)
    seen[6:, :w] = seen[6:, 2*w:] = False
    depth = np.full_like(seen, 2, int)
    if mode in ("plus-alt", "plus-ref"):
        depth[4 if mode == "plus-alt" else 6, site] += 1
    if mode == "untagged":
        seen[6:, w:site] = False
    if mode == "adjacent":
        # Only the other end of the same fragment identifies this slot.
        # It must not witness a call but belongs in the signed likelihood.
        depth[:] = 1
        h[:, site-1] = 0
        seen[6:, w:site] = False
        seen[6:, site-2] = True
    gl = _dosage_gl([(0, 0)]*4 + [(1, 1)]*4, h, depth=depth)
    gl[6:, site] = gl[6:, site, ::-1]
    h[1, site] = 0 if mode in ("plus-alt", "plus-ref") else -1
    case = _problem(np.split(h, 3, axis=1), gl, [[0]*3, [1]*3], observed=seen, depth=depth, mass=.0001)
    if mode == "adjacent":
        weights = np.zeros((8, 2))
        weights[6:, 1] = 1.
        sharing = SimpleNamespace(upper_bp=np.array([20, 40]), weights=weights,
                                  reach_bp=(40*weights[:, 1]).astype(np.int64))
        skew = .98*np.sign(gl[..., 0]-gl[..., 2])
        case.data = path_data.prepare_data(gl, case.data.background, seen, case.data.bp, depth=depth*seen,
                                           sharing=sharing, outlier=0., heterozygote_skew=skew,
                                           gaps=np.diff(case.morgans))
    component = _release(case, monkeypatch)
    assert component.calls[1, site] == call
    p = component.alt_probability[1, site]
    if mode == "hole":
        assert .49 < p < .51
    elif mode == "adjacent":
        assert .8 < p < .89
    elif mode == "plus-ref":
        assert .005 < p < .03
    elif mode == "plus-alt":
        assert .98 < p < .999
    else:
        assert p > .99


def test_rec24_removing_sole_independent_flanking_witness_withholds_call(monkeypatch) -> None:
    """Remove only the flank that identifies the two disputed slots."""
    w = 6
    b0 = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]], np.int8)
    target = np.array([[0]*w, [1]*w, [0]*w], np.int8)
    b2 = np.zeros_like(b0)
    pairs = [(0, 0)]*3 + [(0, 1)]*2 + [(0, 2)]*2
    gl = _dosage_gl(pairs, np.hstack((b0, target, b2)))
    rows = [[0, 0, 0], [1, 0, 1], [2, 0, 2]]
    catalogs = [b0, np.zeros((1, w), np.int8), b2]
    complete = _problem(catalogs, gl, rows)
    fitted = _conditional(complete)
    np.testing.assert_array_equal(fitted.calls[:, complete.target], target)
    assert fitted.split[:, complete.target].all()
    # Before the middle is repaired, an exterior reversal appears to
    # improve the score. After repair it loses more than 27 nats. Verify
    # that restoring the outer tags keeps both identifiable intervals.
    repaired = _release(complete, monkeypatch)
    np.testing.assert_array_equal(repaired.calls[:, :w], b0)
    np.testing.assert_array_equal(repaired.calls[:, complete.target], target)

    seen = np.ones(gl.shape[:2], bool)
    seen[3:, :w] = False
    partial = _problem(catalogs, gl, rows, observed=seen)
    missing = _conditional(partial)
    expected = target.copy()
    expected[1:] = -1
    np.testing.assert_array_equal(missing.calls[:, partial.target], expected)
    np.testing.assert_array_equal(missing.disputed[:, partial.target], expected < 0)
    p = missing.alt_probability[:, partial.target]
    np.testing.assert_allclose(p[1], p[2], rtol=RTOL_F64, atol=ATOL_F64)
    assert np.all((p[1:] > .01) & (p[1:] < .99))
    published = _release(partial, monkeypatch)
    np.testing.assert_array_equal(published.calls[:, partial.target], expected)
    assert np.all(published.withheld[1:, partial.target] != 0)


def test_rec24_permuting_duplicate_rows_preserves_calls_and_support(monkeypatch) -> None:
    """Two paths sharing the same local donors must stay exchangeable across a gap."""
    w = 6
    flank = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 1, 1],
                      [1, 1, 0, 0, 1, 1], [0, 1, 1, 1, 0, 1]], np.int8)
    target = np.array([[0]*w, [1, 0, 1, 0, 1, 0], [1, 0, 1, 0, 1, 0], [1]*w], np.int8)
    pairs = [(0, 0), (0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (3, 3), (0, 3)]
    gl = _dosage_gl(pairs, np.hstack((flank, target, flank)))
    # One shared uncalled row occupies the missing interval. Its allele
    # law is fair and the absent calls cannot witness an update.
    middle = np.vstack((target[0], target[3], np.full(w, -1, np.int8)))
    catalogs = [flank[[0, 1, 3]], middle, flank[[0, 1, 3]]]
    rows = np.array([[0, 0, 0], [1, 2, 1], [1, 2, 1], [2, 1, 2]])
    freq = np.array([.30, .22, .22, .26])
    base = _problem(catalogs, gl, rows, span=.003, frequency=freq)
    first = _conditional(base)
    released = _release(base, monkeypatch)
    pairs_before = base.grid.messages(base.panel, spans=base.grid.spans).cavity
    np.testing.assert_array_equal(first.calls[1:3, base.target], target[1:3])
    assert not first.split[1:3, base.target].any()
    assert np.all(first.support[1:3, base.target] > 0.)

    for perm in (np.array([0, 2, 1, 3]), np.array([3, 2, 0, 1])):
        inv = np.argsort(perm)
        copy = _problem(catalogs, gl, rows[perm], span=.003, frequency=freq[perm])
        after = _conditional(copy)
        for field in ("calls", "witness", "split", "disputed"):
            np.testing.assert_array_equal(getattr(after, field)[inv], getattr(first, field))
        for field in ("alt_probability", "support"):
            np.testing.assert_allclose(getattr(after, field)[inv], getattr(first, field),
                                       rtol=RTOL_F64, atol=ATOL_F64)
        all_slots = np.r_[inv, len(perm)]
        paired = copy.grid.messages(copy.panel, spans=copy.grid.spans).cavity
        np.testing.assert_allclose(paired[:, :, all_slots][:, :, :, all_slots], pairs_before,
                                   rtol=RTOL_F64, atol=ATOL_F64)
        product = _release(copy, monkeypatch)
        np.testing.assert_array_equal(product.calls[inv], released.calls)
        np.testing.assert_array_equal(product.withheld[inv], released.withheld)
        np.testing.assert_allclose(product.alt_probability[inv], released.alt_probability,
                                   rtol=RTOL_F64, atol=ATOL_F64)
        assert sorted((int(perm[i]), t) for i, t in product.identity_flags) == sorted(released.identity_flags)
        # Stable duplicate partners are represented by shared path labels.
        # Changing partners would require a separate identity warning.
        for row in (1, 2):
            shared = np.all(product.paths == product.paths[inv[row]], axis=1)
            np.testing.assert_array_equal(np.sort(perm[shared]), [1, 2])


def test_rec24_conflicting_cavity_and_alternative_ties_withhold(monkeypatch) -> None:
    """The diploid pair alone cannot resolve the two opposite orientations."""
    w = 6
    flank = np.array([[0]*w, [1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]], np.int8)
    target = np.array([[0]*w, [1]*w, [0]*w], np.int8)
    gl = _dosage_gl([(0, 0)]*2 + [(1, 2)]*4, np.hstack((flank, target, flank)))
    rows = [[0, 0, 0], [1, 0, 1], [2, 0, 2]]
    case = _problem([flank, np.zeros((1, w), np.int8), flank], gl, rows)
    fit = _conditional(case)
    expected = np.array([[0]*w, [-1]*w, [-1]*w], np.int8)
    np.testing.assert_array_equal(fit.calls[:, case.target], expected)
    np.testing.assert_array_equal(fit.disputed[:, case.target], expected < 0)
    np.testing.assert_allclose(fit.alt_probability[1:, case.target], .5, rtol=RTOL_F64, atol=ATOL_F64)
    retained = _release(case, monkeypatch)
    np.testing.assert_array_equal(retained.calls[:, case.target], expected)
    np.testing.assert_array_equal(retained.withheld[:, case.target] != 0, expected < 0)


def test_rec24_equal_flanks_do_not_force_equal_interior_bits():
    """Two indistinguishable exterior paths carry opposite interior alleles."""
    w = 6
    flank = np.array([[0]*w, [1]*w], np.int8)
    inside = np.array([[0]*w, [1]*w, [0]*w], np.int8)
    truth = np.hstack((flank[[0, 1, 1]], inside, flank[[0, 1, 1]]))
    gl = _dosage_gl([(0, 0)]*2 + [(1, 2)]*4, truth)
    shared = _problem([flank, inside[:1], flank], gl, [[0, 0, 0], [1, 0, 1], [1, 0, 1]])
    distinct = _problem([flank, inside, flank], gl, [[0, 0, 0], [1, 1, 1], [1, 2, 1]])
    first, second = _conditional(shared), _conditional(distinct)
    middle = shared.target
    expected = np.array([[0]*w, [-1]*w, [-1]*w], np.int8)
    for fit in (first, second):
        np.testing.assert_array_equal(fit.calls[:, middle], expected)
        np.testing.assert_array_equal(fit.disputed[:, middle], expected < 0)
        assert not fit.split[:, middle].any()
    for field in ("alt_probability", "support"):
        np.testing.assert_allclose(getattr(first, field)[:, middle], getattr(second, field)[:, middle],
                                   rtol=RTOL_F64, atol=ATOL_F64)


def test_rec24_exterior_history_omits_every_target_bin_and_shared_reach():
    # Alter either disputed bin separately. The informed aliases come
    # only from the remaining flank labels, even with overlapping guards.
    paths = np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1]])
    spans = np.array([[0, 2], [2, 4], [4, 6]])
    guards = np.array([[[0, 4], [1, 5], [3, 6]], [[0, 4], [0, 5], [2, 6]]])
    for limits in (None, guards):
        labels = path_refit._outside_labels(paths, spans, limits)
        for i, (a, b) in enumerate(spans):
            exposed = np.ones(len(paths), bool)
            if limits is None:
                exposed[a:b] = False
            else:
                exposed[limits[:, i, 0].max():limits[:, i, 1].min()] = False
            ext = paths[exposed]
            equal = (ext[:, :, None] == ext[:, None, :]).all(axis=0)
            np.testing.assert_array_equal(labels[i, :, None] == labels[i, None, :], equal)


def test_rec24_tied_content_withholds_only_disagreeing_alleles(monkeypatch) -> None:
    """A rival can dispute part of a row without changing its remaining calls."""
    w = 6
    # The rival replaces just the first three alleles in the middle
    # block. Omit their observations to obtain a real likelihood tie.
    catalog = np.array([[0]*w, [1]*w, [1, 1, 1, 0, 0, 0]], np.int8)
    gl = _dosage_gl([(0, 0)]*4 + [(1, 1)]*4, np.tile(catalog[:2], (1, 3)))
    seen = np.ones(gl.shape[:2], bool)
    seen[:, w:w+3] = False
    tied = _problem([catalog]*3, gl, [[0, 0, 0], [1, 1, 1]], observed=seen)
    rival = _scored_panel(tied.grid, np.array([[0, 1], [2, 1], [0, 1]]), tied.panel.frequency)
    np.testing.assert_allclose(rival.score, tied.panel.score, rtol=RTOL_F64, atol=ATOL_F64)
    outcome = _release(tied, monkeypatch, [rival])
    identity = next(row for row in outcome.history if row["operation"] == "identity")
    conflict, = (row for row in identity["intervals"] if row["kind"] == "content")
    assert (conflict["first"], conflict["last"], conflict["rows"]) == (w, 2*w-1, (0,))
    expected = np.array([[-1, -1, -1, 0, 0, 0], [1]*w], np.int8)
    np.testing.assert_array_equal(outcome.calls[:, tied.target], expected)
    np.testing.assert_array_equal(outcome.withheld[:, tied.target] != 0, expected < 0)
    assert np.all(outcome.withheld[0, w:w+3] & 2)


def test_rec24_cavity_witnessed_vs_direct_read_and_zero_self_witnessing(monkeypatch) -> None:
    """Exclude the target and reachable reads. Distinguish extra rows learned from direct data."""
    w = 6
    uninformative = np.zeros((2, w), np.int8)
    target = np.array([[0]*w, [1]*w], np.int8)
    rows = [[0, 0, 0], [1, 1, 1]]
    pairs = [(0, 0)]*4 + [(1, 1)]*4
    gl = _dosage_gl(pairs, np.hstack((uninformative, target, uninformative)), depth=20)
    first = _problem([uninformative, target, uninformative], gl, rows, depth=20)
    middle = first.target
    blank = _conditional(first)
    assert np.all(blank.calls[:, middle] == -1)
    np.testing.assert_allclose(blank.alt_probability[:, middle], .5, rtol=RTOL_F64, atol=ATOL_F64)
    perturbed = np.array([[1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1]], np.int8)
    second = _problem([uninformative, perturbed, uninformative], gl, rows, depth=20)
    changed = _conditional(second)
    np.testing.assert_array_equal(changed.calls[:, middle], blank.calls[:, middle])
    np.testing.assert_allclose(changed.alt_probability[:, middle], blank.alt_probability[:, middle],
                               rtol=RTOL_F64, atol=ATOL_F64)

    gl = _dosage_gl(pairs, np.tile(target, (1, 3)))
    nearby = _problem([target, uninformative, target], gl, rows, reach=250_000)
    distant = _problem([target, uninformative, target], gl, rows, reach=50_000)
    close = _conditional(nearby)
    assert np.all(close.calls[:, middle] == -1)
    assert not close.witness[:, middle].any()
    assert not close.disputed[:, middle].any()
    far = _conditional(distant)
    np.testing.assert_array_equal(far.calls[:, middle], target)
    assert far.witness[:, middle].all()

    # Four carriers copy a third sequence absent from both local flanks.
    # Outside predictions can update the first two names. They cannot
    # provide independent witnesses for a name recovered from target AD.
    flank3 = np.vstack((target, [1, 0, 1, 0, 1, 0])).astype(np.int8)
    target3 = np.vstack((target, [0, 1, 0, 1, 0, 1])).astype(np.int8)
    gl = _dosage_gl(pairs + [(2, 2)]*4, np.hstack((flank3, target3, flank3)), depth=12)
    absent = _problem([target, uninformative, target], gl, rows, mass=.1, depth=12)
    cavity = absent.grid.messages(absent.panel, spans=absent.grid.spans).cavity[:, 1]
    assert cavity[:, -1].sum(axis=1).mean() > .05
    nominated = _conditional(absent)
    np.testing.assert_array_equal(nominated.calls[:, middle], target3[:2])
    assert nominated.witness[:, middle].all()
    # Let production search, selection and release find the remaining
    # row. No supplied alternative contains that row or its allele calls.
    release = local._release
    observed_direct = []

    def trace_source(block, *args, **kwargs):
        selected = release(block, *args, **kwargs)
        # Identify the target by its unchanged input slice. These GLs
        # are copied directly from the prepared matrix, without arithmetic.
        if np.array_equal(block.log_gl, gl[:, middle]):
            np.testing.assert_allclose(block.gaps, np.diff(absent.morgans[middle]),
                                       rtol=RTOL_F64, atol=ATOL_F64)
            assert kwargs.get("context") is None
            starts = kwargs["starts"]
            assert starts and all(not np.any(np.all(start == target3[2], axis=1)) for start in starts)
            assert selected is not None
            direct, = np.flatnonzero(np.all(selected.calls == target3[2], axis=1))
            assert not selected.witness[direct].any()
            assert np.all((selected.supporters[direct] >= 2) | (selected.carrier_mass[direct] >= 2.-ATOL_F64))
            observed_direct.append(direct)
        return selected

    with monkeypatch.context() as patch:
        patch.setattr(local, "_release", trace_source)
        assembled = chromosome._assemble(absent.data, absent.blocks, np.arange(3), absent.morgans,
                                         absent.grid.mass, map, 1)
    assert len(observed_direct) == 1
    published = chromosome.release((assembled,))
    released = np.concatenate([s.calls for s in published.segments], axis=1)
    for row in target3:
        assert np.any(np.all(released[:, middle] == row, axis=1))
