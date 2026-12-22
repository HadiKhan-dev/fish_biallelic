"""Observed layouts on the calibrated panel decision and its fitted arrays."""

from ....core.kernels import overload_table

EVIDENCE = "(i64[1]*2, f64[1]*2)"

OVERLOADS = overload_table(
    {
        "cluster._describe_core": "f64[3], f64[2], i64*2",
        "cluster.signatures": "i16[3], EVIDENCE",
        "directional._absence_core": (
            "f64[3], i16[3], i64[1], EVIDENCE, i32[2], f64, f64[3], f64[2], omit(None)|f64[2], omit(None)",
            "f64[3], i16[3], i64[1], EVIDENCE, i32[2], f64, f64[3], f64[2], f64[2], b[1]",
        ),
        "directional._observe_into": "f64[3], i16[3], i64[1], EVIDENCE, f64[2], i32[2], f64[1], i64*2, f64[1]",
        "directional.error_rates": "i16[3], i64[1], EVIDENCE",
        "directional.observations": "i16[3]",
        "directional.observe": "f64[3], i16[3], i64[1], EVIDENCE, f64[2], i32[2], f64[1], i64*2",
        "directional.predict_one": "f64[1], f64, f64[3]",
        "graph_release._assemble_core": (
            "f64[2], i32[2], f64[3], i64*2, f64[1]*2, f64[2], i16[3], i64[1], EVIDENCE, "
            "i32[1], i32[2], f64[2]*2, f64[3], EXTRAS, PATHS, f64[2]*3, b[1], i64[1]|f64[1], omit(None)|f64[2]"
        ),
        "graph_release._assessment_core": (
            "f64[2], i32[2], f64[3], i64*2, f64[1]*2, f64[2], i16[3], i64[1], EVIDENCE, "
            "f64[3], MODEL, PATHS, f64[2]*2, EXPOSURE, f64[2]"
        ),
        "graph_release._descriptors_cached": (
            "f64[2], i32[2], f64[3], i64*2, f64[1]*2, i16[3], i64[1], EVIDENCE, "
            "f64[2]*2, i32[2], PATHS, f64[2], b[1], i64[1]|f64[1], omit(None)|f64[2]"
        ),
        "graph_release._evaluate_core": (
            "f64[2], i32[2], f64[3], i64*2, f64[1]*2, f64[2], i16[3], i64[1], EVIDENCE, f64[2], OLD_MODEL, PATHS"
        ),
        "graph_release._linkscore_core": (
            "f64[2], i32[2], f64[3], i64*2, f64[1]*2, i16[3], i64[1], EVIDENCE, "
            "f64[2]*2, i32[2], f64, f64[3], PATHS, f64[2]*2, b[1], i64[1]|f64[1], omit(None)|f64[2]"
        ),
        "graph_release._single_scores": (
            "f64[2], f64, f64[3], i16[3], i64[1], EVIDENCE, "
            "f64[2], i64*2, i32[2], omit(None)|f64[2]"
        ),
        "graph_release.ancestry_paths": "f64[2], i32[2]",
        "graph_release.assessment": (
            "f64[2], i32[2], f64[3], i64*2, f64[1]*2, f64[2], i16[3], i64[1], EVIDENCE, "
            "f64[3], MODEL, omit(None)|none|DECIDE_SHARED"
        ),
        "graph_release.context": "f64[2], i32[2], f64[1], f64[2]*2, PATHS",
        "graph_release.decide": (
            "f64[2], i32[2], f64[3], i64*2, f64[1]*2, f64[2], i16[3], i64[1], EVIDENCE, "
            "f64[3], MODEL, omit(None)|none|DECIDE_SHARED"
        ),
        "graph_release.discount": "f64[1], f64",
        "graph_release._raw_zero_risks": "f64[2]*3",
        "graph_release.estimate": "f64[1]:A|f64[1], f64[2]",
        "graph_release.evaluate": (
            "f64[2], i32[2], f64[3], i64*2, f64[1]*2, f64[2], i16[3], i64[1], EVIDENCE, f64[2], OLD_MODEL"
        ),
        "graph_release.exposure_from_tables": "f64[2], i32[2], f64[3], i64, PATHS, f64[2]*2",
        "graph_release.loops": "i32[2]",
        "graph_release.paths": "f64[2], i32[2]",
        "graph_release.threat": "f64[2], i32[2], f64[3], f64[1], i64",
        "graph_release.withhold": "f64[2], i32[2], f64[2], i32[1], i32[2], f64[2], f64, EXPOSURE",
        "nonpair_scoring._nonpair_core": (
            "f64[2], i32[2], f64[3], i64*2, f64[1]*2, f64[2], i32[2], b[1], f64[1]:A|f64[1], f64[2], omit(None)|f64[2]"
        ),
        "nonpair_scoring.combine": "f64*2, i64|f64, i64*2, f64[1]",
        "nonpair_scoring.evidence": "f64[1], i64, f64, f64[3]",
        "nonpair_scoring.evidence0": "f64[2], f64[3], i64*2, i32[2], omit(None)|f64[2]",
        "nonpair_scoring.nonpair": "f64[2], i32[2], f64[3], i64*2, f64[1]*2, f64[2], i32[2], b[1], f64[1]:A|f64[1]",
        "nonpair_scoring.odds": "f64[2], b[2], f64[1], f64[4]",
        "nonpair_scoring.predictors": "f64[2]*4, i64, f64[2]",
        "nonpair_scoring.rank0": "f64[1]",
        "pair_scoring.components": "f64[2], i32[2], f64[1]*2",
        "pair_scoring.pair_evidence": "f64[2], i32[2], f64[3], i64*2, f64[1]*2, f64, f64[3]",
        "pair_scoring.pairview": "f64[2], i32[2], f64[3], i64*2, f64[1]*2",
        "pair_scoring.rank": "f64[1], i64, f64*4",
        "pair_scoring.ranks": "f64[2]:A|f64[2]",
        "pair_scoring.spread": "i16[3], i64[1], EVIDENCE, i64*2, i32[2]",
        "pair_scoring.strength": "f64[1]:A|f64[1], f64*2",
        "preprocessing.account_for_noise": "f64[2], i32[1], i32[2], f64[2], f64",
        "preprocessing.boundaries": "i16[3]*2, i64[1]",
        "preprocessing.occupancy": "i16[3], i64[1], EVIDENCE",
        "scan.direction_conflicts": "i16[3], i64[1], EVIDENCE, i64[1]*2",
        "scan.metrics": "f64[2], f64[3], i16[3], i64[1], EVIDENCE, i64*2",
        "scan.observed": "i32[2], f64[3], f64[1]*2, f64[2], f64[1]*2, i64*2, omit(None)|none|f64[1]",
        "scan.popcount": "u64",
        "scan.scan": "EVIDENCE, i16[3], i64[1], omit(128)|i64, omit(None)|i64[2]",
        "scan.whole_score": "f64[2], i32[2], f64[1], f64[2]*2, PATHS",
        "second_set._profile_par": "i16[3], i64[1], EVIDENCE, i64, i32",
        "second_set._propose_batch_par": (
            "i64[1], f64[3], i64, i16[3], i64[1], EVIDENCE, "
            "i32[2], f64[1], i32[1]*2, f64[1], f64*5, b[2], f64[1], f64[1]"
        ),
        "second_set._propose_core": "f64[3], i64, i16[3], i64[1], EVIDENCE, i32[1], i32[2], EXPOSURE, omit(None)|SOFT",
        "second_set._score_target": (
            "i64, i32, f64[3], i64*2, f64[1], i32[1]*2, f64[1], f64*5, b[2], f64[1], f64[1]*4, f64[1]"
        ),
        "second_set.profile": "i16[3], i64[1], EVIDENCE, i64, i32",
        "second_set.propose": (
            "f64[2], i32[2], f64[3], i64, i16[3], i64[1], EVIDENCE, "
            "i32[1], i32[2], omit(None)|none|EXPOSURE, omit(None)|SOFT"
        ),
        "second_set.release": (
            "f64[2], i32[2], f64[3], i64, i16[3], i64[1], EVIDENCE, i32[1], i32[2], "
            "f64[2]*3, f64, f64[4], EXPOSURE, SOFT"
        ),
    },
    EVIDENCE=EVIDENCE,
    PATHS="uni(f64[1], 5)",
    EXPOSURE="(f64*3, f64[1])",
    SOFT="(f64[2], f64[1])",
    EXTRAS="(f64, f64[3], f64, f64[3], f64, f64[3])",
    OLD_MODEL="(f64, f64[3], f64[1], f64[4])",
    MODEL="(OLD_MODEL, f64, f64[3], EXTRAS)",
    DECIDE_SHARED="(PATHS, f64[2]*2, EXPOSURE)",
)
