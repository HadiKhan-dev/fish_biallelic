"""Declare observed join argument types without compilation or filesystem effects.

Signatures are trusted Numba descriptors for supported join inputs.
Both conventions and one/eight-thread execution contribute to the inventory.

Owns: lazy Numba overload declarations for join and count kernels.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj02.
Invariant: Declarations describe observed supported calls and do not select scientific routes.
"""

from __future__ import annotations

from haplotype_reconstruction.core.kernels import overload_table

_PREFIX = "haplotype_reconstruction.science.assembly."

SIGNATURES = overload_table(
    {
        "join.certify._advance_cov": "f64[3], i64, i64, f64[1], b, i64, f64[1], f64[1], i64",
        "join.certify._eval_local_block": (
            "f64[1], i64*4, i64[2], f64[1], f64[1], i64[2], f64[2], i64, b, i64, i64,"
            " i64[2], f64[3], f64[3], f64[2]*3, i64"
        ),
        "join.certify._gather_flat": "f64[1], i64*4, i64[2], i64, f64[2]",
        "join.certify._gather_move": "f64[1], i64*5, b, i64[2], i64*3, f64[2]",
        "join.certify._gather_panel_block": "f64[1], i64*4, i64[2], i64, i64[1], i64[1], f64[2], f64[3]",
        "join.certify._meet": "f64[1], f64[1], i64",
        "join.certify._region_block": (
            "f64[2], i64, lit(-1), lit(True), f64[1], i64, f64[1], f64, f64[1]",
            "f64[2], i64, i64, b, f64[1], i64, f64[1], f64, f64[1]",
        ),
        "join.certify._region_retreat": "f64[2], i64, i64, b, f64[1], i64, f64[1]*3",
        "join.certify._retreat_cov_and_decoupled": (
            "f64[2], f64[3], i64, i64, f64[1], b, i64, f64[1]*3, b, f64[1], f64, i64, i64",
        ),
        "join.certify._structural_bounds_sample": (
            "i64, f64[1], i64[1]*3, i64[2], f64[1], i64, f64[2], i64[2], f64[2],"
            " i64[1], b[1], b[2], i64[3], i64[1], i64[1], i64[2], i64[1], i64[2], i64, f64[2]"
        ),
        "join.certify._two_region": (
            "f64[1], i64[1]*3, i64[2], f64[1], i64, f64[1], b, i64, i64, i64[2], lit(0), i64, f64[1], f64[2]"
        ),
        "join.certify.birth_bounds": "f64[1], i64[1]*3, i64[2], f64[1], f64[2], i64[2], i64[1], i64[1], i64*3",
        "join.certify.forward_covers": "f64[1], i64[1]*3, i64[2], f64[1], i64, i64",
        "join.certify.move_bounds": (
            "f64[1], i64[1]*3, i64[2], f64[1], i64, f64[2], i64[2], f64[2], b[3], b[3], i64[2], i64, i64, i64[1]"
        ),
        "join.certify.pool_sums": "f64[3], f64[2], i64[2]",
        "join.certify.region_source": "i64[2], b[3], b[3], i64*4",
        "join.certify.replace_bounds": (
            "f64[1], i64[1]*3, i64[2], f64[1], i64[2], f64[2], i64[1], i64, i64[2],"
            " i64[1], i64[1], i64[2], i64[1], i64[1], i64, b[1]"
        ),
        "join.certify.single_exclusions": "f64[1], i64[1]*3, i64[2], f64[1], i64, i64[2], i64",
        "join.certify.screen_births": "f64[1], i64[1]*3, i64[2], f64[1], i64[2], f64[1], f64[2], f64[1], f64",
        "join.certify.structural_bounds": (
            "f64[1], i64[1]*3, i64[2], f64[1], i64, f64[2], i64[2], f64[2], b[3], b[3],"
            " i64[1], b[1], i64[2], i64[3], i64[3], i64"
        ),
        "join.emissions._binned_log_emissions": (
            "f64[1], i64, f32[3]:?, i64, i8[2], i32[2], b[1], b[1], i64[1], i64",
            "f64[1], i64, f32[3]:ro|f32[3]:A:ro, i64, i8[2]:ro, i32[2], b[1], b[1], i64[1], i64",
        ),
        "join.objective._advance": "f64[1], i64, f64[2], i64, f64",
        "join.objective._forward_rows": "f64[1], i64[1]*3, i64[2], i64[1]*2, f64[1], i64, f64[2]*3",
        "join.objective._holder": "f64[1], i64*2, f64, b",
        "join.objective._trace": "f64[2]*2, i64[1]*2, f64[1], f64, b, i64[1]",
        "join.objective._gather_states": "f64[1], i64*3, i64[2], i64[1], i64[1], i64, f64[2]",
        "join.objective._start": "f64[1], i64, f64[2], i64",
        "join.objective.column_sums": "f64[2]|f64[2]:F",
        "join.objective.forward": (
            "f64[1], i64[1]*3, i64[2], i64[1], i64[1], f64[1], i64|u64, f64[1], b[1], b[2],"
            " lit(False)|lit(True), lit(False), f64[2]",
            "f64[1], i64[1]*3, i64[2], i64[1], i64[1], f64[1], i64|u64, f64[1], b[1], b[2],"
            " lit(True), lit(True), f64[2]",
        ),
        "join.objective.minimum_switches": "f64[1], i64[1]*3, i64[2], f64[1], i64",
        "join.objective.paint": "f64[1], i64[1]*3, i64[2], f64[1], i64, i64, f64, b",
        "join.objective.paint_both": "f64[1], i64[1]*3, i64[2], f64[1], i64, i64, f64",
        "join.objective.pair_lists": "b[1]",
        "join.objective.record_covers": "f64[1], f64, i64[1], i64[1], b[1], b[2], lit(False)|lit(True)|b",
        "join.objective.scores_and_uses": "f64[1], i64[1]*3, i64[2], f64[1], i64",
        "join.objective.score_removals": "f64[1], i64[1]*3, i64[2], f64[1], i64[1]*2",
        "join.objective.score_samples": "f64[1], i64[1]*3, i64[2], f64[1], i64[1]",
        "join.objective.widest_block": "i64[1]",
        "join.pair_segments.best_without": "f64[1], i64[1], i64[1], i64, i64",
        "join.pair_segments.interval_values": "f64[1], i64[1]*4, f64[1]",
        "join.proposals._exclusion_scores": "f64[3]",
        "join.proposals._improve_permutation": "f64[2], i64[1]",
        "join.proposals._possibly_novel": "f64[3], i64[2], f64[1]",
        "join.proposals._stream_static_gains": (
            "f64[1], i64[1], i64[1], i64[2], i64[2], i64[1], i64[1], f64[1], f64[2], i64"
        ),
        "join.proposals.block_restart_scores": "f64[1], i64[1]*4, i64[2], f64[1], i64",
        "join.proposals.conditional_fields": "f64[3], i32[2], i64[1]:A|i64[1], i64, i64",
        "join.proposals.fixed_paint_delta": "f64[3], i32[2]:A, i64[1]:A, i64[1]:A, i64",
        "join.proposals.prefix_scores": "f64[1], i64[1]*4, i64[2], i64[2], i64[1], i64[1], f64[1], i64",
        "join.splice._junction_scores": (
            "f64[1], f64[1], i64[1], i64[1], i64[2], i64[1], i64[1], b[1], f64[1], f64[1], f64[1]"
        ),
        "join.splice._score_splices_sample": (
            "f64[1], i64[1]*4, i64[2], f64[1], i64, i64, i64[1]*2, i64[2], i64[1]*2,"
            " b[1], f64[2], f64[1]*2, f64[2], f64[1]*2, f64, lit(False)|lit(True)|b, f64[2]"
        ),
        "join.splice.fill_splice_sample": (
            "i64, f64[1], i64[1]*4, i64[2], f64[1], i64, f64, i64[1]*2, i64[2], i64[1]*2,"
            " b[1], i64[3], i64, f64[2]"
        ),
        "join.splice.score_splice_selected": (
            "f64[1], i64[1]*4, i64[2], f64[1], f64[1], b, i64, i64, i64[1], i64[1], b[1]"
        ),
        "join.splice.score_splice_totals": (
            "f64[1], i64[1]*4, i64[2], f64[1], f64[1], b, i64, i64, b[1]"
        ),
        "join.splice.score_splices": "f64[1], i64[1]*4, i64[2], f64[1], i64",
        "pairs.emission_pair_index": "i64, i64",
        "pairs.splice_column": "i64*3",
        "pairs.state_pairs": "i64, b[1]|none|omit(None)",
        "pairs.transition": "f64[1], f64, f64[1]",
    }
)


def overloads_for(module: str, name: str) -> tuple:
    """Return exact argument tuples for a canonical science dispatcher."""
    full = f"{module}.{name}"
    if not full.startswith(_PREFIX):
        return ()
    return SIGNATURES.get(full[len(_PREFIX) :], ())


__all__ = ["SIGNATURES", "overloads_for"]
