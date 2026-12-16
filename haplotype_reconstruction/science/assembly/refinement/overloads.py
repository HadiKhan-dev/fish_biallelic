"""Declare exact argument types at the refinement's lazy kernel boundaries.

Each entry maps a refinement or orders kernel to its exact Numba argument-type
tuples (preserving layout, read-only bits, tuples, lists, literals and named tuples).
No compilation or file I/O occurs at import. An empty overload tuple denotes a
compiler-inlined helper, whose callers declare the supported concrete boundary.
"""

from __future__ import annotations

import importlib
import sys

from numba import types

from haplotype_reconstruction.core.kernels import overload_table, sigs

from .parameters import HYBRID_FRONTIER, INTERVAL_SEED_STARTS, SEED_STARTS

__all__ = ["overloads_for"]

_PREFIX = "haplotype_reconstruction.science.assembly."

_ALIASES = {
    "TUP0": "(f64[3], f64[2], f64[2], f64[1], f64[2], f64[2])",
    "TUP1": "(u64[1], u64[1], i64[1], u64[2], f64[2], i64[1], i64[2])",
    "TUP2": "(f64[3]*3, i64[3], i64[3], f64[3], f64[3])",
    "TUP3": "(f32[3], b[1], b[1], f64[1], f64[3], f64[3], i64[1], f32[2], i64[1], b)",
    "TUP4": "(f32[3]:ro, b[1], b[1], f64[1], f64[3], f64[3], i64[1], f32[2], i64[1], b)",
    "TUP5": "(f32[3]:ro, b[1]:ro, b[1]:ro, f64[1]:ro, f64[3], f64[3], i64[1], f32[2], i64[1], b)",
    "TUP6": "(f64[3], f64[3], i64[1], i16[2], TUP3, i64[1], b, b, f64[2], f64[4], f64[4], i64[1], b)",
    "TUP7": "(f64[3], f64[3], i64[1], i16[2], TUP4, i64[1], b, b, f64[2], f64[4], f64[4], i64[1], b)",
    "TUP8": "(f64[3], f64[3], i64[1], i16[2], TUP5, i64[1]:ro, b, b, f64[2], f64[4], f64[4], i64[1], b)",
    "WIN": "TUP3|TUP4|TUP5",
    "CHK": "TUP6|TUP7|TUP8",
    "LF3": "list(f64[3])|list(f64[3]:ro)",
    "ZI": "lit(0)|i64",
    "BF": "b|lit(False)",
    "BT": "b|lit(True)",
    "FRONTIER": f"lit({HYBRID_FRONTIER})|i64",
    "SEEDS": f"lit({SEED_STARTS})|i64",
    "ISEEDS": f"lit({INTERVAL_SEED_STARTS})|i64",
}

_WIN_COST_HEADS = ("f32[3], b[1], f64[1]", "f32[3]:ro, b[1]:ro, f64[1]:ro", "f32[3]:ro, b[1], f64[1]")
_WIN_LOG_HEADS = ("f32[3], b[1], b[1]", "f32[3]:ro, b[1]:ro, b[1]:ro", "f32[3]:ro, b[1], b[1]")
_WIN_CHK_PAIRS = (("TUP3", "TUP6"), ("TUP4", "TUP7"), ("TUP5", "TUP8"))

_SIGNATURES = overload_table(
    {
        "orders._exchange_cmp": "i64[2], i64*5, b",
        "orders._exchange_winner": "f64[1], i64[1], i64[1], i64[2], i64, f64, f64, b",
        "orders._move_cmp": "i64[2], i64[1], i64*10, b",
        "orders._virtual_cmp": "i64[2], i64*5",
        "refinement.acceptance._active_items": "i64, i64[2], i64[1]*7, b[1], i64[1]*6",
        "refinement.acceptance._gain_slot": "u64[1], u64[1], i64[1], u64, u64",
        "refinement.acceptance._item_key": "i64[2], i64*3, i64[1], i64, u64",
        "refinement.acceptance._move_before": "i64, i64, f64[1], i64[2], i64[1]*6, lit(False)|lit(True), b",
        "refinement.acceptance._rank_moves": "i64[1], ZI, f64[1], i64[2], i64[1]*6, f64, i64[1], f64[1], b",
        "refinement.acceptance._sample_digests": "f64[2]*3, f64[1], u64[1]",
        "refinement.acceptance._set_rows": "i16[2], list(i16[2]), i64[1], i64, i64, i64[1], i64, i64",
        "refinement.beam.beam_template": (
            "list(f64[3]), list(f64[2]), i64, list(i64[2]), list(i64[2]),"
            " i64[1], i64[1], i64, i64[2], f64[3], f64[3], i64*3, i64[2], f64"
        ),
        "refinement.beam.box_unit": "f64[3], f64[2], i64, i64[2], i64[2], i64[1], i64[1], i64, f64[2]",
        "refinement.beam.compose_bin_resets": "b[2], f64[1]",
        "refinement.beam.dominates": "f64[2], f64, f64[2], f64, f64",
        "refinement.beam.extend": "f64[2], f64[3], f64[2], i64, i64[2], i64[1]*3, i64",
        "refinement.beam.normalized": "f64[2]",
        "refinement.beam._slice_unit_logs_ragged": "f64[2], i64[1], i64, i64, i64",
        "refinement.beam.potts_bin_messages": "i64[2], f64[3], i64[1], f64[2]",
        "refinement.beam.potts_bin_messages_ragged": "i64[2], f64[2], i64[1], i64[1], f64[2]",
        "refinement.beam.rank_children": (
            "f64[3], f64[3], f64[2], i64, i64[2], i64[2], i64[1], i64[1], i64,"
            " f64[2], i64[1], i64[1], f64[3], f64[3], f64[2]"
        ),
        "refinement.beam.rank_table": "list(f64[3]), i64[1], i64",
        "refinement.beam.rank_table_ragged": "list(f64[3]), i64[1], i64[1]",
        "refinement.beam.unit_tables": "f64[3], i64[2], i64[1], i64[1], i64, f64[2]",
        "refinement.checkpoints.read": "CHK, i64",
        "refinement.checkpoints.update": (
            "i16[2], TUP3|TUP4, i64[1], i64[1], b[1], f64[3], f64[3], f64[2], b*3, i64, i64",
            "i16[2], TUP5, i64[1]:ro, i64[1], b[1], f64[3], f64[3], f64[2], b*3, i64, i64",
        ),
        "refinement.component_workspace.binned_emissions": (
            "f32[3]:ro, i64[1], list(i16[2]), list(b[1]), b[1], list(i64[1]), list(f64[3])"
        ),
        "refinement.count._family_forward": "i16[2], TUP4, i64, i64, i64[1]*3, i16[3], f64[2]",
        "refinement.count.option_scores": "list(i16[2]), i64[1], TUP4, i64",
        "refinement.gains._exchange_sample": "f64[2], f64[2], i64|u64, i64[1], i64[1], i64[2], lit(1)|i64, f64[2]",
        "refinement.gains._exchange_samples": "f64[2], f64[2], i64[1], i64[1], i64[2], lit(1)|i64, f64[2]",
        "refinement.gains.candidate_gains": (
            "i16[2], list(i16[2]), WIN, i64[1], f64[3], f64[3], i64[1]*5, f64[3], f64[2]"
        ),
        "refinement.gains.candidate_gains_indexed": (
            "i16[2], list(i16[2]), WIN, i64[1], f64[3], i64[1], f64[3], i64[1]*7, f64[2]"
        ),
        "refinement.gains.candidate_gains_lex": (
            "i16[2], list(i16[2]), WIN, i64[1], f64[3]*4, i64[1]*5, f64[3], f64[3], f64[2]"
        ),
        "refinement.gains.candidate_gains_lex_indexed": (
            "i16[2], list(i16[2]), WIN, i64[1], f64[3]*2, i64[1], f64[3]*2, i64[1]*7, f64[2]"
        ),
        "refinement.gains.exchange_gains": "f64[2], f64[2], b",
        "refinement.gains.exchange_pairs": "i64",
        "refinement.gains.pair_index": "lit(1)|i64",
        "refinement.gains.transposition": "i64*3",
        "refinement.guard.canonical_sites": (
            "i64[2], i64, i64, i16[2], list(i16[2]), WIN, i64[1]*3, lit(-1), lit(0), lit(0), i64[1], i64",
            "i64[2], i64, i64, i16[2], list(i16[2]), WIN, i64[1]*3, i64*3, i64[1], i64",
        ),
        "refinement.guard.event_order": "i64[2], i64",
        "refinement.guard.path_switch_events": (
            "i16[2], list(i16[2]), WIN, i64[1], f64[2]*4, i64, i64, i64[1], lit(-1), lit(0), lit(0), i64[1], b",
            "i16[2], list(i16[2]), WIN, i64[1], f64[2]*4, i64, i64, i64[1], i64*3, i64[1], b",
        ),
        "refinement.guard.shared_savings": (
            "i64[1], i64[1], i64[2], f64[1], f64[1], i64, i64[1], i64[1], i16[2], WIN, i64"
        ),
        "refinement.guard.transition_intervals": "i16[2], WIN, i64[1]*4, lit(0)|i64, i64",
        "refinement.guard.transition_list": "i64[1], i64[1], i64, i64, i64[2]",
        "refinement.messages.advance": "i16[2], WIN, i64[1], f64[2], i64, i64",
        "refinement.messages.advance_lex": "i16[2], WIN, i64[1], f64[2], f64[2], i64, i64",
        "refinement.messages.backward_chain": (
            "i16[2], WIN, i64[1], f64[2], i64[1], i64, i64",
            "i16[2], TUP5, i64[1]:ro, f64[2], i64[1], i64, i64",
        ),
        "refinement.messages.backward_chain_lex": (
            "i16[2], WIN, i64[1], f64[2], f64[2], i64[1], i64, i64",
            "i16[2], TUP5, i64[1]:ro, f64[2], f64[2], i64[1], i64, i64",
        ),
        "refinement.messages.backward_chain_local": (
            "i16[2], i64, WIN, i64[1], f64[2], i64[1], i64*2",
            "i16[2], i64, TUP5, i64[1]:ro, f64[2], i64[1], i64*2",
        ),
        "refinement.messages.clamp_reverse": "f64[3], f64[2]",
        "refinement.messages.clamp_reverse_lex": "f64[3], f64[3], f64[2]",
        "refinement.messages.forward_boundaries": (
            "i16[2], WIN, i64[1], f64[2], i64, i64",
            "i16[2], TUP5, i64[1]:ro, f64[2], i64, i64",
        ),
        "refinement.messages.forward_boundaries_lex": (
            "i16[2], WIN, i64[1], f64[2], f64[2], i64, i64",
            "i16[2], TUP5, i64[1]:ro, f64[2], f64[2], i64, i64",
        ),
        "refinement.messages.forward_boundaries_local": (
            "i16[2], i64, WIN, i64[1], f64[2], i64*2",
            "i16[2], i64, TUP5, i64[1]:ro, f64[2], i64*2",
        ),
        "refinement.messages.messages": (
            "i16[2], WIN, i64[1], i64, i64, f64[3], f64[3], f64[2], f64[2]",
            "i16[2], TUP5, i64[1]:ro, i64, i64, f64[3], f64[3], f64[2], f64[2]",
        ),
        "refinement.messages.messages_lex": (
            "i16[2], WIN, i64[1], i64, i64, f64[3]*4, f64[2], f64[2]",
            "i16[2], TUP5, i64[1]:ro, i64, i64, f64[3]*4, f64[2], f64[2]",
        ),
        "refinement.messages.segments": "i64[1], i64, i64",
        "refinement.messages.update_messages": (
            "i16[2], WIN, i64[1], b[1], f64[3], f64[3], f64[2], f64[2], b, i64, i64",
            "i16[2], TUP5, i64[1]:ro, b[1], f64[3], f64[3], f64[2], f64[2], b, i64, i64",
        ),
        "refinement.messages.update_messages_lex": (
            "i16[2], WIN, i64[1], b[1], f64[3]*4, f64[2], f64[2], b, i64, i64",
            "i16[2], TUP5, i64[1]:ro, b[1], f64[3]*4, f64[2], f64[2], b, i64, i64",
        ),
        "refinement.objective.pair_code7": ("i16, i16", "i64, i64"),
        "refinement.objective.pair_dosages": "i16[2]:?, i64[1], i64[1], i64, i64",
        "refinement.objective.score_direct": "i16[2], WIN, i64, i64",
        "refinement.objective.score_dosages": "i8[2], WIN, i64, i64",
        "refinement.objective.score_switches_direct": "i16[2], WIN, i64, i64",
        "refinement.objective.selected_alleles": (
            "list(i16[2]), i64[1], i64[2]:?",
            "list(i16[2]:ro), i64[1]:ro, i64[2]:?",
        ),
        "refinement.objective.transition": "f64[1], f64, f64[1]",
        "refinement.objective.unordered_pairs": "i64",
        "refinement.proposals._assemble_one_bin": (
            "f64[1], f64[2], i64[1], i64[1], f64[1], f64[2], f64, f64[2], f64[1]"
        ),
        "refinement.proposals._canonical_restricted": (
            "LF3, i64[2], i64[1], i64[1], i64, i64[1]*3, f64, f64[2], f64[1], f64[2],"
            " f64[3], i64[1], f64, FRONTIER, i64, i64[1], i64[1], list(f64[3])*3, i64[1]"
        ),
        "refinement.proposals._charge_window": (
            "i64[1], lit(0)|lit(1)|lit(12)|lit(13)|lit(14), LF3, i64[2], i64[1]"
        ),
        "refinement.proposals._child": (
            "f64[1], f64[1], f64[2], f64[1], f64[2], f64[3], f64[2], f64[1], f64[2],"
            " f64[3]:?, i64[1], i64[1], f64, f64[1], f64[2], f64[2], f64[1], f64[2]*3, f64[1]*5",
            "f64[1], f64[1], f64[2], f64[1], f64[2], f64[3], f64[2], f64[1], f64[2],"
            " f64[3]:?, i64[1], i64[1], f64, f64[1], f64[2], f64[2], f64[1]:ro, f64[2]:ro*3, f64[1]:ro*5",
        ),
        "refinement.proposals._closed_end": "f64[2], f64",
        "refinement.proposals._closed_start": "f64[2], f64",
        "refinement.proposals._cross_lower_bound": (
            "f64[1], f64[2], f64, f64[2], i64[1], i64[2], f64[2], f64, f64, b, f64[2], f64[3], i64, f64"
        ),
        "refinement.proposals._debit_core": "i64[1], i64*7",
        "refinement.proposals._dominance": "f64[2], f64, f64[2], f64, f64",
        "refinement.proposals._dominance_value": "f64[2], f64, f64[2], f64, f64",
        "refinement.proposals._extend": (
            "f64[2], f64[1], f64[3]:?, i64[1], i64, i64, i64[1], i64[1], f64, f64[2], f64[1]"
        ),
        "refinement.proposals._focal_layout": "i64, i64[1], i64[1]",
        "refinement.proposals._focal_values": "f64[2], i64[1]",
        "refinement.proposals._join": "f64[2], f64[1], f64[2]",
        "refinement.proposals._multi_bin_background": "f64[2], f64[1], f64[3], i64[1], f64, f64[2]",
        "refinement.proposals._parent": (
            "f64[2], i64[1], i64[1], f64[3], f64[2], f64, f64[1], f64[2], f64[1]*3, i64[1], f64[2], f64[2]"
        ),
        "refinement.proposals._parent_floor": (
            "f64[1], f64[1], f64[2], f64[1], f64[2], f64[3], f64[2], f64[1], f64[2],"
            " f64, f64[1], f64[2], f64[2], f64[1]*5"
        ),
        "refinement.proposals._restrict_unit": "i64[1], i64[1], i64, i64[1]",
        "refinement.proposals._restricted_programme": (
            "LF3, i64[2], i64, i64[1]*3, f64, f64[2], i64[1], i64[1], f64[2], f64[1],"
            " i64, f64[3], f64, FRONTIER, i64, i64[1], i64[1], list(f64[3])*3, i64[1]"
        ),
        "refinement.proposals._row_maxima": "f64[3]:?, i64[2], i64[2]",
        "refinement.proposals._row_pairs": "i64, i64[1], i64, i64[1]*5",
        "refinement.proposals._rows3": "f64[3], lit(1)|i64, i64, i64",
        "refinement.proposals._safety": "f64*3",
        "refinement.proposals._same_parent_bounds": (
            "f64[1], f64[2], f64[2], f64, f64[1], f64[2], f64[2], f64, i64,"
            " f64[1]*3, i64[1], f64[2], i64[1], f64[3], f64[3], i64[2], f64, f64"
        ),
        "refinement.proposals._stable_order": "f64[1], i64[1]*3",
        "refinement.proposals._state_tables": "f64[3]:?, i64[1]*3",
        "refinement.proposals._unit_rows": "i64[1], i64, i64, i64[1], i64, i64[1]*3",
        "refinement.proposals._unit_tables": "f64[3]*3, i64[3], i64[3], f64[3], f64[3], i64, i64[1]",
        "refinement.proposals.gather_macro": "LF3, i64[2], list(i64[2])",
        "refinement.proposals.path_value": "LF3, i64[2], i64, i64[1]*3, f64, f64[2], f64[1], f64[2]",
        "refinement.proposals.slice_list": "LF3, i64, i64",
        "refinement.proposals.solve_focal": (
            "LF3, i64[2], i64[1], i64[1], i64, i64[1]*3, f64, f64[2], f64[1], f64[2], f64, list(TUP2), i64, i64[1]"
        ),
        "refinement.proposals.solve_template": "LF3, i64[2], i64[1], i64[1], f64, f64[2], f64[2], i64, b, i64[1]",
        "refinement.proposals.solve_template_stage1": "LF3, i64[2], i64[1], i64[1], f64, f64[2], f64[2], i64, i64[1]",
        "refinement.proposals.solve_template_stage2": (
            "LF3, i64[2], i64[1], i64[1], f64, f64[2], f64[2], i64, b, i64[1], i64[1], f64[1], i64[2], i64[1]"
        ),
        "refinement.proposals.window_box": (
            "LF3, i64[2], i64[1], i64[1], i64, i64[1], i64[1], f64, f64[2], i64[1], i64[1], list(f64[3])*3"
        ),
        "refinement.proposals.window_dp": (
            "LF3, i64[2], i64[1], i64[1], i64, i64[1]*3, f64, f64[2], f64[1], ZI,"
            " f64[2], f64[3], f64*3, FRONTIER, i64, i64[1], i64[1], list(f64[3])*3, i64[1]"
        ),
        "refinement.seeded_search.advance": "f64[4], f64[3], i64[1]:A, f64[2], i64, i64, i64[1], i64[1], f64",
        "refinement.seeded_search.ascend": "f64[4], i64[1]*6, TUP0, f64, f64, BF",
        "refinement.seeded_search.before": "i64[1]*3, BF",
        "refinement.seeded_search.best_intervals": "i64[2], f64[3], b[3], ISEEDS, i64[1], BF, f64",
        "refinement.seeded_search.best_starts": "i64[2], f64[1], SEEDS, i64[1], BF, f64",
        "refinement.seeded_search.context": "f64[3]|f64[3]:A, f64[2], f64[2], i64[1], i64[1], f64",
        "refinement.seeded_search.interval_scores": "f64[4], i64[1], i64[1], i64[2], i64[1], TUP0, f64",
        "refinement.seeded_search.latent": "f64[4], f64[3], i64[1], i64[2], i64[1], i64[1], f64, f64[2], f64[2]",
        "refinement.seeded_search.samples_value": "f64[4], i64[1], i64[1], ZI, i64, TUP0, f64",
        "refinement.seeded_search.unique": "i64[2], i64, i64[1], BF",
        "refinement.seeded_search.unit_scores": "f64[4], i64[1]*5, TUP0, f64, f64",
        "refinement.seeded_search.value": "f64[4], i64[1], i64[1], TUP0, f64",
        "refinement.seeded_search.wishes": "f64[4], f64[3], i64[1]*7, f64, f64[2], f64[2], f64[3]",
        "refinement.window._build_hazard_tree": "f64[1]:?",
        "refinement.window._fill_costs": tuple(
            f"{h}, f32[2], i64, ZI, i64, ZI, i64, i64, b" for h in _WIN_COST_HEADS
        ),
        "refinement.window._fill_logs": tuple(
            f"{h}, f64[3], f64[3], i64[1], i64, ZI, i64, ZI, i64" for h in _WIN_LOG_HEADS
        ),
        "refinement.window._fill_partial": tuple(
            f"{h}, f64[3], i64[1], i64, ZI, i64*3" for h in _WIN_LOG_HEADS
        ),
        "refinement.window._index_cost_samples": (
            "f32[3], b[1], i64[1], i64[2]*2",
            "f32[3]:ro, b[1]:ro, i64[1], i64[2]*2",
            "f32[3]:ro, b[1], i64[1], i64[2]*2",
        ),
        "refinement.window._shift": "f64[3], f32[2], i64*4, b",
        "refinement.window.boundary_costs": (
            "f32[3]:?, b[1], f64[1], i64[1], i64",
            "f32[3]:ro, b[1]:ro, f64[1]:ro, i64[1]:ro, i64",
        ),
        "refinement.window.cost_value": (
            "f32[3]:?, b[1], f64[1], i64|u64, i64, i64, b",
            "f32[3]:ro, b[1]:ro, f64[1]:ro, i64|u64, i64, i64, b",
        ),
        "refinement.window.cover": (
            "WIN, i64, i64, lit(0), i64, lit(False)|lit(True)",
            "WIN, i64*4, lit(False)|lit(True)|b",
            "TUP4, lit(0), i64*3, lit(False)",
        ),
        "refinement.window.informative_samples": "f32[3]:?, b[1]:?",
        "refinement.window.map_normalisers": "f32[3]:?, b[1]:?, f64[1]:?, f64",
        "refinement.window.refill": "WIN, i64, i64, ZI, i64",
    },
    **_ALIASES,
)

_ACCEPTANCE_SIGNATURES: dict[str, tuple[tuple, ...]] | None = None


def _acceptance_signatures() -> dict[str, tuple[tuple, ...]]:
    global _ACCEPTANCE_SIGNATURES
    if _ACCEPTANCE_SIGNATURES is not None:
        return _ACCEPTANCE_SIGNATURES
    mod_name = _PREFIX + "refinement.acceptance"
    mod = sys.modules.get(mod_name) or importlib.import_module(mod_name)
    chain = types.NamedTuple(sigs("b, i64*2, f64[3]*2, f64[2]")[0], mod.Chain)
    ahead = types.NamedTuple(sigs("b, i64*2, f64[3]*2")[0], mod.Ahead)
    _ACCEPTANCE_SIGNATURES = overload_table(
        {
            "refinement.acceptance._chain_from": "Chain, i64, b",
            "refinement.acceptance._ensure_chain": tuple(
                f"Chain, i64, i64, i16[2], {w}, i64[1], {c}, f64[3], i64[1], BT, f64[1]"
                for w, c in _WIN_CHK_PAIRS
            ),
            "refinement.acceptance._forward_to": "Ahead, i64, i64, f64[2], f64[2], i16[2], WIN, i64[1], BT, f64[1]",
            "refinement.acceptance._g_at": tuple(
                f"Chain, i64*3, i16[2], {w}, i64[1], {c}, f64[3], i64[1], b, BT, f64[1]"
                for w, c in _WIN_CHK_PAIRS
            ),
            "refinement.acceptance._relabel_chain": "Chain, i64, i64[1], b",
            "refinement.acceptance._score_items": tuple(
                f"i64, i64[1]*6, i64, i64, i16[2], list(i16[2]), {w}, i64[1], {c}, f64[3], f64[2],"
                " i64[1], b, b, f64[2], f64[2], Chain, Ahead, f64[1], lit(-1)|i64, i64[2], TUP1"
                for w, c in _WIN_CHK_PAIRS
            ),
            "refinement.acceptance._truncate_ahead": "Ahead, i64",
            "refinement.acceptance._uncredited_switches": tuple(
                f"i16[2], list(i16[2]), {w}, i64[1], i64*4, i64[1], i64, f64[1], f64[1], i64,"
                f" f64[3], f64[3], {c}, f64[3], i64[1], b, f64[2], f64[2], i64[1], i64[1], Chain, Ahead, f64[1], b"
                for w, c in _WIN_CHK_PAIRS
            ),
            "refinement.acceptance._pass_chunk_impl": tuple(
                f"i16[2], i64[2], list(i16[2]), {w}, i64[1], i64*3, f64[2], f64[2], f64[3], f64[3],"
                f" {c}, f64[3], f64[2], i64[1]*10, b, b, f64[1], Ahead, Chain, Chain, b[1],"
                f" f64[3], f64[3], b, f64, b, b, TUP1, i64[1], b, i64, u64[2]"
                for w, c in _WIN_CHK_PAIRS
            ),
            "refinement.acceptance.pass_chunk": tuple(
                f"i16[2], i64[2], list(i16[2]), {w}, i64[1], i64*3, f64[2], f64[2], f64[3], f64[3],"
                f" {c}, f64[3], f64[2], i64[1]*10, b, b, f64[1], Ahead, Chain, f64[3], f64[3], b, f64, b, b, TUP1"
                for w, c in _WIN_CHK_PAIRS
            ),
        },
        **_ALIASES,
        Chain=chain,
        Ahead=ahead,
    )
    return _ACCEPTANCE_SIGNATURES


def overloads_for(module: str, name: str) -> tuple[tuple, ...]:
    """The declared argument tuples of this importable numerical function."""
    full = module + "." + name
    if not full.startswith(_PREFIX):
        return ()
    key = full[len(_PREFIX) :]
    found = _SIGNATURES.get(key)
    if found is not None:
        return found
    if key.startswith("refinement.acceptance."):
        return _acceptance_signatures().get(key, ())
    return ()
