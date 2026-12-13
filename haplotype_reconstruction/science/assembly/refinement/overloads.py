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

__all__ = ["overloads_for"]

_PREFIX = "haplotype_reconstruction.science.assembly."

_B = types.boolean
_I8 = types.int8
_I16 = types.int16
_I32 = types.int32
_I64 = types.int64
_U64 = types.uint64
_F32 = types.float32
_F64 = types.float64
_T = types.literal(True)
_F = types.literal(False)
_LM1 = types.literal(-1)
_L0 = types.literal(0)
_L1 = types.literal(1)
_L2 = types.literal(2)
_L12 = types.literal(12)
_L13 = types.literal(13)
_L14 = types.literal(14)
_L64 = types.literal(64)
_B_1 = types.Array(_B, 1, 'C', readonly=False)
_B_1_RO = types.Array(_B, 1, 'C', readonly=True)
_B_2 = types.Array(_B, 2, 'C', readonly=False)
_B_3 = types.Array(_B, 3, 'C', readonly=False)
_F32_2 = types.Array(_F32, 2, 'C', readonly=False)
_F32_3 = types.Array(_F32, 3, 'C', readonly=False)
_F32_3_RO = types.Array(_F32, 3, 'C', readonly=True)
_F64_1 = types.Array(_F64, 1, 'C', readonly=False)
_F64_1_RO = types.Array(_F64, 1, 'C', readonly=True)
_F64_2 = types.Array(_F64, 2, 'C', readonly=False)
_F64_2_RO = types.Array(_F64, 2, 'C', readonly=True)
_F64_3 = types.Array(_F64, 3, 'C', readonly=False)
_F64_3_A = types.Array(_F64, 3, 'A', readonly=False)
_F64_3_RO = types.Array(_F64, 3, 'C', readonly=True)
_F64_4 = types.Array(_F64, 4, 'C', readonly=False)
_I16_2 = types.Array(_I16, 2, 'C', readonly=False)
_I16_2_RO = types.Array(_I16, 2, 'C', readonly=True)
_I16_3 = types.Array(_I16, 3, 'C', readonly=False)
_I64_1 = types.Array(_I64, 1, 'C', readonly=False)
_I64_1_A = types.Array(_I64, 1, 'A', readonly=False)
_I64_1_RO = types.Array(_I64, 1, 'C', readonly=True)
_I64_2 = types.Array(_I64, 2, 'C', readonly=False)
_I64_3 = types.Array(_I64, 3, 'C', readonly=False)
_I8_2 = types.Array(_I8, 2, 'C', readonly=False)
_U64_1 = types.Array(_U64, 1, 'C', readonly=False)
_U64_2 = types.Array(_U64, 2, 'C', readonly=False)
_TUP0 = types.Tuple((_F64_3, _F64_2, _F64_2, _F64_1, _F64_2, _F64_2))
_TUP1 = types.Tuple((_U64_1, _U64_1, _I64_1, _U64_2, _F64_2, _I64_1, _I64_2))
_TUP2 = types.Tuple((_F64_3, _F64_3, _F64_3, _I64_3, _I64_3, _F64_3, _F64_3))
_TUP3 = types.Tuple((_F32_3, _B_1, _B_1, _F64_1, _F64_3, _F64_3, _I64_1, _F32_2, _I64_1, _B))
_TUP4 = types.Tuple((_F32_3_RO, _B_1, _B_1, _F64_1, _F64_3, _F64_3, _I64_1, _F32_2, _I64_1, _B))
_TUP5 = types.Tuple((_F32_3_RO, _B_1_RO, _B_1_RO, _F64_1_RO, _F64_3, _F64_3, _I64_1, _F32_2, _I64_1, _B))
_TUP6 = types.Tuple((_F64_3, _F64_3, _I64_1, _I16_2, _TUP3, _I64_1, _B, _B, _F64_2, _F64_4, _F64_4, _I64_1, _B))
_TUP7 = types.Tuple((_F64_3, _F64_3, _I64_1, _I16_2, _TUP4, _I64_1, _B, _B, _F64_2, _F64_4, _F64_4, _I64_1, _B))
_TUP8 = types.Tuple((_F64_3, _F64_3, _I64_1, _I16_2, _TUP5, _I64_1_RO, _B, _B, _F64_2, _F64_4, _F64_4, _I64_1, _B))
_LST1 = types.ListType(_I16_2)
_LST3 = types.ListType(_I64_2)
_LST5 = types.ListType(_F64_3)
_LST7 = types.ListType(_F64_3_RO)
_LST8 = types.ListType(_TUP2)

_SIGNATURES: dict[str, tuple[tuple, ...]] = {
    'orders._exchange_cmp': (
        (_I64_2, _I64, _I64, _I64, _I64, _I64, _B),
    ),
    'orders._exchange_winner': (
        (_F64_1, _I64_1, _I64_1, _I64_2, _I64, _F64, _F64, _B),
    ),
    'orders._move_cmp': (
        (_I64_2, _I64_1, _I64, _I64, _I64, _I64, _I64, _I64, _I64, _I64, _I64, _I64, _B),
    ),
    'orders._virtual_cmp': (
        (_I64_2, _I64, _I64, _I64, _I64, _I64),
    ),
    'refinement.acceptance._active_items': (
        (_I64, _I64_2, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _B_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1),
    ),
    'refinement.acceptance._gain_slot': (
        (_U64_1, _U64_1, _I64_1, _U64, _U64),
    ),
    'refinement.acceptance._item_key': (
        (_I64_2, _I64, _I64, _I64, _I64_1, _I64, _U64),
    ),
    'refinement.acceptance._move_before': (
        (_I64, _I64, _F64_1, _I64_2, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _F, _B),
        (_I64, _I64, _F64_1, _I64_2, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _T, _B),
    ),
    'refinement.acceptance._rank_moves': (
        (_I64_1, _L0, _F64_1, _I64_2, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _F64, _I64_1, _F64_1, _B),
        (_I64_1, _I64, _F64_1, _I64_2, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _F64, _I64_1, _F64_1, _B),
    ),
    'refinement.acceptance._sample_digests': (
        (_F64_2, _F64_2, _F64_2, _F64_1, _U64_1),
    ),
    'refinement.acceptance._set_rows': (
        (_I16_2, _LST1, _I64_1, _I64, _I64, _I64_1, _I64, _I64),
    ),
    'refinement.beam.beam_template': (
        (_LST5, types.ListType(_F64_2), _I64, _LST3, _LST3, _I64_1, _I64_1, _I64, _I64_2, _F64_3, _F64_3, _I64, _I64, _I64, _I64_2, _F64),
    ),
    'refinement.beam.box_unit': (
        (_F64_3, _F64_2, _I64, _I64_2, _I64_2, _I64_1, _I64_1, _I64, _F64_2),
    ),
    'refinement.beam.compose_bin_resets': (
        (_B_2, _F64_1),
    ),
    'refinement.beam.dominates': (
        (_F64_2, _F64, _F64_2, _F64, _F64),
    ),
    'refinement.beam.extend': (
        (_F64_2, _F64_3, _F64_2, _I64, _I64_2, _I64_1, _I64_1, _I64_1, _I64),
    ),
    'refinement.beam.normalized': (
        (_F64_2,),
    ),
    'refinement.beam.potts_bin_messages': (
        (_I64_2, _F64_3, _I64_1, _F64_2),
    ),
    'refinement.beam.rank_children': (
        (_F64_3, _F64_3, _F64_2, _I64, _I64_2, _I64_2, _I64_1, _I64_1, _I64, _F64_2, _I64_1, _I64_1, _F64_3, _F64_3, _F64_2),
    ),
    'refinement.beam.rank_table': (
        (_LST5, _I64_1, _I64),
    ),
    'refinement.beam.unit_tables': (
        (_F64_3, _I64_2, _I64_1, _I64_1, _I64, _F64_2),
    ),
    'refinement.checkpoints.read': (
        (_TUP6, _I64),
        (_TUP8, _I64),
        (_TUP7, _I64),
    ),
    'refinement.checkpoints.update': (
        (_I16_2, _TUP3, _I64_1, _I64_1, _B_1, _F64_3, _F64_3, _F64_2, _B, _B, _B, _I64, _I64),
        (_I16_2, _TUP5, _I64_1_RO, _I64_1, _B_1, _F64_3, _F64_3, _F64_2, _B, _B, _B, _I64, _I64),
        (_I16_2, _TUP4, _I64_1, _I64_1, _B_1, _F64_3, _F64_3, _F64_2, _B, _B, _B, _I64, _I64),
    ),
    'refinement.component_workspace.binned_emissions': (
        (_F32_3_RO, _I64_1, _LST1, types.ListType(_B_1), _B_1, types.ListType(_I64_1), _LST5),
    ),
    'refinement.count._block_sample_scores': (
        (_I16_2, _TUP4, _I64, _I64, _I64),
    ),
    'refinement.count._family_forward': (
        (_I16_2, _TUP4, _I64, _I64, _I64_1, _I64_1, _I64_1, _I16_3, _F64_2),
    ),
    'refinement.count.option_scores': (
        (_LST1, _I64_1, _TUP4, _I64),
    ),
    'refinement.gains._exchange_sample': (
        (_F64_2, _F64_2, _I64, _I64_1, _I64_1, _I64_2, _L1, _F64_2),
        (_F64_2, _F64_2, _I64, _I64_1, _I64_1, _I64_2, _I64, _F64_2),
        (_F64_2, _F64_2, _U64, _I64_1, _I64_1, _I64_2, _L1, _F64_2),
        (_F64_2, _F64_2, _U64, _I64_1, _I64_1, _I64_2, _I64, _F64_2),
    ),
    'refinement.gains._exchange_samples': (
        (_F64_2, _F64_2, _I64_1, _I64_1, _I64_2, _L1, _F64_2),
        (_F64_2, _F64_2, _I64_1, _I64_1, _I64_2, _I64, _F64_2),
    ),
    'refinement.gains.candidate_gains': (
        (_I16_2, _LST1, _TUP3, _I64_1, _F64_3, _F64_3, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _F64_3, _F64_2),
        (_I16_2, _LST1, _TUP5, _I64_1, _F64_3, _F64_3, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _F64_3, _F64_2),
        (_I16_2, _LST1, _TUP4, _I64_1, _F64_3, _F64_3, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _F64_3, _F64_2),
    ),
    'refinement.gains.candidate_gains_lex': (
        (_I16_2, _LST1, _TUP3, _I64_1, _F64_3, _F64_3, _F64_3, _F64_3, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _F64_3, _F64_3, _F64_2),
        (_I16_2, _LST1, _TUP5, _I64_1, _F64_3, _F64_3, _F64_3, _F64_3, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _F64_3, _F64_3, _F64_2),
        (_I16_2, _LST1, _TUP4, _I64_1, _F64_3, _F64_3, _F64_3, _F64_3, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _F64_3, _F64_3, _F64_2),
    ),
    'refinement.gains.exchange_gains': (
        (_F64_2, _F64_2, _B),
    ),
    'refinement.gains.exchange_pairs': (
        (_I64,),
    ),
    'refinement.gains.item_dosages': (
        (_I16_2, _LST1, _I64_1, _I64, _I64_1, _I64, _I64, _I64, _I64_1, _I64_1),
    ),
    'refinement.gains.pair_index': (
        (_L1,),
        (_I64,),
    ),
    'refinement.gains.transposition': (
        (_I64, _I64, _I64),
    ),
    'refinement.guard.canonical_sites': (
        (_I64_2, _I64, _I64, _I16_2, _LST1, _TUP3, _I64_1, _I64_1, _I64_1, _LM1, _L0, _L0, _I64_1, _I64),
        (_I64_2, _I64, _I64, _I16_2, _LST1, _TUP3, _I64_1, _I64_1, _I64_1, _I64, _I64, _I64, _I64_1, _I64),
        (_I64_2, _I64, _I64, _I16_2, _LST1, _TUP5, _I64_1, _I64_1, _I64_1, _LM1, _L0, _L0, _I64_1, _I64),
        (_I64_2, _I64, _I64, _I16_2, _LST1, _TUP5, _I64_1, _I64_1, _I64_1, _I64, _I64, _I64, _I64_1, _I64),
        (_I64_2, _I64, _I64, _I16_2, _LST1, _TUP4, _I64_1, _I64_1, _I64_1, _LM1, _L0, _L0, _I64_1, _I64),
        (_I64_2, _I64, _I64, _I16_2, _LST1, _TUP4, _I64_1, _I64_1, _I64_1, _I64, _I64, _I64, _I64_1, _I64),
    ),
    'refinement.guard.event_order': (
        (_I64_2, _I64),
    ),
    'refinement.guard.path_switch_events': (
        (_I16_2, _LST1, _TUP3, _I64_1, _F64_2, _F64_2, _F64_2, _F64_2, _I64, _I64, _I64_1, _LM1, _L0, _L0, _I64_1, _B),
        (_I16_2, _LST1, _TUP3, _I64_1, _F64_2, _F64_2, _F64_2, _F64_2, _I64, _I64, _I64_1, _I64, _I64, _I64, _I64_1, _B),
        (_I16_2, _LST1, _TUP5, _I64_1, _F64_2, _F64_2, _F64_2, _F64_2, _I64, _I64, _I64_1, _LM1, _L0, _L0, _I64_1, _B),
        (_I16_2, _LST1, _TUP5, _I64_1, _F64_2, _F64_2, _F64_2, _F64_2, _I64, _I64, _I64_1, _I64, _I64, _I64, _I64_1, _B),
        (_I16_2, _LST1, _TUP4, _I64_1, _F64_2, _F64_2, _F64_2, _F64_2, _I64, _I64, _I64_1, _LM1, _L0, _L0, _I64_1, _B),
        (_I16_2, _LST1, _TUP4, _I64_1, _F64_2, _F64_2, _F64_2, _F64_2, _I64, _I64, _I64_1, _I64, _I64, _I64, _I64_1, _B),
    ),
    'refinement.guard.removed_events': (
        (_I64_2, _I64, _I64_2, _I64, _F64_1),
    ),
    'refinement.guard.shared_savings': (
        (_I64_1, _I64_1, _I64_2, _F64_1, _F64_1, _I64, _I64_1, _I64_1, _I16_2, _TUP3, _I64),
        (_I64_1, _I64_1, _I64_2, _F64_1, _F64_1, _I64, _I64_1, _I64_1, _I16_2, _TUP5, _I64),
        (_I64_1, _I64_1, _I64_2, _F64_1, _F64_1, _I64, _I64_1, _I64_1, _I16_2, _TUP4, _I64),
    ),
    'refinement.guard.transition_intervals': (
        (_I16_2, _TUP3, _I64_1, _I64_1, _I64_1, _I64_1, _L0, _I64),
        (_I16_2, _TUP5, _I64_1, _I64_1, _I64_1, _I64_1, _L0, _I64),
        (_I16_2, _TUP4, _I64_1, _I64_1, _I64_1, _I64_1, _L0, _I64),
    ),
    'refinement.guard.transition_list': (
        (_I64_1, _I64_1, _I64, _I64, _I64_2),
    ),
    'refinement.messages.advance': (
        (_I16_2, _TUP3, _I64_1, _F64_2, _I64, _I64),
        (_I16_2, _TUP5, _I64_1, _F64_2, _I64, _I64),
        (_I16_2, _TUP4, _I64_1, _F64_2, _I64, _I64),
    ),
    'refinement.messages.advance_lex': (
        (_I16_2, _TUP3, _I64_1, _F64_2, _F64_2, _I64, _I64),
        (_I16_2, _TUP5, _I64_1, _F64_2, _F64_2, _I64, _I64),
        (_I16_2, _TUP4, _I64_1, _F64_2, _F64_2, _I64, _I64),
    ),
    'refinement.messages.backward_chain': (
        (_I16_2, _TUP3, _I64_1, _F64_2, _I64_1, _I64, _I64),
        (_I16_2, _TUP5, _I64_1, _F64_2, _I64_1, _I64, _I64),
        (_I16_2, _TUP5, _I64_1_RO, _F64_2, _I64_1, _I64, _I64),
        (_I16_2, _TUP4, _I64_1, _F64_2, _I64_1, _I64, _I64),
    ),
    'refinement.messages.backward_chain_lex': (
        (_I16_2, _TUP3, _I64_1, _F64_2, _F64_2, _I64_1, _I64, _I64),
        (_I16_2, _TUP5, _I64_1, _F64_2, _F64_2, _I64_1, _I64, _I64),
        (_I16_2, _TUP5, _I64_1_RO, _F64_2, _F64_2, _I64_1, _I64, _I64),
        (_I16_2, _TUP4, _I64_1, _F64_2, _F64_2, _I64_1, _I64, _I64),
    ),
    'refinement.messages.clamp_reverse': (
        (_F64_3, _F64_2),
    ),
    'refinement.messages.clamp_reverse_lex': (
        (_F64_3, _F64_3, _F64_2),
    ),
    'refinement.messages.forward_boundaries': (
        (_I16_2, _TUP3, _I64_1, _F64_2, _I64, _I64),
        (_I16_2, _TUP5, _I64_1_RO, _F64_2, _I64, _I64),
        (_I16_2, _TUP5, _I64_1, _F64_2, _I64, _I64),
        (_I16_2, _TUP4, _I64_1, _F64_2, _I64, _I64),
    ),
    'refinement.messages.forward_boundaries_lex': (
        (_I16_2, _TUP3, _I64_1, _F64_2, _F64_2, _I64, _I64),
        (_I16_2, _TUP5, _I64_1, _F64_2, _F64_2, _I64, _I64),
        (_I16_2, _TUP5, _I64_1_RO, _F64_2, _F64_2, _I64, _I64),
        (_I16_2, _TUP4, _I64_1, _F64_2, _F64_2, _I64, _I64),
    ),
    'refinement.messages.messages': (
        (_I16_2, _TUP3, _I64_1, _I64, _I64, _F64_3, _F64_3, _F64_2, _F64_2),
        (_I16_2, _TUP4, _I64_1, _I64, _I64, _F64_3, _F64_3, _F64_2, _F64_2),
    ),
    'refinement.messages.messages_lex': (
        (_I16_2, _TUP3, _I64_1, _I64, _I64, _F64_3, _F64_3, _F64_3, _F64_3, _F64_2, _F64_2),
        (_I16_2, _TUP4, _I64_1, _I64, _I64, _F64_3, _F64_3, _F64_3, _F64_3, _F64_2, _F64_2),
    ),
    'refinement.messages.segments': (
        (_I64_1, _I64, _I64),
    ),
    'refinement.messages.update_messages': (
        (_I16_2, _TUP4, _I64_1, _B_1, _F64_3, _F64_3, _F64_2, _F64_2, _B, _I64, _I64),
    ),
    'refinement.messages.update_messages_lex': (
        (_I16_2, _TUP4, _I64_1, _B_1, _F64_3, _F64_3, _F64_3, _F64_3, _F64_2, _F64_2, _B, _I64, _I64),
    ),
    'refinement.objective.pair_code7': (
        (_I64, _I64),
    ),
    'refinement.objective.pair_dosages': (
        (_I16_2, _I64_1, _I64_1, _I64, _I64),
    ),
    'refinement.objective.score_direct': (
        (_I16_2, _TUP3, _I64, _I64),
        (_I16_2, _TUP5, _I64, _I64),
        (_I16_2, _TUP4, _I64, _I64),
    ),
    'refinement.objective.score_dosages': (
        (_I8_2, _TUP3, _I64, _I64),
        (_I8_2, _TUP5, _I64, _I64),
        (_I8_2, _TUP4, _I64, _I64),
    ),
    'refinement.objective.score_switches_direct': (
        (_I16_2, _TUP3, _I64, _I64),
        (_I16_2, _TUP5, _I64, _I64),
        (_I16_2, _TUP4, _I64, _I64),
    ),
    'refinement.objective.selected_alleles': (
        (_LST1, _I64_1, _I64_2),
        (types.ListType(_I16_2_RO), _I64_1_RO, _I64_2),
    ),
    'refinement.objective.transition': (
        (_F64_1, _F64, _F64_1),
    ),
    'refinement.objective.transition_count': (
        (_F64_1, _I64_1, _F64, _F64_1, _I64_1),
    ),
    'refinement.objective.unordered_pairs': (
        (_I64,),
    ),
    'refinement.proposals._assemble_one_bin': (
        (_F64_1, _F64_2, _I64_1, _I64_1, _F64_1, _F64_2, _F64, _F64_2, _F64_1),
    ),
    'refinement.proposals._canonical_restricted': (
        (_LST5, _I64_2, _I64_1, _I64_1, _I64, _I64_1, _I64_1, _I64_1, _F64, _F64_2, _F64_1, _F64_2, _F64_3, _I64_1, _F64, _L64, _I64, _I64_1, _I64_1, _LST5, _LST5, _LST5, _I64_1),
        (_LST7, _I64_2, _I64_1, _I64_1, _I64, _I64_1, _I64_1, _I64_1, _F64, _F64_2, _F64_1, _F64_2, _F64_3, _I64_1, _F64, _L64, _I64, _I64_1, _I64_1, _LST5, _LST5, _LST5, _I64_1),
    ),
    'refinement.proposals._charge_window': (
        (_I64_1, _L0, _LST5, _I64_2, _I64_1),
        (_I64_1, _L0, _LST7, _I64_2, _I64_1),
        (_I64_1, _L1, _LST5, _I64_2, _I64_1),
        (_I64_1, _L1, _LST7, _I64_2, _I64_1),
        (_I64_1, _L12, _LST5, _I64_2, _I64_1),
        (_I64_1, _L12, _LST7, _I64_2, _I64_1),
        (_I64_1, _L13, _LST5, _I64_2, _I64_1),
        (_I64_1, _L13, _LST7, _I64_2, _I64_1),
        (_I64_1, _L14, _LST5, _I64_2, _I64_1),
        (_I64_1, _L14, _LST7, _I64_2, _I64_1),
    ),
    'refinement.proposals._child': (
        (_F64_1, _F64_1, _F64_2, _F64_1, _F64_2, _F64_3, _F64_2, _F64_1, _F64_2, _F64_3, _I64_1, _I64_1, _F64, _F64_1, _F64_2, _F64_2, _F64_1, _F64_2, _F64_2, _F64_2, _F64_1, _F64_1, _F64_1, _F64_1, _F64_1),
        (_F64_1, _F64_1, _F64_2, _F64_1, _F64_2, _F64_3, _F64_2, _F64_1, _F64_2, _F64_3, _I64_1, _I64_1, _F64, _F64_1, _F64_2, _F64_2, _F64_1_RO, _F64_2_RO, _F64_2_RO, _F64_2_RO, _F64_1_RO, _F64_1_RO, _F64_1_RO, _F64_1_RO, _F64_1_RO),
        (_F64_1, _F64_1, _F64_2, _F64_1, _F64_2, _F64_3, _F64_2, _F64_1, _F64_2, _F64_3_RO, _I64_1, _I64_1, _F64, _F64_1, _F64_2, _F64_2, _F64_1, _F64_2, _F64_2, _F64_2, _F64_1, _F64_1, _F64_1, _F64_1, _F64_1),
        (_F64_1, _F64_1, _F64_2, _F64_1, _F64_2, _F64_3, _F64_2, _F64_1, _F64_2, _F64_3_RO, _I64_1, _I64_1, _F64, _F64_1, _F64_2, _F64_2, _F64_1_RO, _F64_2_RO, _F64_2_RO, _F64_2_RO, _F64_1_RO, _F64_1_RO, _F64_1_RO, _F64_1_RO, _F64_1_RO),
    ),
    'refinement.proposals._closed_end': (
        (_F64_2, _F64),
    ),
    'refinement.proposals._closed_start': (
        (_F64_2, _F64),
    ),
    'refinement.proposals._cross_lower_bound': (
        (_F64_1, _F64_2, _F64, _F64_2, _I64_1, _I64_2, _F64_2, _F64, _F64, _B, _F64_2, _F64_3, _I64, _F64),
    ),
    'refinement.proposals._debit_core': (
        (_I64_1, _I64, _I64, _I64, _I64, _I64, _I64, _I64),
    ),
    'refinement.proposals._dominance': (
        (_F64_2, _F64, _F64_2, _F64, _F64),
    ),
    'refinement.proposals._dominance_multi_bin': (
        (_F64_1, _F64_2, _F64_2, _F64, _F64_2, _F64_3, _I64_1, _I64_1, _F64_2, _F64, _F64, _F64),
    ),
    'refinement.proposals._dominance_one_bin': (
        (_F64_1, _F64_2, _F64, _F64_2, _I64_1, _I64_1, _F64_2, _F64, _F64, _F64),
    ),
    'refinement.proposals._dominance_value': (
        (_F64_2, _F64, _F64_2, _F64, _F64),
    ),
    'refinement.proposals._extend': (
        (_F64_2, _F64_1, _F64_3, _I64_1, _I64, _I64, _I64_1, _I64_1, _F64, _F64_2, _F64_1),
        (_F64_2, _F64_1, _F64_3_RO, _I64_1, _I64, _I64, _I64_1, _I64_1, _F64, _F64_2, _F64_1),
    ),
    'refinement.proposals._focal_layout': (
        (_I64, _I64_1, _I64_1),
    ),
    'refinement.proposals._focal_values': (
        (_F64_2, _I64_1),
    ),
    'refinement.proposals._join': (
        (_F64_2, _F64_1, _F64_2),
    ),
    'refinement.proposals._multi_bin_background': (
        (_F64_2, _F64_1, _F64_3, _I64_1, _F64, _F64_2),
    ),
    'refinement.proposals._one_bin_background': (
        (_F64_2, _F64_1, _F64_3, _I64_1, _I64_1, _I64_1, _I64_1, _F64, _F64_2),
        (_F64_2, _F64_1, _F64_3_RO, _I64_1, _I64_1, _I64_1, _I64_1, _F64, _F64_2),
    ),
    'refinement.proposals._parent': (
        (_F64_2, _I64_1, _I64_1, _F64_3, _F64_2, _F64, _F64_1, _F64_2, _F64_1, _F64_1, _F64_1, _I64_1, _F64_2, _F64_2),
    ),
    'refinement.proposals._parent_alone': (
        (_F64_2, _I64_1, _I64_1, _F64_3, _F64_2, _F64),
    ),
    'refinement.proposals._parent_floor': (
        (_F64_1, _F64_1, _F64_2, _F64_1, _F64_2, _F64_3, _F64_2, _F64_1, _F64_2, _F64, _F64_1, _F64_2, _F64_2, _F64_1, _F64_1, _F64_1, _F64_1, _F64_1),
    ),
    'refinement.proposals._parent_one_bin': (
        (_F64_2, _I64_1, _I64_1, _F64_3, _F64_2, _F64, _F64_1, _F64_2, _F64_1, _F64_1, _F64_1, _I64_1, _F64_2, _F64_2, _B),
    ),
    'refinement.proposals._restrict_unit': (
        (_I64_1, _I64_1, _I64, _I64_1),
    ),
    'refinement.proposals._restricted_programme': (
        (_LST5, _I64_2, _I64, _I64_1, _I64_1, _I64_1, _F64, _F64_2, _I64_1, _I64_1, _F64_2, _F64_1, _I64, _F64_3, _F64, _L64, _I64, _I64_1, _I64_1, _LST5, _LST5, _LST5, _I64_1),
        (_LST7, _I64_2, _I64, _I64_1, _I64_1, _I64_1, _F64, _F64_2, _I64_1, _I64_1, _F64_2, _F64_1, _I64, _F64_3, _F64, _L64, _I64, _I64_1, _I64_1, _LST5, _LST5, _LST5, _I64_1),
    ),
    'refinement.proposals._row_maxima': (
        (_F64_3, _I64_2, _I64_2),
        (_F64_3_RO, _I64_2, _I64_2),
    ),
    'refinement.proposals._row_pairs': (
        (_I64, _I64_1, _I64, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1),
    ),
    'refinement.proposals._rows2': (
        (_F64_2, _I64, _I64),
    ),
    'refinement.proposals._rows3': (
        (_F64_3, _L1, _I64, _I64),
        (_F64_3, _I64, _I64, _I64),
    ),
    'refinement.proposals._safety': (
        (_F64, _F64, _F64),
    ),
    'refinement.proposals._same_parent_bounds': (
        (_F64_1, _F64_2, _F64_2, _F64, _F64_1, _F64_2, _F64_2, _F64, _I64, _F64_1, _F64_1, _F64_1, _I64_1, _F64_2, _I64_1, _F64_3, _F64_3, _I64_2, _F64, _F64),
    ),
    'refinement.proposals._stable_order': (
        (_F64_1, _I64_1, _I64_1, _I64_1),
    ),
    'refinement.proposals._state_tables': (
        (_F64_3, _I64_1, _I64_1, _I64_1),
        (_F64_3_RO, _I64_1, _I64_1, _I64_1),
    ),
    'refinement.proposals._unit_rows': (
        (_I64_1, _I64, _I64, _I64_1, _I64, _I64_1, _I64_1, _I64_1),
    ),
    'refinement.proposals._unit_tables': (
        (_F64_3, _F64_3, _F64_3, _I64_3, _I64_3, _F64_3, _F64_3, _I64, _I64_1),
    ),
    'refinement.proposals.gather_macro': (
        (_LST5, _I64_2, _LST3),
        (_LST7, _I64_2, _LST3),
    ),
    'refinement.proposals.path_value': (
        (_LST5, _I64_2, _I64, _I64_1, _I64_1, _I64_1, _F64, _F64_2, _F64_1, _F64_2),
        (_LST7, _I64_2, _I64, _I64_1, _I64_1, _I64_1, _F64, _F64_2, _F64_1, _F64_2),
    ),
    'refinement.proposals.slice_list': (
        (_LST5, _I64, _I64),
        (_LST7, _I64, _I64),
    ),
    'refinement.proposals.solve_focal': (
        (_LST5, _I64_2, _I64_1, _I64_1, _I64, _I64_1, _I64_1, _I64_1, _F64, _F64_2, _F64_1, _F64_2, _F64, _LST8, _I64, _I64_1),
        (_LST7, _I64_2, _I64_1, _I64_1, _I64, _I64_1, _I64_1, _I64_1, _F64, _F64_2, _F64_1, _F64_2, _F64, _LST8, _I64, _I64_1),
    ),
    'refinement.proposals.solve_template': (
        (_LST5, _I64_2, _I64_1, _I64_1, _F64, _F64_2, _F64_2, _I64, _B, _I64_1),
        (_LST7, _I64_2, _I64_1, _I64_1, _F64, _F64_2, _F64_2, _I64, _B, _I64_1),
    ),
    'refinement.proposals.solve_template_stage1': (
        (_LST5, _I64_2, _I64_1, _I64_1, _F64, _F64_2, _F64_2, _I64, _I64_1),
        (_LST7, _I64_2, _I64_1, _I64_1, _F64, _F64_2, _F64_2, _I64, _I64_1),
    ),
    'refinement.proposals.solve_template_stage2': (
        (_LST5, _I64_2, _I64_1, _I64_1, _F64, _F64_2, _F64_2, _I64, _B, _I64_1, _I64_1, _F64_1, _I64_2, _I64_1),
        (_LST7, _I64_2, _I64_1, _I64_1, _F64, _F64_2, _F64_2, _I64, _B, _I64_1, _I64_1, _F64_1, _I64_2, _I64_1),
    ),
    'refinement.proposals.window_box': (
        (_LST5, _I64_2, _I64_1, _I64_1, _I64, _I64_1, _I64_1, _F64, _F64_2, _I64_1, _I64_1, _LST5, _LST5, _LST5),
        (_LST7, _I64_2, _I64_1, _I64_1, _I64, _I64_1, _I64_1, _F64, _F64_2, _I64_1, _I64_1, _LST5, _LST5, _LST5),
    ),
    'refinement.proposals.window_dp': (
        (_LST5, _I64_2, _I64_1, _I64_1, _I64, _I64_1, _I64_1, _I64_1, _F64, _F64_2, _F64_1, _L0, _F64_2, _F64_3, _F64, _F64, _F64, _L64, _I64, _I64_1, _I64_1, _LST5, _LST5, _LST5, _I64_1),
        (_LST5, _I64_2, _I64_1, _I64_1, _I64, _I64_1, _I64_1, _I64_1, _F64, _F64_2, _F64_1, _I64, _F64_2, _F64_3, _F64, _F64, _F64, _L64, _I64, _I64_1, _I64_1, _LST5, _LST5, _LST5, _I64_1),
        (_LST7, _I64_2, _I64_1, _I64_1, _I64, _I64_1, _I64_1, _I64_1, _F64, _F64_2, _F64_1, _L0, _F64_2, _F64_3, _F64, _F64, _F64, _L64, _I64, _I64_1, _I64_1, _LST5, _LST5, _LST5, _I64_1),
        (_LST7, _I64_2, _I64_1, _I64_1, _I64, _I64_1, _I64_1, _I64_1, _F64, _F64_2, _F64_1, _I64, _F64_2, _F64_3, _F64, _F64, _F64, _L64, _I64, _I64_1, _I64_1, _LST5, _LST5, _LST5, _I64_1),
    ),
    'refinement.seeded_search.advance': (
        (_F64_4, _F64_3, _I64_1_A, _F64_2, _I64, _I64, _I64_1, _I64_1, _F64),
    ),
    'refinement.seeded_search.ascend': (
        (_F64_4, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _TUP0, _F64, _F64, _B),
        (_F64_4, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _TUP0, _F64, _F64, _F),
    ),
    'refinement.seeded_search.background_values': (
        (_F64_3, _I64_1, _F64, _F64_2, _F64_2),
    ),
    'refinement.seeded_search.before': (
        (_I64_1, _I64_1, _I64_1, _B),
        (_I64_1, _I64_1, _I64_1, _F),
    ),
    'refinement.seeded_search.best_intervals': (
        (_I64_2, _F64_3, _B_3, types.literal(6), _I64_1, _B, _F64),
        (_I64_2, _F64_3, _B_3, types.literal(6), _I64_1, _F, _F64),
    ),
    'refinement.seeded_search.best_starts': (
        (_I64_2, _F64_1, types.literal(6), _I64_1, _B, _F64),
        (_I64_2, _F64_1, types.literal(6), _I64_1, _F, _F64),
    ),
    'refinement.seeded_search.context': (
        (_F64_3, _F64_2, _F64_2, _I64_1, _I64_1, _F64),
        (_F64_3_A, _F64_2, _F64_2, _I64_1, _I64_1, _F64),
    ),
    'refinement.seeded_search.interval_scores': (
        (_F64_4, _I64_1, _I64_1, _I64_2, _I64_1, _TUP0, _F64),
    ),
    'refinement.seeded_search.latent': (
        (_F64_4, _F64_3, _I64_1, _I64_2, _I64_1, _I64_1, _F64, _F64_2, _F64_2),
    ),
    'refinement.seeded_search.prepare': (
        (_LST5, _I64_2, _I64_1, _I64_1, _I64, _I64_1, _I64_1, _I64_1, _I64_1),
        (_LST7, _I64_2, _I64_1, _I64_1, _I64, _I64_1, _I64_1, _I64_1, _I64_1),
    ),
    'refinement.seeded_search.relevant_samples': (
        (_F64_3, _I64_1, _F64, _F64_2, _F64_2, _F64_2),
    ),
    'refinement.seeded_search.samples_value': (
        (_F64_4, _I64_1, _I64_1, _L0, _I64, _TUP0, _F64),
        (_F64_4, _I64_1, _I64_1, _I64, _I64, _TUP0, _F64),
    ),
    'refinement.seeded_search.search': (
        (_F64_4, _F64_3, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _F64, _F64_2, _F64_2, _F64_3, _F64, _B),
        (_F64_4, _F64_3, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _F64, _F64_2, _F64_2, _F64_3, _F64, _F),
    ),
    'refinement.seeded_search.take_samples': (
        (_F64_4, _F64_3, _F64_2, _F64_2, _F64_3, _I64_1),
    ),
    'refinement.seeded_search.unique': (
        (_I64_2, _I64, _I64_1, _B),
        (_I64_2, _I64, _I64_1, _F),
    ),
    'refinement.seeded_search.unit_scores': (
        (_F64_4, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _TUP0, _F64, _F64),
    ),
    'refinement.seeded_search.value': (
        (_F64_4, _I64_1, _I64_1, _TUP0, _F64),
    ),
    'refinement.seeded_search.wishes': (
        (_F64_4, _F64_3, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _F64, _F64_2, _F64_2, _F64_3),
    ),
    'refinement.window._fill_costs': (
        (_F32_3, _B_1, _F64_1, _F32_2, _I64, _L0, _I64, _L0, _I64, _I64, _B),
        (_F32_3, _B_1, _F64_1, _F32_2, _I64, _L0, _I64, _I64, _I64, _I64, _B),
        (_F32_3, _B_1, _F64_1, _F32_2, _I64, _I64, _I64, _L0, _I64, _I64, _B),
        (_F32_3, _B_1, _F64_1, _F32_2, _I64, _I64, _I64, _I64, _I64, _I64, _B),
        (_F32_3_RO, _B_1_RO, _F64_1_RO, _F32_2, _I64, _L0, _I64, _L0, _I64, _I64, _B),
        (_F32_3_RO, _B_1_RO, _F64_1_RO, _F32_2, _I64, _L0, _I64, _I64, _I64, _I64, _B),
        (_F32_3_RO, _B_1_RO, _F64_1_RO, _F32_2, _I64, _I64, _I64, _L0, _I64, _I64, _B),
        (_F32_3_RO, _B_1_RO, _F64_1_RO, _F32_2, _I64, _I64, _I64, _I64, _I64, _I64, _B),
        (_F32_3_RO, _B_1, _F64_1, _F32_2, _I64, _I64, _I64, _I64, _I64, _I64, _B),
        (_F32_3_RO, _B_1, _F64_1, _F32_2, _I64, _I64, _I64, _L0, _I64, _I64, _B),
        (_F32_3_RO, _B_1, _F64_1, _F32_2, _I64, _L0, _I64, _L0, _I64, _I64, _B),
        (_F32_3_RO, _B_1, _F64_1, _F32_2, _I64, _L0, _I64, _I64, _I64, _I64, _B),
    ),
    'refinement.window._fill_logs': (
        (_F32_3, _B_1, _B_1, _F64_3, _F64_3, _I64_1, _I64, _L0, _I64, _L0, _I64),
        (_F32_3, _B_1, _B_1, _F64_3, _F64_3, _I64_1, _I64, _L0, _I64, _I64, _I64),
        (_F32_3, _B_1, _B_1, _F64_3, _F64_3, _I64_1, _I64, _I64, _I64, _L0, _I64),
        (_F32_3, _B_1, _B_1, _F64_3, _F64_3, _I64_1, _I64, _I64, _I64, _I64, _I64),
        (_F32_3_RO, _B_1_RO, _B_1_RO, _F64_3, _F64_3, _I64_1, _I64, _L0, _I64, _L0, _I64),
        (_F32_3_RO, _B_1_RO, _B_1_RO, _F64_3, _F64_3, _I64_1, _I64, _L0, _I64, _I64, _I64),
        (_F32_3_RO, _B_1_RO, _B_1_RO, _F64_3, _F64_3, _I64_1, _I64, _I64, _I64, _L0, _I64),
        (_F32_3_RO, _B_1_RO, _B_1_RO, _F64_3, _F64_3, _I64_1, _I64, _I64, _I64, _I64, _I64),
        (_F32_3_RO, _B_1, _B_1, _F64_3, _F64_3, _I64_1, _I64, _I64, _I64, _I64, _I64),
        (_F32_3_RO, _B_1, _B_1, _F64_3, _F64_3, _I64_1, _I64, _I64, _I64, _L0, _I64),
        (_F32_3_RO, _B_1, _B_1, _F64_3, _F64_3, _I64_1, _I64, _L0, _I64, _L0, _I64),
        (_F32_3_RO, _B_1, _B_1, _F64_3, _F64_3, _I64_1, _I64, _L0, _I64, _I64, _I64),
    ),
    'refinement.window._fill_partial': (
        (_F32_3, _B_1, _B_1, _F64_3, _I64_1, _I64, _L0, _I64, _I64, _I64),
        (_F32_3, _B_1, _B_1, _F64_3, _I64_1, _I64, _I64, _I64, _I64, _I64),
        (_F32_3_RO, _B_1_RO, _B_1_RO, _F64_3, _I64_1, _I64, _L0, _I64, _I64, _I64),
        (_F32_3_RO, _B_1_RO, _B_1_RO, _F64_3, _I64_1, _I64, _I64, _I64, _I64, _I64),
        (_F32_3_RO, _B_1, _B_1, _F64_3, _I64_1, _I64, _I64, _I64, _I64, _I64),
        (_F32_3_RO, _B_1, _B_1, _F64_3, _I64_1, _I64, _L0, _I64, _I64, _I64),
    ),
    'refinement.window._shift': (
        (_F64_3, _F32_2, _I64, _I64, _I64, _I64, _B),
    ),
    'refinement.window.boundary_costs': (
        (_F32_3, _B_1, _F64_1, _I64_1, _I64),
        (_F32_3_RO, _B_1_RO, _F64_1_RO, _I64_1_RO, _I64),
        (_F32_3_RO, _B_1, _F64_1, _I64_1, _I64),
    ),
    'refinement.window.cost_value': (
        (_F32_3, _B_1, _F64_1, _I64, _I64, _I64, _B),
        (_F32_3, _B_1, _F64_1, _U64, _I64, _I64, _B),
        (_F32_3_RO, _B_1_RO, _F64_1_RO, _I64, _I64, _I64, _B),
        (_F32_3_RO, _B_1_RO, _F64_1_RO, _U64, _I64, _I64, _B),
        (_F32_3_RO, _B_1, _F64_1, _I64, _I64, _I64, _B),
        (_F32_3_RO, _B_1, _F64_1, _U64, _I64, _I64, _B),
    ),
    'refinement.window.cover': (
        (_TUP3, _I64, _I64, _L0, _I64, _F),
        (_TUP3, _I64, _I64, _L0, _I64, _T),
        (_TUP3, _I64, _I64, _I64, _I64, _F),
        (_TUP3, _I64, _I64, _I64, _I64, _T),
        (_TUP3, _I64, _I64, _I64, _I64, _B),
        (_TUP5, _I64, _I64, _L0, _I64, _F),
        (_TUP5, _I64, _I64, _L0, _I64, _T),
        (_TUP5, _I64, _I64, _I64, _I64, _F),
        (_TUP5, _I64, _I64, _I64, _I64, _B),
        (_TUP4, _I64, _I64, _I64, _I64, _F),
        (_TUP4, _I64, _I64, _I64, _I64, _T),
        (_TUP4, _I64, _I64, _L0, _I64, _F),
        (_TUP4, _I64, _I64, _L0, _I64, _T),
        (_TUP4, _I64, _I64, _I64, _I64, _B),
        (_TUP4, _L0, _I64, _I64, _I64, _F),
    ),
    'refinement.window.informative_samples': (
        (_F32_3_RO, _B_1),
    ),
    'refinement.window.map_normalisers': (
        (_F32_3_RO, _B_1, _F64_1, _F64),
    ),
    'refinement.window.refill': (
        (_TUP3, _I64, _I64, _L0, _I64),
        (_TUP3, _I64, _I64, _I64, _I64),
        (_TUP5, _I64, _I64, _L0, _I64),
        (_TUP5, _I64, _I64, _I64, _I64),
        (_TUP4, _I64, _I64, _I64, _I64),
        (_TUP4, _I64, _I64, _L0, _I64),
    ),
    'tail_exchange._site_profile': (
        (_TUP3, _B_2, _F32_2),
        (_TUP4, _B_2, _F32_2),
        (_TUP5, _B_2, _F32_2),
    ),
}

_ACCEPTANCE_SIGNATURES: dict[str, tuple[tuple, ...]] | None = None


def _acceptance_signatures() -> dict[str, tuple[tuple, ...]]:
    global _ACCEPTANCE_SIGNATURES
    if _ACCEPTANCE_SIGNATURES is not None:
        return _ACCEPTANCE_SIGNATURES
    mod_name = _PREFIX + "refinement.acceptance"
    mod = sys.modules.get(mod_name) or importlib.import_module(mod_name)
    _CHAIN = types.NamedTuple((_B, _I64, _I64, _F64_3, _F64_3, _F64_2), mod.Chain)
    _AHEAD = types.NamedTuple((_B, _I64, _I64, _F64_3, _F64_3), mod.Ahead)
    _ACCEPTANCE_SIGNATURES = {
    'refinement.acceptance._chain_from': (
        (_CHAIN, _I64, _B),
    ),
    'refinement.acceptance._ensure_chain': (
        (_CHAIN, _I64, _I64, _I16_2, _TUP3, _I64_1, _TUP6, _F64_3, _I64_1, _T, _F64_1),
        (_CHAIN, _I64, _I64, _I16_2, _TUP3, _I64_1, _TUP6, _F64_3, _I64_1, _B, _F64_1),
        (_CHAIN, _I64, _I64, _I16_2, _TUP5, _I64_1, _TUP8, _F64_3, _I64_1, _T, _F64_1),
        (_CHAIN, _I64, _I64, _I16_2, _TUP5, _I64_1, _TUP8, _F64_3, _I64_1, _B, _F64_1),
        (_CHAIN, _I64, _I64, _I16_2, _TUP4, _I64_1, _TUP7, _F64_3, _I64_1, _B, _F64_1),
        (_CHAIN, _I64, _I64, _I16_2, _TUP4, _I64_1, _TUP7, _F64_3, _I64_1, _T, _F64_1),
    ),
    'refinement.acceptance._forward_to': (
        (_AHEAD, _I64, _I64, _F64_2, _F64_2, _I16_2, _TUP3, _I64_1, _T, _F64_1),
        (_AHEAD, _I64, _I64, _F64_2, _F64_2, _I16_2, _TUP3, _I64_1, _B, _F64_1),
        (_AHEAD, _I64, _I64, _F64_2, _F64_2, _I16_2, _TUP5, _I64_1, _T, _F64_1),
        (_AHEAD, _I64, _I64, _F64_2, _F64_2, _I16_2, _TUP5, _I64_1, _B, _F64_1),
        (_AHEAD, _I64, _I64, _F64_2, _F64_2, _I16_2, _TUP4, _I64_1, _B, _F64_1),
        (_AHEAD, _I64, _I64, _F64_2, _F64_2, _I16_2, _TUP4, _I64_1, _T, _F64_1),
    ),
    'refinement.acceptance._g_at': (
        (_CHAIN, _I64, _I64, _I64, _I16_2, _TUP3, _I64_1, _TUP6, _F64_3, _I64_1, _B, _T, _F64_1),
        (_CHAIN, _I64, _I64, _I64, _I16_2, _TUP3, _I64_1, _TUP6, _F64_3, _I64_1, _B, _B, _F64_1),
        (_CHAIN, _I64, _I64, _I64, _I16_2, _TUP5, _I64_1, _TUP8, _F64_3, _I64_1, _B, _T, _F64_1),
        (_CHAIN, _I64, _I64, _I64, _I16_2, _TUP5, _I64_1, _TUP8, _F64_3, _I64_1, _B, _B, _F64_1),
        (_CHAIN, _I64, _I64, _I64, _I16_2, _TUP4, _I64_1, _TUP7, _F64_3, _I64_1, _B, _B, _F64_1),
        (_CHAIN, _I64, _I64, _I64, _I16_2, _TUP4, _I64_1, _TUP7, _F64_3, _I64_1, _B, _T, _F64_1),
    ),
    'refinement.acceptance._relabel_chain': (
        (_CHAIN, _I64, _I64_1, _B),
    ),
    'refinement.acceptance._score_items': (
        (_I64, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64, _I64, _I16_2, _LST1, _TUP3, _I64_1, _TUP6, _F64_3, _F64_2, _I64_1, _B, _B, _F64_2, _F64_2, _CHAIN, _AHEAD, _F64_1, _LM1, _I64_2, _TUP1),
        (_I64, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64, _I64, _I16_2, _LST1, _TUP3, _I64_1, _TUP6, _F64_3, _F64_2, _I64_1, _B, _B, _F64_2, _F64_2, _CHAIN, _AHEAD, _F64_1, _I64, _I64_2, _TUP1),
        (_I64, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64, _I64, _I16_2, _LST1, _TUP5, _I64_1, _TUP8, _F64_3, _F64_2, _I64_1, _B, _B, _F64_2, _F64_2, _CHAIN, _AHEAD, _F64_1, _LM1, _I64_2, _TUP1),
        (_I64, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64, _I64, _I16_2, _LST1, _TUP5, _I64_1, _TUP8, _F64_3, _F64_2, _I64_1, _B, _B, _F64_2, _F64_2, _CHAIN, _AHEAD, _F64_1, _I64, _I64_2, _TUP1),
        (_I64, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64, _I64, _I16_2, _LST1, _TUP4, _I64_1, _TUP7, _F64_3, _F64_2, _I64_1, _B, _B, _F64_2, _F64_2, _CHAIN, _AHEAD, _F64_1, _LM1, _I64_2, _TUP1),
        (_I64, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64, _I64, _I16_2, _LST1, _TUP4, _I64_1, _TUP7, _F64_3, _F64_2, _I64_1, _B, _B, _F64_2, _F64_2, _CHAIN, _AHEAD, _F64_1, _I64, _I64_2, _TUP1),
    ),
    'refinement.acceptance._truncate_ahead': (
        (_AHEAD, _I64),
    ),
    'refinement.acceptance._uncredited_switches': (
        (_I16_2, _LST1, _TUP3, _I64_1, _I64, _I64, _I64, _I64, _I64_1, _I64, _F64_1, _F64_1, _I64, _F64_3, _F64_3, _TUP6, _F64_3, _I64_1, _B, _F64_2, _F64_2, _I64_1, _I64_1, _CHAIN, _AHEAD, _F64_1, _B),
        (_I16_2, _LST1, _TUP5, _I64_1, _I64, _I64, _I64, _I64, _I64_1, _I64, _F64_1, _F64_1, _I64, _F64_3, _F64_3, _TUP8, _F64_3, _I64_1, _B, _F64_2, _F64_2, _I64_1, _I64_1, _CHAIN, _AHEAD, _F64_1, _B),
        (_I16_2, _LST1, _TUP4, _I64_1, _I64, _I64, _I64, _I64, _I64_1, _I64, _F64_1, _F64_1, _I64, _F64_3, _F64_3, _TUP7, _F64_3, _I64_1, _B, _F64_2, _F64_2, _I64_1, _I64_1, _CHAIN, _AHEAD, _F64_1, _B),
    ),
    'refinement.acceptance.pass_chunk': (
        (_I16_2, _I64_2, _LST1, _TUP3, _I64_1, _I64, _I64, _I64, _F64_2, _F64_2, _F64_3, _F64_3, _TUP6, _F64_3, _F64_2, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _B, _B, _F64_1, _AHEAD, _CHAIN, _F64_3, _F64_3, _B, _F64, _B, _B, _TUP1),
        (_I16_2, _I64_2, _LST1, _TUP5, _I64_1, _I64, _I64, _I64, _F64_2, _F64_2, _F64_3, _F64_3, _TUP8, _F64_3, _F64_2, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _B, _B, _F64_1, _AHEAD, _CHAIN, _F64_3, _F64_3, _B, _F64, _B, _B, _TUP1),
        (_I16_2, _I64_2, _LST1, _TUP4, _I64_1, _I64, _I64, _I64, _F64_2, _F64_2, _F64_3, _F64_3, _TUP7, _F64_3, _F64_2, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _I64_1, _B, _B, _F64_1, _AHEAD, _CHAIN, _F64_3, _F64_3, _B, _F64, _B, _B, _TUP1),
    ),
    }
    return _ACCEPTANCE_SIGNATURES


def overloads_for(module: str, name: str) -> tuple[tuple, ...]:
    """The declared argument tuples of this importable numerical function."""
    full = module + "." + name
    if not full.startswith(_PREFIX):
        return ()
    key = full[len(_PREFIX):]
    found = _SIGNATURES.get(key)
    if found is not None:
        return found
    if key.startswith("refinement.acceptance."):
        return _acceptance_signatures().get(key, ())
    return ()
