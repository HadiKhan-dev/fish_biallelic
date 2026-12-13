"""Observed layouts on the calibrated panel decision and its fitted arrays."""

from numba import types

_F1 = types.Array(types.float64, 1, "C", readonly=False, aligned=True)
_F2 = types.Array(types.float64, 2, "C", readonly=False, aligned=True)
_F3 = types.Array(types.float64, 3, "C", readonly=False, aligned=True)
_F4 = types.Array(types.float64, 4, "C", readonly=False, aligned=True)
_I16_3 = types.Array(types.int16, 3, "C", readonly=False, aligned=True)
_I32_1 = types.Array(types.int32, 1, "C", readonly=False, aligned=True)
_I32_2 = types.Array(types.int32, 2, "C", readonly=False, aligned=True)
_I32_3 = types.Array(types.int32, 3, "C", readonly=False, aligned=True)
_I64_1 = types.Array(types.int64, 1, "C", readonly=False, aligned=True)
_B1 = types.Array(types.bool, 1, "C", readonly=False, aligned=True)
_B2 = types.Array(types.bool, 2, "C", readonly=False, aligned=True)
_PATHS_TUPLE = types.UniTuple(_F1, 5)
_EXPOSURE_TUPLE = types.Tuple((types.float64, types.float64, types.float64, _F1))
_EXTRAS_TUPLE = types.Tuple((types.float64, _F3, types.float64, _F3, types.float64, _F3))
_MODEL_TUPLE = types.Tuple((types.Tuple((types.float64, _F3, _F1, _F4)), types.float64, _F3, _EXTRAS_TUPLE))
_DECIDE_SHARED = types.Tuple((_PATHS_TUPLE, _F2, _F2, _EXPOSURE_TUPLE))
_LINKSCORE_SHARED = types.Tuple((_PATHS_TUPLE, _F2, _F2, _B1, _I64_1))
_ASSEMBLE_SHARED = types.Tuple((_PATHS_TUPLE, _F2, _F2, _F2, _B1, _I64_1))

OVERLOADS = {
    "absence.evidence0": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
        ),
    ),
    "absence.rank0": ((types.Array(types.float64, 1, "C", readonly=False, aligned=True),),),
    "ancestry.discount": ((types.Array(types.float64, 1, "C", readonly=False, aligned=True),),),
    "ancestry.paths": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
        ),
    ),
    "ancestry.threat": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.int64,
        ),
    ),
    "cluster._describe_core": ((_I32_3, _F2, _I32_2, types.int64, types.int64),),
    "cluster.describe": tuple(
        (_I32_3, _I16_3, _I64_1, _I32_2, types.int64, sig_type)
        for sig_type in (types.Omitted(None), types.none, _F2)
    ),
    "cluster.signatures": (
        (
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
        ),
    ),
    "competition.exposure": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
        ),
    ),
    "competition.withhold": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 1, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.float64,
            types.Tuple(
                (
                    types.float64,
                    types.float64,
                    types.float64,
                    types.Array(types.float64, 1, "C", readonly=False, aligned=True),
                )
            ),
        ),
    ),
    "complement.spread": (
        (
            _I16_3,
            _I64_1,
            types.int64,
            types.int64,
            _I32_2,
        ),
    ),
    "decide._single_scores": ((_F2, types.float64, _F3, _I16_3, _I64_1, _F2, types.int64, types.int64, _I32_2),),
    "decide._assessment_core": (
        (
            _F2,
            _I32_2,
            _I32_3,
            types.int64,
            types.int64,
            _F1,
            _F1,
            _F2,
            _I16_3,
            _I64_1,
            _F3,
            _MODEL_TUPLE,
            _PATHS_TUPLE,
            _F2,
            _F2,
            _EXPOSURE_TUPLE,
        ),
    ),
    "decide.assessment": tuple(
        (
            _F2,
            _I32_2,
            _I32_3,
            types.int64,
            types.int64,
            _F1,
            _F1,
            _F2,
            _I16_3,
            _I64_1,
            _F3,
            _MODEL_TUPLE,
            shared_type,
        )
        for shared_type in (types.Omitted(None), types.none, _DECIDE_SHARED)
    ),
    "decide.decide": tuple(
        (
            _F2,
            _I32_2,
            _I32_3,
            types.int64,
            types.int64,
            _F1,
            _F1,
            _F2,
            _I16_3,
            _I64_1,
            _F3,
            _MODEL_TUPLE,
            shared_type,
        )
        for shared_type in (types.Omitted(None), types.none, _DECIDE_SHARED)
    ),
    "directional._absence_core": ((_I32_3, _I16_3, _I64_1, _I32_2, types.float64, _F3, _F2),),
    "directional.absence": tuple(
        (_I32_3, _I16_3, _I64_1, _I32_2, types.float64, _F3, rates_type)
        for rates_type in (types.Omitted(None), types.none, _F2)
    ),
    "directional.error_rates": ((_I16_3, _I64_1),),
    "directional.observations": ((_I16_3,),),
    "directional._observe_into": ((_I32_3, _I16_3, _I64_1, _F2, _I32_2, _F1, types.int64, types.int64, _F1),),
    "directional.observe": ((_I32_3, _I16_3, _I64_1, _F2, _I32_2, _F1, types.int64, types.int64),),
    "directional.predict_one": (
        (
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.float64,
            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
        ),
    ),
    "individual.descriptors": (
        (
            _F2,
            _I32_2,
            _I32_3,
            types.int64,
            types.int64,
            _F1,
            _F1,
            _I16_3,
            _I64_1,
            _F2,
            _F2,
            _I32_2,
        ),
    ),
    "lineage.exposure_from_tables": ((_F2, _I32_2, _I32_3, types.int64, _PATHS_TUPLE, _F2, _F2),),
    "lineage.context": tuple(
        (_F2, _I32_2, _I32_3, types.int64, types.int64, _F1, _F2, _F2, ps_type)
        for ps_type in (types.Omitted(None), types.none, _PATHS_TUPLE)
    ),
    "lineage.paths": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
        ),
    ),
    "occupancy.occupancy": (
        (
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
        ),
    ),
    "pair_features.pairview": (
        (
            _F2,
            _I32_2,
            _I32_3,
            types.int64,
            types.int64,
            _F1,
            _F1,
        ),
    ),
    "pair_model.pair_evidence": (
        (
            _F2,
            _I32_2,
            _I32_3,
            types.int64,
            types.int64,
            _F1,
            _F1,
            types.float64,
            _F3,
        ),
    ),
    "panel.observed": tuple(
        (
            _I32_2,
            _I32_3,
            _F1,
            _F1,
            _F2,
            _F1,
            _F1,
            types.int64,
            types.int64,
            cov_type,
        )
        for cov_type in (types.Omitted(None), types.none, _F1)
    ),
    "panel.popcount": ((types.uint64,),),
    "panel.scan": (
        (
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
        ),
    ),
    "postgraph._descriptors_cached": (
        (
            _F2,
            _I32_2,
            _I32_3,
            types.int64,
            types.int64,
            _F1,
            _F1,
            _I16_3,
            _I64_1,
            _F2,
            _F2,
            _I32_2,
            _PATHS_TUPLE,
            _F2,
            _B1,
            _I64_1,
        ),
    ),
    "postgraph._linkscore_core": (
        (
            _F2,
            _I32_2,
            _I32_3,
            types.int64,
            types.int64,
            _F1,
            _F1,
            _I16_3,
            _I64_1,
            _F2,
            _F2,
            _I32_2,
            types.float64,
            _F3,
            _PATHS_TUPLE,
            _F2,
            _F2,
            _B1,
            _I64_1,
        ),
    ),
    "postgraph._assemble_core": (
        (
            _F2,
            _I32_2,
            _I32_3,
            types.int64,
            types.int64,
            _F1,
            _F1,
            _F2,
            _I16_3,
            _I64_1,
            _I32_1,
            _I32_2,
            _F2,
            _F2,
            _F3,
            _EXTRAS_TUPLE,
            _PATHS_TUPLE,
            _F2,
            _F2,
            _F2,
            _B1,
            _I64_1,
        ),
    ),
    "postgraph.assemble": tuple(
        (
            _F2,
            _I32_2,
            _I32_3,
            types.int64,
            types.int64,
            _F1,
            _F1,
            _F2,
            _I16_3,
            _I64_1,
            _I32_1,
            _I32_2,
            _F2,
            _F2,
            _F3,
            _EXTRAS_TUPLE,
            shared_type,
        )
        for shared_type in (types.Omitted(None), types.none, _ASSEMBLE_SHARED)
    ),
    "postgraph.linkscore": tuple(
        (
            _F2,
            _I32_2,
            _I32_3,
            types.int64,
            types.int64,
            _F1,
            _F1,
            _I16_3,
            _I64_1,
            _F2,
            _F2,
            _I32_2,
            types.float64,
            _F3,
            shared_type,
        )
        for shared_type in (types.Omitted(None), types.none, _LINKSCORE_SHARED)
    ),
    "propose.evaluate": (
        (
            _F2,
            _I32_2,
            _I32_3,
            types.int64,
            types.int64,
            _F1,
            _F1,
            _F2,
            _I16_3,
            _I64_1,
            _F2,
            types.Tuple(
                (
                    types.float64,
                    _F3,
                    _F1,
                    _F4,
                )
            ),
        ),
    ),
    "propose.predictors": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.int64,
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
        ),
    ),
    "resolution.boundaries": (
        (
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
        ),
    ),
    "risk.estimate": (
        (
            types.Array(types.float64, 1, "A", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
        ),
        (
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
        ),
    ),
    "risk.loops": ((types.Array(types.int32, 2, "C", readonly=False, aligned=True),),),
    "second.feasible": ((_I32_2, types.int64, _B1),),
    "second._feasible_csr": ((_I32_1, _I32_1, types.int64, _B1),),
    "second.profile": ((_I16_3, _I64_1, types.int64, types.int32),),
    "second._profile_par": ((_I16_3, _I64_1, types.int64, types.int32),),
    "second._score_target": (
        (
            types.int64,
            types.int32,
            _I32_3,
            types.int64,
            types.int64,
            _I64_1,
            _I32_1,
            _I32_1,
            _F1,
            types.float64,
            types.float64,
            types.float64,
            types.float64,
            types.float64,
            _B2,
            _F1,
            _I64_1,
            _I64_1,
            _I64_1,
            _I64_1,
        ),
    ),
    "second._propose_batch_par": (
        (
            _I64_1,
            _I32_3,
            types.int64,
            _I16_3,
            _I64_1,
            _I32_2,
            _I64_1,
            _I32_1,
            _I32_1,
            _F1,
            types.float64,
            types.float64,
            types.float64,
            types.float64,
            types.float64,
            _B2,
            _F1,
        ),
    ),
    "second._propose_core": ((_I32_3, types.int64, _I16_3, _I64_1, _I32_1, _I32_2, _EXPOSURE_TUPLE),),
    "second.propose": tuple(
        (_F2, _I32_2, _I32_3, types.int64, types.int64, _I16_3, _I64_1, _I32_1, _I32_2, exp_type)
        for exp_type in (types.Omitted(None), types.none, _EXPOSURE_TUPLE)
    ),
    "second.release": tuple(
        (_F2, _I32_2, _I32_3, types.int64, types.int64, _I16_3, _I64_1, _I32_1, _I32_2, _F2, exp_type)
        for exp_type in (types.Omitted(None), types.none, _EXPOSURE_TUPLE)
    ),
    "secondary.nonpair": (
        (
            _F2,
            _I32_2,
            _I32_3,
            types.int64,
            types.int64,
            _F1,
            _F1,
            _F2,
            _I32_2,
            _B1,
            types.Array(types.float64, 1, "A", readonly=False, aligned=True),
        ),
        (
            _F2,
            _I32_2,
            _I32_3,
            types.int64,
            types.int64,
            _F1,
            _F1,
            _F2,
            _I32_2,
            _B1,
            _F1,
        ),
    ),
    "secondary_model.odds": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.bool, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 4, "C", readonly=False, aligned=True),
        ),
    ),
    "single.combine": (
        (
            types.float64,
            types.float64,
            types.int64,
            types.int64,
            types.int64,
            _F1,
        ),
    ),
    "single.evidence": (
        (
            _F1,
            types.int64,
            types.float64,
            _F3,
        ),
    ),
    "single_rank.rank": (
        (
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.int64,
            types.float64,
            types.float64,
            types.float64,
            types.float64,
        ),
    ),
    "strength.components": (
        (
            _F2,
            _I32_2,
            _F1,
            _F1,
        ),
    ),
    "strength.ranks": (
        (types.Array(types.float64, 2, "A", readonly=False, aligned=True),),
        (_F2,),
    ),
    "strength.strength": (
        (
            types.Array(types.float64, 1, "A", readonly=False, aligned=True),
            types.float64,
            types.float64,
        ),
        (
            _F1,
            types.float64,
            types.float64,
        ),
    ),
    "transmission.metrics": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
        ),
    ),
    "uncertainty.account_for_noise": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 1, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.float64,
        ),
    ),
    "whole.score": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
        ),
    ),
}
