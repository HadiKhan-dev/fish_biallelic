"""Observed layouts on the calibrated panel decision and its fitted arrays."""

from numba import types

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
    "cluster.describe": (
        (
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.int64,
        ),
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
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
        ),
    ),
    "decide.assessment": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.float64,
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
            types.Tuple(
                (
                    types.Tuple(
                        (
                            types.float64,
                            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
                            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
                            types.Array(types.float64, 4, "C", readonly=False, aligned=True),
                        )
                    ),
                    types.float64,
                    types.Array(types.float64, 3, "C", readonly=False, aligned=True),
                    types.Tuple(
                        (
                            types.float64,
                            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
                            types.float64,
                            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
                            types.float64,
                            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
                        )
                    ),
                )
            ),
        ),
    ),
    "decide.decide": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.float64,
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
            types.Tuple(
                (
                    types.Tuple(
                        (
                            types.float64,
                            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
                            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
                            types.Array(types.float64, 4, "C", readonly=False, aligned=True),
                        )
                    ),
                    types.float64,
                    types.Array(types.float64, 3, "C", readonly=False, aligned=True),
                    types.Tuple(
                        (
                            types.float64,
                            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
                            types.float64,
                            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
                            types.float64,
                            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
                        )
                    ),
                )
            ),
        ),
    ),
    "directional.absence": (
        (
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.float64,
            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
        ),
    ),
    "directional.error_rates": (
        (
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
        ),
    ),
    "directional.observations": ((types.Array(types.int16, 3, "C", readonly=False, aligned=True),),),
    "directional.observe": (
        (
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
        ),
    ),
    "directional.predict_one": (
        (
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.float64,
            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
        ),
    ),
    "individual.descriptors": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.float64,
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
        ),
    ),
    "lineage.context": (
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
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.float64,
        ),
    ),
    "pair_model.pair_evidence": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.float64,
            types.float64,
            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
        ),
    ),
    "panel.observed": (
        (
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
        ),
    ),
    "panel.popcount": ((types.uint64,),),
    "panel.scan": (
        (
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
        ),
    ),
    "postgraph.assemble": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.float64,
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.int32, 1, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
            types.Tuple(
                (
                    types.float64,
                    types.Array(types.float64, 3, "C", readonly=False, aligned=True),
                    types.float64,
                    types.Array(types.float64, 3, "C", readonly=False, aligned=True),
                    types.float64,
                    types.Array(types.float64, 3, "C", readonly=False, aligned=True),
                )
            ),
        ),
    ),
    "postgraph.linkscore": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.float64,
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.float64,
            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
        ),
    ),
    "propose.evaluate": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.float64,
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Tuple(
                (
                    types.float64,
                    types.Array(types.float64, 3, "C", readonly=False, aligned=True),
                    types.Array(types.float64, 1, "C", readonly=False, aligned=True),
                    types.Array(types.float64, 4, "C", readonly=False, aligned=True),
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
    "second.feasible": (
        (
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.int64,
            types.Array(types.bool, 1, "C", readonly=False, aligned=True),
        ),
    ),
    "second.profile": (
        (
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.int64,
            types.int32,
        ),
    ),
    "second.propose": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.int32, 1, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
        ),
    ),
    "second.release": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.int32, 1, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
        ),
    ),
    "secondary.nonpair": (
        (
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 3, "C", readonly=False, aligned=True),
            types.int64,
            types.int64,
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.float64,
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.bool, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 1, "A", readonly=False, aligned=True),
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
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
        ),
    ),
    "single.evidence": (
        (
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.float64,
            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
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
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int32, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.float64,
        ),
    ),
    "strength.ranks": ((types.Array(types.float64, 2, "A", readonly=False, aligned=True),),),
    "strength.strength": (
        (
            types.Array(types.float64, 1, "A", readonly=False, aligned=True),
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
