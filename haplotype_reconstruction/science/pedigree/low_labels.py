"""Label the low-material regime's final release views (DESIGN_4154 A4, DESIGN_417 G10)."""

from dataclasses import replace


def label_views(views, released):
    changes = {}

    def evidence(row):
        child = row.sample
        count = bool(released.count_release.released[child]) and released.calls.state[child] >= 0
        # Label every low-material row, including unresolved samples, as in the standard regime.
        return "low_material_exclusion" if count else "low_material_resampling"
    for table in ("tier_b_relationships", "tier_b_partial_relationships"):
        changes[table] = tuple(replace(row, release_evidence=evidence(row))
                               for row in getattr(views, table))
    for table in ("tier_b_candidate_sets", "parent_state_calls", "diagnostics", "call_explanations"):
        changes[table] = tuple(replace(row, tier_b_release_evidence=evidence(row))
                               for row in getattr(views, table))
    return replace(views, **changes)
