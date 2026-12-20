"""Exercise the sparse fallback even when an independent-factor solution is available."""

import numpy as np

from haplotype_reconstruction.science.assembly.alleles import site_posterior as sp


def symmetric_ball(gl, obs, weights, cohort, cfg):
    """Run the symmetric search directly on well-conditioned feedback fixtures."""
    constants, unaries, couplings, use, guarded, any_guarded, count, mass, inside = sp._feedback_quadratics_and_guard(
        gl, obs, weights, cohort, cfg[sp.SETTING_HALF_BAND]
    )
    assert not any_guarded
    prior = np.zeros(len(mass))
    c0, u_pos, p_pos, scales = sp._empty_guard()
    e_norm = np.empty((0, 0))
    (
        b, core, _, flips, sizes, ll, lp, _, _, info, active, _,
        single, pair, val, cand_b, cand_vals, n_cands,
    ) = sp._compact_core_support_full(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, guarded, np.bool_(any_guarded),
        prior, mass, cfg, np.bool_(True), weights, e_norm,
    )
    assert int(info[sp.INFO_METHOD]) == sp.METHOD_CORE_BALL
    q, shell, boundary = sp._symmetric_ball_marginals(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, guarded, np.bool_(any_guarded),
        prior, b, core, active, flips, sizes, info[sp.INFO_RADIUS], ll, lp,
        single, pair, val, cand_b, cand_vals, n_cands, cfg, weights, e_norm,
    )
    return q, count, mass, shell, info, boundary, inside
