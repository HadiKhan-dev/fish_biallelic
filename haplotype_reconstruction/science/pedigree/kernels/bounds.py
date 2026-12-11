"""Kernel declarations for the M1 screen certificates (2S x S PRESERVE_BG backward envelope)."""

from numba import types


def _block_upper_sig(*, ro_proj: bool) -> tuple:
    i64_1 = types.Array(types.int64, 1, "C", readonly=False, aligned=True)
    f64_2 = types.Array(types.float64, 2, "C", readonly=False, aligned=True)
    f64_3 = types.Array(types.float64, 3, "C", readonly=False, aligned=True)
    f64_5 = types.Array(types.float64, 5, "C", readonly=False, aligned=True)
    p_f64_3 = types.Array(types.float64, 3, "C", readonly=ro_proj, aligned=True)
    p_i64_2 = types.Array(types.int64, 2, "C", readonly=ro_proj, aligned=True)
    p_i8_2 = types.Array(types.int8, 2, "C", readonly=ro_proj, aligned=True)
    p_f64_2 = types.Array(types.float64, 2, "C", readonly=ro_proj, aligned=True)
    return (
        i64_1,      # children
        types.int64,  # first
        types.int64,  # stop
        i64_1,      # refs
        f64_3,      # tv
        f64_3,      # mass
        f64_3,      # ref_mass
        f64_3,      # pi_lo
        f64_3,      # pi_hi
        f64_2,      # pi_tv
        f64_2,      # pi_mass
        f64_2,      # pi_ref_mass
        f64_2,      # p01_min
        f64_2,      # p01_max
        f64_2,      # p10_min
        f64_2,      # p10_max
        f64_2,      # null_diag
        f64_2,      # null_off
        f64_3,      # null_frequency
        p_f64_3,    # pi
        p_f64_3,    # stay
        p_f64_3,    # alpha
        p_f64_3,    # beta
        p_f64_3,    # row_arm
        p_f64_3,    # column_arm
        p_i64_2,    # pivot
        p_i8_2,     # branch
        p_f64_2,    # excursion
        f64_5,      # scaled
        f64_2,      # scales
    )


OVERLOADS = {
    "certificates.block_upper": (
        _block_upper_sig(ro_proj=False),
        _block_upper_sig(ro_proj=True),
    ),
    "certificates.dense_bridges": (
        (
            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int8, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
        ),
    ),
    "certificates.global_common_logs": (
        (
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=False, aligned=True),
            types.Array(types.float64, 3, "C", readonly=True, aligned=True),
            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.int64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int64, 2, "C", readonly=False, aligned=True),
            types.float64,
        ),
        (
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 2, "C", readonly=True, aligned=True),
            types.Array(types.float64, 3, "C", readonly=True, aligned=True),
            types.Array(types.float64, 3, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.int64, 2, "C", readonly=False, aligned=True),
            types.Array(types.int64, 2, "C", readonly=False, aligned=True),
            types.float64,
        ),
    ),
    "certificates.scale_common": (
        (
            types.Array(types.float64, 5, "C", readonly=False, aligned=True),
        ),
    ),
    "certificates.vector_bridge": (
        (
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.Array(types.float64, 1, "C", readonly=False, aligned=True),
            types.int64,
            types.int8,
            types.float64,
        ),
    ),
}
