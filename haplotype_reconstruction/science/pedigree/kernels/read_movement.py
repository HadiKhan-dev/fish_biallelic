"""Kernel declarations for founder-state movement across read classes (with 2-state parent failure)."""

from numba import types


def _sig(child, first_parent, second_parent, mode, *, ro_proj=False, ro_null=False):
    f64_1 = types.Array(types.float64, 1, "C", readonly=False, aligned=True)
    f64_2 = types.Array(types.float64, 2, "C", readonly=False, aligned=True)
    f64_4 = types.Array(types.float64, 4, "C", readonly=False, aligned=True)
    proj_f64_3 = types.Array(types.float64, 3, "C", readonly=ro_proj, aligned=True)
    proj_f64_2 = types.Array(types.float64, 2, "C", readonly=ro_proj, aligned=True)
    proj_i64_2 = types.Array(types.int64, 2, "C", readonly=ro_proj, aligned=True)
    proj_i8_2 = types.Array(types.int8, 2, "C", readonly=ro_proj, aligned=True)
    null_f64_2 = types.Array(types.float64, 2, "C", readonly=ro_null, aligned=True)
    null_f64_3 = types.Array(types.float64, 3, "C", readonly=ro_null, aligned=True)
    return (
        f64_4,
        types.int64,
        f64_2,
        f64_2,
        child,
        first_parent,
        second_parent,
        mode,
        types.int64,
        proj_f64_3,
        proj_f64_3,
        proj_f64_3,
        proj_f64_3,
        proj_f64_3,
        proj_f64_3,
        proj_i64_2,
        proj_f64_2,
        proj_i8_2,
        null_f64_2,
        null_f64_2,
        null_f64_3,
        proj_f64_2,
        proj_f64_2,
        f64_1,
        f64_1,
    )


OVERLOADS = {
    "read_forward.advance_classes": tuple(dict.fromkeys((
        _sig(types.uint64, types.literal(0), types.literal(0), types.literal(0)),
        _sig(types.int64, types.literal(0), types.literal(0), types.literal(0)),
        _sig(types.int64, types.int64, types.int64, types.int64),
        _sig(types.int64, types.int64, types.literal(0), types.literal(1)),
        _sig(types.int64, types.int64, types.int64, types.literal(2)),
        _sig(types.int64, types.int64, types.int64, types.int64, ro_proj=True, ro_null=True),
        _sig(types.int64, types.int64, types.literal(0), types.literal(1), ro_proj=True, ro_null=False),
    ))),
}
