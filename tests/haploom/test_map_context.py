"""Map input and neutral transmission must be independent of caller Decimal state."""

from decimal import Clamped, Inexact, InvalidOperation, Rounded, getcontext, localcontext
from math import exp

import pytest

from haploom.genetic_map import load_map
from haploom.transmission import transmission


def _state(ctx):
    return (ctx.prec, ctx.rounding, ctx.Emin, ctx.Emax, ctx.capitals, ctx.clamp,
            ctx.traps.copy(), ctx.flags.copy())


@pytest.mark.parametrize("trap", [False, True])
def test_covered_distance_and_neutral_transmission(tmp_path, trap):
    source = tmp_path / "knots.tsv"
    source.write_text("chromosome position_bp map_cm\n"
                      "chr1 1000000 10\nchr1 2000000 14\nchr1 4000000 14\n"
                      "chr1 6000000 14\nchr1 8000000 26\n")
    with localcontext() as caller:
        caller.prec = 1  # Rounding 26 - 14 to one significant digit loses 2 cM.
        caller.traps[Inexact] = caller.traps[Rounded] = trap
        caller.clear_flags()
        caller.flags[Clamped] = True
        before = _state(caller)
        projected = load_map(source, fallback_cm_per_mb=2.5).project("chr1", [1_000_000, 8_000_000])
        result = transmission([([0, 0], [1, 1])], projected.intervals_morgans, [[(1, 1), (1, 1)]], [1])
        # The covered rise is 16 cM. Neutral data leave the Poisson odd-count
        # probability unchanged. Tolerance absorbs roundoff well below a bp of rise.
        assert projected.fallback_bp.tolist() == [0]
        assert (projected.intervals_morgans[0], *result.change_probability) == pytest.approx(
            (0.16, (1 - exp(-0.32)) / 2), rel=1e-9, abs=1e-10
        )
        assert getcontext() is caller
        assert _state(caller) == before


@pytest.mark.parametrize("trap", [False, True])
def test_invalid_coordinate_preserves_caller_context(tmp_path, trap):
    source = tmp_path / "invalid.map"
    source.write_text("chr1 a 10 1000000\nchr1 b missing 8000000\n")
    with localcontext() as caller:
        caller.traps[InvalidOperation] = trap
        caller.clear_flags()
        caller.flags[Clamped] = True
        before = _state(caller)
        with pytest.raises(ValueError):
            load_map(source, fallback_cm_per_mb=2.5)
        assert getcontext() is caller
        assert _state(caller) == before
