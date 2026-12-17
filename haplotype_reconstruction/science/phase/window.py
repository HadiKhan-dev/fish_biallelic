"""Whole-bin windows preserve phase orientation medians (FP22)."""

import numpy as np

from .parameters import SITE_WINDOW


def site_windows(site_bin, lo=0, hi=None, window=SITE_WINDOW):
    """Half-open site windows of at least ``window`` sites (but the last), extending the last site to the end of its
    bin."""
    hi = len(site_bin) if hi is None else hi
    while lo < hi:
        stop = min(hi, lo + window)
        if stop < hi:
            # Bound every search to the next window. Oversized bins consume as
            # many whole windows as they span, never a fresh chromosome scan.
            value = site_bin[stop - 1]
            while stop < hi and site_bin[stop] == value:
                end = min(hi, stop + window)
                stop += int(np.searchsorted(site_bin[stop:end], value, side="right"))
        yield lo, stop
        lo = stop


__all__ = ["site_windows"]
