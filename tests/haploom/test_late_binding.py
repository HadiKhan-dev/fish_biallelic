"""A late committed discovery header changes the reader's mandatory size."""

from contextlib import contextmanager

import numpy as np
import pytest

from haploom import family_stage, local_stage, local_store, quality_stage, runs
from tests.haploom.test_measurement_axis import _study


@pytest.mark.parametrize("peer", [False, True])
def test_late_binding_reprices_changed_reader_only(tmp_path, monkeypatch, peer):
    x = np.zeros((8, 32, 2), np.int32)
    x[:4, :, 0] = np.arange(5, 9)[:, None]
    x[4:, :, 1] = np.arange(5, 9)[:, None]
    config, root, node = _study(tmp_path, x, x[:, ::-1])
    runs.run(config, output=root, stop_after="relatedness", outlier_rate=.001, budget=node)
    home = runs._location(root)
    with quality_stage.assessment(root, "chr0", budget=node) as (fit, _):
        spans = local_stage.partition(fit.intervals_morgans, fit.discovery, fit.information)
    assert len(spans)
    start = local_stage._operators
    admitted = []

    @contextmanager
    def interleave(*args, **kwargs):
        with start(*args, **kwargs) as operation:
            admitted.append(len(args[4]))
            if peer and len(admitted) == 1:
                state = runs._state(home)
                state["code"]["discovery"] = runs._code(local_stage._MODULES)
                family = family_stage.binding(home, state, "discovery")
                product = local_stage._path(home, state, "chr0")/"panels"
                product.parent.mkdir(exist_ok=True)
                key = local_stage._key(state, "chr0", family)
                with runs._exclusive(product.parent), local_store.panel_progress(product, key, spans):
                    pass
            yield operation

    monkeypatch.setattr(local_stage, "_operators", interleave)
    first = runs.run(root, budget=node, stop_after="discovery")
    assert admitted == ([2*len(spans), len(spans)] if peer else [2*len(spans)])
    assert all(r["blocks"] == len(spans) for r in first["discovery"].values())
    again = runs.run(root, budget=node, stop_after="discovery")
    assert all(r["reused"] for r in again["discovery"].values())
    assert node.snapshot().reserved_bytes == node.resident_bytes and node.snapshot().cpus == 0
