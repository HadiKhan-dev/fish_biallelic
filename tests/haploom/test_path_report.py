"""Public projections preserve the fitted decisions and the released axes."""

import csv
import json
import weakref

import numpy as np

from haploom import chromosome, path_report, path_search, path_store


def _component(start, margin, *, unresolved=False, ambiguous=False, omissions=0):
    indices = start + np.array([0, 2, 4, 5])
    calls = np.array([[1, 0, -1, 0], [-1, 1, 0, 1]], np.int8)
    alt = np.where(calls < 0, .64, .03 + .94*calls)
    paths = np.array([[0, 1], [1, 0]])
    p = np.array([.4, .6])
    # A disqualified higher-scoring competitor is retained as evidence
    # of the rejected proposal. Only the eligible margin defines a tie.
    rivals = [chromosome.Alternative(paths[:1], np.array([1.]), 19.)]
    if margin is not None:
        rivals.append(chromosome.Alternative(paths[:, ::-1], p, 11.-margin))
    history = (
        dict(operation="initial", count=2, score=7., accepted=True),
        dict(operation="suffix", count=2, score=9., accepted=True, cut=1, rows=(0, 1)),
        dict(operation="count", count=1, score=19., accepted=False, dropped=[1], direct=-np.inf),
        # The final selected score includes a subsequent ownership adjustment.
        dict(operation="decision", score=11., margin=margin, count_ambiguous=ambiguous,
             omissions=omissions, unresolved=unresolved),
    )
    return chromosome.Component(
        indices=indices, blocks=np.array([0, 1]), starts=np.array([0, 2]), paths=paths, frequency=p,
        calls=calls, alt_probability=alt, withheld=(calls < 0).astype(np.uint8), breaks=(int(indices[2]),),
        alternatives=tuple(rivals), history=history, verified=not unresolved, identity_flags=((1, int(indices[2])),))


def _table(folder, label):
    with (folder / f"assembly_{label}.tsv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, dialect="excel-tab"))


def _close(actual, expected):
    # Allow different reduction orders when summarizing margins.
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10, equal_nan=False)


def test_partial_status_reserves_trace_before_decoding(tmp_path, monkeypatch):
    from dataclasses import replace
    from haploom import records

    # A single component can have many unresolved cuts, even when
    # all arrays fit comfortably. Charge its history on both readers.
    path = tmp_path / "traces" / "assembled"
    small = _component(0, 2.)
    rows = tuple(dict(kind="tie", rows=(0, 1), first=i, last=i, gap=0.) for i in range(500))
    large = replace(_component(8, 2.), history=(*small.history[:-1], dict(operation="identity", intervals=rows),
                                    small.history[-1]))
    with path_store.writing(path, "trial") as writer:
        writer.append(small)
        first = writer.snapshot
        writer.append(large)
        saved = writer.snapshot
    assert saved.arrays == 2*first.arrays
    assert saved.index_bytes > 2*first.index_bytes
    assert saved.decoded_bytes == saved.index_bytes + saved.arrays
    original = records._checked
    sizes = []

    def read(fd, record):
        sizes.append(record[1])
        return original(fd, record)

    monkeypatch.setattr(records, "_checked", read)
    assert path_store.info(path, "trial") == saved
    assert max(sizes) < 256
    with path_store.writing(path, "trial") as writer:
        assert max(sizes) < 256
        replay = writer.components
        assert max(sizes) > 10_000
        assert replay[1].history[-2]["intervals"] == rows
        writer.finish(chromosome.release(replay))
    reopened = path_store.info(path, "trial")
    assert reopened.complete and reopened.decoded_bytes == saved.decoded_bytes
    assert path_store.flags(path, "trial") == ((0, 1, 4), (1, 1, 12))


def test_reopened_contig_release_uses_retained_coordinates_and_keeps_decisions(tmp_path):
    result = chromosome.release((_component(1, None, unresolved=True, omissions=2),))
    saved = tmp_path / "saved" / "assembled"
    with path_store.writing(saved, "fixture") as stream:
        stream.append(result.components[0])
        stream.finish(result)
    assert path_store.flags(saved, "fixture") == ((0, 1, 5),)
    result = path_store.read(saved, "fixture")
    contig = "odd/name"
    positions = np.array([50, 55, 65, 70, 75, 220, 310])
    folder = tmp_path / "report"
    files = path_report.write_tables(folder, [(contig, result)], positions_bp=lambda _: positions)
    assert set(files) == {p.name for p in folder.iterdir()}
    summary = json.loads((folder/"assembly_summary.json").read_text())
    row, = summary["contigs"]
    assert row["contig"] == contig and row["components"] == 1 and row["segments"] == 2
    assert row["sites"] == 4 and row["withheld_alleles"] == 2 and row["called_alleles"] == 6
    assert row["identity_flags"] == 1 and row["breaks"] == 1
    assert row["ties"]["unresolved"] == 1 and row["ties"]["omissions"] == 2
    assert row["ties"]["margin_nats"]["median"] is None
    counts, = _table(folder, "counts")
    assert counts["selected_k"] == "2" and counts["margin_nats"] == ""
    _close(float(counts["score"]), 11.)
    assert counts["inside_tie"] == "0" and counts["alternatives"] == "1"
    events = _table(folder, "search")
    assert [x["operation"] for x in events] == ["initial", "suffix", "count", "decision"]
    assert json.loads(events[1]["details"])["rows"] == [0, 1]
    assert events[2]["accepted"] == "0" and json.loads(events[2]["details"])["direct"] is None
    first, last = _table(folder, "segments")
    assert (first["first_bp"], first["last_bp"], first["sites"]) == ("55", "70", "2")
    assert (last["first_index"], last["last_index"], last["sites"]) == ("5", "6", "2")
    cut, = _table(folder, "breaks")
    flag, = _table(folder, "identity_flags")
    assert cut["position_bp"] == flag["first_bp"] == "220"
    assert cut["retained_index"] == flag["first_index"] == "5" and flag["founder"] == "1"
    rival, = json.loads((folder/"assembly_alternatives.json").read_text())
    assert rival["contig"] == contig and rival["component"] == rival["alternative"] == 0
    assert rival["paths"] == [[0, 1]]
    with np.load(folder/row["archive"], allow_pickle=False) as archive:
        assert str(archive["contig"]) == contig
        np.testing.assert_array_equal(archive["positions_bp"], positions)
        c, = result.components
        np.testing.assert_array_equal(archive["component_0_indices"], c.indices)
        np.testing.assert_array_equal(archive["component_0_calls"], c.calls)
        np.testing.assert_array_equal(archive["component_0_withheld"], c.withheld)
        _close(archive["component_0_alt_probability"], c.alt_probability)
        np.testing.assert_array_equal(archive["component_0_paths"], c.paths)
        np.testing.assert_array_equal(archive["segment_1_indices"], [5, 6])
        np.testing.assert_array_equal(archive["segment_1_calls"], c.calls[:, 2:])


def test_one_pass_order_and_pooled_numeric_ties_are_not_count_ambiguity(tmp_path):
    band = path_search._SCORE_TOLERANCE
    # The tolerance is the producer's actual band. A stored boundary
    # belongs to the tie. The signed donor comparison can be negative.
    a = chromosome.release((_component(0, -band, unresolved=True, ambiguous=True),
                            _component(6, 2.), _component(12, 6.)))
    b = chromosome.release((_component(0, -3.), _component(6, None, ambiguous=True, omissions=3)))
    names = path_report.write_tables(tmp_path, iter([("z", a), ("a", b)]), include_haplotypes=False)
    assert not any(name.endswith(".npz") for name in names)
    rows = _table(tmp_path, "counts")
    assert [r["inside_tie"] for r in rows] == ["1", "0", "0", "0", "0"]
    assert [r["count_ambiguous"] for r in rows] == ["1", "0", "0", "0", "1"]
    assert _table(tmp_path, "segments")[0]["first_bp"] == ""
    summary = json.loads((tmp_path/"assembly_summary.json").read_text())
    assert [r["contig"] for r in summary["contigs"]] == ["z", "a"]
    assert all(r["archive"] is None for r in summary["contigs"])
    total = summary["totals"]
    assert total["components"] == 5 and total["alternatives"] == 9 and total["count_ambiguous"] == 2
    ties = total["ties"]
    assert ties["decisions"] == 5 and ties["inside_tie"] == 1
    assert ties["omissions"] == 3 and ties["unresolved"] == 1
    assert ties["margin_nats"]["finite"] == 4 and ties["margin_nats"]["below_one"] == 2
    _close(ties["margin_nats"]["median"], (2.-band)/2)


def test_chromosome_lifetime_and_empty_release(tmp_path):
    prior = []

    def inputs():
        result = chromosome.release((_component(0, 4.),))
        prior.append(weakref.ref(result.components[0].calls))
        yield "first", result
        del result
        assert all(ref() is None for ref in prior)
        yield "empty", chromosome.release(())

    def axis(name):
        bp = np.arange(1, 7) if name == "first" else np.empty(0, np.int64)
        prior.append(weakref.ref(bp))
        return bp

    path_report.write_tables(tmp_path, inputs(), positions_bp=axis)
    empty = json.loads((tmp_path/"assembly_summary.json").read_text())["contigs"][1]
    assert empty["contig"] == "empty" and empty["components"] == empty["segments"] == 0
    assert empty["ties"]["decisions"] == 0
    assert empty["ties"]["margin_nats"]["minimum"] is None
    with np.load(tmp_path/empty["archive"], allow_pickle=False) as archive:
        assert int(archive["n_components"]) == int(archive["n_segments"]) == 0
