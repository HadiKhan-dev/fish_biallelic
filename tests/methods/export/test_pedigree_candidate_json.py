"""The cell-item stream must preserve JSON escaping, slot order and empty configurations."""

import csv
import io
import json
from dataclasses import replace

import pytest

from haplotype_reconstruction.core.columns import column_name
from haplotype_reconstruction.outputs.reports import pedigree
from tests.methods.pedigree_pd._builders import published_budget


@pytest.mark.method_unit("ou15")
def test_pedigree_candidate_json_matches_independent_cell_encoding(tmp_path):
    product = published_budget(second=(2, 0))
    names = ("é,東京", 'b"quote\nline', "path\\id\t", "carriage\r\nreturn", "family 🐟")
    product = replace(product, sample_ids=names, edges=replace(product.edges, sample_ids=names))
    order = tuple(reversed(names))
    expected = pedigree.render(product.views, names)["candidate_sets"]
    # An explicit zero-parent call has one empty configuration. An unresolved
    # sample has none. Missing parent indices must never add the final sample.
    assert expected.at[0, "ConfigurationCandidates"] == ((),)
    assert expected.at[1, "ConfigurationCandidates"] == ()
    assert expected.at[1, "Parent1Candidates"] == expected.at[1, "Parent2Candidates"] == ()
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(pedigree.CELL_ITEM_COLUMNS)
    for column in pedigree.COLLECTION_COLUMNS["candidate_sets"]:
        for row in reversed(range(len(names))):
            for ordinal, item in enumerate(expected.at[row, column]):
                writer.writerow(("candidate_sets", names[row], None, None, column_name(column),
                                 ordinal, json.dumps(item, sort_keys=True)))
    paths = {p.name: p for p in pedigree.write_pedigree(tmp_path, product, order)}
    # Exact byte equality checks the public CSV/JSON representation, including separators.
    assert paths["cell_items.csv"].read_bytes() == stream.getvalue().encode()
    with paths["candidate_sets.csv"].open(newline="") as handle:
        records = list(csv.DictReader(handle))
    assert tuple(row["sample"] for row in records) == order
    for column in pedigree.COLLECTION_COLUMNS["candidate_sets"]:
        assert [int(row[column_name(column)]) for row in records] == [
            len(values) for values in reversed(expected[column].tolist())
        ]
