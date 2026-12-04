"""Republishing a report family into a populated destination leaves only the current family's files."""

import json

from haplotype_reconstruction.interface import report_resume


def _writer(names):
    def write(directory):
        paths = []
        for name in names:
            path = directory / name
            path.write_text(name)
            paths.append(path)
        return paths

    return write


def test_republish_retires_files_the_new_family_no_longer_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(report_resume, "_identity", lambda code, options, inputs: "identity")
    reports = tmp_path / "pedigree"
    reports.mkdir()
    receipt = tmp_path / "receipts" / "pedigree.json"
    unrelated = reports / "notes.txt"
    unrelated.write_text("kept")

    old = _writer(["tier_a_relationships.csv", "tier_b_relationships.csv"])
    report_resume._publish(None, receipt, (), {}, (), old, (reports,), {})
    assert (reports / "tier_a_relationships.csv").is_file()

    new = _writer(["tier_b_relationships.csv"])
    report_resume._publish(None, receipt, (), {}, (), new, (reports,), {})

    assert not (reports / "tier_a_relationships.csv").exists()
    assert (reports / "tier_b_relationships.csv").is_file()
    assert unrelated.read_text() == "kept"  # a file the receipt never listed is not touched
    assert json.loads(receipt.read_text())["files"] == ["pedigree/tier_b_relationships.csv"]
