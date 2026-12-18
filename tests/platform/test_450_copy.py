"""Copying a run up to a stage: the container copy, the record-to-stage rule and what one contig's copy holds."""

import numpy as np
import pytest

from haplotype_reconstruction.contracts.contigs import AnalysisContigs
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.interface import reuse
from haplotype_reconstruction.interface.cli import build_parser
from haplotype_reconstruction.stages import copying
from haplotype_reconstruction.stages.catalog import COPY_STAGES, STAGES
from haplotype_reconstruction.store.container import RecordInfo
from haplotype_reconstruction.store.copying import copied_bytes, copy_records, verified_records
from haplotype_reconstruction.store.store import CheckpointStore

CONTIGS = ("chr1", "chr2", "chr3")
NAMES = tuple(name for name, _ in COPY_STAGES)


def _info(key, seq):
    return RecordInfo(key, seq, 0, 1, 1, 0.0, "00" * 16, 1, 0, 0)


def _records(*keys):
    return [_info(key, seq) for seq, key in enumerate(keys, start=1)]


@pytest.fixture
def filled(tmp_path):
    file = CheckpointStore(tmp_path / "source").contig("chr1")
    file.put("a", dict(x=np.arange(5), name="old"))
    file.put_many([("b", dict(x=np.arange(300_000))), ("c", dict(text="kept")), ("d", [1, 2])])
    file.put("a", dict(x=np.arange(7), name="new"))
    return file


def test_a_container_copy_keeps_the_chosen_latest_records_unchanged(filled, tmp_path):
    records = [info for info in verified_records(filled) if info.key != "c"]
    target = CheckpointStore(tmp_path / "copy").contig("chr1")
    copy_records(filled, records, target.path)
    assert set(target.keys()) == {"a", "b", "d"}
    np.testing.assert_array_equal(target.get("a")["x"], np.arange(7))
    np.testing.assert_array_equal(target.get("b")["x"], np.arange(300_000))
    assert target.get("d") == [1, 2]
    copied = verified_records(target)
    assert [info.seq for info in copied] == [1, 2, 3]
    assert [(i.key, i.identity, i.written_utc) for i in copied] == [(i.key, i.identity, i.written_utc) for i in records]
    header = len(open(target.path, "rb").read()) - copied_bytes(records)
    assert 0 < header < 100  # only the container's own header is extra
    # an ordinary container: it takes new records, and the source is as it was
    target.put("e", dict(y=1))
    assert target.get("e") == dict(y=1) and not filled.has("e") and filled.get("c") == dict(text="kept")


def test_a_container_copy_ignores_an_unfinished_last_record_and_refuses_damage(filled, tmp_path):
    whole = open(filled.path, "rb").read()
    torn = CheckpointStore(tmp_path / "torn").contig("chr1")
    (tmp_path / "torn/contigs").mkdir()
    open(torn.path, "wb").write(whole[:-10])
    assert [info.key for info in verified_records(torn)] == ["a", "b", "c", "d"]
    assert torn.size() == len(whole) - 10  # read only: the torn tail is left for the next writer
    damaged = CheckpointStore(tmp_path / "damaged").contig("chr1")
    (tmp_path / "damaged/contigs").mkdir()
    at = filled.info("b").payload_offset + 100
    open(damaged.path, "wb").write(whole[:at] + bytes([whole[at] ^ 255]) + whole[at + 1 :])
    with pytest.raises(ValueError, match="CRC mismatch"):
        verified_records(damaged)


def test_a_container_copy_never_overwrites(filled, tmp_path):
    path = tmp_path / "copy.ckpt"
    path.write_bytes(b"x")
    with pytest.raises(FileExistsError):
        copy_records(filled, verified_records(filled), path)
    assert path.read_bytes() == b"x"


def test_every_graph_stage_belongs_to_one_copy_stage():
    listed = [stage for _, stages in COPY_STAGES for stage in stages]
    assert len(listed) == len(set(listed))
    assert set(listed) == set(STAGES) - {"export", "report"}


@pytest.mark.parametrize(
    ("key", "stage"),
    [
        ("simulation/reads", "init"),
        ("configuration/resolved", "init"),
        ("configuration/recombination", "recombination"),
        ("evidence/read_sharing", "evidence"),
        ("observation", "observation"),
        ("observation/fits", "observation_fits"),
        ("discovery/blocks/12", "discovery"),
        ("selection/memo/chr1:000003/l1", "selection"),
        ("local_selection/l2/assembly/l1/join", "selection"),
        ("assembly/l1/refined/00003", "assembly"),
        ("assembly/joins/0123", None),
        ("painting/calibration/reference/shard/0-12", "calibration"),
        ("painting/cache", "painting"),
        ("painting/contamination_cells", "contamination_cells"),
        ("painting/contamination", "contamination"),
        ("painting/refit_reference", "repaint"),
        ("founder_refit/miss_fit/chr1", "miss_fit"),
        ("founder_refit/summary", "refit"),
        ("complete/founder_refit", "refit"),
        ("outputs/export", "export"),
    ],
)
def test_record_keys_name_their_stage(key, stage):
    assert copying.record_stage(key) == stage


def test_an_unlisted_record_is_refused_rather_than_kept_or_dropped():
    for key in ("new_product/chr1", "complete/new", "identity/new"):
        with pytest.raises(InvariantError, match="belongs to no known stage"):
            copying.record_stage(key)


def _stages_of(kept, contig):
    return {stage for stage, scope in kept if scope == contig}


def test_copying_every_contig_keeps_exactly_the_stages_up_to_the_chosen_one():
    analysis = AnalysisContigs(CONTIGS)
    for position, name in enumerate(NAMES):
        kept = copying.kept_nodes(name, CONTIGS, analysis)
        expected = {stage for _, stages in COPY_STAGES[: position + 1] for stage in stages}
        # a divisor-fit node exists only while one fit is scattered
        assert {stage for stage, _ in kept} == expected - {"calibration_divisor_fit"}, name


def test_one_contig_brings_only_what_its_results_were_computed_from():
    analysis = AnalysisContigs(CONTIGS)

    def others(through, **options):
        kept = copying.kept_nodes(through, ["chr2"], analysis, **options)
        assert _stages_of(kept, "chr1") == _stages_of(kept, "chr3")
        return _stages_of(kept, "chr1"), _stages_of(kept, "chr2")

    assert others("init") == (set(), set())
    assert others("evidence") == (set(), {"evidence"})
    pilot = {"evidence", "observation_fits"}
    assert others("discovery") == (pilot, pilot | {"discovery"})
    assert others("assembly")[0] == pilot
    assert "discovery" in others("discovery", adopt_rate=True)[1]
    pooled, own = others("painting")  # the painting calibration pools every contig's final assembly
    assert {"assembly", "selection", "discovery"} <= pooled and not {"painting", "miss_profile"} & pooled
    assert {"painting", "miss_profile", "contamination_cells"} <= own
    pooled, own = others("refit")  # the refit's priors pool every contig's painting, not its refit
    assert {"painting", "refit_histogram"} <= pooled and not {"refit", "repaint"} & pooled
    assert others("pedigree")[0] >= {"refit", "repaint"}  # the pedigree pools every contig
    pooled, own = others("recombination")
    assert not {"phase", "recombination", "sites", "release"} & pooled
    assert {"phase", "recombination", "sites", "release"} <= own


def _select(through, selected, contig, analyses=None):
    held = _records(
        "input/payload", "evidence", "sites", "observation/fits", "complete/discovery",
        "assembly/joins/aa", f"selection/selected/{contig}/l1", f"selection/selected/{contig}/l2",
        "assembly/joins/bb", "assembly/final", "painting/calibration/read_setup", "complete/painting",
    )
    run = _records("layout", "manifest/run", "observation", "painting/read_detection/cc", "painting/calibration")
    return copying.select(through, selected, analyses or {"": AnalysisContigs(CONTIGS)}, run, {contig: held})


def test_shared_join_records_stay_with_the_assembly_that_wrote_them():
    def joins(through):
        return [i.key for i in _select(through, CONTIGS, "chr1").contigs["chr1"] if i.key.startswith("assembly/joins")]

    assert joins("discovery") == []
    assert joins("selection") == ["assembly/joins/aa"]
    assert joins("assembly") == ["assembly/joins/aa", "assembly/joins/bb"]


def test_unfinished_stages_and_reusable_packages_are_reported():
    plan = _select("painting", ["chr1"], "chr1")
    assert copying.unfinished("assembly", ["chr1"], plan) == {"run": "relatedness"}
    assert copying.unfinished("refit", ["chr1"], plan) == {"run": "relatedness", "chr1": "refit"}
    assert copying.reused_packages(_select("discovery", ["chr1"], "chr1")) == {
        "init", "evidence", "observation", "discovery"
    }
    # selection's context assemblies bind assembly code; contamination and repaint follow painting in its package
    assert "assembly" in copying.reused_packages(_select("selection", ["chr1"], "chr1"))
    assert {name: copying.divided_packages(name) for name in NAMES if copying.divided_packages(name)} == {
        "selection": ("assembly",), "painting": ("painting", "refit")
    }


def test_a_contig_selection_is_copied_by_its_own_dependencies():
    analysis = AnalysisContigs(CONTIGS, ("chr3",))
    namespace = analysis.namespace
    scoped = f"analysis/{namespace}/"
    records = {
        contig: _records("evidence", scoped + "complete/discovery", scoped + "assembly/final")
        for contig in CONTIGS
    }
    plan = copying.select(
        "painting", ["chr1"], {"": AnalysisContigs(CONTIGS), namespace: analysis}, [], records
    )
    keys = {contig: [info.key for info in chosen] for contig, chosen in plan.contigs.items()}
    assert keys["chr1"] == keys["chr2"] == ["evidence", scoped + "complete/discovery", scoped + "assembly/final"]
    assert keys["chr3"] == ["evidence"]  # outside the selection: only relatedness reads it


def test_the_copy_remembers_the_sources_of_the_stages_it_holds(tmp_path):
    source, target = tmp_path / "a", tmp_path / "b"
    reuse.record(source, ("init", "evidence", "phase"), ())
    digest = reuse.state(source)["stages"]["evidence"]
    assert reuse.copy_state(source, target, {"init", "evidence", "discovery"}) == {"init": digest, "evidence": digest}
    assert reuse.state(target)["stages"] == {"init": digest, "evidence": digest}
    assert (target / "code" / f"{digest}.zip").is_file()


def test_reusing_initialisation_covers_the_simulated_data(tmp_path, monkeypatch):
    from haplotype_reconstruction.store import identity

    pinned = {}
    monkeypatch.setattr(identity, "pin_stage_sources", pinned.update)
    reuse.record(tmp_path, ("init", "evidence"), ())
    ledger = reuse.state(tmp_path)["stages"]
    reuse._pin(tmp_path, ("init",), ledger)
    assert pinned["inputs"] is pinned["init"]
    pinned.clear()
    reuse._pin(tmp_path, ("evidence",), ledger)
    assert set(pinned) == {"evidence"}


def test_the_copy_has_the_run_settings_without_the_originals_paths_and_stop_point(tmp_path):
    from haplotype_reconstruction.interface.copy_run import _write_settings
    from haplotype_reconstruction.interface.settings.load import load_settings, write_settings

    source, destination, target = tmp_path / "run", tmp_path / "redo", tmp_path / ".redo.copying"
    user = tmp_path / "user.toml"
    user.write_text(
        'version = 4\npreset = "generic"\n'
        '[input]\nvcf = "reads.bcf"\ncontigs = ["c1", "c2"]\nsource_populations = 2\n'
        f'[run]\noutput = "{source}"\nstop_after = "painting"\n'
        f'[execution]\ncores = 1\nscratch = "{source / "scratch"}"\nreuse_records = ["all"]\n'
        "[painting]\nread_classes = 3\n"
    )
    original = load_settings(user, cwd=tmp_path, check_files=False)
    assert original.run.stop_after == "painting" and original.execution.reuse_records
    write_settings(original, source / "config.toml")
    target.mkdir()
    assert _write_settings(source, destination, target, ["c1", "c2"], ["c1", "c2"]) is None
    copied = load_settings(target / "config.toml", check_files=False)
    assert copied.run.output == destination and copied.run.stop_after == ""
    assert copied.execution.scratch is None and not copied.execution.reuse_records
    assert copied.input == original.input and copied.painting == original.painting


def test_the_copy_keeps_a_contig_selection_and_points_it_at_itself(tmp_path):
    import json

    from haplotype_reconstruction.interface.copy_run import _write_settings
    from haplotype_reconstruction.interface.settings.load import load_settings, write_settings

    source, destination, target = tmp_path / "run", tmp_path / "redo", tmp_path / ".redo.copying"
    user = tmp_path / "user.toml"
    user.write_text(
        'version = 4\npreset = "generic"\n'
        '[input]\nvcf = "reads.bcf"\ncontigs = ["c1", "c2"]\nsource_populations = 2\n'
        f'[run]\noutput = "{source}"\nexclude_contigs = ["c2"]\n[execution]\ncores = 1\n'
    )
    write_settings(load_settings(user, cwd=tmp_path, check_files=False), source / "config.toml")
    chosen = source / "analyses" / "abc"
    (chosen / "painting").mkdir(parents=True)  # a selection's folder holds its outputs and its contig list, no settings
    selection = dict(configured_contigs=["c1", "c2"], included_contigs=["c1"], excluded_contigs=["c2"])
    (chosen / "analysis_contigs.json").write_text(json.dumps(selection))
    (source / "analysis_selection.json").write_text(json.dumps(dict(selection, output_directory=str(chosen))))
    target.mkdir()
    assert _write_settings(source, destination, target, ["c1", "c2"], ["c1"]) == ["c1"]
    assert json.loads((target / "analyses/abc/analysis_contigs.json").read_text()) == selection
    active = json.loads((target / "analysis_selection.json").read_text())
    assert active == dict(selection, output_directory=str(destination / "analyses/abc"))
    assert not (target / "analyses/abc/painting").exists()  # outputs are recomputed, never copied
    assert load_settings(target / "config.toml", check_files=False).run.exclude_contigs == ("c2",)
    # A copy of a contig the selection leaves out analyses every contig: the selection has nothing of it.
    other = tmp_path / ".other.copying"
    other.mkdir()
    assert _write_settings(source, tmp_path / "other", other, ["c1", "c2"], ["c2"]) is None
    assert not (other / "analysis_selection.json").exists() and not (other / "analyses").exists()
    assert load_settings(other / "config.toml", check_files=False).run.exclude_contigs == ()
    # Without a published selection the settings' own exclusion decides in the same way.
    (source / "analysis_selection.json").unlink()
    third = tmp_path / ".third.copying"
    third.mkdir()
    assert _write_settings(source, tmp_path / "third", third, ["c1", "c2"], ["c1", "c2"]) == ["c1"]
    assert load_settings(third / "config.toml", check_files=False).run.exclude_contigs == ("c2",)


def test_the_command_names_every_copy_stage():
    parse = build_parser().parse_args
    assert parse(["copy", "run", "new"]).through == "recombination"
    for name in NAMES:
        assert parse(["copy", "run", "new", "--through", name, "--contigs", "chr1"]).through == name
    with pytest.raises(SystemExit):
        parse(["copy", "run", "new", "--through", "export"])
