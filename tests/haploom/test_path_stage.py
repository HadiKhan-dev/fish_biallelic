"""The managed assembly worker uses the real evidence and selected panels."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import get_ident
from weakref import ref

import numpy as np
import pytest

from haploom import chromosome, family_stage, local, local_stage, path_stage, path_store, quality_stage, runs
from haploom.resources import NodeBudget, _workload


# The documented three-sample synthetic VCF has missing cells, duplicate
# markers, a mapped plateau and a chromosome using the fallback rate.
SOURCE = Path(__file__).resolve().parents[2] / "docs/examples/observed.toml"
OPTIONS = dict(read_classes=3, feedback_rounds=0)


@pytest.fixture
def discovery(tmp_path):
    root = tmp_path / "run"
    node = NodeBudget.application(2, "2GiB")
    runs.run(SOURCE, output=root, budget=node, stop_after="discovery", outlier_rate=.013)
    home = runs._location(root)
    state = runs._state(home)
    # Exercise the per-contig worker on the same revision as the public
    # command, leaving the shared stage manifest to its caller.
    state["code"]["assembly"] = runs._current_code(state["frozen"])["assembly"]
    return root, home, state, node


def _close(actual, expected):
    # Allow floating reductions over different sample batches, far
    # below the precision of the reported probabilities and log scores.
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10, equal_nan=False)


def _check_grant(node):
    used = node.snapshot()
    assert used.cpus == 0 and used.active_bytes == 0 and used.reserved_bytes == node.resident_bytes


def test_retained_projection_adopted_map_and_resume_with_one_slot(discovery, monkeypatch):
    root, home, state, node = discovery
    with family_stage.families(root, budget=node) as family:
        rate = family.rate
    settings = family_stage._inputs(home, state, None)[0]
    working = rate.working_map(runs._map(settings))
    expected = {}
    for name in state["included"]:
        with quality_stage.assessment(root, name, budget=node) as (fit, reader):
            tile = fit.tile(reader, 0, len(fit.kept), ordered=True)
            positions = fit.positions_bp[fit.kept]
            gaps = working.project(name, positions).intervals_morgans
            expected[tuple(positions)] = (tile, gaps, fit.clean, fit.sharing)
            # Forcing narrower tiles keeps all evidence aligned.
            gl, q, seen, depth, skew, swapped = path_stage._founder_view(fit, reader, 1, map)
            _close(skew, tile.heterozygote_skew)
            np.testing.assert_array_equal(swapped, tile.coding < 0)
            _close(gl, tile.founder)
            _close(q, tile.background)
            np.testing.assert_array_equal(seen, tile.observed & (fit.clean[:, None] > 0.))
            np.testing.assert_array_equal(depth, tile.ad.sum(axis=2))

    active = []
    calculate = chromosome.assemble

    def check(gl, background, observed, bp, gaps, panels, **kwargs):
        usage = node.snapshot()
        assert 1 <= usage.cpus <= node.cpus and 0 < usage.active_bytes <= node.capacity
        tile, projected, clean, sharing = expected[tuple(bp)]
        _close(gl, tile.founder)
        _close(background, tile.background)
        _close(gaps, projected)
        _close(kwargs["outlier"], .013)
        _close(kwargs["heterozygote_skew"], tile.heterozygote_skew)
        np.testing.assert_array_equal(kwargs["swapped"], tile.coding < 0)
        np.testing.assert_array_equal(observed, tile.observed & (clean[:, None] > 0.))
        np.testing.assert_array_equal(kwargs["depth"], tile.ad.sum(axis=2))
        if sharing is None:
            assert kwargs["sharing"] is None
        else:
            _close(kwargs["sharing"].weights, sharing.weights)
        active.append(tuple(bp))
        return calculate(gl, background, observed, bp, gaps, panels, **kwargs)

    monkeypatch.setattr(chromosome, "assemble", check)
    names = list(reversed(state["included"]))
    first = path_stage.publish(home, state, names, budget=node, options=OPTIONS)
    assert list(first) == names and len(active) == len(names)
    assert not any(row["reused"] for row in first.values())
    _check_grant(node)
    node = NodeBudget.application(1, "1GiB")
    second = path_stage.publish(home, state, names, budget=node, options=OPTIONS, lanes=1)
    assert len(active) == len(names)
    assert all(row["reused"] for row in second.values())
    for name in names:
        for key in ("sites", "components", "segments"):
            assert second[name][key] == first[name][key]
    _check_grant(node)


def test_interruption_after_component_preserves_recovered_calls(discovery, monkeypatch):
    _, home, state, node = discovery
    name = "chr2"
    options = dict(OPTIONS, read_classes=1)
    with family_stage._saved(home, node, 30, state=state) as (_, family):
        key = path_store.key(state, name, family, options)
    path = path_store.path(home, state, name)
    assemble = chromosome.assemble
    completed = []

    def interrupt(*args, **kwargs):
        assert kwargs["sharing"] is None
        result = assemble(*args, **kwargs)
        completed.extend(result.components)
        raise RuntimeError("interrupted before final commit")

    with monkeypatch.context() as patch:
        patch.setattr(chromosome, "assemble", interrupt)
        with pytest.raises(RuntimeError, match="before final commit"):
            path_stage.publish(home, state, [name], budget=node, options=options)
    _check_grant(node)
    info = path_store.info(path, key)
    assert not info.complete and info.components == len(completed) > 0

    # Another owner can hold the same partial stream. Admission must
    # defer this one job without retaining an index or a CPU.
    settings, _, paths, _ = family_stage._inputs(home, state, None)
    with family_stage.families(home, budget=node) as fit:
        working = fit.rate.working_map(runs._map(settings))
    local_input = local_stage._path(home, state, name) / "panels", local_stage._key(state, name, family)
    with path_store.writing(path, key), _workload(node, 2, node.capacity, 2) as client:
        with ThreadPoolExecutor(1) as pool:
            got = path_stage._assemble(client, (pool, None), (path, key), paths[name], working, local_input,
                                       state["bounds"][name], len(state["samples"]), family[1], options)
        assert got is None
    _check_grant(node)

    # A real controller probe drops headroom just after metadata decode.
    # Reload only the small inputs under an atomic reservation. The
    # committed prefix and the scientific workspace remain unchanged.
    decodes = []
    load = local_stage._evidence

    def observe(*args):
        decodes.append(name)
        return load(*args)

    def headroom():
        usage = smaller.snapshot()
        if len(decodes) == 1 and not usage.cpus and usage.reserved_bytes > (4 << 20):
            return 0
        return 1 << 30

    monkeypatch.setattr(local_stage, "_evidence", observe)
    smaller = NodeBudget(1, 1 << 30, resident_bytes=0, available_bytes=headroom)
    receipt = path_stage.publish(home, state, [name], budget=smaller, options=options)[name]
    assert decodes == [name, name]
    assert receipt["components_reused"] == len(completed)
    assert path_store.committed(path, key)
    actual = path_store.read(path, key)
    for saved, recovered in zip(completed, actual.components, strict=True):
        np.testing.assert_array_equal(saved.paths, recovered.paths)
        np.testing.assert_array_equal(saved.calls, recovered.calls)
        _close(saved.alt_probability, recovered.alt_probability)
    _check_grant(smaller)


def test_writer_collision_does_not_block_an_unrelated_contig_on_one_lane():
    visits = []

    def claim(c):
        visits.append(c)
        if c == "busy" and "free" not in visits:
            return None
        return c

    with ThreadPoolExecutor(1) as pool:
        node = NodeBudget.application(1, "1GiB")
        got = path_stage._collect(pool, claim, ["busy", "free"], 1, node)
        assert visits == ["busy", "free", "busy"]
        assert got == {"busy": "busy", "free": "free"}
        with pytest.raises(TimeoutError, match="writer"):
            path_stage._collect(pool, lambda _: None, ["unavailable"], .01, node)


def _islands(tmp_path, node):
    """The first block has its own carriers and multiple native batches."""
    vcf = tmp_path/"islands.vcf"
    from haploom.local_copy import _BATCH

    # Give each island one complete active sample batch and part of
    # another. A single batch cannot exercise the borrowed sample slot.
    groups = _BATCH // 4 + 1
    names = [f"s{i}" for i in range(8*groups)]
    with vcf.open("w") as out:
        out.write('##fileformat=VCFv4.3\n##contig=<ID=x,length=21000000>\n'
                  '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allele depths">\n'
                  '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t'+"\t".join(names)+"\n")
        absent = ["."]*(4*groups)
        for j, width in enumerate((4, 4, 8)):
            for t in range(width):
                calls = ["8,0", "7,0", "0,7", "0,8"][::1-2*(t % 2)]*groups
                columns = (absent + calls) if j else (calls + absent)
                pos = 10_000_000*j + 1 + 100*t
                out.write(f"x\t{pos}\t.\tA\tG\t.\tPASS\t.\tAD\t"+"\t".join(columns)+"\n")
    source = tmp_path/"islands.toml"
    source.write_text('[input]\nkind = "vcf"\nvcf = "islands.vcf"\ncontigs = ["x"]\n'
                      '[genetic_map]\nrate_cm_per_mb = 2.5\n'
                      '[quality]\nsite_filter = "off"\nsample_filter = "off"\nread_calibration = false\n')
    root = tmp_path/"islands"
    runs.run(source, output=root, budget=node, stop_after="discovery", outlier_rate=.01)
    return root


def test_feedback_expansion_drains_blocks_and_keeps_the_committed_prefix(tmp_path, monkeypatch):
    node = NodeBudget.application(2, "2GiB")
    root = _islands(tmp_path, node)
    options = dict(OPTIONS, feedback_rounds=1)
    copy = tmp_path/"larger_request"
    runs.copy_run(root, copy, through="discovery", budget=node)
    with local_stage.panels(root, "x", budget=node) as panels:
        assert [len(b.indices) for b in panels.blocks] == [4, 4, 8]
        initial = 1 + max(len(b.selected.calls) for b in panels.blocks)

    def fit(directory, budget):
        home = runs._location(directory)
        state = runs._state(home)
        state["code"]["assembly"] = runs._current_code(state["frozen"])["assembly"]
        receipt = path_stage.publish(home, state, ["x"], budget=budget, options=options)["x"]
        _check_grant(budget)
        return receipt, path_store.read(path_store.path(home, state, "x"))

    _, direct = fit(root, NodeBudget.application(1, "1GiB"))
    assert len(direct.components) == 2
    release, assemble = local._release, chromosome.assemble
    attempts, visits, inputs = [], [], []
    samples, borrowed = local_stage._samples, []

    def observe(client, pool, scratch, work, starts):
        # One block is active on island one. A spare CPU can work only
        # on another disjoint sample slice of the same local likelihood.
        owner = get_ident()

        def run(start):
            if len(visits) == 1 and get_ident() != owner and not borrowed:
                borrowed.append((node.snapshot(), scratch))
            work(start)

        return samples(client, pool, scratch, run, starts)

    def select(block, swapped, rate, mass, **kwargs):
        # Inject the same sizing reply as a wide local candidate archive.
        # Both second-island jobs must be consumed before readmission.
        first = bool(block.observed[0].any())
        width = block.observed.shape[1]
        visits.append((first, width, block.row_room))
        if not first and block.row_room == initial:
            raise local.LargerPanel(initial + width)
        return release(block, swapped, rate, mass, **kwargs)

    def trace(gl, *args, **kwargs):
        if inputs:
            assert inputs[-1]() is None
        inputs.append(ref(gl))
        writer = kwargs["progress"]
        attempts.append((kwargs["row_room"], writer.snapshot.components, id(writer),
                         node.snapshot().active_bytes))
        return assemble(gl, *args, **kwargs)

    monkeypatch.setattr(local_stage, "_INITIAL_ROWS", 1)
    monkeypatch.setattr(local_stage, "_samples", observe)
    monkeypatch.setattr(local, "_release", select)
    monkeypatch.setattr(chromosome, "assemble", trace)
    receipt, grown = fit(copy, node)
    usage, extra = borrowed[0]
    assert usage.cpus == 2 and usage.active_bytes == attempts[0][3] + extra <= node.capacity
    assert [(a, b) for a, b, _, _ in attempts] == [(initial, 0), (initial+8, 1)]
    assert attempts[0][2] == attempts[1][2] and attempts[0][3] < attempts[1][3]
    assert receipt["components_reused"] == 1
    assert sorted(visits) == sorted([(True, 4, initial), (False, 4, initial), (False, 8, initial),
                                     (False, 4, initial+8), (False, 8, initial+8)])
    for a, b in zip(direct.components, grown.components, strict=True):
        for key in ("calls", "withheld", "paths", "indices"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        _close(a.alt_probability, b.alt_probability)
        _close(a.frequency, b.frequency)
        assert a.breaks == b.breaks and a.identity_flags == b.identity_flags
        assert [(x["operation"], x.get("accepted")) for x in a.history] == [
            (x["operation"], x.get("accepted")) for x in b.history]


def test_parent_growth_uses_the_actual_grant_and_releases_the_old_grid(discovery, tmp_path, monkeypatch):
    """The next parent can fit even when doubling its planned width cannot."""
    from haploom import path_search

    _, home, state, node = discovery
    name = "chr2"
    settings, _, paths, _ = family_stage._inputs(home, state, None)
    with family_stage._saved(home, node, 30, state=state) as (fit, family):
        working = fit.rate.working_map(runs._map(settings))
    key = path_store.key(state, name, family, OPTIONS)
    source = local_stage._path(home, state, name)/"panels", local_stage._key(state, name, family)
    budget = NodeBudget(2, 1 << 30, resident_bytes=0)
    attempts, grids = [], []
    assemble, search = chromosome.assemble, path_search.reconstruct

    def trace(*args, **kw):
        assert all(grid() is None for grid in grids)
        assert kw["map_work"].workers == budget.cpus
        used = budget.snapshot()
        assert used.cpus == 1 and used.reserved_bytes <= budget.capacity
        attempts.append((kw["row_room"], id(kw["progress"]), used.reserved_bytes))
        return assemble(*args, **kw)

    def expand(grid, blocks, data, morgans, room):
        if room < 33:
            # A join reports the selected count after returning every
            # borrowed lane. Its incoming likelihood grid was already live.
            assert len(grid.initial.frequency)
            grids.append(ref(grid))
            raise local.LargerPanel(33)
        return search(grid, blocks, data, morgans, room)

    def run(path):
        try:
            with _workload(budget, 2, budget.capacity, 10) as client, ThreadPoolExecutor(2) as pool:
                path_stage._assemble(client, (pool, None), (path, key), paths[name], working, source,
                                     state["bounds"][name], len(state["samples"]), family[1], OPTIONS)
        finally:
            _check_grant(budget)
        return path_store.read(path, key)

    monkeypatch.setattr(chromosome, "assemble", trace)
    monkeypatch.setattr(path_search, "reconstruct", expand)
    monkeypatch.setattr(local_stage, "_INITIAL_ROWS", 33)
    reference = run(tmp_path/"ample"/"assembled")
    assert len(attempts) == 1 and reference.components
    required = attempts[0][2]

    monkeypatch.setattr(local_stage, "_INITIAL_ROWS", 32)
    target = tmp_path/"tight"/"assembled"
    budget = NodeBudget(2, required-1, resident_bytes=0)
    attempts.clear()
    with pytest.raises(MemoryError, match="setup"):
        run(target)
    assert [a[0] for a in attempts] == [32]
    assert not path_store.committed(target, key)

    budget = NodeBudget(2, required, resident_bytes=0)
    attempts.clear()
    recovered = run(target)
    assert [a[0] for a in attempts] == [32, 33] and attempts[0][1] == attempts[1][1]
    assert attempts[1][2] == required
    for a, b in zip(reference.components, recovered.components, strict=True):
        for field in ("paths", "calls", "withheld", "indices"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
        _close(a.alt_probability, b.alt_probability)
        _close(a.frequency, b.frequency)
        assert a.breaks == b.breaks and a.identity_flags == b.identity_flags



def test_measure_the_unique_mesh_archive_before_pricing_it():
    from types import SimpleNamespace
    from haploom import path_mesh

    widths = [30]*10
    n = 2500
    opening = path_mesh.workspace(n, widths)
    largest = path_mesh.workspace(n, widths, 1024)
    compact = path_mesh.workspace(n, widths, 1024, paths=900)
    dense = path_mesh.workspace(n, widths, 1024, paths=22*1024*30)
    assert opening < largest < dense
    assert compact < largest
    assert path_mesh.workspace(n, widths, 16, {(2, 1): 32}) > opening
    grid = SimpleNamespace(pair=range(n), mesh_limit=largest)
    path_mesh.require(grid, widths, 1024)
    path_mesh.require(grid, widths, 1024, paths=900)
    with pytest.raises(path_mesh.LargerMesh) as need:
        path_mesh.require(grid, widths, 1024, paths=22*1024*30)
    assert need.value.args == (dense,)


def test_wider_beam_keeps_the_writer_prefix_and_physical_width(tmp_path, monkeypatch):
    from haploom import path_mesh

    node = NodeBudget.application(2, "2GiB")
    root = _islands(tmp_path, node)
    home = runs._location(root)
    state = runs._state(home)
    state["code"]["assembly"] = runs._current_code(state["frozen"])["assembly"]
    name = "x"
    settings, _, paths, _ = family_stage._inputs(home, state, None)
    with family_stage._saved(home, node, 30, state=state) as (fit, family):
        working = fit.rate.working_map(runs._map(settings))
    key = path_store.key(state, name, family, OPTIONS)
    source = local_stage._path(home, state, name)/"panels", local_stage._key(state, name, family)
    budget = NodeBudget(2, 1 << 30, resident_bytes=0)

    def run(path):
        with _workload(budget, 2, budget.capacity, 15) as client, ThreadPoolExecutor(2) as pool:
            result = path_stage._assemble(client, (pool, None), (path, key), paths[name], working, source,
                                          state["bounds"][name], len(state["samples"]), family[1], OPTIONS)
        _check_grant(budget)
        return result, path_store.read(path, key)

    _, reference = run(tmp_path/"direct"/"assembled")
    assert len(reference.components) == 2
    require, assemble = path_mesh.require, chromosome.assemble
    attempts, limits, prior = [], [], []

    def check(grid, widths, quota=16, overrides=None, *, paths=None):
        # The second island has a multiple-child merge. Simulate the
        # demand a larger observed archive would report, after the beam.
        if paths is not None:
            limits.append(grid.mesh_limit)
            if len(limits) == 1:
                raise path_mesh.LargerMesh(grid.mesh_limit + (2 << 20))
        require(grid, widths, quota, overrides, paths=paths)

    def observe(gl, *args, **kw):
        assert all(obj() is None for obj in prior)
        prior.append(ref(gl))
        jobs, writer = kw["map_work"], kw["progress"]
        assert jobs.batches.workers == jobs.workers == 2
        assert jobs.batches.keywords["scratch"] == jobs.keywords["scratch"] + writer.mesh_limit
        attempts.append((id(writer), kw["row_room"], writer.snapshot.components, writer.mesh_limit))
        return assemble(gl, *args, **kw)

    monkeypatch.setattr(path_mesh, "require", check)
    monkeypatch.setattr(chromosome, "assemble", observe)
    status, grown = run(tmp_path/"widen"/"assembled")
    assert len(attempts) == 2 and attempts[0][:2] == attempts[1][:2]
    assert [a[2] for a in attempts] == [0, 1] and status["components_reused"] == 1
    assert limits[0] == attempts[0][3] and limits[1] == attempts[1][3] >= limits[0] + (2 << 20)
    for a, b in zip(reference.components, grown.components, strict=True):
        for field in ("paths", "calls", "withheld", "indices"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
        _close(a.alt_probability, b.alt_probability)
        _close(a.frequency, b.frequency)


@pytest.mark.parametrize("slots,maximum", [(1, 1), (4, 1), (4, 4)])
def test_mesh_siblings_share_sample_lanes_and_release_them(slots, maximum):
    unit = 1 << 20
    node = NodeBudget(slots, 2*maximum*unit, resident_bytes=0)
    used = []
    with (_workload(node, slots, node.capacity, 15) as client,
          client.setup(workspace=2*unit), ThreadPoolExecutor(slots) as samples,
          ThreadPoolExecutor(slots) as blocks):
        parents = path_stage._batches(samples, blocks, client, unit, unit)

        def sibling(i):
            def tile(j):
                state = node.snapshot()
                used.append(state.cpus)
                assert state.reserved_bytes <= node.capacity
                return i+j
            return list(parents.samples(tile, (j for j in range(13))))

        items = [1, 2, 3, 4, 5]
        assert list(parents(sibling, items)) == [list(range(i, i+13)) for i in items]
        assert max(used) <= maximum
        used.clear()
        assert list(parents(sibling, [7])) == [list(range(7, 20))]
        assert max(used) == maximum
        assert (client.cpus, client.held) == (1, 2*unit)
    _check_grant(node)
