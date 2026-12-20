"""Synthetic observation-source and typed evidence publications."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods
from haplotype_reconstruction.contracts.source import (
    DROPPED_DUPLICATE_POSITION, DROPPED_MULTIALLELIC, DROPPED_NOT_SNP, ContigReads,
)
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.evidence.parameters import EvidenceParameters
from haplotype_reconstruction.science.evidence.quality.parameters import SiteQualityParameters
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters
from haplotype_reconstruction.science.evidence.read_sharing import read_sharing
from haplotype_reconstruction.science.evidence.run import prepare_contig
from haplotype_reconstruction.stages.evidence import records
from haplotype_reconstruction.stages.inputs.sources import canonical_order_source
from haplotype_reconstruction.stages.inputs.vcf import VcfSource, read_with_payload
from haplotype_reconstruction.store.container import CheckpointFile, CheckpointMismatch
from haplotype_reconstruction.store.protocol import payload_identity
from tests.methods.evidence import _builders as eb


def _vcf(tmp_path, name, *, usable_gt="0/0", fallback_gt="0/1", first_depth=4, first_filter="lowq"):
    cells = ((usable_gt, (first_depth, 0)), ("1/1", (0, 7)), ("./.", None))
    fallback = ((fallback_gt, None), ("1/1", None), ("./.", None))
    return eb.write_vcf(tmp_path / f"{name}.vcf.gz", "c1", 800_000, ("z", "a", "m"), [
        eb.vcf_line("c1", 11, "A", "C", cells, filter_=first_filter),
        eb.vcf_line("c1", 100_001, "G", "A", cells),
        eb.vcf_line("c1", 100_001, "G", "T", cells),
        eb.vcf_line("c1", 100_002, "A", "AC", cells, with_ad=False),
        eb.vcf_line("c1", 100_003, "G", "A,T", cells, with_ad=False),
        eb.vcf_line("c1", 100_004, "C", "G", fallback, with_ad=False),
    ])


@pytest.mark.method_unit("ec01")
def test_loader_drops_both_boundary_duplicates_and_decodes_ad_in_file_order(tmp_path):
    path = _vcf(tmp_path, "admitted")
    serial, serial_payload = read_with_payload(path, "c1")
    chunked, payload = read_with_payload(path, "c1", workers=2)
    assert_array_equal(chunked.positions, [11, 100_004])
    assert chunked.sample_ids == ("z", "a", "m")
    assert chunked.dropped == {DROPPED_NOT_SNP: 1, DROPPED_MULTIALLELIC: 1, DROPPED_DUPLICATE_POSITION: 2}
    assert_array_equal(chunked.counts[:, 0], [[4, 0], [0, 7], [0, 0]])
    assert_array_equal(chunked.counts[:, 1], np.zeros((3, 2), dtype=np.int32))
    assert_array_equal(payload.ad_usable, [True, False])
    assert_array_equal(payload.gt_types[:, 1], [1, 3, 2])
    assert_array_equal(serial.counts, chunked.counts)
    assert payload_identity(serial_payload) == payload_identity(payload)


@pytest.mark.method_unit("ec02")
def test_payload_binds_consumed_depth_and_fallback_calls(tmp_path):
    def load(name, **kwargs):
        return canonical_order_source(VcfSource(_vcf(tmp_path, name, **kwargs), ("c1",)))

    original = load("original")
    recoded = load("recoded", usable_gt="1/1", first_filter="PASS")
    deeper = load("depth", first_depth=5)
    recalled = load("fallback", fallback_gt="1/1")
    identity = original.payload_identity("c1")
    assert recoded.payload_identity("c1") == identity
    recoded.verified_view("c1", identity)
    for changed in (deeper, recalled):
        assert changed.payload_identity("c1") != identity
        with pytest.raises(InputError, match="input payload .* differs from recorded"):
            changed.verified_view("c1", identity)


@pytest.mark.method_unit("ec03")
@pytest.mark.parametrize(("reverse", "order"), [(False, [1, 2, 0]), (True, [0, 2, 1])])
def test_canonical_order_permutes_counts_and_fallback_calls_together(tmp_path, reverse, order):
    raw = VcfSource(_vcf(tmp_path, "order"), ("c1",))
    reads, payload = raw.read_with_payload("c1")
    ordered = canonical_order_source(raw, reverse=reverse)
    kept, consumed = ordered.read_with_payload("c1")
    assert ordered.input_sample_ids() == reads.sample_ids == ("z", "a", "m")
    assert kept.sample_ids == consumed.sample_ids == tuple(reads.sample_ids[i] for i in order)
    assert_array_equal(ordered.order(), order)
    assert_array_equal(kept.counts, reads.counts[order])
    assert_array_equal(consumed.gt_types, payload.gt_types[order])
    assert ordered.payload_identity("c1") == payload_identity(consumed)
    assert canonical_order_source(ordered, reverse=reverse) is ordered


def _parameters():
    return EvidenceParameters(
        read_model=ReadModelParameters(enabled=False), site_quality=SiteQualityParameters(enabled=False)
    )


def _evidence():
    sites = np.array([1, 3, 35_000, 35_001, 35_230, 95_001, 150_000, 151_000], dtype=np.int64)
    ref = np.array([[1, 2, 1, 1, 4, 0, 3, 2], [2, 2, 2, 3, 0, 0, 1, 3], [1, 1, 3, 1, 1, 0, 0, 1]])
    counts = np.stack((ref, np.zeros_like(ref)), axis=-1).astype(np.int32)
    return ContigReads("c1", ("a", "m", "z"), sites, counts)


@pytest.mark.method_unit("ec24")
def test_read_support_is_inclusive_and_evidence_is_map_free_with_site_information():
    reads = _evidence()
    evidence = prepare_contig(reads, _parameters()).evidence
    assert evidence.schema == 6
    assert not hasattr(evidence, "block_spans")
    assert not hasattr(evidence, "n_blocks")
    assert not hasattr(evidence, "block")
    assert_array_equal(evidence.positions, reads.positions)
    assert_array_equal(evidence.discovery_sites, [False, True, True, True, True, False, False, True])
    assert evidence.site_information.shape == (len(reads.positions),)
    assert evidence.site_information.dtype == np.float64
    assert not evidence.site_information.flags.writeable
    # Non-discovery sites receive exact zero site information; all entries are finite and nonnegative.
    assert_array_equal(evidence.site_information[~evidence.discovery_sites], np.zeros(3, dtype=np.float64))
    assert np.all(np.isfinite(evidence.site_information)) and np.all(evidence.site_information >= 0.0)


def _compact_evidence():
    reads = _evidence()
    counts = np.tile(reads.counts, (1, 40, 1))
    positions = np.arange(1, counts.shape[1] + 1, dtype=np.int64) * 20
    return prepare_contig(ContigReads("c1", reads.sample_ids, positions, counts), _parameters()), counts


def _dense_reads():
    reads = _evidence()
    counts = np.arange(reads.counts.size, dtype=np.int32).reshape(reads.counts.shape)
    return replace(reads, counts=counts)


@pytest.mark.method_unit("ec25")
@pytest.mark.parametrize("compact", [False, True])
def test_founder_view_masks_one_library_without_removing_its_downstream_observations(compact):
    evidence = _compact_evidence()[0].evidence if compact else prepare_contig(_dense_reads(), _parameters()).evidence
    assert isinstance(evidence.likelihoods, CodedLikelihoods) is compact
    assert evidence.founder_view() is evidence
    evidence = replace(evidence, founder_excluded=np.array([False, True, False]))
    founder = evidence.founder_view()
    original = evidence.observed.materialise() if compact else evidence.observed
    expected = original.copy()
    expected[1] = False
    assert original[1].any()
    assert_array_equal(founder.observed.materialise() if compact else founder.observed, expected)
    assert founder.likelihoods is evidence.likelihoods
    assert founder.sample_ids == evidence.sample_ids
    assert_array_equal(founder.discovery_sites, evidence.discovery_sites)
    assert_array_equal(founder.site_information, evidence.site_information)


@pytest.mark.method_unit("ec26")
@pytest.mark.parametrize("compact", [False, True])
def test_evidence_publication_reads_only_bound_records_and_projects_into_destinations(tmp_path, compact):
    if compact:
        prepared, counts = _compact_evidence()
    else:
        reads = _dense_reads()
        prepared, counts = prepare_contig(reads, _parameters()), reads.counts
    evidence = prepared.evidence
    assert isinstance(evidence.likelihoods, CodedLikelihoods) is compact
    file = CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    identity = records.identity(_parameters(), "consumed-source", evidence.sample_ids)
    other = records.identity(_parameters(), "changed-source", evidence.sample_ids)
    assert not records.complete(file, identity)
    records.write(file, prepared, identity, payload_identity="consumed-source")
    assert records.complete(file, identity)
    with pytest.raises(CheckpointMismatch):
        records.complete(file, other)
    loaded = records.load(file, expected_identity=identity)
    assert loaded.schema == 6
    assert loaded.counts is None and loaded.payload_identity == "consumed-source"
    assert_array_equal(loaded.site_information, evidence.site_information)  # stored array round trip
    meta = records.load_arrays(file, ("positions", "discovery_sites", "site_information"), expected_identity=identity)
    assert_array_equal(meta["site_information"], evidence.site_information)
    destination = np.empty_like(counts)
    arrays = records.load_arrays(file, ("counts", "observed"), expected_identity=identity, out={"counts": destination})
    assert arrays["counts"] is destination
    assert_array_equal(destination, counts)
    assert_array_equal(arrays["observed"], counts.sum(axis=-1) > 0)
    with records.open_arrays(file, ("counts", "observed"), expected_identity=identity) as windows:
        # Dense windows accept increasing columns. The compact dictionary also restores requested order.
        requested = np.array([6, 3, 0, 3, 2] if compact else [0, 2, 3, 6])
        assert_array_equal(windows["counts"].gather(slice(1, 3), requested), counts[1:3][:, requested])
        assert_array_equal(windows["observed"].gather(slice(0, 1), requested), arrays["observed"][:1, requested])


@pytest.mark.method_unit("ec28")
def test_short_lag_curve_recovers_planted_poisson_sharing_and_round_trips(rng, tmp_path):
    pairs = 1_100
    positions = (np.arange(pairs)[:, None] * 1_200 + [1, 11]).ravel()
    factor = np.linspace(0.4, 1.6, 48)[:, None]
    shared = rng.poisson(1.5 * factor, (48, pairs))
    independent = rng.poisson(2.5 * factor[..., None], (48, pairs, 2))
    depth = (shared[..., None] + independent).reshape(48, -1)
    curve = read_sharing(depth, positions)
    lag = np.searchsorted(curve.edges, 10, side="right") - 1
    assert curve.pairs[lag] == pairs
    assert curve.split_determined[lag]
    # Finite-sample variation is much larger than roundoff. The band excludes independent reads.
    assert_allclose(curve.excess[lag], 1.5 / 4, atol=0.065, rtol=0)
    assert read_sharing(depth[:1], positions).status == "unresolved"
    file = CheckpointFile(tmp_path / "c1.ckpt", name="c1", kind="contig")
    records.write_read_sharing(file, curve, "depth-payload")
    saved = records.load_read_sharing(file, "depth-payload")
    with pytest.raises(CheckpointMismatch):
        records.load_read_sharing(file, "other-payload")
    assert (saved.status, saved.range_bp) == (curve.status, curve.range_bp)
    assert_array_equal(saved.excess, curve.excess)  # stored array round trip


@pytest.mark.method_unit("ec25", "ec26")
@pytest.mark.parametrize("compact", [False, True])
def test_fractional_founder_view_survives_checkpoint_block_and_pilot_projection(tmp_path, compact):
    import pickle

    from haplotype_reconstruction.contracts.likelihoods import gather_likelihoods, slice_likelihoods
    from haplotype_reconstruction.stages.observation.tasks import _pilot_blocks_from_windows

    prepared = _compact_evidence()[0] if compact else prepare_contig(_dense_reads(), _parameters())
    original = prepared.evidence
    gl = gather_likelihoods(original.likelihoods, slice(None)).copy()
    weight = np.array([1.0, 0.38, 1.0])
    prepared = replace(prepared, evidence=replace(original, founder_weights=weight))
    file = CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    identity = records.identity(_parameters(), "weighted", original.sample_ids)
    records.write(file, prepared, identity, payload_identity="weighted")
    ev = records.load(file, expected_identity=identity)
    fv = ev.founder_view().founder_view()
    expected = gl.copy()
    expected[1] = 0.38 * gl[1] + 0.62 / 3.0
    assert_allclose(gather_likelihoods(fv.likelihoods, slice(None)), expected, rtol=1e-9, atol=1e-10)
    segment = pickle.loads(pickle.dumps(slice_likelihoods(fv.likelihoods, 1, 7)))
    assert_allclose(segment.gather(np.array([2, 1]), [2, 0]), expected[[2, 1]][:, [3, 1]], rtol=1e-9, atol=1e-10)
    blocks = _pilot_blocks_from_windows(
        file, identity, ev.sample_ids, ev.positions, ev.discovery_sites, ev.founder_excluded, False,
        np.array([[1, 7]]), np.array([0]), founder_weights=ev.founder_weights,
    )
    projected = gather_likelihoods(blocks[0][1].likelihoods, slice(None))
    assert_allclose(projected, expected[:, 1:7], rtol=1e-9, atol=1e-10)
    assert_array_equal(gather_likelihoods(ev.likelihoods, slice(None)), gl)  # unchanged stored input
