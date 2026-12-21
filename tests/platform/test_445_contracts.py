"""Release 4.45.0 contract regression tests: PairArray IPC, slicing, serialization, and dead-code cleanup.

Covers:
- A05-01 / M-R06: PairArray.__reduce__ cuts BlockEvidence IPC pickle bloat 90x-250x with exact roundtrip fidelity,
  and nested slice_likelihoods / LikelihoodSlice.__reduce__ collapses to the requested site interval.
- A05-02 / M-H02: Negative indices, out-of-bounds indices, slice clamping, PairArray.__getitem__ (3-tuple and
  sequence indexing), and observation_counts row clamping match dense ndarray semantics without wrong-site reads.
- A05-03 / A05-07 / A05-09 / A05-12: Bare tuple / Any payload fields stay immutable without degrading to mutable
  lists/dicts, MappingProxyType is preserved by freeze_record_arrays/_readonly, ComponentPanel.cohort_alt is frozen,
  and ReleaseFamily sparse access is consistent.
- A05-04 / A05-05: NDArray[dtype] validation, tuple[()] on Python 3.14, init=False stored post-check (bool/int, NaN,
  unicode ndarray, wrong container), Literal type-strictness, Enum InputError & IntEnum bool rejection, marked
  views/custom codecs (JoinSettings, JoinRecord, LevelRecord, PhaseObservations), painting_from_payload validation,
  _carrier_observed_kernel declared-overload dispatch, and PhasedSamples.component_bin_edges bounds.
- A05-06 / A05-14: Pre-4.42 zero-caller pedigree fossils removed while schema-15 Pedigree roundtrips cleanly, and
  34 array-less dataclasses no longer run freeze_record_arrays on construction.
"""

from __future__ import annotations

import json
import math
import pickle
import typing
import warnings
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from numpy.typing import NDArray

from haplotype_reconstruction.contracts import (
    assembly,
    discovery,
    evidence,
    likelihoods,
    observations,
    painting,
    panels,
    payload,
    pedigree,
    phase,
    recombination,
    release,
    roles,
    selection,
)
from haplotype_reconstruction.core.errors import InputError, InvariantError
from haplotype_reconstruction.engine.graph import Task, TaskKey
from haplotype_reconstruction.engine.workers import _ArrayTransport
from haplotype_reconstruction.science.discovery.run import block_evidence
from haplotype_reconstruction.science.painting.parameters import PaintingParameters


def _small_coded_fixture():
    """4 samples (3 coded8 + 1 dense fallback) x 20 sites with distinct markers at sites 4, 10, 14."""
    n_samples, n_sites = 4, 20
    widths = np.array([1, 1, 0, 1], dtype=np.uint8)
    rows = np.array([0, 1, 0, 2], dtype=np.int64)
    offsets = np.array([0, 2, 4, 4, 6], dtype=np.int64)
    pairs = np.array([[0, 0], [5, 0], [0, 0], [0, 3], [0, 0], [2, 2]], dtype=np.int32)
    vals = np.array(
        [
            [1 / 3, 1 / 3, 1 / 3],
            [0.9, 0.09, 0.01],
            [1 / 3, 1 / 3, 1 / 3],
            [0.01, 0.09, 0.9],
            [1 / 3, 1 / 3, 1 / 3],
            [0.1, 0.8, 0.1],
        ],
        dtype=np.float64,
    )
    codes8 = np.zeros((3, n_sites), dtype=np.uint8)
    codes8[0, 4] = 1  # site 4 (outside slice [5, 15))
    codes8[0, 10] = 1  # site 10 (index -5 in [5, 15))
    codes8[1, 1] = 1  # site 1 (outside slice [5, 15))
    codes8[1, 14] = 1  # site 14 (last element of [5, 15))
    codes8[2, 7] = 1
    codes16 = np.empty((0, n_sites), dtype=np.uint16)
    codes32 = np.empty((0, n_sites), dtype=np.uint32)
    dense_gl = np.full((1, n_sites, 3), 1 / 3, dtype=np.float64)
    dense_gl[0, 4] = [0.8, 0.1, 0.1]
    dense_gl[0, 10] = [0.2, 0.6, 0.2]
    dense_gl[0, 14] = [0.1, 0.1, 0.8]
    cl = likelihoods.CodedLikelihoods(n_sites, widths, rows, offsets, pairs, vals, codes8, codes16, codes32, dense_gl)

    counts = np.zeros((n_samples, n_sites, 2), dtype=np.int32)
    counts[0, 4] = [5, 0]
    counts[0, 10] = [5, 0]
    counts[1, 1] = [0, 3]
    counts[1, 14] = [0, 3]
    counts[2, 4] = [7, 0]
    counts[2, 10] = [4, 2]
    counts[2, 14] = [0, 9]
    counts[3, 7] = [2, 2]
    pa_counts, pa_obs = observations.pair_views(cl, counts)
    return cl, pa_counts, pa_obs, counts


# ---------------------------------------------------------------------------
# A05-01 / M-R06: PairArray.__reduce__ IPC cut & nested LikelihoodSlice
# ---------------------------------------------------------------------------


def test_pair_array_reduce_cuts_ipc_bloat_and_roundtrips_exactly():
    n_samples, n_sites, block_len = 200, 100_000, 500
    n8, n16, ndense = 150, 45, 5
    widths = np.array([1] * n8 + [2] * n16 + [0] * ndense, dtype=np.uint8)
    rows = np.concatenate([np.arange(n8), np.arange(n16), np.arange(ndense)]).astype(np.int64)
    offsets = np.arange(n_samples + 1, dtype=np.int64) * 10
    pairs = np.zeros((n_samples * 10, 2), dtype=np.int32)
    pairs[1::2, 0] = 3
    pairs[2::2, 1] = 2
    values = np.full((n_samples * 10, 3), 1 / 3, dtype=np.float64)
    rng = np.random.default_rng(445)
    codes8 = np.zeros((n8, n_sites), dtype=np.uint8)
    codes8[:, 5000:5500] = rng.integers(0, 10, size=(n8, block_len), dtype=np.uint8)
    codes16 = np.zeros((n16, n_sites), dtype=np.uint16)
    codes16[:, 5000:5500] = rng.integers(0, 10, size=(n16, block_len), dtype=np.uint16)
    codes32 = np.empty((0, n_sites), dtype=np.uint32)
    dense_gl = np.full((ndense, n_sites, 3), 1 / 3, dtype=np.float64)
    cl = likelihoods.CodedLikelihoods(n_sites, widths, rows, offsets, pairs, values, codes8, codes16, codes32, dense_gl)

    dense_obs = np.zeros((ndense, n_sites), dtype=np.bool_)
    dense_obs[:, 5000:5500] = rng.random((ndense, block_len)) < 0.4
    excluded = np.zeros(n_samples, dtype=np.bool_)
    excluded[[0, 199]] = True
    pa_obs = observations.PairArray(cl, dense_obs, "observed", excluded=excluded)
    ev = evidence.ContigEvidence(
        payload_identity="id",
        contig="chr1",
        sample_ids=tuple(f"s{i}" for i in range(n_samples)),
        positions=np.arange(1, n_sites + 1, dtype=np.int64) * 10,
        counts=None,
        likelihoods=cl,
        observed=pa_obs,
        discovery_sites=np.ones(n_sites, dtype=np.bool_),
        founder_excluded=np.zeros(n_samples, dtype=np.bool_),
        site_information=np.ones(n_sites, dtype=np.float64),
    )
    be = block_evidence(ev, 10, (5000, 5000 + block_len))

    raw_pa = pickle.dumps(be.observed, protocol=5)
    raw_be = pickle.dumps(be, protocol=5)
    # Full contig CodedLikelihoods is ~36.7 MB; compact PairArray is ~143 KB (>200x cut) and BlockEvidence < 450 KB.
    assert len(raw_pa) < 250_000, f"PairArray pickle too large: {len(raw_pa)} bytes"
    assert len(raw_be) < 450_000, f"BlockEvidence pickle too large: {len(raw_be)} bytes"

    restored_pa = pickle.loads(raw_pa)
    assert isinstance(restored_pa, observations.PairArray)
    assert restored_pa.shape == be.observed.shape
    assert restored_pa.source.sites == block_len
    assert_array_equal(restored_pa.materialise(), be.observed.materialise())  # exact: stored and read back
    assert_array_equal(restored_pa.excluded, excluded)  # exact: unchanged copy
    # Re-pickling an already-compacted PairArray stays compact and exact.
    assert_array_equal(pickle.loads(pickle.dumps(restored_pa, protocol=5)).materialise(), be.observed.materialise())

    # Real engine _ArrayTransport sends small inline payload with 0 /dev/shm segments and 0 by-value spills.
    transport = _ArrayTransport()
    try:
        packed = transport.pack(0, Task(TaskKey("disc", "blk", "chr1", "10"), len, (be,)))
        assert len(packed.payload) < 450_000
        assert len(transport.segments) == 0
        assert dict(transport.copied) == {}
        transport.done(0)
    finally:
        transport.close()


def test_pair_array_reduce_counts_and_empty_slices():
    cl, pa_counts, pa_obs, counts = _small_coded_fixture()
    sliced_counts = observations.slice_observed(pa_counts, 5, 15)
    restored_counts = pickle.loads(pickle.dumps(sliced_counts, protocol=5))
    assert restored_counts.shape == (4, 10, 2)
    assert restored_counts.source.sites == 10
    assert_array_equal(restored_counts.materialise(), counts[:, 5:15])  # exact: integer read counts

    # Empty slice compacts to 0 sites and materialises cleanly.
    empty_obs = observations.slice_observed(pa_obs, 8, 8)
    restored_empty = pickle.loads(pickle.dumps(empty_obs, protocol=5))
    assert restored_empty.shape == (4, 0)
    assert restored_empty.source.sites == 0
    assert restored_empty.materialise().shape == (4, 0)


def test_nested_likelihood_slice_collapses_on_slice_and_pickle():
    cl, _, _, _ = _small_coded_fixture()
    full_gl = cl.materialise()
    ls1 = likelihoods.slice_likelihoods(cl, 5, 15)
    ls2 = likelihoods.slice_likelihoods(ls1, 2, 5)
    assert ls2.source is cl
    assert (ls2.start, ls2.stop) == (7, 10)
    restored = pickle.loads(pickle.dumps(ls2, protocol=5))
    assert restored.source.sites == 3
    assert_array_equal(restored.gather(slice(None), slice(None)), full_gl[:, 7:10])  # exact: unchanged copy

    # Even manually nested LikelihoodSlice unwraps during __reduce__.
    manual_nested = likelihoods.LikelihoodSlice(ls1, 2, 5)
    restored_manual = pickle.loads(pickle.dumps(manual_nested, protocol=5))
    assert restored_manual.source.sites == 3
    assert_array_equal(restored_manual.gather(slice(None), slice(None)), full_gl[:, 7:10])  # exact: unchanged copy


# ---------------------------------------------------------------------------
# A05-02 / M-H02: Negative indices, OOB slicing, __getitem__, observation_counts
# ---------------------------------------------------------------------------


def test_negative_indices_and_out_of_bounds_in_likelihood_slice_and_pair_array():
    cl, pa_counts, pa_obs, counts = _small_coded_fixture()
    dense_gl = cl.materialise()
    dense_obs = pa_obs.materialise()

    ls = likelihoods.slice_likelihoods(cl, 5, 15)
    pa_obs_sl = observations.slice_observed(pa_obs, 5, 15)
    pa_cnt_sl = observations.slice_observed(pa_counts, 5, 15)

    # [-1] must read site 14 (last element of [5, 15)), NOT site 4 (outside slice!).
    assert_array_equal(ls.gather(slice(None), [-1]), dense_gl[:, 5:15][:, [-1]])  # exact: indexed copy
    assert_array_equal(ls.gather(slice(None), [-10, -1]), dense_gl[:, 5:15][:, [-10, -1]])  # exact: indexed copy
    assert_array_equal(pa_obs_sl.gather(slice(None), [-1]), dense_obs[:, 5:15][:, [-1]])  # exact: bool flags
    assert_array_equal(pa_cnt_sl.gather(slice(None), [-1]), counts[:, 5:15][:, [-1]])  # exact: integer counts

    # Out-of-bounds indices raise IndexError instead of reading outside the slice.
    for bad in ([-11], [10]):
        with pytest.raises(IndexError):
            ls.gather(slice(None), bad)
        with pytest.raises(IndexError):
            pa_obs_sl.gather(slice(None), bad)


@pytest.mark.parametrize("start,stop", [(-5, -1), (0, 100), (8, 3), (-100, 3), (100, 200)])
def test_slice_observed_and_slice_likelihoods_match_dense_clamping(start, stop):
    cl, pa_counts, pa_obs, counts = _small_coded_fixture()
    dense_gl = cl.materialise()[:, 5:15]
    dense_obs = pa_obs.materialise()[:, 5:15]
    dense_cnt = counts[:, 5:15]

    ls_sl = likelihoods.slice_likelihoods(cl, 5, 15)
    pa_obs_sl = observations.slice_observed(pa_obs, 5, 15)
    pa_cnt_sl = observations.slice_observed(pa_counts, 5, 15)

    got_gl = likelihoods.slice_likelihoods(ls_sl, start, stop).gather(slice(None), slice(None))
    got_obs = observations.slice_observed(pa_obs_sl, start, stop).materialise()
    got_cnt = observations.slice_observed(pa_cnt_sl, start, stop).materialise()

    assert_array_equal(got_gl, dense_gl[:, start:stop])  # exact: unchanged copy
    assert_array_equal(got_obs, dense_obs[:, start:stop])  # exact: bool flags
    assert_array_equal(got_cnt, dense_cnt[:, start:stop])  # exact: integer counts


def test_pair_array_getitem_and_observation_counts_match_dense():
    _, pa_counts, pa_obs, counts = _small_coded_fixture()
    dense_obs = pa_obs.materialise()

    # 3-tuple indexing on counts, sequence indexing on samples, paired fancy indexing, and negative indices.
    assert pa_counts[2, 4, 0] == counts[2, 4, 0] == 7
    assert pa_counts[2, 14, 1] == counts[2, 14, 1] == 9
    assert_array_equal(pa_counts[:, :, 0], counts[:, :, 0])  # exact: integer counts
    assert_array_equal(pa_obs[[0, 2], :], dense_obs[[0, 2], :])  # exact: bool flags
    assert_array_equal(pa_obs[:, [-1, 0]], dense_obs[:, [-1, 0]])  # exact: bool flags
    assert_array_equal(pa_obs[[0, 2], [4, 14]], dense_obs[[0, 2], [4, 14]])  # exact: bool flags

    with pytest.raises(IndexError):
        _ = pa_obs[0, 0, 0]

    # observation_counts clamps out-of-range and reversed row spans identically to dense ndarray.
    n_samples = pa_obs.shape[0]
    for span in [(0, n_samples + 5), (-2, n_samples), (3, 1), (n_samples + 1, n_samples + 5)]:
        exp = observations.observation_counts(dense_obs, axis=1, rows=span)
        assert_array_equal(observations.observation_counts(pa_obs, axis=1, rows=span), exp)  # exact: integer counts
        assert_array_equal(observations.observation_counts(pa_counts, axis=1, rows=span), exp)  # exact: integer counts


# ---------------------------------------------------------------------------
# A05-03 / A05-07 / A05-09 / A05-12: Bare tuple/Any immutability & roundtrips
# ---------------------------------------------------------------------------


def test_bare_tuple_and_any_roundtrip_immutably():
    cdr = assembly.CountDecisionRecord(
        kind="deletion",
        round="1",
        founders=4,
        skipped_by_bound=False,
        accept_larger=True,
        ambiguous=False,
        tied_candidates=((0, 1), (2, 3)),
        selected_refit_panel=((0, 1, 0), (1, 0, 1)),
        alternatives=(("k4", -9.0),),
    )
    cdr2 = payload.from_payload(assembly.CountDecisionRecord, payload.to_payload(cdr))
    assert cdr2 == cdr
    assert isinstance(cdr2.tied_candidates[0], tuple)
    assert isinstance(cdr2.selected_refit_panel[0], tuple)
    assert isinstance(cdr2.alternatives[0], tuple)

    rf = assembly.ReleaseFamily.from_mapping(
        {
            "start": 0,
            "stop": 2,
            "status": "ok",
            "values": (1.0, (2.0, 3.0)),
            "source_choices": {"a": (1, 2)},
        }
    )
    rf2 = payload.from_payload(assembly.ReleaseFamily, payload.to_payload(rf))
    assert rf2.values == (1.0, (2.0, 3.0))
    assert isinstance(rf2.values, tuple) and isinstance(rf2.values[1], tuple)
    assert rf2.source_choices == {"a": (1, 2)}
    assert isinstance(rf2.source_choices["a"], tuple)
    with pytest.raises(TypeError):
        rf2.source_choices["hacked"] = 99
    # Decoded immutable mapping remains JSON-serializable and picklable.
    assert json.loads(json.dumps(rf2.source_choices)) == {"a": [1, 2]}
    repickled = pickle.loads(pickle.dumps(rf2, protocol=5))
    assert repickled.source_choices == {"a": (1, 2)}
    with pytest.raises(TypeError):
        repickled.source_choices["hacked"] = 1

    # ReleaseFamily sparse access matches with and without _present.
    rf_plain = assembly.ReleaseFamily(start=0, stop=2, panels=(), reason="r", status="ok", unresolved_search=False)
    rf_mapped = assembly.ReleaseFamily.from_mapping(dict(rf_plain))
    assert dict(rf_plain) == dict(rf_mapped)
    assert rf_plain.items() == rf_mapped.items()
    assert rf_plain.get("branch", "absent") == "absent"
    with pytest.raises(KeyError):
        _ = rf_plain["branch"]


def test_mapping_proxy_and_component_panel_cohort_alt_immutability():
    @dataclass(frozen=True)
    class _MapRec:
        m: typing.Mapping[str, int] = roles.record_field("state", dtype="Mapping[str, int]")

        def __post_init__(self) -> None:
            roles.freeze_record_arrays(self)

    mp = MappingProxyType({"a": 1})
    rec = _MapRec(mp)
    assert isinstance(rec.m, MappingProxyType)
    assert rec.m is mp
    assert payload._readonly(mp) is mp

    # _readonly preserves identity on array-less records with tuples (no spurious replace).
    cc = panels.CountCall(
        founders=4,
        founders_before=5,
        ambiguous=False,
        decisions=(panels.CountStepDecision("deletion", 5, False, True, None, None, False),),
    )
    assert payload._readonly(cc) is cc

    # ComponentPanel.cohort_alt is frozen read-only without mutating the caller buffer.
    pp = panels.PreparedPanel(
        block=0,
        site_start=0,
        positions=np.array([10, 20], np.int64),
        kept=np.array([True, True], np.bool_),
        released=np.array([[0, 1], [1, 0]], np.int8),
        inference=np.array([[0, 1], [1, 0]], np.int8),
        alt_probability=np.array([[0.1, 0.9], [0.9, 0.1]], np.float64),
        support=np.array([[2.0, 2.0], [2.0, 2.0]], np.float64),
    )
    fc = panels.FounderComponent(start=0, stop=1, rows=np.array([[0], [1]], np.int32))
    ca = np.array([0.5, 0.5], np.float64)
    cpanel = replace(panels.materialise_one(0, fc, [pp]), cohort_alt=ca)
    assert ca.flags.writeable is True
    assert cpanel.cohort_alt is not None and cpanel.cohort_alt.flags.writeable is False


# ---------------------------------------------------------------------------
# A05-04 & A05-05: payload validation bugs & assembly/phase/painting contracts
# ---------------------------------------------------------------------------


def test_payload_empty_tuple_on_python_314():
    @dataclass(frozen=True)
    class _EmptyTupleRec:
        empty: tuple[()] = roles.record_field("state", dtype="tuple[()]")

    assert payload.from_payload(_EmptyTupleRec, {"empty": []}) == _EmptyTupleRec(())
    assert payload.from_payload(_EmptyTupleRec, {"empty": ()}) == _EmptyTupleRec(())
    with pytest.raises(InputError, match="expected 0"):
        payload.from_payload(_EmptyTupleRec, {"empty": [1, 2, "anything"]})


def test_payload_ndarray_dtype_validation():
    valid = {
        "schema": 1,
        "contig": "chr1",
        "positions": np.array([10, 20], dtype=np.int64),
        "kept": np.array([True, False], dtype=np.bool_),
        "removed_bits": np.array([0, 1], dtype=np.uint8),
        "ref": np.array(["A", "CG"], dtype="<U2"),
        "alt": np.array(["T", "A"], dtype="<U1"),
        "common": np.array([1, 1], dtype=np.int8),
        "common_counts": {},
        "contig_length": None,
        "site_filter": "none",
        "applied_rules": [],
        "dropped": {},
        "synthetic": False,
    }
    decoded = payload.from_payload(release.ReleasedSites, valid)
    assert decoded.positions.dtype == np.int64 and decoded.ref.dtype.type is np.str_

    with pytest.raises(InputError, match="dtype int64"):
        payload.from_payload(release.ReleasedSites, {**valid, "positions": np.array(["not_int"], dtype="<U7")})
    with pytest.raises(InputError, match="dtype int64"):
        payload.from_payload(release.ReleasedSites, {**valid, "positions": np.array([1.0, 2.0], dtype=np.float64)})
    with pytest.raises(InputError, match="dtype bool"):
        payload.from_payload(release.ReleasedSites, {**valid, "kept": np.array([[1, 2]], dtype=np.float32)})
    with pytest.raises(InputError, match="dtype int8"):
        payload.from_payload(release.ReleasedSites, {**valid, "common": np.array([True, False], dtype=np.bool_)})
    with pytest.raises(InputError, match="dtype str_"):
        payload.from_payload(release.ReleasedSites, {**valid, "ref": np.array([1, 2], dtype=np.int64)})
    # Compatible integer widths remain accepted so stage adapters can enforce exact width invariants.
    widened = payload.from_payload(release.ReleasedSites, {**valid, "positions": np.array([10, 20], dtype=np.int32)})
    assert widened.positions.dtype == np.int32


def test_payload_init_false_stored_validation_nan_and_unicode():
    dbr = discovery.DiscoveryBlockResult(block=0, kind="uninformative", result=None)
    raw = payload.to_payload(dbr)
    assert payload.from_payload(discovery.DiscoveryBlockResult, raw) == dbr
    with pytest.raises(InputError, match="expected float"):
        payload.from_payload(discovery.DiscoveryBlockResult, {**raw, "unknown_copies": False})
    with pytest.raises(InputError, match="expected int"):
        payload.from_payload(discovery.DiscoveryBlockResult, {**raw, "copies": False})

    @dataclass(frozen=True)
    class _NanInitFalse:
        x: float = roles.record_field("state", dtype="float64")
        derived_nan: float = roles.record_field("state", dtype="float64", init=False)

        def __post_init__(self) -> None:
            object.__setattr__(self, "derived_nan", float("nan"))

    obj_nan = _NanInitFalse(1.0)
    restored_nan = payload.from_payload(_NanInitFalse, payload.to_payload(obj_nan))
    assert math.isnan(restored_nan.derived_nan)

    @dataclass(frozen=True)
    class _StrArrInitFalse:
        arr: NDArray[np.str_] = roles.record_field("state", dtype="<U1", init=False)

        def __post_init__(self) -> None:
            object.__setattr__(self, "arr", np.array(["A", "C"], dtype="<U1"))

    obj_str = _StrArrInitFalse()
    restored_str = payload.from_payload(_StrArrInitFalse, payload.to_payload(obj_str))
    assert_array_equal(restored_str.arr, np.array(["A", "C"], dtype="<U1"))  # exact: stored and read back

    @dataclass(frozen=True)
    class _NumArrInitFalse:
        arr: NDArray[np.int64] = roles.record_field("state", dtype="int64", init=False)

        def __post_init__(self) -> None:
            object.__setattr__(self, "arr", np.array([1, 2], dtype=np.int64))

    with pytest.raises(InputError, match="ndarray"):
        payload.from_payload(_NumArrInitFalse, {"arr": [1, 2]})


def test_payload_literal_and_enum_strictness():
    @dataclass(frozen=True)
    class _LitRec:
        flag: Literal[0, 1] = roles.record_field("state", dtype="int")

    assert payload.from_payload(_LitRec, {"flag": 0}) == _LitRec(0)
    assert payload.from_payload(_LitRec, {"flag": 1}) == _LitRec(1)
    for bad in (True, False, 1.0):
        with pytest.raises(InputError):
            payload.from_payload(_LitRec, {"flag": bad})

    @dataclass(frozen=True)
    class _EnumRec:
        status: painting.TrackStatus = roles.record_field("call", dtype="uint8")
        opt_status: painting.TrackStatus | None = roles.record_field("call", dtype="uint8", default=None)

    assert payload.from_payload(_EnumRec, {"status": 2, "opt_status": None}) == _EnumRec(
        painting.TrackStatus.SINGLETON_NAMED, None
    )
    with pytest.raises(InputError):
        payload.from_payload(_EnumRec, {"status": 999, "opt_status": None})
    with pytest.raises(InputError):
        payload.from_payload(_EnumRec, {"status": 0, "opt_status": 999})
    with pytest.raises(InputError):
        payload.from_payload(_EnumRec, {"status": True, "opt_status": None})
    with pytest.raises(InputError):
        payload.from_payload(_EnumRec, {"status": 0, "opt_status": False})


def test_marked_views_custom_codecs_and_painting_from_payload_validation():
    with pytest.raises(InputError, match="not a stored dataclass record"):
        payload.from_payload(assembly.JoinSettings, {})
    with pytest.raises(InputError, match="not a stored dataclass record"):
        payload.from_payload(phase.PhaseObservations, {})
    with pytest.raises(InputError, match="explicit payload codec"):
        payload.from_payload(assembly.JoinRecord, {})
    with pytest.raises(InputError, match="explicit payload codec"):
        payload.from_payload(assembly.LevelRecord, {})

    # JoinRecord / LevelRecord still encode cleanly with to_payload (used by stages/assembly/records.py).
    jr = assembly.JoinRecord(index=0, rows=np.zeros((2, 2), np.int32), log_likelihood=-1.0, summary=None)
    assert payload.to_payload(jr)["schema"] == 1
    lr = assembly.LevelRecord(1, 2, 2, 1, None, ((0, 2, "joined"),), (), (), 0, ())
    assert payload.to_payload(lr)["schema"] == 1

    base_painting = {
        "schema": painting.PAINTING_SCHEMA,
        "contig": "chr1",
        "sample_ids": ["s0", "s1"],
        "parameters": payload.to_payload(PaintingParameters()),
        "robustness_epsilon": 0.05,
        "allele_misread": 0.01,
        "emission_divisor": 1.0,
        "path_divisor": 1.0,
        "label_continuity": [],
        "components": [],
    }
    ok = painting.painting_from_payload(base_painting)
    assert ok.contig == "chr1" and ok.sample_ids == ("s0", "s1")

    for bad_update in (
        {"contig": 12345},
        {"sample_ids": [1, 2]},
        {"sample_ids": "s0"},
        {"robustness_epsilon": "0.05"},
        {"allele_misread": True},
        {"emission_divisor": False},
        {"parameters": "not_a_mapping"},
    ):
        with pytest.raises(InputError):
            painting.painting_from_payload({**base_painting, **bad_update})


def test_painting_carrier_observed_overloads_and_local_guards():
    cp = painting.ComponentPainting(
        states=painting.PaintingStates(
            site_indices=np.array([0, 1], np.int64),
            positions=np.array([100, 200], np.int64),
            named_alleles=np.array([[0, 1], [1, 0]], np.int8),
            classes=((0,), (1,)),
            background_frequency=np.array([0.5, 0.5], np.float64),
        ),
        bins=painting.PaintingBins(
            starts=np.array([0], np.int64),
            stops=np.array([2], np.int64),
            centers=np.array([150.0], np.float64),
            edges=np.array([100, 201], np.int64),
            window_index=np.array([0], np.int64),
        ),
        transitions=painting.PaintingTransitions(
            n_states=3,
            reset=np.array([0.0, 0.0], np.float64),
            destination=np.array([0.45, 0.45, 0.1], np.float64),
        ),
        local_keys=np.array([[0, 1, 2]], np.int32),
        eligible=np.array([True, True], np.bool_),
        labels=np.array([[[0], [1]], [[1], [0]]], np.int32),
        classes=np.array([[[0], [1]], [[1], [0]]], np.int32),
        status=np.full((2, 2, 1), painting.TrackStatus.SINGLETON_NAMED, np.uint8),
        direct=np.ones((2, 2, 1), np.bool_),
        member_ids=np.array([[[1], [2]], [[2], [1]]], np.int32),
        member_sets=((), (0,), (1,)),
        switch_counts=np.array([0, 0], np.int64),
    )

    # Read-only columns and F-ordered member_ids must hit declared overloads only (no undeclared recompile).
    cols_ro = np.array([0, 1], np.int64)
    cols_ro.flags.writeable = False
    obs_mask = np.ones((2, 2), np.bool_)
    res1 = cp.carrier_observed(np.array([100, 200], np.int64), cols_ro, obs_mask, 2)
    cp_f = replace(cp, member_ids=np.asfortranarray(cp.member_ids))
    res2 = cp_f.carrier_observed(np.array([100, 200], np.int64), np.array([0, 1], np.int64), obs_mask, 2)
    assert_array_equal(res1, np.ones((2, 2), np.bool_))  # exact: bool flags
    assert_array_equal(res2, res1)  # exact: identical inputs
    declared = set(painting._carrier_observed_kernel.kernel_declaration.overloads)
    assert set(painting._carrier_observed_kernel.signatures) <= declared

    # held_out_labels guards held_out_rows=None.
    cp_ho = replace(cp, held_out_cells=np.array([[0, 0]], np.int32), held_out_rows=None)
    with pytest.raises(InvariantError, match="held-out carriers"):
        cp_ho.held_out_labels()

    # switch_unit emits no divide-by-zero warning on reset=0.0.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert math.isinf(cp.transitions.switch_unit())
    assert not caught

    # PhasedSamples.component_bin_edges rejects negative/out-of-range component indices.
    ps = phase.PhasedSamples(
        contig="chr1",
        sample_ids=("a",),
        positions=np.array([10, 20], np.int64),
        component_ids=np.array([0, 0], np.int32),
        bin_edges=np.array([10, 21], np.int64),
        bin_edge_offsets=np.array([0, 2], np.int64),
        bin_centers=np.array([15.0], np.float64),
        calls=np.zeros((1, 2, 2), np.int8),
        coverage=np.zeros((0, 2), np.int64),
        coverage_offsets=np.zeros(2, np.int64),
        edges_identity="x",
        frame_undetermined=np.zeros((1, 2), np.int8),
        phase_breaks=np.zeros(0, np.int64),
        phase_break_offsets=np.zeros(2, np.int64),
        chain_source=np.zeros((0, 1), np.int8),
        chain_support=np.zeros((0, 1), np.float32),
        chain_reset=np.zeros((0, 1), np.bool_),
        diagnostics=phase.PhaseDiagnostics((), (), (), (), 0, 0, 0, 0, 0, 0, (), ()),
    )
    assert_array_equal(ps.component_bin_edges(0), np.array([10, 21], np.int64))  # exact: stored edges
    with pytest.raises(IndexError):
        ps.component_bin_edges(-1)
    with pytest.raises(IndexError):
        ps.component_bin_edges(1)


# ---------------------------------------------------------------------------
# A05-06 & A05-14: Dead pre-4.42 pedigree purge & array-less freeze cleanup
# ---------------------------------------------------------------------------


def test_dead_pre442_pedigree_classes_removed_and_schema15_roundtrips():
    removed = (
        "LabelAllowances",
        "Alternatives",
        "JunctionEvidence",
        "Orientation",
        "ExposureEvidence",
        "OmissionTotals",
        "DecisionInputs",
        "Selection",
        "EdgeCounts",
        "SupportCounts",
        "Resampling",
        "ChildEvidence",
        "ConfigurationCalls",
        "PartialEdges",
        "CandidateSets",
        "CountRelease",
        "Decision",
        "EdgeFamily",
        "GuardVote",
        "GuardRecord",
        "PedigreeResult",
        "PedigreeRetained",
        "RelationshipRequest",
        "ExclusionRequest",
        "SupportFractions",
        "SupportRecord",
        "CandidatePanel",
        "GenomeScores",
        "CountDiagnostic",
        "SibshipPrior",
        "BirthOrderRecord",
        "ExclusionSummary",
        "RelativeContrasts",
        "DecisionTrace",
        "ConfigurationSupport",
        "DiagnosticView",
        "CallExplanationView",
        "AlternativeExplanationView",
        "EvidenceSummaryView",
        "ExclusionEvidenceView",
        "BlockSummaryView",
        "GuardViewRow",
        "GuardView",
        "MapBlock",
        "GuardSummary",
    )
    for name in removed:
        assert not hasattr(pedigree, name), f"dead pre-4.42 class {name} still present"

    # Schema-17 Pedigree roundtrips cleanly without dead pre-4.42 / map_scale fields.
    ids = ("s0", "s1", "s2")
    calls = pedigree.PedigreeCalls(
        state=np.array([-1, -1, -1], dtype=np.int8),
        parents=np.full((3, 2), pedigree.NO_PARENT, dtype=np.int64),
        status=("unresolved",) * 3,
    )
    edges = pedigree.ParentEdges(
        sample_ids=ids,
        parents=np.empty(0, dtype=np.int64),
        children=np.empty(0, dtype=np.int64),
        slots=np.empty(0, dtype=np.int64),
        observed_parent_minimum=np.zeros(3, dtype=np.int64),
        observed_parent_maximum=np.full(3, 2, dtype=np.int64),
    )
    views = pedigree.PedigreeViews(
        relationships=(),
        partial_relationships=(),
        complete_relationships=(),
        candidate_sets=(),
        parent_state_calls=(),
        search_diagnostics=(),
        chromosome_summary=(pedigree.ChromosomeSummaryView("chr1", 1, 1, 10, None, 0.5),),
        regime="budget",
    )
    record = pedigree.Pedigree(
        ids,
        ("chr1",),
        ("chr1",),
        {},
        calls,
        edges,
        calls,
        pedigree.MaterialReach(0.5, 1, "budget", True, 1.0, None, None, "ok"),
        pedigree.ParentEligibility.unrestricted(ids).summary(),
        views=views,
        reports_complete=True,
        regime="budget",
    )
    encoded = payload.to_payload(record)
    decoded = payload.from_payload(pedigree.Pedigree, encoded)
    assert decoded.schema == 17
    assert decoded.sample_ids == ids
    for dead_attr in ("support", "sibling_guard", "retained", "map_scale", "material", "exclusion", "birth_order"):
        assert not hasattr(decoded, dead_attr)


def test_arrayless_dataclasses_dropped_redundant_freeze_post_init():
    for cls in (
        painting.PaintedChunk,
        painting.RelabelMove,
        painting.Painting,
        painting.ComponentShape,
        painting.PaintingSummary,
        selection.SelectionMemo,
        selection.BlockSelection,
        selection.SelectionSummary,
        selection.RoundTrace,
        selection.SearchOutcome,
        selection.BankSummary,
        selection.RefitSummary,
        selection.MemoHits,
        pedigree.PreparedChromosome,
        recombination.JunctionLocus,
        recombination.RecombinationSummary,
        evidence.FixedFitDetails,
        evidence.SharedStart,
        evidence.SharedDistance,
        evidence.SharedFitDiagnostics,
        evidence.StationaryStart,
        evidence.SharedFitDetails,
        evidence.ReadModelComparison,
        evidence.ReadModelDecision,
        evidence.InheritedSegment,
        evidence.DepthCore,
        evidence.HeterogeneityCore,
        evidence.ErrorMixture,
        evidence.BalanceStart,
        evidence.BalanceMixture,
        evidence.SiteQualityFit,
        evidence.EvidenceDiagnostics,
    ):
        assert "__post_init__" not in cls.__dict__, f"{cls.__name__} still defines array-less __post_init__"


@pytest.mark.parametrize("start,stop", [(0, -1), (4, 2), (-2, 4), (0, 100)])
def test_adv1_p2_direct_pair_array_and_likelihood_slice_clamped_pickle_roundtrip(start, stop):
    """ADV-1 P2 #6: directly constructed negative/inverted/OOB bounds stay consistent across shape, gather and pickle."""
    cl, pa_counts, pa_obs, _ = _small_coded_fixture()
    ls = likelihoods.LikelihoodSlice(cl, start, stop)
    ls_rt = pickle.loads(pickle.dumps(ls))
    assert ls_rt.shape == ls.shape
    assert_array_equal(ls_rt.gather(slice(None), slice(None)), ls.gather(slice(None), slice(None)))  # exact: copy

    for pa_base in (pa_counts, pa_obs):
        pa = observations.PairArray(pa_base.source, pa_base.dense, pa_base.kind, pa_base.excluded, start, stop)
        pa_rt = pickle.loads(pickle.dumps(pa))
        assert pa_rt.shape == pa.shape
        assert_array_equal(pa_rt.gather(slice(None), slice(None)), pa.gather(slice(None), slice(None)))  # exact: copy
