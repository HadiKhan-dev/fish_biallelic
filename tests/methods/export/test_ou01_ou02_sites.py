"""Method-unit tests for OU01 (export site table) and OU02 (common allele at r5-only sites)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from haplotype_reconstruction.core.errors import InputError, InvariantError
from haplotype_reconstruction.outputs.export.founders import founder_values
from haplotype_reconstruction.outputs.export.records import R5_ONLY, RULE_DESCRIPTIONS, project_sites
from haplotype_reconstruction.stages.inputs import vcf_alleles
from haplotype_reconstruction.stages.sites.tasks import SiteEvidence, build, evidence_sites
from haplotype_reconstruction.store.protocol import payload_identity
from tests.methods.export._builders import make_contig_payload, make_released_sites, make_site_evidence

pytestmark = pytest.mark.method_unit("ou01", "ou02")


class _PayloadSource:
    """Thin ObservationSource view backed by a verified ContigPayload."""

    def __init__(self, payload, expected_identity: str):
        self.payload = payload
        self.expected_identity = expected_identity
        self.queried_r5_positions: list[np.ndarray] = []

    def site_alleles(self, contig: str, positions: np.ndarray):
        assert contig == self.payload.contig
        return vcf_alleles.site_alleles(self.payload, positions, expected_identity=self.expected_identity)

    def allele_totals(self, contig: str, positions: np.ndarray, samples):
        assert contig == self.payload.contig
        self.queried_r5_positions.append(np.asarray(positions, dtype=np.int64).copy())
        return vcf_alleles.allele_totals(self.payload, positions, samples, expected_identity=self.expected_identity)


@dataclass(frozen=True)
class _VariantStub:
    REF: str
    ALT: list[str]


# ---------------------------------------------------------------------------
# OU01: Export site table, FILTER bits, REF/ALT, loader-drop accounting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ref", "alt", "expected"),
    [
        ("A", ["C"], True),
        ("g", ["t"], True),
        ("A", ["C", "G"], False),
        ("A", [], False),
        ("AT", ["A"], False),
        ("A", ["AC"], False),
        ("N", ["A"], False),
        ("A", ["*"], False),
    ],
)
def test_ou01_biallelic_snp_predicate(ref, alt, expected):
    assert vcf_alleles.biallelic_snp(_VariantStub(ref, alt)) is expected


def test_ou01_released_sites_arrays_are_readonly():
    sites = make_released_sites()
    for name in ("positions", "kept", "removed_bits", "ref", "alt", "common"):
        assert not getattr(sites, name).flags.writeable


def test_ou01_all_32_filter_bitmasks_emit_rules_in_canonical_order():
    """Every combination of r1..r5 bits formats PASS (0) or ';'-joined rules in r1..r5 order."""
    # Bit k corresponds to rule rk (k = 1..5).
    masks = np.asarray([m << 1 for m in range(32)], dtype=np.uint8)
    positions = np.arange(10, 10 + 320, 10, dtype=np.int64)
    kept = masks == 0
    sites = make_released_sites(
        positions=positions,
        kept=kept,
        removed_bits=masks,
        common=np.full(32, -1, dtype=np.int8),
        dropped={"duplicate_position": 4, "non_biallelic": 7},
    )
    full = project_sites(sites, full_length=True)
    expected = [
        "PASS" if bits == 0 else ";".join(f"r{k}" for k in range(1, 6) if (int(bits) >> k) & 1)
        for bits in masks
    ]
    assert full.filters() == expected

    summary = full.summary()
    assert summary["written"] == 32
    assert summary["kept"] == 1
    assert summary["removed"] == 31
    assert summary["written"] == summary["kept"] + summary["removed"]
    # Half of the 32 bitmasks have bit k set for each k in 1..5.
    assert summary["removed_by"] == {f"r{k}": 16 for k in range(1, 6)}
    assert summary["removed_only_by_r5"] == 1
    # Loader drops stay separate from scientific site filters.
    assert summary["loader_dropped"] == {"duplicate_position": 4, "non_biallelic": 7}


def test_ou01_kept_only_projection_uses_dot_filter_and_clears_removed_state():
    sites = make_released_sites(
        positions=(10, 20, 30, 40, 50),
        kept=(True, False, True, False, True),
        removed_bits=(0, int(R5_ONLY), 0, (1 << 2) | int(R5_ONLY), 0),
        ref=("A", "G", "C", "T", "A"),
        alt=("C", "A", "T", "G", "G"),
        common=(-1, 1, -1, -1, -1),
        contig_length=999,
        dropped={"duplicate_position": 3},
    )
    kept = project_sites(sites, full_length=False)
    assert np.array_equal(kept.positions, np.asarray([10, 30, 50], dtype=np.int64))
    assert kept.filters() == [".", ".", "."]
    assert np.all(kept.kept)
    assert np.all(kept.removed_bits == 0)
    assert np.all(kept.common == -1)
    assert kept.common_counts == {}
    assert list(kept.ref) == ["A", "C", "A"]
    assert list(kept.alt) == ["C", "T", "G"]
    assert kept.contig_length == 999
    assert kept.dropped == {"duplicate_position": 3}
    assert kept.summary()["removed"] == 0
    assert kept.summary()["written"] == 3


@pytest.mark.parametrize(
    ("enabled", "applied", "reason", "expected_state"),
    [
        (False, False, None, "off"),
        (True, False, "too_few_sites", "not applied (too_few_sites)"),
        (True, True, None, "applied"),
    ],
)
def test_ou01_evidence_sites_filter_state_and_unapplied_rule_masking(enabled, applied, reason, expected_state):
    # Unapplied rule r3 bit on a kept site is masked out because only r1 and r5 are in applied_rules.
    ev = make_site_evidence(
        input_positions=(10, 20, 30),
        kept_mask=(True, False, True),
        rule_bits=(1 << 3, (1 << 5) | (1 << 3), 0),
        applied_rules=("r1", "r5"),
        founder_excluded=(False, True, False),
        enabled=enabled,
        applied=applied,
        reason=reason,
    )
    kept, bits, state, counted = evidence_sites(ev)
    assert state == expected_state
    assert np.array_equal(kept, np.asarray([True, False, True]))
    assert np.array_equal(bits, np.asarray([0, int(R5_ONLY), 0], dtype=np.uint8))
    assert counted == ("s0", "s2")


def test_ou01_evidence_sites_refuses_missing_position_and_rule_disagreement():
    # Evidence position 25 is absent from input_positions.
    bad_pos = SiteEvidence(
        contig="chr1",
        sample_ids=("s0",),
        positions=np.asarray([10, 25], dtype=np.int64),
        input_positions=np.asarray([10, 20, 30], dtype=np.int64),
        founder_excluded=np.asarray([False]),
        rule_bits=np.asarray([0, 0, 0], dtype=np.uint8),
        applied_rules=("r1",),
        enabled=True,
        applied=True,
        reason=None,
        dropped={},
    )
    with pytest.raises(InvariantError, match="not among the input sites"):
        evidence_sites(bad_pos)

    # Kept site carries an applied removal bit.
    bad_bits = make_site_evidence(
        input_positions=(10, 20),
        kept_mask=(True, True),
        rule_bits=(0, 1 << 1),
        applied_rules=("r1",),
    )
    with pytest.raises(InvariantError, match="disagree with the kept sites"):
        evidence_sites(bad_bits)

    # Removed site has zero applied bits.
    bad_removed = make_site_evidence(
        input_positions=(10, 20),
        kept_mask=(True, False),
        rule_bits=(0, 0),
        applied_rules=("r1",),
    )
    with pytest.raises(InvariantError, match="disagree with the kept sites"):
        evidence_sites(bad_removed)


def test_ou01_vcf_alleles_verify_refuses_changed_payload_missing_site_and_sample():
    payload, ident = make_contig_payload(
        sample_ids=("s0", "s1"),
        positions=(10, 20, 30),
        ref=("A", "C", "G"),
        alt=("G", "T", "A"),
    )
    ref, alt, length = vcf_alleles.site_alleles(payload, np.asarray([10, 30], dtype=np.int64), expected_identity=ident)
    assert list(ref) == ["A", "G"]
    assert list(alt) == ["G", "A"]
    assert length == 1000

    with pytest.raises(InputError, match="differs from recorded"):
        vcf_alleles.site_alleles(payload, np.asarray([10], dtype=np.int64), expected_identity="wrong-id")

    with pytest.raises(InputError, match="lacks an exported biallelic SNP"):
        vcf_alleles.site_alleles(payload, np.asarray([15], dtype=np.int64), expected_identity=ident)

    with pytest.raises(InputError, match="absent from the original VCF"):
        vcf_alleles.allele_totals(payload, np.asarray([10], dtype=np.int64), ("s0", "ghost"), expected_identity=ident)


def test_ou01_payload_identity_ignores_gt_where_ad_is_usable():
    """Usable AD records (even zero-depth) do not depend on GT in payload_identity."""
    counts = np.zeros((2, 2, 2), dtype=np.int32)
    gt_a = np.asarray([[0, 0], [0, 3]], dtype=np.int8)
    gt_b = np.asarray([[3, 3], [3, 0]], dtype=np.int8)
    p1, id1 = make_contig_payload(sample_ids=("s0", "s1"), positions=(10, 20), counts=counts, ad_usable=np.array([True, True]), gt_types=gt_a)
    p2, id2 = make_contig_payload(sample_ids=("s0", "s1"), positions=(10, 20), counts=counts, ad_usable=np.array([True, True]), gt_types=gt_b)
    assert id1 == id2
    # Flipping ad_usable[1] to False binds gt_types[:, 1] into the identity.
    _, id3 = make_contig_payload(sample_ids=("s0", "s1"), positions=(10, 20), counts=counts, ad_usable=np.array([True, False]), gt_types=gt_a)
    _, id4 = make_contig_payload(sample_ids=("s0", "s1"), positions=(10, 20), counts=counts, ad_usable=np.array([True, False]), gt_types=gt_b)
    assert id3 != id4


# ---------------------------------------------------------------------------
# OU02: Common allele at r5-only sites (founder-VCF fill rule)
# ---------------------------------------------------------------------------


def test_ou02_exact_majority_ad_gt_fallback_tie_excluded_and_non_r5():
    """Hand-derived check of every OU02 case: AD majority, tie, zero-depth usable AD, GT fallback,
    founder-excluded sample ignored, and multi-rule (r1|r5) never filled."""
    # Samples: s0 (counted), s1 (excluded from founder/r5 counting!), s2 (counted)
    # Sites (6):
    #  0 (pos 10): kept (bits=0) -> common=-1
    #  1 (pos 20): r5-only, AD usable; s0=(3,1), s1=(0,100)[excl], s2=(2,3) -> ref=5, alt=4 -> common=0 (from_reads)
    #  2 (pos 30): r5-only, AD usable; s0=(2,3), s1=(50,0)[excl], s2=(2,1) -> ref=4, alt=4 -> tie common=-1
    #  3 (pos 40): r5-only, AD usable ALL ZERO (0,0), GT has 1/1 -> MUST NOT fall back to GT -> tie common=-1
    #  4 (pos 50): r5-only, AD NOT usable; GT: s0=3 (HOM_ALT -> 0,2), s1=0[excl], s2=1 (HET -> 1,1) -> ref=1, alt=3 -> common=1 (from_gt)
    #  5 (pos 60): r1|r5 (not r5-only), AD huge ALT -> MUST NOT fill (common=-1) and not queried
    counts = np.asarray(
        [
            [[5, 5], [3, 1], [2, 3], [0, 0], [99, 0], [0, 50]],  # s0
            [[5, 5], [0, 100], [50, 0], [0, 0], [0, 0], [0, 50]],  # s1 (excluded)
            [[5, 5], [2, 3], [2, 1], [0, 0], [99, 0], [0, 50]],  # s2
        ],
        dtype=np.int32,
    )
    ad_usable = np.asarray([True, True, True, True, False, True], dtype=bool)
    gt_types = np.asarray(
        [
            [1, 0, 1, 3, 3, 3],  # s0: site 4 is HOM_ALT (3)
            [1, 3, 0, 3, 0, 3],  # s1 (excluded): site 4 is HOM_REF (0)
            [1, 1, 1, 3, 1, 3],  # s2: site 4 is HET (1)
        ],
        dtype=np.int8,
    )
    payload, ident = make_contig_payload(
        sample_ids=("s0", "s1", "s2"),
        positions=(10, 20, 30, 40, 50, 60),
        counts=counts,
        ad_usable=ad_usable,
        gt_types=gt_types,
    )
    ev = make_site_evidence(
        sample_ids=("s0", "s1", "s2"),
        input_positions=(10, 20, 30, 40, 50, 60),
        kept_mask=(True, False, False, False, False, False),
        rule_bits=(0, int(R5_ONLY), int(R5_ONLY), int(R5_ONLY), int(R5_ONLY), (1 << 1) | int(R5_ONLY)),
        founder_excluded=(False, True, False),
    )
    source = _PayloadSource(payload, ident)
    released, decisions = build(source, ev, trace=True)

    # allele_totals was queried ONLY for the 4 r5-only sites.
    assert len(source.queried_r5_positions) == 1
    assert np.array_equal(source.queried_r5_positions[0], np.asarray([20, 30, 40, 50], dtype=np.int64))

    assert np.array_equal(released.common, np.asarray([-1, 0, -1, -1, 1, -1], dtype=np.int8))
    assert released.common_counts == dict(ref=1, alt=1, tie=2, from_reads=1, from_gt=1)
    assert np.array_equal(decisions.ref_total, np.asarray([0, 5, 4, 0, 1, 0], dtype=np.int64))
    assert np.array_equal(decisions.alt_total, np.asarray([0, 4, 4, 0, 3, 0], dtype=np.int64))
    assert np.array_equal(decisions.source, np.asarray([0, 1, 1, 1, 2, 0], dtype=np.int8))


def test_ou02_random_agreement_with_reference(rng):
    """Agreement with an independent pure-Python reference over random AD/GT/rule/exclusion draws."""
    n_samples, n_sites = 9, 60
    sample_ids = tuple(f"s{i}" for i in range(n_samples))
    positions = np.arange(100, 100 + 10 * n_sites, 10, dtype=np.int64)
    counts = rng.integers(0, 5, size=(n_samples, n_sites, 2), dtype=np.int32)
    ad_usable = rng.random(n_sites) > 0.35
    gt_types = rng.integers(0, 4, size=(n_samples, n_sites), dtype=np.int8)
    excluded = rng.random(n_samples) < 0.25

    # Mix kept (0), r5-only, r2-only, and r2|r5 sites.
    choices = np.asarray([0, int(R5_ONLY), 1 << 2, (1 << 2) | int(R5_ONLY)], dtype=np.uint8)
    bits = choices[rng.integers(0, len(choices), size=n_sites)]
    kept = bits == 0

    payload, ident = make_contig_payload(
        sample_ids=sample_ids,
        positions=positions,
        counts=counts,
        ad_usable=ad_usable,
        gt_types=gt_types,
    )
    ev = make_site_evidence(
        sample_ids=sample_ids,
        input_positions=positions,
        kept_mask=kept,
        rule_bits=bits,
        founder_excluded=excluded,
    )
    released = build(_PayloadSource(payload, ident), ev)

    # Independent pure-Python reference.
    exp_common = np.full(n_sites, -1, dtype=np.int8)
    exp_counts = dict(ref=0, alt=0, tie=0, from_reads=0, from_gt=0)
    counted_rows = [i for i in range(n_samples) if not excluded[i]]
    for j in range(n_sites):
        if bits[j] != int(R5_ONLY):
            continue
        if ad_usable[j]:
            r_tot = sum(int(counts[i, j, 0]) for i in counted_rows)
            a_tot = sum(int(counts[i, j, 1]) for i in counted_rows)
            prov = "from_reads"
        else:
            r_tot = sum(2 if gt_types[i, j] == 0 else (1 if gt_types[i, j] == 1 else 0) for i in counted_rows)
            a_tot = sum(2 if gt_types[i, j] == 3 else (1 if gt_types[i, j] == 1 else 0) for i in counted_rows)
            prov = "from_gt"
        if r_tot > a_tot:
            exp_common[j] = 0
            exp_counts["ref"] += 1
            exp_counts[prov] += 1
        elif a_tot > r_tot:
            exp_common[j] = 1
            exp_counts["alt"] += 1
            exp_counts[prov] += 1
        else:
            exp_counts["tie"] += 1

    assert np.array_equal(released.common, exp_common)
    assert dict(released.common_counts) == exp_counts


def test_ou02_founder_values_fills_eligible_rows_and_suppresses_r5_withheld_rows():
    """Every eligible founder column gets the r5-only common allele; r5_withheld_rows stay -1."""
    sites = project_sites(
        make_released_sites(
            positions=(10, 20, 30, 40, 50),
            kept=(True, False, False, True, False),
            removed_bits=(0, int(R5_ONLY), (1 << 1) | int(R5_ONLY), 0, int(R5_ONLY)),
            common=(-1, 1, -1, -1, 0),
        ),
        full_length=True,
    )
    # Segment covers positions 10..40 (rows 0..3 of sites); position 50 is outside span.
    panel_pos = np.asarray([10, 40], dtype=np.int64)
    panel_calls = np.asarray([[0, 1], [1, -1], [0, 0]], dtype=np.int8)
    release_segments = [{"r5_withheld_rows": (1,)}]

    blocks = founder_values(sites, [(panel_pos, panel_calls)], release_segments=release_segments)
    assert len(blocks) == 1
    lo, hi, values = blocks[0]
    assert (lo, hi) == (0, 4)
    # Site index 1 (pos 20, r5-only, common=1): rows 0 and 2 filled with 1, row 1 withheld (-1).
    # Site index 2 (pos 30, r1|r5): all rows remain -1.
    expected = np.asarray(
        [
            [0, 1, -1, 1],
            [1, -1, -1, -1],
            [0, 1, -1, 0],
        ],
        dtype=np.int8,
    )
    assert np.array_equal(values, expected)
